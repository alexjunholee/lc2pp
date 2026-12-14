#!/usr/bin/env python3
"""Run one real, zero-shot camera-to-LiDAR localization example offline."""

import argparse
import gc
import json
import os
from pathlib import Path
import random
import sys
import time

# This is a PyTorch-only executable; optional framework discovery is unnecessary.
os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"


def load_dinov3(path, device):
    """Load Meta's raw ViT-B/16 weights into the local Transformers model."""
    import torch
    from transformers.models.dinov3_vit import (
        DINOv3ViTConfig, DINOv3ViTImageProcessorFast, DINOv3ViTModel,
    )

    raw = torch.load(path, map_location="cpu", weights_only=True)
    state = {
        "embeddings.cls_token": raw["cls_token"],
        "embeddings.mask_token": raw["mask_token"].view(1, 1, -1),
        "embeddings.register_tokens": raw["storage_tokens"],
        "embeddings.patch_embeddings.weight": raw["patch_embed.proj.weight"],
        "embeddings.patch_embeddings.bias": raw["patch_embed.proj.bias"],
        "norm.weight": raw["norm.weight"],
        "norm.bias": raw["norm.bias"],
    }
    for i in range(12):
        src, dst = f"blocks.{i}", f"layer.{i}"
        for norm in ("norm1", "norm2"):
            for suffix in ("weight", "bias"):
                state[f"{dst}.{norm}.{suffix}"] = raw[f"{src}.{norm}.{suffix}"]
        q, k, v = raw[f"{src}.attn.qkv.weight"].chunk(3, dim=0)
        bias = raw[f"{src}.attn.qkv.bias"] * raw[f"{src}.attn.qkv.bias_mask"]
        qb, kb, vb = bias.chunk(3, dim=0)
        if torch.count_nonzero(kb):
            raise ValueError(f"{src}: nonzero masked K bias cannot use k_bias=False")
        state.update({
            f"{dst}.attention.q_proj.weight": q,
            f"{dst}.attention.k_proj.weight": k,
            f"{dst}.attention.v_proj.weight": v,
            f"{dst}.attention.q_proj.bias": qb,
            f"{dst}.attention.v_proj.bias": vb,
            f"{dst}.attention.o_proj.weight": raw[f"{src}.attn.proj.weight"],
            f"{dst}.attention.o_proj.bias": raw[f"{src}.attn.proj.bias"],
            f"{dst}.layer_scale1.lambda1": raw[f"{src}.ls1.gamma"],
            f"{dst}.layer_scale2.lambda1": raw[f"{src}.ls2.gamma"],
            f"{dst}.mlp.up_proj.weight": raw[f"{src}.mlp.fc1.weight"],
            f"{dst}.mlp.up_proj.bias": raw[f"{src}.mlp.fc1.bias"],
            f"{dst}.mlp.down_proj.weight": raw[f"{src}.mlp.fc2.weight"],
            f"{dst}.mlp.down_proj.bias": raw[f"{src}.mlp.fc2.bias"],
        })
    config = DINOv3ViTConfig(
        image_size=224, patch_size=16, hidden_size=768, num_hidden_layers=12,
        num_attention_heads=12, intermediate_size=3072, num_register_tokens=4,
    )
    model = DINOv3ViTModel(config)
    model.load_state_dict(state, strict=True)
    # Meta stores quantized periods; HF's nonpersistent buffer otherwise regenerates them.
    model.rope_embeddings.inv_freq.copy_(raw["rope_embed.periods"].float().reciprocal())
    del raw, state
    return model.to(device).eval(), DINOv3ViTImageProcessorFast()


def disparity_image(depth):
    """Normalize valid inverse depths at their 99th percentile, keeping holes zero."""
    import numpy as np
    from PIL import Image

    valid = np.isfinite(depth) & (depth > 0.1)
    disp = np.zeros_like(depth, dtype=np.float32)
    if valid.any():
        disp[valid] = 1.0 / depth[valid]
        scale = max(float(np.percentile(disp[valid], 99)), 1e-6)
        disp = np.clip(disp / scale, 0, 1)
    return Image.fromarray((disp * 255).astype(np.uint8)).convert("RGB")


def dense_matches(model, query, database, device):
    """Use MINIMA's 640-long-side, divisor-8 preprocessing and original pixels."""
    import cv2
    import numpy as np
    from PIL import Image

    prepared, scales = [], []
    for image in (query, database):
        width, height = image.size
        factor = 640 / max(width, height)
        resized_width = max(8, int(round(width * factor)) // 8 * 8)
        resized_height = max(8, int(round(height * factor)) // 8 * 8)
        rgb = cv2.resize(np.asarray(image), (resized_width, resized_height))
        prepared.append(Image.fromarray(rgb))
        scales.append(np.array([width / resized_width, height / resized_height]))
    warp, certainty = model.match(*prepared, batched=False, device=device)
    matches, confidence = model.sample(warp, certainty)
    points_query, points_database = model.to_pixel_coordinates(
        matches, prepared[0].height, prepared[0].width,
        prepared[1].height, prepared[1].width,
    )
    return (
        points_query.cpu().numpy() * scales[0],
        points_database.cpu().numpy() * scales[1],
        confidence.cpu().numpy().reshape(-1),
    )


def recover_pose(points_query, points_database, confidence, depth, K):
    """C-to-L uses query pixels and database-frame 3D points for P3P-RANSAC."""
    import cv2
    import numpy as np

    height, width = depth.shape
    result = {
        "pnp_valid": False, "matches": len(confidence), "depth_valid_matches": 0,
        "inliers": 0, "inlier_ratio": 0.0,
        "high_confidence_ratio": float((confidence >= 0.95).mean()) if len(confidence) else 0.0,
        "verification_score": 0.0, "T_query_from_database": None,
    }
    if not len(confidence):
        result["reason"] = "no_matches"
        return result
    u = np.clip(points_database[:, 0].astype(int), 0, width - 1)
    v = np.clip(points_database[:, 1].astype(int), 0, height - 1)
    depths = depth[v, u]
    valid = np.isfinite(depths) & (depths > 0.1) & (depths < 30.0)
    result["depth_valid_matches"] = int(valid.sum())
    if valid.sum() < 10:
        result["reason"] = "fewer_than_10_depth_valid_matches"
        return result
    pixels = points_database[valid]
    z = depths[valid]
    points_3d = np.column_stack((
        (pixels[:, 0] - K[0, 2]) * z / K[0, 0],
        (pixels[:, 1] - K[1, 2]) * z / K[1, 1], z,
    )).astype(np.float64)
    ok, rotation, translation, inliers = cv2.solvePnPRansac(
        points_3d, points_query[valid].astype(np.float64),
        K.astype(np.float64), np.zeros(4), iterationsCount=10000,
        reprojectionError=5.0, confidence=0.999, flags=cv2.SOLVEPNP_P3P,
    )
    if not ok or inliers is None or len(inliers) < 6:
        result["reason"] = "p3p_ransac_did_not_return_6_inliers"
        return result
    transform = np.eye(4)
    transform[:3, :3] = cv2.Rodrigues(rotation)[0]
    transform[:3, 3] = translation.reshape(3)
    result.update(
        pnp_valid=True, inliers=int(len(inliers)),
        inlier_ratio=float(len(inliers) / valid.sum()),
        T_query_from_database=transform.tolist(),
    )
    result["verification_score"] = result["inlier_ratio"] * result["high_confidence_ratio"]
    return result


def check_expected(actual, expected, atol, prefix="output"):
    """Compare only fields present in the expected JSON, with numeric tolerance."""
    import numpy as np

    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            raise ValueError(f"{prefix}: expected an object")
        for key, value in expected.items():
            if key not in actual:
                raise ValueError(f"{prefix}: missing field {key}")
            check_expected(actual[key], value, atol, f"{prefix}.{key}")
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError(f"{prefix}: list lengths differ")
        for i, value in enumerate(expected):
            check_expected(actual[i], value, atol, f"{prefix}[{i}]")
    elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
        if not isinstance(actual, (int, float)) or isinstance(actual, bool):
            raise ValueError(f"{prefix}: expected a number")
        if not np.isclose(actual, expected, atol=atol, rtol=0):
            raise ValueError(f"{prefix}: got {actual}, expected {expected} (atol={atol})")
    elif actual != expected:
        raise ValueError(f"{prefix}: got {actual!r}, expected {expected!r}")


def main():
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, default=base / "sample")
    parser.add_argument("--weights", type=Path, default=base / "weights")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("output.json"))
    parser.add_argument("--check", type=Path, help="Check an expected JSON subset after inference")
    parser.add_argument("--atol", type=float, default=1e-3, help="Absolute tolerance for --check")
    args = parser.parse_args()
    if args.threads < 1 or args.atol < 0:
        parser.error("--threads must be positive and --atol nonnegative")

    # Heavy dependencies are deliberately imported after argument parsing.
    import cv2
    import numpy as np
    import torch
    from PIL import Image

    torch.set_num_threads(args.threads)
    cv2.setNumThreads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    cv2.setRNGSeed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            parser.error("--device cuda requested, but CUDA is unavailable")
        torch.cuda.manual_seed_all(args.seed)

    weights = {name: args.weights / filename for name, filename in (
        ("retrieval", "dinov3_vitb16.pth"), ("matching", "minima_roma.pth"),
        ("matching_backbone", "dinov2_vitl14.pth"),
    )}
    for path in weights.values():
        if not path.is_file():
            parser.error(f"Missing local weight: {path}. This demo never downloads weights.")
    metadata = json.loads((args.sample / "metadata.json").read_text())
    with np.load(args.sample / "scene.npz", allow_pickle=False) as scene:
        K = scene["K"].astype(np.float64)
        metric_depth = scene["metric_depth"].astype(np.float32)
        retrieval_depth = scene["retrieval_depth"].astype(np.float32) if "retrieval_depth" in scene else None
        world_database = scene["T_world_database"].astype(np.float64)
        world_query = scene["T_world_query"].astype(np.float64)
    with Image.open(args.sample / "query.png") as stored_query:
        camera_storage_mode = stored_query.mode
        query = stored_query.convert("RGB")
    n = len(metric_depth)
    ids = metadata["database_ids"]
    if metric_depth.ndim != 3 or n < 1 or len(ids) != n:
        raise ValueError("metric_depth must contain one [H,W] array for each database_id")
    if K.shape != (3, 3) or world_database.shape != (n, 4, 4) or world_query.shape != (4, 4):
        raise ValueError("Expected K [3,3], T_world_database [N,4,4], T_world_query [4,4]")
    if query.size != (metric_depth.shape[2], metric_depth.shape[1]):
        raise ValueError("Query and metric_depth must use the same original pixel coordinates")
    if retrieval_depth is not None and retrieval_depth.shape != (n, 224, 224):
        raise ValueError("Optional retrieval_depth must have shape [N,224,224]")
    if not all(np.isfinite(value).all() for value in (K, world_database, world_query)):
        raise ValueError("Calibration and transforms must be finite")

    start = time.perf_counter()
    print(f"Zero-shot C-to-L single-query demo: {metadata['query_id']} against {n} map entries", flush=True)
    rendering_mode = metadata.get("rendering_mode", "single_scan_demo_from_metric_depth" if retrieval_depth is None else "prepared_retrieval_depth")
    print(f"Retrieval input: {rendering_mode}; stored camera mode: {camera_storage_mode}, converted to RGB", flush=True)
    model, processor = load_dinov3(weights["retrieval"], device)
    descriptors = []
    with torch.inference_mode():
        for i in range(n + 1):
            if i == 0:
                image = query.resize((224, 224))
            else:
                depth = metric_depth[i - 1] if retrieval_depth is None else retrieval_depth[i - 1]
                image = disparity_image(depth).resize((224, 224), Image.Resampling.BILINEAR)
            pixels = processor(images=[image], return_tensors="pt")["pixel_values"].to(device)
            result = model(pixel_values=pixels)
            cls = result.pooler_output if result.pooler_output is not None else result.last_hidden_state[:, 0]
            descriptors.append(torch.nn.functional.normalize(cls, dim=-1).cpu().numpy()[0])
    similarities = np.asarray(descriptors[1:]) @ descriptors[0]
    ranked = np.argsort(-similarities, kind="stable")
    top = ranked[:min(2, n)]
    # DINOv3 and RoMa are used sequentially, avoiding simultaneous model residency.
    del model, processor, pixels, result, cls
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    sys.path.insert(0, str(base / "vendor"))
    from romatch import roma_outdoor
    if device.type == "cpu":
        # Installed xFormers can expose CUDA-only kernels on a CPU machine.
        # Use the vendored model's existing PyTorch attention implementation.
        from romatch.models.transformer.layers import attention, block
        attention.XFORMERS_AVAILABLE = False
        block.XFORMERS_AVAILABLE = False

    print("Loading local MINIMA-RoMa and matching the top retrieval candidates", flush=True)
    matcher_weights = torch.load(weights["matching"], map_location="cpu", weights_only=True)
    backbone_weights = torch.load(weights["matching_backbone"], map_location="cpu", weights_only=True)
    matcher = roma_outdoor(device=device, weights=matcher_weights, dinov2_weights=backbone_weights).eval()
    del matcher_weights, backbone_weights
    gc.collect()
    candidates = []
    with torch.inference_mode():
        for rank, index in enumerate(top, start=1):
            print(f"Matching candidate {rank}/{len(top)}: {ids[index]}", flush=True)
            points_q, points_db, confidence = dense_matches(
                matcher, query, disparity_image(metric_depth[index]), device,
            )
            candidate = recover_pose(points_q, points_db, confidence, metric_depth[index], K)
            candidate.update(database_id=ids[index], retrieval_rank=rank, cosine_similarity=float(similarities[index]))
            candidates.append(candidate)

    valid = [candidate for candidate in candidates if candidate["pnp_valid"]]
    selected = max(valid, key=lambda candidate: candidate["inliers"]) if valid else None
    accepted = selected is not None and selected["verification_score"] >= 0.20
    estimated, error = None, None
    if accepted:
        index = ids.index(selected["database_id"])
        estimated_array = world_database[index] @ np.linalg.inv(np.asarray(selected["T_query_from_database"]))
        estimated = estimated_array.tolist()
        rotation_delta = estimated_array[:3, :3] @ world_query[:3, :3].T
        angle = np.degrees(np.arccos(np.clip((np.trace(rotation_delta) - 1) / 2, -1, 1)))
        error = {"translation_m": float(np.linalg.norm(estimated_array[:3, 3] - world_query[:3, 3])), "rotation_deg": float(angle)}
    output = {
        "protocol": "zero-shot C-to-L single-query demonstration",
        "adaptation": "none; frozen DINOv3 on both modalities",
        "query_id": metadata["query_id"], "source": metadata["source"],
        "rendering_mode": rendering_mode, "camera_storage_mode": camera_storage_mode,
        "camera_model_input_mode": "RGB", "device": args.device, "seed": args.seed,
        "database_size": n, "top_k": len(top),
        "parameters": {"pnp_min_depth_m": 0.1, "pnp_max_depth_m": 30.0,
                       "pnp_min_depth_matches": 10, "pnp_min_inliers": 6,
                       "pnp_reprojection_px": 5.0, "pnp_iterations": 10000,
                       "pnp_confidence": 0.999, "match_confidence_threshold": 0.95,
                       "acceptance_threshold": 0.20, "selection": "maximum PnP inlier count"},
        "retrieval": [{"database_id": ids[index], "cosine_similarity": float(similarities[index])} for index in ranked],
        "candidates": candidates,
        "selected_database_id": selected["database_id"] if selected is not None else None,
        "accepted": bool(accepted), "T_world_query": estimated, "pose_error": error,
        "runtime_seconds": time.perf_counter() - start,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(f"{'ACCEPTED' if accepted else 'REJECTED'}; result written to {args.output}", flush=True)
    if selected is not None:
        print(f"Selected database: {selected['database_id']}; verification score: {selected['verification_score']:.6f}", flush=True)
    if accepted:
        print(f"Pose error: {error['translation_m']:.6f} m, {error['rotation_deg']:.6f} deg", flush=True)
    if args.check is not None:
        check_expected(output, json.loads(args.check.read_text()), args.atol)
        print(f"Expected-output check passed (absolute tolerance {args.atol})", flush=True)


if __name__ == "__main__":
    main()
