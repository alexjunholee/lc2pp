"""Depth rendering helpers, matcher/retrieval images and the depth npz cache (spec section 9; api.render_api).

Bit-exactness. Each dataset adapter renders its own depth with the arithmetic of its legacy code base
(datasets/kitti360.py: the 3x4 projection of eval_zeroshot_kitti_all.velodyne_to_depth; datasets/vivid.py:
eval_zeroshot_refill.lidar_to_depth_pinhole; datasets/boreas.py: boreas_pipeline_meansub.lidar_to_depth_proper +
infill), and those renders are tested bit for bit against the legacy caches. get_depth() therefore wraps
adapter.render_depth() and never re-projects points itself. project_zbuffer / edt_fill below are the shared
pinhole z-buffer and EDT fill (identical to the VIVID path, which calls them when this module exists; the VIVID test
test_render_module_equivalence asserts equality).

  depth_to_gray3ch   matcher input of a depth side (eval_zeroshot_kitti_all / eval_zeroshot_refill /
                     boreas_pipeline_meansub.depth_to_gray3ch_proper): inverse depth of pixels > 0.1 m divided by
                     its 99th percentile, clipped to [0, 1], x255 truncated to uint8, GRAY2BGR.
  to_disparity_pil   retrieval input (eval_zeroshot_kitti_all.to_disparity_pil, train_lora_march_gt
                     .depth_to_disparity_pil): disparity of pixels > 1e-3 clipped at its 99th percentile, divided by
                     max(p99, 1e-3), uint8, 'L' -> RGB PIL, resized with the given filter (legacy KITTI: bilinear;
                     VIVID evaluation features: PIL default = bicubic).

Cache: {cache_root}/depth/{ds}/{seq}/{variant_hash}/{idx:06d}.npz (compressed float32 + the scan path it was
rendered from) and an in-RAM LRU of at most 400 maps and LRU_BYTES (512 MB; VIVID full-resolution maps are 5.2 MB,
so 400 of them would hold 2.1 GB per process). Bulk rendering (rr render, bundles) goes through ensure_cached, which
writes the npz and never fills the LRU. A scan path that exists with 0 bytes (a bundle listing placeholder) is
refused instead of rendered, so an empty map is never cached. variant_hash = stable_hash(variant id) for single-scan depth, and
stable_hash(variant id, gt_id of the sequence) for accumulated depth (acc5 moves neighbour scans with the GT or
odometry poses, so a GT-rule change must not reuse the cache). Cache files are written once (tmp + os.replace); a
file whose recorded scan path differs from the frame table raises ProvenanceError.
"""
from __future__ import annotations

import json
import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from . import api as A

LRU_SIZE = 400
LRU_BYTES = 512 * 2 ** 20
_LRU: 'OrderedDict[str, np.ndarray]' = OrderedDict()
_LRU_NBYTES = [0]
_LOCK = threading.Lock()
_META_OK: set = set()


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Projection and fill
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def project_zbuffer(pts_cam: np.ndarray, K: np.ndarray, W: int, H: int) -> np.ndarray:
    """pts in the camera pinhole frame (already range-filtered); keep z > 0.1, u/v by int truncation,
    far-first painting (argsort(-z)) so the nearest point wins. float32 H x W."""
    pts_cam = np.asarray(pts_cam)
    Z = pts_cam[:, 2]
    ok = Z > 0.1
    X, Y, Z = pts_cam[ok, 0], pts_cam[ok, 1], pts_cam[ok, 2]
    d = Z.astype(np.float32)
    u = (K[0, 0] * X / Z + K[0, 2]).astype(np.int32)
    v = (K[1, 1] * Y / Z + K[1, 2]).astype(np.int32)
    ib = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v, d = u[ib], v[ib], d[ib]
    depth = np.zeros((int(H), int(W)), dtype=np.float32)
    order = np.argsort(-d)
    depth[v[order], u[order]] = d[order]
    return depth


def edt_fill(depth: np.ndarray, radius_px: int) -> np.ndarray:
    """Nearest-neighbour fill with scipy distance_transform_edt, zero beyond radius_px (no-op when radius 0)."""
    raw_valid = depth > 0
    if raw_valid.any() and radius_px > 0:
        from scipy.ndimage import distance_transform_edt
        dist_nn, indices = distance_transform_edt(~raw_valid, return_indices=True)
        filled = depth[indices[0], indices[1]]
        filled[dist_nn > radius_px] = 0
        return filled
    return depth


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Matcher and retrieval images
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def depth_to_gray3ch(depth: np.ndarray) -> np.ndarray:
    """Matcher input: inverse depth / its 99th percentile (valid > 0.1), clipped, uint8, BGR 3 channels."""
    import cv2
    depth_map = np.asarray(depth)
    valid = depth_map > 0.1
    disp = np.zeros_like(depth_map)
    disp[valid] = 1.0 / depth_map[valid]
    if valid.any():
        pct = np.percentile(disp[valid], 99)
        disp = np.clip(disp / max(pct, 1e-6), 0, 1)
    return cv2.cvtColor((disp * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


_RESAMPLE = ('nearest', 'bilinear', 'bicubic', 'lanczos', 'box', 'hamming')


def to_disparity_pil(depth: np.ndarray, size: Tuple[int, int] = (224, 224), resample: str = 'bilinear'):
    """Retrieval input: disparity clipped at its 99th percentile (valid > 1e-3), uint8, 'L' -> RGB PIL, resized."""
    from PIL import Image
    table = {'nearest': Image.NEAREST, 'bilinear': Image.BILINEAR, 'bicubic': Image.BICUBIC,
             'lanczos': Image.LANCZOS, 'box': Image.BOX, 'hamming': Image.HAMMING}
    if resample not in table:
        raise A.ConfigError(f'unknown resample filter {resample!r} (one of {_RESAMPLE})')
    eps, pct = 1e-3, 99
    depth_map = np.asarray(depth)
    valid = depth_map > eps
    disp = np.zeros_like(depth_map)
    disp[valid] = 1.0 / depth_map[valid]
    if valid.any():
        vmax = np.percentile(disp[valid], pct)
        disp = np.clip(disp, 0, vmax) / max(vmax, eps)
    u8 = (disp * 255).astype(np.uint8)
    return Image.fromarray(u8, 'L').convert('RGB').resize(tuple(size), table[resample])


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Depth cache
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def variant_hash(adapter: A.DatasetAdapter, seq: str, variant: A.DepthVariant) -> str:
    if variant.kind == 's1':
        return A.stable_hash(dict(variant=variant.id()), 12)
    return A.stable_hash(dict(variant=variant.id(), gt=adapter.gt_table(seq).gt_id), 12)


def cache_dir(adapter: A.DatasetAdapter, ref: A.FrameRef, variant: A.DepthVariant, cache_root: Path) -> Path:
    return Path(cache_root) / 'depth' / ref.ds / ref.seq / variant_hash(adapter, ref.seq, variant)


def cache_path(adapter: A.DatasetAdapter, ref: A.FrameRef, variant: A.DepthVariant, cache_root: Path) -> Path:
    return cache_dir(adapter, ref, variant, cache_root) / f'{int(ref.idx):06d}.npz'


def _scan_of(adapter: A.DatasetAdapter, ref: A.FrameRef) -> str:
    try:
        f = adapter.frame_table(ref.seq).frames[ref.idx]
    except (IndexError, KeyError):
        raise A.ProvenanceError(f'{ref.id()} is not a row of the frame table') from None
    return str(f.scan_path or '')


def _write_meta(d: Path, adapter: A.DatasetAdapter, ref: A.FrameRef, variant: A.DepthVariant) -> None:
    key = str(d)
    if key in _META_OK:
        return
    meta = dict(ds=ref.ds, seq=ref.seq, variant=variant.id(), kind=variant.kind,
                gt_id=None if variant.kind == 's1' else adapter.gt_table(ref.seq).gt_id)
    p = d / 'depth_meta.json'
    if p.exists():
        have = json.loads(p.read_text())
        if have != meta:
            raise A.ProvenanceError(f'{p}: cache provenance {have} differs from {meta}')
    else:
        d.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f'{p.name}.{os.getpid()}.{threading.get_ident()}.tmp')
        tmp.write_text(json.dumps(meta, indent=1))
        os.replace(tmp, p)
    _META_OK.add(key)


def _lru_get(k: str) -> Optional[np.ndarray]:
    with _LOCK:
        if k in _LRU:
            _LRU.move_to_end(k)
            return _LRU[k]
    return None


def _lru_put(k: str, v: np.ndarray) -> None:
    with _LOCK:
        old = _LRU.pop(k, None)
        if old is not None:
            _LRU_NBYTES[0] -= old.nbytes
        _LRU[k] = v
        _LRU_NBYTES[0] += v.nbytes
        while _LRU and (len(_LRU) > LRU_SIZE or _LRU_NBYTES[0] > LRU_BYTES) and next(iter(_LRU)) != k:
            _, dropped = _LRU.popitem(last=False)
            _LRU_NBYTES[0] -= dropped.nbytes


def read_cached(path: Path, scan: Optional[str] = None) -> np.ndarray:
    with np.load(path, allow_pickle=False) as z:
        d = z['depth']
        stored = str(z['scan']) if 'scan' in z.files else None
    if scan is not None and stored is not None and stored != scan:
        raise A.ProvenanceError(f'{path} was rendered from {stored}, the frame table now says {scan}')
    return d.astype(np.float32, copy=False)


def write_cached(path: Path, depth: np.ndarray, scan: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.stem}.{os.getpid()}.tmp.npz')
    np.savez_compressed(tmp, depth=np.asarray(depth, np.float32), scan=np.array(scan))
    os.replace(tmp, path)


def _check_scan_file(ref: A.FrameRef, scan: str) -> None:
    """A listed scan that exists with 0 bytes is a bundle placeholder (tools/bundle.setup), never data."""
    if scan:
        try:
            size = os.stat(scan).st_size
        except OSError:
            return                                # missing: the adapter's own reader raises
        if size == 0:
            raise OSError(f'{ref.id()}: scan {scan} has 0 bytes (a bundle listing placeholder, not a scan); the '
                          'depth npz must come with the bundle, it is never rendered from a placeholder')


def _render(adapter: A.DatasetAdapter, ref: A.FrameRef, variant: A.DepthVariant, path: Path, scan: str) -> np.ndarray:
    _check_scan_file(ref, scan)
    _write_meta(path.parent, adapter, ref, variant)
    d = np.asarray(adapter.render_depth(ref, variant), np.float32)
    calib = adapter.calib(variant.id())
    if d.shape != (calib.H, calib.W):
        raise A.ProvenanceError(f'{ref.id()}: rendered {d.shape} != pinhole {calib.H}x{calib.W}')
    write_cached(path, d, scan)
    return d


def get_depth(adapter: A.DatasetAdapter, ref: A.FrameRef, variant: A.DepthVariant, cache_root: Path) -> np.ndarray:
    """Compressed-npz cache {cache_root}/depth/{ds}/{seq}/{variant_hash}/{idx:06d}.npz + in-RAM LRU (400)."""
    path = cache_path(adapter, ref, variant, cache_root)
    k = str(path)
    hit = _lru_get(k)
    if hit is not None:
        return hit
    scan = _scan_of(adapter, ref)
    if path.exists():
        d = read_cached(path, scan)
    else:
        d = _render(adapter, ref, variant, path, scan)
    _lru_put(k, d)
    return d


def ensure_cached(adapter: A.DatasetAdapter, ref: A.FrameRef, variant: A.DepthVariant, cache_root: Path) -> Tuple[Path, bool]:
    """(npz path, rendered now): write the cache file when it is missing, without reading it back or filling the
    LRU (rr render workers and bundles render thousands of maps that this process never reads)."""
    path = cache_path(adapter, ref, variant, cache_root)
    if path.exists():
        return path, False
    _render(adapter, ref, variant, path, _scan_of(adapter, ref))
    return path, True


def clear_lru() -> None:
    with _LOCK:
        _LRU.clear()
        _LRU_NBYTES[0] = 0


def lru_stats() -> Dict[str, int]:
    with _LOCK:
        return dict(n=len(_LRU), bytes=int(_LRU_NBYTES[0]))


__all__ = ['project_zbuffer', 'edt_fill', 'depth_to_gray3ch', 'to_disparity_pil', 'get_depth', 'ensure_cached',
           'cache_path', 'cache_dir', 'variant_hash', 'read_cached', 'write_cached', 'clear_lru', 'lru_stats',
           'LRU_SIZE', 'LRU_BYTES']
