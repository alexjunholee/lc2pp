# LC2++: Geometry-Grounded Metric Localization via Cross-Modal Dense Matching

<p align="center">
  <strong>Alex Junho Lee<sup>1*</sup>, Hyungtae Lim<sup>2</sup>, and Hyeonwoo Yu<sup>3</sup></strong><br>
  <sup>1</sup>Sookmyung Women's University &nbsp;·&nbsp; <sup>2</sup>MIT LIDS &nbsp;·&nbsp; <sup>3</sup>Sungkyunkwan University
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C.svg" alt="PyTorch 2.2+">
  <a href="https://github.com/alexjunholee/lc2pp/releases/tag/v1.0.0"><img src="https://img.shields.io/badge/Weights-LoRA%20v1.0.0-10B981.svg" alt="Pretrained LoRA Weights"></a>
  <a href="https://github.com/alexjunholee/LC2_crossmatching"><img src="https://img.shields.io/badge/Prior%20Work-(LC)%C2%B2%20RA--L%202023-64748B.svg" alt="Prior Work: (LC)^2 RA-L 2023"></a>
</p>

<p align="center">
  <img src="assets/demo_preview.gif" width="96%" alt="LC2++ Real Multi-Dataset Localization Demo">
</p>

<p align="center">
  <em>Real full-database 6-DoF localization across KITTI-360 (urban C→L), VIVID++ (cross-session bidirectional L→C), Boreas Spring (5-month seasonal shift), and Boreas Winter snowstorm (safe rejection at τ = 0.20).</em><br>
  🎬 <a href="https://github.com/alexjunholee/lc2pp/releases/download/v1.0.0/lc2pp_demo_video.mp4"><strong>Download Full HD Demo Video (1600×896 MP4, 4.7 MB)</strong></a>
</p>

---

## Overview

**LC2++** extends [(LC)² (RA-L 2023)](https://github.com/alexjunholee/LC2_crossmatching) from cross-modal place recognition to **full-database, bidirectional 6-DoF metric localization with selective pose verification** between cameras and LiDARs — using **range-only** single-scan LiDAR projections (no LiDAR intensity calibration, textured 3D meshes, or RGB-colored point clouds).

Given a single camera image or LiDAR scan with **no GPS or prior pose**, LC2++ converts the query into either a **geometrically verified map-frame 6-DoF pose** or an explicit **rejection**:

1. **Range-Only Projection:** Single observation-time LiDAR scans are projected into the camera plane with nearest-neighbor Euclidean Distance Transform (EDT) fill (`15 px`) to produce both normalized disparity images (for vision models) and full-resolution metric depth (for 3D lifting).
2. **Stage 1 — Global Retrieval:** Frozen DINOv3 ViT-B/16 with **VLAD-tm** (zero-shot) or a lightweight **19 MB depth-branch LoRA adapter** (`r=64, α=128`, frozen RGB teacher) retrieves the Top-$K$ (`K=10`) map candidates.
3. **Stage 2 — Dense Matching & Direction-Aware P3P-RANSAC:** **MINIMA-RoMa** estimates dense cross-modal pixel correspondences. **C→L** lifts database LiDAR depth against query RGB pixels; **L→C** lifts query LiDAR depth against database RGB pixels (requiring no database depth). P3P-RANSAC (`5 px` reprojection threshold) recovers a 6-DoF hypothesis per candidate.
4. **Selection & Selective Acceptance:** Candidate selection picks the hypothesis with maximum PnP inlier count ($\eta$), and acceptance applies a normalized geometric verification score $s = \rho \cdot r_{\text{hi}} \ge 0.20$ to refuse unreliable estimates before downstream pose-graph fusion.

<p align="center">
  <img src="assets/teaser.png" width="48%" alt="LC2++ Bidirectional Cross-Modal Formulation">
  &nbsp;
  <img src="assets/pipeline.png" width="48%" alt="LC2++ Two-Stage Pipeline">
</p>

---

## When to Use LC2++ (Practical Guide & Limitations)

This repository is built not only to reproduce our IEEE T-RO paper, but also to help robotics engineers decide whether LC2++ fits their deployment scenario.

### Where LC2++ Works Best
- **GPS-denied global 6-DoF relocalization / kidnapped-robot recovery:** Full-database search with zero initial pose guess.
- **Range-only LiDAR maps:** Works directly with geometric LiDAR scans (no intensity normalization across sensors, no photometric coloring of point clouds).
- **Heterogeneous / multi-robot fleet maps:** Localize a camera-only agent against an existing LiDAR map (**C→L**) or a LiDAR agent against an existing camera map (**L→C**).
- **Cross-session & seasonal appearance shifts:** When global retrieval ranks the right keyframe at Rank 2–10 due to foliage, illumination, or viewpoint changes, Stage-2 P3P-RANSAC reranking routinely rescues it to decimeter-level accuracy.
- **Safety-critical SLAM loop closure / PGO:** Selective acceptance (`s >= 0.20`) prioritizes precision (88–100% across most benchmarks), preventing catastrophic false loop closures from corrupting a pose graph.

### Known Limitations & When to Be Cautious
- **Severe snowfall / dense airborne precipitation (e.g., Boreas Winter snowstorm):** Airborne snowflakes corrupt LiDAR depth projections directly. In **L→C**, query-side snow clutter degrades both retrieval and 3D lifting (`3.5%` retrieval, `4` returned poses vs. `22–54` in spring–fall), while **C→L** holds up better against a clean reference LiDAR map. LC2++ handles this honestly by **rejecting** uncertain frames (`s < 0.20`) rather than emitting bad poses.
- **Requires calibrated intrinsics and camera–LiDAR extrinsics:** Camera intrinsics $K$ and rigid extrinsic $T_{\text{cam}\leftarrow\text{lidar}}$ must be known; large calibration errors reduce P3P inlier support.
- **Bounded by Top-$K$ candidate availability:** Stage 2 can only verify candidates retrieved in Top-$K$. On perceptually aliased cross-session urban corridors (e.g., VIVID++ `city_val2`), zero-shot retrieval struggles and route-adapted LoRA (or larger $K$) is strongly recommended.
- **Latency profile (periodic relocalization / loop closure, not frame-rate odometry):** On an RTX 4070 Ti Super, cosine-similarity retrieval takes `< 10 ms`, while per-candidate MINIMA-RoMa GPU matching takes `0.54 s` and single-core CPU P3P-RANSAC takes `1.45 s` (~20 s sequentially at `K=10`, reduced to **~7 s** with 10 parallel CPU PnP workers alongside GPU matching). Use LC2++ for global initialization, kidnapped-robot recovery, and asynchronous loop-closure verification rather than frame-rate tracking.

### Recommended Operating Settings

| Scenario | Retrieval Mode | Top-$K$ | Acceptance Threshold $\tau$ | Depth Fill $r_{\text{fill}}$ | Notes |
|---|---|---|---|---|---|
| **Zero-training deployment** | Frozen DINOv3 + **VLAD-tm** | `10` | `0.20` | `15 px` | No training pairs required; strong precision on returned poses |
| **Best accuracy (map has synced RGB+LiDAR)** | **Depth-branch LoRA** (19 MB, 30 ep) | `10` | `0.20` | `15 px` | ~6 min on A100 (1,997 Boreas pairs); 500 pairs already recover 54% of full KITTI-360 0000 Acc@1@25m |
| **Zero-false-positive SLAM PGO priors** | LoRA or VLAD-tm | `10` | `0.25 – 0.30` | `15 px` | Stricter selectivity; near-100% pose precision |
| **High-recall + robust backend (GNC/PCM)** | LoRA | `10 – 20` | `0.10 – 0.15` | `15 px` | Higher coverage when downstream solver handles residual outliers |
| **Sparser 16–32 beam LiDAR** | LoRA recommended | `10` | `0.20` | `20 – 25 px` | Bridges wider vertical ring gaps (see [`docs/CUSTOM_ROBOT.md`](docs/CUSTOM_ROBOT.md)) |

---

## Paper Benchmark Highlights

All numbers below match the IEEE T-RO manuscript under the unified single-scan protocol (`configs/protocol_20261017.yaml`, `K=10`, selection by `argmax η`, acceptance at `s >= 0.20`):

| Dataset & Setting | Direction | Retrieval Acc@1@5m | +PnP Acc@1@5m | +Verif. Precision (`<5 m` kf) | 6-DoF Pose Precision `(5 m, 10°)` | Correct Mean RTE / RRE |
|---|---|---:|---:|---:|---:|---:|
| **KITTI-360 `0000`** (LoRA) | C→L | 39.6% | 66.4% | **99.0%** | **99.5%** (207 ret.) | **0.219 m / 1.44°** |
| **KITTI-360 `0009`** (LoRA) | C→L | 54.2% | 67.2% | **98.9%** | **100.0%** (263 ret.) | **0.177 m / 0.59°** |
| **KITTI-360 `0009`** (LoRA) | L→C | 43.0% | 61.1% | **99.6%** | **100.0%** (241 ret.) | **0.163 m / 0.52°** |
| **VIVID++ `campus_day2`** (cross-session, LoRA) | C→L | 65.0% | 73.0% | **92.2%** | **87.0%** (154 ret.) | — *(98.7% @ s≥0.30)* |
| **VIVID++ `campus_val1`** (cross-session, LoRA) | L→C | 57.5% | 79.5% | **90.6%** | — | — |
| **Boreas 4-Season** (Nov map, LoRA, 8 pairs) | C→L & L→C | 3.5–30.0% | 10.0–50.0% | **79.3–100%** (234 ret.) | **88.9–100%** (93.1–97.1% C→L) | 4.29 m median map spacing |

<p align="center">
  <img src="assets/matches.png" width="49%" alt="Cross-Modal Dense Correspondences">
  &nbsp;
  <img src="assets/bev_summary.png" width="47%" alt="BEV Localization Summary">
</p>

---

## Quickstart

### Option A: 2-Minute Standalone Single-Query Demo (No Full Dataset Needed)

Verify the full zero-shot **C→L** pipeline offline on a real KITTI-360 query (`frame 9750`) against a 3-entry single-scan metric-depth map (verifies `0.232 m` translation error and `0.608°` rotation error):

```bash
git clone https://github.com/alexjunholee/lc2pp.git
cd lc2pp/demo

# 1. Obtain the three upstream checkpoints (see demo/README.md for exact DINOv3 instructions)
mkdir -p weights
curl -fL --retry 3 https://github.com/LSXI7/storage/releases/download/MINIMA/minima_roma.pth -o weights/minima_roma.pth
curl -fL --retry 3 https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth -o weights/dinov2_vitl14.pth
# Place Meta's raw DINOv3 ViT-B/16 checkpoint at weights/dinov3_vitb16.pth, then verify:
sha256sum -c WEIGHTS.sha256

# 2. Install & run (CPU reference or --device cuda)
python3 -m venv .venv && source .venv/bin/activate
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu || \
  pip install torch torchvision
pip install -r requirements.txt
python demo.py --device cpu --threads 4 --seed 0 --check expected.json
```

See [`demo/README.md`](demo/README.md) for full details and SHA-256 checksums.

---

### Option B: Full Benchmark Reproduction & Training (`lc2rerun`)

```bash
git clone https://github.com/alexjunholee/lc2pp.git
cd lc2pp
python3 -m venv .venv && source .venv/bin/activate
# Install PyTorch for your CUDA version first (https://pytorch.org/get-started/locally/)
pip install -e ".[dev]"

# Verify installation with the pure-CPU unit test suite (no dataset download required)
CUDA_VISIBLE_DEVICES= python3 -m pytest -q tests/
```

1. **Configure dataset and MINIMA paths:**
   ```bash
   cp configs/hosts/example.yaml configs/hosts/local.yaml
   # Edit configs/hosts/local.yaml with your paths to KITTI-360, VIVID++, Boreas, and MINIMA
   ```
2. **Download pretrained LoRA adapters (134 MB) & VIVID++ cross-session GT (3.5 MB):**
   ```bash
   bash scripts/download_lora_weights.sh
   ```
3. **Run the unified T-RO evaluation protocol (Tables II, III, V):**
   ```bash
   # Evaluate with pretrained LoRA weights:
   bash scripts/reproduce_paper.sh configs/hosts/local.yaml

   # Or retrain all 8 LoRA adapters from scratch (30 epochs, AdamW lr=3e-4):
   TRAIN_LORA=1 bash scripts/reproduce_paper.sh configs/hosts/local.yaml
   ```

For dataset directory layouts, per-step CLI commands (`frames`, `render`, `train-lora`, `retrieve`, `plan`, `match`, `report`), ablation overlays (`configs/ablations/`), and hardware runtime budgets, see **[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md)**.

---

## Pretrained Weights & Release Assets (`v1.0.0`)

All 8 paper LoRA adapters (depth-branch PEFT adapters, rank $r=64, \alpha=128$, 18.9 MB each) and GPS-free VIVID++ cross-session ground-truth metadata are hosted in [GitHub Release `v1.0.0`](https://github.com/alexjunholee/lc2pp/releases/tag/v1.0.0) and automatically verified via `scripts/download_lora_weights.sh`:

| Release Asset | Contents | Size | SHA-256 (prefix) |
|---|---|---:|---|
| [`lc2pp-lora-adapters-v1.0.tar.gz`](https://github.com/alexjunholee/lc2pp/releases/download/v1.0.0/lc2pp-lora-adapters-v1.0.tar.gz) | 8 LoRA adapters: KITTI-360 (`0000`, `0003`, `0007`, `0009`, `0010`), VIVID++ (`campus_day1`, `city_day1`), Boreas (`2020-11-26-13-58`) | 134 MB | `45980774382b...` |
| [`lc2pp-vivid-gt-v3.tar.gz`](https://github.com/alexjunholee/lc2pp/releases/download/v1.0.0/lc2pp-vivid-gt-v3.tar.gz) | GPS-free VIVID++ cross-session GT (`xsession_gt_v3.json`) + camera-LiDAR clock calibration (`clocks.json`) | 3.5 MB | `102dbb5b5e27...` |
| [`lc2pp_demo_video.mp4`](https://github.com/alexjunholee/lc2pp/releases/download/v1.0.0/lc2pp_demo_video.mp4) | Full HD multi-dataset localization showcase (KITTI-360, VIVID++ L→C, Boreas Spring & Winter) | 4.7 MB | `5568d7c86dfc...` |

> **Note on base weights:** Pretrained LoRA adapters contain only first-party low-rank weight deltas. You must still obtain upstream [DINOv3 ViT-B/16](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/) and [MINIMA-RoMa](https://github.com/LSXI7/MINIMA) under their respective licenses.

---

## Documentation & Custom Robot Deployment

- **[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md)** — Full step-by-step T-RO benchmark reproduction, dataset layouts, and ablation overlays.
- **[`docs/CUSTOM_ROBOT.md`](docs/CUSTOM_ROBOT.md)** — How to run LC2++ on your own camera–LiDAR platform (projection, EDT fill tuning for 16–128 beam LiDARs, threshold tuning, writing a custom dataset adapter).
- **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)** — Package map and the direction-aware 2D–3D lifting geometry contract (C→L vs. L→C).
- **[`demo/README.md`](demo/README.md)** — Standalone offline single-query verification demo.

---

## Roadmap / TODO

- [x] Standalone offline single-query C→L demo with deterministic expected-output check (`demo/`)
- [x] Full modular training, depth rendering, retrieval (VLAD-tm & LoRA), dense matching, P3P-RANSAC, and evaluation harness (`lc2rerun/`)
- [x] Pretrained LoRA adapters for all 8 KITTI-360 / VIVID++ / Boreas map drives (`v1.0.0` release)
- [x] GPS-free VIVID++ cross-session ground-truth metadata & camera–LiDAR clock calibration (`configs/vivid_clocks.json`, `v1.0.0` release)
- [x] Multi-dataset real localization demo GIF & Full HD MP4 showcase
- [x] Pure-CPU unit test suite (`tests/`, 121 tests) & MIT open-source license
- [ ] Lightweight single-command inference script for custom RGB + `.pcd`/`.bin` pairs (`scripts/localize_pair.py`)
- [ ] ROS 2 wrapper node for live global relocalization & asynchronous loop-closure priors
- [ ] Faster matcher backends / FP16 & TensorRT export for sub-second Top-$K$ verification
- [ ] Cross-modal matchability / pre-verification confidence estimator to predict reliable localization regions before matching

---

## Citation

If you find LC2++ useful in your research, please cite our work (and the preceding [(LC)²](https://github.com/alexjunholee/LC2_crossmatching) RA-L 2023 paper):

```bibtex
@article{lee2026lc2pp,
  author  = {Lee, Alex Junho and Lim, Hyungtae and Yu, Hyeonwoo},
  title   = {{LC2++}: Geometry-Grounded Metric Localization via Cross-Modal Dense Matching},
  journal = {IEEE Transactions on Robotics (T-RO)},
  year    = {2026},
  note    = {Preprint / Under Review}
}

@article{lee2023lc2,
  author  = {Lee, Alex Junho and Song, Seungwon and Lim, Hyungtae and Lee, Woojoo and Myung, Hyun},
  title   = {{(LC)$^{2}$}: {LiDAR}-Camera Loop Constraints for Cross-Modal Place Recognition},
  journal = {IEEE Robotics and Automation Letters},
  volume  = {8},
  number  = {6},
  pages   = {3589--3596},
  year    = {2023}
}
```

## License & Acknowledgments

First-party source code in this repository is released under the **[MIT License](LICENSE)**. Third-party model runtimes, weights, and sample data retain their original licenses; see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and [`licenses/`](licenses/).

We thank the authors of [DINOv3](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/), [MINIMA](https://github.com/LSXI7/MINIMA), [RoMa](https://github.com/Parskatt/RoMa), [KITTI-360](https://www.cvlibs.net/datasets/kitti-360/), [VIVID++](https://vision.kaist.ac.kr/vivid/), and [Boreas](https://www.boreas.utias.utoronto.ca/) for making their models and datasets available.
