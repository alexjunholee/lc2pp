<div align="center">

<h1>LC2++</h1>
<h3>Geometry-Grounded Metric Localization via Cross-Modal Dense Matching</h3>

<p>
  <strong>Alex Junho Lee</strong><sup>1*</sup> &nbsp;·&nbsp;
  <strong>Hyungtae Lim</strong><sup>2</sup> &nbsp;·&nbsp;
  <strong>Hyeonwoo Yu</strong><sup>3</sup><br>
  <sub><sup>1</sup>Sookmyung Women's University &nbsp;&nbsp;·&nbsp;&nbsp; <sup>2</sup>MIT LIDS &nbsp;&nbsp;·&nbsp;&nbsp; <sup>3</sup>Sungkyunkwan University</sub>
</p>

<p>
  <a href="https://alexjunholee.github.io/lc2pp/"><img src="https://img.shields.io/badge/Project_Page-Live-007288?style=flat-square&labelColor=27272A" alt="Project Page"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-18181B?style=flat-square&labelColor=27272A" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-18181B?style=flat-square&labelColor=27272A" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.2%2B-18181B?style=flat-square&labelColor=27272A" alt="PyTorch 2.2+">
  <a href="https://github.com/alexjunholee/lc2pp/releases/tag/v1.0.0"><img src="https://img.shields.io/badge/Weights-v1.0.0%20(8%20LoRA)-059669?style=flat-square&labelColor=27272A" alt="Pretrained LoRA Weights"></a>
  <a href="https://github.com/alexjunholee/LC2_crossmatching"><img src="https://img.shields.io/badge/Prior%20Work-(LC)%C2%B2%20RA--L%202023-3F3F46?style=flat-square&labelColor=27272A" alt="Prior Work"></a>
</p>

<p>
  <a href="https://alexjunholee.github.io/lc2pp/">Project Page</a>
  &nbsp;&nbsp;•&nbsp;&nbsp;
  <a href="https://github.com/alexjunholee/lc2pp/releases/download/v1.0.0/lc2pp_demo_video.mp4">HD Video</a>
  &nbsp;&nbsp;•&nbsp;&nbsp;
  <a href="#architecture">Architecture</a>
  &nbsp;&nbsp;•&nbsp;&nbsp;
  <a href="#when-to-use-lc2">When to Use</a>
  &nbsp;&nbsp;•&nbsp;&nbsp;
  <a href="#quickstart">Quickstart</a>
  &nbsp;&nbsp;•&nbsp;&nbsp;
  <a href="#pretrained-weights">Weights</a>
  &nbsp;&nbsp;•&nbsp;&nbsp;
  <a href="#benchmarks">Benchmarks</a>
  &nbsp;&nbsp;•&nbsp;&nbsp;
  <a href="#citation">Citation</a>
</p>

<br>

<a href="https://github.com/alexjunholee/lc2pp/releases/download/v1.0.0/lc2pp_demo_video.mp4">
  <img src="assets/demo_preview.gif" width="100%" alt="LC2++ Real-World Cross-Modal 6-DoF Localization Demo">
</a>

<p>
  <sub>
    Full-database bidirectional 6-DoF localization across <strong>KITTI-360</strong> (urban C→L), <strong>VIVID++</strong> (cross-session L→C), <strong>Boreas Spring</strong> (5-month seasonal shift), and <strong>Boreas Winter</strong> (safe rejection under snowstorm).
    Click the animation above to view the <a href="https://github.com/alexjunholee/lc2pp/releases/download/v1.0.0/lc2pp_demo_video.mp4">1600×900 HD MP4 demo</a>.
  </sub>
</p>

</div>

---

**LC2++** extends [(LC)² (RA-L 2023)](https://github.com/alexjunholee/LC2_crossmatching) from cross-modal place recognition to **full-database, bidirectional 6-DoF metric localization with selective geometric verification**. Given a single camera image or LiDAR scan with **no GPS and no pose prior**, LC2++ returns either a geometrically verified map-frame 6-DoF pose or an explicit rejection — using **range-only** single-scan LiDAR projections (no LiDAR intensity calibration, textured meshes, or colored point clouds).

- **Bidirectional by design:** Localizes camera queries against LiDAR maps (**C→L**) and LiDAR queries against camera maps (**L→C**) via direction-aware 2D–3D ownership (no database depth required in L→C).
- **Zero-shot or lightweight 19 MB LoRA:** Works out-of-the-box with frozen DINOv3 ViT-B/16 (`VLAD-tm`), or adapts to a target map drive in ~6 min with a depth-branch LoRA adapter (`r=64, α=128`).
- **Geometric reranking & selective acceptance:** MINIMA-RoMa dense matching + P3P-RANSAC (`5 px`) rescues retrieval rank errors, while $s = \rho \cdot r_{\text{hi}} \ge 0.20$ refuses uncertain estimates before they corrupt downstream SLAM / PGO.
- **Fully reproducible:** Includes a 2-minute standalone demo (`demo/`), full benchmark harness (`lc2rerun/`), 8 pretrained LoRA adapters (`v1.0.0`), GPS-free VIVID++ GT metadata, and 121 CPU unit tests.

---

## Architecture

<p align="center">
  <img src="assets/pipeline_card.png" width="100%" alt="LC2++ Two-Stage Pipeline Architecture">
</p>

<br>

<p align="center">
  <img src="assets/showcase_gallery.png" width="100%" alt="Real Cross-Modal Localization Across Domains and Failure Boundaries">
</p>

---

## When to Use LC2++

| Where LC2++ Shines | Honest Operating Boundaries |
|---|---|
| **GPS-denied global 6-DoF relocalization** — full-database search with zero initial pose guess (kidnapped robot, session initialization). | **Heavy snowfall / dense airborne clutter** — snow corrupts query LiDAR projections (hitting L→C hardest); LC2++ refuses uncertain frames cleanly (`s < 0.20`) at lower recall. |
| **Range-only LiDAR maps** — requires only 3D geometry (no cross-sensor intensity normalization or RGB-colored point clouds). | **Requires calibrated sensors** — known camera intrinsics $K$ and camera–LiDAR extrinsic $T_{\text{cam}\leftarrow\text{lidar}}$ are required for metric 2D–3D reprojection. |
| **Heterogeneous robot fleets** — camera-only agents localize in LiDAR maps (**C→L**), and LiDAR agents localize in camera maps (**L→C**). | **Bounded by Top-$K$ recall** — Stage 2 verifies retrieved candidates; on visually aliased cross-session urban routes, route-adapted LoRA (or larger $K$) is strongly recommended. |
| **Safety-critical SLAM / PGO priors** — selective acceptance (`s ≥ 0.20`) yields 88–100% precision across most routes, blocking false loop closures. | **Relocalization latency (not 30 Hz tracking)** — cosine retrieval is `<10 ms`; Stage 2 takes `0.54 s` GPU + `1.45 s` CPU per candidate (**~7 s** at `K=10` with 10 CPU PnP workers). |

### Recommended Operating Settings

| Deployment Profile | Retrieval | Top-$K$ | Threshold $\tau$ | Fill $r_{\text{fill}}$ | Guidance |
|---|---|---:|---:|---:|---|
| **Zero-training out-of-the-box** | Frozen DINOv3 + `VLAD-tm` | `10` | `0.20` | `15 px` | No target training required; high precision on returned poses |
| **Best accuracy** *(map has RGB+LiDAR)* | **Depth-branch LoRA** (19 MB) | `10` | `0.20` | `15 px` | ~6 min on A100 (1,997 Boreas pairs); 500 pairs recover 54% of full KITTI-360 `0000` Acc@1@25m |
| **Zero-false-positive PGO loop closure** | LoRA or `VLAD-tm` | `10` | `0.25–0.30` | `15 px` | Maximum selectivity before pose-graph fusion |
| **High recall + robust backend (GNC/PCM)** | LoRA | `10–20` | `0.10–0.15` | `15 px` | Higher coverage when downstream solver rejects residual outliers |
| **Sparser 16–32 beam LiDAR** | LoRA recommended | `10` | `0.20` | `20–25 px` | Bridges wider vertical ring gaps (see [`docs/CUSTOM_ROBOT.md`](docs/CUSTOM_ROBOT.md)) |

---

## Quickstart

### Install & Verify

```bash
git clone https://github.com/alexjunholee/lc2pp.git && cd lc2pp
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124  # or CPU wheel
pip install -e ".[dev]"

# Pure-CPU unit test suite (121 tests, no dataset download required)
CUDA_VISIBLE_DEVICES= python3 -m pytest -q tests/
```

### Reproduce Full Paper Benchmarks (`KITTI-360`, `VIVID++`, `Boreas`)

```bash
# 1. Configure local dataset and MINIMA paths
cp configs/hosts/example.yaml configs/hosts/local.yaml

# 2. Download & SHA-256-verify all 8 pretrained LoRA adapters + VIVID++ cross-session GT v3
bash scripts/download_lora_weights.sh

# 3. Run the unified T-RO evaluation protocol (or set TRAIN_LORA=1 to train from scratch)
bash scripts/reproduce_paper.sh configs/hosts/local.yaml
```

<details>
<summary><strong>2-Minute Standalone Single-Query Demo (No Full Dataset Needed)</strong></summary>

Run the complete zero-shot **C→L** pipeline offline on a real KITTI-360 query (`frame 9750`) against 3 single-scan metric-depth map frames (verifies `0.232 m` translation error and `0.608°` rotation error):

```bash
cd demo
mkdir -p weights
curl -fL --retry 3 https://github.com/LSXI7/storage/releases/download/MINIMA/minima_roma.pth -o weights/minima_roma.pth
curl -fL --retry 3 https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth -o weights/dinov2_vitl14.pth
# Place Meta's raw DINOv3 ViT-B/16 checkpoint at weights/dinov3_vitb16.pth (see demo/README.md)
sha256sum -c WEIGHTS.sha256

pip install -r requirements.txt
python demo.py --device cpu --threads 4 --seed 0 --check expected.json
```

See [`demo/README.md`](demo/README.md) for exact DINOv3 download details and manifest hashes.

</details>

<details>
<summary><strong>Documentation & Custom Robot Deployment</strong></summary>

- [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) — Step-by-step T-RO benchmark reproduction, dataset layouts, ablation overlays (`configs/ablations/`), and measured runtime breakdown.
- [`docs/CUSTOM_ROBOT.md`](docs/CUSTOM_ROBOT.md) — Deploying LC2++ on your own camera–LiDAR robot (projection, EDT fill tuning for 16–128 beam LiDARs, threshold selection, custom dataset adapter).
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Codebase layout and the direction-aware 2D–3D lifting contract (C→L vs. L→C).

</details>

---

## Pretrained Weights

Hosted in [GitHub Release `v1.0.0`](https://github.com/alexjunholee/lc2pp/releases/tag/v1.0.0) and fetched automatically via `bash scripts/download_lora_weights.sh`:

| Asset | Contents | Size | SHA-256 |
|---|---|---:|---|
| [`lc2pp-lora-adapters-v1.0.tar.gz`](https://github.com/alexjunholee/lc2pp/releases/download/v1.0.0/lc2pp-lora-adapters-v1.0.tar.gz) | 8 PEFT LoRA adapters (`r=64, α=128`, 18.9 MB each): KITTI-360 `0000/0003/0007/0009/0010`, VIVID++ `campus_day1/city_day1`, Boreas `2020-11-26-13-58` | 134 MB | `45980774382b...` |
| [`lc2pp-vivid-gt-v3.tar.gz`](https://github.com/alexjunholee/lc2pp/releases/download/v1.0.0/lc2pp-vivid-gt-v3.tar.gz) | GPS-free VIVID++ cross-session GT (`xsession_gt_v3.json`) & camera–LiDAR clock fit (`clocks.json`) | 3.5 MB | `102dbb5b5e27...` |
| [`lc2pp_demo_video.mp4`](https://github.com/alexjunholee/lc2pp/releases/download/v1.0.0/lc2pp_demo_video.mp4) | 1600×900 24 fps real-trajectory showcase (KITTI-360, VIVID++ L→C, Boreas Spring & Winter) | 11.2 MB | `cfde7f7686aa...` |

> **Base weights:** LoRA adapters contain only first-party low-rank deltas. Upstream [DINOv3 ViT-B/16](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/) and [MINIMA-RoMa](https://github.com/LSXI7/MINIMA) weights must be obtained under their respective licenses.

---

## Benchmarks

Summary of key IEEE T-RO results under the unified single-scan protocol (`configs/protocol_20261017.yaml`, `K=10`, selection by $\arg\max \eta$, acceptance at $s \ge 0.20$):

| Dataset & Split | Dir. | Retr. `@5m` | +PnP `@5m` | +Verif. `<5m` kf | 6-DoF `(5m, 10°)` | Correct Mean RTE / RRE |
|---|---|---:|---:|---:|---:|---:|
| **KITTI-360 `0000`** (LoRA) | C→L | 39.6% | 66.4% | **99.0%** | **99.5%** *(207 ret.)* | **0.219 m / 1.44°** |
| **KITTI-360 `0009`** (LoRA) | C→L | 54.2% | 67.2% | **98.9%** | **100.0%** *(263 ret.)* | **0.177 m / 0.59°** |
| **KITTI-360 `0009`** (LoRA) | L→C | 43.0% | 61.1% | **99.6%** | **100.0%** *(241 ret.)* | **0.163 m / 0.52°** |
| **VIVID++ `campus_day2`** (x-session, LoRA) | C→L | 65.0% | 73.0% | **92.2%** | **87.0%** *(154 ret.)* | *98.7% @ s ≥ 0.30* |
| **VIVID++ `campus_val1`** (x-session, LoRA) | L→C | 57.5% | 79.5% | **90.6%** | — | — |
| **Boreas 4-Season** (Nov map, LoRA, 8 pairs) | C↔L | 3.5–30.0% | 10.0–50.0% | **79.3–100%** *(234 ret.)* | **88.9–100%** *(93.1–97.1% C→L)* | 4.29 m median map spacing |

---

## Roadmap

- [x] Standalone offline single-query C→L demo with expected-output verification (`demo/`)
- [x] Full modular training, depth rendering, retrieval (`VLAD-tm` & LoRA), dense matching, P3P-RANSAC, and evaluation harness (`lc2rerun/`)
- [x] All 8 pretrained LoRA adapters + GPS-free VIVID++ GT v3 (`v1.0.0` release)
- [x] Real-trajectory multi-dataset demo GIF & 1600×900 HD MP4 showcase
- [x] Pure-CPU unit tests (`121` passing) & MIT License
- [ ] Lightweight single-command CLI for custom RGB + `.pcd`/`.bin` pairs (`scripts/localize_pair.py`)
- [ ] ROS 2 wrapper node for live global relocalization & asynchronous loop-closure priors
- [ ] FP16 / TensorRT matcher backend for sub-second Top-$K$ verification
- [ ] Cross-modal matchability estimator to predict localization reliability prior to dense matching

---

## Citation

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

First-party LC2++ code is released under the **[MIT License](LICENSE)**. Third-party runtimes, weights, and sample data retain their original licenses; see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and [`licenses/`](licenses/). Built with [DINOv3](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/), [MINIMA](https://github.com/LSXI7/MINIMA), [RoMa](https://github.com/Parskatt/RoMa), [KITTI-360](https://www.cvlibs.net/datasets/kitti-360/), [VIVID++](https://vision.kaist.ac.kr/vivid/), and [Boreas](https://www.boreas.utias.utoronto.ca/).
