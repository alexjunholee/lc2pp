# Reproducing the IEEE T-RO Paper Benchmarks

This guide walks through reproducing the full benchmark tables (**Tables II, III, and V**) and ablations in:

> **LC2++: Geometry-Grounded Metric Localization via Cross-Modal Dense Matching**  
> Alex Junho Lee, Hyungtae Lim, and Hyeonwoo Yu

For a fast, single-query sanity check without downloading full datasets, see [`demo/README.md`](../demo/README.md).

---

## 1. Environment & Upstream Weights

```bash
python3 -m venv .venv
source .venv/bin/activate
# Install PyTorch matching your CUDA runtime first, e.g.:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -e ".[dev]"
```

Run the pure-CPU unit test suite (requires no dataset downloads):

```bash
CUDA_VISIBLE_DEVICES= python3 -m pytest -q tests/
```

### Required External Dependencies

1. **DINOv3 ViT-B/16 (`facebook/dinov3-vitb16-pretrain-lvd1689m`):**
   Request access from [Meta DINOv3](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/) / Hugging Face and authenticate with `huggingface-cli login` (or point `roots.hf_model` to a local snapshot).
2. **MINIMA-RoMa:**
   Clone upstream [LSXI7/MINIMA](https://github.com/LSXI7/MINIMA), download its `minima_roma.pth` and DINOv2 ViT-L/14 weights per upstream instructions, and set `roots.minima` in `configs/hosts/local.yaml`.
3. **Pretrained LC2++ LoRA Adapters & VIVID++ Cross-Session GT (optional — saves ~2 hours of training):**
   ```bash
   bash scripts/download_lora_weights.sh
   ```
   This downloads and SHA-256-verifies:
   - `lc2pp-lora-adapters-v1.0.tar.gz` (8 PEFT LoRA adapters, rank $r=64, \alpha=128$, 134 MB total):
     - KITTI-360: `0000`, `0003`, `0007`, `0009`, `0010`
     - VIVID++: `campus_day1`, `city_day1`
     - Boreas: `boreas-2020-11-26-13-58` (November map drive)
   - `lc2pp-vivid-gt-v3.tar.gz` (GPS-free cross-session ground truth `xsession_gt_v3.json` + clock calibration `clocks.json`, 3.5 MB).

---

## 2. Dataset Layouts

Copy the host template and set your local paths:

```bash
cp configs/hosts/example.yaml configs/hosts/local.yaml
```

### KITTI-360 (`roots.kitti`, `roots.kitti_rect_rgb`)
Download `data_2d_raw` (perspective `image_00`), `data_3d_raw` (`velodyne_points`), `calibration`, and `data_poses` for drives `0000`, `0003`, `0007`, `0009`, `0010`.
- `protocol_20261017.yaml` evaluates rectified color `image_00` (`kitti360.camera: image_00_rect_rgb`). If your copy only has grayscale `data_rect`, generate rectified color images using:
  ```bash
  KITTI360_ROOT=/path/to/KITTI-360 KITTI360_RECT_RGB_ROOT=/path/to/KITTI-360-rect-rgb \
    python3 -m lc2rerun.tools.kitti_rect_rgb all
  ```
- Subsampling: every 5th synchronized frame; chronological 80/20 split (`train_frac: 0.8`), with all database frames retained and the final 20% evaluated as queries (`422 / 41 / 116 / 530 / 122`).

### VIVID++ Driving (`roots.vivid`, `roots.vivid_calib`)
Download `campus_day1` (map/train), `campus_val1`, `campus_day2`, `city_day1` (map/train), `city_val1`, `city_val2` along with `calibration/driving_results/rgblidar.yaml`.
- Cross-session evaluation matches queries from `campus_val1`, `campus_day2` against the `campus_day1` map, and `city_val1`, `city_val2` against the `city_day1` map (`200` uniformly sampled queries per sequence, `seed: 46`).
- GPS-free alignment & camera-LiDAR clock calibration are supplied via `configs/vivid_clocks.json` and `work/gt_vivid_v3/xsession_gt_v3.json` (from `scripts/download_lora_weights.sh`).

### Boreas (`roots.boreas`)
Download the five seasonal drives with camera, LiDAR, calibration, and Applanix poses:
- Map & LoRA training drive: `boreas-2020-11-26-13-58` (`db_lidar_stride: 5` -> `1,997` database keyframes)
- Seasonal query drives (`200` route-uniform queries each):
  - Winter: `boreas-2021-01-26-11-22`
  - Spring: `boreas-2021-04-29-15-55`
  - Summer: `boreas-2021-08-05-13-34`
  - Fall: `boreas-2021-11-02-11-16`

---

## 3. Running the Pipeline

### End-to-end driver

```bash
# Using pretrained LoRA checkpoints:
bash scripts/reproduce_paper.sh configs/hosts/local.yaml

# Or training all 8 LoRA adapters from scratch (30 epochs, AdamW lr=3e-4):
TRAIN_LORA=1 bash scripts/reproduce_paper.sh configs/hosts/local.yaml
```

### Step-by-step per dataset (e.g., KITTI-360 only)

```bash
CFG="--config configs/protocol_20261017.yaml configs/hosts/local.yaml"

# 1. Index frames, poses, and query/database splits
python3 -m lc2rerun.cli frames $CFG --dataset kitti360

# 2. Render single-scan metric depth maps (0.5–80 m, 15 px EDT fill)
python3 -m lc2rerun.cli render $CFG --dataset kitti360 --procs 8

# 3. Train LoRA adapters (skip if downloaded via scripts/download_lora_weights.sh)
python3 -m lc2rerun.cli train-lora $CFG --dataset kitti360

# 4. Global retrieval (ZS-CLS, ZS-VLADtm, LoRA-CLS) -> Top-10 candidates
python3 -m lc2rerun.cli retrieve $CFG --dataset kitti360

# 5. Plan & run dense matching + P3P-RANSAC (can be sharded across multiple GPUs)
python3 -m lc2rerun.cli plan $CFG --shards 1
python3 -m lc2rerun.cli match $CFG --plan <PLAN_ID> --shard 0/1

# 6. Compute Tables II, III, and V metrics (selection = argmax inliers, accept s >= 0.20)
python3 -m lc2rerun.cli report $CFG --final
```

---

## 4. Paper Ablations

Overlays in `configs/ablations/` reproduce the paper's sensitivity studies on top of `configs/protocol_20261017.yaml`:

| Ablation | Configs |
|---|---|
| Top-$K$ candidate sweep ($K \in \{1,5,10,20,50\}$) | `configs/protocol_20261017_k50.yaml`, `configs/ablations/abl_k50zs_20261019.yaml` |
| Depth EDT fill radius ($r \in \{0,5,10,15,20,25,30\}$ px) | `configs/ablations/abl_fill_r*_20261019.yaml` |
| Few-shot LoRA data efficiency ($10$–$1000$ pairs) | `configs/ablations/abl_fs*_20261019.yaml` |
| Cross-sequence LoRA transfer | `configs/ablations/abl_xfer_20261019.yaml` |

---

## 5. Hardware & Runtime Reference

- **Measured on RTX 4070 Ti Super (16 GB VRAM) / A100 (40 GB) (see Paper Section V-F):**
  - Global cosine-similarity search over precomputed descriptors: `< 10 ms` per query
  - LoRA training: ~6 min on an A100 GPU for Boreas (`1,997` paired observations, 30 epochs, batch size 32)
  - Per-candidate geometric verification: `0.54 s` MINIMA-RoMa (GPU) + `1.45 s` P3P-RANSAC (single CPU core) → `~20 s` sequentially at `K=10`, or **`~7 s`** with 10 parallel CPU PnP workers alongside GPU matching (`K=5` halves sequential latency to `~10 s`)
  - Full 3-dataset evaluation (`11,324` query-direction-setting runs x `K=10`) is sharded cleanly via `--shards N` and `rr match --shard i/N`.
