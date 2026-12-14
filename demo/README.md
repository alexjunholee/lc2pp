# LC2++ Single-Query Localization Demo

**Authors:** Alex Junho Lee, Hyungtae Lim, and Hyeonwoo Yu

## Overview

This self-contained `demo/` directory lets you verify the zero-shot
camera-to-LiDAR (C→L) inference path offline on one rectified camera query and
three single-scan LiDAR map entries from KITTI-360 (`frame 9750`). It runs
frozen DINOv3 retrieval, MINIMA-RoMa dense matching, depth-supported
P3P-RANSAC, candidate selection, and pose acceptance locally. Run commands
below from inside `demo/` (`cd demo`).

For full multi-dataset training/evaluation (`KITTI-360`, `VIVID++`, `Boreas`),
pretrained LoRA adapters, and custom robot guides, see the
[root README](../README.md) and [`docs/REPRODUCIBILITY.md`](../docs/REPRODUCIBILITY.md).

## Obtain the weights

The required weights total 2,006,085,137 bytes (about 2.01 GB). From the
repository root, download the two ungated checkpoints:

```sh
mkdir -p weights
curl -fL --retry 3 https://github.com/LSXI7/storage/releases/download/MINIMA/minima_roma.pth -o weights/minima_roma.pth
curl -fL --retry 3 https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth -o weights/dinov2_vitl14.pth
```

For DINOv3, follow the official
[Meta access procedure](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/).
After obtaining access, download the **raw Meta PyTorch checkpoint for
DINOv3 ViT-B/16 pretrained on LVD-1689M** and place it at:

```text
weights/dinov3_vitb16.pth
```

Do not substitute a ViT-S/L checkpoint, a Hugging Face `model.safetensors` file,
or a Transformers checkpoint directory: the loader expects the raw ViT-B/16
state dictionary. Keep any access tokens and recipient-specific download URLs
private; do not add them to this repository.

Check all three files before running:

```sh
sha256sum -c WEIGHTS.sha256
```

The model licenses and upstream sources are recorded in
`THIRD_PARTY_NOTICES.md` and `licenses/`. Downloading the weights does not
change their separate license terms.

## Install and run

Use Python 3.10 with virtual-environment support and allow at least 12 GB of
free RAM. For a CPU installation:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python demo.py --device cpu --threads 4 --seed 0 --check expected.json
```

The example was verified in a fresh Python 3.10.12 environment with
PyTorch 2.9.1+cpu, torchvision 0.24.1+cpu, and the pinned dependencies above.
Using four CPU threads and seed 0, it ran in about 2 minutes 31 seconds and
peaked at approximately 9 GB of process memory.
Package installation and obtaining weights need internet access. Once these
are present, inference uses only local files: it does not download models,
access the original dataset, or import another research workspace.
CUDA execution is available through `--device cuda`, but is not the validated
reference configuration.

The command writes `output.json` with retrieval ranking, candidate inlier
counts and verification scores, the selected candidate, and either a map-frame
pose or rejection. The example selects frame 9750 from retrieval rank 2 and
returns a pose with 0.232 m translation error and 0.608 degree rotation error.
`--check` compares the supplied expected subset, excludes runtime, and uses
absolute tolerance 0.001 for numerical values.

## Files

- `demo.py`: the application code, unchanged from the validated local example.
- `sample/`: one camera image, three metric-depth maps, calibration, and poses.
- `vendor/romatch/`: RoMa inference source, without its datasets, training loop,
  benchmarks, or checkpoint-management utilities.
- `expected.json`: the reference output subset.
- `requirements.txt`: pinned direct runtime dependencies.
- `WEIGHTS.sha256`: hashes of the three externally obtained checkpoints.
- `MANIFEST.json`: sizes/hashes of distributed files and required external weights.
- `licenses/` and `THIRD_PARTY_NOTICES.md`: source and model/data terms.

## Example settings and scope

The depth branch uses frozen DINOv3 ViT-B/16 without a LoRA adapter. Retrieval
searches the three supplied map entries and passes the top two to the matcher.
P3P-RANSAC uses 10,000 iterations, a 5-pixel reprojection threshold, and
confidence 0.999. Matches require metric depth between 0.1 and 30 m; a valid
hypothesis needs at least 10 such matches and 6 inliers.

Candidate selection uses the largest PnP inlier count. Acceptance then uses
`score = inlier_ratio * fraction(matcher_confidence >= 0.95)`, with threshold
0.20. PnP estimates the database-camera-to-query-camera transform. The returned
world pose is `T_world_database @ inverse(T_query_from_database)`.
Database poses define the map frame; the query reference pose is used only to
report error.

This single-query execution example has a three-entry database. As in the main
paper, its single-scan metric-depth inputs also supply the rendered
inverse-depth appearances for retrieval and matching, while the main paper
evaluates larger full-sequence databases. This example does not reproduce the
aggregate benchmark tables.
The supplied camera image is stored as grayscale in the source rectified-image
directory and is converted to three channels before inference.

## Source and use

Sample provenance and processing are recorded in `sample/metadata.json`.
The sample is derived from KITTI-360, by Yiyi Liao, Jun Xie, and Andreas Geiger,
under CC BY-NC-SA 3.0. See the dataset's registration/use requirements and the
separate model terms in `THIRD_PARTY_NOTICES.md` before redistribution.
First-party `demo.py` is licensed under the repository [MIT License](../LICENSE);
third-party materials retain their existing terms in
[`../THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md).
