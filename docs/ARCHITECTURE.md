# Codebase Architecture & Geometric Contract

## Package Layout

```text
lc2pp/
├── demo/                       # Self-contained single-query C->L quickstart (CPU/CUDA)
│   ├── demo.py                 # Standalone inference + expected-output verifier
│   ├── sample/                 # 1 KITTI-360 query RGB + 3 metric-depth maps + calibration
│   └── vendor/romatch/         # Minimal inference-only RoMa runtime
├── lc2rerun/                   # Full modular training, localization, and benchmark package
│   ├── api.py                  # Typed dataclasses, contracts, and RunConfig schema
│   ├── cli.py                  # Unified CLI (`python -m lc2rerun.cli <subcommand>`)
│   ├── config.py               # Strict YAML config merger, validator, and provenance hash
│   ├── geometry.py             # Direction-aware GT & 6-DoF pose composition
│   ├── render.py               # Single-scan range projection, 15 px EDT fill, disparity encoding
│   ├── pnp.py                  # P3P-RANSAC solver and verification score s = rho * r_hi
│   ├── datasets/               # KITTI-360, VIVID++, and Boreas dataset adapters
│   ├── retrieval/              # DINOv3 ViT-B/16 backbone, VLAD-tm, contrastive+distillation LoRA trainer
│   ├── match/                  # MINIMA-RoMa wrapper, sharded pair matching, batched PnP workers
│   ├── evaluate/               # Candidate selection (argmax eta), acceptance (s >= tau), Table II/III/V metrics
│   ├── store.py                # Immutable chunk store for dense matches and PnP records
│   └── tools/                  # Rectification, clock diagnostics, cross-session GT, external baseline adapters
├── configs/                    # Portable benchmark configs, host template, and ablation overlays
├── scripts/                    # Pretrained weight downloader and end-to-end reproduction driver
├── docs/                       # Reproducibility, custom robot guide, and architecture docs
└── tests/                      # Pure-CPU unit test suite (pytest)
```

## Non-Negotiable Geometric Contract (`lc2rerun/geometry.py`)

Let frame **$a$** denote the sensor image supplying 2D pixel measurements and frame **$b$** denote the sensor frame supplying metric depth for 3D lifting. P3P-RANSAC always estimates the relative rigid transform $T_{a\leftarrow b}$:

$$
T_{a\leftarrow b} = T_{w,a}^{-1} \, T_{w,b}
$$

| Direction | Frame $a$ (2D Pixels) | Frame $b$ (3D Metric Depth) | Map-Frame Query Pose $T_{w,\text{query}}$ |
|---|---|---|---|
| **C→L** | Query camera RGB | Candidate LiDAR metric depth | $T_{w,\text{db}} \, T_{a\leftarrow b}^{-1}$ |
| **L→C** | Candidate camera RGB | Query LiDAR metric depth | $T_{w,\text{db}} \, T_{a\leftarrow b}$ |

This direction-aware ownership keeps camera imagery as the 2D observation frame and projected LiDAR depth as the 3D metric frame in **both** cross-modal directions without requiring depth maps on the database side during L→C localization.
