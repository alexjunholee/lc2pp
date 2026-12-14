# Third-Party Notices

All first-party LC2++ source code in this repository (`lc2rerun/`, `demo/demo.py`, `configs/`, `scripts/`, `tests/`) is licensed under the **MIT License** (see [`LICENSE`](LICENSE)).

Pretrained LC2++ LoRA adapter weights released by the authors contain only first-party low-rank weight deltas trained on top of DINOv3 ViT-B/16; using them requires obtaining the upstream base weights under their respective licenses below.

Third-party code, models, and dataset samples included or referenced by this repository retain their original copyrights and license terms:

| Component | Upstream Source | License | Local License File |
|---|---|---|---|
| **RoMa inference runtime** (`demo/vendor/romatch/`) | [Parskatt/RoMa](https://github.com/Parskatt/RoMa) | MIT License | [`licenses/RoMa-LICENSE.txt`](licenses/RoMa-LICENSE.txt) |
| **MINIMA-RoMa weights & matcher** | [LSXI7/MINIMA](https://github.com/LSXI7/MINIMA) | Apache-2.0 | [`licenses/MINIMA-LICENSE.txt`](licenses/MINIMA-LICENSE.txt) |
| **DINOv2 ViT-L/14 backbone** | [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) | Apache-2.0 | [`licenses/DINOv2-LICENSE.txt`](licenses/DINOv2-LICENSE.txt) |
| **DINOv3 ViT-B/16 backbone** | [Meta DINOv3](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/) | DINOv3 License | [`licenses/DINOv3-LICENSE.md`](licenses/DINOv3-LICENSE.md) |
| **KITTI-360 sample (`demo/sample/`)** | [KITTI-360](https://www.cvlibs.net/datasets/kitti-360/) (Liao, Xie, Geiger) | CC BY-NC-SA 3.0 | [`licenses/KITTI360-CC-BY-NC-SA-3.0.txt`](licenses/KITTI360-CC-BY-NC-SA-3.0.txt) |
| **VIVID++ Dataset** (external download) | [KAIST VIVID++](https://vision.kaist.ac.kr/vivid/) | Dataset terms (see upstream) | — |
| **Boreas Dataset** (external download) | [UTIAS Boreas](https://www.boreas.utias.utoronto.ca/) | Dataset terms (see upstream) | — |

The demo sample in `demo/sample/` is derived from KITTI-360 under CC BY-NC-SA 3.0 and is intended for non-commercial research and verification. Do not commit upstream model weights, Hugging Face tokens, or personal download URLs to this repository.
