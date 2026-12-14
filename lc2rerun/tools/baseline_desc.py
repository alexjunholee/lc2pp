"""Baseline global descriptors on the harness frame tables (Table II baseline rows, docs/DECISIONS_20261017.md Q30).

    cd ~/ws_xloc/lc2pp/rerun_20261017
    python3 -m lc2rerun.tools.baseline_desc --config configs/protocol_20261017.yaml \
        --baseline liploc|liploc_zs|lc2dagger --dataset kitti360|vivid [--seq S ...] --out work/baselines \
        [--limit N | --pick JSON] [--device cuda|cpu] [--ckpt PATH] [--rows all|needed] [--lidar-cache DIR] \
        [--da3-dir DIR] [--da3-cache DIR] [--da3-group 8] [--expect JSON]
    ... --prep-lidar --lidar-cache DIR      (build host, CPU) preprocessed LiDAR inputs, so the VM needs no scans
    ... --list-inputs JSON [--lidar-cache DIR]   every file the run reads on the VM (JSON + JSON.txt for tar -T, and
                                             JSON.rows.json: the planned inputs of every row)
    ... --expect JSON                        (VM) refuse a sequence whose planned inputs differ from that listing
    ... --verify                             re-check written outputs through the external plug-in

The rows are planned from the FrameTables when the tool runs (on the VM: from the shipped metadata), never from a
stored list. --expect makes the VM refuse to describe a sequence whose planned per-row inputs (camera file, scan,
DA3 group) differ from what --list-inputs planned on the build host, so a stale or incomplete bundle cannot produce
descriptors silently; --verify afterwards reports rows whose inputs changed (e.g. a later camera-clock change on
VIVID) and treats a FrameTable hash change with unchanged inputs (GT, clock metadata) as a note, not a problem.

Every baseline row of Table II must use the same queries, database rows and GT as the LC2++ rows, so this tool
describes the rows of the harness FrameTables (both modalities) with each baseline's released weights and its own
preprocessing, and writes them where the `external` retrieval plug-in reads them (align: row_index):

  {out}/{baseline}/{ds}/{seq}/rgb.npy     float32 [N_rows, D]: camera-side descriptor of FrameTable row i in row i
  {out}/{baseline}/{ds}/{seq}/depth.npy   float32 [N_rows, D]: LiDAR-side descriptor
  {out}/{baseline}/{ds}/{seq}/rows.json   inputs per row (camera file, scan file, DA3 group), rows not described
                                          (NaN) and why, frames_hash, inputs_hash, sha256 of both arrays
  {out}/{baseline}/{ds}/manifest.json     checkpoint sha256, preprocessing spec, code and environment versions,
                                          per-sequence summary, the external plug-in block to paste into a config

Descriptors are the raw model outputs (LIP-Loc projection-head output, LC2 GeM output); the plug-in L2-normalises,
so every row is ranked by cosine similarity as the LC2++ rows are. Rows are all FrameTable rows of every sequence the
protocol touches (query sequences and, for cross-session VIVID, the database sessions), so the files stay valid when
the query draw or the database rule changes; --rows needed restricts them to the protocol's query and DB rows.
Outputs are written once: an existing sequence is skipped when its rows.json matches, and refused otherwise.

Baselines (weights on disk; experiments.tex:150-158 and the Table II footnotes)
  liploc     KITTI-360  LIP-Loc released ViT-S weights data/exp_360_vit/best.pth (sha256 = the WACV2023 release
                        data/pretrained_models/WACV2023_trained_models_anon/exp_360_vit/best.pth), trained on
                        0003-0010: only 0000 is evaluated (Table II shows x elsewhere).
             VIVID      fine-tuned on campus_day1 for 30 epochs from the KITTI-360 checkpoint (train_vivid.py;
                        best.pth = epoch 29, lowest loss on a random 20 % of campus_day1 pairs): Table II row (fn. a).
  liploc_zs  VIVID      KITTI-360 checkpoint zero-shot (experiments.tex:156, text only).
  lc2dagger  KITTI-360  checkpoints/kitti360_multi_v3/best.pth.tar (= GitHub release v2.0.0 best.pth.tar, 174445409
                        B): VGG16 dual encoder, GeM, trained on 0002/0004/0005/0006, selected on seq 0000 R@1.
             VIVID      no default: the released weight (GitHub v1.0-vivid-multipos, 174445919 B, trained on
                        campus_day1 + city_val1 per its notes) is not on disk; --ckpt must name the weight to use
                        (e.g. checkpoints/multipos_cont_v1/best.pth.tar: campus_day1 + city_day1, selected on
                        campus_day2). Training sequences are read from the checkpoint's own config.

Preprocessing (ported line by line; tests/test_baseline_desc.py checks the ports against the originals)
  LIP-Loc camera   cv2.imread -> BGR2RGB -> A.Resize(224, 224) (cv2 INTER_LINEAR) -> A.Normalize (ImageNet mean/std,
                   max 255) -> CHW (dataloaders/Kitti360Dataset.py:113-120, dataloaders/VividDataset.py:148-152,
                   utils/model_utils.py:21). KITTI: the colour rectified image_00 of the row from roots.kitti_rect_rgb
                   (bit-exact with the official colour data_rect the released weights were trained on; the local
                   data_rect of 0000 is a grey file written on 2026-02-18/20, which the old 0000 evaluation read);
                   VIVID: data/img of the row (raw, distorted 640x512, the image the harness clock assigns to it).
  LIP-Loc LiDAR    KITTI: utils/rangeimage_utils.py:4 range_projection (fov +3/-25 deg, 64x900, 0 < r < 50 m) and
                   :87 createRangeImage(crop=True): uint8(r * 5.1) (empty pixels -1 -> 251, the x86 cast), 3
                   channels, rows 0:32 and columns 300:600. VIVID fine-tuned: dataloaders/VividDataset.py:19/41
                   (Ouster +-22.5 deg, 64x1024, 0.5 < r < 80 m, min-max over valid pixels, crop [:32, 341:682]).
                   VIVID zero-shot: eval_vivid_fair.py:44/73 (same projection, uint8(clip(r * 5.1)), same crop).
                   Then the camera transform. The old VIVID cache (eval_vivid_all_seqs.py:70) skipped the crop the
                   fine-tuning used; that variant is kept only as 'os1_minmax_nocrop' for reproduction checks.
                   Note: the Ouster crop is centred on the LiDAR +x axis, which on the VIVID car points backwards (the
                   camera axis is at azimuth -178 deg in the LiDAR frame; LC2 uses forward_col_frac 0.996 for it), so
                   the fine-tuned model was trained, and is evaluated here, on a rear-facing LiDAR crop.
  LC2 LiDAR        lc2/lidar/projection.py:20 lidar_to_range_image (sensor preset, r / max_range, z-buffer), then
                   lc2/data/transforms.py:452 crop_range_to_camera_fov and, by checkpoint:
                   KITTI (March code, commit 762e222, lc2/data/kitti360.py): crop 90 deg at column W/2, then
                   normalize_disparity (min-max of the range image). Reproduces results/lc2_baseline exactly.
                   VIVID (April code, commit 2a80ba8, lc2/data/vivid.py:239-245): crop 85.9 deg at forward_col_frac
                   0.996, then range_to_normalized_disparity.
  LC2 camera       Depth Anything 3 (preprocess_depth.py: default da3 = DA3-LARGE, batch_size 8 over the sorted image
                   list of the whole sequence, so every image is predicted together with the 7 images of its group;
                   inference defaults process_res 504, upper_bound_resize, saddle_balanced) on KITTI
                   image_00/data_rgb (unrectified RGB) or VIVID data/img, then depth_to_normalized_disparity.
                   KITTI training used DA3-LARGE: the old results/lc2_baseline 0000 features (DA3-LARGE, the groups
                   above) reproduce the checkpoint's own validation score on 0000 to every digit (0.9115969581749049,
                   range queries vs depth DB, rows [::10], 25 m). That old cache is mixed: 0003 and 0007 came from
                   DA3-SMALL (work/baselines/da3_group_probe*.json), so their old Table II cells used another input.
  LC2 both        ToTensor -> 3 channels -> Resize(480, 640, antialias) -> Normalize(0.5, 0.5) (transforms.py:41),
                   VGG16 features[:-2] per branch (lc2/encoder.py), GeM with the checkpoint's p, L2 (lc2/gem.py).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from lc2rerun import api as A

# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Weights, code references
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

LIPLOC_ROOT = Path(os.environ.get('LC2RERUN_LIPLOC_ROOT', '/path/to/LIP-Loc'))
LC2_ROOT = Path(os.environ.get('LC2RERUN_LC2_ROOT', '/path/to/LC2_crossmatching'))
HF_HUB_DIRS = (Path.home() / '.cache' / 'huggingface' / 'hub',
               Path.home() / '.cache/huggingface/hub')
DA3_REPOS = {'da3-large': 'depth-anything/DA3-LARGE', 'da3-small': 'depth-anything/DA3-SMALL'}
DA3_SNAPSHOTS = {'da3-large': 'c54c26b16ec04d218e8d584ecf4bce082a9fcc20',
                 'da3-small': 'e08cab65ca0ec38e7826075418411ab90cab4da3'}

LIPLOC_KITTI_CKPT = LIPLOC_ROOT / 'data' / 'exp_360_vit' / 'best.pth'
LIPLOC_VIVID_CKPT = LIPLOC_ROOT / 'data' / 'exp_vivid_day1' / 'best.pth'
LC2_KITTI_CKPT = LC2_ROOT / 'checkpoints' / 'kitti360_multi_v3' / 'best.pth.tar'
LC2_VIVID_CANDIDATES = {
    'multipos_cont_v1': LC2_ROOT / 'checkpoints' / 'multipos_cont_v1' / 'best.pth.tar',
    'multipos_v1': LC2_ROOT / 'checkpoints' / 'multipos_v1' / 'best.pth.tar',
    'ranking_day1_city1_v1': LC2_ROOT / 'checkpoints' / 'ranking_day1_city1_v1' / 'best.pth.tar',
}
LIPLOC_KITTI_TRAIN = ('0003', '0004', '0005', '0006', '0007', '0009', '0010')   # config/exp_360_vit.py
LC2_KITTI_TRAIN = ('0002', '0004', '0005', '0006')                             # checkpoint config 'train'

# source files whose logic is ported here (sha256 in the manifest when they exist on the host)
CODE_REFS = {
    'liploc': ['models/CLIPModelV1_vit.py', 'utils/rangeimage_utils.py', 'utils/model_utils.py',
               'dataloaders/Kitti360Dataset.py', 'dataloaders/VividDataset.py', 'eval_vivid_fair.py',
               'eval_vivid_all_seqs.py', 'eval_kitti360_fair.py', 'train_vivid.py', 'config/exp_360_vit.py',
               'config/exp_vivid_day1.py'],
    'lc2': ['lc2/lidar/projection.py', 'lc2/lidar/sensors.py', 'lc2/lidar/io.py', 'lc2/data/transforms.py',
            'lc2/data/kitti360.py', 'lc2/data/vivid.py', 'lc2/encoder.py', 'lc2/gem.py', 'lc2/model.py',
            'preprocess_depth.py', 'preprocess_range.py', 'lc2/depth/depth_anything.py', 'eval_bidirectional.py'],
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
MODALITIES = ('rgb', 'depth')


@dataclass(frozen=True)
class Sensor:
    """lc2/lidar/sensors.py SensorConfig."""
    name: str
    fov_up: float
    fov_down: float
    H: int
    W: int
    max_range: float


HDL64 = Sensor('Velodyne HDL-64E', 2.0, -24.8, 64, 2048, 120.0)
# The committed preset (and the only VIVID range-cache log, logs/preprocess_range_vivid.log 2026-02-24) is +-22.5;
# the working tree was edited on 2026-03-14 to +17.84/-15.654 and no log shows the cache being regenerated.
OS1_64 = Sensor('Ouster OS1-64', 22.5, -22.5, 64, 1024, 120.0)
OS1_64_EDIT = Sensor('Ouster OS1-64 (2026-03-14 edit)', 17.84, -15.654, 64, 1024, 120.0)
SENSORS = {'hdl64': HDL64, 'os1_64': OS1_64, 'os1_64_edit': OS1_64_EDIT}


@dataclass(frozen=True)
class Spec:
    """One baseline on one dataset: weights and the exact preprocessing of both modalities."""
    baseline: str                     # liploc | liploc_zs | lc2dagger
    ds: str                           # kitti360 | vivid
    family: str                       # liploc | lc2
    ckpt: str
    camera: str                       # kitti_rect_rgb | kitti_rgb | vivid_img
    lidar: str                        # liploc_hdl64 | os1_minmax_crop | os1_x51_crop | os1_minmax_nocrop | lc2
    train_seqs: Tuple[str, ...]
    dim: int
    # LC2 only
    sensor: Optional[str] = None      # key of SENSORS
    hfov_deg: Optional[float] = None
    forward_col_frac: Optional[float] = None
    range_norm: Optional[str] = None  # minmax (March: normalize_disparity) | disparity (April)
    input_hw: Tuple[int, int] = (480, 640)
    da3: Optional[str] = None
    da3_group: int = 8
    da3_process_res: int = 504
    note: str = ''

    def id(self) -> str:
        return A.stable_hash(dataclasses.asdict(self), 12)


def _lc2_ckpt_meta(path: Path) -> Dict[str, Any]:
    import torch
    ck = torch.load(str(path), map_location='cpu', weights_only=False)
    cfg = ck.get('config') or {}
    return dict(epoch=ck.get('epoch'), phase=ck.get('phase'), best_score=ck.get('best_score'),
                train=(cfg.get('train') or {}).get('sequences'), val=(cfg.get('val') or {}).get('sequences'),
                input=cfg.get('input'), loss=(cfg.get('train') or {}).get('phase1_loss'))


def resolve_spec(baseline: str, ds: str, ckpt: Optional[str] = None, da3: Optional[str] = None,
                 sensor: Optional[str] = None, da3_group: Optional[int] = None) -> Spec:
    """The registry. ckpt/da3/sensor/da3_group override the defaults (recorded in the spec, hence in the output
    ids)."""
    spec = _resolve_spec(baseline, ds, ckpt, da3, sensor)
    if da3_group is not None:
        if spec.family != 'lc2':
            raise A.ConfigError('--da3-group applies to lc2dagger only')
        spec = dataclasses.replace(spec, da3_group=int(da3_group))
    return spec


def _resolve_spec(baseline: str, ds: str, ckpt: Optional[str], da3: Optional[str], sensor: Optional[str]) -> Spec:
    if baseline == 'liploc' and ds == 'kitti360':
        return Spec(baseline, ds, 'liploc', str(ckpt or LIPLOC_KITTI_CKPT), 'kitti_rect_rgb', 'liploc_hdl64',
                    LIPLOC_KITTI_TRAIN, 256, note='released ViT-S weights (trained on the official colour data_rect); '
                                                 'KITTI-360 0000 is the only test sequence')
    if baseline == 'liploc' and ds == 'vivid':
        return Spec(baseline, ds, 'liploc', str(ckpt or LIPLOC_VIVID_CKPT), 'vivid_img', 'os1_minmax_crop',
                    ('campus_day1',), 256,
                    note='fine-tuned on campus_day1, 30 epochs from exp_360_vit (Table II fn. a)')
    if baseline == 'liploc_zs' and ds == 'vivid':
        return Spec(baseline, ds, 'liploc', str(ckpt or LIPLOC_KITTI_CKPT), 'vivid_img', 'os1_x51_crop', (), 256,
                    note='KITTI-360 checkpoint zero-shot; Ouster recipe of eval_vivid_fair.py')
    if baseline == 'lc2dagger' and ds == 'kitti360':
        p = Path(ckpt or LC2_KITTI_CKPT)
        meta = _lc2_ckpt_meta(p) if p.exists() else {}
        train = tuple(meta.get('train') or LC2_KITTI_TRAIN)
        return Spec(baseline, ds, 'lc2', str(p), 'kitti_rgb', 'lc2', train, 512, sensor=sensor or 'hdl64',
                    hfov_deg=90.0, forward_col_frac=0.5, range_norm='minmax', da3=da3 or 'da3-large',
                    note='kitti360_multi_v3 (GeM + triplet); March range preprocessing')
    if baseline == 'lc2dagger' and ds == 'vivid':
        if not ckpt:
            raise A.ConfigError(
                'lc2dagger on VIVID has no default weight: the released v1.0-vivid-multipos best.pth.tar '
                '(174445919 B, trained on campus_day1 + city_val1 per its release notes) is not on disk. Pass --ckpt '
                f'(local candidates, all phase-1 GeM, trained on campus_day1 + city_day1, selected on campus_day2: '
                f'{ {k: str(v) for k, v in LC2_VIVID_CANDIDATES.items()} })')
        p = Path(LC2_VIVID_CANDIDATES.get(ckpt, ckpt))
        if not p.is_file():
            raise A.ConfigError(f'lc2dagger vivid: checkpoint {p} not found')
        meta = _lc2_ckpt_meta(p)
        inp = meta.get('input') or {}
        train = tuple(meta.get('train') or ())
        if not train:
            raise A.ConfigError(f'{p}: the checkpoint config names no training sequences; cannot check overlap')
        return Spec(baseline, ds, 'lc2', str(p), 'vivid_img', 'lc2', train, 512, sensor=sensor or 'os1_64',
                    hfov_deg=float(inp.get('camera_hfov_deg', 85.9)),
                    forward_col_frac=float(inp.get('forward_col_frac', 0.996)), range_norm='disparity',
                    da3=da3 or 'da3-large', note=f'April LC2 code (2a80ba8); checkpoint epoch {meta.get("epoch")}, '
                                                f'phase {meta.get("phase")}, val {meta.get("val")}')
    raise A.ConfigError(f'no {baseline!r} baseline for {ds!r} (liploc: kitti360/vivid, liploc_zs: vivid, '
                        'lc2dagger: kitti360/vivid)')


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Readers
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def read_kitti_bin(path: str) -> np.ndarray:
    """Velodyne .bin -> float32 [N, 4] (LIP-Loc loadCloudFromBinary, lc2 load_kitti360_bin). Refuses an empty or
    truncated file (bundle listing placeholders are 0 bytes)."""
    raw = np.fromfile(path, dtype=np.float32)
    if raw.size == 0 or raw.size % 4:
        raise OSError(f'{path}: {raw.size} floats (empty placeholder or truncated scan)')
    return raw.reshape(-1, 4)


_PCD_TYPES = {('F', 4): np.float32, ('F', 8): np.float64, ('U', 1): np.uint8, ('U', 2): np.uint16,
              ('U', 4): np.uint32, ('I', 1): np.int8, ('I', 2): np.int16, ('I', 4): np.int32}


def read_pcd(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Binary PCD -> (xyz float32 [N, 3] of EVERY point, intensity float32 [N]) as lc2/lidar/io.py load_pcd parses
    it, before any filter: LIP-Loc (open3d) keeps all points and filters by range in the projection; LC2 drops
    non-finite rows. Refuses an empty or truncated file."""
    with open(path, 'rb') as f:
        fields: List[str] = []
        sizes: List[int] = []
        types: List[str] = []
        counts: List[int] = []
        n = width = height = 0
        fmt = None
        while True:
            b = f.readline()
            if not b:
                raise OSError(f'{path}: no DATA line (empty or truncated pcd)')
            line = b.decode('ascii', errors='ignore').strip()
            key = line.split(' ', 1)[0]
            vals = line.split()[1:]
            if key == 'FIELDS':
                fields = vals
            elif key == 'SIZE':
                sizes = [int(v) for v in vals]
            elif key == 'TYPE':
                types = vals
            elif key == 'COUNT':
                counts = [int(v) for v in vals]
            elif key == 'WIDTH':
                width = int(vals[0])
            elif key == 'HEIGHT':
                height = int(vals[0])
            elif key == 'POINTS':
                n = int(vals[0])
            elif key == 'DATA':
                fmt = vals[0]
                break
        if fmt != 'binary':
            raise OSError(f'{path}: DATA {fmt} (only binary PCD)')
        n = n or width * height
        counts = counts or [1] * len(fields)
        dt = []
        for name, size, typ, cnt in zip(fields, sizes, types, counts):
            npt = _PCD_TYPES.get((typ, size), np.float32)
            for i in range(cnt):
                nm = name if cnt == 1 else f'{name}_{i}'
                if nm.startswith('_'):
                    nm = f'_pad_{len(dt)}'
                dt.append((nm, npt))
        dtype = np.dtype(dt)
        raw = f.read(n * dtype.itemsize)
    if len(raw) != n * dtype.itemsize:
        raise OSError(f'{path}: {len(raw)} bytes for {n} points of {dtype.itemsize} B (truncated)')
    rec = np.frombuffer(raw, dtype=dtype, count=n)
    xyz = np.stack([rec['x'].astype(np.float32), rec['y'].astype(np.float32), rec['z'].astype(np.float32)], 1)
    inten = np.zeros(n, np.float32)
    for nm in ('intensity', 'i', 'reflectance', 'reflectivity'):
        if nm in rec.dtype.names:
            inten = rec[nm].astype(np.float32)
            break
    return xyz, inten


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# LIP-Loc preprocessing (exact ports)
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def wrap_uint8(x: np.ndarray) -> np.ndarray:
    """np.uint8(float array) as x86 builds of numpy evaluate it: truncate toward zero, keep the low byte (the C
    cast is undefined for negatives; -5.1 -> 251 on this host). Spelled out so the result does not depend on the
    numpy build of the VM."""
    return (np.trunc(np.asarray(x, np.float64)).astype(np.int64) & 0xFF).astype(np.uint8)


def liploc_kitti_range_image(points: np.ndarray) -> np.ndarray:
    """utils/rangeimage_utils.py range_projection(fov_up 3, fov_down -25, 64 x 900, max_range 50) followed by
    createRangeImage(points, crop=True): uint8 [32, 300, 3]."""
    fov_up = 3.0 / 180.0 * np.pi
    fov_down = -25.0 / 180.0 * np.pi
    fov = abs(fov_down) + abs(fov_up)
    proj_H, proj_W = 64, 900
    depth = np.linalg.norm(points[:, :3], 2, axis=1)
    keep = (depth > 0) & (depth < 50)
    current_vertex = points[keep]
    depth = depth[keep]
    scan_x, scan_y, scan_z = current_vertex[:, 0], current_vertex[:, 1], current_vertex[:, 2]
    yaw = -np.arctan2(scan_y, scan_x)
    pitch = np.arcsin(scan_z / depth)
    proj_x = 0.5 * (yaw / np.pi + 1.0)
    proj_y = 1.0 - (pitch + abs(fov_down)) / fov
    proj_x *= proj_W
    proj_y *= proj_H
    proj_x = np.floor(proj_x)
    proj_x = np.minimum(proj_W - 1, proj_x)
    proj_x = np.maximum(0, proj_x).astype(np.int32)
    proj_y = np.floor(proj_y)
    proj_y = np.minimum(proj_H - 1, proj_y)
    proj_y = np.maximum(0, proj_y).astype(np.int32)
    order = np.argsort(depth)[::-1]
    depth, proj_y, proj_x = depth[order], proj_y[order], proj_x[order]
    proj_range = np.full((proj_H, proj_W), -1, dtype=np.float32)
    proj_range[proj_y, proj_x] = depth
    img = wrap_uint8(proj_range * 5.1)
    img = np.stack((img,) * 3, axis=-1)
    clip = img.shape[1] // 3
    return np.ascontiguousarray(img[0:32, clip:clip * 2, :])


def liploc_os1_projection(points: np.ndarray) -> np.ndarray:
    """dataloaders/VividDataset.py range_projection_ouster (= eval_vivid_fair.py / eval_vivid_all_seqs.py): Ouster
    +-22.5 deg, 64 x 1024, 0.5 < r < 80 m, farthest first; -1 = empty. float32 [64, 1024]."""
    fov_up_rad = 22.5 / 180.0 * np.pi
    fov_down_rad = -22.5 / 180.0 * np.pi
    fov = abs(fov_up_rad) + abs(fov_down_rad)
    H, W = 64, 1024
    depth = np.linalg.norm(points[:, :3], axis=1)
    valid = (depth > 0.5) & (depth < 80.0)
    points = points[valid]
    depth = depth[valid]
    yaw = -np.arctan2(points[:, 1], points[:, 0])
    pitch = np.arcsin(np.clip(points[:, 2] / depth, -1, 1))
    proj_x = np.clip(0.5 * (yaw / np.pi + 1.0) * W, 0, W - 1).astype(np.int32)
    proj_y = np.clip((1.0 - (pitch + abs(fov_down_rad)) / fov) * H, 0, H - 1).astype(np.int32)
    proj_range = np.full((H, W), -1, dtype=np.float32)
    order = np.argsort(-depth)
    proj_range[proj_y[order], proj_x[order]] = depth[order]
    return proj_range


def liploc_os1_range_image(points: np.ndarray, variant: str) -> np.ndarray:
    """variant os1_minmax_crop (VividDataset.create_range_image_ouster(crop=True), the fine-tuning input),
    os1_x51_crop (eval_vivid_fair.create_range_image_ouster), os1_minmax_nocrop (eval_vivid_all_seqs: the old cache;
    reproduction checks only). uint8 [h, w, 3]."""
    proj_range = liploc_os1_projection(points)
    valid = proj_range > 0
    img = np.zeros_like(proj_range, dtype=np.uint8)
    if variant in ('os1_minmax_crop', 'os1_minmax_nocrop'):
        if valid.any():
            r_valid = proj_range[valid]
            r_min, r_max = r_valid.min(), r_valid.max()
            if r_max > r_min:
                img[valid] = ((r_valid - r_min) / (r_max - r_min) * 255).astype(np.uint8)
    elif variant == 'os1_x51_crop':
        if valid.any():
            img[valid] = np.clip(proj_range[valid] * 5.1, 0, 255).astype(np.uint8)
    else:
        raise ValueError(f'unknown LIP-Loc Ouster variant {variant!r}')
    img3 = np.stack([img] * 3, axis=-1)
    if variant != 'os1_minmax_nocrop':
        clip = img3.shape[1] // 3
        img3 = img3[:32, clip:clip * 2, :]
    return np.ascontiguousarray(img3)


def liploc_transform(img_rgb_u8: np.ndarray, size: int = 224) -> np.ndarray:
    """utils/model_utils.py get_transforms('valid'): A.Resize(size, size) (cv2.INTER_LINEAR) + A.Normalize(ImageNet
    mean/std, max_pixel_value 255), then torch.tensor(img).permute(2, 0, 1): float32 [3, size, size]."""
    import cv2
    img = np.asarray(img_rgb_u8)
    if img.shape[:2] != (size, size):
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
    mean = np.array(IMAGENET_MEAN, dtype=np.float32) * 255.0
    den = np.reciprocal(np.array(IMAGENET_STD, dtype=np.float32) * 255.0)
    out = (img.astype(np.float32) - mean) * den
    return np.ascontiguousarray(out.transpose(2, 0, 1).astype(np.float32))


def liploc_camera_input(path: str) -> np.ndarray:
    import cv2
    img = cv2.imread(str(path))
    if img is None:
        raise OSError(f'cannot read {path}')
    return liploc_transform(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def liploc_lidar_pre(path: str, variant: str) -> np.ndarray:
    """LIP-Loc LiDAR image before the transform (uint8 [h, w, 3]); what --lidar-cache stores."""
    if variant == 'liploc_hdl64':
        return liploc_kitti_range_image(read_kitti_bin(path))
    xyz, _ = read_pcd(path)
    return liploc_os1_range_image(xyz, variant)


def liploc_lidar_input(path: str, variant: str) -> np.ndarray:
    return liploc_transform(liploc_lidar_pre(path, variant))


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# LC2 preprocessing (exact ports)
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def lc2_range_image(points: np.ndarray, s: Sensor) -> np.ndarray:
    """lc2/lidar/projection.py lidar_to_range_image: r / max_range in [0, 1], empty = 0, closest point per pixel."""
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    r = np.sqrt(x ** 2 + y ** 2 + z ** 2)
    valid = (r > 1e-6) & (r < s.max_range)
    x, y, z, r = x[valid], y[valid], z[valid], r[valid]
    if len(r) == 0:
        return np.zeros((s.H, s.W), dtype=np.float32)
    theta = np.degrees(np.arcsin(np.clip(z / r, -1.0, 1.0)))
    phi = np.arctan2(y, x)
    fov_total = s.fov_up - s.fov_down
    u = 0.5 * (1.0 - phi / np.pi) * s.W
    u = np.clip(u, 0, s.W - 1).astype(np.int32)
    v = (1.0 - (theta - s.fov_down) / fov_total) * s.H
    v = np.clip(v, 0, s.H - 1).astype(np.int32)
    range_img = np.full((s.H, s.W), s.max_range, dtype=np.float32)
    order = np.argsort(-r)
    range_img[v[order], u[order]] = r[order]
    occupied = range_img < s.max_range
    range_norm = range_img / s.max_range
    range_norm[~occupied] = 0.0
    return range_norm.astype(np.float32)


def lc2_crop_fov(img: np.ndarray, camera_hfov_deg: float, forward_col_frac: float) -> np.ndarray:
    """lc2/data/transforms.py crop_range_to_camera_fov (2-D input)."""
    W = img.shape[-1]
    crop_w = int(W * camera_hfov_deg / 360.0)
    center = int(W * forward_col_frac)
    start = center - crop_w // 2
    end = start + crop_w
    if start < 0:
        return np.concatenate([img[:, start % W:], img[:, :end]], axis=-1)
    if end > W:
        return np.concatenate([img[:, start:], img[:, :end % W]], axis=-1)
    return img[:, start:end]


def lc2_minmax(x: np.ndarray) -> np.ndarray:
    """transforms.normalize_disparity (the March KITTI range input: min-max of the range image, empty pixels 0)."""
    d_min, d_max = x.min(), x.max()
    if d_max - d_min < 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - d_min) / (d_max - d_min)).astype(np.float32)


def lc2_range_disparity(range_img: np.ndarray, min_range: float = 0.01) -> np.ndarray:
    """transforms.range_to_normalized_disparity (April): 1 / r on valid pixels, min-max over them, empty = 0."""
    valid = range_img > min_range
    if not valid.any():
        return np.zeros_like(range_img, dtype=np.float32)
    out = np.zeros_like(range_img, dtype=np.float32)
    out[valid] = 1.0 / range_img[valid]
    r_min, r_max = out[valid].min(), out[valid].max()
    if r_max - r_min < 1e-8:
        out[valid] = 0.5
    else:
        out[valid] = (out[valid] - r_min) / (r_max - r_min)
    return out


def lc2_depth_disparity(depth: np.ndarray, min_depth: float = 0.1) -> np.ndarray:
    """transforms.depth_to_normalized_disparity: 1 / max(depth, 0.1), per-frame min-max."""
    disp = (1.0 / np.maximum(np.asarray(depth, np.float32).squeeze(), min_depth)).astype(np.float32)
    return lc2_minmax(disp)


def lc2_tensor(x2d: np.ndarray, hw: Tuple[int, int] = (480, 640)):
    """transforms.get_transform(input_size): ToTensor -> repeat to 3 channels -> Resize(hw, antialias=True) ->
    Normalize(0.5, 0.5). Returns a torch tensor [3, H, W]."""
    import torch
    from torchvision import transforms as T
    t = T.Compose([T.ToTensor(), T.Lambda(lambda v: v.repeat(3, 1, 1) if v.shape[0] == 1 else v),
                   T.Resize(tuple(hw), antialias=True), T.Normalize(mean=[0.5] * 3, std=[0.5] * 3)])
    return t(np.ascontiguousarray(x2d, dtype=np.float32)).to(torch.float32)


def lc2_range_pre(path: str, spec: Spec) -> np.ndarray:
    """LC2 range input before the tensor transform (float32 [H, w]: cropped, normalised); what --lidar-cache stores."""
    s = SENSORS[spec.sensor]
    if path.endswith('.bin'):
        pts = read_kitti_bin(path)
    else:
        xyz, inten = read_pcd(path)
        pts = np.column_stack([xyz, inten])
        pts = pts[np.isfinite(pts).all(axis=1)]                    # load_pcd: drop non-finite rows
    img = lc2_crop_fov(lc2_range_image(pts, s), spec.hfov_deg, spec.forward_col_frac)
    return lc2_minmax(img) if spec.range_norm == 'minmax' else lc2_range_disparity(img)


def lc2_range_input(path: str, spec: Spec):
    return lc2_tensor(lc2_range_pre(path, spec), spec.input_hw)


def lidar_pre(path: str, spec: Spec) -> np.ndarray:
    return liploc_lidar_pre(path, spec.lidar) if spec.family == 'liploc' else lc2_range_pre(path, spec)


def lidar_post(arr: np.ndarray, spec: Spec):
    return liploc_transform(arr) if spec.family == 'liploc' else lc2_tensor(arr, spec.input_hw)


def lidar_key(spec: Spec) -> str:
    """Identity of the LiDAR preprocessing (the --lidar-cache key; independent of the weights)."""
    f = dict(family=spec.family, lidar=spec.lidar, sensor=spec.sensor, hfov=spec.hfov_deg, fwd=spec.forward_col_frac,
             norm=spec.range_norm)
    return A.stable_hash(f, 10)


class LidarCache:
    """Preprocessed LiDAR inputs (before the final transform) of one sequence, so the scans need not travel to the
    VM: {root}/{ds}/{seq}__{family}-{lidar_key}.npz with rows, scan paths, scan sizes and the stacked arrays.
    Written once (--prep-lidar, CPU); a row is used only when its scan path equals the planned one."""

    def __init__(self, root: Path, spec: Spec):
        self.root, self.spec = Path(root), spec

    def path(self, ds: str, seq: str) -> Path:
        return self.root / ds / f'{seq}__{self.spec.family}-{lidar_key(self.spec)}.npz'

    def load(self, ds: str, seq: str) -> Dict[int, Tuple[str, np.ndarray]]:
        p = self.path(ds, seq)
        if not p.exists():
            return {}
        with np.load(p, allow_pickle=False) as z:
            meta = json.loads(str(z['meta']))
            if meta.get('lidar_key') != lidar_key(self.spec):
                raise A.ProvenanceError(f'{p}: LiDAR preprocessing key differs')
            rows, x = z['rows'], z['x']
            return {int(r): (meta['scans'][k], x[k]) for k, r in enumerate(rows)}

    def write(self, ds: str, seq: str, items: Mapping[int, Tuple[str, np.ndarray]]) -> Path:
        from lc2rerun.store import save_atomic
        p = self.path(ds, seq)
        if p.exists():
            raise A.ProvenanceError(f'{p} exists; LiDAR caches are written once')
        rows = sorted(items)
        meta = dict(lidar_key=lidar_key(self.spec), spec=dataclasses.asdict(self.spec), ds=ds, seq=seq,
                    scans=[items[r][0] for r in rows], sizes=[os.path.getsize(items[r][0]) for r in rows],
                    created=time.time())
        save_atomic(dict(rows=np.asarray(rows, np.int32), x=np.stack([items[r][1] for r in rows]),
                         meta=np.array(json.dumps(meta))), p)
        return p


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Models
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def build_liploc(ckpt: str, device: str):
    """models/CLIPModelV1_vit.py Model (eval mode) with the checkpoint loaded strictly. Built with pretrained=False:
    every weight comes from the checkpoint, nothing is downloaded."""
    import timm
    import torch
    from torch import nn

    class ImageEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = timm.create_model('vit_small_patch16_224', pretrained=False, num_classes=0)
            self.fc = nn.Linear(384, 2048)

        def forward(self, x):
            return self.fc(self.model(x))

    class ProjectionHead(nn.Module):
        def __init__(self, embedding_dim=2048, projection_dim=256, dropout=0.1):
            super().__init__()
            self.projection = nn.Linear(embedding_dim, projection_dim)
            self.gelu = nn.GELU()
            self.fc = nn.Linear(projection_dim, projection_dim)
            self.dropout = nn.Dropout(dropout)
            self.layer_norm = nn.LayerNorm(projection_dim)

        def forward(self, x):
            projected = self.projection(x)
            x = self.fc(self.gelu(projected))
            x = self.dropout(x) + projected
            return self.layer_norm(x)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder_camera = ImageEncoder()
            self.encoder_lidar = ImageEncoder()
            self.projection_lidar = ProjectionHead()
            self.projection_camera = ProjectionHead()

        def embed(self, x, modality):
            if modality == 'rgb':
                return self.projection_camera(self.encoder_camera(x))
            return self.projection_lidar(self.encoder_lidar(x))

    net = Net()
    sd = torch.load(str(ckpt), map_location='cpu', weights_only=True)
    net.load_state_dict(sd, strict=True)
    return net.to(device).eval()


def build_lc2(ckpt: str, device: str):
    """DualEncoder (VGG16 features[:-2] per branch) + GeM(p from the checkpoint, eps 1e-6) + L2; the branches are
    loaded strictly from 'encoder.encoder_d.*' / 'encoder.encoder_r.*'. NetVLAD weights are not used (GeM, as
    eval_lc2_baseline_retrieval.py and eval_bidirectional.py read these checkpoints)."""
    import torch
    import torchvision
    from torch import nn

    ck = torch.load(str(ckpt), map_location='cpu', weights_only=False)
    sd = ck['state_dict'] if isinstance(ck, dict) and 'state_dict' in ck else ck
    sd = {k.replace('.module.', '.'): v for k, v in sd.items()}

    def branch(prefix):
        seq = nn.Sequential(*list(torchvision.models.vgg16(weights=None).features.children())[:-2])
        sub = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
        seq.load_state_dict(sub, strict=True)
        return seq

    class LC2(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder_d = branch('encoder.encoder_d.')
            self.encoder_r = branch('encoder.encoder_r.')
            self.p = float(sd['gem.p'].reshape(-1)[0])

        def embed(self, x, modality):
            f = self.encoder_d(x) if modality == 'rgb' else self.encoder_r(x)
            g = torch.nn.functional.adaptive_avg_pool2d(f.clamp(min=1e-6).pow(self.p), (1, 1)).pow(1.0 / self.p)
            return torch.nn.functional.normalize(g.squeeze(-1).squeeze(-1), p=2, dim=1)

    return LC2().to(device).eval()


def da3_snapshot(variant: str, override: Optional[str] = None) -> Path:
    """Local snapshot directory of a DA3 variant (never downloads): --da3-dir, else the HF hub caches."""
    if override:
        p = Path(override)
        if (p / 'model.safetensors').exists():
            return p
        raise A.ConfigError(f'--da3-dir {p} has no model.safetensors')
    repo = 'models--' + DA3_REPOS[variant].replace('/', '--')
    hubs = []
    if os.environ.get('HF_HOME'):
        hubs.append(Path(os.environ['HF_HOME']) / 'hub')
    hubs += list(HF_HUB_DIRS)
    for hub in hubs:
        p = hub / repo / 'snapshots' / DA3_SNAPSHOTS[variant]
        if (p / 'model.safetensors').exists():
            return p
    raise A.ConfigError(f'{DA3_REPOS[variant]}@{DA3_SNAPSHOTS[variant]} not found under {hubs}; pass --da3-dir')


class DA3Runner:
    """preprocess_depth.py + lc2/depth/depth_anything.py: DepthAnything3 from a local snapshot, inference(paths) on
    one group of images with the package defaults; depth[j] float32 at the processed resolution."""

    def __init__(self, variant: str, device: str, snapshot: Optional[str] = None):
        os.environ.setdefault('HF_HUB_OFFLINE', '1')
        os.environ.setdefault('DA3_LOG_LEVEL', 'WARN')            # four INFO lines per group otherwise
        from depth_anything_3.api import DepthAnything3
        self.variant = variant
        self.snapshot = da3_snapshot(variant, snapshot)
        self.model = DepthAnything3.from_pretrained(str(self.snapshot), device=device).to(device).eval()

    def __call__(self, paths: Sequence[str]) -> np.ndarray:
        pred = self.model.inference([str(p) for p in paths])
        dep = pred.depth
        if hasattr(dep, 'detach'):
            dep = dep.detach().cpu().numpy()
        return np.asarray(dep, dtype=np.float32)


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Rows: sequences, frame tables, per-row inputs
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

@dataclass
class SeqPlan:
    ds: str
    seq: str
    role: str                             # query | db | query+db
    table: A.FrameTable
    rows: List[int]                       # rows to describe
    cam: Dict[int, Optional[str]]         # row -> camera input file (baseline's own image)
    scan: Dict[int, Optional[str]]        # row -> scan file
    missing: Dict[str, Dict[int, str]] = field(default_factory=dict)   # modality -> {row: reason}
    groups: Dict[int, List[str]] = field(default_factory=dict)        # LC2: row -> DA3 group files
    lidar: Dict[int, np.ndarray] = field(default_factory=dict)        # row -> preprocessed LiDAR input (cache)

    def inputs_hash(self) -> str:
        return A.stable_hash([(i, self.cam.get(i), self.scan.get(i), self.groups.get(i)) for i in self.rows], 16)


def _row_config(cfg: A.RunConfig, ds: str) -> A.RunConfig:
    """Config whose adapter gives the same FrameTable rows without the GT alignment: the VIVID database rule and
    alignment only change GT poses and the DB list (vivid.py _build), never cam_path / scan_path / t_ref."""
    if ds != 'vivid' or cfg.vivid.db == 'within':
        return cfg
    return dataclasses.replace(cfg, vivid=dataclasses.replace(cfg.vivid, db='within', alignment_file=None))


def protocol_sequences(cfg: A.RunConfig, ds: str, spec: Spec, only: Optional[Sequence[str]] = None,
                       log=print) -> Dict[str, str]:
    """{seq: role} the protocol touches for this baseline: evaluation sequences that are not training sequences of the
    baseline (queries; their own DB for within-sequence protocols) and their database sessions."""
    from lc2rerun.datasets import get_adapter
    ad = get_adapter(ds, cfg)
    out: Dict[str, str] = {}
    for q in ad.sequences('eval'):
        if q in spec.train_seqs:
            log(f'{spec.baseline} {ds}/{q}: a training sequence of the baseline, not evaluated (Table II x)')
            continue
        m = ad._map_session(q) if hasattr(ad, '_map_session') else q
        out[q] = 'query+db' if m == q else 'query'
        if m != q:
            out[m] = 'db' if out.get(m) in (None, 'db') else 'query+db'
    if only:
        bad = [s for s in only if s not in out]
        if bad:
            raise A.ConfigError(f'--seq {bad}: not a sequence this baseline describes under the config ({sorted(out)})')
        out = {s: out[s] for s in only}
    return out


def _needed_rows(cfg: A.RunConfig, ds: str, seq: str, role: str) -> List[int]:
    """Query rows of seq (if it is a query sequence) and the DB rows that live in seq (any direction)."""
    from lc2rerun.datasets import get_adapter
    ad = get_adapter(ds, cfg)
    rows = set()
    for q in ad.sequences('eval'):
        if q == seq:
            rows |= set(ad.queries(q).idx)
        for d in ('c2l', 'l2c'):
            rows |= {r.idx for r in ad.db(q, d).refs if r.seq == seq}
    return sorted(rows)


def _sorted_pngs(d: Path) -> List[str]:
    """preprocess_depth.py get_*_images: sorted(dir.glob('*.png'))."""
    return [str(p) for p in sorted(Path(d).glob('*.png'))]


def _kitti_seq_name(seq: str) -> str:
    return f'2013_05_28_drive_{seq}_sync'


def _usable(p: Optional[str]) -> bool:
    """A real file (bundle listing placeholders on the VM are 0 bytes)."""
    return bool(p) and Path(p).is_file() and Path(p).stat().st_size > 0


def plan_sequence(cfg: A.RunConfig, ds: str, seq: str, role: str, spec: Spec, rows_mode: str = 'all',
                  limit: Optional[int] = None, lidar_cache: Optional[LidarCache] = None,
                  pick: Optional[Sequence[int]] = None) -> SeqPlan:
    """Rows to describe and the baseline's own input files per row: the camera image of the row in the baseline's
    source (KITTI LIP-Loc: colour rectified image_00 of roots.kitti_rect_rgb, the official colour data_rect the
    released weights were trained on; KITTI LC2: image_00/data_rgb of the frame; VIVID: data/img nearest to the
    harness clock time of the row) and the row's scan (or its --lidar-cache entry). pick: explicit rows (CPU checks;
    the outputs are marked incomplete)."""
    from lc2rerun.datasets import get_adapter
    rcfg = _row_config(cfg, ds)
    ad = get_adapter(ds, rcfg)
    tab = ad.frame_table(seq)
    rows = list(range(len(tab))) if rows_mode == 'all' else _needed_rows(cfg, ds, seq, role)
    if pick is not None:
        bad = [int(i) for i in pick if not 0 <= int(i) < len(tab)]
        if bad:
            raise A.ConfigError(f'--pick {ds}/{seq}: rows {bad[:5]} outside the FrameTable ({len(tab)} rows)')
        keep = {int(i) for i in pick}
        rows = [i for i in rows if i in keep]
    if limit is not None:
        rows = rows[:int(limit)]
    cached = lidar_cache.load(ds, seq) if lidar_cache is not None else {}
    cam: Dict[int, Optional[str]] = {}
    scan: Dict[int, Optional[str]] = {}
    miss: Dict[str, Dict[int, str]] = {'rgb': {}, 'depth': {}}
    if ds == 'vivid':
        v = ad.cam_variant(seq, 'retrieval')
        v_img = dataclasses.replace(v, source='img', size=(640, 512), undistort='none')   # data/img, raw
    for i in rows:
        f = tab.frames[i]
        if spec.camera == 'kitti_rect_rgb':
            c = str(Path(cfg.roots.kitti_rect_rgb) / 'data_2d_raw' / _kitti_seq_name(seq) / 'image_00' / 'data_rect'
                    / f'{int(f.extra["frame"]):010d}.png')
        elif spec.camera == 'kitti_rgb':
            c = str(Path(cfg.roots.kitti) / 'data_2d_raw' / _kitti_seq_name(seq) / 'image_00' / 'data_rgb'
                    / f'{int(f.extra["frame"]):010d}.png')
        elif spec.camera == 'vivid_img':
            c = str(ad.rgb_path(tab.ref(i), v_img))
        else:
            raise ValueError(spec.camera)
        cam[i] = c if _usable(c) else None
        if cam[i] is None:
            miss['rgb'][i] = f'no camera image ({c})'
        s = f.scan_path
        if i in cached and s and cached[i][0] == s:
            scan[i] = s                                            # preprocessed input travels in the cache
        else:
            scan[i] = s if _usable(s) else None
        if scan[i] is None:
            miss['depth'][i] = 'no scan for the row' if not s else f'scan missing or empty ({s})'
    plan = SeqPlan(ds, seq, role, tab, rows, cam, scan, miss)
    plan.lidar = {i: cached[i][1] for i in rows if i in cached and scan.get(i) == cached[i][0]}
    if spec.family == 'lc2':
        # DA3 groups: preprocess_depth.py ran DA3 on images[i:i + 8] of the sorted list of the WHOLE sequence, so
        # the depth of a row image depends on the 7 other images of its group: reproduce the same groups.
        files: Optional[List[str]] = None
        pos: Dict[str, int] = {}
        for i in rows:
            c = cam[i]
            if c is None:
                continue
            if files is None:
                files = _sorted_pngs(Path(c).parent)
                pos = {p: k for k, p in enumerate(files)}
            k = pos.get(c)
            if k is None:
                miss['rgb'][i] = f'{c} not in the sorted image list of its directory'
                cam[i] = None
                continue
            g = k // spec.da3_group
            grp = files[g * spec.da3_group:(g + 1) * spec.da3_group]
            bad = [p for p in grp if not (Path(p).is_file() and Path(p).stat().st_size > 0)]
            if bad:
                miss['rgb'][i] = f'DA3 group incomplete ({len(bad)} of {len(grp)} images missing, e.g. {bad[0]})'
                cam[i] = None
                continue
            plan.groups[i] = grp
    return plan


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Describe
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

class _Inputs:
    """Map-style dataset for torch DataLoader workers (no torch import at class level)."""

    def __init__(self, items: Sequence[Tuple[int, str]], kind: str, spec: Spec):
        self.items, self.kind, self.spec = list(items), kind, spec

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        i, src = self.items[k]
        if self.kind == 'liploc_rgb':
            x = liploc_camera_input(src)
        elif self.kind == 'lidar':                                 # src: scan path, or the cached pre-transform input
            if isinstance(src, str):
                x = liploc_lidar_input(src, self.spec.lidar) if self.spec.family == 'liploc' \
                    else lc2_range_input(src, self.spec)
            else:
                x = lidar_post(src, self.spec)
        else:
            raise ValueError(self.kind)
        return i, x


def _encode_loader(model, items, kind, modality, spec, device, batch, workers, log, tag) -> Dict[int, np.ndarray]:
    import torch
    from torch.utils.data import DataLoader
    out: Dict[int, np.ndarray] = {}
    if not items:
        return out
    dl = DataLoader(_Inputs(items, kind, spec), batch_size=batch, shuffle=False, num_workers=workers)
    t0, n = time.time(), 0
    with torch.inference_mode():
        for idx, x in dl:
            x = torch.as_tensor(x).to(device=device, dtype=torch.float32)
            e = model.embed(x, modality).float().cpu().numpy()
            for i, v in zip(idx.tolist(), e):
                out[int(i)] = v
            n += len(idx)
            if n % max(batch * 20, 1) < batch or n == len(items):
                log(f'  {tag} {modality}: {n}/{len(items)} ({time.time() - t0:.0f} s)')
    return out


def _da3_key(variant: str, group: Sequence[str], target: str) -> str:
    return A.stable_hash(dict(v=variant, g=[os.path.basename(p) for p in group], t=os.path.basename(target)), 16)


def _encode_lc2_camera(model, plan: SeqPlan, spec: Spec, device: str, batch: int, da3: 'DA3Runner',
                       da3_cache: Optional[Path], log, tag) -> Dict[int, np.ndarray]:
    """Run DA3 once per needed group (in sorted-list order), take the depth of every row image of the group, encode
    with the depth branch."""
    import torch
    out: Dict[int, np.ndarray] = {}
    by_group: Dict[Tuple[str, ...], List[int]] = {}
    for i in plan.rows:
        if plan.cam.get(i) is not None and i in plan.groups:
            by_group.setdefault(tuple(plan.groups[i]), []).append(i)
    pend_x: List[Any] = []
    pend_i: List[int] = []

    def flush():
        if not pend_x:
            return
        with torch.inference_mode():
            e = model.embed(torch.stack(pend_x).to(device), 'rgb').float().cpu().numpy()
        for i, v in zip(pend_i, e):
            out[i] = v
        pend_x.clear()
        pend_i.clear()

    t0 = time.time()
    for gk, (grp, rows) in enumerate(by_group.items()):
        need = {i: plan.cam[i] for i in rows}
        depth: Dict[int, np.ndarray] = {}
        if da3_cache is not None:
            for i, c in need.items():
                p = da3_cache / spec.da3 / plan.ds / plan.seq / f'{Path(c).stem}__{_da3_key(spec.da3, grp, c)}.npy'
                if p.exists():
                    depth[i] = np.load(p)
        if len(depth) < len(need):
            pred = da3(list(grp))
            if pred.shape[0] != len(grp):
                raise RuntimeError(f'DA3 returned {pred.shape[0]} depth maps for {len(grp)} images')
            for i, c in need.items():
                depth[i] = pred[list(grp).index(c)]
                if da3_cache is not None:
                    from lc2rerun.store import save_atomic
                    p = da3_cache / spec.da3 / plan.ds / plan.seq / f'{Path(c).stem}__{_da3_key(spec.da3, grp, c)}.npy'
                    if not p.exists():
                        save_atomic(depth[i], p)
        for i in rows:
            pend_x.append(lc2_tensor(lc2_depth_disparity(depth[i]), spec.input_hw))
            pend_i.append(i)
            if len(pend_x) >= batch:
                flush()
        if (gk + 1) % 50 == 0 or gk + 1 == len(by_group):
            log(f'  {tag} rgb (DA3 {spec.da3}): group {gk + 1}/{len(by_group)} ({time.time() - t0:.0f} s)')
    flush()
    return out


def _stack(desc: Dict[int, np.ndarray], n_rows: int, dim: int) -> np.ndarray:
    arr = np.full((n_rows, dim), np.nan, dtype=np.float32)
    for i, v in desc.items():
        v = np.asarray(v, np.float32).reshape(-1)
        if v.shape[0] != dim:
            raise RuntimeError(f'descriptor dim {v.shape[0]} != {dim}')
        arr[i] = v
    return arr


def run_complete(run_id: Mapping[str, Any]) -> bool:
    """A run describes every row of its --rows mode unless --limit or --pick restricted it."""
    return run_id.get('limit') is None and run_id.get('pick') is None


def run_pick(run_id: Mapping[str, Any], picks: Optional[Mapping[str, Sequence[int]]], seq: str) -> Optional[List[int]]:
    """The --pick rows of seq (None without --pick)."""
    if run_id.get('pick') is None or picks is None:
        return None
    return [int(i) for i in picks.get(seq, [])]


def seq_dir(out: Path, spec: Spec, seq: str) -> Path:
    return Path(out) / spec.baseline / spec.ds / seq


def _rows_meta(plan: SeqPlan, spec: Spec, run_id: Dict[str, Any], arrays: Mapping[str, np.ndarray],
               files: Mapping[str, Path]) -> Dict[str, Any]:
    from lc2rerun.store import sha256_file
    described = {m: [int(i) for i in plan.rows if np.isfinite(arrays[m][i]).all()] for m in MODALITIES}
    done = {m: set(v) for m, v in described.items()}
    return dict(
        baseline=spec.baseline, ds=plan.ds, seq=plan.seq, role=plan.role, spec_id=spec.id(), run=run_id,
        align='row_index', n_rows=len(plan.table), dim=spec.dim, frames_hash=plan.table.hash(),
        inputs_hash=plan.inputs_hash(), rows_requested=len(plan.rows),
        complete=run_complete(run_id),                           # every row of the --rows mode was requested
        described={m: len(v) for m, v in described.items()},
        not_described={m: {str(i): plan.missing.get(m, {}).get(i, 'not requested')
                           for i in range(len(plan.table)) if i not in done[m]}
                       for m in MODALITIES},
        inputs=[[int(i), plan.cam.get(i), plan.scan.get(i)] for i in plan.rows],
        da3_groups=({str(i): [os.path.basename(p) for p in g] for i, g in plan.groups.items()}
                    if plan.groups else None),
        files={m: dict(path=str(files[m]), sha256=sha256_file(files[m]), shape=list(arrays[m].shape))
               for m in MODALITIES},
        created=time.time())


def describe_sequence(plan: SeqPlan, spec: Spec, out: Path, models: Dict[str, Any], device: str, batch: int,
                      workers: int, run_id: Dict[str, Any], da3_cache: Optional[Path] = None,
                      log=print) -> Dict[str, Any]:
    """Describe the planned rows of one sequence and write {seq}/rgb.npy, depth.npy, rows.json (write-once; a
    matching complete output is reused)."""
    from lc2rerun.store import save_atomic
    d = seq_dir(out, spec, plan.seq)
    rows_json = d / 'rows.json'
    if rows_json.exists():
        old = json.loads(rows_json.read_text())
        same = (old.get('spec_id') == spec.id() and old.get('inputs_hash') == plan.inputs_hash()
                and old.get('frames_hash') == plan.table.hash() and old.get('run') == run_id)
        if same:
            log(f'{spec.baseline} {plan.ds}/{plan.seq}: up to date ({d}), skipped')
            return old
        raise A.ProvenanceError(f'{d} holds descriptors of another spec, row set or frame table; outputs are written '
                                'once (use another --out)')
    for m in MODALITIES:
        if (d / f'{m}.npy').exists():
            raise A.ProvenanceError(f'{d / f"{m}.npy"} exists without rows.json (interrupted write?); remove it by '
                                    'hand after checking')
    tag = f'{spec.baseline} {plan.ds}/{plan.seq}'
    log(f'{tag}: {len(plan.rows)} of {len(plan.table)} rows ({plan.role}); missing rgb {len(plan.missing["rgb"])}, '
        f'depth {len(plan.missing["depth"])}')
    t0 = time.time()
    lidar_items = [(i, plan.lidar[i] if i in plan.lidar else plan.scan[i]) for i in plan.rows if plan.scan.get(i)]
    if plan.lidar:
        log(f'{tag}: {sum(1 for i, s in lidar_items if not isinstance(s, str))} LiDAR inputs from the cache')
    dep = _encode_loader(models['net'], lidar_items, 'lidar', 'depth', spec, device, batch, workers, log, tag)
    if spec.family == 'liploc':
        cam_items = [(i, plan.cam[i]) for i in plan.rows if plan.cam.get(i)]
        rgb = _encode_loader(models['net'], cam_items, 'liploc_rgb', 'rgb', spec, device, batch, workers, log, tag)
    else:
        rgb = _encode_lc2_camera(models['net'], plan, spec, device, batch, models['da3'], da3_cache, log, tag)
    arrays = {'rgb': _stack(rgb, len(plan.table), spec.dim), 'depth': _stack(dep, len(plan.table), spec.dim)}
    files = {m: d / f'{m}.npy' for m in MODALITIES}
    for m in MODALITIES:
        save_atomic(arrays[m], files[m])
    meta = _rows_meta(plan, spec, run_id, arrays, files)
    meta['seconds'] = round(time.time() - t0, 1)
    save_atomic(meta, rows_json)
    log(f'{tag}: wrote {d} (rgb {meta["described"]["rgb"]}, depth {meta["described"]["depth"]} rows, '
        f'{meta["seconds"]} s)')
    return meta


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Manifest, plug-in block, verification
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def _code_hashes(spec: Spec) -> Dict[str, Any]:
    from lc2rerun.store import sha256_file
    root = LIPLOC_ROOT if spec.family == 'liploc' else LC2_ROOT
    out: Dict[str, Any] = {'baseline_desc.py': sha256_file(Path(__file__)), 'external_root': str(root)}
    for rel in CODE_REFS[spec.family]:
        p = root / rel
        out[rel] = sha256_file(p) if p.exists() else 'absent'
    head = root / '.git' / 'HEAD'
    if head.exists():
        try:
            ref = head.read_text().strip()
            if ref.startswith('ref:'):
                rp = root / '.git' / ref.split(' ', 1)[1]
                ref = rp.read_text().strip() if rp.exists() else ref
            out['git_head'] = ref
        except OSError:
            pass
    return out


def plugin_block(spec: Spec, out: Path, seqs: Iterable[str]) -> Dict[str, Any]:
    """The `external` block of a retrieval setting reading these files."""
    return dict(files={s: {m: str(seq_dir(out, spec, s) / f'{m}.npy') for m in MODALITIES} for s in sorted(seqs)},
                align='row_index', train_seqs=list(spec.train_seqs))


def write_manifest(cfg: A.RunConfig, spec: Spec, out: Path, metas: Mapping[str, Dict[str, Any]],
                   run_id: Dict[str, Any], extra: Mapping[str, Any]) -> Path:
    import importlib.metadata as md
    from lc2rerun import config as CF
    from lc2rerun import store as S
    path = Path(out) / spec.baseline / spec.ds / 'manifest.json'
    ck = Path(spec.ckpt)
    versions = S.env_versions()
    for dist in ('timm', 'albumentations', 'awesome-depth-anything-3', 'safetensors'):
        try:
            versions[dist] = md.version(dist)
        except md.PackageNotFoundError:
            pass
    body = dict(
        baseline=spec.baseline, ds=spec.ds, spec=dataclasses.asdict(spec), spec_id=spec.id(), run=run_id,
        checkpoint=dict(path=str(ck), sha256=S.sha256_file(ck), size=ck.stat().st_size),
        code=_code_hashes(spec), env=versions, config=dict(files=CF.config_files(cfg), hash=CF.config_hash(cfg),
                                                           run_id=cfg.run_id, problems=CF.validate(cfg)),
        alignment='row i of {seq}/{modality}.npy = FrameTable row i of (ds, seq); NaN rows were not described',
        sequences={s: {k: m.get(k) for k in ('role', 'n_rows', 'frames_hash', 'inputs_hash', 'rows_requested',
                                             'complete', 'described', 'files')} for s, m in metas.items()},
        complete=all(m.get('complete') for m in metas.values()) and run_complete(run_id),
        plugin=plugin_block(spec, out, metas.keys()), created=time.time(), **dict(extra))
    if path.exists():
        old = json.loads(path.read_text())
        if old.get('spec_id') != spec.id() or old.get('run') != run_id:
            raise A.ProvenanceError(f'{path} belongs to another spec or run mode; use another --out')
        merged = dict(old.get('sequences') or {})
        merged.update(body['sequences'])
        body['sequences'] = merged
        body['plugin'] = plugin_block(spec, out, merged.keys())
    S.save_atomic(body, path)
    return path


def _lidar_pre_job(path: str, spec: Spec) -> np.ndarray:
    return lidar_pre(path, spec)


def prep_lidar(cfg: A.RunConfig, spec: Spec, seqs: Mapping[str, str], rows_mode: str, limit: Optional[int],
               cache: LidarCache, workers: int, log=print,
               picks: Optional[Mapping[str, Sequence[int]]] = None) -> Dict[str, str]:
    """--prep-lidar (local CPU): the preprocessed LiDAR input of every planned row with a scan, one npz per
    sequence, so the VM needs no scans."""
    import multiprocessing as mp
    out = {}
    for seq, role in seqs.items():
        p = cache.path(spec.ds, seq)
        if p.exists():
            log(f'{p} exists, skipped')
            out[seq] = str(p)
            continue
        plan = plan_sequence(cfg, spec.ds, seq, role, spec, rows_mode, limit,
                             pick=None if picks is None else picks.get(seq, []))
        items = [(i, plan.scan[i]) for i in plan.rows if plan.scan.get(i)]
        t0 = time.time()
        if workers > 1:
            with mp.get_context('fork').Pool(workers) as pool:
                arrs = pool.starmap(_lidar_pre_job, [(s, spec) for _, s in items], chunksize=16)
        else:
            arrs = [lidar_pre(s, spec) for _, s in items]
        cache.write(spec.ds, seq, {i: (s, a) for (i, s), a in zip(items, arrs)})
        out[seq] = str(p)
        log(f'{spec.baseline} {spec.ds}/{seq}: {len(items)} LiDAR inputs -> {p} ({p.stat().st_size / 1e6:.1f} MB, '
            f'{time.time() - t0:.0f} s)')
    return out


def plan_rows(plan: SeqPlan) -> List[List[Any]]:
    """[row, camera file, scan file, DA3 group (basenames) or None] of every planned row: what inputs_hash hashes."""
    return [[int(i), plan.cam.get(i), plan.scan.get(i),
             [os.path.basename(p) for p in plan.groups[i]] if i in plan.groups else None] for i in plan.rows]


def changed_rows(old: Sequence[Sequence[Any]], new: Sequence[Sequence[Any]]) -> List[Dict[str, Any]]:
    """Rows whose planned inputs differ between two plan_rows() lists (missing rows count as changed)."""
    a = {int(r[0]): list(r[1:]) for r in old}
    b = {int(r[0]): list(r[1:]) for r in new}
    out = []
    for i in sorted(set(a) | set(b)):
        x, y = a.get(i), b.get(i)
        if x is None or y is None or x[:2] != y[:2] or (len(x) > 2 and len(y) > 2 and x[2] != y[2]):
            out.append(dict(row=i, was=x, now=y))
    return out


def list_inputs(cfg: A.RunConfig, spec: Spec, seqs: Mapping[str, str], rows_mode: str, limit: Optional[int],
                lidar_cache: Optional[LidarCache], da3_dir: Optional[str], path: Path, log=print,
                picks: Optional[Mapping[str, Sequence[int]]] = None) -> Dict[str, Any]:
    """--list-inputs PATH: every file the descriptor run reads on the VM (camera images, scans not covered by the
    LiDAR cache, DA3 group images, weights, the LiDAR cache files). Writes PATH (JSON summary: counts, bytes, and per
    sequence the FrameTable size, frames_hash and the inputs_hash the VM must reproduce, see --expect), PATH.txt (one
    file per line, for tar -T), PATH.rows.json ({seq: plan_rows}, to name the rows a mismatch concerns) and, in the
    summary, `placeholders`: the names of each DA3 image directory that are not shipped. DA3 groups are cut from the
    sorted listing of the whole directory, so the VM needs every name of it (shipped file or 0-byte placeholder) to
    rebuild the same groups; the frame-table metadata (poses, timelists, calibration, the listings the adapters
    glob) comes from bundle.side_files (work/baselines/make_bundle.py)."""
    cats: Dict[str, set] = {'camera': set(), 'scans': set(), 'da3_group_images': set(), 'weights': {spec.ckpt},
                            'lidar_cache': set()}
    per_seq = {}
    rows_out = {}
    da3_dirs: set = set()
    for seq, role in seqs.items():
        pk = None if picks is None else [int(i) for i in picks.get(seq, [])]
        plan = plan_sequence(cfg, spec.ds, seq, role, spec, rows_mode, limit, lidar_cache, pick=pk)
        cams = {plan.cam[i] for i in plan.rows if plan.cam.get(i)}
        scans = {plan.scan[i] for i in plan.rows if plan.scan.get(i) and i not in plan.lidar}
        grp = {g for i in plan.rows for g in plan.groups.get(i, [])}
        da3_dirs |= {str(Path(g).parent) for g in grp}
        if spec.family == 'lc2':
            cams = set()                                           # LC2 reads the camera only through DA3 groups
        cats['camera'] |= cams
        cats['scans'] |= scans
        cats['da3_group_images'] |= grp
        if lidar_cache is not None and lidar_cache.path(spec.ds, seq).exists():
            cats['lidar_cache'].add(str(lidar_cache.path(spec.ds, seq)))
        per_seq[seq] = dict(role=role, n_rows=len(plan.table), frames_hash=plan.table.hash(),
                            inputs_hash=plan.inputs_hash(), rows=len(plan.rows), camera=len(cams), scans=len(scans),
                            da3_group_images=len(grp), lidar_cached=len(plan.lidar),
                            missing={m: len(v) for m, v in plan.missing.items()})
        rows_out[seq] = plan_rows(plan)
    if spec.family == 'lc2':
        snap = da3_snapshot(spec.da3, da3_dir)
        cats['weights'] |= {str(snap / 'config.json'), str(snap / 'model.safetensors')}
    size = {k: int(sum(os.path.getsize(os.path.realpath(f)) for f in v)) for k, v in cats.items()}
    # HF snapshot entries are symlinks into ../../blobs: list the targets too, so a plain `tar -T` carries both
    links = {os.path.realpath(f) for v in cats.values() for f in v if os.path.islink(f)}
    files = sorted(set().union(*cats.values()) | links)
    shipped = set(files)
    placeholders = {d: [os.path.basename(f) for f in _sorted_pngs(Path(d)) if f not in shipped]
                    for d in sorted(da3_dirs)}
    body = dict(baseline=spec.baseline, ds=spec.ds, spec_id=spec.id(), rows=rows_mode, limit=limit,
                pick=(A.stable_hash({k: list(v) for k, v in picks.items()}, 16) if picks is not None else None),
                counts={k: len(v) for k, v in cats.items()}, bytes=size, total_bytes=int(sum(size.values())),
                per_seq=per_seq, placeholders=placeholders, files_txt=str(path) + '.txt',
                rows_json=str(path) + '.rows.json', created=time.time())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, indent=1))
    Path(str(path) + '.txt').write_text('\n'.join(files) + '\n')
    Path(str(path) + '.rows.json').write_text(json.dumps(rows_out))
    log(f'{spec.baseline} {spec.ds}: {len(files)} input files, {body["total_bytes"] / 1e9:.2f} GB '
        f'({ {k: round(v / 1e9, 2) for k, v in size.items()} } GB), '
        f'{sum(len(v) for v in placeholders.values())} DA3-listing placeholders -> {path}')
    return body


def check_expected(expect: Mapping[str, Any], spec: Spec, plan: SeqPlan, run_id: Mapping[str, Any],
                   rows_json: Optional[Mapping[str, Any]] = None) -> None:
    """--expect: refuse (ProvenanceError) when the plan of this host differs from the build host's --list-inputs."""
    probs = []
    if expect.get('spec_id') != spec.id():
        probs.append(f'spec {spec.id()} vs expected {expect.get("spec_id")}')
    if (expect.get('rows'), expect.get('limit'), expect.get('pick')) != (run_id.get('rows'), run_id.get('limit'),
                                                                          run_id.get('pick')):
        probs.append(f'run mode {run_id} vs expected rows={expect.get("rows")} limit={expect.get("limit")} '
                     f'pick={expect.get("pick")}')
    e = (expect.get('per_seq') or {}).get(plan.seq)
    if e is None:
        probs.append(f'{plan.seq} is not in the expected listing')
    else:
        if e.get('n_rows') != len(plan.table):
            probs.append(f'{len(plan.table)} FrameTable rows vs expected {e.get("n_rows")}')
        if e.get('inputs_hash') != plan.inputs_hash():
            ch = changed_rows((rows_json or {}).get(plan.seq, []), plan_rows(plan)) if rows_json else []
            probs.append(f'planned inputs differ from the build host ({len(ch)} rows, e.g. {ch[:2]})' if ch else
                         'planned inputs differ from the build host (inputs_hash)')
    if probs:
        raise A.ProvenanceError(f'{spec.baseline} {plan.ds}/{plan.seq}: --expect refused: ' + '; '.join(probs) +
                                ' (incomplete bundle, other metadata, or the frame tables changed: rebuild the '
                                'listing and the bundle on the build host)')


def verify(cfg: A.RunConfig, spec: Spec, out: Path, seqs: Mapping[str, str], log=print,
           lidar_cache: Optional[LidarCache] = None) -> Dict[str, Any]:
    """Load the files through retrieval.plugins.ExternalPlugin (align row_index) against the current frame tables:
    row count, the planned per-row inputs (camera file, scan, DA3 group) against rows.json, finite rows,
    describe() == the L2-normalised file rows on every described row, and (when the config's query/DB lists can be
    built) that no query or DB row of the protocol is NaN. A changed frames_hash with unchanged inputs (GT, pose
    clock or other FrameTable metadata) is a note: the descriptors depend on the inputs only."""
    from lc2rerun.datasets import get_adapter
    from lc2rerun.retrieval import plugins as PL
    rcfg = _row_config(cfg, spec.ds)
    ad = get_adapter(spec.ds, rcfg)
    block = plugin_block(spec, out, seqs.keys())
    st = A.SettingCfg(name=f'{spec.baseline}-verify', plugin='external', datasets=[spec.ds], match=False,
                      external=block)
    plugin = PL.ExternalPlugin(st, rcfg, spec.ds)
    # the plug-in is fitted for an evaluation (query) sequence, as run_retrieval does; DB sessions may be training
    # sessions of the baseline (campus_day1), which fit() refuses as evaluation sequences
    queries = [s for s, r in protocol_sequences(cfg, spec.ds, spec, log=lambda m: None).items() if 'query' in r]
    if not queries:
        raise A.ConfigError(f'{spec.baseline} {spec.ds}: no evaluation sequence left under this config')
    ctx = A.RetrievalContext(spec.ds, queries[0], 'c2l', [], [], {}, ad, Path(rcfg.roots.work), rcfg)
    plugin.fit(ctx)
    report: Dict[str, Any] = {}
    for seq, role in seqs.items():
        meta = json.loads((seq_dir(out, spec, seq) / 'rows.json').read_text())
        tab = ad.frame_table(seq)
        run = meta.get('run') or {}
        prob = []
        res: Dict[str, Any] = {}
        if meta['n_rows'] != len(tab):
            prob.append(f'{meta["n_rows"]} rows vs FrameTable {len(tab)}')
        try:
            pick = [int(r[0]) for r in meta['inputs']] if run.get('pick') is not None else None
            plan = plan_sequence(cfg, spec.ds, seq, role, spec, run.get('rows', 'all'), run.get('limit'), lidar_cache,
                                 pick=pick)
            if meta['inputs_hash'] != plan.inputs_hash():
                old = [list(r) + [(meta.get('da3_groups') or {}).get(str(r[0]))] for r in meta['inputs']]
                ch = changed_rows(old, plan_rows(plan))
                res['inputs_changed_rows'] = len(ch)
                prob.append(f'inputs of {len(ch)} rows changed since the descriptors were written (e.g. {ch[:2]}); '
                            'recompute into a new --out')
            elif meta['frames_hash'] != tab.hash():
                res['note'] = ('frames_hash changed (GT / clock / FrameTable metadata) but every row input is '
                               'unchanged: the descriptors stay valid')
        except A.ApiError as e:
            prob.append(f'cannot re-plan the rows: {str(e)[:160]}')
        for m in MODALITIES:
            arr = np.load(seq_dir(out, spec, seq) / f'{m}.npy')
            ok = np.isfinite(arr).all(axis=1)
            refs = [tab.ref(i) for i in np.nonzero(ok)[0] if i < len(tab)]
            if not refs:
                prob.append(f'{m}: no described row')
                continue
            if len(arr) != len(tab):
                continue                                          # the plug-in refuses it (reported above)
            got = plugin.describe(refs, m, 'db')
            want = arr[ok] / np.linalg.norm(arr[ok], axis=1, keepdims=True)
            err = float(np.max(np.abs(got - want)))
            if err > 1e-6:
                prob.append(f'{m}: plug-in rows differ from the file rows (max {err:.2e})')
            res[m] = dict(described=int(ok.sum()), max_abs_err=err,
                          norm_mean=float(np.linalg.norm(arr[ok], axis=1).mean()))
        # protocol rows (needs the full config: queries / DB of every evaluation sequence)
        try:
            need = _needed_rows(cfg, spec.ds, seq, role)
            nan = {m: [i for i in need if not np.isfinite(np.load(seq_dir(out, spec, seq) / f'{m}.npy')[i]).all()]
                   for m in MODALITIES}
            res['protocol_rows'] = len(need)
            res['protocol_rows_nan'] = {m: len(v) for m, v in nan.items()}
            if meta['complete'] and any(nan.values()):
                prob.append(f'protocol rows without a descriptor: { {m: v[:5] for m, v in nan.items() if v} }')
        except A.ApiError as e:
            res['protocol_rows'] = f'not checked: {str(e)[:160]}'
        res['problems'] = prob
        report[seq] = res
        log(f'verify {spec.baseline} {spec.ds}/{seq}: ' + ('ok' if not prob else '; '.join(prob)) +
            f' {json.dumps({k: v for k, v in res.items() if k != "problems"}, default=str)}')
    return report


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# CLI
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def _log(msg: str) -> None:
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog='python3 -m lc2rerun.tools.baseline_desc', description=__doc__.split('\n')[0])
    p.add_argument('--config', nargs='+', required=True)
    p.add_argument('--set', action='append', default=[], help='key=value config override (as rr --set)')
    p.add_argument('--no-validate', action='store_true',
                   help='load the config without validate() (e.g. VIVID before the cross-session alignment file '
                        'exists: the rows do not depend on it); the problems are recorded in the manifest')
    p.add_argument('--baseline', required=True, choices=['liploc', 'liploc_zs', 'lc2dagger'])
    p.add_argument('--dataset', required=True, choices=['kitti360', 'vivid'])
    p.add_argument('--seq', nargs='*', default=None, help='restrict to these sequences (default: every sequence the '
                                                          'protocol touches for this baseline)')
    p.add_argument('--out', required=True, help='root; files go to {out}/{baseline}/{dataset}/{seq}/')
    p.add_argument('--rows', choices=['all', 'needed'], default='all',
                   help='all FrameTable rows (default) or only the protocol query + DB rows')
    p.add_argument('--limit', type=int, default=None, help='first N planned rows per sequence (CPU checks; the '
                                                           'manifest is marked incomplete)')
    p.add_argument('--pick', default=None, metavar='JSON',
                   help='{seq: [rows]}: describe only these rows, of only these sequences (CPU checks; marked '
                        'incomplete; e.g. work/baselines/pick_vivid.json from work/baselines/vivid_rows.py)')
    p.add_argument('--expect', default=None, metavar='JSON',
                   help='the build host\'s --list-inputs JSON: refuse a sequence whose planned inputs differ (VM)')
    p.add_argument('--device', default=None, help='cuda | cpu (default cuda when available)')
    p.add_argument('--ckpt', default=None, help='override the weight (lc2dagger vivid: required; a path or a local '
                                                f'candidate name {sorted(LC2_VIVID_CANDIDATES)})')
    p.add_argument('--da3', choices=sorted(DA3_REPOS), default=None, help='DA3 variant (default da3-large)')
    p.add_argument('--da3-group', type=int, default=None,
                   help='DA3 images per inference call (default 8 = preprocess_depth.py; 1 = monocular, a deviation)')
    p.add_argument('--da3-dir', default=None, help='local DA3 snapshot directory (config.json + model.safetensors)')
    p.add_argument('--da3-cache', default=None, help='keep / reuse DA3 depth maps of the row images here')
    p.add_argument('--sensor', choices=sorted(SENSORS), default=None, help='LC2 range preset override')
    p.add_argument('--lidar-cache', default=None,
                   help='preprocessed LiDAR inputs (written by --prep-lidar on the build host; read on the VM, so '
                        'the scans need not be shipped)')
    p.add_argument('--prep-lidar', action='store_true', help='only write the --lidar-cache npz files (CPU, no models)')
    p.add_argument('--list-inputs', default=None, metavar='JSON',
                   help='only list every input file the run reads (JSON summary + JSON.txt file list)')
    p.add_argument('--batch', type=int, default=None, help='forward batch (default 64 on cuda, 8 on cpu)')
    p.add_argument('--workers', type=int, default=None, help='DataLoader / --prep-lidar workers (default '
                                                             'min(8, cpus - 1) on cuda, 0 on cpu)')
    p.add_argument('--verify', action='store_true', help='only verify existing outputs through the external plug-in')
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    from lc2rerun import cli
    from lc2rerun import config as CF
    args = build_parser().parse_args(argv)
    probs = cli.guard_problems()
    if probs:
        print('refusing to run:\n  - ' + '\n  - '.join(probs), file=sys.stderr)
        return A.EXIT_CONFIG
    cli.set_env()
    try:
        overrides = CF.parse_override_args(args.set)
        cfg = (CF.load_config_unchecked(args.config, overrides) if args.no_validate
               else CF.load_config(args.config, overrides))
        if args.dataset not in cfg.datasets:
            raise A.ConfigError(f'--dataset {args.dataset} is not in the config datasets {cfg.datasets}')
        spec = resolve_spec(args.baseline, args.dataset, args.ckpt, args.da3, args.sensor, args.da3_group)
        if not Path(spec.ckpt).is_file():
            raise A.ConfigError(f'{spec.baseline} {spec.ds}: checkpoint {spec.ckpt} not found')
        out = Path(args.out).resolve()
        picks = None
        if args.pick:
            raw = json.loads(Path(args.pick).read_text())
            picks = {str(k): sorted({int(i) for i in v}) for k, v in raw.items()}
        only = args.seq
        if picks is not None:
            only = [s for s in (args.seq or picks) if s in picks and picks[s]]
            if not only:
                raise A.ConfigError(f'--pick {args.pick}: no rows for the selected sequences')
        seqs = protocol_sequences(cfg, args.dataset, spec, only, log=_log)
        run_id = dict(rows=args.rows, limit=args.limit)
        if picks is not None:
            picks = {s: picks[s] for s in seqs}
            run_id['pick'] = A.stable_hash({k: list(v) for k, v in picks.items()}, 16)
        expect = rows_expect = None
        if args.expect:
            expect = json.loads(Path(args.expect).read_text())
            rp = Path(expect.get('rows_json') or (str(args.expect) + '.rows.json'))
            rows_expect = json.loads(rp.read_text()) if rp.is_file() else None
        lcache = LidarCache(Path(args.lidar_cache).resolve(), spec) if args.lidar_cache else None
        if args.prep_lidar:
            if lcache is None:
                raise A.ConfigError('--prep-lidar needs --lidar-cache DIR')
            if not run_complete(run_id):
                raise A.ConfigError('--prep-lidar writes the (write-once) cache the full run reads: run it without '
                                    '--limit / --pick')
            w = args.workers if args.workers is not None else min(8, max(1, (os.cpu_count() or 2) - 1))
            prep_lidar(cfg, spec, seqs, args.rows, args.limit, lcache, w, log=_log, picks=picks)
            return A.EXIT_OK
        if args.list_inputs:
            list_inputs(cfg, spec, seqs, args.rows, args.limit, lcache, args.da3_dir, Path(args.list_inputs), log=_log,
                        picks=picks)
            return A.EXIT_OK
        if args.verify:
            rep = verify(cfg, spec, out, seqs, log=_log, lidar_cache=lcache)
            return A.EXIT_OK if not any(r['problems'] for r in rep.values()) else A.EXIT_PROVENANCE
        import torch
        device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
        batch = args.batch or (64 if device.startswith('cuda') else 8)
        workers = args.workers if args.workers is not None else (min(8, max(0, (os.cpu_count() or 2) - 1))
                                                                 if device.startswith('cuda') else 0)
        t0 = time.time()
        models: Dict[str, Any] = {'net': build_liploc(spec.ckpt, device) if spec.family == 'liploc'
                                  else build_lc2(spec.ckpt, device)}
        extra: Dict[str, Any] = dict(device=device, batch=batch)
        if spec.family == 'lc2':
            models['da3'] = DA3Runner(spec.da3, device, args.da3_dir)
            from lc2rerun.store import sha256_file
            st = models['da3'].snapshot / 'model.safetensors'
            extra['da3'] = dict(variant=spec.da3, snapshot=str(models['da3'].snapshot), sha256=sha256_file(st),
                                size=st.stat().st_size, group=spec.da3_group, process_res=spec.da3_process_res)
        _log(f'{spec.baseline} {spec.ds}: models on {device} ({time.time() - t0:.0f} s); sequences {seqs}')
        if lcache is not None:
            extra['lidar_cache'] = {s: str(lcache.path(spec.ds, s)) for s in seqs}
        metas = {}
        for seq, role in seqs.items():
            plan = plan_sequence(cfg, args.dataset, seq, role, spec, args.rows, args.limit, lcache,
                                 pick=run_pick(run_id, picks, seq))
            if expect is not None:
                check_expected(expect, spec, plan, run_id, rows_expect)
                _log(f'{spec.baseline} {spec.ds}/{seq}: planned inputs equal the build host listing ({args.expect})')
            metas[seq] = describe_sequence(plan, spec, out, models, device, batch, workers, run_id,
                                           Path(args.da3_cache) if args.da3_cache else None, log=_log)
        mp = write_manifest(cfg, spec, out, metas, run_id, extra)
        _log(f'manifest {mp}')
        rep = verify(cfg, spec, out, seqs, log=_log, lidar_cache=lcache)
        return A.EXIT_OK if not any(r['problems'] for r in rep.values()) else A.EXIT_PROVENANCE
    except A.ConfigError as e:
        print(f'config: {e}', file=sys.stderr)
        return A.EXIT_CONFIG
    except A.ProvenanceError as e:
        print(f'provenance: {e}', file=sys.stderr)
        return A.EXIT_PROVENANCE


if __name__ == '__main__':
    sys.exit(main())
