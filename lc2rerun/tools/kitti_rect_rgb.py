"""Colour rectified KITTI-360 perspective image_00 from data_rgb (decision Q34, docs/DECISIONS_20261017.md).

On the QVO4TB copy of KITTI-360, image_00/data_rect is the official colour release only for 0004/0007/0010; for
0000/0002/0003/0005/0006/0009 it holds single-channel grey files written locally on 2026-02-18/20. This tool writes
colour rectified frames for all nine sequences with one procedure into a parallel root and documents it there.

Procedure (reproduces the official colour data_rect of 0004/0007/0010 bit for bit; see `validate`):
    K, D, R, P = K_00 (with K[2,2] = 1), D_00, R_rect_00, P_rect_00[:, :3] of calibration/perspective.txt,
                 each cast to float32 before OpenCV converts it to double
    map_x, map_y = cv2.initUndistortRectifyMap(K, D, R, P, (1408, 376), cv2.CV_32FC1)
    rect = cv2.remap(cv2.imread(data_rgb/<frame>.png), map_x, map_y, cv2.INTER_CUBIC,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
The float32 cast is what makes the match exact. float64 calibration moves the map by at most one float32 ulp
(1.2e-4 px), which flips 1/32 px fixed-point sample positions of cv2.remap at about 0.05 % of the pixels.

`grey` relates the local grey files to this output. `write` rectifies the harness rows of every sequence, and
`manifest` records the calibration hashes, the parameters, the validation numbers and the per-sequence counts.

Frame rule (= lc2rerun.datasets.kitti360.Kitti360Adapter.frame_table, cross-checked against the adapter at run time):
    sorted(int(name[:-4]) for name in os.listdir(<KITTI-360>/data_2d_raw/<seq>/image_00/data_rect)
           if name.endswith('.png'))[::5], keeping the frames that are keys of data_poses/<seq>/poses.txt.
The new root holds only those frames. Listing the new data_rect and applying [::5] again would select every 25th
frame, so a reader takes its rows from the original data_rect listing (or from manifest.json `frames`).

Read-only on $KITTI360_ROOT. Writes only under $KITTI360_RECT_RGB_ROOT.

Usage (rerun root as the working directory, CPU only, at most 8 worker processes):
    CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 nice -n 19 python3 -m lc2rerun.tools.kitti_rect_rgb all
Subcommands: validate | grey | write [--dry-run] | manifest | all. Each step writes its record (validation.json,
grey_check.json, write_log.json, manifest.json) into the new root.
"""
from __future__ import annotations

import os

os.environ['CUDA_VISIBLE_DEVICES'] = ''
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import argparse  # noqa: E402
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import multiprocessing as mp  # noqa: E402
import platform  # noqa: E402
import shutil  # noqa: E402
import socket  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Dict, List, Optional, Sequence, Tuple  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

KITTI_ROOT = Path(os.environ.get('KITTI360_ROOT', '/path/to/KITTI-360'))  # read-only dataset
OUT_ROOT = Path(os.environ.get('KITTI360_RECT_RGB_ROOT', '/path/to/KITTI-360-rect-rgb'))
SCRIPT = Path(__file__).resolve()

SEQ_MAP: Dict[str, str] = {s: f'2013_05_28_drive_{s}_sync'
                           for s in ('0000', '0002', '0003', '0004', '0005', '0006', '0007', '0009', '0010')}
ALL_SEQS: Tuple[str, ...] = tuple(SEQ_MAP)
OFFICIAL_COLOUR: Tuple[str, ...] = ('0004', '0007', '0010')                    # official colour data_rect
LOCAL_GREY: Tuple[str, ...] = ('0000', '0002', '0003', '0005', '0006', '0009')   # grey data_rect written 2026-02
EVAL_SEQS: Tuple[str, ...] = ('0000', '0003', '0007', '0009', '0010')
SUBSAMPLE = 5
MAX_WORKERS = 8
MIN_FREE_GB = 50.0
SRC_SHAPE = (512, 1392, 3)      # data_rgb, unrectified (S_00 = 1392 x 512)
RECT_SHAPE = (376, 1408, 3)     # data_rect (S_rect_00 = 1408 x 376)

# Every remap variant the validation compares. 'official' is the procedure this tool writes.
VARIANTS: Dict[str, Dict[str, Any]] = {
    'official':          dict(calib='float32', map='CV_32FC1', interp='INTER_CUBIC', border='BORDER_CONSTANT'),
    'calib_float64':     dict(calib='float64', map='CV_32FC1', interp='INTER_CUBIC', border='BORDER_CONSTANT'),
    'map_CV_16SC2':      dict(calib='float32', map='CV_16SC2', interp='INTER_CUBIC', border='BORDER_CONSTANT'),
    'border_replicate':  dict(calib='float32', map='CV_32FC1', interp='INTER_CUBIC', border='BORDER_REPLICATE'),
    'border_reflect101': dict(calib='float32', map='CV_32FC1', interp='INTER_CUBIC', border='BORDER_REFLECT_101'),
    'inter_linear':      dict(calib='float32', map='CV_32FC1', interp='INTER_LINEAR', border='BORDER_CONSTANT'),
    'inter_lanczos4':    dict(calib='float32', map='CV_32FC1', interp='INTER_LANCZOS4', border='BORDER_CONSTANT'),
    'inter_nearest':     dict(calib='float32', map='CV_32FC1', interp='INTER_NEAREST', border='BORDER_CONSTANT'),
    'R_rect_transposed': dict(calib='float32', map='CV_32FC1', interp='INTER_CUBIC', border='BORDER_CONSTANT',
                              rot='transposed'),
}


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Paths and write guard
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def src_dir(seq: str) -> Path:
    return KITTI_ROOT / 'data_2d_raw' / SEQ_MAP[seq] / 'image_00' / 'data_rgb'


def orig_rect_dir(seq: str) -> Path:
    return KITTI_ROOT / 'data_2d_raw' / SEQ_MAP[seq] / 'image_00' / 'data_rect'


def pose_file(seq: str) -> Path:
    return KITTI_ROOT / 'data_poses' / SEQ_MAP[seq] / 'poses.txt'


def out_dir(seq: str) -> Path:
    return OUT_ROOT / 'data_2d_raw' / SEQ_MAP[seq] / 'image_00' / 'data_rect'


def _guard(path: Path) -> Path:
    """Refuse any write outside OUT_ROOT or inside the dataset (both checked on resolved paths)."""
    p = Path(path).resolve()
    out, ds = OUT_ROOT.resolve(), KITTI_ROOT.resolve()
    if not (p == out or p.is_relative_to(out)) or p == ds or p.is_relative_to(ds):
        raise PermissionError(f'refusing to write {p}: only {out} is writable')
    return p


def _mkdir(path: Path) -> None:
    _guard(path).mkdir(parents=True, exist_ok=True)


def _write_bytes_atomic(path: Path, data: bytes) -> None:
    """Write to <name>.part (never listed as a frame: no .png suffix), fsync, then rename over the target."""
    p = _guard(path)
    tmp = _guard(p.with_name(p.name + '.part'))
    with open(tmp, 'wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def _write_json(path: Path, obj: Any) -> None:
    _mkdir(path.parent)
    _write_bytes_atomic(path, (json.dumps(obj, indent=1, sort_keys=False) + '\n').encode())


def _read_json(path: Path) -> Any:
    with open(path) as f:
        return json.load(f)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Calibration and maps
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def parse_perspective(path: Path) -> Dict[str, np.ndarray]:
    """perspective.txt 'key: values' lines as float64 arrays (the harness's parse; calib_time is skipped)."""
    out: Dict[str, np.ndarray] = {}
    with open(path) as f:
        for line in f:
            if ':' in line:
                key, val = line.split(':', 1)
                try:
                    out[key.strip()] = np.array(list(map(float, val.split())))
                except ValueError:
                    pass
    return out


def rect_params(dtype: str = 'float32', rot: str = 'R_rect') -> Dict[str, Any]:
    """K_00 (K[2,2] := 1; OpenCV reads only fx, fy, cx, cy), D_00 (k1 k2 p1 p2 k3), R_rect_00, P_rect_00[:, :3]."""
    c = parse_perspective(KITTI_ROOT / 'calibration' / 'perspective.txt')
    K = c['K_00'].reshape(3, 3).copy()
    K[2, 2] = 1.0
    R = c['R_rect_00'].reshape(3, 3).copy()
    if rot == 'transposed':
        R = R.T.copy()
    P = c['P_rect_00'].reshape(3, 4)[:, :3].copy()
    D = c['D_00'].copy()
    W, H = (int(v) for v in c['S_rect_00'])
    W0, H0 = (int(v) for v in c['S_00'])
    dt = {'float32': np.float32, 'float64': np.float64}[dtype]
    return dict(K=K.astype(dt), D=D.astype(dt), R=R.astype(dt), P=P.astype(dt), size=(W, H), src_size=(W0, H0))


def make_maps(calib: str = 'float32', map_type: str = 'CV_32FC1', rot: str = 'R_rect') -> Tuple[np.ndarray, np.ndarray]:
    p = rect_params(calib, rot)
    return cv2.initUndistortRectifyMap(p['K'], p['D'], p['R'], p['P'], p['size'], getattr(cv2, map_type))


def _maps_sha(maps: Tuple[np.ndarray, np.ndarray]) -> str:
    h = hashlib.sha256()
    for m in maps:
        h.update(str((m.dtype.str, m.shape)).encode())
        h.update(np.ascontiguousarray(m).tobytes())
    return h.hexdigest()


def rectify(bgr: np.ndarray, maps: Tuple[np.ndarray, np.ndarray], interp: str = 'INTER_CUBIC',
            border: str = 'BORDER_CONSTANT') -> np.ndarray:
    return cv2.remap(bgr, maps[0], maps[1], getattr(cv2, interp), borderMode=getattr(cv2, border), borderValue=0)


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Frame rule
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def pose_frames(seq: str) -> set:
    """Keys of data_poses/<seq>/poses.txt (int of the first column, as kitti360._load_poses)."""
    keys = set()
    with open(pose_file(seq)) as f:
        for line in f:
            parts = line.strip().split()
            if parts:
                keys.add(int(parts[0]))
    return keys


def all_rect_frames(seq: str) -> List[int]:
    return sorted(int(p[:-4]) for p in os.listdir(orig_rect_dir(seq)) if p.endswith('.png'))


def harness_rule_frames(seq: str, step: int = SUBSAMPLE) -> List[int]:
    """kitti360.Kitti360Adapter.frame_table: sorted original data_rect frames [::step] that have a pose."""
    poses = pose_frames(seq)
    return [f for f in all_rect_frames(seq)[::step] if f in poses]


def harness_frames(seqs: Sequence[str]) -> Dict[str, Any]:
    """The adapter's own rows (lc2rerun.datasets.kitti360, default RunConfig: roots.kitti = KITTI_ROOT)."""
    from lc2rerun import api as A
    from lc2rerun.datasets import kitti360 as KM
    cfg = A.RunConfig(run_id='kitti_rect_rgb_check')
    if Path(cfg.roots.kitti).resolve() != KITTI_ROOT.resolve():
        raise RuntimeError(f'harness roots.kitti {cfg.roots.kitti} != {KITTI_ROOT}')
    ad = KM.make_adapter(cfg)
    rows = {s: ad.frame_numbers(s) for s in seqs}
    return dict(rows=rows, subsample=int(cfg.kitti360.subsample), module=str(Path(KM.__file__).resolve()),
                module_sha256=_sha256_file(Path(KM.__file__)), doc_rows=dict(KM.DOC_ROWS))


def frame_lists(seqs: Sequence[str]) -> Tuple[Dict[str, List[int]], Dict[str, Any]]:
    mine = {s: harness_rule_frames(s) for s in seqs}
    h = harness_frames(seqs)
    if h['subsample'] != SUBSAMPLE:
        raise RuntimeError(f'harness subsample {h["subsample"]} != {SUBSAMPLE}')
    check = {}
    for s in seqs:
        equal = mine[s] == h['rows'][s]
        doc = h['doc_rows'].get(s)
        check[s] = dict(n=len(mine[s]), equal_to_adapter=equal, doc_rows=doc,
                        doc_ok=(doc is None or doc == len(mine[s])))
        if not equal or not check[s]['doc_ok']:
            raise RuntimeError(f'{s}: replicated frame list differs from the harness adapter ({check[s]})')
    meta = dict(adapter_module=h['module'], adapter_module_sha256=h['module_sha256'], per_seq=check)
    return mine, meta


def _frames_sha(frames: Sequence[int]) -> str:
    return hashlib.sha256(json.dumps([int(f) for f in frames]).encode()).hexdigest()


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Difference statistics
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def diff_sums(a: np.ndarray, b: np.ndarray) -> Dict[str, Any]:
    """Raw sums of |a - b| for exact aggregation. Channels are reported in RGB order (inputs are BGR)."""
    if a.shape != b.shape or a.dtype != np.uint8 or b.dtype != np.uint8:
        raise ValueError(f'shape/dtype mismatch {a.shape} {a.dtype} vs {b.shape} {b.dtype}')
    d = cv2.absdiff(a, b)
    if d.ndim == 2:
        d = d[..., None]
    C = d.shape[2]
    dm = d.max(axis=2)
    sum_abs = d.reshape(-1, C).sum(axis=0, dtype=np.int64)[::-1] if C == 3 else d.reshape(-1).sum(dtype=np.int64)[None]
    d64 = d.astype(np.int64)
    return dict(n_px=int(dm.size), C=C, sum_abs=[int(x) for x in sum_abs], sum_sq=int((d64 * d64).sum()),
                max=int(d.max()), n_px_gt2=int((dm > 2).sum()), n_px_differ=int((dm > 0).sum()))


def _psnr(sum_sq: int, n_vals: int) -> Any:
    if sum_sq == 0:
        return 'inf'
    return round(10.0 * math.log10(255.0 ** 2 / (sum_sq / n_vals)), 3)


class Agg:
    """Aggregate of diff_sums over frames."""

    def __init__(self) -> None:
        self.n_frames = 0
        self.n_px = 0
        self.C = None
        self.sum_abs: Optional[np.ndarray] = None
        self.sum_sq = 0
        self.max = 0
        self.n_px_gt2 = 0
        self.n_px_differ = 0
        self.identical = 0
        self.min_psnr = math.inf
        self.worst: List[Tuple[int, Any]] = []      # (n_px_differ, frame) of the worst frames

    def add(self, s: Dict[str, Any], frame: Any = None) -> None:
        self.n_frames += 1
        self.n_px += s['n_px']
        self.C = s['C']
        sa = np.array(s['sum_abs'], np.int64)
        self.sum_abs = sa if self.sum_abs is None else self.sum_abs + sa
        self.sum_sq += s['sum_sq']
        self.max = max(self.max, s['max'])
        self.n_px_gt2 += s['n_px_gt2']
        self.n_px_differ += s['n_px_differ']
        if s['n_px_differ'] == 0:
            self.identical += 1
        else:
            p = 10.0 * math.log10(255.0 ** 2 / (s['sum_sq'] / (s['n_px'] * s['C'])))
            self.min_psnr = min(self.min_psnr, p)
            self.worst.append((s['n_px_differ'], frame))
            self.worst = sorted(self.worst, key=lambda t: -t[0])[:5]

    def result(self) -> Dict[str, Any]:
        if self.n_frames == 0:
            return dict(n_frames=0)
        chans = ['R', 'G', 'B'] if self.C == 3 else ['L']
        return dict(
            n_frames=self.n_frames,
            identical_frames=self.identical,
            mean_abs_diff={c: round(float(v) / self.n_px, 6) for c, v in zip(chans, self.sum_abs)},
            max_abs_diff=self.max,
            psnr_db=_psnr(self.sum_sq, self.n_px * self.C),
            min_frame_psnr_db='inf' if self.min_psnr == math.inf else round(self.min_psnr, 3),
            frac_px_absdiff_gt2=self.n_px_gt2 / self.n_px,
            frac_px_differ=self.n_px_differ / self.n_px,
            n_px_differ=self.n_px_differ,
            worst_frames=[dict(frame=f, n_px_differ=n) for n, f in self.worst],
        )


METRIC_NOTE = ('Per sequence over the listed frames: mean_abs_diff = mean |a - b| per channel over all pixels; '
               'max_abs_diff over all pixels and channels; psnr_db = 10 log10(255^2 / MSE) with MSE over all pixels '
               'and channels of all frames ("inf" when identical); min_frame_psnr_db over the non-identical frames; '
               'frac_px_absdiff_gt2 = fraction of pixels whose largest channel |diff| exceeds 2; frac_px_differ = '
               'fraction of pixels with any channel different.')


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Worker processes
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

_W: Dict[str, Any] = {}


def _init_worker(variant_names: Sequence[str]) -> None:
    cv2.setNumThreads(1)
    try:
        os.nice(max(0, 19 - os.nice(0)))
    except OSError:
        pass
    maps: Dict[Tuple[str, str, str], Tuple[np.ndarray, np.ndarray]] = {}
    for v in set(variant_names) | {'official'}:
        spec = VARIANTS[v]
        key = (spec['calib'], spec['map'], spec.get('rot', 'R_rect'))
        if key not in maps:
            maps[key] = make_maps(*key)
    _W['maps'] = maps
    lin64 = ('float64', 'CV_32FC1', 'R_rect')
    if lin64 not in maps:
        maps[lin64] = make_maps(*lin64)


def _variant_rect(src: np.ndarray, v: str) -> np.ndarray:
    spec = VARIANTS[v]
    maps = _W['maps'][(spec['calib'], spec['map'], spec.get('rot', 'R_rect'))]
    return rectify(src, maps, spec['interp'], spec['border'])


def _read_src(seq: str, frame: int) -> np.ndarray:
    p = src_dir(seq) / f'{frame:010d}.png'
    img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if img is None or img.shape != SRC_SHAPE or img.dtype != np.uint8:
        raise OSError(f'{p}: expected uint8 {SRC_SHAPE}, got {None if img is None else (img.shape, img.dtype)}')
    return img


def _val_job(args: Tuple[str, int, Tuple[str, ...]]) -> Dict[str, Any]:
    seq, frame, variants = args
    src = _read_src(seq, frame)
    ref_p = orig_rect_dir(seq) / f'{frame:010d}.png'
    ref = cv2.imread(str(ref_p), cv2.IMREAD_UNCHANGED)
    if ref is None or ref.shape != RECT_SHAPE or ref.dtype != np.uint8:
        raise OSError(f'{ref_p}: not an official colour 1408x376 frame')
    return dict(seq=seq, frame=frame, sums={v: diff_sums(_variant_rect(src, v), ref) for v in variants})


GREY_VARIANTS = {
    'cv2_BGR2GRAY(colour_rect)': 'cv2.cvtColor(official rectification, COLOR_BGR2GRAY)',
    'PIL_L(colour_rect)': "PIL Image.fromarray(official rectification as RGB).convert('L')",
    'imdecode_GRAYSCALE(png(colour_rect))': 'cv2.imdecode(PNG of the official rectification, IMREAD_GRAYSCALE) '
                                            '(libpng rgb_to_gray)',
    'cubic_f32(imread_GRAYSCALE(data_rgb))': 'official map and INTER_CUBIC applied to cv2.imread(data_rgb, '
                                             'IMREAD_GRAYSCALE)',
    'linear_f32(imread_GRAYSCALE(data_rgb))': 'float32-calibration map, INTER_LINEAR, on cv2.imread(data_rgb, '
                                              'IMREAD_GRAYSCALE)',
    'linear_f64(imread_GRAYSCALE(data_rgb))': 'float64-calibration map (cv2 default), INTER_LINEAR, BORDER_CONSTANT, '
                                              'on cv2.imread(data_rgb, IMREAD_GRAYSCALE)',
    'cv2_BGR2GRAY(linear_f64(data_rgb))': 'float64-calibration map, INTER_LINEAR on the colour data_rgb, then '
                                          'cv2.cvtColor(COLOR_BGR2GRAY)',
}


def _grey_job(args: Tuple[str, int]) -> Dict[str, Any]:
    from PIL import Image
    seq, frame = args
    nm = f'{frame:010d}.png'
    src = _read_src(seq, frame)
    src_grey = cv2.imread(str(src_dir(seq) / nm), cv2.IMREAD_GRAYSCALE)
    if src_grey is None or src_grey.shape != SRC_SHAPE[:2]:
        raise OSError(f'{src_dir(seq) / nm}: cannot read as grey')
    old_p = orig_rect_dir(seq) / nm
    old = cv2.imread(str(old_p), cv2.IMREAD_UNCHANGED)
    if old is None or old.shape != RECT_SHAPE[:2] or old.dtype != np.uint8:
        raise OSError(f'{old_p}: not a single-channel 1408x376 grey frame')
    with Image.open(old_p) as im:
        mode = im.mode
    maps32 = _W['maps'][('float32', 'CV_32FC1', 'R_rect')]
    maps64 = _W['maps'][('float64', 'CV_32FC1', 'R_rect')]
    col = rectify(src, maps32, 'INTER_CUBIC', 'BORDER_CONSTANT')
    ok, buf = cv2.imencode('.png', col)
    if not ok:
        raise OSError('PNG encode failed')
    cand = {
        'cv2_BGR2GRAY(colour_rect)': cv2.cvtColor(col, cv2.COLOR_BGR2GRAY),
        'PIL_L(colour_rect)': np.asarray(Image.fromarray(np.ascontiguousarray(col[..., ::-1])).convert('L')),
        'imdecode_GRAYSCALE(png(colour_rect))': cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE),
        'cubic_f32(imread_GRAYSCALE(data_rgb))': rectify(src_grey, maps32, 'INTER_CUBIC', 'BORDER_CONSTANT'),
        'linear_f32(imread_GRAYSCALE(data_rgb))': rectify(src_grey, maps32, 'INTER_LINEAR', 'BORDER_CONSTANT'),
        'linear_f64(imread_GRAYSCALE(data_rgb))': rectify(src_grey, maps64, 'INTER_LINEAR', 'BORDER_CONSTANT'),
        'cv2_BGR2GRAY(linear_f64(data_rgb))': cv2.cvtColor(rectify(src, maps64, 'INTER_LINEAR', 'BORDER_CONSTANT'),
                                                           cv2.COLOR_BGR2GRAY),
    }
    return dict(seq=seq, frame=frame, mode=mode, sums={k: diff_sums(v, old) for k, v in cand.items()})


def _pixel_sha(bgr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(bgr[..., ::-1]).tobytes()).hexdigest()   # RGB row-major bytes


def _write_job(args: Tuple[str, int, bool]) -> Dict[str, Any]:
    from PIL import Image
    seq, frame, compare_official = args
    nm = f'{frame:010d}.png'
    rect = _variant_rect(_read_src(seq, frame), 'official')
    dst = out_dir(seq) / nm
    status = 'written'
    if dst.exists():
        old = cv2.imread(str(dst), cv2.IMREAD_UNCHANGED)
        if old is not None and old.shape == rect.shape and np.array_equal(old, rect):
            status = 'kept'
    if status == 'written':
        ok, buf = cv2.imencode('.png', rect)
        if not ok:
            raise OSError(f'PNG encode failed for {seq}/{nm}')
        _write_bytes_atomic(dst, buf.tobytes())
    back = cv2.imread(str(dst), cv2.IMREAD_UNCHANGED)          # read back from disk: lossless and complete
    if back is None or back.shape != rect.shape or not np.array_equal(back, rect):
        raise OSError(f'read-back mismatch for {dst}')
    with Image.open(dst) as im:                                 # independent decoder: 8-bit RGB, 1408 x 376
        mode, size = im.mode, im.size
        if mode != 'RGB' or size != (RECT_SHAPE[1], RECT_SHAPE[0]):
            raise OSError(f'{dst}: PIL mode {mode} size {size}')
        pil_rgb = np.asarray(im) if compare_official else None
    out = dict(seq=seq, frame=frame, status=status, bytes=dst.stat().st_size, pixel_sha256=_pixel_sha(rect))
    if compare_official:
        ref_p = orig_rect_dir(seq) / nm
        ref = cv2.imread(str(ref_p), cv2.IMREAD_UNCHANGED)
        if ref is None or ref.shape != RECT_SHAPE:
            raise OSError(f'{ref_p}: not an official colour frame')
        out['sums'] = diff_sums(rect, ref)
        with Image.open(ref_p) as im:                           # channel order through PIL on both files
            ref_rgb = np.asarray(im.convert('RGB'))
        out['pil_rgb_equal'] = bool(np.array_equal(pil_rgb, ref_rgb))
    return out


def _pool(workers: int, variant_names: Sequence[str]):
    if not 1 <= workers <= MAX_WORKERS:
        raise ValueError(f'workers must be 1..{MAX_WORKERS}, got {workers}')
    return mp.get_context('fork').Pool(processes=workers, initializer=_init_worker, initargs=(tuple(variant_names),))


def _spread(frames: Sequence[int], n: int) -> List[int]:
    if n >= len(frames):
        return list(frames)
    idx = np.unique(np.linspace(0, len(frames) - 1, n).round().astype(int))
    return [frames[i] for i in idx]


def _progress(i: int, n: int, t0: float, label: str) -> None:
    if i == n or i % max(1, n // 20) == 0:
        el = time.time() - t0
        print(f'  [{label}] {i}/{n}  {el:.0f} s', flush=True)


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Steps
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def cmd_validate(args: argparse.Namespace) -> Dict[str, Any]:
    """Official colour data_rect (0004/0007/0010) vs this rectification: n frames spread over each sequence with
    the 'official' variant, and a smaller spread with every variant."""
    seqs = [s for s in args.seqs if s in OFFICIAL_COLOUR]
    variants = tuple(VARIANTS)
    tasks = []
    plan = {}
    for s in seqs:
        allf = all_rect_frames(s)
        main = _spread(allf, args.n_validate)
        abl = set(_spread(allf, args.n_ablation))
        plan[s] = dict(n_all=len(allf), main=main, ablation=sorted(abl))
        for f in main:
            tasks.append((s, f, variants if f in abl else ('official',)))
        for f in sorted(abl - set(main)):
            tasks.append((s, f, variants))
    aggs = {s: {v: Agg() for v in variants} for s in seqs}
    t0 = time.time()
    with _pool(args.workers, variants) as pool:
        for i, r in enumerate(pool.imap_unordered(_val_job, tasks, chunksize=4), 1):
            in_main = r['frame'] in plan[r['seq']]['main']
            in_abl = r['frame'] in plan[r['seq']]['ablation']
            for v, sm in r['sums'].items():
                if v == 'official' and in_main:
                    aggs[r['seq']]['official'].add(sm, r['frame'])
                if in_abl:     # every variant, 'official' included, on the same ablation frames
                    key = 'official@ablation' if v == 'official' else v
                    aggs[r['seq']].setdefault(key, Agg()).add(sm, r['frame'])
            _progress(i, len(tasks), t0, 'validate')
    maps32 = make_maps('float32', 'CV_32FC1')
    maps64 = make_maps('float64', 'CV_32FC1')
    q32 = [np.rint(m.astype(np.float64) * 32).astype(np.int64) for m in maps32]
    q64 = [np.rint(m.astype(np.float64) * 32).astype(np.int64) for m in maps64]
    ix, iy = q32[0] >> 5, q32[1] >> 5           # integer sample position after the 1/32 px quantisation
    taps_out_x = (ix - 1 < 0) | (ix + 2 > SRC_SHAPE[1] - 1)
    taps_out_y = (iy - 1 < 0) | (iy + 2 > SRC_SHAPE[0] - 1)
    rows_out = np.unique(np.nonzero(taps_out_x | taps_out_y)[0]).tolist()
    geom = dict(
        map_range_px=dict(x=[float(maps32[0].min()), float(maps32[0].max())],
                          y=[float(maps32[1].min()), float(maps32[1].max())]),
        source_size=[SRC_SHAPE[1], SRC_SHAPE[0]],
        all_sample_centres_inside_source=bool((maps32[0] >= 0).all() and (maps32[0] <= SRC_SHAPE[1] - 1).all()
                                              and (maps32[1] >= 0).all() and (maps32[1] <= SRC_SHAPE[0] - 1).all()),
        n_px_bicubic_taps_outside_source=int((taps_out_x | taps_out_y).sum()),
        rows_with_bicubic_taps_outside_source=rows_out,
        max_abs_map_diff_float32_vs_float64_calib_px=dict(x=float(np.abs(maps32[0] - maps64[0]).max()),
                                                          y=float(np.abs(maps32[1] - maps64[1]).max())),
        frac_px_fixed_point_position_differs_float32_vs_float64_calib=float(
            ((q32[0] != q64[0]) | (q32[1] != q64[1])).mean()),
        note=('cv2.remap quantises float maps to 1/32 px (INTER_TAB_SIZE 32, round half to even). Bit-exact '
              'equality of every pixel therefore means the official images use the same sample positions at '
              'every pixel (same K_00, D_00, R_rect_00 and P_rect_00), the same bicubic kernel (a = -0.75) and '
              'zero padding for the kernel taps that fall outside the 1392 x 512 source.'),
    )
    rec = dict(
        created=_now(), script=str(SCRIPT), metric_note=METRIC_NOTE, variants=VARIANTS,
        frames={s: dict(n_all_frames=plan[s]['n_all'], n_main=len(plan[s]['main']),
                        n_ablation=len(plan[s]['ablation']),
                        rule=f'evenly spread over the sorted official data_rect listing (np.linspace, '
                             f'{args.n_validate} main, {args.n_ablation} ablation)',
                        main=plan[s]['main'], ablation=plan[s]['ablation']) for s in seqs},
        official={s: aggs[s]['official'].result() for s in seqs},
        ablation={s: {'official': aggs[s].get('official@ablation', Agg()).result(),
                      **{v: aggs[s][v].result() for v in variants if v != 'official'}} for s in seqs},
        geometry=geom,
    )
    _write_json(OUT_ROOT / 'validation.json', rec)
    for s in seqs:
        o = rec['official'][s]
        print(f'{s}: {o["n_frames"]} frames, identical {o["identical_frames"]}, mean|d| {o["mean_abs_diff"]}, '
              f'max {o["max_abs_diff"]}, PSNR {o["psnr_db"]}, frac>2 {o["frac_px_absdiff_gt2"]}')
        for v, a in rec['ablation'][s].items():
            print(f'    {v:18s} identical {a["identical_frames"]}/{a["n_frames"]}  mean|d| {a["mean_abs_diff"]}  '
                  f'max {a["max_abs_diff"]}  PSNR {a["psnr_db"]}  frac>2 {a["frac_px_absdiff_gt2"]:.3g}  '
                  f'px differ {a["frac_px_differ"]:.3g}')
    return rec


def cmd_grey(args: argparse.Namespace) -> Dict[str, Any]:
    """Local grey data_rect vs grey conversions of this rectification, and vs candidate grey pipelines."""
    seqs = [s for s in args.seqs if s in LOCAL_GREY]
    tasks = []
    plan = {}
    for s in seqs:
        plan[s] = _spread(all_rect_frames(s), args.n_grey)
        tasks += [(s, f) for f in plan[s]]
    aggs = {s: {k: Agg() for k in GREY_VARIANTS} for s in seqs}
    modes: Dict[str, set] = {s: set() for s in seqs}
    t0 = time.time()
    with _pool(args.workers, ('official',)) as pool:
        for i, r in enumerate(pool.imap_unordered(_grey_job, tasks, chunksize=4), 1):
            modes[r['seq']].add(r['mode'])
            for k, sm in r['sums'].items():
                aggs[r['seq']][k].add(sm, r['frame'])
            _progress(i, len(tasks), t0, 'grey')
    rec = dict(created=_now(), script=str(SCRIPT), metric_note=METRIC_NOTE.replace('per channel', '(one channel)'),
               candidates=GREY_VARIANTS,
               frames={s: dict(n=len(plan[s]), rule=f'evenly spread over the sorted data_rect listing '
                                                    f'({args.n_grey})', frames=plan[s]) for s in seqs},
               existing_grey_pil_modes={s: sorted(m) for s, m in modes.items()},
               results={s: {k: a.result() for k, a in aggs[s].items()} for s in seqs})
    exact = {s: [k for k, a in rec['results'][s].items() if a['identical_frames'] == a['n_frames']] for s in seqs}
    rec['bit_exact_candidates'] = exact
    _write_json(OUT_ROOT / 'grey_check.json', rec)
    for s in seqs:
        print(f'{s}: modes {rec["existing_grey_pil_modes"][s]}, bit-exact: {exact[s]}')
        for k, a in rec['results'][s].items():
            print(f'    {k:40s} identical {a["identical_frames"]}/{a["n_frames"]}  mean|d| {a["mean_abs_diff"]["L"]}  '
                  f'max {a["max_abs_diff"]}  PSNR {a["psnr_db"]}  frac>2 {a["frac_px_absdiff_gt2"]:.3g}  '
                  f'px differ {a["frac_px_differ"]:.3g}')
    return rec


def _estimate_bytes(frames: Dict[str, List[int]], per_seq: int = 6) -> Dict[str, Any]:
    cv2.setNumThreads(1)
    maps = make_maps('float32', 'CV_32FC1')
    est = {}
    for s, fr in frames.items():
        sizes = []
        for f in _spread(fr, per_seq):
            ok, buf = cv2.imencode('.png', rectify(_read_src(s, f), maps))
            sizes.append(len(buf))
        est[s] = int(np.mean(sizes) * len(fr))
    return dict(per_seq=est, total=int(sum(est.values())))


def _existing_out_bytes() -> int:
    tot = 0
    if OUT_ROOT.exists():
        for dp, _, fns in os.walk(OUT_ROOT):
            for fn in fns:
                tot += os.path.getsize(os.path.join(dp, fn))
    return tot


def cmd_write(args: argparse.Namespace) -> Dict[str, Any]:
    seqs = list(args.seqs)
    frames, fmeta = frame_lists(seqs)
    for s in seqs:                                   # every source exists under the same name
        have = set(os.listdir(src_dir(s)))
        miss = [f for f in frames[s] if f'{f:010d}.png' not in have]
        if miss:
            raise RuntimeError(f'{s}: {len(miss)} frames have no data_rgb source, e.g. {miss[:5]}')
    est = _estimate_bytes(frames)
    du = shutil.disk_usage(OUT_ROOT.parent)
    existing = _existing_out_bytes()
    need = max(0, est['total'] - existing)
    free_after = du.free - need
    space = dict(disk=str(OUT_ROOT.parent), total_bytes=du.total, free_bytes_before=du.free,
                 estimate_bytes=est['total'], estimate_per_seq_bytes=est['per_seq'], existing_out_bytes=existing,
                 free_after_estimate_bytes=free_after, min_free_gb=MIN_FREE_GB)
    print(f'frames {sum(len(v) for v in frames.values())} ({ {s: len(v) for s, v in frames.items()} }); estimate '
          f'{est["total"] / 1e9:.2f} GB; free {du.free / 1e9:.1f} GB -> {free_after / 1e9:.1f} GB after', flush=True)
    if free_after < MIN_FREE_GB * 1e9:
        raise SystemExit(f'refusing to write: {free_after / 1e9:.1f} GB would remain free (< {MIN_FREE_GB} GB)')
    if args.dry_run:
        return dict(dry_run=True, space=space, frame_check=fmeta)
    for s in seqs:
        _mkdir(out_dir(s))
    tasks = [(s, f, s in OFFICIAL_COLOUR) for s in seqs for f in frames[s]]
    per = {s: dict(written=0, kept=0, bytes=0, pix={}) for s in seqs}
    off = {s: Agg() for s in seqs if s in OFFICIAL_COLOUR}
    pil_bad: List[Tuple[str, int]] = []
    t0 = time.time()
    with _pool(args.workers, ('official',)) as pool:
        for i, r in enumerate(pool.imap_unordered(_write_job, tasks, chunksize=8), 1):
            p = per[r['seq']]
            p[r['status']] += 1
            p['bytes'] += r['bytes']
            p['pix'][r['frame']] = r['pixel_sha256']
            if 'sums' in r:
                off[r['seq']].add(r['sums'], r['frame'])
                if not r['pil_rgb_equal']:
                    pil_bad.append((r['seq'], r['frame']))
            _progress(i, len(tasks), t0, 'write')
    elapsed = time.time() - t0
    seq_rec = {}
    for s in seqs:
        names = sorted(os.listdir(out_dir(s)))
        pngs = [n for n in names if n.endswith('.png')]
        others = [n for n in names if not n.endswith('.png')]
        expect = [f'{f:010d}.png' for f in frames[s]]
        if pngs != expect or others:
            raise RuntimeError(f'{s}: output listing differs from the frame list (extra {sorted(set(pngs) - set(expect))[:5]}, '
                               f'missing {sorted(set(expect) - set(pngs))[:5]}, other files {others[:5]})')
        on_disk = sum((out_dir(s) / n).stat().st_size for n in pngs)
        dig = hashlib.sha256(''.join(per[s]['pix'][f] for f in frames[s]).encode()).hexdigest()
        seq_rec[s] = dict(n_files=len(pngs), n_frames=len(frames[s]), written=per[s]['written'], kept=per[s]['kept'],
                          bytes=on_disk, first=frames[s][0], last=frames[s][-1], frames_sha256=_frames_sha(frames[s]),
                          pixel_digest_sha256=dig, dir=str(out_dir(s)))
    rec = dict(created=_now(), script=str(SCRIPT), elapsed_s=round(elapsed, 1), workers=args.workers, space=space,
               frame_check=fmeta, per_seq=seq_rec,
               official_comparison={s: a.result() for s, a in off.items()},
               official_pil_rgb_mismatch=pil_bad,
               frames={s: frames[s] for s in seqs},
               pixel_digest_note='sha256 of the concatenated per-frame hex sha256 of the RGB uint8 pixel bytes '
                                 '(row-major H x W x 3), in frame order')
    du2 = shutil.disk_usage(OUT_ROOT.parent)
    rec['space']['free_bytes_after'] = du2.free
    _write_json(OUT_ROOT / 'write_log.json', rec)
    for s in seqs:
        r = seq_rec[s]
        extra = ''
        if s in off:
            o = rec['official_comparison'][s]
            extra = (f'  vs official: identical {o["identical_frames"]}/{o["n_frames"]}, max {o["max_abs_diff"]}, '
                     f'PSNR {o["psnr_db"]}')
        print(f'{s}: {r["n_files"]} files, {r["bytes"] / 1e9:.3f} GB (written {r["written"]}, kept {r["kept"]}){extra}')
    if pil_bad:
        print(f'PIL RGB mismatch vs official: {pil_bad[:10]}')
    return rec


def _calib_files() -> Dict[str, Any]:
    d = KITTI_ROOT / 'calibration'
    return {p.name: dict(sha256=_sha256_file(p), bytes=p.stat().st_size, used=(p.name == 'perspective.txt'))
            for p in sorted(d.iterdir()) if p.is_file()}


def cmd_manifest(args: argparse.Namespace) -> Dict[str, Any]:
    from PIL import __version__ as pil_version
    val = _read_json(OUT_ROOT / 'validation.json')
    grey = _read_json(OUT_ROOT / 'grey_check.json')
    wl = _read_json(OUT_ROOT / 'write_log.json')
    p32 = rect_params('float32')
    p64 = parse_perspective(KITTI_ROOT / 'calibration' / 'perspective.txt')
    maps = make_maps('float32', 'CV_32FC1')
    man = dict(
        title='KITTI-360 image_00 colour rectified frames (LC2++ rerun, decision Q34)',
        created=_now(),
        script=dict(path=str(SCRIPT), sha256=_sha256_file(SCRIPT),
                    invocation='CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 nice -n 19 python3 -m '
                               'lc2rerun.tools.kitti_rect_rgb all'),
        environment=dict(python=sys.version.split()[0], numpy=np.__version__, opencv=cv2.__version__,
                         pillow=pil_version, platform=platform.platform(), host=socket.gethostname()),
        source=dict(dataset_root=str(KITTI_ROOT), images='data_2d_raw/<seq>/image_00/data_rgb/<frame:010d>.png '
                    '(unrectified colour, 1392 x 512, 8-bit RGB)', read_with='cv2.imread(path, cv2.IMREAD_UNCHANGED)'),
        output=dict(root=str(OUT_ROOT), images='data_2d_raw/<seq>/image_00/data_rect/<frame:010d>.png',
                    format='PNG, 8-bit RGB, 1408 x 376, lossless (cv2.imencode(".png") default parameters, '
                           'written atomically, read back and compared pixel for pixel)'),
        calibration=dict(dir=str(KITTI_ROOT / 'calibration'), files=_calib_files(),
                         values_from_file={k: p64[k].tolist() for k in ('K_00', 'D_00', 'R_rect_00', 'P_rect_00',
                                                                         'S_00', 'S_rect_00')}),
        rectification=dict(
            K=p32['K'].tolist(), D=p32['D'].tolist(), R=p32['R'].tolist(), P=p32['P'].tolist(),
            dtype='float32 (each matrix cast to float32; OpenCV converts to double internally)',
            K_note='K_00 with K[2,2] set to 1 (the file has 0; OpenCV reads only fx, fy, cx, cy, so the map is '
                   'identical either way)',
            D_order='k1 k2 p1 p2 k3 (OpenCV)',
            map_call='cv2.initUndistortRectifyMap(K, D, R_rect_00, P_rect_00[:, :3], (1408, 376), cv2.CV_32FC1)',
            remap_call='cv2.remap(src_bgr, map_x, map_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, '
                       'borderValue=0)',
            map_sha256=_maps_sha(maps),
            output_size=[1408, 376],
            colour='3-channel colour throughout (BGR in memory, RGB in the PNG); no grey conversion'),
        validation=dict(
            reference='official colour image_00/data_rect of 0004, 0007, 0010 (KITTI-360 release)',
            metric_note=val['metric_note'],
            sample=dict(official=val['official'],
                        frames={s: {k: v for k, v in d.items() if k not in ('main', 'ablation')}
                                for s, d in val['frames'].items()}),
            written_frames_vs_official=wl['official_comparison'],
            written_frames_pil_rgb_mismatch=wl['official_pil_rgb_mismatch'],
            ablation=val['ablation'], geometry=val['geometry'],
            records=['validation.json', 'write_log.json']),
        grey_check=dict(
            question='are the local grey data_rect files (written 2026-02-18/20) a grey version of this '
                     'rectification?',
            candidates=grey['candidates'], bit_exact_candidates=grey['bit_exact_candidates'],
            existing_grey_pil_modes=grey['existing_grey_pil_modes'],
            frames={s: {'n': d['n'], 'rule': d['rule']} for s, d in grey['frames'].items()},
            results=grey['results'], record='grey_check.json'),
        frame_rule=dict(
            rule='sorted(int(name[:-4]) for name in os.listdir(<dataset_root>/data_2d_raw/<seq>/image_00/data_rect) '
                 'if name.endswith(".png"))[::5], keeping frames that are keys of data_poses/<seq>/poses.txt',
            source='lc2rerun/datasets/kitti360.py Kitti360Adapter.frame_table (kitti360.subsample = 5)',
            verification=wl['frame_check'],
            caution=('This root holds only these frames. Listing its data_rect and applying [::5] again selects '
                     'every 25th frame; take rows from the original data_rect listing or from `frames` below.')),
        per_seq={s: dict(**d, role=('eval' if s in EVAL_SEQS else 'lc2_train'),
                         original_data_rect=('official colour' if s in OFFICIAL_COLOUR else
                                             'local grey (2026-02-18/20)'))
                 for s, d in wl['per_seq'].items()},
        totals=dict(n_files=sum(d['n_files'] for d in wl['per_seq'].values()),
                    bytes=sum(d['bytes'] for d in wl['per_seq'].values())),
        space=wl['space'],
        frames=wl['frames'],
    )
    _write_json(OUT_ROOT / 'manifest.json', man)
    print(f'manifest: {OUT_ROOT / "manifest.json"}  ({man["totals"]["n_files"]} files, '
          f'{man["totals"]["bytes"] / 1e9:.3f} GB)')
    return man


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('cmd', choices=['validate', 'grey', 'write', 'manifest', 'all'])
    ap.add_argument('--seqs', nargs='+', default=list(ALL_SEQS), choices=list(ALL_SEQS))
    ap.add_argument('--workers', type=int, default=MAX_WORKERS)
    ap.add_argument('--n-validate', type=int, default=300, help='frames per official sequence (spread)')
    ap.add_argument('--n-ablation', type=int, default=30, help='frames per official sequence for every variant')
    ap.add_argument('--n-grey', type=int, default=200, help='frames per local grey sequence (spread)')
    ap.add_argument('--dry-run', action='store_true', help='write: frame lists, size estimate and space check only')
    args = ap.parse_args(argv)
    try:
        os.nice(max(0, 19 - os.nice(0)))
    except OSError:
        pass
    cv2.setNumThreads(1)
    if args.workers > MAX_WORKERS:
        raise SystemExit(f'--workers is capped at {MAX_WORKERS}')
    if args.cmd in ('manifest', 'all') and list(args.seqs) != list(ALL_SEQS):
        raise SystemExit('manifest / all cover all nine sequences')
    _mkdir(OUT_ROOT)
    t0 = time.time()
    if args.cmd in ('validate', 'all'):
        cmd_validate(args)
    if args.cmd in ('grey', 'all'):
        cmd_grey(args)
    if args.cmd in ('write', 'all'):
        cmd_write(args)
    if args.cmd in ('manifest', 'all') and not args.dry_run:
        cmd_manifest(args)
    print(f'done in {time.time() - t0:.0f} s')
    return 0


if __name__ == '__main__':
    sys.exit(main())
