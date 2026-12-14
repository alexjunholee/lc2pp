"""Shared contracts of the LC2++ rerun harness (lc2rerun), 2026-10-17.

Every parallel implementer imports from this module and follows it exactly. Design: docs/RERUN_SPEC_v2.md.

What lives here
  * identities that must agree byte for byte across modules: FrameRef, SideRef, PairKey (canonical string,
    per-pair seed, shard), variant ids, the raw-match encoding (x16 int16), PnP configuration ids, stable hashes;
  * the data records: Frame, FrameTable, GTTable, QueryList, DbList, Tops, RawMatches, MatchRecord, PnPResult,
    PairRecord, ChunkHeader, Candidate, QueryRecord, Selection, table cells, GateRecord;
  * the protocols that implementations satisfy: DatasetAdapter, RetrievalPlugin, Matcher, MatchStore;
  * the config schema (dataclasses with defaults), the legacy-only value registry and the open author decisions;
  * per-module function contracts (classes named *_api whose static methods give the exact names, signatures and
    docstrings that lc2rerun/<module>.py must provide) and check_conformance() to test them.

What does not live here: anything heavy. This module imports only the standard library and numpy, so the PnP pool
(spawned workers) and the CPU tests import it cheaply. No torch, cv2 or PIL at import time.

Ground-truth convention (non-negotiable, used by every direction, pairing and dataset):
  a = the frame whose image gives the 2D points, b = the frame whose depth lifts the 3D points.
  PnP returns T_ab (b-camera points into the a-camera); ground truth T_ab = inv(T_w_a) @ T_w_b, where
  T_w_a = T_w_rgb[a] if a shows RGB else T_w_dep[a], and T_w_b = T_w_dep[b] always (b's depth lifts the points).
  KITTI camera poses are in the rectified image_00 frame: poses @ T_cam_pose @ inv(R_rect).
"""
from __future__ import annotations

import dataclasses
import hashlib
import inspect
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import (TYPE_CHECKING, Any, Callable, Dict, Iterable, Iterator, List, Literal, Mapping, Optional,
                    Protocol, Sequence, Tuple, Union, runtime_checkable)

import numpy as np

if TYPE_CHECKING:  # typing only; never imported at runtime here
    from PIL import Image as _PILImage  # noqa: F401

API_VERSION = '2026-10-17.v2'

# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Vocabulary
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

DatasetName = Literal['kitti360', 'vivid', 'boreas']
Appearance = Literal['rgb', 'depth']          # what the matcher sees on one side of a pair
Direction = Literal['c2l', 'l2c', 'c2c', 'l2l']  # c2c / l2l: retrieval-only rows (Table V C row) or deferred Table IV
Role = Literal['query', 'db']
Purpose = Literal['match', 'retrieval', 'train']

DATASETS: Tuple[str, ...] = ('kitti360', 'vivid', 'boreas')

# exit codes shared by every CLI step and the chain scripts
EXIT_OK = 0            # step complete
EXIT_MISSING = 2       # needed pairs/records still missing (retry-able); chain restarts the step
EXIT_PROVENANCE = 3    # a store/cache was opened with another matcher_id, pnp configuration or variant
EXIT_GATE = 4          # a required regression gate is not valid for the current module hashes
EXIT_CONFIG = 5        # the config failed validation (legacy-only value under protocol new, missing DT, ...)

# failure policy of run_pilot.py (kept), see spec section 8
CUDA_ERR: Tuple[str, ...] = ('CUDA', 'CUBLAS', 'CUDNN', 'cuDNN', 'cudnn', 'device-side')
MAX_CONSECUTIVE_FAILURES = 20   # more than this many consecutive matcher exceptions aborts the shard
MAX_ATTEMPTS = 3                # an err-tagged key is retried on resume until this many attempts, then failed_final

# raw-match encoding (pilot format): pixel coordinates x16 as int16, confidence float16, lift depth float32
QUANT = 16
MAX_IMAGE_PX = 2047             # int16 / 16; the largest image is KITTI at 1408 px

CONF_THR = 0.95                 # r_hi = fraction of all matches with confidence >= CONF_THR
FORBIDDEN_IN_IDS = ('|', '@', '#', '\n')


class ApiError(Exception):
    """Base class of harness errors that carry an exit code."""
    exit_code = 1


class ConfigError(ApiError):
    exit_code = EXIT_CONFIG


class GateError(ApiError):
    exit_code = EXIT_GATE


class ProvenanceError(ApiError):
    exit_code = EXIT_PROVENANCE


class MissingPairs(ApiError):
    """Raised by evaluation when a needed (key, pnp_id) record is absent from the store."""
    exit_code = EXIT_MISSING

    def __init__(self, keys: Sequence[str], where: str = ''):
        self.keys = list(keys)
        super().__init__(f'{len(self.keys)} needed pairs missing{(" in " + where) if where else ""}, '
                         f'e.g. {self.keys[:3]}')


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Stable hashing
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def _canon(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {k: _canon(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, Mapping):
        return {str(k): _canon(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_canon(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return {'__nd__': obj.dtype.str, 'shape': list(obj.shape),
                'sha': hashlib.blake2b(np.ascontiguousarray(obj).tobytes(), digest_size=16).hexdigest()}
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return repr(f) if not math.isfinite(f) else f
    if isinstance(obj, Path):
        return str(obj)
    return obj


def canonical_json(obj: Any) -> str:
    """Canonical JSON (sorted keys, no whitespace, arrays hashed) used for every config/plan/list hash."""
    return json.dumps(_canon(obj), sort_keys=True, separators=(',', ':'), default=str)


def stable_hash(obj: Any, n: int = 12) -> str:
    """Hex digest (blake2b) of canonical_json(obj); n hex characters (default 12)."""
    return hashlib.blake2b(canonical_json(obj).encode(), digest_size=32).hexdigest()[:n]


def _check_id(s: str, what: str) -> str:
    if any(c in s for c in FORBIDDEN_IN_IDS):
        raise ValueError(f'{what} {s!r} contains one of {FORBIDDEN_IN_IDS}')
    return s


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Frames, variants, pair keys
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True, order=True)
class FrameRef:
    """One row of a sequence's FrameTable. idx is the row position, stable across protocols and runs.

    KITTI-360: rows = sorted image_00/data_rect frames, every 5th, kept when the frame has a pose (0000: 2107 rows).
    VIVID: rows = every 5th range_timelists entry, ALL kept (Frame.has_gt flags), so pilot frame_idx maps 1:1.
    Boreas: rows = observation pairs; map drive: every LiDAR scan with a pose + nearest camera <= 50 ms;
            query drives: every locally available camera frame + nearest scan <= 50 ms.
    """
    ds: str
    seq: str
    idx: int

    def __post_init__(self):
        _check_id(self.ds, 'ds')
        _check_id(self.seq, 'seq')
        if '/' in self.seq or '/' in self.ds:
            raise ValueError(f'"/" not allowed in ds/seq: {self.ds!r}/{self.seq!r}')

    def id(self) -> str:
        return f'{self.ds}/{self.seq}/{int(self.idx)}'

    @staticmethod
    def parse(s: str) -> 'FrameRef':
        ds, seq, idx = s.split('/')
        return FrameRef(ds, seq, int(idx))


@dataclass(frozen=True)
class CamVariant:
    """Everything that changes the pixels of an RGB image handed to the matcher or to retrieval.

    source: 'image_00_rect' (KITTI), 'vpr_raw' | 'img' (VIVID), 'camera' (Boreas).
    dt: VIVID camera offset (camera_ts = lidar_ts + dt + drift * lidar_ts); None elsewhere.
    drift: VIVID camera clock drift against the LiDAR device clock (vivid.dt_source line, about 84 ppm); 0 elsewhere.
    undistort: 'none' | 'fisheye_b0' (cv2.fisheye to K_pin, balance 0; VIVID matching).
    scale: Boreas 0.4 (PNG 2448x2048 -> cv2.resize 979x819); 1.0 elsewhere.
    size: (W, H) after undistortion/resizing (matching) - retrieval squashes to 224 later and records that in the
          retrieval setting, not here.
    """
    ds: str
    source: str
    size: Tuple[int, int]
    dt: Optional[float] = None
    undistort: str = 'none'
    scale: float = 1.0
    drift: float = 0.0

    def camera_ts(self, lidar_ts):
        """Camera-clock time of a LiDAR-clock time under this variant's clock (VIVID)."""
        return lidar_ts + self.dt + self.drift * lidar_ts

    def lidar_ts(self, camera_ts):
        """Inverse of camera_ts (the image time in the LiDAR clock)."""
        return (camera_ts - self.dt) / (1.0 + self.drift)

    def id(self) -> str:
        parts = [self.ds, self.source]
        if self.dt is not None:
            parts.append(f'dt={self.dt:.6f}')
        if self.drift:
            parts.append(f'drift={self.drift * 1e6:.4f}ppm')
        parts += [self.undistort, f's{self.scale:g}', f'{self.size[0]}x{self.size[1]}']
        return _check_id(':'.join(parts), 'cam variant')


@dataclass(frozen=True)
class DepthVariant:
    """Everything that changes a rendered depth map (float32, camera pinhole frame at LiDAR time).

    kind: 's1' (single observation-time scan) | 'acc5' (scans t-half_window..t+half_window moved into the frame).
    pinhole: id of the pinhole the depth is rendered in (same K as the paired camera variant; asserted per pair).
    poses: for acc5, the pose source used to move the neighbour scans: 'gt' (map/DB side), 'gt_upper_bound'
           (query side with GT poses; outputs are labelled upper bound), 'odometry:<name>' (e.g. kiss_icp).
    """
    ds: str
    kind: str
    pinhole: str
    size: Tuple[int, int]
    fill_px: int = 15
    r_min: float = 0.5
    r_max: float = 80.0
    half_window: int = 0
    poses: str = 'none'
    deskew: bool = False

    def id(self) -> str:
        parts = [self.kind, f'r{self.r_min:g}-{self.r_max:g}', f'f{self.fill_px}', f'{self.size[0]}x{self.size[1]}',
                 f'pin={self.pinhole}']
        if self.kind != 's1':
            parts += [f'w{self.half_window}', f'p={self.poses}'] + (['deskew'] if self.deskew else [])
        return _check_id(':'.join(parts), 'depth variant')


@dataclass(frozen=True, order=True)
class SideRef:
    """One side of a pair: the frame, what the matcher sees there, and the variant id of that appearance."""
    frame: FrameRef
    appearance: str   # 'rgb' | 'depth'
    variant: str      # CamVariant.id() if appearance == 'rgb' else DepthVariant.id()

    def __post_init__(self):
        if self.appearance not in ('rgb', 'depth'):
            raise ValueError(f'appearance must be rgb|depth, got {self.appearance!r}')
        _check_id(self.variant, 'variant')

    def id(self) -> str:
        return f'{self.frame.id()}@{self.appearance}@{self.variant}'

    @staticmethod
    def parse(s: str) -> 'SideRef':
        fr, app, var = s.split('@')
        return SideRef(FrameRef.parse(fr), app, var)


@dataclass(frozen=True, order=True)
class PairKey:
    """Canonical identity of one matcher call. The store holds no GT and no protocol; a key is shared by every
    experiment (direction, setting, K, protocol) whose matcher inputs are identical.

    a: side whose image gives the 2D points (matcher input 0).  b: side whose matched pixels are lifted.
    lift: DepthVariant id of b's depth that lifts b's matched pixels to 3D (== b.variant when b shows depth).
    matcher_id: e.g. 'minima_roma_large'; the matcher is always called as matcher(img_a, img_b).
    """
    a: SideRef
    b: SideRef
    lift: str
    matcher_id: str

    def __post_init__(self):
        _check_id(self.lift, 'lift variant')
        _check_id(self.matcher_id, 'matcher_id')
        if self.b.appearance == 'depth' and self.lift != self.b.variant:
            raise ValueError('b shows depth, so its lift variant must equal its appearance variant')

    def key_str(self) -> str:
        return f'{self.matcher_id}|{self.a.id()}|{self.b.id()}|lift={self.lift}'

    __str__ = key_str

    @staticmethod
    def parse(s: str) -> 'PairKey':
        m, a, b, lift = s.split('|')
        assert lift.startswith('lift=')
        return PairKey(SideRef.parse(a), SideRef.parse(b), lift[5:], m)

    def seed(self) -> int:
        """Per-pair seed for torch.manual_seed before the matcher call (RoMa sampling is the only random stage;
        cv2 P3P-RANSAC uses a fixed internal RNG and is deterministic for identical inputs)."""
        return int.from_bytes(hashlib.blake2b(self.key_str().encode(), digest_size=8).digest(), 'little') % (2 ** 31)

    def shard(self, n: int) -> int:
        """Stable shard assignment in [0, n)."""
        return int.from_bytes(hashlib.blake2b((self.key_str() + '#shard').encode(), digest_size=8).digest(),
                              'little') % n

    def same_ts(self) -> bool:
        """True when both sides are the same row of the same sequence (opposite-modality frame at the query time)."""
        return self.a.frame == self.b.frame

    def sort_key(self) -> Tuple:
        """Order inside a shard: group by b (depth map / image loads once), then a."""
        return (self.b.frame.seq, self.b.frame.idx, self.b.variant, self.a.frame.seq, self.a.frame.idx, self.a.variant)

    @staticmethod
    def for_direction(direction: str, query: FrameRef, cand: FrameRef,
                      cam_variant: Callable[[FrameRef, str], str],
                      depth_variant: Callable[[FrameRef, str], str],
                      matcher_id: str) -> 'PairKey':
        """The key of one (query, candidate) pair of a cross-modal direction.

        cam_variant(ref, role) / depth_variant(ref, role) return variant ids; role is 'query' or 'db' (the query
        side may use another variant, e.g. acc5 with odometry or the labelled GT upper bound).
          c2l: a = query RGB,      b = candidate depth (lift = candidate depth)
          l2c: a = candidate RGB,  b = query depth     (lift = query depth)
        Same-modality and Table IV pairings (deferred) are built with the PairKey constructor directly.
        """
        if direction == 'c2l':
            dv = depth_variant(cand, 'db')
            return PairKey(SideRef(query, 'rgb', cam_variant(query, 'query')), SideRef(cand, 'depth', dv), dv, matcher_id)
        if direction == 'l2c':
            dv = depth_variant(query, 'query')
            return PairKey(SideRef(cand, 'rgb', cam_variant(cand, 'db')), SideRef(query, 'depth', dv), dv, matcher_id)
        raise ValueError(f'for_direction handles c2l/l2c only, got {direction!r}')

    def query_is_a(self, direction: str) -> bool:
        return direction in ('c2l', 'c2c', 'l2l')


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Frame tables, ground truth, query and database lists
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True, eq=False)
class Calib:
    """Pinhole used by matching and PnP for one variant: K (3x3 float64), image size. PnP requires K_a == K_b."""
    K: np.ndarray
    W: int
    H: int
    variant: str

    def same_pinhole(self, other: 'Calib', tol: float = 1e-9) -> bool:
        return self.W == other.W and self.H == other.H and bool(np.allclose(self.K, other.K, atol=tol, rtol=0))


@dataclass
class Frame:
    """One FrameTable row. Times in seconds (Boreas microsecond stamps are converted; raw stamps kept in extra).

    t_ref: the row's reference time (LiDAR time for KITTI/VIVID/Boreas map rows, camera time for Boreas query rows).
    has_gt_dep / has_gt_rgb: an interpolable GT pose exists at the depth (LiDAR) time / at the RGB pose time of the
    protocol (VIVID gt_time=image needs both; KITTI and Boreas: both True when the frame has a pose).
    """
    idx: int
    t_ref: float
    t_lidar: Optional[float]
    t_cam: Optional[float]
    cam_path: Optional[str]
    scan_path: Optional[str]
    has_gt_dep: bool
    has_gt_rgb: bool
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def has_gt(self) -> bool:
        return self.has_gt_dep and self.has_gt_rgb


@dataclass
class FrameTable:
    """All rows of one sequence. rule describes how rows were built (hashed into every downstream id)."""
    ds: str
    seq: str
    frames: List[Frame]
    rule: Dict[str, Any]

    def __len__(self) -> int:
        return len(self.frames)

    def ref(self, i: int) -> FrameRef:
        return FrameRef(self.ds, self.seq, int(i))

    def gt_rows(self) -> List[int]:
        return [f.idx for f in self.frames if f.has_gt]

    def hash(self) -> str:
        return stable_hash(dict(ds=self.ds, seq=self.seq, rule=self.rule,
                                rows=[(f.idx, f.t_ref, f.cam_path, f.scan_path, f.has_gt_dep, f.has_gt_rgb)
                                      for f in self.frames]))


@dataclass
class GTTable:
    """Ground-truth camera-pinhole poses of one sequence (NaN-filled where missing).

    T_w_rgb[i]: pose of the RGB image's pinhole frame at the RGB pose time of the protocol.
    T_w_dep[i]: pose of the depth image's pinhole frame = camera frame at LiDAR time (every depth image is rendered
                at the camera of its own platform).
      KITTI   T_w_rgb = T_w_dep = poses[f] @ T_cam_pose @ inv(R_rect)   (synchronised; rectified image_00 frame)
      VIVID   T_w_dep = SLAM(t_lidar + c) @ T_lidar_rgb ; T_w_rgb = SLAM(t_img - dt + c) @ T_lidar_rgb (gt_time=image)
              or = T_w_dep (gt_time=lidar); SLAM interpolated (slerp + linear) between keyframes <= max_gap_s apart.
              pose_time diag: T_w_dep = SLAM(clock(t_lidar - e)), T_w_rgb = SLAM(clock(t_img - DT_slam)) (dt-diag).
              Cross-session (GT v3): a query session's table holds per row one pose per database pass
              (meta['per_pass']); its world_id is 'vivid:<map>#perpass:<query>' and geometry resolves the pass of
              each database row by its LiDAR stamp (gt_relative refuses a row outside every pass).
      Boreas  T_w_rgb = camera_poses(t_cam) ; T_w_dep = lidar_poses(t_scan) @ inv(T_camera_lidar)   (applanix ENU)
    world_id: frame in which the poses live ('kitti360:<seq>', 'vivid:<seq>' (per-session SLAM), 'boreas:enu').
              Relative GT between two tables requires equal world_id (cross-session VIVID needs an alignment).
    gt_id: stable hash of the GT rules (pose frame, clock model, dt, gt_time, interpolation, legacy switches).
    legacy: extra per-row arrays a legacy profile needs (e.g. 'T_w_unrect', 'imu_pos', 'gps2d', 'nearest_0p5').
    """
    ds: str
    seq: str
    gt_id: str
    world_id: str
    T_w_rgb: np.ndarray
    T_w_dep: np.ndarray
    has_rgb: np.ndarray
    has_dep: np.ndarray
    legacy: Dict[str, np.ndarray] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)

    def pose(self, idx: int, which: str) -> np.ndarray:
        """which: 'rgb' | 'dep'. Raises KeyError when the row has no GT for that pose."""
        ok = self.has_rgb if which == 'rgb' else self.has_dep
        if not bool(ok[idx]):
            raise KeyError(f'{self.ds}/{self.seq}/{idx} has no {which} GT pose ({self.gt_id})')
        return (self.T_w_rgb if which == 'rgb' else self.T_w_dep)[idx]


@dataclass(frozen=True)
class QueryRule:
    """How a query list is drawn. rule: 'eval_block' (KITTI frames[N_train:]), 'uniform_gt' (VIVID, n GT rows with
    RandomState(seed), shared by every setting and direction), 'viable_fixed' (one fixed reference retrieval
    ref_setting with SLAM radius_m), 'route_uniform' (Boreas, n anchors at equal arc length over local camera
    frames), 'all_local' (Boreas), legacy rules ('viable_per_row', 'step_subset', 'lora_query_indices')."""
    rule: str
    n: Optional[int] = None
    seed: Optional[int] = None
    ref_setting: Optional[str] = None
    radius_m: float = 25.0


@dataclass
class QueryList:
    ds: str
    seq: str
    rule: QueryRule
    idx: List[int]
    meta: Dict[str, Any] = field(default_factory=dict)

    def refs(self) -> List[FrameRef]:
        return [FrameRef(self.ds, self.seq, i) for i in self.idx]

    def hash(self) -> str:
        return stable_hash(dict(ds=self.ds, seq=self.seq, rule=self.rule, idx=self.idx))


@dataclass
class DbList:
    """Database rows for one (dataset, query sequence, direction). seq of each ref may differ from the query
    sequence (Boreas map drive, cross-session VIVID)."""
    ds: str
    refs: List[FrameRef]
    rule: Dict[str, Any]

    def hash(self) -> str:
        return stable_hash(dict(ds=self.ds, refs=[r.id() for r in self.refs], rule=self.rule))


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Retrieval
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

@dataclass
class Tops:
    """Top-K_max candidate lists of one (dataset, sequence, direction, setting, query list).

    idx[i, j] indexes db.refs; sim holds the cosine similarities. Every K <= K_max is a prefix of the same list.
    Ordering: np.argsort(-sim, axis=1) with the default kind (as every legacy script), then the first K_max.
    """
    ds: str
    seq: str
    direction: str
    setting_id: str
    queries: QueryList
    db: DbList
    idx: np.ndarray            # [Nq, K_max] int32
    sim: np.ndarray            # [Nq, K_max] float32
    K_max: int
    meta: Dict[str, Any] = field(default_factory=dict)

    def cands(self, qi: int, K: Optional[int] = None) -> List[FrameRef]:
        k = self.K_max if K is None else K
        return [self.db.refs[int(j)] for j in self.idx[qi, :k]]

    def hash(self) -> str:
        return stable_hash(dict(setting=self.setting_id, direction=self.direction, q=self.queries.hash(),
                                db=self.db.hash(), idx=self.idx, K=self.K_max))


@dataclass
class RetrievalContext:
    """What a plug-in may look at when it fits state. train rows never include evaluation queries.

    train: 'vocab' -> DB-modality rows for the VLAD vocabulary, 'query_mean' -> rows whose query-modality VLADs give
    the query mean (KITTI: first-80 % block; VIVID: training session; Boreas: map drive), 'db_mean' -> DB rows.
    """
    ds: str
    seq: str
    direction: str
    query: List[FrameRef]
    db: List[FrameRef]
    train: Dict[str, List[FrameRef]]
    adapter: 'DatasetAdapter'
    work_dir: Path
    run_cfg: Any = None


@runtime_checkable
class RetrievalPlugin(Protocol):
    """A retrieval setting. setting_id = stable_hash(plugin name, parameters, adapter hash, image-source ids,
    resize filters); descriptors and tops are cached under it."""
    setting_id: str
    name: str

    def fit(self, ctx: RetrievalContext) -> None:
        """Fit stateful parts (VLAD vocabulary on DB-modality tokens, query/DB means). No-op for CLS/LoRA-CLS."""
        ...

    def describe(self, frames: Sequence[FrameRef], modality: str, role: str) -> np.ndarray:
        """Descriptors [N, D] float32, L2-normalised. modality 'rgb'|'depth'; role 'query'|'db' (VLAD subtracts a
        role-specific mean). Must be deterministic for identical inputs."""
        ...


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Matching records and the raw-match encoding
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

@dataclass
class RawMatches:
    """Matcher output in pixel coordinates of img_a / img_b (float), confidence float32."""
    mk_a: np.ndarray
    mk_b: np.ndarray
    conf: np.ndarray


@dataclass
class MatchRecord:
    """Stored raw matches (about 140 KB per pair at 10k matches). d1 = lift depth at the DEQUANTISED b pixel.

    Match-time PnP runs on decode_matches(record), never on the float matcher output, so every PnP variant
    computed later on CPU from the store equals the match-time result exactly (RANSAC is deterministic).
    """
    mk_a: np.ndarray       # [N, 2] int16, pixel * 16
    mk_b: np.ndarray       # [N, 2] int16, pixel * 16
    conf: np.ndarray       # [N] float16
    d1: np.ndarray         # [N] float32, lift depth at int(dequantised mk_b) (0 where none)
    K: np.ndarray          # [3, 3] float64, pinhole of a and b (asserted equal)
    size_a: Tuple[int, int]
    size_b: Tuple[int, int]

    @property
    def n(self) -> int:
        return int(len(self.conf))


def depth_at(depth: np.ndarray, mk: np.ndarray) -> np.ndarray:
    """Depth at matched pixels exactly as run_pnp did: truncate to int, clip to the image, read depth[v, u]."""
    H, W = depth.shape
    u = np.clip(mk[:, 0].astype(int), 0, W - 1)
    v = np.clip(mk[:, 1].astype(int), 0, H - 1)
    return depth[v, u].astype(np.float32)


def encode_matches(raw: RawMatches, lift_depth: np.ndarray, K: np.ndarray,
                   size_a: Tuple[int, int], size_b: Tuple[int, int]) -> MatchRecord:
    """Quantise matcher output (x16 int16 / float16) and read d1 at the dequantised b pixels."""
    if max(size_a + size_b) > MAX_IMAGE_PX:
        raise ValueError(f'image larger than {MAX_IMAGE_PX} px cannot use the int16 x16 encoding')
    mk_a = np.clip(np.round(np.asarray(raw.mk_a, np.float64).reshape(-1, 2) * QUANT), -32768, 32767).astype(np.int16)
    mk_b = np.clip(np.round(np.asarray(raw.mk_b, np.float64).reshape(-1, 2) * QUANT), -32768, 32767).astype(np.int16)
    conf = np.asarray(raw.conf, np.float32).reshape(-1).astype(np.float16)
    if not (len(mk_a) == len(mk_b) == len(conf)):
        raise ValueError('matcher output lengths differ')
    d1 = depth_at(lift_depth, mk_b.astype(np.float64) / QUANT) if len(mk_b) else np.zeros(0, np.float32)
    return MatchRecord(mk_a, mk_b, conf, d1, np.asarray(K, np.float64), tuple(size_a), tuple(size_b))


def decode_matches(m: MatchRecord) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(mk_a float64, mk_b float64, conf float32, d1 float32) as consumed by every PnP computation."""
    return (m.mk_a.astype(np.float64) / QUANT, m.mk_b.astype(np.float64) / QUANT,
            m.conf.astype(np.float32), m.d1.astype(np.float32))


def conf_stats(conf: np.ndarray, thr: float = CONF_THR) -> Dict[str, float]:
    """summarize_match_conf on the STORED confidences (float16 promoted to float32), so match time and CPU
    recomputation agree exactly. Keys: mconf_mean, mconf_p90, hi_conf_ratio (= r_hi)."""
    c = np.asarray(conf, np.float32).reshape(-1)
    if len(c) == 0:
        return dict(mconf_mean=0.0, mconf_p90=0.0, hi_conf_ratio=0.0)
    return dict(mconf_mean=float(c.mean()), mconf_p90=float(np.percentile(c, 90)), hi_conf_ratio=float((c >= thr).mean()))


@dataclass(frozen=True)
class PnPConfig:
    """P3P-RANSAC on stored matches. Defaults = run_pnp of every evaluation script with the 30 m cap.

    Match filter (in this order): depth_min < d1 < depth_max (depth_max None = no cap), conf >= conf_min,
    d1 >= lift_min, a-pixel row < (1 - bonnet_frac) * H_a. n_valid = matches passing the filter (rho denominator).
    Valid when n_valid >= min_valid and inliers >= min_inliers. refine 'lo' = iterative refinement on the
    inliers and recount at reproj_px (posthoc_variants 'lo').
    """
    iters: int = 10000
    reproj_px: float = 5.0
    confidence: float = 0.999
    min_valid: int = 10
    min_inliers: int = 6
    depth_min: float = 0.1
    depth_max: Optional[float] = 30.0
    conf_min: Optional[float] = None
    lift_min: Optional[float] = None
    bonnet_frac: float = 0.0
    refine: str = 'none'
    method: str = 'p3p'

    def pnp_id(self) -> str:
        cap = 'none' if self.depth_max is None else f'{self.depth_max:g}'
        s = (f'{self.method}_r{self.reproj_px:g}_i{self.iters}_c{self.confidence:g}_v{self.min_valid}'
             f'_n{self.min_inliers}_d{self.depth_min:g}-{cap}')
        if self.conf_min is not None:
            s += f'_cf{self.conf_min:g}'
        if self.lift_min is not None:
            s += f'_lm{self.lift_min:g}'
        if self.bonnet_frac:
            s += f'_bn{self.bonnet_frac:g}'
        if self.refine != 'none':
            s += f'_{self.refine}'
        return s


# named presets (eval.pnp_id refers to these names); 'cap30' is computed at match time, others post hoc on CPU
PNP_PRESETS: Dict[str, PnPConfig] = {
    'cap30': PnPConfig(),
    'capnone': PnPConfig(depth_max=None),
    'conf95': PnPConfig(conf_min=0.95),
    'mindepth3': PnPConfig(lift_min=3.0),
    'bonnet': PnPConfig(bonnet_frac=0.30),     # VIVID only; KITTI/Boreas behave as cap30
    'depth80': PnPConfig(depth_max=80.0),
    'reproj3': PnPConfig(reproj_px=3.0),
    'reproj8': PnPConfig(reproj_px=8.0),
    'lo': PnPConfig(refine='lo'),
}


@dataclass
class PnPResult:
    ok: bool
    R: Optional[np.ndarray]     # [3,3] float64, rotation of T_ab
    t: Optional[np.ndarray]     # [3] float64, translation of T_ab
    inliers: int
    n_valid: int
    ratio: float                # rho = inliers / n_valid (0 when not ok)
    coverage: float = 0.0       # fraction of an 8x8 grid on img_a holding an inlier
    t_pnp: float = 0.0          # seconds inside the worker


@dataclass
class PairRecord:
    """One (key, pnp_id) result. No ground truth, no protocol. s = ratio * hi_conf_ratio (0 when not ok)."""
    key: str
    pnp_id: str
    pnp_ok: bool
    inliers: int
    n_valid: int
    ratio: float
    n_matches: int
    mconf_mean: float
    mconf_p90: float
    hi_conf_ratio: float
    s: float
    R: Optional[np.ndarray] = None
    t: Optional[np.ndarray] = None
    coverage: float = 0.0
    err: Optional[str] = None   # repr(exception) of a non-fatal matcher failure (retried on resume)
    attempt: int = 1
    seed: Optional[int] = None
    seeded: bool = True         # False for pairs imported from the unseeded pilot
    t_match: float = 0.0
    t_pnp: float = 0.0
    chunk: Optional[str] = None
    legacy: Optional[Dict[str, Any]] = None   # imported pilot values (float-match PnP) kept for comparison

    @staticmethod
    def failed(key: str, pnp_id: str, err: Optional[str], attempt: int, seed: Optional[int], t_match: float = 0.0,
               n_matches: int = 0, stats: Optional[Dict[str, float]] = None) -> 'PairRecord':
        st = stats or dict(mconf_mean=0.0, mconf_p90=0.0, hi_conf_ratio=0.0)
        return PairRecord(key, pnp_id, False, 0, 0, 0.0, n_matches, st['mconf_mean'], st['mconf_p90'],
                          st['hi_conf_ratio'], 0.0, err=err, attempt=attempt, seed=seed, t_match=t_match)

    @staticmethod
    def from_pnp(key: str, cfg: PnPConfig, res: PnPResult, m: MatchRecord, *, attempt: int, seed: Optional[int],
                 seeded: bool, t_match: float) -> 'PairRecord':
        st = conf_stats(m.conf)
        ratio = float(res.ratio) if res.ok else 0.0
        return PairRecord(key, cfg.pnp_id(), bool(res.ok), int(res.inliers) if res.ok else 0, int(res.n_valid), ratio,
                          m.n, st['mconf_mean'], st['mconf_p90'], st['hi_conf_ratio'], ratio * st['hi_conf_ratio'],
                          R=res.R, t=res.t, coverage=res.coverage, attempt=attempt, seed=seed, seeded=seeded,
                          t_match=t_match, t_pnp=res.t_pnp)


@dataclass
class ChunkHeader:
    """Provenance of one immutable store chunk (also copied into every eval manifest that reads it)."""
    chunk_id: str
    writer: str                 # '<host>-w<shard>'
    matcher_id: str
    pnp_ids: List[str]
    plan_id: Optional[str]
    config_hash: str
    module_hashes: Dict[str, str]
    external_hashes: Dict[str, str]   # MINIMA weights sha256, RoMa source tree hash, HF snapshot
    env: Dict[str, str]               # python, torch, cuda, cv2, numpy, transformers, peft, xformers, gpu name
    started: float
    ended: float
    n_items: int
    load_avg: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    fake: bool = False


@dataclass
class KeyStatus:
    state: str                  # 'done' | 'err' | 'failed_final'
    attempts: int
    chunk: str


@runtime_checkable
class MatchStore(Protocol):
    """Append-only chunk store (spec section 8.3). Layout:
      {root}/{ds}/{matcher_id}/{writer}/c{n:06d}.m.npz    MatchRecords of the chunk (written first)
      {root}/{ds}/{matcher_id}/{writer}/c{n:06d}.p.pkl    PairRecords + ChunkHeader (written last = commit marker)
      {root}/{ds}/{matcher_id}/pnp/{pnp_id}/{writer}/v{n:06d}.p.pkl   post-hoc PnP variants (records only)
    A chunk is committed iff its .p.pkl exists; an .m.npz without it is an orphan (moved to orphans/, never read).
    Files are written once (tmp + fsync + os.replace) and never rewritten. The done-set is built from the small
    .p.pkl files only. Latest record per (key, pnp_id) wins: a non-err record beats any err record.
    """
    root: Path
    matcher_id: str

    def key_status(self) -> Dict[str, KeyStatus]:
        """Status of every committed key (match-time pnp records), from the .p.pkl files only."""
        ...

    def todo(self, needed: Iterable[str], max_attempts: int = MAX_ATTEMPTS) -> List[str]:
        """Needed keys that are missing or err with attempts < max_attempts, in input order."""
        ...

    def commit_chunk(self, items: Sequence[Tuple[PairKey, Optional[MatchRecord], List[PairRecord]]],
                     header: ChunkHeader) -> str:
        """Atomically commit one chunk (matches first, records last). Returns the chunk id. Raises ProvenanceError
        when header.matcher_id differs from the store's."""
        ...

    def record(self, key: str, pnp_id: str) -> Optional[PairRecord]:
        ...

    def matches(self, key: str) -> Optional[MatchRecord]:
        ...

    def records(self, pnp_id: str) -> Iterator[PairRecord]:
        ...

    def add_pnp_variant(self, pnp_id: str, records: Sequence[PairRecord], header: ChunkHeader) -> str:
        """Commit post-hoc PnP records (CPU recomputation) as an immutable variant chunk."""
        ...


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Dataset adapter and matcher protocols
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

@runtime_checkable
class DatasetAdapter(Protocol):
    """One dataset under one RunConfig. Implementations: datasets/kitti360.py, vivid.py, boreas.py.

    Every method is deterministic and side-effect free except the documented caches under the work root.
    """
    name: str

    def sequences(self, role: str) -> List[str]:
        """role: 'eval' (query sequences), 'train' (LoRA / VLAD-mean sequences), 'map' (DB sequences)."""
        ...

    def frame_table(self, seq: str) -> FrameTable:
        ...

    def gt_table(self, seq: str) -> GTTable:
        """GT under the run's protocol (legacy profiles get their legacy GT; the gt_id says which)."""
        ...

    def cam_variant(self, seq: str, purpose: str) -> CamVariant:
        """purpose 'match' | 'retrieval' | 'train'. One DT per sequence for every purpose (config vivid.dt_offset)."""
        ...

    def depth_variant(self, seq: str, role: str) -> DepthVariant:
        """role 'query' | 'db' (acc5 query side uses odometry or the labelled GT upper bound)."""
        ...

    def calib(self, variant_id: str) -> Calib:
        """Pinhole of a cam or depth variant id."""
        ...

    def load_rgb(self, ref: FrameRef, variant: CamVariant) -> np.ndarray:
        """H x W x 3 uint8 BGR (cv2 convention), processed as the variant says. Raises OSError if unreadable."""
        ...

    def render_depth(self, ref: FrameRef, variant: DepthVariant) -> np.ndarray:
        """float32 H x W depth in the variant's pinhole (0 = no depth). Raw render; render.DepthCache wraps it."""
        ...

    def queries(self, seq: str) -> QueryList:
        ...

    def db(self, seq: str, direction: str) -> DbList:
        ...

    def train_rows(self, seq: str, purpose: str) -> List[FrameRef]:
        """purpose 'lora' | 'vocab' | 'query_mean' | 'plaus_bounds'; never contains evaluation queries."""
        ...

    def mounting_vertical(self, seq: str) -> np.ndarray:
        """Unit vector g (camera frame) of the vehicle's up/down axis for the plausibility gate."""
        ...

    def validate(self) -> List[str]:
        """Problems that must stop a run: missing DT, calibration differing across drives, K_a != K_b, ..."""
        ...


@runtime_checkable
class Matcher(Protocol):
    """matcher(img_a, img_b) with BGR uint8 images; a gives the 2D side, b the lifted side."""
    matcher_id: str

    def __call__(self, img_a: np.ndarray, img_b: np.ndarray) -> RawMatches:
        ...


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Evaluation records and table cells
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

@dataclass
class Candidate:
    """One retrieved candidate of one query with everything evaluation needs (GT attached at evaluation time)."""
    rank: int
    ref: FrameRef
    key: str
    rec: Optional[PairRecord]       # None only for failed_final keys (counted as a candidate without a pose)
    kf: float                       # keyframe distance (eval.kf_centre)
    same_ts: bool
    revisit: bool                   # |t_query - t_candidate| > eval.revisit_dt_s
    T_gt: Optional[np.ndarray]      # ground-truth T_ab of the pair
    rte: Optional[float] = None     # when rec.pnp_ok
    rre: Optional[float] = None
    T_w_q: Optional[np.ndarray] = None   # world pose of the query implied by the estimate (map poses only)
    plaus: Optional[bool] = None
    # VIVID cross-session GT v3: the database pass whose T_map_seq gave T_gt and kf ('<pass id>'; 'outside:<pass id>'
    # when the candidate lies outside every pass of the query row and the pass nearest in time was used); None else
    gt_pass: Optional[str] = None


@dataclass
class QueryRecord:
    run_id: str
    ds: str
    seq: str
    direction: str
    setting_id: str
    pnp_id: str
    query: FrameRef
    cands: List[Candidate]
    T_w_q_gt: Optional[np.ndarray] = None
    labels: Tuple[str, ...] = ()    # e.g. ('upper_bound',)


@dataclass
class Selection:
    index: Optional[int]            # index into cands[:K]; None when fallback 'none' and nothing has a pose
    fallback_used: bool
    s: float
    eta: int
    rho: float
    accepted: bool


@dataclass
class Table2Cell:
    """Table II cell (one dataset/sequence/direction/setting): percentages over ALL queries for Retr./+PnP,
    precision over returned queries for +Verif. verif is None when n_ret == 0 (printed '--')."""
    n: int
    retr: Dict[float, float]
    pnp: Dict[float, float]
    n_ret: int
    verif: Dict[float, Optional[float]]
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Table3Row:
    """Table III row at one s_min: N_v, #, P, R_v, F1_v (F1 from unrounded P and R_v unless legacy)."""
    s_min: float
    n_v: int
    n_ret: int
    P: Optional[float]
    R_v: Optional[float]
    F1: Optional[float]
    mean_rte: Optional[float] = None
    mean_rre: Optional[float] = None


@dataclass
class Table5Cell:
    """Table V cell: Retr.@5, +PnP@5 and +Verif. P(n) at s >= s_min."""
    n: int
    retr5: float
    pnp5: float
    n_ret: int
    verif5: Optional[float]


@dataclass
class RetrCell:
    """Retrieval-only row (baselines, Boreas C row, CLS-vs-VLAD sentence): Acc@1 and top-K recall."""
    n: int
    acc1: Dict[float, float]
    recall_k: Dict[Tuple[int, float], float]


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Config schema
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def _f(default: Any = dataclasses.MISSING, *, factory: Any = None, choices: Optional[Sequence[Any]] = None,
       legacy: Sequence[Any] = (), decision: Optional[str] = None, doc: str = ''):
    """Field with metadata: choices (allowed under protocol new), legacy (allowed only under protocol old:*),
    decision (open author decision id, see OPEN_DECISIONS)."""
    md = dict(choices=tuple(choices) if choices is not None else None, legacy=tuple(legacy), decision=decision, doc=doc)
    if factory is not None:
        return field(default_factory=factory, metadata=md)
    return field(default=default, metadata=md)


@dataclass
class RootsCfg:
    work: str = './work'   # frames/gt/queries/depth/desc/tops/adapters/plan/store/eval/regress/logs
    store: Optional[str] = None      # default {work}/store; may point to another disk (QVO4TB is a QLC SSD that also serves raw data)
    kitti: str = '/path/to/KITTI-360'
    # colour rectified image_00 for every row (kitti360.camera image_00_rect_rgb; lc2rerun/tools/kitti_rect_rgb.py,
    # bit-exact with the official colour data_rect of 0004/0007/0010; rows still come from the dataset listing)
    kitti_rect_rgb: str = '/path/to/KITTI-360-rect-rgb'
    vivid: str = '/path/to/vivid/data'
    vivid_vpr: str = '/path/to/vivid/vpr/driving'
    vivid_calib: str = '/path/to/vivid/calibration/rgblidar.yaml'
    boreas: str = '/path/to/boreas'
    minima: str = '/path/to/MINIMA'
    lc2pp: str = '.'                      # read-only: legacy code, results, checkpoints
    experiments: str = './experiments'          # read-only: Boreas legacy code and results
    pilot: str = './pilot'       # read-only
    manuscript: str = './manuscript'  # read-only: tools/facts-accepted.txt parse
    hf_model: str = 'facebook/dinov3-vitb16-pretrain-lvd1689m'


@dataclass
class KittiCfg:
    seqs: List[str] = _f(factory=lambda: ['0000', '0003', '0007', '0009', '0010'])
    subsample: int = 5
    train_frac: float = 0.8
    pose_frame: str = _f('rectified', choices=['rectified'], legacy=['unrectified'])
    pose_source: str = _f('poses_x_calib', choices=['poses_x_calib', 'cam0_to_world'],
                          doc='gate G-K1 asserts both give the same rectified pose')
    queries: QueryRule = field(default_factory=lambda: QueryRule('eval_block'))
    # [Q34] image_00_rect = the files under data_rect (official colour for 0004/0007/0010; grey files written locally
    # on 2026-02-18/20 for 0000/0002/0003/0005/0006/0009); image_00_rect_rgb = colour for every sequence, one procedure
    camera: str = _f('image_00_rect', choices=['image_00_rect', 'image_00_rect_rgb'], decision='Q34')
    vlad_train_mean: str = _f('first80_block', choices=['first80_block', 'lc2_train_seqs'], decision='Q27')
    acc_odometry: str = _f('none', choices=['none', 'kiss_icp'])   # kiss_icp exists for 0000/0009 only


@dataclass
class VividCameraSource:
    match: Dict[str, str] = field(default_factory=lambda: {'campus': 'vpr_raw', 'city': 'img'})
    retrieval: Dict[str, str] = field(default_factory=lambda: {'campus': 'vpr_raw', 'city': 'img'})
    train: Dict[str, str] = field(default_factory=lambda: {'campus': 'vpr_raw', 'city': 'img'})


@dataclass
class VividCfg:
    eval_seqs: List[str] = _f(factory=lambda: ['campus_val1', 'campus_day2', 'city_day2'], decision='Q1')
    train_seq: Dict[str, str] = field(default_factory=lambda: {'campus': 'campus_day1', 'city': 'city_day1'})
    subsample: int = 5
    frame_pose: str = _f('interp', choices=['interp'], legacy=['nearest_0p5'])
    max_gap_s: float = 1.0
    scan_match_s: float = 0.5
    pose_clock: str = _f('const_pose0_minus_range0', choices=['const_pose0_minus_range0', 'linear_fit'],
                         legacy=['camera_dt'], decision='Q8')
    # 'line' (decided 2026-10-17): one camera clock for the whole recording day, because the LiDAR was never
    # switched off (author). camera_ts = lidar_ts + a + b * lidar_ts, with (a, b) the least-squares line through the
    # first-frame offsets (first img_timelists stamp - first range_timelists stamp) of dt_line_seqs; b is about
    # 84 ppm. The eval DT_OFFSETS are exactly those first-frame offsets, one per sequence.
    # 'diag' (GT v3, 2026-10-17): the per-session camera clock measured from sensor content by tools/dt_diag.py
    # (diag_file = its clocks.json): common slope 84.17 ppm, one offset per session, rigid convention (the DT under
    # which the raw, undeskewed scan placed at its stamp matches the image, i.e. the harness depth model).
    dt_source: str = _f('eval', choices=['eval', 'march', 'fitted', 'line', 'diag'], decision='Q5')
    dt_fitted_file: Optional[str] = None
    # [Q8, GT v3] time of the SLAM poses. 'stamp': T_w_dep = SLAM(clock(t_lidar)), T_w_rgb = SLAM(clock(t_img - dt))
    # (a pose labelled with a scan stamp is taken to be the vehicle at that stamp). 'diag': the SLAM pose time
    # measured by dt-diag (camera-vs-SLAM rotation): T_w_rgb = SLAM(clock(t_img - DT_slam)), T_w_dep =
    # SLAM(clock(t_lidar + DT_rigid - DT_slam)), DT_slam and DT_rigid per session from diag_file.
    pose_time: str = _f('stamp', choices=['stamp', 'diag'], decision='Q8')
    diag_file: Optional[str] = None          # clocks.json of tools/dt_diag.py (read by dt_source / pose_time diag)
    dt_line_seqs: List[str] = field(default_factory=lambda: [
        'campus_day1', 'campus_day2', 'campus_val1', 'campus_val2', 'city_day1', 'city_day2', 'city_val1', 'city_val2'])
    dt_offset: Dict[str, float] = field(default_factory=lambda: {   # eval DT_OFFSETS (camera_ts = lidar_ts + dt)
        'campus_day1': 1621837330.871562, 'campus_day2': 1621837331.084855, 'campus_val1': 1621837331.945752,
        'campus_val2': 1621837332.347116, 'city_day1': 1621837331.171401, 'city_day2': 1621837331.533491})
    dt_march: Dict[str, float] = field(default_factory=lambda: {'campus_day1': 1621837330.818392,
                                                                 'city_day1': 1621837331.226665})
    gt_time: str = _f('image', choices=['image', 'lidar'], decision='Q6')
    camera_source: VividCameraSource = _f(factory=VividCameraSource, decision='Q7')
    retrieval_camera: str = _f('distorted', choices=['distorted', 'undistorted'], decision='Q9')
    db: str = _f('within', decision='Q2', doc="'within' | 'cross:<session>' (needs alignment_file)")
    # cross-session GT. Protocol new: the GT v3 file of tools/xsession_gt.py (format lc2rerun.xsession_gt.v3: one
    # T_map_seq per query row and database pass, gate G1-G5); the old single rigid {seq: {map, T_map_seq}} format is
    # legacy-only (no rigid session alignment exists on VIVID: campus places up to 6.6 m off it, city up to 55 m).
    alignment_file: Optional[str] = None
    db_exclude_same_ts: bool = _f(False, choices=[False, True], decision='Q3')
    queries: QueryRule = _f(factory=lambda: QueryRule('uniform_gt', n=200, seed=46), decision='Q4')
    # uniform_gt draw pool: 'invariant' = rows with a scan and both GT poses under EVERY clock / dt / gt_time /
    # camera-source combination allowed under protocol new (so the Q5-Q8 alternatives keep the same queries; rows a
    # variant loses are dropped and counted, never replaced); legacy 'protocol' = rows eligible under this config
    # (prepare_pilot.py: RandomState(46) over the run's own GT rows)
    query_pool: str = _f('invariant', choices=['invariant'], legacy=['protocol'])
    # frozen query list {work}/queries/vivid/frozen/{seq}__{rule}.json (written by rr frames): 'check' refuses a
    # draw that differs from it; 'refreeze' rewrites it (an explicit override)
    query_freeze: str = _f('check', choices=['check', 'refreeze'])


@dataclass
class BoreasCfg:
    map: str = 'boreas-2020-11-26-13-58'
    queries: Dict[str, str] = field(default_factory=lambda: {
        'winter': 'boreas-2021-01-26-11-22', 'spring': 'boreas-2021-04-29-15-55',
        'summer': 'boreas-2021-08-05-13-34', 'fall': 'boreas-2021-11-02-11-16'})
    db_lidar_stride: int = 5
    cam_match_us: int = 50000
    render_scale: float = 0.4
    lora_train: str = _f('map_whole', choices=['map_whole', 'map_first20', 'other_drive'], decision='Q18')
    other_drive: str = 'boreas-2021-01-26-10-59'    # applanix poses not downloaded locally
    lora_readout: str = _f('cls', choices=['cls', 'vlad'], decision='Q19')
    query_rule: QueryRule = _f(factory=lambda: QueryRule('route_uniform', n=200), decision='Q21',
                               legacy=[QueryRule('step_subset', n=200)])
    c2c_descriptor: str = _f('vladtm', choices=['vladtm', 'cls'], decision='Q22')
    retrieval_population: str = _f('queries', choices=['queries', 'all_local'], legacy=['full_cached'])


@dataclass
class DepthCfg:
    variant: str = _f('s1', choices=['s1', 'acc5'], decision='Q16')
    fill_px: int = 15
    r_min: float = 0.5
    r_max: float = 80.0
    acc_half_window: int = 2
    acc_query_side: str = _f('gt_upper_bound', choices=['gt_upper_bound', 'odometry'],
                             doc='only with variant acc5; gt_upper_bound labels every output')
    acc_deskew: bool = False


@dataclass
class VladCfg:
    tokens: str = _f('with_registers', choices=['with_registers', 'patch_only'],
                     doc='with_registers = last_hidden_state[:, 1:] (pilot, Boreas codebook); patch_only = [:, 5:]')
    token_dtype: str = _f('float16', choices=['float16', 'float32'], doc='pilot rounded tokens to float16 before VLAD')
    n_words: int = 64
    max_tokens: int = 100000
    seed: int = 42
    intra_norm: bool = _f(True, choices=[True], legacy=[False])
    mean: str = _f('train_seq', choices=['train_seq', 'none'], legacy=['transductive'])
    mean_stage: str = _f('after_aggregation', choices=['after_aggregation'],
                         doc='all code subtracts after aggregation; experiments.tex:669 says before (text fix)')
    vocab: str = _f('db_modality', choices=['db_modality'], legacy=['boreas_step2_codebook'])


@dataclass
class SettingCfg:
    """One retrieval setting = one table row family. match False = retrieval-only row."""
    name: str
    plugin: str = _f('cls', choices=['cls', 'vlad', 'lora', 'external'],
                     legacy=['legacy_cached', 'legacy_tops', 'legacy_boreas_dinov2'])
    readout: str = 'cls'                  # lora: 'cls' | 'vlad'
    datasets: Optional[List[str]] = None  # None = all
    directions: List[str] = field(default_factory=lambda: ['c2l', 'l2c'])
    match: bool = True
    vlad: VladCfg = field(default_factory=VladCfg)
    external: Optional[Dict[str, Any]] = None   # baselines: descriptor files + frame alignment rule
    labels: List[str] = field(default_factory=list)


def _default_settings() -> List[SettingCfg]:
    return [
        SettingCfg('ZS-CLS', 'cls', datasets=['kitti360', 'vivid']),
        SettingCfg('LoRA', 'lora', readout='cls'),
        SettingCfg('ZS-VLADtm', 'vlad', datasets=['boreas']),
        SettingCfg('ZS-CLS-retr', 'cls', datasets=['boreas'], match=False),           # :668 CLS-vs-VLAD sentence
        SettingCfg('C2C', 'vlad', datasets=['boreas'], directions=['c2c'], match=False),  # Table V C row
    ]


@dataclass
class RetrievalCfg:
    backbone: str = _f('dinov3_vitb16', choices=['dinov3_vitb16'], legacy=['dinov2_vitb14'])
    K_max: int = _f(10, choices=[10, 20, 50], decision='Q17')
    K_eval: List[int] = field(default_factory=lambda: [1, 5, 10])
    resize: Dict[str, str] = field(default_factory=lambda: {'rgb': 'bicubic', 'depth': 'bilinear'})
    settings: List[SettingCfg] = _f(factory=_default_settings, decision='Q15')
    baselines: str = _f('reindex', choices=['reindex', 'off'], decision='Q30')


@dataclass
class LoRACfg:
    rank: int = 64
    alpha: int = 128
    dropout: float = 0.05
    modules: List[str] = field(default_factory=lambda: ['q_proj', 'k_proj', 'v_proj', 'o_proj'])
    epochs: Dict[str, int] = _f(factory=lambda: {'kitti360': 30, 'vivid': 30, 'boreas': 30}, decision='Q20')
    batch: int = 32
    lr: float = 3.0e-4
    wd: float = 0.01
    warmup: int = 2
    clip: float = 1.0
    lambda_nce: float = 1.0
    lambda_dist: float = 0.3
    tau: float = 0.07
    pos_m: float = 10.0
    neg_m: float = 50.0
    neg_rule: str = _f('all_nonpos', choices=['all_nonpos', 'beyond_50m'], decision='Q26')
    revisit_negatives: str = _f('keep', choices=['keep', 'mask_dt60'], decision='Q10')
    positions: str = _f('optical3d', choices=['optical3d'], legacy=['lidar2d'], decision='Q36')
    ckpt: Dict[str, str] = _f(factory=lambda: {'kitti360': 'last', 'vivid': 'best_val', 'boreas': 'last'},
                              legacy=['best_on_eval'], decision='Q25')
    inner_val: Tuple[float, float] = (0.7, 0.8)
    val_frac: float = 0.2
    max_pairs: Optional[int] = None
    fill_px: Optional[int] = _f(None, legacy=[10], doc='None = depth.fill_px; the r80 adapter used 10 (legacy)')
    seed: int = 0


@dataclass
class MatchingCfg:
    matcher: str = 'minima_roma_large'
    order: str = _f('a_first', choices=['a_first'], legacy=['query_first'])
    seed_per_pair: bool = _f(True, choices=[True], legacy=[False])   # unseeded RoMa sampling = the old runs
    pnp_at_match: List[str] = field(default_factory=lambda: ['cap30'])
    min_matches_skip: int = _f(0, choices=[0], legacy=[10])
    store_raw: bool = _f(True, choices=[True])


@dataclass
class AcceptCfg:
    rule: str = _f('s', choices=['s', 'plaus', 'consensus', 'both'], legacy=['rho'], decision='Q13')
    s_min: float = 0.20
    rho_min: Optional[float] = None       # legacy rho rule (0.25 / 0.40)
    tau: Optional[float] = None           # plaus/consensus: chosen by nested leave-one-environment-out
    bounds_file: Optional[str] = None     # plausibility bounds from non-evaluated data (Q37)
    consensus_m: float = 3.0
    consensus_deg: float = 10.0


@dataclass
class EvalCfg:
    pnp_id: str = _f('cap30', choices=['cap30', 'capnone'], decision='Q14')
    selection: str = _f('argmax_s', choices=['argmax_s', 'argmax_eta'], legacy=['argmax_rho', 'argmax_s_strict'],
                        decision='Q11')
    fallback: str = _f('rank1', choices=['rank1', 'none'], decision='Q12')
    acceptance: AcceptCfg = field(default_factory=AcceptCfg)
    kf_centre: str = _f('optical', choices=['optical'], legacy=['imu', 'sensor', 'gps2d', 'lidar3d', 'lidar2d'],
                        decision='Q24')
    kf_m: List[float] = field(default_factory=lambda: [5.0, 25.0])
    pose_ok: Tuple[float, Optional[float]] = _f((5.0, 10.0), legacy=[(5.0, None)], doc='(rte_m, rre_deg)')
    table3_smin: List[float] = field(default_factory=lambda: [0.0, 0.1, 0.2, 0.3, 0.4])
    table3_directions: List[str] = field(default_factory=lambda: ['c2l'])
    table3_nv: str = _f('selected_pnp_ok', choices=['selected_pnp_ok'], legacy=['own_gt', 'all_queries'])
    # Table III correctness: 'pose' = rte < pose_ok[0] and rre < pose_ok[1]; legacy 'keyframe' = kf(selected) <
    # pose_ok[0] (the printed VIVID Table III cells: GPS keyframe distance < 5 m under kf_centre gps2d)
    table3_correct: str = _f('pose', choices=['pose'], legacy=['keyframe'])
    verif_correct: str = _f('keyframe', choices=['keyframe', 'pose'], decision='Q23')
    retr_criterion: str = _f('keyframe', choices=['keyframe'], legacy=['glob'])
    pnp_criterion: str = _f('keyframe', choices=['keyframe'], legacy=['rte_only'])
    rte_missing: str = _f('error', choices=['error'], legacy=['count_correct', 'drop'])
    f1_from_rounded: bool = _f(False, choices=[False], legacy=[True])
    l2c_gt: str = _f('correct', choices=['correct'], legacy=['inverted'])
    revisit_dt_s: float = 60.0
    success_levels: List[Tuple[float, float]] = field(default_factory=lambda: [(0.25, 2.0), (0.5, 5.0), (5.0, 10.0)])


@dataclass
class ComputeCfg:
    venue: str = _f('colab', choices=['colab', 'colab+local', 'local'], decision='Q28')
    device: str = 'cuda'
    gpu_frac: Optional[float] = None
    shards: int = 3
    matcher_procs: int = 1
    pnp_workers: Optional[int] = None     # None = max(1, os.cpu_count() // matcher_procs - 1)
    pool_context: str = _f('spawn', choices=['spawn', 'forkserver'])   # never fork after CUDA init
    flush_every: int = 100
    max_attempts: int = MAX_ATTEMPTS
    max_consecutive_failures: int = MAX_CONSECUTIVE_FAILURES
    nice: int = 10


@dataclass
class GatesCfg:
    # 2026-10-17 (decided protocol): P is needed only when pilot chunks are imported (none are: the protocol changed),
    # R1 is covered by tests (bit-exact renders, DINOv3 CPU forward against features.pt), and R3 reproduces
    # superseded old-protocol columns end to end; they stay runnable as optional checks. R2 (the matcher on real
    # pairs) stays required before matching.
    before_match: List[str] = field(default_factory=lambda: ['G', 'F', 'GR', 'R0', 'R2'])
    before_final: List[str] = field(default_factory=list)
    allow_ungated: bool = False


@dataclass
class RunConfig:
    run_id: str
    protocol: str = 'new'     # 'new' | 'old:<profile>' (configs/old/<profile>.yaml)
    notes: str = ''
    roots: RootsCfg = field(default_factory=RootsCfg)
    kitti360: KittiCfg = field(default_factory=KittiCfg)
    vivid: VividCfg = field(default_factory=VividCfg)
    boreas: BoreasCfg = field(default_factory=BoreasCfg)
    datasets: List[str] = field(default_factory=lambda: list(DATASETS))
    depth: DepthCfg = field(default_factory=DepthCfg)
    retrieval: RetrievalCfg = field(default_factory=RetrievalCfg)
    lora: LoRACfg = field(default_factory=LoRACfg)
    matching: MatchingCfg = field(default_factory=MatchingCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)
    compute: ComputeCfg = field(default_factory=ComputeCfg)
    gates: GatesCfg = field(default_factory=GatesCfg)

    @property
    def is_legacy(self) -> bool:
        return self.protocol.startswith('old:')


def iter_fields(cls: type = RunConfig, prefix: str = '') -> Iterator[Tuple[str, dataclasses.Field]]:
    """Walk the schema: yields (dotted path, Field) for every field, recursing into nested config dataclasses.
    List-of-dataclass fields recurse with '[]' (e.g. 'retrieval.settings[].vlad.mean')."""
    for f in dataclasses.fields(cls):
        path = f'{prefix}{f.name}'
        yield path, f
        ann = str(f.type)
        list_item = ann[5:-1] if ann.startswith('List[') and ann.endswith(']') else None
        tp = f.type if isinstance(f.type, type) else globals().get(list_item or ann)
        if isinstance(tp, type) and dataclasses.is_dataclass(tp) and tp is not QueryRule:
            yield from iter_fields(tp, path + ('[].' if list_item else '.'))


def legacy_only_values() -> Dict[str, Tuple[Any, ...]]:
    """{dotted path: values allowed only under protocol old:*} collected from the schema metadata.
    config.validate() rejects these under protocol 'new' (plus the cross-field rules of spec section 13)."""
    return {p: f.metadata['legacy'] for p, f in iter_fields() if f.metadata.get('legacy')}


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Open author decisions (each is a config switch; the default is what protocol 'new' runs)
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class OpenDecision:
    id: str
    paths: Tuple[str, ...]        # config paths ('' when the decision is text-only or deferred)
    default: str
    alternatives: str
    question: str


OPEN_DECISIONS: Tuple[OpenDecision, ...] = (
    OpenDecision('Q1', ('vivid.eval_seqs',), 'campus_val1, campus_day2, city_day2',
                 'city_val1 + city_val2 after DT calibration (Q5); city_day1 is legacy-only (the city adapter trains on it)',
                 'Which VIVID city sequences are evaluated? The \\cityOne/\\cityTwo macros and experiments.tex:49 follow.'),
    OpenDecision('Q2', ('vivid.db', 'vivid.alignment_file'), 'within (every reported run)',
                 'cross:<session> (campus_day1/city_day1 as map, consistent with method.tex:75); needs the GPS-free per-row, per-pass GT v3 (tools/xsession_gt.py); the single rigid alignment format is legacy-only',
                 'Keep the within-sequence VIVID database or switch to cross-session as experiments.tex:37/47 state?'),
    OpenDecision('Q3', ('vivid.db_exclude_same_ts',), 'false (as the author settled for KITTI)', 'true',
                 'Does the within-sequence VIVID database keep the opposite-modality frame at the query time? Its selected/returned fraction is reported either way.'),
    OpenDecision('Q4', ('vivid.queries',), 'uniform_gt: 200 GT rows, RandomState(46), shared by all rows and both directions',
                 'viable_fixed: top-10 within 25 m (SLAM) from one fixed reference retrieval',
                 'How are the 200 VIVID queries drawn?'),
    OpenDecision('Q5', ('vivid.dt_source', 'vivid.dt_fitted_file', 'vivid.diag_file'), 'eval (DT_OFFSETS of the evaluation scripts, used by training too)',
                 'march (training values for campus_day1/city_day1, as the pilot trained); fitted (a {seq: dt} file); line (first-frame day line); diag (tools/dt_diag.py sensor-content clock: common slope, per-session offset, rigid convention; sensor metadata of evaluation sessions, disclosed)',
                 'Which camera time offset per VIVID sequence?'),
    OpenDecision('Q6', ('vivid.gt_time',), 'image (RGB pose at t_img - dt + c)', 'lidar (pilot)',
                 'At which time is the RGB-frame GT pose taken?'),
    OpenDecision('Q7', ('vivid.camera_source',), 'campus vpr_raw (3 Hz, 1280x1024), city img (640x512), the same for match/retrieval/train',
                 'campus img (30 Hz, 640x512) for some or all purposes',
                 'Which campus camera source?'),
    OpenDecision('Q8', ('vivid.pose_clock', 'vivid.pose_time'), 'const: c = pose0 - range0 (pilot); drift bound reported', 'linear_fit (keyframe-to-scan clock fit, removes ~83 ppm drift); pose_time diag (SLAM pose time from dt-diag: campus poses ~35 ms, city ~140 ms after the scan stamp)',
                 'Constant or fitted LiDAR-to-pose clock for city?'),
    OpenDecision('Q9', ('vivid.retrieval_camera',), 'distorted (as run; R1 showed no gain)', 'undistorted (matches method.tex:7)',
                 'Is the VIVID retrieval/LoRA camera input undistorted?'),
    OpenDecision('Q10', ('lora.revisit_negatives',), 'keep (as coded); the rate of in-batch negatives more than 60 s apart is reported', 'mask_dt60',
                 'City SLAM has no loop closure: mask possible revisits from the InfoNCE negatives?'),
    OpenDecision('Q11', ('eval.selection',), 'argmax_s = (s, eta) (most reported cells)', 'argmax_eta = (eta, s) (manuscript IV-C4, Alg. 1, V-B1)',
                 'Selection rule; code and text must agree.'),
    OpenDecision('Q12', ('eval.fallback',), 'rank1 (+PnP counts the rank-1 keyframe when no candidate has a hypothesis)', 'none (counts as wrong; Boreas legacy)',
                 '+PnP when no candidate has a hypothesis (Alg. 1 and experiments.tex:76 do not define it; K=1 equals Retr. only under rank1).'),
    OpenDecision('Q13', ('eval.acceptance.rule', 'eval.acceptance.tau'), 's with s_min = 0.20', 'plaus / consensus / both with tau by nested leave-one-environment-out',
                 'Acceptance rule (the Table III s_min sweep is redefined if not s).'),
    OpenDecision('Q14', ('eval.pnp_id',), 'cap30 for every row', 'capnone for every row',
                 'PnP depth cap (stays undescribed; must be one value for all rows).'),
    OpenDecision('Q15', ('retrieval.settings',), 'CLS zero-shot on KITTI/VIVID, VLADtm zero-shot on Boreas, LoRA-CLS everywhere (S1)',
                 'add VLADtm rows on KITTI/VIVID (S2, configs/new_s2_vladtm.yaml) or make VLADtm the default zero-shot descriptor',
                 'Adopt VLADtm beyond Boreas (method.tex:63 says CLS by default)?'),
    OpenDecision('Q16', ('depth.variant', 'depth.acc_query_side'), 's1 (single observation-time scan)',
                 'acc5 (+-2 scans; L->C query side is a labelled GT upper bound unless odometry exists: KISS-ICP only KITTI 0000/0009)',
                 'Adopt 5-scan accumulated depth (a method change on all three datasets)?'),
    OpenDecision('Q17', ('retrieval.K_max',), '10', '50 (5x matching; runtime text and K sweep change)', 'Candidates per query.'),
    OpenDecision('Q18', ('boreas.lora_train',), 'map_whole (train on the map drive = method.tex:75; footnote :662 and :678 change)',
                 'map_first20 (DB = remaining 80 %); other_drive (2021-01-26-10-59, applanix poses must be downloaded)',
                 'Boreas LoRA training data and DB split.'),
    OpenDecision('Q19', ('boreas.lora_readout',), 'cls (as trained, as KITTI/VIVID)', 'vlad (as Table V was run)', 'Boreas LoRA readout.'),
    OpenDecision('Q20', ('lora.epochs',), '30 everywhere (one recipe)', 'Boreas 15 (as run)', 'Boreas LoRA epochs.'),
    OpenDecision('Q21', ('boreas.query_rule',), 'route_uniform: 200 anchors at equal arc length over the local camera frames, every season',
                 'all_local (all locally available camera frames)', 'Boreas query population; is the 2020-11-26 map "winter"? (text)'),
    OpenDecision('Q22', ('boreas.c2c_descriptor',), 'vladtm (same descriptor as the zero-shot cross-modal row)', 'cls',
                 'Descriptor of the Table V camera-to-camera (C) row.'),
    OpenDecision('Q23', ('eval.verif_correct',), 'keyframe within d (current captions)', 'pose (rte < d, rre < 10 deg)',
                 'Correctness for Table II / Table V +Verif.'),
    OpenDecision('Q24', ('eval.kf_centre',), 'optical (camera optical centres)', 'imu / sensor positions (legacy only)',
                 'Keyframe distance between optical centres or the old IMU/sensor positions?'),
    OpenDecision('Q25', ('lora.ckpt',), 'KITTI last epoch of 30; VIVID best on the last 20 % of the training session; Boreas last',
                 'KITTI inner_val (70/10 inside the 80 % block); best_on_eval is legacy only (evaluation-query leak)',
                 'KITTI LoRA checkpoint selection.'),
    OpenDecision('Q26', ('lora.neg_rule',), 'all_nonpos (as coded; rewrite "negatives beyond 50 m")', 'beyond_50m (retrain every adapter)',
                 'InfoNCE negatives.'),
    OpenDecision('Q27', ('kitti360.vlad_train_mean',), 'first80_block (query modality, same sequence)', 'lc2_train_seqs (0002/0004/0005/0006)',
                 'KITTI VLADtm query-mean source (only if VLADtm runs on KITTI).'),
    OpenDecision('Q28', ('compute.venue',), 'colab (A100); local GPU optional on disjoint shards', 'colab+local, local',
                 'Compute venue and A100-hour ceiling (decides S1/S2/S3).'),
    OpenDecision('Q29', (), 'supersede without old-protocol reproduction (R0 replay where files exist)', 'keep old cells',
                 'Cells with no surviving artifact or adapter: KITTI 0009 Retr., L->C 0000 LoRA +PnP/+Verif., KITTI 0003 adapter, VIVID LoRA adapters, Boreas LoRA Retr., Table V C row.'),
    OpenDecision('Q30', ('retrieval.baselines',), 'reindex: LC2-dagger / LIP-Loc descriptors recomputed or remapped onto the new frame tables and query lists, SLAM distances',
                 'off; or retrain with SLAM positives (deferred)', 'Table II baseline rows.'),
    OpenDecision('Q31', (), 'deferred (out of scope in v2)', 'rerun the four pairings with a no-GPS session alignment, or keep as a stated exception',
                 'Table IV and the V-F DA3 comparison.'),
    OpenDecision('Q32', (), 'deferred (out of scope in v2); per-query exports keep what they need', 'regenerate', 'Figs. 3, 6, 7 (n_LO convention), 8, 9, 10, 11, 12, V-H1 transfer, 27-query K=50 sweep.'),
    OpenDecision('Q33', (), 'measure with bench (RoMa and RANSAC timed separately on an idle 4070 Ti)', '-',
                 'V-I / discussion.tex:23 runtime: P3P-RANSAC "< 0.05 s per candidate" vs 1.5-3.9 s measured for wrong candidates.'),
    OpenDecision('Q34', (), 'text only', '-', 'KITTI image_00 is single-channel grey: correct "RGB query" in the Table II caption?'),
    OpenDecision('Q35', (), 'text only', '-', 'Protocol sentences to rewrite after the run (experiments.tex:37/44/47-50/55/62/66/76/91/94/612/662/669, method.tex:7/63/82/136/147, Alg. 1).'),
    OpenDecision('Q36', ('lora.positions',), 'optical3d (camera optical centres, 3D)', 'lidar2d (pilot trainer, legacy only)', 'LoRA positive/negative positions.'),
    OpenDecision('Q37', ('eval.acceptance.bounds_file',), 'plaus_bounds.json (campus_day1, city_day1, KITTI train split) + Boreas map-drive relative poses', '-',
                 'Plausibility bounds source (only if Q13 is not s).'),
)

SETTLED_DECISIONS: Tuple[str, ...] = (
    'No GPS in VIVID evaluation (SLAM only): kf_centre gps2d and every GPS distance are legacy-only.',
    'Query sampling, refill and selection details are released as code, not described in the paper.',
    'The KITTI database keeps the same-timestamp opposite-modality frame (10-15); its selected fraction is reported.',
    'The 30 m depth cut is not described in the paper (10-15); it must be one value for every row (Q14).',
    'Pilot GPU steps ran on Colab only (follow-up 12); the rerun venue is Q28.',
)


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Gates
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

@dataclass
class GateRecord:
    gate: str                   # 'G', 'F', 'P', 'R0', 'R1', 'R2', 'R3', 'GR'
    status: str                 # 'pass' | 'fail' | 'skip'
    module_hashes: Dict[str, str]
    external_hashes: Dict[str, str]
    config_hash: str
    started: float
    ended: float
    report: str                 # path of regress/<gate>/report.json
    details: Dict[str, Any] = field(default_factory=dict)
    # what the gate covered: datasets, protocol, the data roots it read (and for R0 the artifact identities in
    # external_hashes); gates.record_state / require_gates require the scope to cover the requesting config.
    # {} = unscoped (pre 2026-10-17 records), which covers nothing.
    scope: Dict[str, Any] = field(default_factory=dict)


# which modules (paths relative to lc2rerun/, glob allowed) a gate depends on; a gate result is valid only while
# the sha256 of every matching file is unchanged. report.py, cli.py and tools/* never invalidate a gate.
GATE_DEPS: Dict[str, Tuple[str, ...]] = {
    # regress/check_*.py hold each CPU gate's own logic (2026-10-17 integration), so editing a check invalidates it
    'G': ('api.py', 'config.py', 'geometry.py', 'datasets/*.py', 'regress/check_g.py'),
    'F': ('api.py', 'geometry.py', 'datasets/*.py', 'render.py', 'store.py', 'match/pnp.py', 'match/core.py',
          'match/matcher.py', 'evaluate/candidates.py', 'evaluate/select_accept.py', 'evaluate/metrics.py',
          'regress/check_f.py'),
    'P': ('api.py', 'geometry.py', 'datasets/*.py', 'store.py', 'match/pnp.py', 'evaluate/candidates.py',
          'evaluate/select_accept.py', 'evaluate/metrics.py', 'evaluate/legacy.py', 'tools/import_pilot.py'),
    # R0's pass/fail mapping and its artifact re-check live in regress/gates.py
    'R0': ('api.py', 'geometry.py', 'datasets/*.py', 'evaluate/legacy.py', 'evaluate/metrics.py',
           'evaluate/select_accept.py', 'evaluate/candidates.py', 'regress/manifest_old.yaml', 'regress/gates.py'),
    'R1': ('api.py', 'datasets/*.py', 'render.py', 'retrieval/*.py'),
    'R2': ('api.py', 'datasets/*.py', 'render.py', 'store.py', 'match/*.py', 'regress/check_r2.py'),
    'R3': ('api.py', 'config.py', 'geometry.py', 'datasets/*.py', 'render.py', 'store.py', 'retrieval/*.py',
           'match/*.py', 'evaluate/candidates.py', 'evaluate/select_accept.py', 'evaluate/metrics.py',
           'evaluate/legacy.py'),
    'GR': ('api.py', 'geometry.py', 'datasets/*.py', 'store.py', 'match/pnp.py', 'evaluate/candidates.py',
           'tools/import_pilot.py', 'regress/check_gr.py'),
}
GATE_ORDER: Tuple[str, ...] = ('G', 'F', 'P', 'GR', 'R0', 'R1', 'R2', 'R3')


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Per-module function contracts (implementations must match names and signatures; see check_conformance)
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

class config_api:
    """lc2rerun/config.py"""

    @staticmethod
    def load_config(paths: Sequence[str], overrides: Optional[Mapping[str, Any]] = None) -> RunConfig:
        """Load configs/base.yaml-style YAML files in order (later override earlier; a profile file may name its
        parent with 'extends:'), apply dotted overrides, build RunConfig and run validate(); raise ConfigError."""
        raise NotImplementedError

    @staticmethod
    def validate(cfg: RunConfig) -> List[str]:
        """Return all problems (empty = valid): values outside 'choices' under protocol new, legacy_only_values()
        under protocol new, cross-field rules of spec section 13 (one dt per sequence used everywhere; lora.fill_px
        equals depth.fill_px; no city sequence evaluated with an adapter trained on it; acc5 query side labelled;
        one eval.pnp_id per run; cross-session VIVID needs alignment_file; run_id new)."""
        raise NotImplementedError

    @staticmethod
    def config_hash(cfg: RunConfig) -> str:
        """stable_hash of the config without run_id/notes/roots.work/roots.store/compute (things that do not change
        results)."""
        raise NotImplementedError

    @staticmethod
    def dump_yaml(cfg: RunConfig) -> str:
        raise NotImplementedError


class geometry_api:
    """lc2rerun/geometry.py - the ONLY place that builds a ground-truth relative pose."""

    @staticmethod
    def side_pose(gt: GTTable, side: SideRef, is_b: bool) -> np.ndarray:
        """World pose of the pinhole frame a side's measurements live in: a -> T_w_rgb if a shows rgb else T_w_dep;
        b -> T_w_dep always (b's depth lifts the points, whatever b shows)."""
        raise NotImplementedError

    @staticmethod
    def gt_relative(key: PairKey, gt_a: GTTable, gt_b: GTTable, *, legacy_invert: bool = False) -> np.ndarray:
        """T_ab = inv(T_w_a) @ T_w_b. Raises ValueError when gt_a.world_id != gt_b.world_id. legacy_invert returns
        inv(T_ab) (the old L->C bug) and is legal only under protocol old:* for l2c. A per-pass (cross-session GT v3)
        table pairs only with its map session's table: the pass is the one whose time window holds the database row
        (ValueError when none does: passes are never mixed)."""
        raise NotImplementedError

    @staticmethod
    def rot_err_deg(R_est: np.ndarray, R_gt: np.ndarray) -> float:
        """angle(R_est R_gt^T): trace clipped to [-1, 3], then arccos of clip((tr - 1) / 2, -1, 1) in degrees
        (identical to rotation_error_deg of the evaluation scripts)."""
        raise NotImplementedError

    @staticmethod
    def pose_errors(R: np.ndarray, t: np.ndarray, T_gt: np.ndarray) -> Tuple[float, float]:
        """(rte = ||t - t_gt||, rre = rot_err_deg(R, R_gt))."""
        raise NotImplementedError

    @staticmethod
    def centre(gt: GTTable, ref: FrameRef, appearance: str, mode: str) -> np.ndarray:
        """Position used for keyframe distance. mode 'optical': translation of T_w_rgb (appearance rgb) or T_w_dep
        (depth); legacy 'imu' (KITTI poses[f][:3,3]), 'sensor' (Boreas sensor positions), 'gps2d' (VIVID timelist),
        'lidar3d'/'lidar2d' (pilot) read gt.legacy."""
        raise NotImplementedError

    @staticmethod
    def kf_dist(q: SideRef, d: SideRef, gt_q: GTTable, gt_d: GTTable, mode: str = 'optical') -> float:
        """Distance between the query's and the candidate's centres; each side's appearance selects its pose
        (per-pass tables: the database row's pass, or the pass nearest in time for a row outside every pass)."""
        raise NotImplementedError

    @staticmethod
    def query_world(key: PairKey, query_is_a: bool, T_w_db: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
        """World pose of the query implied by the estimate T_ab, using the map (DB) pose only:
        query is a (c2l): T_w_q = T_w_db @ inv(T_ab); query is b (l2c): T_w_q = T_w_db @ T_ab."""
        raise NotImplementedError

    @staticmethod
    def plausible(R: np.ndarray, t: np.ndarray, g: np.ndarray, bounds: Mapping[str, float]) -> bool:
        """angle(R g, g) <= bounds['tilt_deg'], |g . t| <= bounds['height_m'], ||t|| <= bounds['trans_m']."""
        raise NotImplementedError


class store_api:
    """lc2rerun/store.py"""

    @staticmethod
    def save_atomic(obj: Any, path: Path) -> None:
        """Write to path.tmp, fsync, os.replace (single files such as gates.json, plans, tops). Keeps the previous
        version as .bak (pilot behaviour) for mutable files only."""
        raise NotImplementedError

    @staticmethod
    def load_or_bak(path: Path) -> Any:
        raise NotImplementedError

    @staticmethod
    def open_store(root: Path, ds: str, matcher_id: str, writer: Optional[str] = None) -> MatchStore:
        """Open the chunk store; writer None = read-only (merged view over every writer directory)."""
        raise NotImplementedError

    @staticmethod
    def module_hashes(pkg_root: Path) -> Dict[str, str]:
        """{relative path: sha256} of every .py/.yaml file of lc2rerun (per-module gate binding)."""
        raise NotImplementedError

    @staticmethod
    def external_hashes(roots: RootsCfg) -> Dict[str, str]:
        """sha256 of MINIMA weights/minima_roma.pth, a tree hash of MINIMA src + RoMa_minima, the HF snapshot id."""
        raise NotImplementedError

    @staticmethod
    def env_versions() -> Dict[str, str]:
        raise NotImplementedError


class render_api:
    """lc2rerun/render.py - bit-exact with the three legacy code bases (spec section 6)."""

    @staticmethod
    def project_zbuffer(pts_cam: np.ndarray, K: np.ndarray, W: int, H: int) -> np.ndarray:
        """pts in the camera pinhole frame (already range-filtered); keep z > 0.1, u/v by int truncation,
        far-first painting (argsort(-z)) so the nearest point wins. float32 H x W."""
        raise NotImplementedError

    @staticmethod
    def edt_fill(depth: np.ndarray, radius_px: int) -> np.ndarray:
        """Nearest-neighbour fill with scipy distance_transform_edt, zero beyond radius_px (no-op when radius 0)."""
        raise NotImplementedError

    @staticmethod
    def depth_to_gray3ch(depth: np.ndarray) -> np.ndarray:
        """Matcher input: inverse depth / its 99th percentile (valid > 0.1), clipped, uint8, BGR 3 channels."""
        raise NotImplementedError

    @staticmethod
    def to_disparity_pil(depth: np.ndarray, size: Tuple[int, int] = (224, 224), resample: str = 'bilinear'):
        """Retrieval input: disparity clipped at its 99th percentile (valid > 1e-3), uint8, 'L' -> RGB PIL, resized."""
        raise NotImplementedError

    @staticmethod
    def get_depth(adapter: DatasetAdapter, ref: FrameRef, variant: DepthVariant, cache_root: Path) -> np.ndarray:
        """Compressed-npz cache {cache_root}/depth/{ds}/{seq}/{variant_hash}/{idx:06d}.npz + in-RAM LRU (400)."""
        raise NotImplementedError


class retrieval_api:
    """lc2rerun/retrieval/plugins.py (+ backbone.py, vlad.py)"""

    @staticmethod
    def make_plugin(setting: SettingCfg, cfg: RunConfig, ds: str) -> RetrievalPlugin:
        raise NotImplementedError

    @staticmethod
    def retrieve(q_desc: np.ndarray, db_desc: np.ndarray, K_max: int,
                 exclude: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Cosine similarity, np.argsort(-sim, axis=1)[:, :K_max] (default sort kind, as legacy). exclude[i] = DB
        position to mask for query i (-1 none; vivid.db_exclude_same_ts). Returns (idx int32, sim float32)."""
        raise NotImplementedError

    @staticmethod
    def run_retrieval(cfg: RunConfig, ds: str, seq: str, direction: str, setting: SettingCfg) -> Tops:
        """fit + describe + retrieve; writes {work}/tops/... and descriptor caches; returns Tops."""
        raise NotImplementedError


class lora_api:
    """lc2rerun/retrieval/lora_train.py"""

    @staticmethod
    def train_lora(cfg: RunConfig, ds: str, train_seq: str, out_root: Path) -> Path:
        """Train one adapter with the March recipe (cfg.lora) on adapter.train_rows(train_seq, 'lora'); write
        {out_root}/{ds}/{train_seq}/{recipe_hash}/{best|last}/ and train_log.json (history, split sizes, seed,
        module hashes). Never writes into ~/ws_xloc/lc2pp/checkpoints. Returns the checkpoint directory used."""
        raise NotImplementedError

    @staticmethod
    def recipe_hash(cfg: RunConfig, ds: str) -> str:
        """Hash of every input-defining field of one adapter (cfg.lora with epochs/ckpt resolved per dataset, the
        dataset section minus evaluation-only fields, depth, backbone, resize, data roots, protocol); the adapter
        directory name under {work}/adapters/{ds}/{train_seq}/ (retrieval/plugins.py adapter_dir)."""
        raise NotImplementedError


class matcher_api:
    """lc2rerun/match/matcher.py"""

    @staticmethod
    def load_matcher(matcher_id: str, roots: RootsCfg, gpu_frac: Optional[float] = None) -> Matcher:
        """MINIMA-RoMa large: chdir(roots.minima), load_model('roma', Namespace(method='roma',
        ckpt='./weights/minima_roma.pth', ckpt2='large'), use_path=False). Call only AFTER the PnP pool exists."""
        raise NotImplementedError

    @staticmethod
    def fake_matcher(gt_lookup: Callable[[PairKey], np.ndarray], depth_lookup: Callable[[PairKey], np.ndarray],
                     calib_lookup: Callable[[PairKey], Calib]) -> Matcher:
        """Synthetic matches from the GT (plumbing test only; NOT a GT validation). 500 points, 1 px noise, rng 0."""
        raise NotImplementedError

    @staticmethod
    def seed_all(seed: int) -> None:
        """torch.manual_seed(seed) and torch.cuda.manual_seed_all(seed) (cv2 RANSAC needs no seed)."""
        raise NotImplementedError


class pnp_api:
    """lc2rerun/match/pnp.py - numpy + cv2 only (imported by spawned workers)."""

    @staticmethod
    def pnp_from_matches(m: MatchRecord, cfg: PnPConfig) -> PnPResult:
        """P3P-RANSAC on decode_matches(m) with the cfg filter; 3D = lift(mk_b, d1, K); 2D = mk_a."""
        raise NotImplementedError

    @staticmethod
    def pnp_job(job: Tuple[str, MatchRecord, Tuple[PnPConfig, ...]]) -> Tuple[str, List[PnPResult]]:
        """Worker entry point: (key_str, record, configs) -> (key_str, results in config order)."""
        raise NotImplementedError

    @staticmethod
    def worker_init() -> None:
        """cv2.setNumThreads(1); OMP/OPENBLAS/MKL threads 1; os.nice(compute.nice)."""
        raise NotImplementedError

    @staticmethod
    def make_pool(n_workers: int, context: str = 'spawn'):
        """concurrent.futures.ProcessPoolExecutor(n_workers, mp_context=get_context(context),
        initializer=worker_init). Must be created before any CUDA initialisation in the parent."""
        raise NotImplementedError


class core_api:
    """lc2rerun/match/core.py"""

    @staticmethod
    def plan_pairs(cfg: RunConfig, n_shards: int) -> str:
        """Read tops of every matched (ds, seq, direction, setting); build PairKeys; dedupe; drop keys done in the
        store; write {work}/plan/{plan_id}/shard_{i:02d}.json (sorted by PairKey.sort_key) + counts.json with
        unique pairs per dataset/setting and an ETA from bench.json. Returns plan_id."""
        raise NotImplementedError

    @staticmethod
    def run_shard(cfg: RunConfig, plan_id: str, shard: int, n_shards: int, *, fake: bool = False,
                  limit: Optional[int] = None, ungated: bool = False) -> int:
        """Match one shard: create the PnP pool, then load the matcher; for each todo key load img_a, img_b and the
        lift depth, seed, match, encode, submit PnP; commit a chunk every flush_every completed pairs and in finally
        (draining finished PnP futures). Failure policy of run_pilot.py (spec 8.2). Returns an EXIT_* code."""
        raise NotImplementedError

    @staticmethod
    def bench(cfg: RunConfig, n_pairs: int, procs: Sequence[int], pnp_workers: Sequence[int]) -> Dict[str, Any]:
        """Time image load, depth load, RoMa (cuda synchronised) and RANSAC separately per pair, split by
        candidate correctness; aggregate s/pair per (procs, pnp_workers); write {work}/bench.json."""
        raise NotImplementedError

    @staticmethod
    def pnp_variants(cfg: RunConfig, presets: Sequence[str], procs: int) -> Dict[str, int]:
        """Recompute PnP presets from stored matches on CPU into sibling pnp records; returns counts per preset."""
        raise NotImplementedError


class candidates_api:
    """lc2rerun/evaluate/candidates.py"""

    @staticmethod
    def build_query_records(cfg: RunConfig, tops: Tops, store: MatchStore, pnp_id: str,
                            adapter: DatasetAdapter) -> List[QueryRecord]:
        """Attach records, keyframe distances, same_ts, revisit, T_gt, rte/rre and T_w_q to every candidate of
        every query. Raises MissingPairs if any needed record is absent (failed_final keys become candidates
        without a pose). Under protocol new every query and candidate row must have GT (rte_missing = 'error')."""
        raise NotImplementedError


class select_api:
    """lc2rerun/evaluate/select_accept.py"""

    @staticmethod
    def select(cands: Sequence[Candidate], K: int, rule: str, fallback: str) -> Selection:
        """argmax over cands[:K], first maximum in rank order; failed candidates have s = eta = rho = 0.
        argmax_s key (s, eta); argmax_eta key (eta, s); argmax_rho key rho (legacy); argmax_s_strict (Boreas legacy:
        strict s > best over pnp_ok, no fallback). fallback 'rank1' selects rank 1 (pnp_ok False) when no candidate
        has a hypothesis; 'none' selects nothing."""
        raise NotImplementedError

    @staticmethod
    def accept(sel: Selection, cands: Sequence[Candidate], acc: AcceptCfg, g: Optional[np.ndarray],
               bounds: Optional[Mapping[str, float]] = None) -> bool:
        """Acceptance of the selected candidate (rules s | rho | plaus | consensus | both); never accepts a
        selection without pnp_ok."""
        raise NotImplementedError


class metrics_api:
    """lc2rerun/evaluate/metrics.py"""

    @staticmethod
    def table2_cell(qrecs: Sequence[QueryRecord], ecfg: EvalCfg, K: int) -> Table2Cell:
        """metrics.py: Retr.@d over all queries = [kf(rank 1) < d]; +PnP@d over all queries = [kf(selected) < d]
        with the fallback; +Verif.@d = precision among returned (selected pnp_ok and accepted) by verif_correct."""
        raise NotImplementedError

    @staticmethod
    def table3_rows(qrecs: Sequence[QueryRecord], ecfg: EvalCfg, K: int) -> List[Table3Row]:
        """metrics.py: N_v = queries whose selected candidate has pnp_ok; # = returned at s >= s_min;
        P = correct / # with correct = rte < pose_ok[0] and rre < pose_ok[1]; R_v = correct / N_v; F1 unrounded."""
        raise NotImplementedError

    @staticmethod
    def table5_cell(qrecs: Sequence[QueryRecord], ecfg: EvalCfg, K: int) -> Table5Cell:
        raise NotImplementedError

    @staticmethod
    def retrieval_cell(tops: Tops, adapter: DatasetAdapter, ecfg: EvalCfg, Ks: Sequence[int]) -> RetrCell:
        """metrics.py: retrieval-only rows (baselines, Boreas C row, CLS-vs-VLAD sentence)."""
        raise NotImplementedError

    @staticmethod
    def extras(qrecs: Sequence[QueryRecord], ecfg: EvalCfg, K: int) -> Dict[str, Any]:
        """metrics.py: top-K recall@d, all-query success at success_levels, coverage, mean RTE/RRE of returned,
        rejected-among-pose-correct, same_ts selected/returned fraction, revisit counts, s-vs-eta disagreement,
        K sweep over prefixes K <= K_max."""
        raise NotImplementedError

    @staticmethod
    def k_sweep(qrecs: Sequence[QueryRecord], ecfg: EvalCfg, Ks: Sequence[int]) -> Dict[int, Dict[str, Any]]:
        """Retr./+PnP/+Verif. for every prefix K in Ks (K <= K_max; K = 1 equals Retr. under fallback rank1)."""
        raise NotImplementedError


class report_api:
    """lc2rerun/evaluate/report.py - the only writer of evaluation outputs. Never edits the manuscript."""

    @staticmethod
    def write_eval(cfg: RunConfig, results: Mapping[str, Any], qrecs: Mapping[str, Sequence[QueryRecord]]) -> Path:
        """{work}/eval/{run_id}/: per_query.pt (every query: selected rank, s, eta, rho, r_hi, accepted, T_ab
        estimate, T_w_q estimate and GT, kf, rte/rre - accepted or not), cells.json, tables.md, tables_tex/*.tex
        (manuscript number format, '--', 'P(n)', shading/underline flags), text_numbers.json (keyed by manuscript
        location, with the stale tools/facts-accepted.txt entries), cmrnext_pairs.json, manifest.json (config hash,
        module hashes, chunk ids, adapter hashes, query-list hashes, env)."""
        raise NotImplementedError

    @staticmethod
    def stale_facts(manuscript_root: Path, superseded: Sequence[str]) -> List[Dict[str, str]]:
        """Read-only parse of tools/facts-accepted.txt: entries whose reason names a superseded artifact or value."""
        raise NotImplementedError


class legacy_api:
    """lc2rerun/evaluate/legacy.py - readers for old artifacts and per-cell legacy rules (gate R0)."""

    @staticmethod
    def read_artifact(kind: str, path: Path) -> List[Dict[str, Any]]:
        """Per-query rows from an old result file. kinds: 'kitti_raw' (zeroshot_pipeline/*_raw.pt, per candidate),
        'pnp_rerank' (r80 / 0009 04-02 / zs_confhi, selected only), 'pipeline' (pipeline_*, glob/fmat/pnp fields),
        'vivid_rerank' (March and 04-02 files, pnp_R/pnp_t in 04-02), 'vivid_zs' (zeroshot_vivid c2l/l2c_results),
        'vivid_l2c' (vivid_l2c_*), 'boreas' (meansub/lora pipeline), 'boreas_retr' (retrieval_debug_results h1/h2),
        'pilot' (pairs_/matches_/kitti_zs_ stores)."""
        raise NotImplementedError

    @staticmethod
    def legacy_cell(rule: str, rows: Sequence[Mapping[str, Any]], params: Mapping[str, Any]) -> Any:
        """Value of one R0 cell under a named legacy rule (e.g. 'retr_kf', 'retr_glob', 'pnp_rte_minus1_correct',
        'verif_rho', 'verif_s_kf', 'table3_kitti', 'table3_vivid_own_gt_gps_f1rounded', 'boreas_kf')."""
        raise NotImplementedError

    @staticmethod
    def load_manifest(path: Path) -> List[Dict[str, Any]]:
        """regress/manifest_old.yaml entries: id, location, artifact(s), reader kind, rule, params, expected,
        decimals, status ('reproducible' | 'reproducible_legacy_rule' | 'not_reproducible'), reason."""
        raise NotImplementedError


class gates_api:
    """lc2rerun/regress/gates.py"""

    @staticmethod
    def run_gate(name: str, cfg: RunConfig) -> GateRecord:
        """Run one gate (GATE_ORDER), write regress/<name>/report.json and update regress/gates.json (save_atomic)."""
        raise NotImplementedError

    @staticmethod
    def gate_valid(rec: GateRecord, current: Mapping[str, str]) -> bool:
        """True when rec passed and every module matching GATE_DEPS[rec.gate] has the recorded hash."""
        raise NotImplementedError

    @staticmethod
    def require_gates(names: Sequence[str], cfg: RunConfig) -> None:
        """Raise GateError naming each missing/invalid gate (exit EXIT_GATE)."""
        raise NotImplementedError


class backbone_api:
    """lc2rerun/retrieval/backbone.py (shared by plugins.py and lora_train.py)"""

    @staticmethod
    def load_backbone(model_id: str, device: str = 'cpu', adapter_dir: Optional[Path] = None):
        """(processor, model): transformers AutoImageProcessor/AutoModel from the HF cache (never dino_local; set
        DINO_WEIGHTS=/nonexistent/dinov3.pth, HF_HUB_OFFLINE=1); with adapter_dir, PeftModel.from_pretrained."""
        raise NotImplementedError

    @staticmethod
    def forward(processor: Any, model: Any, pils: Iterable[Any], n: int, *, batch: int = 16, device: str = 'cpu',
                want_tokens: bool = False, token_dtype: str = 'float16',
                tokens: str = 'with_registers') -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """CLS = pooler_output (= last_hidden_state[:, 0]) float32 [N, 768]; tokens [N, T, 768] in token_dtype with
        T = 200 ('with_registers', [:, 1:]) or 196 ('patch_only', [:, 5:]). Inputs are already 224 x 224."""
        raise NotImplementedError


class vlad_api:
    """lc2rerun/retrieval/vlad.py"""

    @staticmethod
    def fit_vocab(tokens: np.ndarray, cfg: VladCfg) -> np.ndarray:
        """64 centres: rng default_rng(seed) picks <= max_tokens tokens of the flattened DB-modality tokens,
        MiniBatchKMeans(n_clusters, batch_size=4096, n_init=3, random_state=seed); float32. Always fitted locally on
        CPU and shipped (sklearn versions differ on Colab)."""
        raise NotImplementedError

    @staticmethod
    def encode(tokens: np.ndarray, centers: np.ndarray, intra_norm: bool = True) -> np.ndarray:
        """Hard-assignment VLAD per frame (squared-distance argmin), residual sums, intra-normalisation (optional),
        flatten, L2. [N, 64 * 768] float32. Same arithmetic as retrieval_vlad_test.build_vlad."""
        raise NotImplementedError

    @staticmethod
    def centre(v: np.ndarray, mean: Optional[np.ndarray]) -> np.ndarray:
        """Subtract a mean vector (after aggregation) and L2-normalise rows."""
        raise NotImplementedError


class datasets_api:
    """lc2rerun/datasets/__init__.py"""

    @staticmethod
    def get_adapter(ds: str, cfg: RunConfig) -> DatasetAdapter:
        """Import ADAPTER_MODULES[ds] and call its make_adapter(cfg); cached per (ds, config_hash)."""
        raise NotImplementedError


class adapter_module_api:
    """lc2rerun/datasets/{kitti360,vivid,boreas}.py"""

    @staticmethod
    def make_adapter(cfg: RunConfig) -> DatasetAdapter:
        raise NotImplementedError


class import_pilot_api:
    """lc2rerun/tools/import_pilot.py"""

    @staticmethod
    def import_pilot(cfg: RunConfig, src: Path) -> Dict[str, Any]:
        """Map pilot pairs_/matches_{seq}[_acc5].pt and kitti_zs_{seq}.pt into the store (seeded=False) when their
        cam/depth variants equal the run's; recompute every PairRecord from the dequantised matches and the depth
        cache (pilot float-match values kept in PairRecord.legacy); report agreement. Read-only on the pilot."""
        raise NotImplementedError


class dt_diag_api:
    """lc2rerun/tools/dt_diag.py"""

    @staticmethod
    def dt_diag(cfg: RunConfig, seq: str) -> Dict[str, Any]:
        """VIVID clocks of one session from sensor content, never from localisation results or GPS (GT v3):
        the camera offset by aligning LiDAR range-discontinuity edges with image edges (joint fit over the sessions
        of the recording day: one shared camera-frame rotation correction, common 84.17 ppm slope, one offset per
        session; rigid convention = raw scan at its stamp, physical = deskewed), and the SLAM pose time from the
        camera-vs-SLAM rotation (DT_slam; LiDAR-only ICP rotation as an independent check). Runs the missing
        per-session measurements under {work}/gt_vivid_v3/dt_diag, writes {work}/gt_vivid_v3/clocks.json and returns
        the session's entry (camera_dt.rigid / camera_dt.physical {t_ref, dt_at_t_ref, slope, sigma_ms, n},
        dt_slam {..., delta_ms, e_ms, method}). CPU."""
        raise NotImplementedError


class bundle_api:
    """lc2rerun/tools/bundle.py (+ colab_setup.py, colab_assemble.py)"""

    @staticmethod
    def bundle(cfg: RunConfig, ds: str, out: Path) -> Dict[str, Any]:
        """Per-dataset Colab bundle: frames, poses, calibration, the camera images the plan needs, npz depth, tops
        (never VLAD descriptors), manifest, tar parts of ~400 MB split into 40 MB chunks with md5; ds 'code' bundles
        MINIMA src + RoMa + weights, the DINOv3 HF cache and lc2rerun. Identical absolute paths on the VM."""
        raise NotImplementedError


class cli_api:
    """lc2rerun/cli.py"""

    @staticmethod
    def main(argv: Optional[Sequence[str]] = None) -> int:
        """python3 -m lc2rerun.cli <cmd> --config configs/base.yaml [overlay ...]; commands of spec section 14.
        Refuses python -I (local packages live in ~/.local) and a cwd under /tmp; checks that stdlib modules
        (inspect, types, json) are not shadowed; returns an EXIT_* code."""
        raise NotImplementedError


MODULE_CONTRACTS: Dict[str, type] = {
    'lc2rerun.config': config_api,
    'lc2rerun.geometry': geometry_api,
    'lc2rerun.store': store_api,
    'lc2rerun.render': render_api,
    'lc2rerun.datasets': datasets_api,
    'lc2rerun.datasets.kitti360': adapter_module_api,
    'lc2rerun.datasets.vivid': adapter_module_api,
    'lc2rerun.datasets.boreas': adapter_module_api,
    'lc2rerun.retrieval.backbone': backbone_api,
    'lc2rerun.retrieval.vlad': vlad_api,
    'lc2rerun.retrieval.plugins': retrieval_api,
    'lc2rerun.retrieval.lora_train': lora_api,
    'lc2rerun.match.matcher': matcher_api,
    'lc2rerun.match.pnp': pnp_api,
    'lc2rerun.match.core': core_api,
    'lc2rerun.evaluate.candidates': candidates_api,
    'lc2rerun.evaluate.select_accept': select_api,
    'lc2rerun.evaluate.metrics': metrics_api,
    'lc2rerun.evaluate.report': report_api,
    'lc2rerun.evaluate.legacy': legacy_api,
    'lc2rerun.regress.gates': gates_api,
    'lc2rerun.tools.import_pilot': import_pilot_api,
    'lc2rerun.tools.dt_diag': dt_diag_api,
    'lc2rerun.tools.bundle': bundle_api,
    'lc2rerun.cli': cli_api,
}

ADAPTER_MODULES: Dict[str, str] = {'kitti360': 'lc2rerun.datasets.kitti360', 'vivid': 'lc2rerun.datasets.vivid',
                                   'boreas': 'lc2rerun.datasets.boreas'}


def _sig(fn: Callable) -> List[Tuple[str, Any, Any]]:
    return [(p.name, p.kind, p.default) for p in inspect.signature(fn).parameters.values()]


def check_conformance(module_name: str) -> List[str]:
    """Problems of one implementation module against its contract: missing functions or differing parameter
    names/kinds/defaults. Used by tests/test_api_conformance.py once the module exists."""
    import importlib
    spec_cls = MODULE_CONTRACTS[module_name]
    mod = importlib.import_module(module_name)
    out = []
    for name, obj in vars(spec_cls).items():
        if not isinstance(obj, staticmethod):
            continue
        fn = getattr(mod, name, None)
        if fn is None:
            out.append(f'{module_name}.{name} missing')
        elif _sig(fn) != _sig(obj.__func__):
            out.append(f'{module_name}.{name} signature {inspect.signature(fn)} != {inspect.signature(obj.__func__)}')
    return out
