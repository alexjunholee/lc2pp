"""LoRA trainer of the rerun harness: the March recipe (contract api.lora_api.train_lora; spec section 10.5).

Ported, not reinvented. The two references (read-only) are cited as K:<line> and M:<line>:
  K = ~/ws_xloc/lc2pp/table23_rerun/train_lora_0000_r80.py     (KITTI 0000, the r80 adapter)
  M = ~/ws_xloc/lc2pp/pilot_20261016/train_lora_march_gt.py     (VIVID March recipe on GT rows, 2026-10-16 pilot)

  recipe element                                  reference                      here
  student DINOv3 B/16 + LoRA r 64, alpha 128,     K:220-229 M:159-165            _student(): backbone.load_backbone on
    dropout 0.05, q/k/v/o_proj, bias none                                        CPU, then get_peft_model (cfg.lora)
  frozen teacher on the camera, features once     K:214-218,336-347 M:153-157,   backbone.load_backbone + backbone.
                                                  322-337                        forward (the evaluation camera path)
  readout pooler_output else last_hidden_state[0] K:236-245 M:172-179            _cls() (= backbone.forward)
  camera image -> PIL 224 (PIL default bicubic)   K:299,304 M:276-279            plugins.ImageSource with the adapter's
  depth -> disparity PIL 224 (bilinear)           K:119-127,300-306 M:94-103,    'train' camera purpose, render.
                                                  283-291                        get_depth + render.to_disparity_pil
  processor(images=imgs[i:i+64])                  K:317-327 M:300-307            _pixel_values() (same call)
  multi-positive symmetric InfoNCE, tau 0.07      K:143-201 M:107-143            info_nce() + pair_masks()
    positives d < 10 m | eye                      K:172-176 (M:122-126 no eye)
    negatives every non-positive                  K:185-191 M:132-134            neg_rule all_nonpos; beyond_50m is new
                                                                                 (NEG_THRESH_M was passed, never used)
  distillation 1 - cos(student, teacher)          K:392-394 M:377-379
  loss lambda_nce * nce + lambda_dist * dist      K:396 M:381
  AdamW(trainable, lr 3e-4, wd 0.01)              K:352-355 M:342-345
  LambdaLR per epoch: (e+1)/w, then cosine        K:358-362 M:347-351            lr_factor()
  epoch: student.train(), randperm, batch 32,     K:367-408 M:356-396            train_lora() loop
    skip batches < 4, clip_grad_norm_ 1.0,
    scheduler.step() per epoch
  validation: student LiDAR (queries) vs teacher  K:249-269,413-423              val_retrieval()
    camera (DB) of the val rows, R@1@25m           M:183-202,398-408
  best checkpoint on strict improvement           K:433-437 M:418-422            best/ (+ last/ always)
  split: chronological, last 20 % validates       M:254-258                      VIVID/Boreas: here; KITTI: adapter
  pair cap RandomState(...).choice, sorted        M:260-264                      lora.max_pairs (seed lora.seed)

Inputs are produced by the evaluation's own code: plugins.ImageSource (BGR -> RGB, retrieval.resize filters, 224 x 224),
render.get_depth with the training depth variant, the backbone processor and backbone.forward. Two checks run in every
training: before the first step, the zero-initialised student on the training pixel values must reproduce
backbone.forward on the same PIL inputs (training path == evaluation path); after training, every saved checkpoint is
reloaded through backbone.load_backbone (the plug-in loader) and must reproduce the in-training descriptors.

Deviations from the references, each forced by the protocol or a defect:
  * Seeds (the references were unseeded): torch.manual_seed + np.random.seed(lora.seed) before the LoRA init; the
    epoch permutations come from a CPU torch.Generator(lora.seed); the pair cap from RandomState(lora.seed).
  * Positions (Q36): 3D optical centres geometry.centre(gt, ref, 'rgb', 'optical') = T_w_rgb[:3, 3] (K used the IMU
    translation, M the 2D SLAM LiDAR position); distances in float64 (the references used float32 cdist).
  * Rows: the adapter's training rows (VIVID: GT rows that also have a scan; M rendered zero depth without one).
  * best starts at -inf (K/M started at 0 and never wrote best/ if R@1@25m stayed 0).
  * history 'lr' is the rate used in the epoch; K/M logged scheduler.get_last_lr() after the step ('lr_next' here).
Kept on purpose (port, not reinvention): the b->a InfoNCE term exponentiates the TRANSPOSED row-max-shifted logits
(K:195-199, M:137-141), so student i enters teacher j's softmax as L_ij - max_k L_ik; and student.train() also enables
DINOv3's train-time RoPE coordinate rescale (pos_embed_rescale 2.0 in the HF config) besides the LoRA dropout.

Output: {out_root}/{ds}/{train_seq}/{recipe_hash}/{best,last}/ (peft save_pretrained) + train_log.json, written into
{recipe_hash}.partial-<host>-<pid> and renamed when complete, so a directory with that name is always complete. A
complete directory is reused when its recorded recipe and input identity equal the current ones (ProvenanceError
otherwise). recipe_hash(cfg, ds) is config-only (plugins.adapter_dir calls it without data access): every cfg.lora field
(epochs and ckpt resolved for ds), the dataset's config section except fields that only shape the evaluation
(EVAL_ONLY_FIELDS), cfg.depth except the query-side option, the backbone, HF model, resize filters, image size, the
data roots of ds and the protocol.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from lc2rerun import api as A
from lc2rerun.retrieval import plugins as PL

RECIPE_VERSION = 'lora_train.v1'      # bump when a change of this module changes what an adapter learns
LOG_NAME = 'train_log.json'
CKPTS_NEW = ('last', 'best_val', 'inner_val')
MIN_BATCH = 4                          # K:376-377, M:365-367: batches smaller than 4 are skipped
PIX_BATCH = 64                         # K:317, M:300: processor batch
FWD_BATCH = 32                         # K:339-344, M:325-333: teacher / validation forward batch (BATCH_SIZE)
VAL_THRESHOLDS_M = (5.0, 10.0, 25.0)   # K:255, M:189
VAL_KS = (1, 5, 10, 20)                # K:256, M:190
SELECT_KEY = 'R@1_25.0m'               # K:425, M:410
REVISIT_DT_S = 60.0                    # lora.revisit_negatives mask_dt60 (Q10)
PROBE_ROWS = 64                        # rows of the reload check when a recipe has no validation rows
INPUT_CHECK_ROWS = 8                   # rows of the training-path == evaluation-path check

# Dataset-section fields that only shape the evaluation (which sequences, queries or DB), never the LoRA training
# inputs. Every other field, including fields added to the schema later, enters the recipe hash.
EVAL_ONLY_FIELDS: Dict[str, Tuple[str, ...]] = {
    'kitti360': ('seqs', 'queries', 'vlad_train_mean', 'acc_odometry'),
    'vivid': ('eval_seqs', 'db', 'alignment_file', 'db_exclude_same_ts', 'queries', 'query_pool', 'query_freeze'),
    'boreas': ('queries', 'lora_readout', 'query_rule', 'c2c_descriptor', 'retrieval_population'),
}
DEPTH_QUERY_ONLY_FIELDS: Tuple[str, ...] = ('acc_query_side',)   # LoRA trains on map-side depth (GT poses)
DATA_ROOTS: Dict[str, Tuple[str, ...]] = {'kitti360': ('kitti',), 'vivid': ('vivid', 'vivid_vpr', 'vivid_calib'),
                                          'boreas': ('boreas',)}


def _log(msg: str) -> None:
    print(f'[{time.strftime("%H:%M:%S")}] lora {msg}', flush=True)


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Recipe identity
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def ckpt_rule(cfg: A.RunConfig, ds: str) -> str:
    ck = cfg.lora.ckpt
    return str(ck.get(ds, 'last')) if isinstance(ck, Mapping) else str(ck)


def ckpt_dirname(rule: str) -> str:
    """Checkpoint directory the evaluation reads (plugins._ckpt_name): 'last' for ckpt last, else 'best'."""
    return 'last' if rule == 'last' else 'best'


def epochs_of(cfg: A.RunConfig, ds: str) -> int:
    e = cfg.lora.epochs.get(ds) if isinstance(cfg.lora.epochs, Mapping) else cfg.lora.epochs
    if e is None or int(e) < 1:
        raise A.ConfigError(f'lora.epochs has no positive value for {ds} ({cfg.lora.epochs!r})')
    return int(e)


def _file_sha(p: Optional[str]) -> Optional[str]:
    if not p or not Path(p).is_file():
        return None
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()[:16]


def model_id_of(cfg: A.RunConfig) -> str:
    if cfg.retrieval.backbone not in PL.BACKBONE_MODELS:
        raise A.ConfigError(f'retrieval.backbone {cfg.retrieval.backbone!r}: LoRA trains on {sorted(PL.BACKBONE_MODELS)}')
    return PL.BACKBONE_MODELS[cfg.retrieval.backbone] or cfg.roots.hf_model


def recipe(cfg: A.RunConfig, ds: str) -> Dict[str, Any]:
    """Everything that defines one adapter of ds apart from the training sequence (the directory above the hash)."""
    if ds not in A.DATASETS:
        raise A.ConfigError(f'unknown dataset {ds!r}')
    lora = dataclasses.asdict(cfg.lora)
    lora['epochs'] = epochs_of(cfg, ds)
    lora['ckpt'] = ckpt_rule(cfg, ds)
    section = {k: v for k, v in dataclasses.asdict(getattr(cfg, ds)).items() if k not in EVAL_ONLY_FIELDS[ds]}
    depth = {k: v for k, v in dataclasses.asdict(cfg.depth).items() if k not in DEPTH_QUERY_ONLY_FIELDS}
    out = dict(version=RECIPE_VERSION, ds=ds, protocol=cfg.protocol, lora=lora, data=section, depth=depth,
               backbone=cfg.retrieval.backbone, model=model_id_of(cfg), resize=dict(cfg.retrieval.resize),
               img=list(PL.IMG_SIZE), roots={k: getattr(cfg.roots, k) for k in DATA_ROOTS[ds]})
    if ds == 'vivid' and cfg.vivid.dt_source == 'fitted':
        out['dt_fitted_sha'] = _file_sha(cfg.vivid.dt_fitted_file)
    return out


def recipe_hash(cfg: A.RunConfig, ds: str) -> str:
    """Directory name of the adapters of ds under this config (plugins.adapter_dir); config-only, no data access."""
    return A.stable_hash(recipe(cfg, ds), 12)


def lora_settings(cfg: A.RunConfig, ds: str) -> List[A.SettingCfg]:
    return [s for s in cfg.retrieval.settings if s.plugin == 'lora' and (s.datasets is None or ds in s.datasets)]


def _adapter(cfg: A.RunConfig, ds: str, adapter: Any = None) -> Any:
    if adapter is not None:
        return adapter
    from lc2rerun.datasets import get_adapter
    return get_adapter(ds, cfg)


def needed_train_seqs(cfg: A.RunConfig, ds: str, adapter: Any = None) -> List[str]:
    """Training sequences of every adapter a LoRA setting of the config reads on ds (plugins.lora_train_seq of each
    evaluation sequence): KITTI each sequence, VIVID the campus / city training sessions, Boreas the map drive."""
    if not lora_settings(cfg, ds):
        return []
    ad = _adapter(cfg, ds, adapter)
    out: List[str] = []
    for s in ad.sequences('eval'):
        t = PL.lora_train_seq(cfg, ds, s)
        if t not in out:
            out.append(t)
    return out


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Training plan: rows, split, positions, variants (no torch; shared with tools/bundle --kind train)
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def train_depth_role(adapter: Any, seq: str) -> str:
    """'train' when the adapter defines a LoRA training depth (KITTI, lora.fill_px), else 'db' (map-side depth, GT
    poses for acc5). rr render (cli._render_rows) and the bundles make the same choice."""
    try:
        adapter.depth_variant(seq, 'train')
        return 'train'
    except ValueError:
        return 'db'


class TrainCamera:
    """Adapter view whose 'retrieval' camera purpose is the adapter's 'train' purpose, so plugins.ImageSource (the
    evaluation's image code) produces the training camera images; every other attribute is the adapter's own."""

    def __init__(self, adapter: Any):
        self._adapter = adapter

    def cam_variant(self, seq: str, purpose: str) -> A.CamVariant:
        return self._adapter.cam_variant(seq, 'train' if purpose == 'retrieval' else purpose)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._adapter, name)


def row_positions(gt: A.GTTable, refs: Sequence[A.FrameRef], mode: str) -> np.ndarray:
    """InfoNCE / validation positions of rows: optical3d = geometry.centre(.., 'rgb', 'optical') = T_w_rgb[:3, 3];
    legacy lidar2d = the pilot trainer's 2D SLAM LiDAR position (M:251)."""
    from lc2rerun import geometry as G
    if mode == 'optical3d':
        app, centre, dim = 'rgb', 'optical', 3
    elif mode == 'lidar2d':
        app, centre, dim = 'depth', 'lidar2d', 2
    else:
        raise A.ConfigError(f'lora.positions {mode!r} unknown (optical3d; legacy lidar2d)')
    out = []
    for r in refs:
        try:
            out.append(G.centre(gt, r, app, centre))
        except KeyError as e:
            raise A.ConfigError(f'{r.id()}: no position for lora.positions {mode} ({e})') from None
    return np.asarray(out, np.float64).reshape(len(refs), dim)


def split_rows(rows: Sequence[A.FrameRef], own_val: Optional[Sequence[A.FrameRef]], rule: str,
               val_frac: float) -> Tuple[List[A.FrameRef], List[A.FrameRef], str]:
    """(train, val, how). ckpt last: every row trains. best_val / inner_val: the adapter's own validation rows when
    it returns them (KITTI 'lora_val'), else the last val_frac of the chronological rows (M:254-258)."""
    rows = list(rows)
    if rule == 'last':
        if own_val:
            raise A.ConfigError(f'ckpt last, but the adapter returns {len(own_val)} validation rows')
        return rows, [], 'all rows train (ckpt last)'
    if rule not in ('best_val', 'inner_val'):
        raise A.ConfigError(f'lora.ckpt {rule!r} unknown here ({list(CKPTS_NEW)})')
    if own_val is not None:
        return rows, list(own_val), f"adapter split: train_rows 'lora' / 'lora_val' ({rule})"
    if not 0.0 < float(val_frac) < 1.0:
        raise A.ConfigError(f'lora.val_frac {val_frac} must lie in (0, 1)')
    cut = int(len(rows) * (1.0 - float(val_frac)))
    return rows[:cut], rows[cut:], f'trainer split: chronological, last val_frac={val_frac:g} validates ({rule})'


def cap_rows(rows: Sequence[A.FrameRef], max_pairs: Optional[int], seed: int) -> List[A.FrameRef]:
    """lora.max_pairs: uniform subset without replacement, kept in row order (M:260-264)."""
    rows = list(rows)
    if max_pairs is None or len(rows) <= int(max_pairs):
        return rows
    if int(max_pairs) < MIN_BATCH:
        raise A.ConfigError(f'lora.max_pairs {max_pairs} < {MIN_BATCH} (no batch would be trained)')
    sel = np.sort(np.random.RandomState(int(seed)).choice(len(rows), int(max_pairs), replace=False))
    return [rows[int(i)] for i in sel]


def eval_query_lists(cfg: A.RunConfig, ds: str, adapter: Any) -> Dict[str, List[A.FrameRef]]:
    """Every query list the evaluation of ds reads: each evaluation sequence x setting x direction (plugins.query_list,
    so Boreas direction-aware and retrieval-only populations are included)."""
    out: Dict[str, List[A.FrameRef]] = {}
    for seq in adapter.sequences('eval'):
        for st in cfg.retrieval.settings:
            if st.datasets is not None and ds not in st.datasets:
                continue
            for d in st.directions:
                out[f'{seq}/{d}/{st.name}'] = PL.query_list(adapter, seq, d, st).refs()
    return out


@dataclass
class TrainPlan:
    ds: str
    train_seq: str
    rule: str
    ckpt_dir: str
    split: str
    n_available: int
    train: List[A.FrameRef]
    val: List[A.FrameRef]
    cam_variant: str
    depth_role: str
    depth_variant: str
    gt_id: str
    world_id: str
    frame_table: str
    positions: str
    pos_train: np.ndarray
    pos_val: np.ndarray
    t_train: np.ndarray
    t_val: np.ndarray
    eval_queries: Dict[str, int] = field(default_factory=dict)
    query_seqs: List[str] = field(default_factory=list)

    def identity(self) -> Dict[str, Any]:
        """What the adapter was trained on (recorded in train_log.json; a reused directory must match it)."""
        return dict(ds=self.ds, train_seq=self.train_seq, ckpt=self.rule, split=self.split,
                    n_available=self.n_available, n_train=len(self.train), n_val=len(self.val),
                    train_rows=A.stable_hash([r.id() for r in self.train]),
                    val_rows=A.stable_hash([r.id() for r in self.val]), cam_variant=self.cam_variant,
                    depth_role=self.depth_role, depth_variant=self.depth_variant, gt_id=self.gt_id,
                    world_id=self.world_id, frame_table=self.frame_table, positions=self.positions,
                    positions_hash=A.stable_hash(np.concatenate([self.pos_train, self.pos_val]).astype(np.float64)))

    def summary(self) -> Dict[str, Any]:
        return dict(self.identity(), ckpt_dir=self.ckpt_dir, eval_queries=dict(self.eval_queries),
                    train_idx=[r.idx for r in self.train[:3]] + (['...'] if len(self.train) > 3 else []),
                    val_first_last=[self.val[0].idx, self.val[-1].idx] if self.val else None)


def training_plan(cfg: A.RunConfig, ds: str, train_seq: str, adapter: Any = None) -> TrainPlan:
    """Rows, split, positions and variants of one adapter, with every check that must hold before training: rows of
    train_seq only, chronological, train and val disjoint, scan and camera on every row, GT positions, and no row
    that is an evaluation query of ds. Needs no torch (rr train-lora --dry-run, tools/bundle --kind train)."""
    ad = _adapter(cfg, ds, adapter)
    lc = cfg.lora
    rule = ckpt_rule(cfg, ds)
    if rule == 'best_on_eval':
        raise A.ConfigError('lora.ckpt best_on_eval selects the checkpoint on evaluation queries; the trainer refuses '
                            'it (the legacy adapters come from the old checkpoints)')
    if rule not in CKPTS_NEW:
        raise A.ConfigError(f'lora.ckpt {rule!r} for {ds} unknown ({list(CKPTS_NEW)})')
    if lc.neg_rule == 'beyond_50m' and float(lc.neg_m) < float(lc.pos_m):
        raise A.ConfigError(f'lora.neg_m {lc.neg_m} < lora.pos_m {lc.pos_m}')
    rows = list(ad.train_rows(train_seq, 'lora'))
    if not rows:
        raise A.ConfigError(f'{ds}/{train_seq}: no LoRA training rows')
    seqs = sorted({r.seq for r in rows})
    if seqs != [train_seq]:
        raise A.ConfigError(f'{ds}: train_rows({train_seq!r}, lora) are rows of {seqs}; train the adapter of that '
                            f'sequence instead')
    try:
        own_val: Optional[List[A.FrameRef]] = list(ad.train_rows(train_seq, 'lora_val'))
    except (KeyError, ValueError, NotImplementedError):   # no 'lora_val' purpose (VIVID, Boreas): the trainer splits
        own_val = None
    ft = ad.frame_table(train_seq)
    t_ref = np.array([ft.frames[r.idx].t_ref for r in rows], np.float64)
    if own_val is None and rule != 'last' and np.any(np.diff(t_ref) < 0):
        raise A.ConfigError(f'{ds}/{train_seq}: training rows are not chronological; the val_frac split needs them '
                            'in time order')
    train, val, how = split_rows(rows, own_val, rule, lc.val_frac)
    if rule != 'last' and not val:
        raise A.ConfigError(f'{ds}/{train_seq}: ckpt {rule} but no validation rows')
    if not train:
        raise A.ConfigError(f'{ds}/{train_seq}: no training rows after the split')
    n_available = len(train)
    train = cap_rows(train, lc.max_pairs, lc.seed)
    st, sv = set(train), set(val)
    if st & sv:
        raise A.ConfigError(f'{ds}/{train_seq}: {len(st & sv)} rows both train and validate')
    if any(r.seq != train_seq for r in val):
        raise A.ConfigError(f'{ds}/{train_seq}: validation rows of another sequence')
    missing = [r.idx for r in list(train) + list(val)
               if not ft.frames[r.idx].scan_path or not ft.frames[r.idx].cam_path]
    if missing:
        raise A.ConfigError(f'{ds}/{train_seq}: {len(missing)} training/validation rows lack a scan or a camera '
                            f'image, e.g. rows {missing[:5]}')
    # no evaluation query may train or validate (asserted against every list the evaluation reads)
    lists = eval_query_lists(cfg, ds, ad)
    used = st | sv
    clash = {k: sorted(r.idx for r in set(v) & used) for k, v in lists.items()}
    clash = {k: v for k, v in clash.items() if v}
    if clash:
        k0 = next(iter(clash))
        raise A.ConfigError(f'{ds}/{train_seq}: training/validation rows are evaluation queries: {k0} rows '
                            f'{clash[k0][:5]} ({len(clash)} lists)')
    gt = ad.gt_table(train_seq)
    role = train_depth_role(ad, train_seq)
    return TrainPlan(
        ds=ds, train_seq=train_seq, rule=rule, ckpt_dir=ckpt_dirname(rule), split=how, n_available=n_available,
        train=list(train), val=list(val), cam_variant=ad.cam_variant(train_seq, 'train').id(), depth_role=role,
        depth_variant=ad.depth_variant(train_seq, role).id(), gt_id=gt.gt_id, world_id=gt.world_id,
        frame_table=ft.hash(), positions=lc.positions,
        pos_train=row_positions(gt, train, lc.positions), pos_val=row_positions(gt, val, lc.positions),
        t_train=np.array([ft.frames[r.idx].t_ref for r in train], np.float64),
        t_val=np.array([ft.frames[r.idx].t_ref for r in val], np.float64),
        eval_queries={k: len(v) for k, v in lists.items()},
        query_seqs=sorted({r.seq for v in lists.values() for r in v}))


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Loss, schedule, validation metric (ports)
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def pair_masks(pos: np.ndarray, t: np.ndarray, lc: A.LoRACfg) -> Tuple[np.ndarray, np.ndarray]:
    """(positive, negative) [B, B] bool masks of one batch. Positives: closer than pos_m, plus the diagonal (K:174).
    Negatives: 'all_nonpos' every other sample (K:186, M:132); 'beyond_50m' only samples farther than neg_m, so
    pos_m <= d <= neg_m leaves the denominator. revisit 'mask_dt60' also drops negatives more than 60 s apart that
    lie within neg_m (possible revisits of a SLAM map without loop closure)."""
    pos = np.asarray(pos, np.float64)
    d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
    eye = np.eye(len(pos), dtype=bool)
    P = (d < float(lc.pos_m)) | eye
    if lc.neg_rule == 'all_nonpos':
        N = ~P
    elif lc.neg_rule == 'beyond_50m':
        N = (d > float(lc.neg_m)) & ~P
    else:
        raise A.ConfigError(f'lora.neg_rule {lc.neg_rule!r} unknown (all_nonpos | beyond_50m)')
    if lc.revisit_negatives == 'mask_dt60':
        t = np.asarray(t, np.float64)
        N = N & ~((np.abs(t[:, None] - t[None, :]) > REVISIT_DT_S) & (d <= float(lc.neg_m)))
    elif lc.revisit_negatives != 'keep':
        raise A.ConfigError(f'lora.revisit_negatives {lc.revisit_negatives!r} unknown (keep | mask_dt60)')
    return P, N


def band_mask(pos: np.ndarray, lc: A.LoRACfg) -> np.ndarray:
    """Off-diagonal pairs with pos_m <= d <= neg_m: the samples the two neg_rule values treat differently (Q26)."""
    pos = np.asarray(pos, np.float64)
    d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
    return (d >= float(lc.pos_m)) & (d <= float(lc.neg_m)) & ~np.eye(len(pos), dtype=bool)


def batch_pair_stats(pos: np.ndarray, t: np.ndarray, P: np.ndarray, N: np.ndarray, lc: A.LoRACfg) -> Dict[str, int]:
    """Pair counts of one batch (off-diagonal, ordered pairs): positives, the pos_m..neg_m band, negatives used, and
    negatives more than 60 s apart (all / within neg_m = what mask_dt60 removes). Q10 / Q26 reporting."""
    pos = np.asarray(pos, np.float64)
    d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
    off = ~np.eye(len(pos), dtype=bool)
    dt = np.abs(np.asarray(t, np.float64)[:, None] - np.asarray(t, np.float64)[None, :])
    far_t = dt > REVISIT_DT_S
    return dict(anchors=int(len(pos)), pos=int((P & off).sum()),
                band=int(((d >= float(lc.pos_m)) & (d <= float(lc.neg_m)) & off).sum()), neg=int(N.sum()),
                neg_dt60=int((N & far_t).sum()), neg_dt60_near=int((N & far_t & (d <= float(lc.neg_m))).sum()))


def info_nce(feat_a, feat_b, pos_mask, neg_mask, tau: float):
    """Symmetric multi-positive InfoNCE of K:143-201 (= M:107-143) with an explicit negative mask; with
    neg_mask = ~pos_mask it is the reference operation for operation, including the b->a term on the transposed
    row-max-shifted logits."""
    import torch
    import torch.nn.functional as F
    B = feat_a.shape[0]
    if B < 2:
        return torch.tensor(0.0, device=feat_a.device)
    a_n = F.normalize(feat_a, dim=1)
    b_n = F.normalize(feat_b, dim=1)
    logits = a_n @ b_n.T / tau
    logits_max = logits.max(dim=1, keepdim=True).values.detach()
    logits = logits - logits_max
    exp_logits = torch.exp(logits)
    pos_exp = (exp_logits * pos_mask.float()).sum(dim=1)
    neg_exp = (exp_logits * neg_mask.float()).sum(dim=1)
    loss_a2b = -torch.log(pos_exp / (pos_exp + neg_exp + 1e-8)).mean()
    logits_T = logits.T
    exp_logits_T = torch.exp(logits_T - logits_T.max(dim=1, keepdim=True).values.detach())
    pos_exp_T = (exp_logits_T * pos_mask.T.float()).sum(dim=1)
    neg_exp_T = (exp_logits_T * neg_mask.T.float()).sum(dim=1)
    loss_b2a = -torch.log(pos_exp_T / (pos_exp_T + neg_exp_T + 1e-8)).mean()
    return (loss_a2b + loss_b2a) / 2


def lr_factor(epoch: int, warmup: int, epochs: int) -> float:
    """K:358-361 / M:347-350: linear warm-up (epoch + 1) / warmup, then half-cosine to the last epoch."""
    if epoch < warmup:
        return (epoch + 1) / warmup
    return float(0.5 * (1 + np.cos(np.pi * (epoch - warmup) / (epochs - warmup))))


def _l2(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)     # F.normalize(eps=1e-12)


def val_retrieval(feats_q: np.ndarray, feats_db: np.ndarray, positions: np.ndarray, pos_m: float = 10.0,
                  neg_m: float = 50.0) -> Tuple[Dict[str, float], Optional[float]]:
    """K:249-269 / M:183-202: cosine similarity of every query against every DB row of the same split (the query's
    own row included), R@k within th m by position, d' between pairs closer than pos_m (diagonal excluded) and
    farther than neg_m. Returns ({'R@{k}_{th}m': %}, d' or None)."""
    sim = _l2(feats_q) @ _l2(feats_db).T
    p = np.asarray(positions, np.float64)
    dist = np.linalg.norm(p[:, None] - p[None, :], axis=2)
    order = np.argsort(-sim, axis=1)
    rows = np.arange(len(sim))[:, None]
    res: Dict[str, float] = {}
    for th in VAL_THRESHOLDS_M:
        for k in VAL_KS:
            top = order[:, :k]
            res[f'R@{k}_{th}m'] = float(np.sum(np.any(dist[rows, top] < th, axis=1)) / len(sim) * 100)
    pm = dist < pos_m
    np.fill_diagonal(pm, False)
    ps, ns = sim[pm], sim[dist > neg_m]
    dp = None
    if len(ps) and len(ns):
        dp = float((ps.mean() - ns.mean()) / np.sqrt(0.5 * (ps.var() + ns.var() + 1e-12)))
    return res, dp


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Models and inputs
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def train_device(cfg: A.RunConfig) -> str:
    """cfg.compute.device, refused when CUDA is configured but absent (backbone.resolve_device would fall back to
    the CPU silently, which turns a GPU minute into a CPU hour)."""
    import torch
    dev = str(cfg.compute.device)
    if dev.startswith('cuda') and not torch.cuda.is_available():
        raise A.ConfigError(f'compute.device {dev} but CUDA is not available here; train on the GPU host, or pass '
                            '--set compute.device=cpu to train on the CPU on purpose')
    return dev


def _cls(out):
    pooled = getattr(out, 'pooler_output', None)
    return pooled if pooled is not None else out.last_hidden_state[:, 0]


def _pixel_values(processor: Any, pils: Sequence[Any], batch: int = PIX_BATCH):
    """K:317-322 / M:300-307: the processor call of backbone.forward, in batches of 64."""
    import torch
    if not pils:
        return torch.zeros(0, 3, *PL.IMG_SIZE)
    return torch.cat([processor(images=list(pils[i:i + batch]), return_tensors='pt')['pixel_values']
                      for i in range(0, len(pils), batch)], dim=0)


def _student(model_id: str, lc: A.LoRACfg, device: str):
    """K:220-229 / M:159-165 on the backbone loader of the plug-ins; LoRA initialised on the CPU after seeding, so
    the initial adapter does not depend on the device."""
    import torch
    from peft import LoraConfig, get_peft_model
    from lc2rerun.retrieval import backbone as BB
    _, base = BB.load_backbone(model_id, 'cpu')
    torch.manual_seed(int(lc.seed))
    np.random.seed(int(lc.seed))
    conf = LoraConfig(r=int(lc.rank), lora_alpha=int(lc.alpha), target_modules=list(lc.modules),
                      lora_dropout=float(lc.dropout), bias='none')
    return get_peft_model(base, conf).to(BB.resolve_device(device))


def _pils(img: Any, refs: Sequence[A.FrameRef], modality: str, role: str, threads: int) -> List[Any]:
    """ImageSource.pil of every row, in order. The first row is built alone: a depth cache miss writes the variant
    directory's depth_meta.json through render._write_meta, whose temp name is unique per process but not per thread,
    so concurrent first misses would collide; once written, the directory is registered and threads skip it."""
    if not refs:
        return []
    first = img.pil(refs[0], modality, role)
    if threads <= 1 or len(refs) == 1:
        return [first] + [img.pil(r, modality, role) for r in refs[1:]]
    with ThreadPoolExecutor(threads) as ex:
        return [first] + list(ex.map(lambda r: img.pil(r, modality, role), refs[1:]))


def _hf_snapshot(model_id: str) -> str:
    """Snapshot identity of the offline HF model (the hf_snapshot rule of store.external_hashes)."""
    hf_home = Path(os.environ.get('HF_HOME', Path.home() / '.cache' / 'huggingface'))
    repo = hf_home / 'hub' / ('models--' + model_id.replace('/', '--'))
    ref = repo / 'refs' / 'main'
    if not ref.exists():
        return 'missing'
    snap = ref.read_text().strip()
    sd = repo / 'snapshots' / snap
    h = hashlib.sha256()
    for q in sorted(q for q in sd.rglob('*') if q.is_file() or q.is_symlink()) if sd.exists() else []:
        h.update(q.relative_to(sd).as_posix().encode() + b'\0' + os.path.basename(os.path.realpath(q)).encode() + b'\n')
    return f'{model_id}@{snap}:{h.hexdigest()[:16]}'


def _save_adapter(student: Any, d: Path) -> None:
    """peft save_pretrained into d.tmp, then swap it in (best/ is rewritten on every improvement). No embedding layer
    is a LoRA target, so save_embedding_layers=False writes what 'auto' writes, without peft's hub probe for the base
    config (offline: a warning)."""
    tmp = d.with_name(d.name + '.tmp')
    if tmp.exists():
        shutil.rmtree(tmp)
    student.save_pretrained(str(tmp), save_embedding_layers=False)
    if d.exists():
        shutil.rmtree(d)
    os.replace(tmp, d)


def _reload_check(model_id: str, ckpt: Path, processor: Any, pils: Sequence[Any], want: np.ndarray,
                  device: str) -> Dict[str, Any]:
    """Reload a saved adapter through the plug-ins' loader and compare its descriptors of the probe rows with the
    descriptors the trained model gave when the checkpoint was written."""
    from lc2rerun.retrieval import backbone as BB
    _, m = BB.load_backbone(model_id, device, ckpt)
    got, _ = BB.forward(processor, m, pils, len(pils), batch=FWD_BATCH, device=device)
    del m
    cos = np.sum(_l2(got) * _l2(want), axis=1)
    rep = dict(n=int(len(pils)), min_cos=float(cos.min()), max_abs=float(np.abs(got - want).max()))
    if rep['min_cos'] < 0.9999:
        raise RuntimeError(f'{ckpt}: reloaded adapter differs from the trained one ({rep})')
    return rep


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Output directory
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def _check_out_root(cfg: A.RunConfig, out_root: Path) -> None:
    lc2 = Path(cfg.roots.lc2pp)
    banned = [lc2 / 'checkpoints', lc2 / 'results', Path(cfg.roots.pilot), Path(cfg.roots.manuscript),
              Path(cfg.roots.experiments)]
    o = Path(os.path.realpath(out_root))
    for b in banned:
        if o == Path(os.path.realpath(b)) or o.is_relative_to(Path(os.path.realpath(b))):
            raise A.ConfigError(f'adapters are never written under {b} (out_root {out_root})')


def _read_log(d: Path) -> Optional[Dict[str, Any]]:
    p = d / LOG_NAME
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except ValueError as e:
        raise A.ProvenanceError(f'{p} unreadable: {e}') from None


def _jsonable(x: Any) -> Any:
    return json.loads(json.dumps(x, default=str))


def _reuse(final: Path, plan: TrainPlan, rh: str, cfg: A.RunConfig, ds: str) -> Path:
    log = _read_log(final)
    if not log or log.get('status') != 'done':
        raise A.ProvenanceError(f'{final} exists without a complete {LOG_NAME}; remove it to retrain')
    if log.get('recipe_hash') != rh or A.stable_hash(log.get('recipe'), 12) != rh:
        raise A.ProvenanceError(f'{final}: recorded recipe does not hash to {rh}')
    have, want = log.get('inputs') or {}, _jsonable(plan.identity())
    diff = sorted(k for k in set(have) | set(want) if have.get(k) != want.get(k))
    if diff:
        raise A.ProvenanceError(f'{final} was trained on other inputs ({diff}: recorded '
                                f'{ {k: have.get(k) for k in diff[:3]} }, now { {k: want.get(k) for k in diff[:3]} }); '
                                'remove the directory to retrain, or bump RECIPE_VERSION if the code changed on purpose')
    ck = final / plan.ckpt_dir
    if not (ck / 'adapter_config.json').exists():
        raise A.ProvenanceError(f'{ck} missing in a complete adapter directory')
    _log(f'{ds}/{plan.train_seq}: adapter exists ({final.name}, best epoch {log.get("best_epoch")}); reused')
    return ck


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# train_lora
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def train_lora(cfg: A.RunConfig, ds: str, train_seq: str, out_root: Path) -> Path:
    """Train one adapter with the March recipe (cfg.lora) on adapter.train_rows(train_seq, 'lora'); write
    {out_root}/{ds}/{train_seq}/{recipe_hash}/{best|last}/ and train_log.json (history, split sizes, seed,
    module hashes). Never writes into ~/ws_xloc/lc2pp/checkpoints. Returns the checkpoint directory used."""
    out_root = Path(out_root)
    _check_out_root(cfg, out_root)
    rh = recipe_hash(cfg, ds)
    rec = recipe(cfg, ds)
    final = out_root / ds / train_seq / rh
    device = train_device(cfg)
    t_start = time.time()
    plan = training_plan(cfg, ds, train_seq)
    if final.exists():
        return _reuse(final, plan, rh, cfg, ds)
    return _train(cfg, ds, plan, rh, rec, final, device, t_start)


def _train(cfg: A.RunConfig, ds: str, plan: TrainPlan, rh: str, rec: Dict[str, Any], final: Path, device: str,
           t_start: float) -> Path:
    import torch
    import torch.nn.functional as F
    from lc2rerun import store as S
    from lc2rerun.datasets import get_adapter
    from lc2rerun.retrieval import backbone as BB
    lc = cfg.lora
    E = epochs_of(cfg, ds)
    tag = f'{ds}/{plan.train_seq}'
    model_id = model_id_of(cfg)
    stage = final.with_name(f'{rh}.partial-{socket.gethostname().split(".")[0]}-{os.getpid()}')
    stale = sorted(p.name for p in final.parent.glob(f'{rh}.partial-*') if p != stage) if final.parent.exists() else []
    if stale:
        _log(f'{tag}: stale partial directories left by interrupted runs: {stale}')
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    timing: Dict[str, float] = {}

    # ── inputs, through the evaluation's image code ──
    t0 = time.time()
    ad = get_adapter(ds, cfg)
    img = PL.ImageSource(TrainCamera(ad), cfg)
    probe_ref = (plan.train + plan.val)[0]
    if img.variant(probe_ref, 'rgb', 'db') != plan.cam_variant or \
            img.variant(probe_ref, 'depth', plan.depth_role) != plan.depth_variant:
        raise A.ProvenanceError(f'{tag}: image source variants differ from the plan')
    threads = max(1, min(8, os.cpu_count() or 1))
    cam_tr = _pils(img, plan.train, 'rgb', 'db', threads)
    dep_tr = _pils(img, plan.train, 'depth', plan.depth_role, threads)
    cam_va = _pils(img, plan.val, 'rgb', 'db', threads)
    dep_va = _pils(img, plan.val, 'depth', plan.depth_role, threads)
    timing['inputs_s'] = time.time() - t0
    _log(f'{tag}: {len(plan.train)} training rows ({plan.n_available} available), {len(plan.val)} validation rows; '
         f'{plan.split}; inputs {timing["inputs_s"]:.0f} s')

    # ── frozen teacher on the camera: features once (K:336-347, M:322-337) ──
    t0 = time.time()
    processor, teacher = BB.load_backbone(model_id, device)
    for p in teacher.parameters():
        p.requires_grad_(False)
    t_tr, _ = BB.forward(processor, teacher, cam_tr, len(cam_tr), batch=FWD_BATCH, device=device)
    t_va = BB.forward(processor, teacher, cam_va, len(cam_va), batch=FWD_BATCH, device=device)[0] if cam_va else None
    del teacher, cam_tr, cam_va
    if str(device).startswith('cuda'):
        torch.cuda.empty_cache()
    timing['teacher_s'] = time.time() - t0

    # ── student; training pixel values (K:324-327, M:309-314) ──
    t0 = time.time()
    student = _student(model_id, lc, device)
    n_trainable = sum(p.numel() for p in student.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in student.parameters())
    pv_tr = _pixel_values(processor, dep_tr)
    probe_tr = dep_tr[:PROBE_ROWS]
    # training path == evaluation path: the zero-initialised student on the training pixel values against
    # backbone.forward on the same PIL images
    k = min(INPUT_CHECK_ROWS, len(dep_tr))
    student.eval()
    with torch.inference_mode():
        a = _cls(student(pixel_values=pv_tr[:k].to(device))).float().cpu().numpy()
    b, _ = BB.forward(processor, student, dep_tr[:k], k, batch=FWD_BATCH, device=device)
    cos = np.sum(_l2(a) * _l2(b), axis=1)
    input_check = dict(n=int(k), min_cos=float(cos.min()), max_abs=float(np.abs(a - b).max()))
    if input_check['min_cos'] < 0.99999:
        raise RuntimeError(f'{tag}: training inputs differ from the evaluation path ({input_check})')
    del dep_tr
    timing['student_s'] = time.time() - t0

    # ── training (K:349-440, M:339-425) ──
    trainable = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=float(lc.lr), weight_decay=float(lc.wd))
    warm = int(lc.warmup)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: lr_factor(e, warm, E))
    gen = torch.Generator().manual_seed(int(lc.seed))
    tt_tr = torch.from_numpy(np.ascontiguousarray(t_tr, np.float32))
    N, B = len(plan.train), int(lc.batch)
    has_val = bool(plan.val)
    best, best_epoch, best_probe, last_probe = -np.inf, None, None, None
    history: List[Dict[str, Any]] = []
    t_train = time.time()
    for epoch in range(E):
        te = time.time()
        student.train()
        perm = torch.randperm(N, generator=gen)
        lr_used = float(opt.param_groups[0]['lr'])
        tot = dict(nce=0.0, dist=0.0, loss=0.0, grad=0.0, clipped=0, mass_band=0.0, mass_nonpos=0.0)
        n_b = n_skip = 0
        pairs = dict(anchors=0, pos=0, band=0, neg=0, neg_dt60=0, neg_dt60_near=0)
        for i in range(0, N, B):
            idx = perm[i:i + B]
            if len(idx) < MIN_BATCH:
                n_skip += 1
                continue
            ii = idx.numpy()
            Pm, Nm = pair_masks(plan.pos_train[ii], plan.t_train[ii], lc)
            for kk, vv in batch_pair_stats(plan.pos_train[ii], plan.t_train[ii], Pm, Nm, lc).items():
                pairs[kk] += vv
            s_cls = _cls(student(pixel_values=pv_tr[idx].to(device)))
            tgt = tt_tr[idx].to(device)
            P_t = torch.from_numpy(Pm).to(device)
            loss_nce = info_nce(s_cls, tgt, P_t, torch.from_numpy(Nm).to(device), float(lc.tau))
            s_n = F.normalize(s_cls, dim=1)
            t_n = F.normalize(tgt, dim=1)
            loss_dist = (1 - (s_n * t_n).sum(dim=1)).mean()
            loss = float(lc.lambda_nce) * loss_nce + float(lc.lambda_dist) * loss_dist
            opt.zero_grad()
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(student.parameters(), float(lc.clip)))
            opt.step()
            with torch.no_grad():     # Q26 evidence: share of the non-positive a->b softmax mass in the band
                lg = s_n.detach() @ t_n.T / float(lc.tau)
                e = torch.exp(lg - lg.max(dim=1, keepdim=True).values)
                tot['mass_band'] += float((e * torch.from_numpy(band_mask(plan.pos_train[ii], lc)).to(device)).sum())
                tot['mass_nonpos'] += float((e * (~P_t)).sum())
            tot['nce'] += loss_nce.item()
            tot['dist'] += loss_dist.item()
            tot['loss'] += loss.item()
            tot['grad'] += gn
            tot['clipped'] += int(gn > float(lc.clip))
            n_b += 1
        sched.step()
        h: Dict[str, Any] = dict(epoch=epoch + 1, lr=lr_used, lr_next=float(sched.get_last_lr()[0]),
                                 loss=tot['loss'] / max(n_b, 1), nce_loss=tot['nce'] / max(n_b, 1),
                                 dist_loss=tot['dist'] / max(n_b, 1), n_batches=n_b, n_skipped=n_skip,
                                 grad_norm=tot['grad'] / max(n_b, 1), clipped_frac=tot['clipped'] / max(n_b, 1))
        na = max(pairs['anchors'], 1)
        h.update(pos_per_anchor=pairs['pos'] / na, band_per_anchor=pairs['band'] / na,
                 neg_per_anchor=pairs['neg'] / na, neg_pairs=pairs['neg'],
                 neg_dt60_frac=pairs['neg_dt60'] / max(pairs['neg'], 1),
                 neg_dt60_near_frac=pairs['neg_dt60_near'] / max(pairs['neg'], 1),
                 band_mass_share=tot['mass_band'] / tot['mass_nonpos'] if tot['mass_nonpos'] > 0 else None)
        mark = ''
        if has_val:
            student.eval()
            s_va, _ = BB.forward(processor, student, dep_va, len(dep_va), batch=FWD_BATCH, device=device)
            res, dp = val_retrieval(s_va, t_va, plan.pos_val, float(lc.pos_m), float(lc.neg_m))
            res_c2l, _ = val_retrieval(t_va, s_va, plan.pos_val, float(lc.pos_m), float(lc.neg_m))
            h.update(val_r1_25m=res[SELECT_KEY], val_r1_5m=res['R@1_5.0m'], val_r5_25m=res['R@5_25.0m'], val_dp=dp,
                     val=res, val_c2l_r1_25m=res_c2l[SELECT_KEY], val_c2l_r1_5m=res_c2l['R@1_5.0m'])
            last_probe = s_va
            if res[SELECT_KEY] > best:                      # strict improvement (K:434, M:419)
                best, best_epoch, best_probe = res[SELECT_KEY], epoch + 1, s_va
                _save_adapter(student, stage / 'best')
                mark = ' *'
        h['seconds'] = time.time() - te
        history.append(h)
        v = (f' val R@1@25m {h["val_r1_25m"]:.1f} R@1@5m {h["val_r1_5m"]:.1f} (c2l {h["val_c2l_r1_25m"]:.1f})'
             if has_val else '')
        _log(f'{tag} E{epoch + 1:02d}/{E} loss {h["loss"]:.4f} (nce {h["nce_loss"]:.4f} dist {h["dist_loss"]:.4f}) '
             f'lr {lr_used:.1e}{v}{mark} {h["seconds"]:.0f} s')
    timing['train_s'] = time.time() - t_train
    student.eval()
    _save_adapter(student, stage / 'last')
    if last_probe is None:
        last_probe, _ = BB.forward(processor, student, probe_tr, len(probe_tr), batch=FWD_BATCH, device=device)

    # ── reload every checkpoint through the plug-ins' loader ──
    t0 = time.time()
    reload = {'last': _reload_check(model_id, stage / 'last', processor, dep_va if has_val else probe_tr,
                                    last_probe, device)}
    if has_val:
        reload['best'] = _reload_check(model_id, stage / 'best', processor, dep_va, best_probe, device)
    timing['reload_check_s'] = time.time() - t0
    del student, pv_tr
    if str(device).startswith('cuda'):
        torch.cuda.empty_cache()

    # ── train_log.json, then the atomic rename ──
    gpu = (torch.cuda.get_device_name(torch.device(device)) if str(device).startswith('cuda') and
           torch.cuda.is_available() else None)
    from lc2rerun import config as CF
    proc_cfg = _jsonable({k: v for k, v in processor.to_dict().items()
                          if k in ('image_mean', 'image_std', 'size', 'resample', 'rescale_factor', 'do_resize',
                                   'do_rescale', 'do_normalize', 'image_processor_type')})
    log = dict(
        status='done', api_version=A.API_VERSION, recipe_version=RECIPE_VERSION, ds=ds, train_seq=plan.train_seq,
        recipe_hash=rh, recipe=rec, ckpt_rule=plan.rule, ckpt_used=plan.ckpt_dir,
        returned=str(final / plan.ckpt_dir), best_epoch=best_epoch,
        best_val_r1_25m=None if best_epoch is None else float(best), epochs=E, seed=int(lc.seed),
        seeds=dict(torch_manual_seed=int(lc.seed), numpy=int(lc.seed), permutation_generator=int(lc.seed),
                   pair_cap=int(lc.seed)),
        inputs=plan.identity(),
        split=dict(rule=plan.split, n_available=plan.n_available, n_train=len(plan.train), n_val=len(plan.val),
                   max_pairs=lc.max_pairs, val_frac=lc.val_frac, inner_val=list(lc.inner_val),
                   train_rows=[r.idx for r in plan.train], val_rows=[r.idx for r in plan.val],
                   train_t=[float(plan.t_train.min()), float(plan.t_train.max())],
                   val_t=[float(plan.t_val.min()), float(plan.t_val.max())] if plan.val else None),
        eval_query_check=dict(lists=plan.eval_queries, clash=0),
        config=dict(run_id=cfg.run_id, protocol=cfg.protocol, config_hash=CF.config_hash(cfg),
                    files=CF.config_files(cfg), lora=dataclasses.asdict(lc), dataset=dataclasses.asdict(getattr(cfg, ds)),
                    depth=dataclasses.asdict(cfg.depth), resize=dict(cfg.retrieval.resize),
                    backbone=cfg.retrieval.backbone, device=device),
        model=dict(id=model_id, hf_snapshot=_hf_snapshot(model_id), trainable=int(n_trainable), total=int(n_total),
                   dtype='float32', amp=False,
                   tf32_matmul=bool(torch.backends.cuda.matmul.allow_tf32), tf32_cudnn=bool(torch.backends.cudnn.allow_tf32),
                   gpu=gpu, processor=type(processor).__name__, processor_config=proc_cfg),
        checks=dict(input_path=input_check, reload=reload),
        history=history, timing={k: round(v, 1) for k, v in timing.items()},
        module_hashes=S.module_hashes(S.package_root()), env=S.env_versions(),
        started=t_start, ended=time.time(), seconds=round(time.time() - t_start, 1))
    S.save_atomic(log, stage / LOG_NAME)
    if final.exists():
        raise A.ProvenanceError(f'{final} appeared while training (another run?); this run stays in {stage}')
    os.replace(stage, final)
    _log(f'{tag}: done in {log["seconds"]:.0f} s -> {final / plan.ckpt_dir}'
         + (f' (best epoch {best_epoch}, val R@1@25m {best:.1f})' if best_epoch else ''))
    return final / plan.ckpt_dir


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Summary of trained adapters (rr train-lora --summary; the Q26 A/B compares two configs)
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def summarize(cfg: A.RunConfig, out_root: Path, datasets: Optional[Sequence[str]] = None,
              train_seqs: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    """One row per adapter the config needs: recipe hash, state, best epoch and validation metrics."""
    rows = []
    for ds in datasets or cfg.datasets:
        rh = recipe_hash(cfg, ds)
        for seq in train_seqs or needed_train_seqs(cfg, ds):
            d = Path(out_root) / ds / seq / rh
            log = _read_log(d) if d.exists() else None
            row: Dict[str, Any] = dict(ds=ds, train_seq=seq, recipe_hash=rh, neg_rule=cfg.lora.neg_rule,
                                       ckpt=ckpt_rule(cfg, ds), state='missing' if log is None else log.get('status'))
            if log:
                hist = log.get('history') or []
                last = hist[-1] if hist else {}
                be = log.get('best_epoch')
                row.update(n_train=log['split']['n_train'], n_val=log['split']['n_val'], best_epoch=be,
                           best_val_r1_25m=log.get('best_val_r1_25m'),
                           best_val_r1_5m=hist[be - 1].get('val_r1_5m') if be else None,
                           last_val_r1_25m=last.get('val_r1_25m'), last_loss=last.get('loss'),
                           seconds=log.get('seconds'), path=log.get('returned'))
            rows.append(row)
    return rows


__all__ = ['train_lora', 'recipe', 'recipe_hash', 'training_plan', 'TrainPlan', 'needed_train_seqs', 'lora_settings',
           'pair_masks', 'batch_pair_stats', 'info_nce', 'lr_factor', 'val_retrieval', 'split_rows', 'cap_rows',
           'row_positions', 'train_depth_role', 'TrainCamera', 'eval_query_lists', 'summarize', 'ckpt_rule',
           'ckpt_dirname', 'epochs_of', 'train_device', 'RECIPE_VERSION', 'EVAL_ONLY_FIELDS', 'LOG_NAME']
