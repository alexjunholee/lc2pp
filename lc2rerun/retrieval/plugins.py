"""Retrieval plug-ins, retrieve() and the tops cache (spec section 10; contract api.retrieval_api).

Plug-ins (SettingCfg.plugin)
  cls        DINOv3 pooler_output on both modalities (frozen)                       ZS-CLS, ZS-CLS-retr
  vlad       DINOv3 tokens -> VLAD (vocabulary from DB-modality tokens of the DB rows, intra + L2), means after
             aggregation per VladCfg.mean ('train_seq' = VLADtm; 'none'; legacy 'transductive')   ZS-VLADtm, C2C
  lora       student = DINOv3 + the adapter of the evaluation sequence's training session on DEPTH, frozen teacher
             on the camera; readout cls (default) or vlad (Boreas Q19 via boreas.lora_readout)
  external   cached baseline descriptors (LC2-dagger, LIP-Loc) mapped onto the FrameTable through a declared,
             checked alignment; refused when the alignment cannot be proven (no N_min truncation)
  legacy_cached         features.pt of the old zero-shot / r80 runs (row-aligned), R1/R3 only
  legacy_tops           stored candidate lists (kitti_raw, pilot _meta tops), R1/R3 only
  legacy_boreas_dinov2  Boreas DINOv2 feature_cache + step-2 codebook + transductive means, R1 only

Images: rgb = adapter.load_rgb(ref, cam_variant(seq, 'retrieval')) (BGR -> RGB) squashed to 224 x 224 with
retrieval.resize['rgb']; depth = render.to_disparity_pil(render.get_depth(adapter, ref, depth_variant(seq, role)),
224 x 224, retrieval.resize['depth']); role 'query' for query rows and query-mean rows, 'db' for DB / vocabulary rows.

Caches (written once, provenance in a sibling .meta.json, a mismatch raises ProvenanceError):
  {work}/desc/{ds}/{seq}/{params_id}/{modality}_{role}_{variant_tag}_{frames_hash}.npy        CLS
  {work}/desc/{ds}/{seq}/{params_id}/v{vocab_hash}/{modality}_{role}_{variant_tag}_{frames_hash}.npy   raw VLAD
  {work}/desc/{ds}/{seq}/{params_id}/vocab_{modality}_{vocab_key}.npy                VLAD vocabulary (shipped)
  where seq is the frames' own sequence and params_id = stable_hash(plug-in parameters, adapter hash): the
  descriptor of a frame does not depend on which query sequence asks for it (Boreas map rows are described once
  for all four seasons); setting_id (below) keys the tops.
  {work}/tops/{ds}/{seq}/{setting_id}__{dir}__K{K_max}__{queries_hash}__{db_hash}.npz
setting_id = stable_hash(plug-in parameters, backbone / HF model, resize filters, image size, the adapter hash and
the cam/depth variant ids of every sequence the setting reads for this evaluation sequence). The tops name carries
the DB-list hash (which includes vivid.db_exclude_same_ts) in addition to the spec's fields.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from lc2rerun import api as A
from lc2rerun.retrieval import vlad as V

IMG_SIZE = (224, 224)
CHUNK = 256                     # frames per forward/encode chunk (bounds token memory)
DIRECTION_MODALITY: Dict[str, Tuple[str, str]] = {
    'c2l': ('rgb', 'depth'), 'l2c': ('depth', 'rgb'), 'c2c': ('rgb', 'rgb'), 'l2l': ('depth', 'depth')}
BACKBONE_MODELS = {'dinov3_vitb16': None}    # None -> cfg.roots.hf_model
LEGACY_PLUGINS = ('legacy_cached', 'legacy_tops', 'legacy_boreas_dinov2')


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Small helpers
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def _resample(name: str):
    from PIL import Image
    table = {'nearest': Image.NEAREST, 'bilinear': Image.BILINEAR, 'bicubic': Image.BICUBIC,
             'lanczos': Image.LANCZOS, 'box': Image.BOX, 'hamming': Image.HAMMING}
    if name not in table:
        raise A.ConfigError(f'unknown resize filter {name!r}; expected one of {sorted(table)}')
    return table[name]


def frames_hash(frames: Sequence[A.FrameRef]) -> str:
    return A.stable_hash([f.id() for f in frames], 10)


def _l2(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def _sha_dir(d: Path) -> str:
    """Content hash of a PEFT adapter directory (config + weights)."""
    h = hashlib.sha256()
    for name in ('adapter_config.json', 'adapter_model.safetensors', 'adapter_model.bin'):
        p = Path(d) / name
        if p.exists():
            h.update(name.encode())
            with open(p, 'rb') as f:
                for chunk in iter(lambda: f.read(1 << 22), b''):
                    h.update(chunk)
    return h.hexdigest()[:16]


def _write_once_npy(arr: np.ndarray, path: Path, meta: Mapping[str, Any]) -> None:
    from lc2rerun.store import save_atomic
    if path.exists():
        raise A.ProvenanceError(f'{path} exists; descriptor caches are written once')
    save_atomic(np.ascontiguousarray(arr), path)
    save_atomic(dict(meta), path.with_name(path.stem + '.meta.json'))


def _check_meta(path: Path, want: Mapping[str, Any]) -> None:
    mp = path.with_name(path.stem + '.meta.json')
    if not mp.exists():
        raise A.ProvenanceError(f'{path} has no .meta.json; refusing to use it')
    have = json.loads(mp.read_text())
    bad = {k: (have.get(k), v) for k, v in want.items() if have.get(k) != v}
    if bad:
        raise A.ProvenanceError(f'{path}: cache provenance differs: {bad}')


def device_of(cfg: A.RunConfig) -> str:
    from lc2rerun.retrieval.backbone import resolve_device
    return resolve_device(cfg.compute.device)


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# retrieve()
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def retrieve(q_desc: np.ndarray, db_desc: np.ndarray, K_max: int,
             exclude: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Cosine similarity, np.argsort(-sim, axis=1)[:, :K_max] (default sort kind, as legacy). exclude[i] = DB
    position to mask for query i (-1 none; vivid.db_exclude_same_ts). Returns (idx int32, sim float32)."""
    q = np.asarray(q_desc, np.float32)
    d = np.asarray(db_desc, np.float32)
    if q.ndim != 2 or d.ndim != 2 or q.shape[1] != d.shape[1]:
        raise ValueError(f'descriptor shapes differ: {q.shape} vs {d.shape}')
    n_valid = d.shape[0] - (1 if exclude is not None and np.any(np.asarray(exclude) >= 0) else 0)
    if K_max > n_valid:
        raise ValueError(f'K_max = {K_max} exceeds the {n_valid} retrievable DB rows')
    sim = q @ d.T
    if exclude is not None:
        ex = np.asarray(exclude, np.int64).reshape(-1)
        if len(ex) != len(q):
            raise ValueError('exclude needs one entry per query')
        rows = np.nonzero(ex >= 0)[0]
        sim[rows, ex[rows]] = -np.inf
    idx = np.argsort(-sim, axis=1)[:, :K_max]
    return idx.astype(np.int32), np.take_along_axis(sim, idx, axis=1).astype(np.float32)


def same_ts_exclusion(queries: Sequence[A.FrameRef], db: Sequence[A.FrameRef]) -> np.ndarray:
    pos = {r: j for j, r in enumerate(db)}
    return np.array([pos.get(q, -1) for q in queries], np.int64)


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Image sources
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

# 224 x 224 input cache (2026-10-17): the exact RGB PIL images handed to the processor, saved losslessly as PNG under
# {work}/inputs224/{ds}/{key}/{seq}/{idx:06d}.png, so that a Colab run can read them instead of the full-resolution
# images and depth (the upload link is slow). key binds the variant id, modality, resize filter, size and the
# frame-table rule. LC2RERUN_INPUT_CACHE: off (default) | write | read (a miss is an error) | readwrite.
INPUT_CACHE_ENV = 'LC2RERUN_INPUT_CACHE'
INPUT_CACHE_MODES = ('off', 'write', 'read', 'readwrite')


class ImageSource:
    """224 x 224 PIL inputs of one adapter under one RunConfig."""

    def __init__(self, adapter: A.DatasetAdapter, cfg: A.RunConfig):
        self.adapter, self.cfg = adapter, cfg
        self.work = Path(cfg.roots.work)
        self.rs_rgb = _resample(cfg.retrieval.resize.get('rgb', 'bicubic'))
        self.rs_depth = cfg.retrieval.resize.get('depth', 'bilinear')
        _resample(self.rs_depth)
        self.cache_mode = os.environ.get(INPUT_CACHE_ENV, 'off')
        if self.cache_mode not in INPUT_CACHE_MODES:
            raise A.ConfigError(f'{INPUT_CACHE_ENV}={self.cache_mode!r}; expected one of {INPUT_CACHE_MODES}')
        self._ft_hash: Dict[str, str] = {}

    def variant(self, ref: A.FrameRef, modality: str, role: str) -> str:
        if modality == 'rgb':
            return self.adapter.cam_variant(ref.seq, 'retrieval').id()
        return self.adapter.depth_variant(ref.seq, role).id()

    def cache_key(self, ref: A.FrameRef, modality: str, vid: str) -> Tuple[str, Dict[str, Any]]:
        if ref.seq not in self._ft_hash:
            self._ft_hash[ref.seq] = A.stable_hash(dict(self.adapter.frame_table(ref.seq).rule), 12)
        rs = self.cfg.retrieval.resize.get('rgb', 'bicubic') if modality == 'rgb' else self.rs_depth
        meta = dict(ds=ref.ds, variant=vid, modality=modality, resize=rs, size=list(IMG_SIZE),
                    frame_rule=self._ft_hash[ref.seq])
        return A.stable_hash(meta, 16), meta

    def cache_path(self, ref: A.FrameRef, modality: str, vid: str) -> Path:
        key, _ = self.cache_key(ref, modality, vid)
        return self.work / 'inputs224' / ref.ds / key / ref.seq / f'{ref.idx:06d}.png'

    def write_cache(self, ref: A.FrameRef, modality: str, vid: str, img) -> Path:
        key, meta = self.cache_key(ref, modality, vid)
        cp = self.work / 'inputs224' / ref.ds / key / ref.seq / f'{ref.idx:06d}.png'
        cp.parent.mkdir(parents=True, exist_ok=True)
        mp = cp.parent.parent / 'input_meta.json'
        if not mp.exists():
            tmpm = mp.with_name(f'{mp.name}.{os.getpid()}.{threading.get_ident()}.tmp')
            tmpm.write_text(json.dumps(meta, indent=1))
            os.replace(tmpm, mp)
        tmp = cp.with_name(f'{cp.name}.{os.getpid()}.{threading.get_ident()}.tmp')
        img.save(tmp, format='PNG')
        os.replace(tmp, cp)
        return cp

    def pil(self, ref: A.FrameRef, modality: str, role: str):
        from PIL import Image
        if self.cache_mode != 'off':
            vid = self.variant(ref, modality, role)
            cp = self.cache_path(ref, modality, vid)
            if self.cache_mode in ('read', 'readwrite') and cp.exists():
                with Image.open(cp) as im:
                    return im.convert('RGB')          # a loaded copy with the saved pixels
            if self.cache_mode == 'read':
                raise OSError(f'{ref.id()} {modality}: no cached 224 input {cp} ({INPUT_CACHE_ENV}=read)')
            img = self._compute(ref, modality, role)
            if self.cache_mode in ('write', 'readwrite'):
                self.write_cache(ref, modality, vid, img)
            return img
        return self._compute(ref, modality, role)

    def _compute(self, ref: A.FrameRef, modality: str, role: str):
        from PIL import Image
        if modality == 'rgb':
            bgr = self.adapter.load_rgb(ref, self.adapter.cam_variant(ref.seq, 'retrieval'))
            if bgr is None:
                raise OSError(f'cannot read the camera image of {ref.id()}')
            bgr = np.asarray(bgr)
            rgb = np.repeat(bgr[..., None], 3, axis=2) if bgr.ndim == 2 else bgr[..., ::-1]
            return Image.fromarray(np.ascontiguousarray(rgb)).resize(IMG_SIZE, self.rs_rgb)
        from lc2rerun import render
        depth = render.get_depth(self.adapter, ref, self.adapter.depth_variant(ref.seq, role), self.work)
        return render.to_disparity_pil(depth, IMG_SIZE, resample=self.rs_depth)

    def pils(self, frames: Sequence[A.FrameRef], modality: str, role: str) -> Iterable[Any]:
        for r in frames:
            yield self.pil(r, modality, role)


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Adapter (LoRA) lookup
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def lora_train_seq(cfg: A.RunConfig, ds: str, eval_seq: str) -> str:
    """The training session whose adapter describes eval_seq: KITTI the sequence itself (first-80 % block),
    VIVID the campus / city training session, Boreas the map drive (or boreas.other_drive)."""
    if ds == 'kitti360':
        return eval_seq
    if ds == 'vivid':
        env = 'campus' if eval_seq.startswith('campus') else 'city'
        return cfg.vivid.train_seq[env]
    if ds == 'boreas':
        return cfg.boreas.other_drive if cfg.boreas.lora_train == 'other_drive' else cfg.boreas.map
    raise A.ConfigError(f'unknown dataset {ds!r}')


def _ckpt_name(cfg: A.RunConfig, ds: str) -> str:
    c = cfg.lora.ckpt.get(ds, 'last')
    return 'last' if c == 'last' else 'best'


def adapter_dir(cfg: A.RunConfig, ds: str, eval_seq: str, setting: Optional[A.SettingCfg] = None) -> Path:
    """{work}/adapters/{ds}/{train_seq}/{recipe_hash}/{best|last}/ written by retrieval/lora_train.py. The
    recipe hash comes from lora_train.recipe_hash(cfg, ds) when that module provides it; otherwise exactly one
    recipe directory with the checkpoint must exist. Legacy profiles may name adapters explicitly in
    setting.external['adapter_dirs'] ({eval or train seq: path}); protocol new refuses that."""
    train_seq = lora_train_seq(cfg, ds, eval_seq)
    ext = (setting.external or {}) if setting is not None else {}
    if ext.get('adapter_dirs'):
        if not cfg.is_legacy:
            raise A.ConfigError('external adapter_dirs (old checkpoints) are legal only under protocol old:*')
        dirs = ext['adapter_dirs']
        p = dirs.get(eval_seq) or dirs.get(train_seq)
        if p is None:
            raise A.ConfigError(f'no adapter_dirs entry for {eval_seq} / {train_seq}')
        return Path(p)
    ckpt = _ckpt_name(cfg, ds)
    base = Path(cfg.roots.work) / 'adapters' / ds / train_seq
    try:
        from lc2rerun.retrieval import lora_train
        rh = getattr(lora_train, 'recipe_hash', None)
    except Exception:  # lora_train absent or broken: fall back to the directory scan
        rh = None
    if rh is not None:
        d = base / str(rh(cfg, ds)) / ckpt
        if (d / 'adapter_config.json').exists():
            return d
        pretrained = base / 'pretrained'
        if (pretrained / 'adapter_config.json').exists():
            return pretrained
        raise A.ConfigError(
            f'adapter {d} (or {pretrained}) not found; train via '
            f'`python -m lc2rerun.cli train-lora --dataset {ds} --train-seq {train_seq}` '
            f'or download pretrained weights with `bash scripts/download_lora_weights.sh`'
        )
    found = sorted(p.parent for p in base.glob(f'*/{ckpt}/adapter_config.json'))
    if len(found) != 1:
        raise A.ConfigError(f'need exactly one trained adapter under {base}/*/{ckpt}, found {len(found)}: '
                            f'{[str(f) for f in found][:4]}')
    return found[0]


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# DINOv3 plug-ins (cls / vlad / lora)
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

class DinoPlugin:
    """CLS / VLAD readout of DINOv3, optionally with the LoRA student on the depth branch."""

    def __init__(self, setting: A.SettingCfg, cfg: A.RunConfig, ds: str, readout: str, lora: bool):
        if readout not in ('cls', 'vlad'):
            raise A.ConfigError(f'{setting.name}: readout must be cls|vlad, got {readout!r}')
        if cfg.retrieval.backbone not in BACKBONE_MODELS:
            raise A.ConfigError(f'backbone {cfg.retrieval.backbone!r}: only dinov3_vitb16 runs through the plug-ins '
                                '(DINOv2 Boreas features are read by legacy_boreas_dinov2)')
        self.setting, self.cfg, self.ds, self.readout, self.lora = setting, cfg, ds, readout, lora
        self.name = setting.name
        self.vcfg = setting.vlad
        self.model_id = BACKBONE_MODELS[cfg.retrieval.backbone] or cfg.roots.hf_model
        self.setting_id = A.stable_hash(self._params())   # provisional; bind() adds adapter and variant ids
        self._ctx: Optional[A.RetrievalContext] = None
        self._img: Optional[ImageSource] = None
        self._models: Dict[Optional[str], Tuple[Any, Any]] = {}
        self._adapter_path: Optional[Path] = None
        self.adapter_hash: Optional[str] = None
        self.centers: Optional[np.ndarray] = None
        self.vocab_hash: Optional[str] = None
        self.means: Dict[str, Optional[np.ndarray]] = {}
        self.bound: Dict[str, Any] = {}
        self.params_id: Optional[str] = None

    # ── identity ──
    def _params(self) -> Dict[str, Any]:
        return dict(plugin=self.setting.plugin, readout=self.readout, lora=self.lora,
                    vlad=dataclasses.asdict(self.vcfg) if self.readout == 'vlad' else None,
                    backbone=self.cfg.retrieval.backbone, model=self.model_id, resize=dict(self.cfg.retrieval.resize),
                    img=list(IMG_SIZE), labels=list(self.setting.labels),
                    lora_recipe=dataclasses.asdict(self.cfg.lora) if self.lora else None, ds=self.ds)

    def bind(self, adapter: A.DatasetAdapter, seq: str, related: Mapping[str, Sequence[str]]) -> str:
        """Fix setting_id for one evaluation sequence: adds the adapter hash and the variant ids of every
        sequence the setting reads (related: {'rgb': seqs, 'depth': seqs})."""
        img = ImageSource(adapter, self.cfg)
        variants = {'rgb': {s: adapter.cam_variant(s, 'retrieval').id() for s in sorted(set(related.get('rgb', ())))},
                    'depth': {s: {r: adapter.depth_variant(s, r).id() for r in ('query', 'db')}
                              for s in sorted(set(related.get('depth', ())))}}
        if self.lora:
            self._adapter_path = adapter_dir(self.cfg, self.ds, seq, self.setting)
            self.adapter_hash = _sha_dir(self._adapter_path)
        self.setting_id = A.stable_hash(dict(self._params(), adapter=self.adapter_hash, variants=variants))
        # descriptor caches depend only on the parameters, the adapter and each frame's own variant, so map-drive
        # or DB descriptors are shared by every query sequence that reads them
        self.params_id = A.stable_hash(dict(self._params(), adapter=self.adapter_hash))
        self._img = img
        self.bound = dict(seq=seq, variants=variants, adapter=str(self._adapter_path) if self._adapter_path else None,
                          adapter_hash=self.adapter_hash)
        return self.setting_id

    # ── models ──
    def _model(self, modality: str) -> Tuple[Any, Any]:
        from lc2rerun.retrieval.backbone import load_backbone
        key = str(self._adapter_path) if (self.lora and modality == 'depth') else None
        if key not in self._models:
            self._models[key] = load_backbone(self.model_id, device_of(self.cfg),
                                              Path(key) if key is not None else None)
        return self._models[key]

    def _forward(self, frames: Sequence[A.FrameRef], modality: str, role: str, want_tokens: bool):
        from lc2rerun.retrieval.backbone import forward
        proc, model = self._model(modality)
        return forward(proc, model, self._img.pils(frames, modality, role), len(frames), device=device_of(self.cfg),
                       want_tokens=want_tokens, token_dtype=self.vcfg.token_dtype, tokens=self.vcfg.tokens)

    # ── caches ──
    def _desc_dir(self, seq: str) -> Path:
        if self.params_id is None:
            raise RuntimeError(f'{self.name}: bind()/fit() must run before descriptors are computed')
        d = Path(self.cfg.roots.work) / 'desc' / self.ds / seq / self.params_id
        return d / f'v{self.vocab_hash}' if self.readout == 'vlad' else d

    def _meta(self, frames: Sequence[A.FrameRef], modality: str, role: str) -> Dict[str, Any]:
        var = self._img.variant(frames[0], modality, role)
        return dict(params_id=self.params_id, setting=self.name, modality=modality, role=role, n=len(frames),
                    frames_hash=frames_hash(frames), variant=var, adapter_hash=self.adapter_hash
                    if (self.lora and modality == 'depth') else None, vocab_hash=self.vocab_hash
                    if self.readout == 'vlad' else None)

    def _raw_seq(self, frames: Sequence[A.FrameRef], modality: str, role: str) -> np.ndarray:
        """Raw (pre-normalisation, pre-mean) descriptors of frames of ONE sequence, through the cache."""
        meta = self._meta(frames, modality, role)
        vtag = A.stable_hash(meta['variant'], 8)
        path = self._desc_dir(frames[0].seq) / f'{modality}_{role}_{vtag}_{meta["frames_hash"]}.npy'
        if path.exists():
            # the setting name is informational: settings with one params_id (Boreas C2C and ZS-VLADtm l2c read the
            # same map RGB rows) share these descriptors; gpu1 2026-10-17 stopped C2C on the name alone
            _check_meta(path, {k: v for k, v in meta.items() if k != 'setting'})
            return np.load(path, allow_pickle=False)
        out = []
        for s in range(0, len(frames), CHUNK):
            part = frames[s:s + CHUNK]
            if self.readout == 'cls':
                cls, _ = self._forward(part, modality, role, want_tokens=False)
                out.append(cls)
            else:
                _, tok = self._forward(part, modality, role, want_tokens=True)
                out.append(V.encode(tok, self.centers, self.vcfg.intra_norm))
        arr = np.concatenate(out).astype(np.float32)
        _write_once_npy(arr, path, dict(meta, created=time.time(), ids=[f.id() for f in frames]))
        return arr

    def _raw(self, frames: Sequence[A.FrameRef], modality: str, role: str) -> np.ndarray:
        if not frames:
            raise ValueError('no frames to describe')
        order: Dict[str, List[int]] = {}
        for i, f in enumerate(frames):
            order.setdefault(f.seq, []).append(i)
        dim = None
        parts = {}
        for seq, pos in order.items():
            parts[seq] = self._raw_seq([frames[i] for i in pos], modality, role)
            dim = parts[seq].shape[1]
        out = np.empty((len(frames), dim), np.float32)
        for seq, pos in order.items():
            out[pos] = parts[seq]
        return out

    # ── protocol ──
    def related(self, ctx: A.RetrievalContext) -> Dict[str, set]:
        """Sequences whose rgb / depth inputs this setting reads for ctx (they enter setting_id)."""
        qm, dm = DIRECTION_MODALITY[ctx.direction]
        rel: Dict[str, set] = {'rgb': set(), 'depth': set()}
        rel[qm] |= {r.seq for r in ctx.query}
        rel[dm] |= {r.seq for r in ctx.db}
        if self.readout == 'vlad':
            rel[dm] |= {r.seq for r in (ctx.train.get('vocab') or ctx.db)}
            if self.vcfg.mean == 'train_seq':
                rel[qm] |= {r.seq for r in ctx.train.get('query_mean', [])}
        return rel

    def fit(self, ctx: A.RetrievalContext) -> None:
        self._ctx = ctx
        qm, dm = DIRECTION_MODALITY[ctx.direction]
        self.bind(ctx.adapter, ctx.seq, self.related(ctx))
        if self.readout == 'vlad':
            self._fit_vlad(ctx, qm, dm)

    def _fit_vlad(self, ctx: A.RetrievalContext, qm: str, dm: str) -> None:
        vocab_rows = list(ctx.train.get('vocab') or ctx.db)
        vdir = Path(self.cfg.roots.work) / 'desc' / self.ds / vocab_rows[0].seq / self.params_id
        vvar = sorted({self._img.variant(r, dm, 'db') for r in vocab_rows})
        vkey = A.stable_hash(dict(rows=frames_hash(vocab_rows), modality=dm, variants=vvar,
                                  vlad=dataclasses.asdict(self.vcfg)), 12)
        vpath = vdir / f'vocab_{dm}_{vkey}.npy'
        if vpath.exists():
            _check_meta(vpath, dict(vocab_key=vkey, params_id=self.params_id))
            self.centers = np.load(vpath, allow_pickle=False)
        else:
            T = None

            def gen():
                nonlocal T
                for s in range(0, len(vocab_rows), CHUNK):
                    _, tok = self._forward(vocab_rows[s:s + CHUNK], dm, 'db', want_tokens=True)
                    T = tok.shape[1]
                    yield s, tok

            # the sample index needs the token count per frame; it is fixed by the token rule
            n_tok = 200 if self.vcfg.tokens == 'with_registers' else 196
            self.centers = V.fit_vocab_streaming(len(vocab_rows), n_tok, gen(), self.vcfg)
            if T is not None and T != n_tok:
                raise RuntimeError(f'backbone gave {T} tokens per frame, expected {n_tok}')
            _write_once_npy(self.centers, vpath, dict(vocab_key=vkey, params_id=self.params_id, modality=dm,
                                                       n_rows=len(vocab_rows), variants=vvar, created=time.time()))
        self.vocab_hash = A.stable_hash(self.centers, 12)
        db_rows = list(ctx.train.get('db_mean') or ctx.db)
        self.means = {'db': V.mean_of(self._raw(db_rows, dm, 'db'))}
        if self.vcfg.mean == 'train_seq':
            rows = list(ctx.train.get('query_mean') or [])
            if not rows:
                raise A.ConfigError(f'{self.name}: VLAD mean train_seq needs query_mean rows (adapter.train_rows)')
            self.means['query'] = V.mean_of(self._raw(rows, qm, 'query'))
        elif self.vcfg.mean == 'transductive':
            if not self.cfg.is_legacy:
                raise A.ConfigError('VLAD mean transductive is legal only under protocol old:*')
            self.means['query'] = V.mean_of(self._raw(list(ctx.query), qm, 'query'))
        elif self.vcfg.mean == 'none':
            self.means['query'] = None
        else:
            raise A.ConfigError(f'unknown VLAD mean {self.vcfg.mean!r}')

    def describe(self, frames: Sequence[A.FrameRef], modality: str, role: str) -> np.ndarray:
        if self._ctx is None:
            raise RuntimeError(f'{self.name}: fit(ctx) must run before describe()')
        raw = self._raw(list(frames), modality, role)
        if self.readout == 'cls':
            return _l2(raw)
        if role not in self.means:
            raise ValueError(f'no {role} mean fitted')
        return V.centre(raw, self.means[role])


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# External baselines and legacy plug-ins
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def _load_array(path: str, key: Optional[str]) -> np.ndarray:
    p = Path(path)
    if p.suffix == '.npy':
        return np.load(p, allow_pickle=False).astype(np.float32)
    import torch
    d = torch.load(str(p), map_location='cpu', weights_only=False)
    if key is not None:
        d = d[key]
    return (d.float().numpy() if hasattr(d, 'float') else np.asarray(d)).astype(np.float32)


class _RowMapped:
    """Plug-in over precomputed per-row descriptors with an explicit row alignment.

    external = {files: {seq: {rgb: path, depth: path}}, keys: {rgb: key, depth: key}, align: rule,
                n_full: {seq: rows of the source list}, train_seqs: [...]}
    align 'row_index'     source row i = FrameTable row i; requires equal counts
          'stride:<s>'    source row = Frame.extra['timelist_index'] if present else idx * s; requires
                          n_rows == n_full[seq] (the full timelist the cache was built on)
    Anything else, or a count mismatch, raises ConfigError (no truncation to N_min)."""

    def __init__(self, setting: A.SettingCfg, cfg: A.RunConfig, ds: str):
        self.setting, self.cfg, self.ds, self.name = setting, cfg, ds, setting.name
        self.ext = dict(setting.external or {})
        if 'files' not in self.ext:
            raise A.ConfigError(f'{setting.name}: external plug-in needs external.files')
        self.setting_id = A.stable_hash(dict(plugin=setting.plugin, external=self.ext, ds=ds))
        self._ctx: Optional[A.RetrievalContext] = None
        self._cache: Dict[Tuple[str, str], np.ndarray] = {}

    def fit(self, ctx: A.RetrievalContext) -> None:
        self._ctx = ctx
        train = set(self.ext.get('train_seqs', []))
        if ctx.seq in train and not self.cfg.is_legacy:
            raise A.ConfigError(f'{self.name}: {ctx.seq} is a training sequence of this baseline')

    def _rows_for(self, seq: str, modality: str) -> np.ndarray:
        key = (seq, modality)
        if key not in self._cache:
            spec = self.ext['files'].get(seq)
            if spec is None or modality not in spec:
                raise A.ConfigError(f'{self.name}: no {modality} descriptors for {seq}')
            self._cache[key] = _load_array(spec[modality], (self.ext.get('keys') or {}).get(modality))
        return self._cache[key]

    def _row_index(self, refs: Sequence[A.FrameRef], n_rows: int, seq: str) -> np.ndarray:
        align = str(self.ext.get('align', ''))
        table = self._ctx.adapter.frame_table(seq)
        if align == 'row_index':
            if n_rows != len(table):
                raise A.ConfigError(f'{self.name} {seq}: {n_rows} descriptor rows vs {len(table)} frame rows; '
                                    'alignment not proven (refusing the N_min truncation)')
            return np.array([r.idx for r in refs])
        if align.startswith('stride:'):
            s = int(align.split(':', 1)[1])
            n_full = (self.ext.get('n_full') or {}).get(seq)
            if n_full is None or n_rows != int(n_full):
                raise A.ConfigError(f'{self.name} {seq}: {n_rows} rows, declared full list {n_full}; not aligned')
            out = []
            for r in refs:
                f = table.frames[r.idx]
                out.append(int(f.extra.get('timelist_index', r.idx * s)))
            if max(out) >= n_rows:
                raise A.ConfigError(f'{self.name} {seq}: row {max(out)} beyond {n_rows}')
            return np.array(out)
        raise A.ConfigError(f'{self.name}: unknown or missing external.align {align!r}')

    def describe(self, frames: Sequence[A.FrameRef], modality: str, role: str) -> np.ndarray:
        if self._ctx is None:
            raise RuntimeError('fit(ctx) first')
        if not frames:
            raise ValueError('no frames to describe')
        parts: Dict[str, List[int]] = {}
        for i, f in enumerate(frames):
            parts.setdefault(f.seq, []).append(i)
        res = None
        for seq, pos in parts.items():
            src = self._rows_for(seq, modality)
            rows = self._row_index([frames[i] for i in pos], len(src), seq)
            if res is None:
                res = np.empty((len(frames), src.shape[1]), np.float32)
            res[pos] = src[rows]
        return _l2(res)


class ExternalPlugin(_RowMapped):
    pass


class LegacyCachedPlugin(_RowMapped):
    """features.pt of the old runs: external = {files: {seq: {rgb: features.pt, depth: features.pt}},
    keys: {rgb: cam_feats, depth: lid_feats | lidar_feats}, align: row_index}. Legacy profiles only."""

    def __init__(self, setting, cfg, ds):
        if not cfg.is_legacy:
            raise A.ConfigError('legacy_cached is legal only under protocol old:*')
        super().__init__(setting, cfg, ds)


class LegacyTopsPlugin:
    """Stored candidate lists. external = {kind: kitti_raw, files: {seq: {direction: path}}}: per-query candidate
    frame numbers -> DB positions through Frame.extra['frame'] (or the image stem); the stored query order must
    equal the run's query list. Legacy profiles only. (Pilot candidate lists are imported by tools/import_pilot.)"""

    def __init__(self, setting: A.SettingCfg, cfg: A.RunConfig, ds: str):
        if not cfg.is_legacy:
            raise A.ConfigError('legacy_tops is legal only under protocol old:*')
        self.setting, self.cfg, self.ds, self.name = setting, cfg, ds, setting.name
        self.ext = dict(setting.external or {})
        self.setting_id = A.stable_hash(dict(plugin='legacy_tops', external=self.ext, ds=ds))
        self._ctx = None

    def fit(self, ctx: A.RetrievalContext) -> None:
        self._ctx = ctx

    def describe(self, frames, modality, role):
        raise NotImplementedError('legacy_tops stores candidate lists, not descriptors; use tops()')

    @staticmethod
    def _frame_no(f: A.Frame) -> int:
        if 'frame' in f.extra:
            return int(f.extra['frame'])
        if f.cam_path:
            return int(Path(f.cam_path).stem)
        raise A.ConfigError(f'row {f.idx} has no frame number')

    def tops(self, ctx: A.RetrievalContext, K_max: int) -> Tuple[np.ndarray, np.ndarray]:
        from lc2rerun.evaluate import legacy as L
        path = (self.ext.get('files') or {}).get(ctx.seq, {}).get(ctx.direction)
        if path is None:
            raise A.ConfigError(f'{self.name}: no stored candidates for {ctx.seq} {ctx.direction}')
        if self.ext.get('kind', 'kitti_raw') != 'kitti_raw':
            raise A.ConfigError(f'{self.name}: legacy_tops reads kitti_raw candidate lists only')
        rows = L.read_artifact('kitti_raw', Path(path))
        table = ctx.adapter.frame_table(ctx.seq)
        by_no = {self._frame_no(f): f.idx for f in table.frames}
        db_pos = {r.idx: j for j, r in enumerate(ctx.db)}
        q_nos = [self._frame_no(table.frames[r.idx]) for r in ctx.query]
        by_q = {int(r['query']): r for r in rows}
        miss = [q for q in q_nos if q not in by_q]
        if miss:          # a subset of the stored queries is fine (old:pilot_kitti draws 100 of 0000's 422)
            raise A.ConfigError(f'{self.name}: {len(miss)} run queries have no stored candidates, e.g. {miss[:3]}')
        rows = [by_q[q] for q in q_nos]
        idx = np.full((len(rows), K_max), -1, np.int32)
        for i, r in enumerate(rows):
            if len(r['cands']) < K_max:
                raise A.ConfigError(f'{self.name}: {len(r["cands"])} stored candidates < K_max {K_max}')
            for j, c in enumerate(r['cands'][:K_max]):
                idx[i, j] = db_pos[by_no[int(c['db'])]]
        return idx, np.full(idx.shape, np.nan, np.float32)


class LegacyBoreasPlugin:
    """Boreas zero-shot as run (boreas_retrieval_debug.py H2 / boreas_pipeline_meansub.py): DINOv2 B/14 tokens of
    feature_cache/{name}.pt, the step-2 codebook (ablation_step2_c2l_sub25.pt['centers']), torch.cdist VLAD with
    intra-normalisation (vlad.intra_norm False = the LoRA script), per-modality means over the FULL cached query
    and DB sets (transductive, +1e-8), cosine top-K. Cache rows map onto the FrameTable only through equal raw
    microsecond stamps (Frame.extra['ts_cam_us'] for camera caches, ['ts_lidar_us'] for LiDAR caches); a row
    without its stamp in the cache is refused. external = {cache_dir, centers, query_cache: {seq: season prefix,
    e.g. winter}, db_cache: {c2l: db_depth, l2c: db_camera}}. Legacy only (R1)."""

    def __init__(self, setting: A.SettingCfg, cfg: A.RunConfig, ds: str):
        if not cfg.is_legacy:
            raise A.ConfigError('legacy_boreas_dinov2 is legal only under protocol old:*')
        self.setting, self.cfg, self.ds, self.name = setting, cfg, ds, setting.name
        self.ext = dict(setting.external or {})
        self.setting_id = A.stable_hash(dict(plugin='legacy_boreas_dinov2', external=self.ext))
        self._ctx = None

    def fit(self, ctx):
        self._ctx = ctx

    def describe(self, frames, modality, role):
        raise NotImplementedError('legacy_boreas_dinov2 reproduces the cached lists; use tops()')

    @staticmethod
    def _rows(refs: Sequence[A.FrameRef], adapter: A.DatasetAdapter, modality: str, stamps: Sequence[int]) -> List[int]:
        key = 'ts_cam_us' if modality == 'rgb' else 'ts_lidar_us'
        pos = {int(t): i for i, t in enumerate(stamps)}
        tables: Dict[str, A.FrameTable] = {}
        out = []
        for r in refs:
            if r.seq not in tables:
                tables[r.seq] = adapter.frame_table(r.seq)
            ts = tables[r.seq].frames[r.idx].extra.get(key)
            if ts is None or int(ts) not in pos:
                raise A.ConfigError(f'{r.id()}: stamp {ts} is not a row of the legacy feature cache (alignment not proven)')
            out.append(pos[int(ts)])
        return out

    def tops(self, ctx: A.RetrievalContext, K_max: int) -> Tuple[np.ndarray, np.ndarray]:
        import torch
        ext = self.ext
        qm, dm = DIRECTION_MODALITY[ctx.direction]
        cache = Path(ext['cache_dir'])
        qname = f"{ext['query_cache'][ctx.seq]}_{'cam' if qm == 'rgb' else 'lid'}"
        dname = (ext.get('db_cache') or {}).get(ctx.direction, 'db_depth' if dm == 'depth' else 'db_camera')
        q = torch.load(str(cache / f'{qname}.pt'), map_location='cpu', weights_only=False)
        d = torch.load(str(cache / f'{dname}.pt'), map_location='cpu', weights_only=False)
        centers = torch.load(str(ext['centers']), map_location='cpu', weights_only=False)['centers']
        intra = bool(self.setting.vlad.intra_norm)
        qn, dn = V.legacy_permodal(V.legacy_boreas_vlad(q['patches'], centers, intra),
                                   V.legacy_boreas_vlad(d['patches'], centers, intra))
        qi = self._rows(ctx.query, ctx.adapter, qm, q['timestamps'])
        di = self._rows(ctx.db, ctx.adapter, dm, d['timestamps'])
        sim = qn[qi] @ dn[di].T
        idx = np.argsort(-sim, axis=1)[:, :K_max]
        return idx.astype(np.int32), np.take_along_axis(sim, idx, 1).astype(np.float32)


def legacy_boreas_retrieval(cache_dir: Path, centers_file: Path, q_name: str, db_name: str,
                            Ks: Sequence[int] = (1, 5, 10, 20), thr_m: Sequence[float] = (5, 10, 25),
                            readout: str = 'vlad') -> Dict[str, float]:
    """boreas_retrieval_debug.py H1 (readout 'cls') / H2 (readout 'vlad': codebook + per-modal mean subtraction)
    on the cached query and DB sets: {'R@K@dm': %}."""
    import torch
    q = torch.load(str(Path(cache_dir) / f'{q_name}.pt'), map_location='cpu', weights_only=False)
    d = torch.load(str(Path(cache_dir) / f'{db_name}.pt'), map_location='cpu', weights_only=False)
    if readout == 'cls':
        qn = q['cls'].numpy() / (np.linalg.norm(q['cls'].numpy(), axis=1, keepdims=True) + 1e-8)
        dn = d['cls'].numpy() / (np.linalg.norm(d['cls'].numpy(), axis=1, keepdims=True) + 1e-8)
    else:
        centers = torch.load(str(centers_file), map_location='cpu', weights_only=False)['centers']
        qv = V.legacy_boreas_vlad(q['patches'], centers)
        dv = V.legacy_boreas_vlad(d['patches'], centers)
        qn, dn = V.legacy_permodal(qv, dv)
    qp, dp = np.asarray(q['positions'], np.float64), np.asarray(d['positions'], np.float64)
    top = np.argsort(-(qn @ dn.T), axis=1)
    out = {}
    for t in thr_m:
        for k in Ks:
            dist = np.linalg.norm(qp[:, None] - dp[top[:, :k]], axis=2)
            out[f'R@{k}@{t:g}m'] = 100.0 * float(np.mean(dist.min(1) < t))
    return out


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# make_plugin / run_retrieval / tops I/O
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def make_plugin(setting: A.SettingCfg, cfg: A.RunConfig, ds: str) -> A.RetrievalPlugin:
    if setting.datasets is not None and ds not in setting.datasets:
        raise A.ConfigError(f'setting {setting.name} does not run on {ds}')
    p = setting.plugin
    if p in LEGACY_PLUGINS and not cfg.is_legacy:
        raise A.ConfigError(f'plug-in {p} is legal only under protocol old:*')
    if p == 'cls':
        return DinoPlugin(setting, cfg, ds, 'cls', lora=False)
    if p == 'vlad':
        readout = 'vlad'
        if ds == 'boreas' and list(setting.directions) == ['c2c'] and cfg.boreas.c2c_descriptor == 'cls':
            readout = 'cls'                                         # Q22 alternative
        return DinoPlugin(setting, cfg, ds, readout, lora=False)
    if p == 'lora':
        readout = cfg.boreas.lora_readout if ds == 'boreas' else setting.readout   # Q19
        return DinoPlugin(setting, cfg, ds, readout, lora=True)
    if p == 'external':
        if cfg.retrieval.baselines == 'off':
            raise A.ConfigError('retrieval.baselines is off')
        return ExternalPlugin(setting, cfg, ds)
    if p == 'legacy_cached':
        return LegacyCachedPlugin(setting, cfg, ds)
    if p == 'legacy_tops':
        return LegacyTopsPlugin(setting, cfg, ds)
    if p == 'legacy_boreas_dinov2':
        return LegacyBoreasPlugin(setting, cfg, ds)
    raise A.ConfigError(f'unknown plug-in {p!r}')


def _adapter(ds: str, cfg: A.RunConfig) -> A.DatasetAdapter:
    from lc2rerun.datasets import get_adapter
    return get_adapter(ds, cfg)


def train_rows(adapter: A.DatasetAdapter, seq: str, db: Sequence[A.FrameRef]) -> Dict[str, List[A.FrameRef]]:
    """RetrievalContext.train: vocabulary rows (adapter 'vocab', else the DB rows), query-mean rows (adapter
    'query_mean'; never evaluation queries), DB-mean rows (the DB rows)."""
    out: Dict[str, List[A.FrameRef]] = {'db_mean': list(db)}
    for purpose in ('vocab', 'query_mean'):
        try:
            rows = list(adapter.train_rows(seq, purpose))
        except (KeyError, ValueError, NotImplementedError):
            rows = []
        out[purpose] = rows
    if not out['vocab']:
        out['vocab'] = list(db)
    return out


def _check_setting(setting: A.SettingCfg, ds: str, direction: str) -> None:
    if setting.datasets is not None and ds not in setting.datasets:
        raise A.ConfigError(f'setting {setting.name} does not run on {ds}')
    if direction not in setting.directions:
        raise A.ConfigError(f'setting {setting.name} has no direction {direction} (has {setting.directions})')
    if direction not in DIRECTION_MODALITY:
        raise A.ConfigError(f'unknown direction {direction!r}')


def _db_key(db: A.DbList, exclude: bool) -> str:
    return A.stable_hash(dict(db=db.hash(), exclude_same_ts=bool(exclude)), 10)


def _exclude_same_ts(cfg: A.RunConfig, ds: str) -> bool:
    return ds == 'vivid' and bool(cfg.vivid.db_exclude_same_ts)


def tops_path(cfg: A.RunConfig, ds: str, seq: str, direction: str, setting_id: str, K_max: int,
              queries: A.QueryList, db: A.DbList) -> Path:
    return (Path(cfg.roots.work) / 'tops' / ds / seq /
            f'{setting_id}__{direction}__K{K_max}__{queries.hash()}__{_db_key(db, _exclude_same_ts(cfg, ds))}.npz')


def save_tops(tops: A.Tops, path: Path) -> None:
    from lc2rerun.store import save_atomic
    if path.exists():
        old = read_tops(path)
        if old.hash() != tops.hash():
            raise A.ProvenanceError(f'{path} exists with other candidate lists; tops are written once')
        return
    meta = dict(ds=tops.ds, seq=tops.seq, direction=tops.direction, setting_id=tops.setting_id, K_max=tops.K_max,
                queries=dict(ds=tops.queries.ds, seq=tops.queries.seq, rule=dataclasses.asdict(tops.queries.rule),
                             idx=[int(i) for i in tops.queries.idx], meta=tops.queries.meta, hash=tops.queries.hash()),
                db=dict(ds=tops.db.ds, refs=[r.id() for r in tops.db.refs], rule=tops.db.rule, hash=tops.db.hash()),
                meta=tops.meta, hash=tops.hash())
    save_atomic(dict(idx=np.asarray(tops.idx, np.int32), sim=np.asarray(tops.sim, np.float32),
                     meta=np.array(json.dumps(meta, default=str))), path)


def read_tops(path: Path) -> A.Tops:
    with np.load(path, allow_pickle=False) as z:
        idx, sim, meta = z['idx'], z['sim'], json.loads(str(z['meta']))
    q = meta['queries']
    ql = A.QueryList(q['ds'], q['seq'], A.QueryRule(**q['rule']), [int(i) for i in q['idx']], q.get('meta') or {})
    db = A.DbList(meta['db']['ds'], [A.FrameRef.parse(s) for s in meta['db']['refs']], meta['db']['rule'])
    t = A.Tops(meta['ds'], meta['seq'], meta['direction'], meta['setting_id'], ql, db, idx.astype(np.int32),
               sim.astype(np.float32), int(meta['K_max']), meta.get('meta') or {})
    if ql.hash() != q['hash'] or db.hash() != meta['db']['hash'] or t.hash() != meta['hash']:
        raise A.ProvenanceError(f'{path}: stored hashes do not match its content')
    return t


def query_list(adapter: A.DatasetAdapter, seq: str, direction: str, setting: A.SettingCfg) -> A.QueryList:
    """The query list a setting evaluates. Adapters may extend the API with direction-aware lists: Boreas
    queries_for(seq, direction) (legacy layout: L->C reads the LiDAR-cache list) and retrieval_queries(seq,
    direction) for retrieval-only rows (boreas.retrieval_population). Otherwise queries(seq) (shared by both
    directions and every setting)."""
    if not setting.match and hasattr(adapter, 'retrieval_queries'):
        return adapter.retrieval_queries(seq, direction)
    if hasattr(adapter, 'queries_for'):
        return adapter.queries_for(seq, direction)
    return adapter.queries(seq)


def _prepare(cfg: A.RunConfig, ds: str, seq: str, direction: str, setting: A.SettingCfg):
    _check_setting(setting, ds, direction)
    adapter = _adapter(ds, cfg)
    ql = query_list(adapter, seq, direction, setting)
    dbl = adapter.db(seq, direction)
    plugin = make_plugin(setting, cfg, ds)
    ctx = A.RetrievalContext(ds, seq, direction, ql.refs(), list(dbl.refs), train_rows(adapter, seq, dbl.refs),
                             adapter, Path(cfg.roots.work), cfg)
    return adapter, ql, dbl, plugin, ctx


def _bind_only(plugin: Any, ctx: A.RetrievalContext) -> str:
    """setting_id without fitting (no descriptors are computed)."""
    if isinstance(plugin, DinoPlugin):
        return plugin.bind(ctx.adapter, ctx.seq, plugin.related(ctx))
    return plugin.setting_id


def load_tops(cfg: A.RunConfig, ds: str, seq: str, direction: str, setting: A.SettingCfg) -> Optional[A.Tops]:
    """Cached tops of (ds, seq, direction, setting) without computing descriptors; None when not computed yet."""
    _, ql, dbl, plugin, ctx = _prepare(cfg, ds, seq, direction, setting)
    sid = _bind_only(plugin, ctx)
    path = tops_path(cfg, ds, seq, direction, sid, cfg.retrieval.K_max, ql, dbl)
    return read_tops(path) if path.exists() else None


def run_retrieval(cfg: A.RunConfig, ds: str, seq: str, direction: str, setting: A.SettingCfg) -> A.Tops:
    """fit + describe + retrieve; writes {work}/tops/... and descriptor caches; returns Tops."""
    adapter, ql, dbl, plugin, ctx = _prepare(cfg, ds, seq, direction, setting)
    K_max = int(cfg.retrieval.K_max)
    sid = _bind_only(plugin, ctx)
    path = tops_path(cfg, ds, seq, direction, sid, K_max, ql, dbl)
    if path.exists():
        return read_tops(path)
    t0 = time.time()
    plugin.fit(ctx)
    if plugin.setting_id != sid:
        raise RuntimeError(f'setting id changed during fit ({sid} -> {plugin.setting_id})')
    exclude = same_ts_exclusion(ctx.query, ctx.db) if _exclude_same_ts(cfg, ds) else None
    if hasattr(plugin, 'tops'):
        idx, sim = plugin.tops(ctx, K_max)
    else:
        qm, dm = DIRECTION_MODALITY[direction]
        qd = plugin.describe(ctx.query, qm, 'query')
        dd = plugin.describe(ctx.db, dm, 'db')
        idx, sim = retrieve(qd, dd, K_max, exclude)
    meta = dict(setting=setting.name, plugin=setting.plugin, labels=list(setting.labels), match=setting.match,
                exclude_same_ts=exclude is not None, seconds=round(time.time() - t0, 2), created=time.time(),
                bound=getattr(plugin, 'bound', {}), vocab_hash=getattr(plugin, 'vocab_hash', None),
                adapter_hash=getattr(plugin, 'adapter_hash', None))
    tops = A.Tops(ds, seq, direction, sid, ql, dbl, idx, sim, K_max, meta)
    save_tops(tops, path)
    return tops


def describe_setting(cfg: A.RunConfig, setting_name: str) -> List[Path]:
    """rr describe --setting NAME: run_retrieval over every (dataset, evaluation sequence, direction) in scope."""
    st = [s for s in cfg.retrieval.settings if s.name == setting_name]
    if len(st) != 1:
        raise A.ConfigError(f'setting {setting_name!r} not found (or not unique)')
    s = st[0]
    out = []
    for ds in cfg.datasets:
        if s.datasets is not None and ds not in s.datasets:
            continue
        adapter = _adapter(ds, cfg)
        for seq in adapter.sequences('eval'):
            for d in s.directions:
                t = run_retrieval(cfg, ds, seq, d, s)
                out.append(tops_path(cfg, ds, seq, d, t.setting_id, t.K_max, t.queries, t.db))
    return out


__all__ = ['make_plugin', 'retrieve', 'run_retrieval', 'load_tops', 'read_tops', 'save_tops', 'tops_path',
           'describe_setting', 'same_ts_exclusion', 'DinoPlugin', 'ExternalPlugin', 'LegacyCachedPlugin',
           'LegacyTopsPlugin', 'LegacyBoreasPlugin', 'legacy_boreas_retrieval', 'adapter_dir', 'lora_train_seq',
           'ImageSource', 'train_rows', 'DIRECTION_MODALITY']
