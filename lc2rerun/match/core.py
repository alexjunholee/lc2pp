"""Matching core: plan, shard worker, bench and CPU PnP variants (docs/RERUN_SPEC_v2.md section 11).

plan_pairs   tops of every matched (dataset, sequence, direction, setting) -> PairKeys (api.PairKey.for_direction),
             deduplicated across settings and directions, K_a == K_b and <= 2047 px asserted, keys already done in
             the store dropped, sharded by PairKey.shard and sorted by PairKey.sort_key inside a shard.
run_shard    order of operations (spec 11.2): gates -> PnP pool (spawn) -> matcher (CUDA) -> per key: load img_a,
             img_b, lift depth; seed; matcher(img_a, img_b); encode (x16); submit PnP on the DEQUANTISED matches; the
             GPU continues with the next key while RANSAC runs; commit a chunk every flush_every completed pairs and
             in finally after draining the PnP futures.
             Failure policy of run_pilot.py: torch OOM or a CUDA/CUBLAS/CUDNN/device-side RuntimeError aborts (the
             current key is not recorded); an unreadable image (OSError, raised before the matcher try) aborts with
             nothing recorded for that key; any other matcher exception records PairRecord.failed (retried on resume
             while attempts < max_attempts, then failed_final); more than max_consecutive_failures consecutive
             matcher exceptions abort. Exit codes: 0 complete, 2 keys missing or retry-able (also after an abort),
             3 provenance, 4 gate, 5 config.
bench        image load, depth load, matcher (cuda-synchronised) and RANSAC timed separately per pair; RANSAC split
             by candidate correctness; throughput per (matcher processes, PnP workers) -> {work}/bench.json and
             {work}/runtime.json.
pnp_variants CPU recomputation of PnP presets from the stored matches into pnp/{pnp_id}/ variant chunks.

Hooks other modules provide (imported lazily, so this module imports without them): datasets.get_adapter,
render.get_depth / render.depth_to_gray3ch, retrieval.plugins.run_retrieval (or an optional load_tops), and
regress.gates.require_gates. Tests replace the module-level _get_adapter/_get_depth/_depth_image/_load_tops/
_require_gates functions.
"""
from __future__ import annotations

import collections
import dataclasses
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, wait
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .. import api as A
from .. import geometry as G
from .. import store as S
from . import matcher as M
from . import pnp as P

LOG_EVERY = 25
ASSUMED_S_PER_PAIR = 1.5        # spec 19.3 (A100 pilot rate) until bench.json exists


def _log(msg: str) -> None:
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Hooks to the other modules (replaced by tests)
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════


def _get_adapter(ds: str, cfg: A.RunConfig) -> A.DatasetAdapter:
    from ..datasets import get_adapter
    return get_adapter(ds, cfg)


def _get_depth(adapter: A.DatasetAdapter, ref: A.FrameRef, variant: A.DepthVariant, cfg: A.RunConfig) -> np.ndarray:
    from ..render import get_depth
    return get_depth(adapter, ref, variant, Path(cfg.roots.work))


def _depth_image(depth: np.ndarray) -> np.ndarray:
    from ..render import depth_to_gray3ch
    return depth_to_gray3ch(depth)


def _load_tops(cfg: A.RunConfig, ds: str, seq: str, direction: str, setting: A.SettingCfg) -> A.Tops:
    from ..retrieval import plugins
    loader = getattr(plugins, 'load_tops', None)      # optional: read cached tops without computing descriptors
    if loader is not None:
        t = loader(cfg, ds, seq, direction, setting)
        if t is not None:
            return t
    return plugins.run_retrieval(cfg, ds, seq, direction, setting)


def _require_gates(names: Sequence[str], cfg: A.RunConfig) -> None:
    from ..regress.gates import require_gates
    require_gates(names, cfg)


def _config_hash(cfg: A.RunConfig) -> str:
    try:
        from ..config import config_hash
        return config_hash(cfg)
    except ImportError:
        d = dataclasses.asdict(cfg)
        for k in ('run_id', 'notes', 'compute'):
            d.pop(k, None)
        d['roots'] = {k: v for k, v in d['roots'].items() if k not in ('work', 'store')}
        return A.stable_hash(d)


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Small shared helpers
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════


def match_pnp_configs(cfg: A.RunConfig) -> Tuple[A.PnPConfig, ...]:
    """PnP presets computed at match time (matching.pnp_at_match, default ['cap30'])."""
    out = []
    for name in cfg.matching.pnp_at_match:
        if name not in A.PNP_PRESETS:
            raise A.ConfigError(f'matching.pnp_at_match: unknown preset {name!r} ({sorted(A.PNP_PRESETS)})')
        out.append(A.PNP_PRESETS[name])
    if not out:
        raise A.ConfigError('matching.pnp_at_match is empty')
    return tuple(out)


def matcher_id_for(cfg: A.RunConfig, direction: str) -> str:
    """Store matcher id of a direction: the matcher, or matcher+'+ba' when the legacy query_first order puts the
    query on side b (l2c), i.e. the matcher is called as matcher(img_b, img_a) (Boreas legacy profiles)."""
    mid = cfg.matching.matcher
    if cfg.matching.order == 'query_first' and direction == 'l2c':
        return mid + M.ORDER_SUFFIX_BA
    if cfg.matching.order not in ('a_first', 'query_first'):
        raise A.ConfigError(f'matching.order {cfg.matching.order!r}')
    return mid


def pnp_workers(cfg: A.RunConfig) -> int:
    if cfg.compute.pnp_workers is not None:
        return int(cfg.compute.pnp_workers)
    return max(1, (os.cpu_count() or 2) // max(1, int(cfg.compute.matcher_procs)) - 1)


def _plan_dir(cfg: A.RunConfig, plan_id: str) -> Path:
    return Path(cfg.roots.work) / 'plan' / plan_id


def _module_hashes() -> Dict[str, str]:
    return S.module_hashes(S.package_root())


BUNDLE_MARKER = 'bundle_{ds}.json'


def bundle_markers(cfg: A.RunConfig, plan_id: str) -> Dict[str, Dict[str, Any]]:
    """{ds: marker} of the Colab bundles set up for this plan ({plan}/bundle_{ds}.json, written only into the bundle
    tar, never into the local plan): partial (keys = the bundled subset) and the bundle kind. Empty off the VM."""
    out = {}
    d = _plan_dir(cfg, plan_id)
    for ds in A.DATASETS:
        m = S.load_or_bak(d / BUNDLE_MARKER.format(ds=ds)) if (d / BUNDLE_MARKER.format(ds=ds)).exists() else None
        if m:
            out[ds] = m
    return out


def _bundle_depth_missing(sides: '_Sides', keys: Sequence[A.PairKey], cfg: A.RunConfig) -> List[str]:
    """Depth npz files a bundled run needs and does not have (it must never render on the VM: the scans there are
    0-byte listing placeholders)."""
    from ..render import cache_path
    work = Path(cfg.roots.work)
    miss, seen = [], set()
    for k in keys:
        need = [(k.b.frame, k.lift)] + [(s_.frame, s_.variant) for s_ in (k.a, k.b) if s_.appearance == 'depth']
        for ref, vid in need:
            if (ref, vid) in seen:
                continue
            seen.add((ref, vid))
            pth = cache_path(sides.adapter(ref.ds), ref, sides.depth_variant(ref, vid), work)
            if not pth.exists():
                miss.append(str(pth))
    return miss


class _Sides:
    """Resolves variant ids back to adapter variants, loads images and lift depths, caches GT tables/calibrations."""

    def __init__(self, cfg: A.RunConfig):
        self.cfg = cfg
        self._ad: Dict[str, A.DatasetAdapter] = {}
        self._cam: Dict[Tuple[str, str, str], A.CamVariant] = {}
        self._dep: Dict[Tuple[str, str, str], A.DepthVariant] = {}
        self._cal: Dict[Tuple[str, str], A.Calib] = {}
        self._gt: Dict[Tuple[str, str], A.GTTable] = {}
        self._ok_pin: set = set()

    def adapter(self, ds: str) -> A.DatasetAdapter:
        if ds not in self._ad:
            self._ad[ds] = _get_adapter(ds, self.cfg)
        return self._ad[ds]

    def cam_variant(self, ref: A.FrameRef, vid: str) -> A.CamVariant:
        k = (ref.ds, ref.seq, vid)
        if k not in self._cam:
            ad = self.adapter(ref.ds)
            for purpose in ('match', 'retrieval', 'train'):
                cv = ad.cam_variant(ref.seq, purpose)
                if cv.id() == vid:
                    self._cam[k] = cv
                    break
            else:
                raise A.ProvenanceError(f'{ref.ds}/{ref.seq}: no camera variant {vid} under this config '
                                        f'(match variant is {ad.cam_variant(ref.seq, "match").id()})')
        return self._cam[k]

    def depth_variant(self, ref: A.FrameRef, vid: str) -> A.DepthVariant:
        k = (ref.ds, ref.seq, vid)
        if k not in self._dep:
            ad = self.adapter(ref.ds)
            for role in ('db', 'query'):
                dv = ad.depth_variant(ref.seq, role)
                if dv.id() == vid:
                    self._dep[k] = dv
                    break
            else:
                raise A.ProvenanceError(f'{ref.ds}/{ref.seq}: no depth variant {vid} under this config')
        return self._dep[k]

    def calib(self, ds: str, vid: str) -> A.Calib:
        k = (ds, vid)
        if k not in self._cal:
            self._cal[k] = self.adapter(ds).calib(vid)
        return self._cal[k]

    def gt(self, ds: str, seq: str) -> A.GTTable:
        k = (ds, seq)
        if k not in self._gt:
            self._gt[k] = self.adapter(ds).gt_table(seq)
        return self._gt[k]

    def depth(self, ref: A.FrameRef, vid: str) -> np.ndarray:
        return _get_depth(self.adapter(ref.ds), ref, self.depth_variant(ref, vid), self.cfg)

    def image(self, side: A.SideRef) -> np.ndarray:
        """BGR uint8 matcher input of one side: the camera image, or depth_to_gray3ch of its depth."""
        if side.appearance == 'rgb':
            img = self.adapter(side.frame.ds).load_rgb(side.frame, self.cam_variant(side.frame, side.variant))
            if img is None:
                raise OSError(f'cannot read image {side.frame.id()}')
            return img
        return _depth_image(self.depth(side.frame, side.variant))

    def lift(self, key: A.PairKey) -> np.ndarray:
        return self.depth(key.b.frame, key.lift)

    def check_pinhole(self, key: A.PairKey) -> A.Calib:
        """K_a == K_b (lift) and image sizes <= 2047 px; returns the shared Calib."""
        ds = key.a.frame.ds
        ca, cl = self.calib(ds, key.a.variant), self.calib(key.b.frame.ds, key.lift)
        tag = (key.a.variant, key.lift, key.b.variant)
        if tag not in self._ok_pin:
            if not ca.same_pinhole(cl):
                raise A.ConfigError(f'K_a != K_b for {key.key_str()[:160]} (PnP needs one pinhole)')
            if key.b.appearance == 'rgb' and not ca.same_pinhole(self.calib(key.b.frame.ds, key.b.variant)):
                raise A.ConfigError(f'b image pinhole differs from the lift depth for {key.key_str()[:160]}')
            if max(ca.W, ca.H, cl.W, cl.H) > A.MAX_IMAGE_PX:
                raise A.ConfigError(f'image larger than {A.MAX_IMAGE_PX} px in {key.key_str()[:160]}')
            self._ok_pin.add(tag)
        return ca


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Plan
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════


def _setting_applies(setting: A.SettingCfg, ds: str) -> bool:
    return bool(setting.match) and (setting.datasets is None or ds in setting.datasets)


def needed_keys(cfg: A.RunConfig, sides: Optional[_Sides] = None) -> Tuple[Dict[str, A.PairKey], Dict[str, set],
                                                                            Dict[str, int]]:
    """Every PairKey the matched settings need: (key_str -> PairKey, key_str -> {'ds/seq/direction/setting'},
    requests per 'ds/setting/direction' with multiplicity). Asserts the pinhole rule on every key."""
    sides = sides or _Sides(cfg)
    keys: Dict[str, A.PairKey] = {}
    origin: Dict[str, set] = collections.defaultdict(set)
    requests: Dict[str, int] = collections.Counter()
    for ds in cfg.datasets:
        ad = sides.adapter(ds)
        cam_ids: Dict[str, str] = {}
        dep_ids: Dict[Tuple[str, str], str] = {}

        def cam(ref: A.FrameRef, role: str) -> str:
            if ref.seq not in cam_ids:
                cam_ids[ref.seq] = ad.cam_variant(ref.seq, 'match').id()
            return cam_ids[ref.seq]

        def dep(ref: A.FrameRef, role: str) -> str:
            if (ref.seq, role) not in dep_ids:
                dep_ids[(ref.seq, role)] = ad.depth_variant(ref.seq, role).id()
            return dep_ids[(ref.seq, role)]

        for setting in cfg.retrieval.settings:
            if not _setting_applies(setting, ds):
                continue
            for direction in setting.directions:
                if direction not in ('c2l', 'l2c'):
                    continue            # c2c / l2l: retrieval-only rows (Table V C) or deferred (Table IV)
                mid = matcher_id_for(cfg, direction)
                for seq in ad.sequences('eval'):
                    tops = _load_tops(cfg, ds, seq, direction, setting)
                    tag = f'{ds}/{seq}/{direction}/{setting.name}'
                    for qi, q in enumerate(tops.queries.refs()):
                        for cand in tops.cands(qi):
                            k = A.PairKey.for_direction(direction, q, cand, cam, dep, mid)
                            ks = k.key_str()
                            if ks not in keys:
                                sides.check_pinhole(k)
                                keys[ks] = k
                            origin[ks].add(tag)
                            requests[f'{ds}/{setting.name}/{direction}'] += 1
    return keys, origin, dict(requests)


def _read_bench(cfg: A.RunConfig) -> Tuple[float, str]:
    try:
        b = S.load_or_bak(Path(cfg.roots.work) / 'bench.json')
        if b and b.get('recommended', {}).get('s_per_pair'):
            return float(b['recommended']['s_per_pair']), 'bench.json'
    except OSError:
        pass
    return ASSUMED_S_PER_PAIR, 'assumed (no bench.json)'


def plan_pairs(cfg: A.RunConfig, n_shards: int) -> str:
    """Read tops of every matched (ds, seq, direction, setting); build PairKeys; dedupe; drop keys done in the
    store; write {work}/plan/{plan_id}/shard_{i:02d}.json (sorted by PairKey.sort_key) + counts.json with
    unique pairs per dataset/setting and an ETA from bench.json. Returns plan_id."""
    if int(n_shards) < 1:
        raise A.ConfigError('n_shards must be >= 1')
    configs = match_pnp_configs(cfg)
    keys, origin, requests = needed_keys(cfg)
    root = S.store_root(cfg)
    todo: Dict[str, A.PairKey] = {}
    by_store: Dict[Tuple[str, str], List[str]] = collections.defaultdict(list)
    for ks, k in keys.items():
        by_store[(k.a.frame.ds, k.matcher_id)].append(ks)
    done_counts = {}
    for (ds, mid), kss in sorted(by_store.items()):
        st = S.ChunkStore(root, ds, mid) if (root / ds / mid).exists() else None
        if st is not None:
            st.max_attempts = cfg.compute.max_attempts
        left = st.todo(kss, cfg.compute.max_attempts) if st is not None else list(kss)
        done_counts[f'{ds}/{mid}'] = len(kss) - len(left)
        todo.update({ks: keys[ks] for ks in left})
        if st is not None:
            st.close()
    pnp_ids = [c.pnp_id() for c in configs]
    plan_id = A.stable_hash(dict(keys=sorted(todo), matchers=sorted({k.matcher_id for k in keys.values()}),
                                 pnp=pnp_ids, n_shards=int(n_shards)), n=12)
    shards: List[List[A.PairKey]] = [[] for _ in range(int(n_shards))]
    for k in todo.values():
        shards[k.shard(int(n_shards))].append(k)
    for s in shards:
        s.sort(key=lambda k: k.sort_key())
    s_pair, src = _read_bench(cfg)
    # counts: unique pairs per dataset and setting, overlap between directions and settings
    per_ds = collections.Counter(k.a.frame.ds for k in keys.values())
    per_ds_todo = collections.Counter(k.a.frame.ds for k in todo.values())
    per_setting: Dict[str, int] = collections.Counter()
    multi_dir = multi_setting = 0
    for ks, tags in origin.items():
        sets = {t.split('/')[0] + '/' + t.split('/')[3] for t in tags}
        for s_ in sets:
            per_setting[s_] += 1
        dirs = {t.split('/')[2] for t in tags}
        multi_dir += len(dirs) > 1
        multi_setting += len({t.split('/')[3] for t in tags}) > 1
    counts = dict(plan_id=plan_id, n_shards=int(n_shards), unique_needed=len(keys), todo=len(todo),
                  done_in_store=done_counts, per_dataset=dict(per_ds), per_dataset_todo=dict(per_ds_todo),
                  per_setting_unique=dict(per_setting), requests=requests,
                  shared_by_both_directions=multi_dir, shared_by_several_settings=multi_setting,
                  same_ts=sum(k.same_ts() for k in keys.values()),
                  shard_sizes=[len(s) for s in shards], s_per_pair=s_pair, s_per_pair_source=src,
                  eta_h_total=round(len(todo) * s_pair / 3600, 2),
                  eta_h_per_shard=[round(len(s) * s_pair / 3600, 2) for s in shards])
    d = _plan_dir(cfg, plan_id)
    if (d / 'plan.json').exists():
        _log(f'plan {plan_id} exists ({len(todo)} todo keys); reused')
        return plan_id
    for i, s in enumerate(shards):
        S.save_atomic(dict(plan_id=plan_id, shard=i, n_shards=int(n_shards), keys=[k.key_str() for k in s]),
                      d / f'shard_{i:02d}.json')
    S.save_atomic(counts, d / 'counts.json')
    S.save_atomic(dict(plan_id=plan_id, n_shards=int(n_shards), pnp_ids=pnp_ids, created=time.time(),
                       config_hash=_config_hash(cfg), run_id=cfg.run_id, protocol=cfg.protocol,
                       matchers=sorted({k.matcher_id for k in keys.values()}), counts=counts), d / 'plan.json')
    _log(f'plan {plan_id}: {len(keys)} unique pairs, {len(todo)} to match in {n_shards} shards, '
         f'ETA {counts["eta_h_total"]} h at {s_pair} s/pair ({src})')
    return plan_id


def _read_shard(cfg: A.RunConfig, plan_id: str, shard: int, n_shards: int) -> Dict[str, Any]:
    d = _plan_dir(cfg, plan_id)
    meta = S.load_or_bak(d / 'plan.json')
    if meta is None:
        raise A.ConfigError(f'no plan {plan_id} under {d.parent}')
    if int(meta['n_shards']) != int(n_shards) or not 0 <= int(shard) < int(n_shards):
        raise A.ConfigError(f'plan {plan_id} has {meta["n_shards"]} shards; asked for shard {shard}/{n_shards}')
    sh = S.load_or_bak(d / f'shard_{int(shard):02d}.json')
    if sh is None:
        raise A.ConfigError(f'plan {plan_id}: shard file {shard} missing')
    sh['meta'] = meta
    return sh


def shard_status(cfg: A.RunConfig, plan_id: str) -> List[Dict[str, Any]]:
    """Per shard: keys, done, err (retry-able), failed_final, missing (for rr status)."""
    meta = S.load_or_bak(_plan_dir(cfg, plan_id) / 'plan.json')
    if meta is None:
        raise A.ConfigError(f'no plan {plan_id}')
    stores: Dict[Tuple[str, str], S.ChunkStore] = {}
    out = []
    for i in range(int(meta['n_shards'])):
        sh = S.load_or_bak(_plan_dir(cfg, plan_id) / f'shard_{i:02d}.json') or {'keys': []}
        c = collections.Counter()
        for ks in sh['keys']:
            k = A.PairKey.parse(ks)
            sk = (k.a.frame.ds, k.matcher_id)
            if sk not in stores:
                stores[sk] = S.ChunkStore(S.store_root(cfg), *sk)
                stores[sk].max_attempts = cfg.compute.max_attempts
            st = stores[sk].status(ks)
            c[st.state if st is not None else 'missing'] += 1
        out.append(dict(shard=i, keys=len(sh['keys']), **{s: c.get(s, 0) for s in ('done', 'err', 'failed_final', 'missing')}))
    for st in stores.values():
        st.close()
    return out


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Shard worker
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════


class _Abort(Exception):
    """Policy abort (consecutive failures); committed work is kept, the shard exits EXIT_MISSING."""


def _is_fatal(e: BaseException) -> bool:
    """run_pilot.py: torch OOM and CUDA-state RuntimeErrors abort instead of being recorded as a failed pair."""
    if type(e).__name__ == 'OutOfMemoryError' or isinstance(e, MemoryError):
        return True
    return isinstance(e, RuntimeError) and any(w in str(e) for w in A.CUDA_ERR)


def _cuda_sync() -> None:
    torch = sys.modules.get('torch')
    if torch is not None:
        try:
            if torch.cuda.is_initialized():
                torch.cuda.synchronize()
        except Exception:  # noqa: BLE001
            pass


def _call_matcher(matcher: Any, key: A.PairKey, img_a: np.ndarray, img_b: np.ndarray) -> A.RawMatches:
    if hasattr(matcher, 'bind'):
        matcher.bind(key)
    if key.matcher_id.endswith(M.ORDER_SUFFIX_BA):
        r = matcher(img_b, img_a)          # legacy query_first with the query on side b: swap the outputs back
        return A.RawMatches(r.mk_b, r.mk_a, r.conf)
    return matcher(img_a, img_b)


def _fake_for(sides: _Sides) -> M.FakeMatcher:
    return M.FakeMatcher(
        gt_lookup=lambda k: G.gt_relative(k, sides.gt(k.a.frame.ds, k.a.frame.seq), sides.gt(k.b.frame.ds, k.b.frame.seq)),
        depth_lookup=sides.lift,
        calib_lookup=lambda k: sides.calib(k.a.frame.ds, k.a.variant))


def _records_from(ks: str, configs: Sequence[A.PnPConfig], results: Sequence[A.PnPResult], m: A.MatchRecord, *,
                  attempt: int, seed: Optional[int], seeded: bool, t_match: float) -> List[A.PairRecord]:
    return [A.PairRecord.from_pnp(ks, c, r, m, attempt=attempt, seed=seed, seeded=seeded, t_match=t_match)
            for c, r in zip(configs, results)]


class _Committer:
    """Buffers completed items per store and commits immutable chunks of flush_every items."""

    def __init__(self, stores: Dict[Tuple[str, str], S.ChunkStore], base_header: Dict[str, Any], flush_every: int):
        self.stores, self.base, self.flush_every = stores, base_header, max(1, int(flush_every))
        self.buf: Dict[Tuple[str, str], List[Tuple]] = collections.defaultdict(list)
        self.t0: Dict[Tuple[str, str], float] = {}
        self.n_committed = 0
        self.chunks: List[str] = []

    def add(self, sk: Tuple[str, str], item: Tuple) -> None:
        self.t0.setdefault(sk, time.time())
        self.buf[sk].append(item)
        if len(self.buf[sk]) >= self.flush_every:
            self.commit(sk)

    def commit(self, sk: Tuple[str, str]) -> None:
        items = self.buf.get(sk)
        if not items:
            return
        try:
            la = tuple(float(x) for x in os.getloadavg())
        except OSError:
            la = (0.0, 0.0, 0.0)
        hdr = A.ChunkHeader(chunk_id='', writer=self.stores[sk].writer, matcher_id=sk[1], started=self.t0.pop(sk, time.time()),
                            ended=time.time(), n_items=len(items), load_avg=la, **self.base)
        cid = self.stores[sk].commit_chunk(items, hdr)
        self.chunks.append(cid)
        self.n_committed += len(items)
        self.buf[sk] = []

    def commit_all(self) -> None:
        for sk in list(self.buf):
            self.commit(sk)


def run_shard(cfg: A.RunConfig, plan_id: str, shard: int, n_shards: int, *, fake: bool = False,
              limit: Optional[int] = None, ungated: bool = False) -> int:
    """Match one shard: create the PnP pool, then load the matcher; for each todo key load img_a, img_b and the
    lift depth, seed, match, encode, submit PnP; commit a chunk every flush_every completed pairs and in finally
    (draining finished PnP futures). Failure policy of run_pilot.py (spec 8.2). Returns an EXIT_* code."""
    try:
        sh = _read_shard(cfg, plan_id, shard, n_shards)
        configs = match_pnp_configs(cfg)
    except A.ApiError as e:
        _log(f'shard {shard}/{n_shards}: {e}')
        return e.exit_code
    fake = fake or cfg.matching.matcher == 'fake'
    plan_keys = list(sh['keys'])
    # 0. a Colab bundle set up for this plan: a partial bundle (--max-keys) runs only the keys it carries
    markers = bundle_markers(cfg, plan_id)
    for ds, mk in markers.items():
        if mk.get('partial'):
            allowed = set(mk.get('keys') or [])
            n0 = len(plan_keys)
            plan_keys = [ks for ks in plan_keys if A.PairKey.parse(ks).a.frame.ds != ds or ks in allowed]
            if len(plan_keys) != n0:
                _log(f'shard {shard}/{n_shards}: partial {ds} bundle; {n0 - len(plan_keys)} keys outside it are '
                     'refused')
    keys = [A.PairKey.parse(k) for k in plan_keys]
    if fake:
        keys = [dataclasses.replace(k, matcher_id='fake') for k in keys]
    # 1. gates (protocol new only; fake runs are the plumbing gate itself and never final)
    if not fake and cfg.protocol == 'new':
        if ungated:
            if not cfg.gates.allow_ungated:
                _log('--ungated needs gates.allow_ungated: true in the config (pilot profiles only)')
                return A.EXIT_CONFIG
        else:
            try:
                _require_gates(cfg.gates.before_match, cfg)
            except (A.GateError, ImportError) as e:
                _log(f'gates not valid for the current module hashes: {e}')
                return A.EXIT_GATE
    pnp_ids = {c.pnp_id() for c in configs}
    writer = S.writer_id(shard)
    stores: Dict[Tuple[str, str], S.ChunkStore] = {}
    try:
        for sk in sorted({(k.a.frame.ds, k.matcher_id) for k in keys}):
            st = S.ChunkStore(S.store_root(cfg), sk[0], sk[1], writer)
            st.max_attempts = cfg.compute.max_attempts
            stores[sk] = st
            prev = set(st.match_time_pnp_ids())
            if prev and prev != pnp_ids:
                raise A.ProvenanceError(f'store {sk} holds match-time PnP {sorted(prev)}; this run computes '
                                        f'{sorted(pnp_ids)} (compute other presets with pnp-variants)')
    except S.StoreBusy as e:
        _log(str(e))
        for st in stores.values():
            st.close()
        return A.EXIT_MISSING
    except A.ProvenanceError as e:
        _log(str(e))
        for st in stores.values():
            st.close()
        return A.EXIT_PROVENANCE
    todo_set = set()
    for sk, st in stores.items():
        todo_set |= set(st.todo([k.key_str() for k in keys if (k.a.frame.ds, k.matcher_id) == sk],
                                cfg.compute.max_attempts))
    todo = [k for k in keys if k.key_str() in todo_set]
    if limit is not None:
        todo = todo[: int(limit)]
    _log(f'shard {shard}/{n_shards} of plan {plan_id}: {len(keys)} keys, {len(todo)} to match'
         f'{" (fake)" if fake else ""}')
    if markers and todo:
        bundled = [k for k in todo if k.a.frame.ds in markers]
        try:
            miss = _bundle_depth_missing(_Sides(cfg), bundled, cfg)
        except A.ApiError as e:
            miss = [repr(e)]
        if miss:
            _log(f'shard {shard}/{n_shards}: the bundle lacks {len(miss)} depth npz files (e.g. {miss[:2]}); a '
                 'bundled run never renders (its scans are listing placeholders). Rebuild the bundle.')
            for st in stores.values():
                st.close()
            return A.EXIT_CONFIG
    if not todo:
        code = _remaining_code(stores, keys, cfg)
        for st in stores.values():
            st.close()
        return code
    # 2. the PnP pool exists before the matcher initialises CUDA
    os.environ['LC2RERUN_NICE'] = str(cfg.compute.nice)
    n_workers = pnp_workers(cfg)
    pool = P.make_pool(n_workers, cfg.compute.pool_context)
    code = A.EXIT_OK
    committer = None
    pending: 'collections.OrderedDict[str, Tuple]' = collections.OrderedDict()
    old_term = None

    def harvest(block: bool) -> None:
        """Move finished PnP futures to the committer (oldest first when blocking)."""
        if not pending:
            return
        if block:
            wait([v[-1] for v in pending.values()], return_when=FIRST_COMPLETED)
        for ks in [ks for ks, v in pending.items() if v[-1].done()]:
            key, sk, m, attempt, seed, t_match, fut = pending.pop(ks)
            _, results = fut.result()          # BrokenProcessPool / worker errors propagate (abort)
            committer.add(sk, (key, m, _records_from(ks, configs, results, m, attempt=attempt, seed=seed,
                                                     seeded=not fake, t_match=t_match)))

    try:
        if threading_main():
            old_term = signal.signal(signal.SIGTERM, _raise_interrupt)
        sides = _Sides(cfg)
        # 3. the matcher (CUDA initialises here)
        if fake:
            matcher = _fake_for(sides)
        else:
            matcher = M.load_matcher(cfg.matching.matcher, cfg.roots, cfg.compute.gpu_frac)
        env = S.env_versions()
        env.update(pnp_workers=str(n_workers), pool_context=cfg.compute.pool_context, lc2rerun_protocol=cfg.protocol)
        if ungated and not fake:
            env['lc2rerun_ungated'] = 'true'
        # gated = matched under protocol new with every before_match gate valid; legacy (old:*) and ungated chunks
        # are never gated, and report --final refuses any chunk that is not
        env['lc2rerun_gated'] = 'true' if (not fake and cfg.protocol == 'new' and not ungated) else 'false'
        base_header = dict(pnp_ids=sorted(pnp_ids), plan_id=plan_id, config_hash=_config_hash(cfg),
                           module_hashes=_module_hashes(),
                           external_hashes={'fake': 'true'} if fake else S.external_hashes(cfg.roots),
                           env=env, fake=bool(fake))
        committer = _Committer(stores, base_header, cfg.compute.flush_every)
        max_pending = max(4, 2 * max(1, n_workers))
        run_cfgs = {ds: tuple(P.effective_config(c, ds) for c in configs) for ds in {k.a.frame.ds for k in todo}}
        fails = 0
        t_loop, n_done, ema = time.time(), 0, None

        for key in todo:
            ks, sk = key.key_str(), (key.a.frame.ds, key.matcher_id)
            st = stores[sk]
            attempt, seed = st.attempts(ks) + 1, key.seed()
            # loads happen before the matcher try: an unreadable image or depth aborts, nothing is recorded
            img_a, img_b = sides.image(key.a), sides.image(key.b)
            lift = sides.lift(key)
            calib = sides.check_pinhole(key)
            for img, side in ((img_a, key.a), (img_b, key.b)):
                c = sides.calib(side.frame.ds, side.variant)
                if img.shape[:2] != (c.H, c.W):
                    raise A.ProvenanceError(f'{side.id()}: image {img.shape[1]}x{img.shape[0]} != calib {c.W}x{c.H}')
            if not fake and cfg.matching.seed_per_pair:
                M.seed_all(seed)
            t1 = time.perf_counter()
            try:
                raw = _call_matcher(matcher, key, img_a, img_b)
                _cuda_sync()
                fails = 0
            except Exception as e:  # noqa: BLE001 - the run_pilot failure policy
                if _is_fatal(e):
                    raise
                fails += 1
                _log(f'matcher failure {fails} (attempt {attempt}) on {ks[:120]}: {e!r}')
                committer.add(sk, (key, None, [A.PairRecord.failed(ks, c.pnp_id(), repr(e), attempt, seed,
                                                                   t_match=time.perf_counter() - t1) for c in configs]))
                if fails > cfg.compute.max_consecutive_failures:
                    raise _Abort(f'{fails} consecutive matcher failures, last: {e!r}') from e
                continue
            t_match = time.perf_counter() - t1
            m = A.encode_matches(raw, lift, calib.K, (img_a.shape[1], img_a.shape[0]), (img_b.shape[1], img_b.shape[0]))
            if cfg.matching.min_matches_skip and m.n < cfg.matching.min_matches_skip:   # legacy Boreas rule
                res = [A.PnPResult(False, None, None, 0, 0, 0.0) for _ in configs]
                recs = _records_from(ks, configs, res, m, attempt=attempt, seed=seed, seeded=not fake, t_match=t_match)
                recs = [dataclasses.replace(r, legacy={'skipped_lt_matches': cfg.matching.min_matches_skip}) for r in recs]
                committer.add(sk, (key, m, recs))
            else:
                pending[ks] = (key, sk, m, attempt, seed, t_match, pool.submit(P.pnp_job, (ks, m, run_cfgs[sk[0]])))
            harvest(block=False)
            while len(pending) > max_pending:
                harvest(block=True)
            n_done += 1
            dt = time.time() - t_loop
            ema = dt if ema is None else 0.9 * ema + 0.1 * dt
            t_loop = time.time()
            if n_done % LOG_EVERY == 0:
                _log(f'shard {shard}: {n_done}/{len(todo)} matched, {committer.n_committed} committed, '
                     f'{ema:.2f} s/pair, ETA {(len(todo) - n_done) * ema / 3600:.2f} h')
    except _Abort as e:
        _log(f'abort: {e}')
        code = A.EXIT_MISSING
    except KeyboardInterrupt:
        _log('interrupted; committing finished pairs')
        code = A.EXIT_MISSING
    except A.ApiError as e:
        _log(f'{type(e).__name__}: {e}')
        code = e.exit_code
    except Exception as e:  # noqa: BLE001 - OOM / CUDA / unreadable image / broken pool: abort, keep finished work
        _log(f'abort ({type(e).__name__}): {e!r}')
        code = A.EXIT_MISSING
    finally:
        if committer is not None:
            try:
                deadline = time.time() + 900
                while pending and time.time() < deadline:
                    try:
                        harvest(block=True)
                    except Exception as e:  # noqa: BLE001 - a dead pool: what finished is kept
                        _log(f'PnP results lost for {len(pending)} pairs: {e!r}')
                        pending.clear()
                committer.commit_all()
            except Exception as e:  # noqa: BLE001
                _log(f'final commit failed: {e!r}')
                code = A.EXIT_MISSING
        try:
            pool.shutdown(wait=True, cancel_futures=True)
        except TypeError:
            pool.shutdown(wait=True)
        if old_term is not None:
            signal.signal(signal.SIGTERM, old_term)
    if code == A.EXIT_OK:
        code = _remaining_code(stores, keys, cfg)
    if committer is not None:
        _log(f'shard {shard}: committed {committer.n_committed} pairs in {len(committer.chunks)} chunks; exit {code}')
    for st in stores.values():
        st.close()
    return code


def threading_main() -> bool:
    import threading
    return threading.current_thread() is threading.main_thread()


def _raise_interrupt(signum, frame):  # noqa: ARG001
    raise KeyboardInterrupt(f'signal {signum}')


def _remaining_code(stores: Dict[Tuple[str, str], S.ChunkStore], keys: Sequence[A.PairKey], cfg: A.RunConfig) -> int:
    left = 0
    for sk, st in stores.items():
        left += len(st.todo([k.key_str() for k in keys if (k.a.frame.ds, k.matcher_id) == sk], cfg.compute.max_attempts))
    return A.EXIT_OK if left == 0 else A.EXIT_MISSING


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# CPU PnP variants
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════


def _store_matchers(cfg: A.RunConfig, ds: str) -> List[str]:
    d = S.store_root(cfg) / ds
    if not d.is_dir():
        return []
    base = cfg.matching.matcher
    return sorted(p.name for p in d.iterdir() if p.is_dir() and (p.name == base or p.name == base + M.ORDER_SUFFIX_BA))


def pnp_variants(cfg: A.RunConfig, presets: Sequence[str], procs: int) -> Dict[str, int]:
    """Recompute PnP presets from stored matches on CPU into sibling pnp records; returns counts per preset."""
    names = list(presets)
    for n in names:
        if n not in A.PNP_PRESETS:
            raise A.ConfigError(f'unknown PnP preset {n!r} ({sorted(A.PNP_PRESETS)})')
    counts = {n: 0 for n in names}
    os.environ['LC2RERUN_NICE'] = str(cfg.compute.nice)
    pool = P.make_pool(int(procs), cfg.compute.pool_context)
    writer = f'{S.host_name()}-pv'
    try:
        for ds in cfg.datasets:
            for mid in _store_matchers(cfg, ds):
                st = S.ChunkStore(S.store_root(cfg), ds, mid, writer)
                st.max_attempts = cfg.compute.max_attempts
                header = dict(plan_id=None, config_hash=_config_hash(cfg), module_hashes=_module_hashes(),
                              external_hashes={}, env=S.env_versions(), fake=(mid == 'fake'))
                buf: Dict[str, List[A.PairRecord]] = collections.defaultdict(list)

                def flush(name: str, force: bool = False) -> None:
                    pid = A.PNP_PRESETS[name].pnp_id()
                    while buf[name] and (force or len(buf[name]) >= cfg.compute.flush_every):
                        part, buf[name] = buf[name][: cfg.compute.flush_every], buf[name][cfg.compute.flush_every:]
                        now = time.time()
                        st.add_pnp_variant(pid, part, A.ChunkHeader(chunk_id='', writer=writer, matcher_id=mid,
                                                                    pnp_ids=[pid], started=now, ended=now,
                                                                    n_items=len(part), **header))
                        counts[name] += len(part)

                for cid in st.match_chunks():
                    futs = []
                    for ks, m in st.chunk_items(cid):
                        todo = [n for n in names if (r := st.record(ks, n)) is None or r.err]
                        if not todo:
                            continue
                        src = st.source_record(ks)
                        if src is None:
                            continue
                        cfgs = tuple(P.effective_config(A.PNP_PRESETS[n], ds) for n in todo)
                        futs.append((ks, m, src, todo, pool.submit(P.pnp_job, (ks, m, cfgs))))
                    for ks, m, src, todo, fut in futs:
                        _, results = fut.result()
                        for n, r in zip(todo, results):
                            rec = A.PairRecord.from_pnp(ks, A.PNP_PRESETS[n], r, m, attempt=src.attempt, seed=src.seed,
                                                        seeded=src.seeded, t_match=src.t_match)
                            buf[n].append(dataclasses.replace(rec, chunk=cid, legacy=src.legacy))
                    for n in names:
                        flush(n)
                for n in names:
                    flush(n, force=True)
                st.close()
    finally:
        pool.shutdown(wait=True)
    _log(f'pnp-variants: {counts}')
    return counts


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Bench
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════


def _bench_keys(cfg: A.RunConfig, n_pairs: int) -> List[A.PairKey]:
    """n_pairs keys spread evenly over the newest plan (all shards)."""
    pd = Path(cfg.roots.work) / 'plan'
    plans = sorted((p for p in pd.glob('*/plan.json')), key=lambda p: p.stat().st_mtime) if pd.is_dir() else []
    if not plans:
        raise A.ConfigError('bench needs a plan (rr plan) to draw pairs from')
    meta = S.load_or_bak(plans[-1])
    ks: List[str] = []
    for i in range(int(meta['n_shards'])):
        ks += (S.load_or_bak(plans[-1].parent / f'shard_{i:02d}.json') or {'keys': []})['keys']
    if not ks:
        raise A.ConfigError(f'plan {meta["plan_id"]} has no keys to bench')
    idx = np.unique(np.linspace(0, len(ks) - 1, min(int(n_pairs), len(ks))).round().astype(int))
    return [A.PairKey.parse(ks[i]) for i in idx]


def _bench_run(cfg: A.RunConfig, keys: Sequence[A.PairKey], n_workers: int, stages: bool) -> Dict[str, Any]:
    """Match keys in this process with n_workers PnP workers. stages: also time RANSAC in-process per pair and
    split it by candidate correctness (rte < 5 m and rre < 10 deg against the GT)."""
    fake = cfg.matching.matcher == 'fake'
    configs = match_pnp_configs(cfg)
    os.environ['LC2RERUN_NICE'] = str(cfg.compute.nice)
    pool = P.make_pool(n_workers, cfg.compute.pool_context)
    sides = _Sides(cfg)
    t_load0 = time.perf_counter()
    matcher = _fake_for(sides) if fake else M.load_matcher(cfg.matching.matcher, cfg.roots, cfg.compute.gpu_frac)
    t_model = time.perf_counter() - t_load0
    rows, futs = [], []
    t0 = time.perf_counter()
    for key in keys:
        if fake:
            key = dataclasses.replace(key, matcher_id='fake')
        r: Dict[str, Any] = {}
        t = time.perf_counter()
        img_a = sides.image(key.a)
        r['t_img_a'] = time.perf_counter() - t
        t = time.perf_counter()
        img_b = sides.image(key.b)
        r['t_img_b'] = time.perf_counter() - t
        t = time.perf_counter()
        lift = sides.lift(key)
        r['t_depth'] = time.perf_counter() - t
        calib = sides.check_pinhole(key)
        if not fake:
            M.seed_all(key.seed())
        _cuda_sync()
        t = time.perf_counter()
        raw = _call_matcher(matcher, key, img_a, img_b)
        _cuda_sync()
        r['t_match'] = time.perf_counter() - t
        r['t_match_inner'] = getattr(matcher, 'last_match_time', None)
        m = A.encode_matches(raw, lift, calib.K, (img_a.shape[1], img_a.shape[0]), (img_b.shape[1], img_b.shape[0]))
        r['n_matches'] = m.n
        futs.append(pool.submit(P.pnp_job, (key.key_str(), m, tuple(P.effective_config(c, key.a.frame.ds) for c in configs))))
        if stages:
            res = P.pnp_from_matches(m, P.effective_config(configs[0], key.a.frame.ds))
            r['t_ransac'] = res.t_pnp
            r['pnp_ok'] = bool(res.ok)
            correct = False
            if res.ok:
                try:
                    T = G.gt_relative(key, sides.gt(key.a.frame.ds, key.a.frame.seq),
                                      sides.gt(key.b.frame.ds, key.b.frame.seq))
                    rte, rre = G.pose_errors(res.R, res.t, T)
                    correct = rte < 5.0 and rre < 10.0
                except (KeyError, ValueError):
                    pass
            r['correct'] = correct
        rows.append(r)
    for f in futs:
        f.result()
    wall = time.perf_counter() - t0
    pool.shutdown(wait=True)
    return dict(n=len(keys), wall_s=wall, s_per_pair=wall / max(1, len(keys)), model_load_s=t_model, rows=rows)


def _stats(v: Sequence[float]) -> Optional[Dict[str, float]]:
    v = [x for x in v if x is not None]
    if not v:
        return None
    a = np.asarray(v, np.float64)
    return dict(n=int(len(a)), mean=float(a.mean()), median=float(np.median(a)), p90=float(np.percentile(a, 90)),
                max=float(a.max()))


def bench(cfg: A.RunConfig, n_pairs: int, procs: Sequence[int], pnp_workers: Sequence[int]) -> Dict[str, Any]:
    """Time image load, depth load, RoMa (cuda synchronised) and RANSAC separately per pair, split by
    candidate correctness; aggregate s/pair per (procs, pnp_workers); write {work}/bench.json."""
    keys = _bench_keys(cfg, n_pairs)
    work = Path(cfg.roots.work)
    try:
        la0 = os.getloadavg()
    except OSError:
        la0 = (0.0, 0.0, 0.0)
    stage = _bench_run(cfg, keys, 0, stages=True)       # single process, in-process RANSAC: per-stage timings
    rows = stage['rows']
    stages = {k: _stats([r.get(k) for r in rows]) for k in ('t_img_a', 't_img_b', 't_depth', 't_match', 't_match_inner',
                                                            't_ransac', 'n_matches')}
    stages['t_ransac_correct'] = _stats([r['t_ransac'] for r in rows if r.get('correct')])
    stages['t_ransac_wrong'] = _stats([r['t_ransac'] for r in rows if not r.get('correct')])
    combos = []
    for p_ in procs:
        for w in pnp_workers:
            if int(p_) == 1:
                res = _bench_run(cfg, keys, int(w), stages=False)
                combos.append(dict(procs=1, pnp_workers=int(w), wall_s=res['wall_s'], s_per_pair=res['s_per_pair']))
            else:
                combos.append(_bench_multi(cfg, keys, int(p_), int(w)))
    best = min(combos, key=lambda c: c['s_per_pair']) if combos else None
    try:
        la1 = os.getloadavg()
    except OSError:
        la1 = (0.0, 0.0, 0.0)
    out = dict(created=time.time(), matcher=cfg.matching.matcher, n_pairs=len(keys), env=S.env_versions(),
               load_avg_before=list(la0), load_avg_after=list(la1), model_load_s=stage['model_load_s'],
               stages=stages, combos=combos, recommended=best)
    S.save_atomic(out, work / 'bench.json')
    med = (stages.get('t_ransac') or {}).get('median')
    runtime = dict(created=out['created'], matcher=out['matcher'], n_pairs=len(keys), load_avg=list(la0),
                   gpu=out['env'].get('gpu'), per_pair=stages, recommended=best,
                   claim_ransac_lt_0p05_s_per_candidate=(None if med is None else bool(med < 0.05)),
                   note='Q33: V-I / discussion.tex:23 claim P3P-RANSAC < 0.05 s per candidate; decided from these numbers')
    S.save_atomic(runtime, work / 'runtime.json')
    S.save_atomic(dict(keys=[k.key_str() for k in keys], rows=rows), work / 'bench_rows.json')
    _log(f'bench: {len(keys)} pairs; matcher median {(stages.get("t_match") or {}).get("median")} s, RANSAC median '
         f'{med} s; best {best}')
    return out


def _bench_multi(cfg: A.RunConfig, keys: Sequence[A.PairKey], n_procs: int, n_workers: int) -> Dict[str, Any]:
    """n_procs matcher processes (subprocesses) on disjoint key subsets, each with n_workers PnP workers."""
    d = Path(cfg.roots.work) / 'bench'
    d.mkdir(parents=True, exist_ok=True)
    c = dataclasses.replace(cfg, compute=dataclasses.replace(
        cfg.compute, gpu_frac=cfg.compute.gpu_frac or round(0.9 / n_procs, 3), pnp_workers=n_workers))
    procs, outs = [], []
    pkg_parent = str(S.package_root().parent)
    t0 = time.perf_counter()
    for i in range(n_procs):
        job = d / f'job_p{n_procs}_w{n_workers}_{i}.pkl'
        out = d / f'out_p{n_procs}_w{n_workers}_{i}.json'
        S.save_atomic(dict(cfg=c, keys=[k.key_str() for k in keys[i::n_procs]], workers=n_workers), job)
        procs.append(subprocess.Popen([sys.executable, '-m', 'lc2rerun.match.core', '_bench_worker', str(job), str(out)],
                                      cwd=pkg_parent))
        outs.append(out)
    rcs = [p.wait() for p in procs]
    wall = time.perf_counter() - t0
    res = [S.load_or_bak(o) for o in outs]
    ok = all(rc == 0 for rc in rcs) and all(r is not None for r in res)
    return dict(procs=n_procs, pnp_workers=n_workers, wall_s=wall, s_per_pair=wall / max(1, len(keys)), ok=ok,
                per_proc=[(r or {}).get('s_per_pair') for r in res], returncodes=rcs)


def _bench_worker(job_path: str, out_path: str) -> int:
    job = S.load_or_bak(Path(job_path))
    res = _bench_run(job['cfg'], [A.PairKey.parse(k) for k in job['keys']], int(job['workers']), stages=False)
    res.pop('rows', None)
    S.save_atomic(res, Path(out_path))
    return 0


if __name__ == '__main__':
    if len(sys.argv) >= 4 and sys.argv[1] == '_bench_worker':
        sys.exit(_bench_worker(sys.argv[2], sys.argv[3]))
    print('internal entry point: python3 -m lc2rerun.match.core _bench_worker <job.pkl> <out.json>', file=sys.stderr)
    sys.exit(A.EXIT_CONFIG)
