"""Gate R2: the matching core at pair level on real images (spec 15.6; GPU matching, CPU check).

R2 is the only check that the harness's MINIMA-RoMa + P3P-RANSAC path (match/matcher.py, match/pnp.py,
match/core.py, store.py and the dataset inputs) run on real images reproduces the old runs pair by pair. Old RoMa
sampling was unseeded, so the comparison with the old runs is statistical; the harness's own records are checked
exactly.

    cd ~/ws_xloc/lc2pp/rerun_20261017
    CUDA_VISIBLE_DEVICES= nice -n 19 python3 -m lc2rerun.regress.check_r2 prepare --config configs/base.yaml
        -> work/regress/R2/pairs.json, work/regress/R2/work/plan/<plan_id>/ (one plan per legacy profile plus a
           re-seed plan per pilot profile), old_matches.npz, old_recompute.json, commands.txt
    GPU (Colab): rr match on the R2 plans with the legacy profile configs (commands.txt); stores come back with
        rr merge --from
    CUDA_VISIBLE_DEVICES= nice -n 19 python3 -m lc2rerun.regress.check_r2 check --config configs/base.yaml [--fake]
        -> work/regress/R2/check_report[_fake].json
    rr regress --gate R2 --config <protocol-new config>      (regress/gates.py calls run(cfg) = the check step)

R2 runs in its own work root {work}/regress/R2/work (plans, depth cache, legacy stores), like gate F. Legacy
profiles write their stores to {store}/_legacy/<profile>, so neither the R2 matching nor a --fake dry run ever writes
into the protocol-new store.

Pairs (spec 15.6 as far as the stored artifacts allow; drawn with a fixed seed per subset):
  kitti_0007            300 of the 2,320 KITTI 0007 zero-shot pairs of pilot kitti_zs_0007.pt (raw x16 matches, R, t,
                        eta, rho, r_hi, s); old:pilot_kitti. Spec item: 300 KITTI 0007 confhi candidates.
  kitti_0000            200 of the 2,000 KITTI 0000 pairs of kitti_zs_0000.pt; old:pilot_kitti. Stands in for the spec's
                        200 r80 selected: the r80 file stores neither raw matches nor R, t.
  vivid_city_day2       200 of the city_day2 pilot pairs (pairs_/matches_city_day2.pt); old:pilot.
  vivid_campus_val1     100 of the campus_val1 pilot pairs; old:pilot. These two are the spec's 200 imported pilot pairs.
  repro_city_day2       the 20 Colab repro pairs (colab_bundle/repro_spec.json); their old R, t, eta, rho, r_hi come from
                        the 10-16 refill match cache (results/zeroshot_vivid/city_day2_refill_20261016/cache/
                        c2l_match_cache_pinhole.pt), which agrees with the spec values; no raw matches; old:pilot.
  vivid0402_campus_day2 the 200 selected pairs of the VIVID 04-02 dayTwo LoRA run (pnp_rerank_within_fullres.pt: pnp_R,
                        pnp_t, eta, rho, r_hi); old:vivid_lora_0402. The 04-02 run had no depth cap, so these pairs are
                        compared through capnone, recomputed on CPU from the new matches.
  Not included: the spec's 200 Boreas winter C->L meansub selected pairs (the meansub file stores neither raw matches
  nor R, t; only eta/r_hi/s statistics would be possible), so R2 has no Boreas pair (reported as
  datasets_without_pairs).
  Each pilot subset takes every pair whose old record was accepted (pnp_ok, s >= 0.20; at most half of the subset),
  then the rest split evenly between selected (the pilot rule: first maximum of (s, eta) in rank order, under any
  retrieval setting) and non-selected candidates.

Inputs (checked in prepare, CPU, before any GPU time): the harness depth of every pair with stored old matches
reproduces the old d1 at every stored match (exact where the x16 pixel decodes to one integer pixel, one of the two
neighbours otherwise); the VIVID camera images, scans, camera DT and K_pin equal the old scripts' rules (parsed from
the legacy scripts, recomputed from the raw files); KITTI image/scan paths and K equal the pilot's.

Checks (check step; old values from pairs.json, new values from the R2 stores):
  R2.complete       every planned key is matched (done >= 99 %, nothing left retry-able).
  R2.provenance     every chunk is real MINIMA matching (not fake), seeded with PairKey.seed(), under the plan's
                    legacy config hash, with the current R2 module hashes (api.py, datasets/*.py, render.py, store.py,
                    match/*.py) and external hashes (MINIMA weights and tree, DINOv2 hub, HF snapshot).
  R2.inputs         the prepare-time input checks passed, prepare ran under the current R2 module hashes, and the old
                    sources and old_matches.npz are unchanged.
  R2.exact_new      cap30 recomputed on CPU from the NEW stored matches equals the match-time record on every pair
                    (R, t bitwise; eta, n_valid, rho, r_hi, s, n_matches, mconf, coverage exactly).
  R2.old_pnp.*      the harness PnP on the OLD stored matches against the old record (isolates PnP from matching).
                    The old runs solved P3P on the float matcher output and stored x16 matches, so only pnp_ok,
                    n_valid (the old d1 is stored) and r_hi (float16 vs float32 confidences) can be exact; eta and the
                    pose agree within the quantisation: median |d eta|/eta <= 1 %, p95 <= 5 %, median |dt| <= 1 cm,
                    median dR <= 0.05 deg.
  R2.stat.*         against the old runs: pnp_ok agreement >= 97 %; median eta ratio new/old in [0.97, 1.03] (both
                    pnp_ok); median |d r_hi| <= 0.005; median |d s| <= 0.01. Blocking overall and for every subset with
                    >= 50 pairs (smaller subsets are reported).
  R2.pose.*         GT-free pose agreement where both have a pose and the old pose was accepted (old s >= 0.20), on
                    the same-timestamp pairs of that stratum, the population of its reference (35 of the 37 accepted
                    twins are same-timestamp pairs): median ||t_new - t_old|| <= 0.114 m and median angle(R_new
                    R_old^T) <= 0.48 deg, i.e. 1.5 x the same-timestamp twin spread (0.0761 m / 0.3227 deg); blocking
                    overall with >= 50 pairs. Per subset it is information: the reference exists only pooled (35
                    same-timestamp pose twins; 0-17 per subset, and the subsets' own spreads differ, campus 0.067 m,
                    city 0.108 m), so a pooled threshold cannot test one subset. Per subset R2.pose_gt blocks.
  R2.pose_gt.*      pose accuracy against the GT of the entry's legacy profile (correct L->C convention), on the
                    whole pose stratum: agreement of correctness (rte < 5 m and rre < 10 deg) >= 97 %, and on the
                    pairs correct in both runs median(rte_new) - median(rte_old) <= 0.0761 m and median(rre_new) -
                    median(rre_old) <= 0.3227 deg (not less accurate than the old run by more than its own run-to-run
                    spread); overall with >= 50 pairs, per subset when it has >= 20.
  R2.pose_all.*     (information) the GT-free agreement over the whole stratum, the blocking criterion of the first
                    R2 run. Amended 2026-10-18 after that run failed it: its premise "an accepted old pose is well
                    determined" does not hold on the zero-shot pilot pairs (110 of 225 accepted old poses are wrong
                    candidates, rte ~ 170 m, whose RANSAC poses are arbitrary), and its reference came from
                    same-timestamp twins (work/analysis/r2_pose_diag.py, docs/DECISIONS_20261017.md "R2 pose").
  R2.reseed         a few keys per pilot profile matched a second time (same plan keys, same PairKey.seed(), a second
                    store {R2 work}/store_reseed) have identical matches, on the same GPU and software.
The report names every failing blocking criterion; status is pass only when all of them pass. A --fake dry run reads
the fake stores and can never pass (R2.real_matches).

Reference (information only): the pilot stores hold some matcher inputs twice (C->L query q / candidate c and L->C
query c / candidate q both call matcher(img_q, depth_c)), i.e. two independent unseeded runs of the old pipeline.
prepare computes the R2 statistics between those twins (pairs.json old_vs_old.twins) and check prints them next to
every overall criterion: the run-to-run spread a faithful reproduction can be expected to show. Measured on 198 twins
(37 in the pose stratum), 2026-10-17: pnp_ok 100 %, eta ratio 0.999, |d r_hi| 0.0022, |d s| 0.0050, pose 0.076 m /
0.34 deg, i.e. above the spec's pose thresholds.
"""
from __future__ import annotations

import argparse
import ast
import collections
import dataclasses
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from lc2rerun import api as A

# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Constants
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

FORMAT = 'lc2rerun.r2.pairs.v1'
SEED = 20261017
MATCHER = 'minima_roma_large'
S_POSE = 0.20                     # pose stratum: the old run accepted the pose (GT-free, fixed before matching)
# Pose thresholds fixed 2026-10-17 before any GPU run: the old pipeline's own run-to-run spread on the 37 accepted
# twin pairs of the pilot (two unseeded runs of the same matcher input) is 0.076 m / 0.34 deg, larger than the spec's
# 0.05 m / 0.1 deg, so the spec values would fail a faithful reproduction. They are set to 1.5 x the twin spread.
THRESH = dict(pnp_ok_agree=0.97, eta_ratio_lo=0.97, eta_ratio_hi=1.03, d_rhi=0.005, d_s=0.01, pose_t_m=0.114,
              pose_r_deg=0.48)
# 2026-10-18 amendment (module docstring R2.pose / R2.pose_gt): the reference is the same-timestamp twins of
# pairs.json old_vs_old.twins.same_ts (35 pose twins: 0.0761 m / 0.3227 deg); pose_t_m / pose_r_deg are 1.5 x that
# (pose_r_deg was 1.5 x the all-twin 0.3435 deg = 0.52 before).
TWIN_SAME_TS = dict(dt_m=0.0761, dr_deg=0.3227)
GT_CORRECT = (5.0, 10.0)          # rte_m, rre_deg: the evaluation's pose criterion
GT_TOL = dict(correct_agree=0.97, d_rte_median_m=TWIN_SAME_TS['dt_m'], d_rre_median_deg=TWIN_SAME_TS['dr_deg'])
OLD_TOL = dict(eta_rel_median=0.01, eta_rel_p95=0.05, t_median_m=0.01, r_median_deg=0.05)
MIN_N_STAT = 50                   # a subset's statistical criteria block when it has at least this many pairs
MIN_N_POSE_SUBSET = 20            # a subset's pose criteria block when it has at least this many pose pairs
MIN_N_POSE = 50                   # the overall pose criteria need at least this many pose pairs
MIN_DONE_FRAC = 0.99
RESEED_N = 6                      # keys per pilot profile matched twice
RESEED_PROFILES = ('pilot_kitti', 'pilot')
RESEED_STORE = 'store_reseed'
PAIRS_FILE = 'pairs.json'
OLD_MATCHES_FILE = 'old_matches.npz'
OLD_RECOMPUTE_FILE = 'old_recompute.json'
COMMANDS_FILE = 'commands.txt'
HASH_CACHE_FILE = 'hash_cache.json'
EXCLUDE_DEP = ('regress/check_r2.py',)     # the checker itself never invalidates matches
LEGACY_VPR_DIR = 'raw'                       # VPR_ROOT/<seq>/raw (full-resolution campus camera)
SCAN_MATCH_S = 0.5                           # legacy: |pcd_ts - ts| > 0.5 -> no scan (zero depth)


def _log(msg: str) -> None:
    print(f'[{time.strftime("%H:%M:%S")}] R2: {msg}', flush=True)


def r2_dir(cfg: A.RunConfig) -> Path:
    return Path(cfg.roots.work) / 'regress' / 'R2'


def r2_work(cfg: A.RunConfig) -> Path:
    return r2_dir(cfg) / 'work'


@dataclasses.dataclass(frozen=True)
class Subset:
    name: str
    profile: str          # configs/old/<profile>.yaml
    ds: str
    seq: str
    kind: str             # kitti_pilot | vivid_pilot | repro | vivid_0402
    n: Optional[int]      # None = every pair the source holds
    compare: str          # PnP preset of the old record ('cap30' | 'capnone')
    spec_item: str


SUBSETS: Tuple[Subset, ...] = (
    Subset('kitti_0007', 'pilot_kitti', 'kitti360', '0007', 'kitti_pilot', 300, 'cap30',
           '300 KITTI 0007 confhi candidates (pilot rematch of the same top-10 lists, raw matches stored)'),
    Subset('kitti_0000', 'pilot_kitti', 'kitti360', '0000', 'kitti_pilot', 200, 'cap30',
           'stands in for 200 r80 selected (the r80 file stores neither raw matches nor R, t)'),
    Subset('vivid_city_day2', 'pilot', 'vivid', 'city_day2', 'vivid_pilot', 200, 'cap30', 'imported pilot pairs'),
    Subset('vivid_campus_val1', 'pilot', 'vivid', 'campus_val1', 'vivid_pilot', 100, 'cap30', 'imported pilot pairs'),
    Subset('repro_city_day2', 'pilot', 'vivid', 'city_day2', 'repro', None, 'cap30', 'the 20 repro_spec pairs'),
    Subset('vivid0402_campus_day2', 'vivid_lora_0402', 'vivid', 'campus_day2', 'vivid_0402', None, 'capnone',
           '200 VIVID 04-02 dayTwo selected (stored pnp_R/pnp_t; capnone as run)'),
)
PROFILES: Tuple[str, ...] = tuple(dict.fromkeys(s.profile for s in SUBSETS))
NOT_COVERED = {'boreas': 'the meansub files store neither raw matches nor R, t (spec item: 200 Boreas winter C->L '
                         'meansub selected); no Boreas subset'}


def subset_by_name(name: str) -> Subset:
    for s in SUBSETS:
        if s.name == name:
            return s
    raise KeyError(name)


def subset_seed(name: str) -> int:
    return int(A.stable_hash(dict(seed=SEED, subset=name), 8), 16)


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Legacy configs (the R2 work root, the run's data roots)
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

ROOT_KEYS = tuple(f.name for f in dataclasses.fields(A.RootsCfg))


def profile_file(profile: str) -> Path:
    from lc2rerun.config import LEGACY_DIR
    return LEGACY_DIR / f'{profile}.yaml'


def profile_overrides(cfg: A.RunConfig, profile: str, store: Optional[str] = None) -> Dict[str, str]:
    """--set overrides that turn configs/old/<profile>.yaml into the R2 config: the R2 work root, every data root of
    cfg that differs from the profile's own, and (re-seed) another store root."""
    from lc2rerun import config as CF
    base = CF.load_config_unchecked([str(profile_file(profile))])
    over = {'roots.work': str(r2_work(cfg))}
    for k in ROOT_KEYS:
        if k in ('work', 'store'):
            continue
        v = getattr(cfg.roots, k)
        if v is not None and str(v) != str(getattr(base.roots, k)):
            over[f'roots.{k}'] = str(v)
    if store is not None:
        over['roots.store'] = str(store)
    return over


def legacy_cfg(cfg: A.RunConfig, profile: str, store: Optional[str] = None) -> A.RunConfig:
    from lc2rerun import config as CF
    return CF.load_config([str(profile_file(profile))], profile_overrides(cfg, profile, store))


def reseed_store(cfg: A.RunConfig) -> Path:
    return r2_work(cfg) / RESEED_STORE


def _cli_args(cfg: A.RunConfig, profile: str, store: Optional[str] = None, host: Optional[str] = None) -> str:
    files = f'configs/old/{profile}.yaml' + (f' configs/hosts/{host}.yaml' if host else '')
    sets = ' '.join(f'--set {k}={v}' for k, v in profile_overrides(cfg, profile, store).items())
    return f'--config {files} {sets}'


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Small helpers
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def _load_torch(path: Path) -> Any:
    import torch
    return torch.load(str(path), map_location='cpu', weights_only=False)


def _fnum(x: Any) -> Optional[float]:
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _mat(x: Any) -> Optional[List[List[float]]]:
    if x is None:
        return None
    a = np.asarray(x, np.float64).reshape(3, 3)
    return a.tolist() if np.isfinite(a).all() else None


def _vec(x: Any) -> Optional[List[float]]:
    if x is None:
        return None
    a = np.asarray(x, np.float64).reshape(3)
    return a.tolist() if np.isfinite(a).all() else None


def derive_n_valid(inliers: int, rho: float) -> Optional[int]:
    """n_valid of an old record that stores eta and rho = eta / n_valid only."""
    if not rho or rho <= 0 or not inliers:
        return None
    v = inliers / rho
    r = int(round(v))
    return r if abs(v - r) <= 1e-6 * max(1, r) else None


def first_max(vals: Sequence[Tuple[float, int]]) -> int:
    """The pilot / eval_zeroshot selection: max over (s, eta), the first maximum in rank order."""
    return max(range(len(vals)), key=lambda j: vals[j])


def _med(x: Sequence[float]) -> Optional[float]:
    return float(np.median(x)) if len(x) else None


def _pct(x: Sequence[float], q: float) -> Optional[float]:
    return float(np.percentile(x, q)) if len(x) else None


def _old_record(ok: Any, inliers: Any, rho: Any, r_hi: Any, s: Any, R: Any, t: Any, **extra: Any) -> Dict[str, Any]:
    ok = bool(ok)
    inl = int(inliers or 0) if ok else 0
    rh = float(rho or 0.0) if ok else 0.0
    out = dict(pnp_ok=ok, inliers=inl, rho=rh, n_valid=derive_n_valid(inl, rh) if ok else None,
               n_valid_source='derived: eta / rho' if ok else None, r_hi=_fnum(r_hi),
               s=float(s or 0.0) if ok else 0.0, R=_mat(R) if ok else None, t=_vec(t) if ok else None)
    out.update({k: (_fnum(v) if isinstance(v, (int, float, np.floating, np.integer)) else v) for k, v in extra.items()})
    return out


def match_record(t: Sequence[np.ndarray], K: np.ndarray, size: Tuple[int, int]) -> A.MatchRecord:
    """A pilot raw-match tuple (mk0 x16 int16, mk1 x16 int16, conf float16, d1 float32) as a harness MatchRecord."""
    mk0, mk1, conf, d1 = t
    return A.MatchRecord(np.asarray(mk0, np.int16).reshape(-1, 2), np.asarray(mk1, np.int16).reshape(-1, 2),
                         np.asarray(conf, np.float16).reshape(-1), np.asarray(d1, np.float32).reshape(-1),
                         np.asarray(K, np.float64).reshape(3, 3), (int(size[0]), int(size[1])),
                         (int(size[0]), int(size[1])))


def fake_key(ks: str) -> str:
    return dataclasses.replace(A.PairKey.parse(ks), matcher_id='fake').key_str()


def _file_id(path: Path, cache: Any) -> Dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        return dict(path=str(p), missing=True)
    st = p.stat()
    return dict(path=str(p), size=int(st.st_size), mtime_ns=int(st.st_mtime_ns), sha256=cache.sha(p))


def _hash_cache(cfg: A.RunConfig):
    from lc2rerun import store as S
    d = r2_dir(cfg)
    d.mkdir(parents=True, exist_ok=True)
    return S._HashCache(d / HASH_CACHE_FILE)


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Old sources -> candidates (one per old pair)
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def sources(sub: Subset, roots: A.RootsCfg) -> Dict[str, Path]:
    pilot, lc2 = Path(roots.pilot), Path(roots.lc2pp)
    if sub.kind == 'kitti_pilot':
        return {'store': pilot / f'kitti_zs_{sub.seq}.pt', 'script': pilot / 'kitti_zs_match.py'}
    if sub.kind == 'vivid_pilot':
        return {'pairs': pilot / f'pairs_{sub.seq}.pt', 'matches': pilot / f'matches_{sub.seq}.pt',
                'frames': pilot / f'frames_{sub.seq}.json',
                'script': lc2 / 'refill_20261016' / 'eval_zeroshot_refill.py'}
    if sub.kind == 'repro':
        return {'spec': pilot / 'colab_bundle' / 'repro_spec.json',
                'cache': lc2 / 'results' / 'zeroshot_vivid' / f'{sub.seq}_refill_20261016' / 'cache'
                / 'c2l_match_cache_pinhole.pt',
                'script': lc2 / 'refill_20261016' / 'eval_zeroshot_refill.py'}
    if sub.kind == 'vivid_0402':
        return {'results': lc2 / 'results' / f'pnp_rerank_vivid_{sub.seq}_lora_within_20260402_114433'
                / 'pnp_rerank_within_fullres.pt',
                'script': lc2 / 'eval_pnp_rerank_vivid_val1.py'}
    raise ValueError(f'unknown subset kind {sub.kind!r}')


def _pilot_old(p: Mapping[str, Any]) -> Dict[str, Any]:
    return _old_record(p.get('pnp_ok'), p.get('inliers'), p.get('ratio'), p.get('hi_conf_ratio'),
                       p.get('filter_score_hi'), p.get('R'), p.get('t'), mconf_mean=p.get('mconf_mean'),
                       mconf_p90=p.get('mconf_p90'))


def candidates(sub: Subset, roots: A.RootsCfg, ad: A.DatasetAdapter) -> Tuple[List[Dict[str, Any]],
                                                                              Optional[Callable[[Dict[str, Any]], A.MatchRecord]],
                                                                              Dict[str, Any]]:
    """(candidates sorted by their source key, getter of the old MatchRecord of a candidate or None, meta)."""
    src = sources(sub, roots)
    if sub.kind == 'kitti_pilot':
        st = _load_torch(src['store'])
        K, size = np.asarray(st['K'], np.float64), (int(st['W']), int(st['H']))
        pairs, matches = st['pairs'], st['matches']
        sel = set()
        for (d, q), cl in st['queries'].items():
            ks = [(d, int(q), int(db)) for db in cl]
            if all(k in pairs for k in ks):
                sel.add(ks[first_max([(float(pairs[k].get('filter_score_hi', 0.0) or 0.0),
                                       int(pairs[k].get('inliers', 0) or 0)) for k in ks])])
        out = []
        for k in sorted(pairs):
            d, q, db = k
            p = pairs[k]
            if p.get('err') or matches.get(k) is None:
                continue
            out.append(dict(src=[d, int(q), int(db)], direction=d, q_row=ad.row_of(sub.seq, q),
                            c_row=ad.row_of(sub.seq, db), q_frame=int(q), c_frame=int(db), selected=k in sel,
                            same_ts=q == db, old=_pilot_old(p),
                            old_source=dict(file=str(src['store']), record=f"['pairs'][{k!r}]",
                                            matches=f"['matches'][{k!r}]")))
        meta = dict(K=K.tolist(), size=list(size), n_query_directions=len(st['queries']), n_pairs=len(pairs))
        return out, (lambda c: match_record(matches[tuple(c['src'])], K, size)), meta
    if sub.kind == 'vivid_pilot':
        pairs, ms = _load_torch(src['pairs']), _load_torch(src['matches'])
        fr = json.loads(Path(src['frames']).read_text())
        gi = [int(x) for x in fr['frame_idx']]
        meta_p = ms['_meta']
        if [int(x) for x in meta_p['gt_idx']] != gi:
            raise A.ProvenanceError(f'{src["matches"]}: _meta gt_idx differs from {src["frames"]} frame_idx')
        K, size = np.asarray(meta_p['K'], np.float64), (int(meta_p['W']), int(meta_p['H']))
        qs = [int(q) for q in meta_p['queries']]
        sel: Dict[Tuple, List[str]] = {}
        for (d, name), top in meta_p['tops'].items():         # the K = 10 run (_meta_k50 pairs stay non-selected)
            top = np.asarray(top)
            for qi, q in enumerate(qs):
                ks = [(d, q, int(db)) for db in top[qi]]
                if all(k in pairs for k in ks):
                    j = first_max([(float(pairs[k].get('filter_score_hi', 0.0) or 0.0),
                                    int(pairs[k].get('inliers', 0) or 0)) for k in ks])
                    sel.setdefault(ks[j], []).append(name)
        out = []
        for k in sorted(k for k in pairs if isinstance(k, tuple)):
            d, q, dl = k
            p = pairs[k]
            if p.get('err') or ms.get(k) is None:
                continue
            out.append(dict(src=[d, int(q), int(dl)], direction=d, q_row=gi[q], c_row=gi[dl], q_local=int(q),
                            c_local=int(dl), selected=k in sel, selected_by=sorted(set(sel.get(k, []))),
                            same_ts=q == dl, old=_pilot_old(p),
                            old_source=dict(file=str(src['pairs']), record=f'[{k!r}]', matches_file=str(src['matches']),
                                            matches=f'[{k!r}]')))
        meta = dict(K=K.tolist(), size=list(size), dt_offset=float(fr['dt_offset']), use_fullres=bool(fr['use_fullres']),
                    n_pairs=sum(isinstance(k, tuple) for k in pairs))
        return out, (lambda c: match_record(ms[tuple(c['src'])], K, size)), meta
    if sub.kind == 'repro':
        spec = json.loads(Path(src['spec']).read_text())
        cache = _load_torch(src['cache'])['all_cands']
        out, problems = [], []
        for i, s in enumerate(spec):
            q, d = int(s['q']), int(s['d'])
            lst = list(cache.get(q) or [])
            hits = [j for j, c in enumerate(lst) if int(c.get('di', -1)) == d]
            if len(hits) != 1:
                problems.append(f'repro_spec[{i}] (q {q}, d {d}): {len(hits)} entries in the refill match cache')
                continue
            c = lst[hits[0]]
            old = _old_record(c.get('pnp_ok'), c.get('pnp_inliers'), c.get('pnp_ratio'), c.get('hi_conf_ratio'),
                              c.get('filter_score_hi'), c.get('R'), c.get('t'), mconf_mean=c.get('mconf_mean'),
                              mconf_p90=c.get('mconf_p90'))
            agree = (bool(s['ok']) == old['pnp_ok'] and int(s['inliers']) == old['inliers']
                     and abs(float(s['ratio']) - old['rho']) < 1e-12 and old['r_hi'] is not None
                     and abs(float(s['rhi']) - old['r_hi']) < 5e-5)
            if not agree:
                problems.append(f'repro_spec[{i}] (q {q}, d {d}) differs from the refill match cache')
            j_sel = first_max([(float(x.get('filter_score_hi', 0.0) or 0.0), int(x.get('pnp_inliers', 0) or 0))
                               for x in lst])
            out.append(dict(src=[q, d], direction='c2l', q_row=q, c_row=d, selected=hits[0] == j_sel, same_ts=q == d,
                            old=old, old_source=dict(file=str(src['cache']), record=f"['all_cands'][{q}][{hits[0]}]",
                                                     spec=f'{src["spec"]}[{i}]', spec_agrees=bool(agree))))
        return sorted(out, key=lambda c: c['src']), None, dict(n_spec=len(spec), problems=problems)
    if sub.kind == 'vivid_0402':
        rows = _load_torch(src['results'])['results']
        out = []
        for i, r in enumerate(rows):
            q, db = int(r['query_idx']), int(r['pnp_db_idx'])
            old = _old_record(r.get('pnp_ok'), r.get('pnp_inliers'), r.get('pnp_ratio'), r.get('hi_conf_ratio'),
                              r.get('filter_score_hi'), r.get('pnp_R'), r.get('pnp_t'), mconf_mean=r.get('mconf_mean'),
                              n_matches=r.get('nmatch_count'))
            out.append(dict(src=[i], direction='c2l', q_row=q, c_row=db, selected=True, same_ts=q == db, old=old,
                            old_source=dict(file=str(src['results']),
                                            record=f"['results'][{i}] (query_idx {q}, pnp_db_idx {db})")))
        return out, None, dict(n_rows=len(rows))
    raise ValueError(sub.kind)


def draw(cands: Sequence[Mapping[str, Any]], n: Optional[int], rng: np.random.Generator) -> List[int]:
    """Indices of the drawn candidates: every accepted old pose (pnp_ok, s >= S_POSE, R stored; at most n // 2),
    then the rest split evenly between selected and non-selected candidates (topped up from the other group)."""
    idx = list(range(len(cands)))
    if n is None or n >= len(cands):
        return idx
    well = [i for i in idx if cands[i]['old']['pnp_ok'] and cands[i]['old']['s'] >= S_POSE
            and cands[i]['old'].get('R') is not None]
    take = sorted(int(x) for x in rng.choice(well, min(len(well), n // 2), replace=False)) if well else []
    chosen = set(take)
    rest = n - len(chosen)
    sel = [i for i in idx if cands[i]['selected'] and i not in chosen]
    non = [i for i in idx if not cands[i]['selected'] and i not in chosen]
    n_sel = min(len(sel), rest // 2)
    n_non = min(len(non), rest - n_sel)
    n_sel = min(len(sel), rest - n_non)
    if n_sel:
        chosen.update(int(x) for x in rng.choice(sel, n_sel, replace=False))
    if n_non:
        chosen.update(int(x) for x in rng.choice(non, n_non, replace=False))
    return sorted(chosen)


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Keys and plans (the format match.core.plan_pairs writes)
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def key_for(lcfg: A.RunConfig, sides: Any, ds: str, seq: str, direction: str, q_row: int, c_row: int) -> A.PairKey:
    from lc2rerun.match import core
    ad = sides.adapter(ds)
    q, c = A.FrameRef(ds, seq, int(q_row)), A.FrameRef(ds, seq, int(c_row))
    k = A.PairKey.for_direction(direction, q, c, lambda r, role: ad.cam_variant(r.seq, 'match').id(),
                                lambda r, role: ad.depth_variant(r.seq, role).id(), core.matcher_id_for(lcfg, direction))
    sides.check_pinhole(k)
    return k


def write_plan(lcfg: A.RunConfig, keys: Sequence[A.PairKey], n_shards: int, extra: Mapping[str, Any]) -> str:
    """{work}/plan/{plan_id}/shard_NN.json + counts.json + plan.json exactly as match.core.plan_pairs writes them
    (plan_id over every key: an R2 plan is the definition of its pair set, so keys done in the store stay in it)."""
    from lc2rerun import store as S
    from lc2rerun.config import config_hash
    from lc2rerun.match import core
    if int(n_shards) < 1:
        raise A.ConfigError('n_shards must be >= 1')
    pnp_ids = [c.pnp_id() for c in core.match_pnp_configs(lcfg)]
    todo = {k.key_str(): k for k in keys}
    matchers = sorted({k.matcher_id for k in todo.values()})
    plan_id = A.stable_hash(dict(keys=sorted(todo), matchers=matchers, pnp=pnp_ids, n_shards=int(n_shards)), n=12)
    d = Path(lcfg.roots.work) / 'plan' / plan_id
    if (d / 'plan.json').exists():
        have = []
        meta = S.load_or_bak(d / 'plan.json')
        for i in range(int(meta['n_shards'])):
            have += (S.load_or_bak(d / f'shard_{i:02d}.json') or {'keys': []})['keys']
        if sorted(have) != sorted(todo):
            raise A.ProvenanceError(f'plan {plan_id} exists with other keys')
        if meta.get('config_hash') != config_hash(lcfg):        # same keys, newer schema: refresh the metadata
            S.save_atomic(dict(meta, config_hash=config_hash(lcfg), refreshed=time.time()), d / 'plan.json')
        return plan_id
    shards: List[List[A.PairKey]] = [[] for _ in range(int(n_shards))]
    for k in todo.values():
        shards[k.shard(int(n_shards))].append(k)
    for s in shards:
        s.sort(key=lambda k: k.sort_key())
    s_pair, src = core._read_bench(lcfg)
    per_ds = collections.Counter(k.a.frame.ds for k in todo.values())
    counts = dict(plan_id=plan_id, n_shards=int(n_shards), unique_needed=len(todo), todo=len(todo), done_in_store={},
                  per_dataset=dict(per_ds), per_dataset_todo=dict(per_ds),
                  per_setting_unique=dict(extra.get('per_subset', {})), requests=dict(extra.get('per_subset', {})),
                  shared_by_both_directions=int(extra.get('shared_by_both_directions', 0)),
                  shared_by_several_settings=int(extra.get('shared_by_several_subsets', 0)),
                  same_ts=sum(k.same_ts() for k in todo.values()), shard_sizes=[len(s) for s in shards],
                  s_per_pair=s_pair, s_per_pair_source=src, eta_h_total=round(len(todo) * s_pair / 3600, 2),
                  eta_h_per_shard=[round(len(s) * s_pair / 3600, 2) for s in shards])
    for i, s in enumerate(shards):
        S.save_atomic(dict(plan_id=plan_id, shard=i, n_shards=int(n_shards), keys=[k.key_str() for k in s]),
                      d / f'shard_{i:02d}.json')
    S.save_atomic(counts, d / 'counts.json')
    S.save_atomic(dict(plan_id=plan_id, n_shards=int(n_shards), pnp_ids=pnp_ids, created=time.time(),
                       config_hash=config_hash(lcfg), run_id=lcfg.run_id, protocol=lcfg.protocol, matchers=matchers,
                       counts=counts, r2=dict(extra)), d / 'plan.json')
    return plan_id


def plan_keys(lcfg: A.RunConfig, plan_id: str) -> List[str]:
    from lc2rerun import store as S
    d = Path(lcfg.roots.work) / 'plan' / plan_id
    meta = S.load_or_bak(d / 'plan.json')
    if meta is None:
        raise A.ConfigError(f'no plan {plan_id} under {d.parent}')
    out = []
    for i in range(int(meta['n_shards'])):
        out += (S.load_or_bak(d / f'shard_{i:02d}.json') or {'keys': []})['keys']
    return out


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Input checks (CPU, prepare): the R2 inputs reproduce the old runs' inputs
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def d1_consistency(mk_b: np.ndarray, d1_old: np.ndarray, depth: np.ndarray) -> Dict[str, int]:
    """The old d1 (depth at int(float b pixel), the legacy run_pnp read) against a depth map, given the stored x16 b
    pixel q only: the float lies in [(q - 0.5) / 16, (q + 0.5) / 16], so its truncation is one integer when both
    ends truncate alike (strict: the depth there must equal d1 exactly) and one of two neighbours otherwise (the
    depth at one of the up to four candidate pixels must equal d1)."""
    H, W = depth.shape
    q = np.asarray(mk_b, np.float64).reshape(-1, 2)
    lo = np.trunc((q - 0.5) / A.QUANT).astype(np.int64)
    hi = np.trunc((q + 0.5) / A.QUANT).astype(np.int64)
    lim = np.array([W - 1, H - 1])
    lo, hi = np.clip(lo, 0, lim), np.clip(hi, 0, lim)
    d1 = np.asarray(d1_old, np.float32).reshape(-1)
    strict = (lo == hi).all(axis=1)
    eq = np.zeros(len(d1), bool)
    for u in (lo[:, 0], hi[:, 0]):
        for v in (lo[:, 1], hi[:, 1]):
            eq |= depth[v, u] == d1
    s_eq = depth[lo[:, 1], lo[:, 0]] == d1
    return dict(n=int(len(d1)), strict=int(strict.sum()), strict_equal=int((strict & s_eq).sum()),
                ambiguous=int((~strict).sum()), ambiguous_consistent=int((~strict & eq).sum()))


def _legacy_dt_offsets(script: Path) -> Dict[str, float]:
    """DT_OFFSETS = {...} of a legacy script, parsed (never imported)."""
    tree = ast.parse(Path(script).read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, 'id', None) == 'DT_OFFSETS' for t in node.targets):
            return {str(k): float(v) for k, v in ast.literal_eval(node.value).items()}
    raise A.ProvenanceError(f'{script}: no DT_OFFSETS')


def _legacy_range_ts(seq_dir: Path, subsample: int = 5) -> np.ndarray:
    """build_frames timestamps: the third field of every range_timelists line with >= 3 fields, every 5th."""
    ts = []
    with open(Path(seq_dir) / 'range_timelists.txt') as f:
        for line in f:
            p = line.split()
            if len(p) >= 3:
                ts.append(float(p[2]))
    return np.asarray(ts, np.float64)[::subsample]


def _legacy_nearest(dir_: Path, suffix: str) -> Tuple[np.ndarray, List[Path]]:
    m = {float(p.stem): p for p in sorted(Path(dir_).glob(f'*{suffix}'))}
    ts = np.array(sorted(m), np.float64)
    return ts, [m[t] for t in ts]


def _legacy_vivid_kpin(calib_file: str, fullres: bool) -> np.ndarray:
    """K_pin of eval_zeroshot_refill / eval_pnp_rerank_vivid_val1 load_calibration (fisheye, balance 0)."""
    import cv2
    import yaml
    cam0 = yaml.safe_load(open(calib_file))['cam0']
    fx, fy, cx, cy = cam0['intrinsics']
    if fullres:
        Kf, W, H = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float64), 1280, 1024
    else:
        Kf, W, H = np.array([[fx / 2, 0, cx / 2], [0, fy / 2, cy / 2], [0, 0, 1]], np.float64), 640, 512
    D = np.array(cam0['distortion_coeffs'], np.float64).reshape(4, 1)
    return cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(Kf, D, (W, H), np.eye(3), balance=0.0)


def vivid_input_checks(sub: Subset, lcfg: A.RunConfig, sides: Any, keys: Sequence[A.PairKey],
                       meta: Mapping[str, Any]) -> Dict[str, Any]:
    """Camera image, scan, camera DT and K_pin of the VIVID R2 keys against the old scripts' rules."""
    ad = sides.adapter('vivid')
    src = sources(sub, lcfg.roots)
    seq = sub.seq
    legacy_dt = _legacy_dt_offsets(src['script'])
    if sub.kind == 'vivid_pilot':                 # the pilot's own record of what it used (frames_{seq}.json)
        dt_old, fullres = float(meta['dt_offset']), bool(meta['use_fullres'])
    else:
        dt_old = legacy_dt[seq]
        fullres = (Path(lcfg.roots.vivid_vpr) / seq / LEGACY_VPR_DIR).exists()   # USE_FULLRES of the old scripts
    out: Dict[str, Any] = dict(seq=seq, dt_old=dt_old, dt_legacy_script=legacy_dt.get(seq), script=str(src['script']),
                               fullres=fullres, problems=[])
    a_vars = {k.a.variant for k in keys}
    if len(a_vars) != 1:
        out['problems'].append(f'{len(a_vars)} camera variants among the keys')
    cv = sides.cam_variant(keys[0].a.frame, keys[0].a.variant)
    out.update(cam_variant=cv.id(), dt_new=cv.dt, drift_new=cv.drift)
    if cv.dt != dt_old or cv.drift:
        out['problems'].append(f'camera dt {cv.dt!r} (drift {cv.drift}) != old {dt_old!r}')
    img_dir = (Path(lcfg.roots.vivid_vpr) / seq / LEGACY_VPR_DIR) if fullres else (Path(lcfg.roots.vivid) / seq / 'img')
    expect_src = 'vpr_raw' if fullres else 'img'
    if cv.source != expect_src:
        out['problems'].append(f'camera source {cv.source} != old {expect_src}')
    t_rows = _legacy_range_ts(Path(lcfg.roots.vivid) / seq)
    its, ipaths = _legacy_nearest(img_dir, '.png')
    pts, ppaths = _legacy_nearest(Path(lcfg.roots.vivid) / seq / 'pcd', '.pcd')
    ft = ad.frame_table(seq)
    n_img = n_img_eq = n_scan = n_scan_eq = 0
    for row in sorted({k.a.frame.idx for k in keys}):
        j = int(np.argmin(np.abs(its - (t_rows[row] + dt_old))))
        n_img += 1
        same = str(ad.rgb_path(A.FrameRef('vivid', seq, row), cv)) == str(ipaths[j])
        n_img_eq += same
        if not same and len(out['problems']) < 20:
            out['problems'].append(f'row {row}: image {ad.rgb_path(A.FrameRef("vivid", seq, row), cv)} != old {ipaths[j]}')
    for row in sorted({k.b.frame.idx for k in keys}):
        j = int(np.argmin(np.abs(pts - t_rows[row])))
        old = str(ppaths[j]) if abs(pts[j] - t_rows[row]) <= SCAN_MATCH_S else None
        n_scan += 1
        same = (ft.frames[row].scan_path or None) == old
        n_scan_eq += same
        if not same and len(out['problems']) < 20:
            out['problems'].append(f'row {row}: scan {ft.frames[row].scan_path} != old {old}')
    if len(t_rows) != len(ft.frames):
        out['problems'].append(f'{len(ft.frames)} rows, the old build_frames has {len(t_rows)}')
    K_old = _legacy_vivid_kpin(lcfg.roots.vivid_calib, fullres)
    K_new = ad.calib(keys[0].lift).K
    out.update(images=dict(n=n_img, equal=n_img_eq), scans=dict(n=n_scan, equal=n_scan_eq),
               K_equal_legacy_formula=bool(np.array_equal(K_old, K_new)))
    if not np.array_equal(K_old, K_new):
        out['problems'].append('K_pin differs from the legacy load_calibration')
    if 'K' in meta and not np.allclose(np.asarray(meta['K']), K_new, atol=1e-9, rtol=0):
        out['problems'].append('K differs from the pilot _meta K')
    out['ok'] = not out['problems']
    return out


def kitti_input_checks(sub: Subset, lcfg: A.RunConfig, sides: Any, keys: Sequence[A.PairKey],
                       meta: Mapping[str, Any]) -> Dict[str, Any]:
    """KITTI image / scan files (frame numbers of the pilot) and K against the pilot store."""
    ad = sides.adapter('kitti360')
    root = Path(lcfg.roots.kitti)
    name = ad.seq_name(sub.seq)
    ft = ad.frame_table(sub.seq)
    out: Dict[str, Any] = dict(seq=sub.seq, problems=[])
    n_img = n_img_eq = n_scan = n_scan_eq = 0
    for row in sorted({k.a.frame.idx for k in keys}):
        f = ad.frame_number(A.FrameRef('kitti360', sub.seq, row))
        n_img += 1
        n_img_eq += ft.frames[row].cam_path == str(root / 'data_2d_raw' / name / 'image_00' / 'data_rect' / f'{f:010d}.png')
    for row in sorted({k.b.frame.idx for k in keys}):
        f = ad.frame_number(A.FrameRef('kitti360', sub.seq, row))
        n_scan += 1
        n_scan_eq += ft.frames[row].scan_path == str(root / 'data_3d_raw' / name / 'velodyne_points' / 'data'
                                                     / f'{f:010d}.bin')
    K_new = ad.calib(keys[0].lift).K
    out.update(images=dict(n=n_img, equal=n_img_eq), scans=dict(n=n_scan, equal=n_scan_eq),
               K_equal_pilot=bool(np.allclose(np.asarray(meta['K']), K_new, atol=1e-9, rtol=0)),
               size_equal_pilot=list(meta['size']) == [ad.calib(keys[0].lift).W, ad.calib(keys[0].lift).H])
    if n_img_eq != n_img or n_scan_eq != n_scan:
        out['problems'].append(f'image/scan paths differ: {n_img - n_img_eq} images, {n_scan - n_scan_eq} scans')
    if not out['K_equal_pilot'] or not out['size_equal_pilot']:
        out['problems'].append('K or image size differs from the pilot store')
    out['ok'] = not out['problems']
    return out


def _render_job(job: Tuple[A.RunConfig, List[Tuple[str, str]]]) -> int:
    """Spawned render worker: ensure the depth npz of (frame id, depth variant id) items (no in-RAM LRU)."""
    lcfg, items = job
    from lc2rerun import render as R
    from lc2rerun.match import core
    sides = core._Sides(lcfg)
    for ref_s, vid in items:
        ref = A.FrameRef.parse(ref_s)
        R.ensure_cached(sides.adapter(ref.ds), ref, sides.depth_variant(ref, vid), Path(lcfg.roots.work))
    return len(items)


THREAD_VARS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')


def render_all(lcfg: A.RunConfig, items: Sequence[Tuple[str, str]], procs: int, log=_log) -> int:
    """Render the missing depth npz of items into lcfg's work root with `procs` spawned single-thread workers."""
    from lc2rerun import render as R
    from lc2rerun.match import core
    sides = core._Sides(lcfg)
    todo = []
    for ref_s, vid in sorted(set(items)):
        ref = A.FrameRef.parse(ref_s)
        if not R.cache_path(sides.adapter(ref.ds), ref, sides.depth_variant(ref, vid), Path(lcfg.roots.work)).exists():
            todo.append((ref_s, vid))
    if not todo:
        return 0
    log(f'{lcfg.protocol}: rendering {len(todo)} depth maps with {max(1, procs)} workers')
    if procs <= 1:
        return _render_job((lcfg, todo))
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    saved = {v: os.environ.get(v) for v in THREAD_VARS}
    os.environ.update({v: '1' for v in THREAD_VARS})
    try:
        chunks = [todo[i::procs * 4] for i in range(procs * 4)]
        with ProcessPoolExecutor(int(procs), mp_context=mp.get_context('spawn')) as pool:
            n = sum(f.result() for f in [pool.submit(_render_job, (lcfg, c)) for c in chunks if c])
    finally:
        for v, old in saved.items():
            if old is None:
                os.environ.pop(v, None)
            else:
                os.environ[v] = old
    return n


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# PnP on stored matches (spawn pool of match.pnp)
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def pnp_many(jobs: Sequence[Tuple[str, A.MatchRecord, Tuple[A.PnPConfig, ...]]], procs: int,
             log=_log, what: str = 'PnP') -> Dict[str, List[A.PnPResult]]:
    """{job id: [PnPResult per config]} with match.pnp.pnp_job on `procs` spawned workers (0 = in process)."""
    from concurrent.futures import as_completed
    from lc2rerun.match import pnp as P
    if not jobs:
        return {}
    os.environ.setdefault('LC2RERUN_NICE', '19')
    pool = P.make_pool(int(procs))
    out: Dict[str, List[A.PnPResult]] = {}
    t0 = time.time()
    try:
        futs = [pool.submit(P.pnp_job, j) for j in jobs]
        for i, f in enumerate(as_completed(futs) if procs > 0 else futs):
            k, res = f.result()
            out[k] = res
            if (i + 1) % 200 == 0:
                log(f'{what}: {i + 1}/{len(jobs)} ({time.time() - t0:.0f} s)')
    finally:
        pool.shutdown(wait=True)
    return out


def _res_dict(r: A.PnPResult, m: A.MatchRecord) -> Dict[str, Any]:
    st = A.conf_stats(m.conf)
    ratio = float(r.ratio) if r.ok else 0.0
    return dict(pnp_ok=bool(r.ok), inliers=int(r.inliers) if r.ok else 0, n_valid=int(r.n_valid), rho=ratio,
                r_hi=float(st['hi_conf_ratio']), s=ratio * float(st['hi_conf_ratio']),
                R=None if r.R is None else np.asarray(r.R, np.float64).tolist(),
                t=None if r.t is None else np.asarray(r.t, np.float64).reshape(3).tolist(), t_pnp=float(r.t_pnp))


def _eff(preset: str, ds: str) -> A.PnPConfig:
    from lc2rerun.match import pnp as P
    return P.effective_config(A.PNP_PRESETS[preset], ds)


def old_matches_hash(arrays: Mapping[str, np.ndarray]) -> str:
    """Content hash of the old-match arrays (the npz file bytes carry zip timestamps; this does not)."""
    return A.stable_hash({k: np.asarray(v) for k, v in arrays.items()}, 32)


def save_old_matches(path: Path, mrecs: Mapping[str, A.MatchRecord]) -> str:
    """The old stored matches of the R2 pairs in one npz (check reads them without the 0.4-1.2 GB pilot stores);
    returns the content hash."""
    from lc2rerun import store as S
    ids = sorted(mrecs)
    offs = np.cumsum([0] + [mrecs[i].n for i in ids]).astype(np.int64)
    cat = (lambda f, dt, shape: np.concatenate([np.asarray(getattr(mrecs[i], f), dt).reshape(shape) for i in ids])
           if ids else np.zeros((0,) + shape[1:], dt))
    arrays = dict(ids=np.array(ids, dtype=str), offsets=offs, mk_a=cat('mk_a', np.int16, (-1, 2)),
                  mk_b=cat('mk_b', np.int16, (-1, 2)), conf=cat('conf', np.float16, (-1,)),
                  d1=cat('d1', np.float32, (-1,)),
                  K=np.stack([np.asarray(mrecs[i].K, np.float64) for i in ids]) if ids else np.zeros((0, 3, 3)),
                  size_a=np.array([mrecs[i].size_a for i in ids], np.int32).reshape(-1, 2),
                  size_b=np.array([mrecs[i].size_b for i in ids], np.int32).reshape(-1, 2))
    S.save_atomic(arrays, Path(path))
    return old_matches_hash(arrays)


def load_old_matches(path: Path) -> Tuple[Dict[str, A.MatchRecord], str]:
    with np.load(str(path), allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    out = {}
    for j, i in enumerate(d['ids'].tolist()):
        s, e = int(d['offsets'][j]), int(d['offsets'][j + 1])
        out[str(i)] = A.MatchRecord(d['mk_a'][s:e], d['mk_b'][s:e], d['conf'][s:e], d['d1'][s:e], d['K'][j],
                                    tuple(int(v) for v in d['size_a'][j]), tuple(int(v) for v in d['size_b'][j]))
    return out, old_matches_hash(d)


def old_recompute(cfg: A.RunConfig, entries: Sequence[Mapping[str, Any]], mrecs: Mapping[str, A.MatchRecord],
                  content: str, procs: int, log=_log) -> Dict[str, Dict[str, Any]]:
    """Harness PnP (the entry's compare preset) on the OLD stored matches of every entry that has them; cached in
    work/regress/R2/old_recompute.json while match/pnp.py, api.py, cv2, numpy and old_matches.npz are unchanged."""
    import cv2
    from lc2rerun import store as S
    mh = S.module_hashes(S.package_root())
    todo = [e for e in entries if e['id'] in mrecs]
    ident = A.stable_hash(dict(api=mh.get('api.py'), pnp=mh.get('match/pnp.py'), cv2=cv2.__version__,
                               numpy=np.__version__, npz=content,
                               jobs=sorted((e['id'], e['compare']) for e in todo)), 16)
    path = r2_dir(cfg) / OLD_RECOMPUTE_FILE
    cached = S.load_or_bak(path) if path.exists() else None
    if cached and cached.get('ident') == ident:
        log(f'old-match PnP: {len(cached["results"])} cached results')
        return cached['results']
    jobs = [(e['id'], mrecs[e['id']], (_eff(e['compare'], subset_by_name(e['subset']).ds),)) for e in todo]
    log(f'old-match PnP: {len(jobs)} pairs on {procs} workers')
    res = pnp_many(jobs, procs, log, 'old-match PnP')
    out = {i: _res_dict(r[0], mrecs[i]) for i, r in res.items()}
    S.save_atomic(dict(ident=ident, created=time.time(), cv2=cv2.__version__, numpy=np.__version__, results=out), path)
    return out


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Comparisons (pure functions on plain dicts; tests drive them with synthetic records)
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def _pose_delta(a: Mapping[str, Any], b: Mapping[str, Any]) -> Tuple[float, float]:
    from lc2rerun.geometry import rot_err_deg
    dt = float(np.linalg.norm(np.asarray(a['t'], np.float64).reshape(3) - np.asarray(b['t'], np.float64).reshape(3)))
    return dt, rot_err_deg(np.asarray(a['R'], np.float64), np.asarray(b['R'], np.float64))


def stat_metrics(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """rows: dict(old=..., new=...) with pnp_ok, inliers, r_hi, s, R, t. Statistics of spec 15.6 against the old
    runs plus diagnostics."""
    n = len(rows)
    agree = [bool(r['new']['pnp_ok']) == bool(r['old']['pnp_ok']) for r in rows]
    both = [r for r in rows if r['new']['pnp_ok'] and r['old']['pnp_ok'] and (r['old'].get('inliers') or 0) > 0]
    ratio = [r['new']['inliers'] / r['old']['inliers'] for r in both]
    drhi = [abs(r['new']['r_hi'] - r['old']['r_hi']) for r in rows
            if r['old'].get('r_hi') is not None and r['new'].get('r_hi') is not None]
    ds = [abs(r['new']['s'] - r['old']['s']) for r in rows if r['old'].get('s') is not None]
    pose = [r for r in both if r['old'].get('R') is not None and r['old'].get('t') is not None
            and r['new'].get('R') is not None and r['old']['s'] >= S_POSE]
    dts, drs = [], []
    for r in pose:
        dt, dr = _pose_delta(r['new'], r['old'])
        dts.append(dt)
        drs.append(dr)
    # 2026-10-18: the GT-free agreement on the same-timestamp pairs (the population of the twin reference) and the
    # GT accuracy of both runs on the whole stratum (R2.pose / R2.pose_gt)
    st = [(dt, dr) for r, dt, dr in zip(pose, dts, drs) if r.get('same_ts')]
    gt = [r['gt'] for r in pose if r.get('gt')]
    cb = [g for g in gt if g['old_correct'] and g['new_correct']]
    nv = [r['new']['n_valid'] / r['old']['n_valid'] for r in both if r['old'].get('n_valid') and r['new'].get('n_valid')]
    return dict(n=n, pnp_ok_agree=float(np.mean(agree)) if agree else None, n_pnp_ok_old=sum(bool(r['old']['pnp_ok']) for r in rows),
                n_pnp_ok_new=sum(bool(r['new']['pnp_ok']) for r in rows), n_both_ok=len(both),
                eta_ratio_median=_med(ratio), eta_ratio_p10=_pct(ratio, 10), eta_ratio_p90=_pct(ratio, 90),
                d_rhi_median=_med(drhi), d_rhi_p90=_pct(drhi, 90), n_rhi=len(drhi),
                d_s_median=_med(ds), d_s_p90=_pct(ds, 90), n_s=len(ds),
                d_s_signed_median=_med([r['new']['s'] - r['old']['s'] for r in rows if r['old'].get('s') is not None]),
                n_valid_ratio_median=_med(nv),
                n_pose=len(pose), pose_dt_median=_med(dts), pose_dt_p90=_pct(dts, 90), pose_dr_median=_med(drs),
                pose_dr_p90=_pct(drs, 90),
                n_pose_st=len(st), pose_st_dt_median=_med([x[0] for x in st]), pose_st_dr_median=_med([x[1] for x in st]),
                n_pose_gt=len(gt), gt_correct_agree=float(np.mean([g['old_correct'] == g['new_correct'] for g in gt]))
                if gt else None, n_gt_old_correct=sum(g['old_correct'] for g in gt),
                n_gt_new_correct=sum(g['new_correct'] for g in gt), n_gt_both_correct=len(cb),
                rte_old_median_cb=_med([g['rte_old'] for g in cb]), rte_new_median_cb=_med([g['rte_new'] for g in cb]),
                rre_old_median_cb=_med([g['rre_old'] for g in cb]), rre_new_median_cb=_med([g['rre_new'] for g in cb]),
                d_rte_median=None if not cb else _med([g['rte_new'] for g in cb]) - _med([g['rte_old'] for g in cb]),
                d_rre_median=None if not cb else _med([g['rre_new'] for g in cb]) - _med([g['rre_old'] for g in cb]))


def _crit(cid: str, ok: Optional[bool], value: Any, threshold: Any, n: Optional[int], blocking: bool,
          note: str = '') -> Dict[str, Any]:
    status = ('pass' if ok else 'fail') if blocking else 'info'
    return dict(id=cid, status=status, ok=ok, blocking=bool(blocking), value=value, threshold=threshold, n=n,
                note=note)


def stat_criteria(overall: Mapping[str, Any], by_subset: Mapping[str, Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """R2.stat.* and R2.pose.* criteria: overall always blocking; a subset blocks with >= MIN_N_STAT pairs (stat)
    or >= MIN_N_POSE_SUBSET pose pairs (pose); the overall pose criteria need >= MIN_N_POSE pairs."""
    out = []
    T = THRESH
    for scope, m in [('overall', overall)] + sorted(by_subset.items()):
        tag = '' if scope == 'overall' else f'/{scope}'
        blk = scope == 'overall' or m['n'] >= MIN_N_STAT
        v = m['pnp_ok_agree']
        out.append(_crit(f'R2.stat.pnp_ok{tag}', v is not None and v >= T['pnp_ok_agree'], v,
                         f'>= {T["pnp_ok_agree"]}', m['n'], blk))
        v = m['eta_ratio_median']
        out.append(_crit(f'R2.stat.eta_ratio{tag}', v is not None and T['eta_ratio_lo'] <= v <= T['eta_ratio_hi'], v,
                         f'[{T["eta_ratio_lo"]}, {T["eta_ratio_hi"]}]', m['n_both_ok'], blk))
        v = m['d_rhi_median']
        out.append(_crit(f'R2.stat.d_rhi{tag}', v is not None and v <= T['d_rhi'], v, f'<= {T["d_rhi"]}', m['n_rhi'], blk))
        v = m['d_s_median']
        out.append(_crit(f'R2.stat.d_s{tag}', v is not None and v <= T['d_s'], v, f'<= {T["d_s"]}', m['n_s'], blk))
        def blocks(n, what):
            if scope == 'overall':
                return True, n >= MIN_N_POSE, ('' if n >= MIN_N_POSE else f'needs >= {MIN_N_POSE} {what}')
            return n >= MIN_N_POSE_SUBSET, True, ''

        # GT-free agreement on the same-timestamp pose pairs (the twin reference's population); pooled reference,
        # so blocking overall only (module docstring)
        n = m.get('n_pose_st') or 0
        pblk, enough, note = blocks(n, 'same-timestamp pose pairs')
        if scope != 'overall':
            pblk, note = False, 'information: the twin reference is pooled'
        v = m.get('pose_st_dt_median')
        out.append(_crit(f'R2.pose.t{tag}', enough and v is not None and v <= T['pose_t_m'], v, f'<= {T["pose_t_m"]} m',
                         n, pblk, note))
        v = m.get('pose_st_dr_median')
        out.append(_crit(f'R2.pose.R{tag}', enough and v is not None and v <= T['pose_r_deg'], v,
                         f'<= {T["pose_r_deg"]} deg', n, pblk, note))
        # accuracy against the GT on the whole pose stratum
        n = m.get('n_pose_gt') or 0
        pblk, enough, note = blocks(n, 'pose pairs with GT')
        v = m.get('gt_correct_agree')
        out.append(_crit(f'R2.pose_gt.agree{tag}', enough and v is not None and v >= GT_TOL['correct_agree'], v,
                         f'>= {GT_TOL["correct_agree"]}', n, pblk, note))
        n = m.get('n_gt_both_correct') or 0
        pblk, enough, note = blocks(n, 'pairs correct in both runs')
        v = m.get('d_rte_median')
        out.append(_crit(f'R2.pose_gt.rte{tag}', enough and v is not None and v <= GT_TOL['d_rte_median_m'], v,
                         f'<= {GT_TOL["d_rte_median_m"]} m', n, pblk, note))
        v = m.get('d_rre_median')
        out.append(_crit(f'R2.pose_gt.rre{tag}', enough and v is not None and v <= GT_TOL['d_rre_median_deg'], v,
                         f'<= {GT_TOL["d_rre_median_deg"]} deg', n, pblk, note))
        # the first run's blocking criterion (whole stratum, GT-free), kept as information
        out.append(_crit(f'R2.pose_all.t{tag}', None, m['pose_dt_median'], f'(was <= {T["pose_t_m"]} m)', m['n_pose'],
                         False, 'information since 2026-10-18'))
        out.append(_crit(f'R2.pose_all.R{tag}', None, m['pose_dr_median'], '(was <= 0.52 deg)', m['n_pose'], False,
                         'information since 2026-10-18'))
    return out


class _GTLookup:
    """Pose errors of the old and the new estimate against the GT of the entry's legacy profile, with the correct
    L->C convention (T_gt = inv(T_w_a) T_w_b) whatever the profile's eval.l2c_gt (R2.pose_gt, 2026-10-18)."""

    def __init__(self, lcfgs):
        self.lcfgs, self.ads, self.gts = lcfgs, {}, {}

    def _gt(self, p, ds, seq):
        from lc2rerun.datasets import get_adapter
        if (p, ds) not in self.ads:
            self.ads[(p, ds)] = get_adapter(ds, self.lcfgs[p])
        if (p, ds, seq) not in self.gts:
            self.gts[(p, ds, seq)] = self.ads[(p, ds)].gt_table(seq)
        return self.gts[(p, ds, seq)]

    def errors(self, e, new):
        import dataclasses
        from lc2rerun import geometry as G
        old = e['old']
        if not (new.get('pnp_ok') and new.get('R') is not None and old.get('pnp_ok') and old.get('R') is not None):
            return None
        cfg = self.lcfgs[e['profile']]
        if cfg.eval.l2c_gt != 'correct':
            cfg = dataclasses.replace(cfg, eval=dataclasses.replace(cfg.eval, l2c_gt='correct'))
        key = A.PairKey.parse(e['key'])
        try:
            Tg = G.gt_for_pass(cfg, key, e['direction'], self._gt(e['profile'], e['ds'], key.a.frame.seq),
                               self._gt(e['profile'], e['ds'], key.b.frame.seq), allow_outside=True)[0]
        except Exception:  # noqa: BLE001 - a row without GT under the profile's rules is left out (counted)
            return None
        if Tg is None:
            return None
        ro, qo = G.pose_errors(np.asarray(old['R'], np.float64), np.asarray(old['t'], np.float64), Tg)
        rn, qn = G.pose_errors(np.asarray(new['R'], np.float64), np.asarray(new['t'], np.float64), Tg)
        ok = lambda rte, rre: bool(rte < GT_CORRECT[0] and rre < GT_CORRECT[1])  # noqa: E731
        return dict(rte_old=ro, rre_old=qo, rte_new=rn, rre_new=qn, old_correct=ok(ro, qo), new_correct=ok(rn, qn))


def old_pnp_metrics(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """rows: dict(old=old record, rec=harness PnP on the old matches). Exact parts and quantisation-limited parts."""
    n = len(rows)
    ok_eq = sum(bool(r['old']['pnp_ok']) == bool(r['rec']['pnp_ok']) for r in rows)
    both = [r for r in rows if r['old']['pnp_ok'] and r['rec']['pnp_ok']]
    nv = [r for r in both if r['old'].get('n_valid') is not None]
    nv_eq = sum(int(r['old']['n_valid']) == int(r['rec']['n_valid']) for r in nv)
    rh = [r for r in rows if r['old'].get('r_hi') is not None]
    rh_eq = sum(float(r['old']['r_hi']) == float(r['rec']['r_hi']) for r in rh)
    eta_rel = [abs(r['rec']['inliers'] - r['old']['inliers']) / r['old']['inliers'] for r in both if r['old']['inliers']]
    eta_eq = sum(r['rec']['inliers'] == r['old']['inliers'] for r in both)
    pose = [r for r in both if r['old'].get('R') is not None and r['rec'].get('R') is not None]
    dts, drs, acc_t, acc_r = [], [], [], []
    for r in pose:
        dt, dr = _pose_delta(r['rec'], r['old'])
        dts.append(dt)
        drs.append(dr)
        if (r['old'].get('s') or 0.0) >= S_POSE:          # poses the old run accepted (well determined)
            acc_t.append(dt)
            acc_r.append(dr)
    return dict(n=n, pnp_ok_equal=ok_eq, n_both_ok=len(both), n_valid_n=len(nv), n_valid_equal=nv_eq, r_hi_n=len(rh),
                r_hi_equal=rh_eq, eta_equal=eta_eq, eta_rel_median=_med(eta_rel), eta_rel_p95=_pct(eta_rel, 95),
                eta_rel_max=max(eta_rel) if eta_rel else None,
                eta_abs_max=max((abs(r['rec']['inliers'] - r['old']['inliers']) for r in both), default=None),
                n_pose=len(pose), t_median_m=_med(dts), t_p95_m=_pct(dts, 95), t_max_m=max(dts) if dts else None,
                r_median_deg=_med(drs), r_p95_deg=_pct(drs, 95), r_max_deg=max(drs) if drs else None,
                n_pose_accepted=len(acc_t), t_accepted_median_m=_med(acc_t), t_accepted_max_m=max(acc_t) if acc_t else None,
                r_accepted_median_deg=_med(acc_r), r_accepted_max_deg=max(acc_r) if acc_r else None)


def old_pnp_criteria(m: Mapping[str, Any]) -> List[Dict[str, Any]]:
    T = OLD_TOL
    have = m['n'] > 0
    return [
        _crit('R2.old_pnp.pnp_ok', have and m['pnp_ok_equal'] == m['n'], m['pnp_ok_equal'], f'== n ({m["n"]})', m['n'],
              True, 'exact'),
        _crit('R2.old_pnp.n_valid', have and m['n_valid_n'] > 0 and m['n_valid_equal'] == m['n_valid_n'],
              m['n_valid_equal'], f'== {m["n_valid_n"]}', m['n_valid_n'], True, 'exact: the old d1 is stored'),
        _crit('R2.old_pnp.r_hi', have and m['r_hi_n'] > 0 and m['r_hi_equal'] == m['r_hi_n'], m['r_hi_equal'],
              f'== {m["r_hi_n"]}', m['r_hi_n'], True, 'exact: float16 stored vs float32 old confidences'),
        _crit('R2.old_pnp.eta', have and m['eta_rel_median'] is not None and m['eta_rel_median'] <= T['eta_rel_median']
              and m['eta_rel_p95'] <= T['eta_rel_p95'], dict(median=m['eta_rel_median'], p95=m['eta_rel_p95']),
              f'median <= {T["eta_rel_median"]}, p95 <= {T["eta_rel_p95"]}', m['n_both_ok'], True,
              'old eta came from float matches; the x16 store moves points by <= 1/32 px'),
        _crit('R2.old_pnp.pose', have and m['t_median_m'] is not None and m['t_median_m'] <= T['t_median_m']
              and m['r_median_deg'] <= T['r_median_deg'], dict(t_median_m=m['t_median_m'], r_median_deg=m['r_median_deg']),
              f'median dt <= {T["t_median_m"]} m, median dR <= {T["r_median_deg"]} deg', m['n_pose'], True),
    ]


def exact_mismatch(rec: A.PairRecord, res: A.PnPResult, m: A.MatchRecord) -> List[str]:
    """Fields where the match-time record differs from cap30 recomputed on its stored matches."""
    bad = []
    st = A.conf_stats(m.conf)
    ratio = float(res.ratio) if res.ok else 0.0
    want = dict(pnp_ok=bool(res.ok), inliers=int(res.inliers) if res.ok else 0, n_valid=int(res.n_valid), ratio=ratio,
                n_matches=m.n, mconf_mean=st['mconf_mean'], mconf_p90=st['mconf_p90'], hi_conf_ratio=st['hi_conf_ratio'],
                s=ratio * st['hi_conf_ratio'], coverage=float(res.coverage))
    for k, v in want.items():
        if getattr(rec, k) != v:
            bad.append(k)
    for k, v in (('R', res.R), ('t', res.t)):
        r = getattr(rec, k)
        if (r is None) != (v is None) or (r is not None and not np.array_equal(np.asarray(r), np.asarray(v))):
            bad.append(k)
    return bad


ENV_KEYS = ('gpu', 'torch', 'torch_cuda', 'cudnn', 'cv2_runtime', 'numpy', 'python')


def reseed_compare(m1: Optional[A.MatchRecord], m2: Optional[A.MatchRecord]) -> Optional[List[str]]:
    """None when either side is missing; else the arrays that differ (empty = identical matches)."""
    if m1 is None or m2 is None:
        return None
    bad = [f for f in ('mk_a', 'mk_b', 'conf', 'd1', 'K') if not np.array_equal(getattr(m1, f), getattr(m2, f))]
    if tuple(m1.size_a) != tuple(m2.size_a) or tuple(m1.size_b) != tuple(m2.size_b):
        bad.append('size')
    return bad


def r2_dep_hashes(current: Mapping[str, str]) -> Dict[str, str]:
    from lc2rerun.regress.gates import dep_hashes
    return {k: v for k, v in dep_hashes('R2', current).items() if k not in EXCLUDE_DEP}


def header_problems(h: A.ChunkHeader, want_mods: Mapping[str, str], want_ext: Mapping[str, str],
                    want_cfg: str, fake: bool) -> List[str]:
    """Why a chunk cannot certify the current matching core (empty = fine)."""
    out = []
    if bool(h.fake) != bool(fake):
        out.append('fake chunk' if h.fake else 'not a fake chunk')
    if not fake and h.matcher_id != MATCHER:
        out.append(f'matcher {h.matcher_id}')
    mods = _r2_mods(h.module_hashes)
    diff = sorted(k for k in set(want_mods) | set(mods) if want_mods.get(k) != mods.get(k))
    if diff:
        out.append(f'module hashes differ: {diff[:8]}')
    if not fake:
        ed = sorted(k for k in set(want_ext) | set(h.external_hashes) if want_ext.get(k) != h.external_hashes.get(k))
        if ed:
            out.append(f'external hashes differ: {ed}')
    if h.config_hash != want_cfg:
        out.append(f'config hash {h.config_hash} != plan {want_cfg}')
    return out


def _r2_mods(mods: Mapping[str, str]) -> Dict[str, str]:
    """The R2 dependency modules among a chunk's module hashes (a module that exists only there also counts)."""
    import fnmatch
    pats = A.GATE_DEPS['R2']
    return {p: h for p, h in mods.items() if p not in EXCLUDE_DEP and any(fnmatch.fnmatch(p, q) for q in pats)}


def overall_status(checks: Sequence[Mapping[str, Any]]) -> Tuple[str, List[str]]:
    failing = [c['id'] for c in checks if c.get('blocking') and c.get('status') != 'pass']
    return ('fail' if failing or not checks else 'pass'), failing


def old_vs_old(entries: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Two old runs of one matcher input among the R2 entries (a C->L pair and the L->C pair with query and candidate
    swapped share a PairKey; so may a repro pair and a pilot pair): the R2 statistics between the two unseeded old
    records (information only)."""
    by_key: Dict[str, List[Mapping[str, Any]]] = collections.defaultdict(list)
    for e in entries:
        by_key[e['key']].append(e)
    rows = [dict(subset=es[0]['subset'], old=es[0]['old'], new=es[1]['old'], ids=[es[0]['id'], es[1]['id']])
            for es in by_key.values() if len(es) >= 2]
    return dict(n_keys=len(rows), ids=[r['ids'] for r in rows], metrics=stat_metrics(rows) if rows else None)


def twin_rows(cands: Sequence[Mapping[str, Any]], subset: str) -> List[Dict[str, Any]]:
    """Every matcher input a pilot store holds twice (C->L query q / candidate c and L->C query c / candidate q both
    call matcher(img_q, depth_c)): two independent unseeded runs of the old pipeline on one input."""
    by_in: Dict[Tuple[int, int], List[Mapping[str, Any]]] = collections.defaultdict(list)
    for c in cands:
        a, b = (c['q_row'], c['c_row']) if c['direction'] == 'c2l' else (c['c_row'], c['q_row'])
        by_in[(a, b)].append(c)
    return [dict(subset=subset, old=v[0]['old'], new=v[1]['old'], same_ts=bool(v[0]['same_ts']))
            for v in by_in.values() if len(v) == 2 and v[0]['direction'] != v[1]['direction']]


def twin_reference(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """The old pipeline's own run-to-run spread on its twin pairs: the R2 statistics with one old run in the role of
    'new' (what a faithful but differently sampled reproduction can be expected to show; information only)."""
    if not rows:
        return dict(n=0, metrics=None, by_subset={})
    subs = sorted({r['subset'] for r in rows})
    return dict(n=len(rows), metrics=stat_metrics(rows), by_subset={x: stat_metrics([r for r in rows if r['subset'] == x])
                                                                       for x in subs},
                same_ts=stat_metrics([r for r in rows if r['same_ts']]) if any(r['same_ts'] for r in rows) else None)


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# prepare
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def prepare(cfg: A.RunConfig, *, shards: int = 1, procs: int = 6, recompute_old: bool = True,
            log=_log) -> Dict[str, Any]:
    """Draw the R2 pairs, write one plan per legacy profile (+ re-seed plans), render their depth, run the input
    checks and the old-match PnP, and write work/regress/R2/pairs.json, old_matches.npz and commands.txt."""
    from lc2rerun import render as R
    from lc2rerun import store as S
    from lc2rerun.config import config_hash
    from lc2rerun.match import core
    from lc2rerun.regress.gates import current_hashes
    t0 = time.time()
    mods0 = r2_dep_hashes(current_hashes())            # the code the renders and input checks below run under
    d = r2_dir(cfg)
    d.mkdir(parents=True, exist_ok=True)
    hc = _hash_cache(cfg)
    lcfgs = {p: legacy_cfg(cfg, p) for p in PROFILES}
    for p, lc in lcfgs.items():
        if not lc.matching.seed_per_pair or lc.matching.matcher != MATCHER:
            raise A.ConfigError(f'old:{p}: R2 needs matching.matcher {MATCHER} with seed_per_pair true')
    sides = {p: core._Sides(lc) for p, lc in lcfgs.items()}
    entries: List[Dict[str, Any]] = []
    mrecs: Dict[str, A.MatchRecord] = {}
    subsets: Dict[str, Any] = {}
    keys_of: Dict[str, Dict[str, A.PairKey]] = {p: {} for p in PROFILES}
    twins: List[Dict[str, Any]] = []
    for sub in SUBSETS:
        lc = lcfgs[sub.profile]
        ad = sides[sub.profile].adapter(sub.ds)
        src = sources(sub, lc.roots)
        miss = [str(v) for v in src.values() if not Path(v).exists()]
        if miss:
            raise A.ProvenanceError(f'R2 subset {sub.name}: missing sources {miss}')
        log(f'{sub.name}: reading {", ".join(Path(v).name for v in src.values())}')
        cands, getter, meta = candidates(sub, lc.roots, ad)
        if sub.kind in ('kitti_pilot', 'vivid_pilot'):
            twins += twin_rows(cands, sub.name)
        pick = draw(cands, sub.n, np.random.default_rng(subset_seed(sub.name)))
        sub_entries = []
        for i in pick:
            c = cands[i]
            k = key_for(lc, sides[sub.profile], sub.ds, sub.seq, c['direction'], c['q_row'], c['c_row'])
            eid = f'{sub.name}/{c["direction"]}/{c["q_row"]}/{c["c_row"]}'
            e = dict(id=eid, subset=sub.name, profile=sub.profile, ds=sub.ds, seq=sub.seq, key=k.key_str(),
                     seed=k.seed(), direction=c['direction'], query_row=c['q_row'], cand_row=c['c_row'],
                     a_row=k.a.frame.idx, b_row=k.b.frame.idx, selected=bool(c['selected']),
                     same_ts=bool(c['same_ts']), compare=sub.compare, old=c['old'], old_source=c['old_source'],
                     old_matches=getter is not None,
                     **{x: c[x] for x in ('q_frame', 'c_frame', 'q_local', 'c_local', 'selected_by') if x in c})
            if getter is not None:
                mrecs[eid] = getter(c)
            sub_entries.append(e)
            keys_of[sub.profile][k.key_str()] = k
        entries += sub_entries
        es = sub_entries
        subsets[sub.name] = dict(
            profile=sub.profile, ds=sub.ds, seq=sub.seq, kind=sub.kind, compare=sub.compare, spec_item=sub.spec_item,
            n_target=sub.n, n_available=len(cands), n_selected_available=sum(c['selected'] for c in cands),
            n_accepted_available=sum(c['old']['pnp_ok'] and c['old']['s'] >= S_POSE for c in cands),
            n_drawn=len(es), n_selected=sum(e['selected'] for e in es), n_same_ts=sum(e['same_ts'] for e in es),
            n_pose_stratum=sum(e['old']['pnp_ok'] and e['old']['s'] >= S_POSE and e['old']['R'] is not None for e in es),
            n_old_pnp_ok=sum(e['old']['pnp_ok'] for e in es), directions=dict(collections.Counter(e['direction'] for e in es)),
            seed=subset_seed(sub.name), sources={k: _file_id(v, hc) for k, v in src.items()},
            meta={k: v for k, v in meta.items() if k != 'K'}, rule='every accepted old pose (pnp_ok, s >= 0.20) up to n/2, '
            'then half selected / half non-selected, uniform without replacement' if sub.n else 'every pair')
        del cands, getter, meta
        log(f'{sub.name}: {len(es)} pairs ({subsets[sub.name]["n_selected"]} selected, '
            f'{subsets[sub.name]["n_pose_stratum"]} in the pose stratum) of {subsets[sub.name]["n_available"]}')
    hc.save()
    # plans
    plans: Dict[str, Any] = {}
    for p in PROFILES:
        keys = list(keys_of[p].values())
        per_sub = collections.Counter(e['subset'] for e in entries if e['profile'] == p)
        n_entries = sum(per_sub.values())
        dirs_of, subs_of = collections.defaultdict(set), collections.defaultdict(set)
        for e in entries:
            if e['profile'] == p:
                dirs_of[e['key']].add(e['direction'])
                subs_of[e['key']].add(e['subset'])
        pid = write_plan(lcfgs[p], keys, shards, dict(
            created_by='regress/check_r2.py prepare', kind='R2 main', per_subset={f'R2/{k}': v for k, v in per_sub.items()},
            shared_by_both_directions=sum(len(v) > 1 for v in dirs_of.values()),
            shared_by_several_subsets=sum(len(v) > 1 for v in subs_of.values())))
        plans[p] = dict(plan_id=pid, n_keys=len(keys), n_entries=n_entries, config_hash=config_hash(lcfgs[p]),
                        datasets=sorted({k.a.frame.ds for k in keys}), overrides=profile_overrides(cfg, p),
                        config_file=f'configs/old/{p}.yaml')
        log(f'old:{p}: plan {pid} with {len(keys)} keys')
    # re-seed plans: a few keys per pilot profile, matched again into a second store with the same seeds
    reseed: Dict[str, Any] = dict(store=str(reseed_store(cfg)), plans={}, keys={})
    for p in RESEED_PROFILES:
        ks = sorted(keys_of[p])
        rng = np.random.default_rng(subset_seed(f'reseed/{p}'))
        pick = sorted(ks[int(i)] for i in rng.choice(len(ks), min(RESEED_N, len(ks)), replace=False))
        lc_r = legacy_cfg(cfg, p, store=str(reseed_store(cfg)))
        pid = write_plan(lc_r, [keys_of[p][k] for k in pick], 1, dict(created_by='regress/check_r2.py prepare',
                                                                       kind='R2 re-seed', main_plan=plans[p]['plan_id']))
        reseed['plans'][p] = dict(plan_id=pid, overrides=profile_overrides(cfg, p, str(reseed_store(cfg))),
                                  config_hash=config_hash(lc_r))
        reseed['keys'][p] = pick
    # depth renders (the bundles and the d1 check need them) and input checks
    inputs: Dict[str, Any] = dict(subsets={}, problems=[])
    for p in PROFILES:
        items = [(k.b.frame.id(), k.lift) for k in keys_of[p].values()]
        render_all(lcfgs[p], items, procs, log)
    R.clear_lru()
    for sub in SUBSETS:
        es = [e for e in entries if e['subset'] == sub.name]
        keys = [keys_of[sub.profile][e['key']] for e in es]
        sd = sides[sub.profile]
        meta = dict(K=None, size=None)
        if sub.kind in ('kitti_pilot', 'vivid_pilot'):
            m0 = mrecs[es[0]['id']]
            meta = dict(K=np.asarray(m0.K).tolist(), size=list(m0.size_a))
        if sub.kind == 'vivid_pilot':
            fr = json.loads(Path(sources(sub, cfg.roots)['frames']).read_text())
            meta.update(dt_offset=float(fr['dt_offset']), use_fullres=bool(fr['use_fullres']))
        if sub.ds == 'kitti360':
            rep = kitti_input_checks(sub, lcfgs[sub.profile], sd, keys, meta)
        else:
            rep = vivid_input_checks(sub, lcfgs[sub.profile], sd, keys,
                                     {k: v for k, v in meta.items() if v is not None})
        if sub.kind == 'repro':
            dv_same = {k.lift for k in keys} <= {keys_of['pilot'][e['key']].lift for e in entries
                                                   if e['subset'] == 'vivid_city_day2'}
            rep['depth'] = dict(note='same depth variant as vivid_city_day2, whose d1 check covers the refill cache '
                                     'these pairs were matched on', same_variant=bool(dv_same))
            if not dv_same:
                rep['problems'].append('repro depth variant differs from the pilot city_day2 variant')
            src_meta = subsets[sub.name]['meta']
            if src_meta.get('problems'):
                rep['problems'] += list(src_meta['problems'])
        if sub.kind in ('kitti_pilot', 'vivid_pilot'):
            tot = collections.Counter()
            bad_pairs = []
            for e, k in zip(es, keys):
                dm = sd.depth(k.b.frame, k.lift)
                r = d1_consistency(mrecs[e['id']].mk_b, mrecs[e['id']].d1, dm)
                tot.update(r)
                if r['strict_equal'] != r['strict'] or r['ambiguous_consistent'] != r['ambiguous']:
                    bad_pairs.append(dict(id=e['id'], **r))
            rep['d1'] = dict(tot, pairs=len(es), pairs_inconsistent=len(bad_pairs), examples=bad_pairs[:5])
            if bad_pairs:
                rep['problems'].append(f'd1: {len(bad_pairs)} of {len(es)} pairs read another depth than the old run')
            R.clear_lru()
        rep['ok'] = not rep['problems']
        inputs['subsets'][sub.name] = rep
        if not rep['ok']:
            inputs['problems'] += [f'{sub.name}: {x}' for x in rep['problems'][:10]]
        log(f'{sub.name}: inputs {"ok" if rep["ok"] else "PROBLEMS " + "; ".join(rep["problems"][:3])}'
            + (f' (d1 strict {rep["d1"]["strict_equal"]}/{rep["d1"]["strict"]}, ambiguous '
               f'{rep["d1"]["ambiguous_consistent"]}/{rep["d1"]["ambiguous"]})' if 'd1' in rep else ''))
    inputs['ok'] = not inputs['problems']
    # old matches + old-match PnP
    npz = d / OLD_MATCHES_FILE
    content = save_old_matches(npz, mrecs)
    old_rep: Dict[str, Any] = dict(file=str(npz), sha256=S.sha256_file(npz), content_hash=content, n=len(mrecs))
    if recompute_old:
        res = old_recompute(cfg, entries, mrecs, content, procs, log)
        rows = [dict(old=e['old'], rec=res[e['id']]) for e in entries if e['id'] in res]
        m = old_pnp_metrics(rows)
        old_rep.update(metrics=m, by_subset={s.name: old_pnp_metrics([dict(old=e['old'], rec=res[e['id']]) for e in entries
                                                                      if e['subset'] == s.name and e['id'] in res])
                                             for s in SUBSETS if any(e['subset'] == s.name and e['id'] in res
                                                                     for e in entries)},
                       criteria=old_pnp_criteria(m))
    mods1 = r2_dep_hashes(current_hashes())
    if mods1 != mods0:
        ch = sorted(k for k in set(mods0) | set(mods1) if mods0.get(k) != mods1.get(k))
        inputs['problems'].append(f'R2 modules changed while prepare ran: {ch}; re-run prepare')
        inputs['ok'] = False
    out = dict(format=FORMAT, created=time.time(), module_hashes=mods0, seed=SEED,
               s_pose=S_POSE, thresholds=THRESH, old_tolerances=OLD_TOL,
               r2_work=str(r2_work(cfg)), profiles=plans, reseed=reseed, subsets=subsets, inputs=inputs,
               old_matches=old_rep, old_vs_old=dict(drawn=old_vs_old(entries), twins=twin_reference(twins)), n_entries=len(entries), n_keys=sum(p['n_keys'] for p in plans.values()),
               datasets_with_pairs=sorted({s.ds for s in SUBSETS}), datasets_without_pairs=dict(NOT_COVERED),
               entries=entries)
    out['commands'] = commands(cfg, out)
    S.save_atomic(out, d / PAIRS_FILE)
    S.save_atomic('\n'.join(out['commands']['colab'] + [''] + out['commands']['local']) + '\n', d / COMMANDS_FILE)
    log(f'prepared {len(entries)} pairs / {out["n_keys"]} keys in {time.time() - t0:.0f} s -> {d / PAIRS_FILE}')
    return out


def commands(cfg: A.RunConfig, pj: Mapping[str, Any], out_dir: str = '<BUNDLES>', stage: str = '<STAGE>') -> Dict[str, List[str]]:
    """Exact command lines: bundles (local CPU), matching on the Colab VM, merge and check (local)."""
    root = 'cd /path/to/lc2pp'
    rr = 'python3 -m lc2rerun.cli'
    w = pj['r2_work']
    ds_of = {p: v['datasets'] for p, v in pj['profiles'].items()}
    colab = ['# R2 GPU matching. Local (CPU): bundles of the R2 plans (+ the code bundle as for any Colab run)', root]
    for p, v in pj['profiles'].items():
        for ds in ds_of[p]:
            colab.append(f'CUDA_VISIBLE_DEVICES= nice -n 19 {rr} bundle-for-colab --dataset {ds} --plan {v["plan_id"]} '
                         f'--out {out_dir}/r2_{p} {_cli_args(cfg, p)}')
    for p, v in pj['reseed']['plans'].items():
        for ds in ds_of[p]:
            colab.append(f'CUDA_VISIBLE_DEVICES= nice -n 19 {rr} bundle-for-colab --dataset {ds} --plan {v["plan_id"]} '
                         f'--out {out_dir}/r2_{p}_reseed {_cli_args(cfg, p, pj["reseed"]["store"])}')
    colab.append(f'CUDA_VISIBLE_DEVICES= nice -n 19 {rr} bundle-for-colab --dataset code --out {out_dir} '
                 f'--config configs/base.yaml')
    colab += ['# Colab VM: assemble + setup the code bundle first, then every R2 bundle '
              '(python3 -m lc2rerun.tools.bundle assemble DIR && python3 -m lc2rerun.tools.bundle setup DIR), then:',
              root]
    for p, v in pj['profiles'].items():
        colab.append(f'{rr} match --plan {v["plan_id"]} --shard 0/1 {_cli_args(cfg, p, host="colab")}')
    for p, v in pj['reseed']['plans'].items():
        colab.append(f'{rr} match --plan {v["plan_id"]} --shard 0/1 '
                     f'{_cli_args(cfg, p, pj["reseed"]["store"], host="colab")}')
    rel = w.lstrip('/')
    colab.append(f'tar -C / -cf /content/r2_stores.tar {rel}/store {rel}/{RESEED_STORE}   # copy back to this host')
    local = ['# Local, after the VM: unpack the stores into a staging tree and merge them (rr merge --from)', root,
             f'mkdir -p {stage} && tar -C {stage} -xf r2_stores.tar']
    for p in pj['profiles']:
        local.append(f'CUDA_VISIBLE_DEVICES= nice -n 19 {rr} merge --from {stage}/{rel}/store/_legacy/{p} '
                     f'{_cli_args(cfg, p)}')
    for p in pj['reseed']['plans']:
        local.append(f'CUDA_VISIBLE_DEVICES= nice -n 19 {rr} merge --from {stage}/{rel}/{RESEED_STORE}/_legacy/{p} '
                     f'{_cli_args(cfg, p, pj["reseed"]["store"])}')
    local += ['CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 nice -n 19 python3 -m lc2rerun.regress.check_r2 check '
              '--config configs/base.yaml --procs 8',
              '# the gate record: any protocol-new config with the run\'s datasets and data roots (base.yaml covers '
              'protocol_20261017.yaml, which validates only once its VIVID alignment file exists)',
              f'CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 nice -n 19 {rr} regress --gate R2 --config configs/base.yaml']
    return dict(colab=colab, local=local)


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# check
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def _fail_report(reason: str, **kw: Any) -> Dict[str, Any]:
    checks = [_crit('R2.prepared' if 'prepare' in reason else 'R2.complete', False, None, None, None, True, reason)]
    return dict(status='fail', reason=reason, checks=checks, failing=[checks[0]['id']], **kw)


def check(cfg: A.RunConfig, *, fake: bool = False, procs: int = 6, log=_log) -> Dict[str, Any]:
    """Compare the R2 stores with pairs.json (see the module docstring). Returns the report (status pass | fail)."""
    from lc2rerun import store as S
    from lc2rerun.config import config_hash
    t0 = time.time()
    d = r2_dir(cfg)
    pj = S.load_or_bak(d / PAIRS_FILE) if (d / PAIRS_FILE).exists() else None
    if pj is None or pj.get('format') != FORMAT:
        return _fail_report(f'R2 not prepared: {d / PAIRS_FILE} missing; run python3 -m lc2rerun.regress.check_r2 '
                            'prepare --config <config> (CPU), then match the R2 plans on the GPU')
    entries = pj['entries']
    mid = 'fake' if fake else MATCHER
    problems_cfg = []
    lcfgs, stores, rstores = {}, {}, {}
    for p, v in pj['profiles'].items():
        lc = legacy_cfg(cfg, p)
        lcfgs[p] = lc
        if config_hash(lc) != v['config_hash']:
            problems_cfg.append(f'old:{p}: config hash {config_hash(lc)} != prepared {v["config_hash"]} (re-run prepare)')
        for ds in v['datasets']:
            stores[(p, ds)] = S.ChunkStore(S.store_root(lc), ds, mid)
    for p, v in pj['reseed']['plans'].items():
        lc = legacy_cfg(cfg, p, store=pj['reseed']['store'])
        for ds in pj['profiles'][p]['datasets']:
            rstores[(p, ds)] = S.ChunkStore(S.store_root(lc), ds, mid)
    try:
        return _check(cfg, pj, entries, fake, procs, lcfgs, stores, rstores, problems_cfg, t0, log)
    finally:
        for st in list(stores.values()) + list(rstores.values()):
            st.close()


def _check(cfg, pj, entries, fake, procs, lcfgs, stores, rstores, problems_cfg, t0, log) -> Dict[str, Any]:
    from lc2rerun import store as S
    from lc2rerun.regress.gates import current_hashes
    mid = 'fake' if fake else MATCHER
    kstr = (lambda e: fake_key(e['key'])) if fake else (lambda e: e['key'])
    by_key: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for e in entries:
        by_key[kstr(e)].append(e)
    recs: Dict[str, A.PairRecord] = {}
    states = collections.Counter()
    for ks, es in by_key.items():
        st = stores[(es[0]['profile'], es[0]['ds'])]
        status = st.status(ks)
        states[status.state if status is not None else 'missing'] += 1
        r = st.final_record(ks, 'cap30')
        if r is not None and not r.err:
            recs[ks] = r
    n_keys = len(by_key)
    store_roots = sorted({str(st.base.parent) for st in stores.values()})
    base = dict(fake=bool(fake), matcher_id=mid, n_entries=len(entries), n_keys=n_keys, key_states=dict(states),
                stores=store_roots, datasets_with_pairs=pj.get('datasets_with_pairs'),
                datasets_without_pairs=pj.get('datasets_without_pairs'), commands=pj.get('commands'))
    if not recs:
        return _fail_report(f'R2 matching not done: none of the {n_keys} planned keys has a {mid} record under '
                            f'{store_roots}; match the R2 plans on the GPU (work/regress/R2/{COMMANDS_FILE}) and merge '
                            'the stores back', **base)
    checks: List[Dict[str, Any]] = []
    done_frac = states.get('done', 0) / n_keys
    left = states.get('missing', 0) + states.get('err', 0)
    checks.append(_crit('R2.complete', done_frac >= MIN_DONE_FRAC and left == 0, dict(states),
                        f'done >= {MIN_DONE_FRAC:.0%} of {n_keys} keys, none missing or retry-able', n_keys, True))
    if fake:
        checks.append(_crit('R2.real_matches', False, 'fake', 'MINIMA-RoMa matches', n_keys, True,
                            'dry run on FAKE matches: never a pass'))
    # provenance
    cur = current_hashes()
    want_mods = r2_dep_hashes(cur)
    want_ext = S.external_hashes(cfg.roots) if not fake else {}
    prov: Dict[str, Any] = dict(chunks={}, problems=[], env={})
    cfg_of = {p: v['config_hash'] for p, v in pj['profiles'].items()}

    def chunk_ok(st, rec, ks, profile, want_cfg, tag):
        h = st.chunk_header(rec.chunk)
        cid = f'{tag}:{profile}/{st.ds}/{rec.chunk}'          # chunk ids repeat across stores
        if h is None:
            prov['problems'].append(f'{cid}: record without chunk header ({ks[:60]})')
            return
        if cid not in prov['chunks']:
            pr = header_problems(h, want_mods, want_ext, want_cfg, fake)
            env = {k: h.env.get(k) for k in ENV_KEYS if k in h.env}
            prov['chunks'][cid] = dict(profile=profile, store=tag, plan_id=h.plan_id, writer=h.writer, env=env,
                                       problems=pr, n_items=h.n_items, protocol=h.env.get('lc2rerun_protocol'))
            prov['problems'] += [f'{cid}: {x}' for x in pr]
        if not fake and (not rec.seeded or rec.seed != A.PairKey.parse(ks).seed()):
            prov['problems'].append(f'{tag}: {ks[:60]} not matched with its PairKey seed (seeded {rec.seeded}, '
                                    f'seed {rec.seed})')

    for ks, rec in recs.items():
        e0 = by_key[ks][0]
        chunk_ok(stores[(e0['profile'], e0['ds'])], rec, ks, e0['profile'], cfg_of[e0['profile']], 'main')
    prov['problems'] += problems_cfg
    envs = {json.dumps(c['env'], sort_keys=True) for c in prov['chunks'].values()}
    prov['env'] = [json.loads(x) for x in sorted(envs)]
    checks.append(_crit('R2.provenance', not prov['problems'], len(prov['problems']), 0, len(prov['chunks']), True,
                        '; '.join(prov['problems'][:4])))
    # inputs (prepare) and the old sources / old matches unchanged
    hc = _hash_cache(cfg)
    in_prob = list(pj['inputs'].get('problems') or [])
    pm = pj.get('module_hashes') or {}
    md = sorted(k for k in set(pm) | set(want_mods) if pm.get(k) != want_mods.get(k))
    if md:
        in_prob.append(f'prepare (renders, input checks) ran under other module hashes {md[:6]}; re-run prepare')
    for sname, sv in pj['subsets'].items():
        for k, fid in sv['sources'].items():
            now = _file_id(Path(fid['path']), hc)
            if now.get('missing') or now.get('sha256') != fid.get('sha256'):
                in_prob.append(f'{sname}: source {k} changed or missing since prepare ({fid["path"]})')
    npz = r2_dir(cfg) / OLD_MATCHES_FILE
    mrecs, content = load_old_matches(npz) if npz.exists() else ({}, None)
    if content != pj['old_matches'].get('content_hash'):
        in_prob.append(f'{npz} changed or missing since prepare')
    hc.save()
    checks.append(_crit('R2.inputs', not in_prob, len(in_prob), 0, len(pj['subsets']), True, '; '.join(in_prob[:4])))
    # exact: cap30 (and capnone where an entry compares capnone) recomputed from the NEW stored matches
    jobs, mats = [], {}
    for ks, rec in recs.items():
        e0 = by_key[ks][0]
        m = stores[(e0['profile'], e0['ds'])].matches(ks)
        if m is None:
            continue
        mats[ks] = m
        cfgs = [_eff('cap30', e0['ds'])]
        if any(e['compare'] == 'capnone' for e in by_key[ks]):
            cfgs.append(_eff('capnone', e0['ds']))
        jobs.append((ks, m, tuple(cfgs)))
    log(f'exact recomputation of {len(jobs)} stored new match sets on {procs} workers')
    res = pnp_many(jobs, procs, log, 'new-match PnP')
    exact_bad = []
    for ks, rec in recs.items():
        if ks not in res:
            exact_bad.append(dict(key=ks[:120], fields=['matches missing']))
            continue
        bad = exact_mismatch(rec, res[ks][0], mats[ks])
        if bad:
            exact_bad.append(dict(key=ks[:120], fields=bad))
    checks.append(_crit('R2.exact_new', not exact_bad and len(res) == len(recs), len(exact_bad), 0, len(recs), True,
                        'cap30 recomputed on CPU from the stored matches equals the match-time record'))
    # old matches -> harness PnP vs the old record
    old_m = None
    if mrecs:
        old_res = old_recompute(cfg, entries, mrecs, content, procs, log)
        rows_o = [dict(old=e['old'], rec=old_res[e['id']], subset=e['subset']) for e in entries if e['id'] in old_res]
        old_m = old_pnp_metrics(rows_o)
        old_by = {s: old_pnp_metrics([r for r in rows_o if r['subset'] == s]) for s in sorted({r['subset'] for r in rows_o})}
        checks += old_pnp_criteria(old_m)
    else:
        old_by = {}
        checks.append(_crit('R2.old_pnp', False, None, None, 0, True, f'{npz} missing'))
    # statistics against the old runs
    rows, per_entry = [], []
    gtl = _GTLookup(lcfgs)
    for e in entries:
        ks = kstr(e)
        rec = recs.get(ks)
        if rec is None or ks not in res:
            continue
        m = mats[ks]
        if e['compare'] == 'cap30':
            new = dict(pnp_ok=bool(rec.pnp_ok), inliers=int(rec.inliers), n_valid=int(rec.n_valid), rho=float(rec.ratio),
                       r_hi=float(rec.hi_conf_ratio), s=float(rec.s),
                       R=None if rec.R is None else np.asarray(rec.R).tolist(),
                       t=None if rec.t is None else np.asarray(rec.t).reshape(3).tolist())
        else:
            new = _res_dict(res[ks][1], m)
        g = gtl.errors(e, new) if e['compare'] in ('cap30', 'capnone') else None
        rows.append(dict(subset=e['subset'], old=e['old'], new=new, same_ts=bool(e['same_ts']), gt=g))
        dt = dr = None
        if new['pnp_ok'] and e['old']['pnp_ok'] and e['old'].get('R') is not None:
            dt, dr = _pose_delta(new, e['old'])
        per_entry.append(dict(id=e['id'], selected=e['selected'], same_ts=e['same_ts'],
                              old=dict(ok=e['old']['pnp_ok'], eta=e['old']['inliers'], r_hi=e['old']['r_hi'], s=e['old']['s']),
                              new=dict(ok=new['pnp_ok'], eta=new['inliers'], r_hi=new['r_hi'], s=new['s'],
                                       n_matches=m.n), dt_m=dt, dR_deg=dr, gt=g))
    overall = stat_metrics(rows)
    by_subset = {s: stat_metrics([r for r in rows if r['subset'] == s]) for s in sorted({r['subset'] for r in rows})}
    crit = stat_criteria(overall, by_subset)
    tw = (pj.get('old_vs_old') or {}).get('twins') or {}
    ref, ref_st = tw.get('metrics') or {}, tw.get('same_ts') or {}
    for c in crit:                      # the old pipeline's own run-to-run spread next to every overall criterion
        src, k = {'R2.stat.pnp_ok': (ref, 'pnp_ok_agree'), 'R2.stat.eta_ratio': (ref, 'eta_ratio_median'),
                  'R2.stat.d_rhi': (ref, 'd_rhi_median'), 'R2.stat.d_s': (ref, 'd_s_median'),
                  'R2.pose.t': (ref_st, 'pose_dt_median'), 'R2.pose.R': (ref_st, 'pose_dr_median'),
                  'R2.pose_all.t': (ref, 'pose_dt_median'), 'R2.pose_all.R': (ref, 'pose_dr_median')}.get(c['id'], ({}, None))
        if k and src.get(k) is not None:
            c['old_vs_old'] = src[k]
            which = 'same-ts twins' if src is ref_st else 'twins'
            c['note'] = (c['note'] + '; ' if c['note'] else '') + f'old-vs-old {which}: {src[k]:.4g} (n {src.get("n_pose") if "pose" in k else src.get("n")})'
    checks += crit
    # re-seed
    rs: Dict[str, Any] = dict(store=pj['reseed']['store'], keys={}, chunks={}, problems=[])
    n_rs = 0
    for p, ks_list in pj['reseed']['keys'].items():
        for ks0 in ks_list:
            ks = fake_key(ks0) if fake else ks0
            ds = A.PairKey.parse(ks0).a.frame.ds
            st1, st2 = stores[(p, ds)], rstores[(p, ds)]
            r2 = st2.final_record(ks, 'cap30')
            cmp = reseed_compare(st1.matches(ks), st2.matches(ks))
            rs['keys'][ks0[:160]] = cmp
            n_rs += 1
            if cmp is None:
                rs['problems'].append(f'{ks0[:80]}: missing in {"main" if st1.matches(ks) is None else "re-seed"} store')
                continue
            if cmp:
                rs['problems'].append(f'{ks0[:80]}: {cmp} differ')
            r1 = recs.get(ks)
            if r1 is not None and r2 is not None:
                h1, h2 = st1.chunk_header(r1.chunk), st2.chunk_header(r2.chunk)
                e1 = {k: h1.env.get(k) for k in ENV_KEYS} if h1 else {}
                e2 = {k: h2.env.get(k) for k in ENV_KEYS} if h2 else {}
                if e1 != e2:
                    rs['problems'].append(f'{ks0[:80]}: matched in different environments {e1} vs {e2}')
                cid = f'reseed:{p}/{ds}/{r2.chunk}'
                if h2 is not None and cid not in rs['chunks']:
                    pr = header_problems(h2, want_mods, want_ext, pj['reseed']['plans'][p]['config_hash'], fake)
                    rs['chunks'][cid] = dict(env=e2, problems=pr)
                    rs['problems'] += [f'{cid}: {x}' for x in pr]
    checks.append(_crit('R2.reseed', n_rs > 0 and not rs['problems'], len(rs['problems']), 0, n_rs, True,
                        '; '.join(rs['problems'][:3])))
    status, failing = overall_status(checks)
    if fake:
        status = 'fail'
    rep = dict(status=status, failing=failing, checks=checks, **base, done_fraction=done_frac,
               provenance=prov, exact_new=dict(n=len(recs), recomputed=len(res), mismatches=exact_bad[:20]),
               old_pnp=dict(metrics=old_m, by_subset=old_by), stats=dict(overall=overall, by_subset=by_subset),
               old_vs_old=pj.get('old_vs_old'),
               reseed=rs, per_entry=per_entry, seconds=round(time.time() - t0, 1),
               thresholds=THRESH, old_tolerances=OLD_TOL, s_pose=S_POSE, gt_tolerances=GT_TOL,
               twin_same_ts=TWIN_SAME_TS)
    if failing:
        rep['reason'] = 'failing: ' + ', '.join(failing[:12]) + (' ...' if len(failing) > 12 else '')
    return rep


def run(cfg: A.RunConfig) -> Dict[str, Any]:
    """Gate entry point (regress/gates.py): the check step on the real MINIMA-RoMa stores."""
    try:
        return check(cfg, fake=False, procs=int(os.environ.get('LC2RERUN_R2_PROCS', '6')))
    except Exception as e:  # noqa: BLE001 - a gate reports, it never raises
        import traceback
        return dict(status='fail', reason=f'R2 check raised {e!r}', trace=traceback.format_exc(limit=8),
                    checks=[_crit('R2.check', False, None, None, None, True, repr(e))])


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Command line
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def _print_summary(rep: Mapping[str, Any]) -> None:
    for c in rep.get('checks', []):
        v = c.get('value')
        if isinstance(v, float):
            v = f'{v:.4f}'
        print(f'  {c["status"]:4s} {c["id"]:40s} {v}  ({c.get("threshold")}; n={c.get("n")}) {c.get("note") or ""}'[:220])
    print(f'R2 {rep.get("status", "?").upper()}' + (f': {rep["reason"]}' if rep.get('reason') else ''))


def main(argv: Optional[Sequence[str]] = None) -> int:
    from lc2rerun import cli
    from lc2rerun import config as CF
    from lc2rerun import store as S
    probs = cli.guard_problems()
    if probs:
        for p in probs:
            print(f'check_r2: refusing to run: {p}', file=sys.stderr, flush=True)
        return A.EXIT_CONFIG
    cli.set_env()
    ap = argparse.ArgumentParser(prog='python3 -m lc2rerun.regress.check_r2', description='gate R2 prepare / check')
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('prepare', 'check'):
        p = sub.add_parser(name)
        p.add_argument('--config', nargs='+', action='extend', default=None)
        p.add_argument('--set', action='append', default=[], metavar='KEY=VALUE')
        p.add_argument('--procs', type=int, default=6, help='spawned CPU workers (render, PnP)')
        if name == 'prepare':
            p.add_argument('--shards', type=int, default=1)
            p.add_argument('--skip-old-recompute', action='store_true')
        else:
            p.add_argument('--fake', action='store_true', help='read the FAKE stores of a dry run (never passes)')
    args = ap.parse_args(list(argv) if argv is not None else None)
    try:
        cfg = CF.load_config(args.config or [str(cli.DEFAULT_CONFIG)], CF.parse_override_args(args.set))
        if args.cmd == 'prepare':
            out = prepare(cfg, shards=args.shards, procs=args.procs, recompute_old=not args.skip_old_recompute)
            print(json.dumps(dict(plans={p: v['plan_id'] for p, v in out['profiles'].items()},
                                  reseed={p: v['plan_id'] for p, v in out['reseed']['plans'].items()},
                                  subsets={k: v['n_drawn'] for k, v in out['subsets'].items()},
                                  inputs_ok=out['inputs']['ok'],
                                  old_pnp=[(c['id'], c['status'], c['value']) for c in
                                           out['old_matches'].get('criteria', [])]), indent=1, default=str))
            print('\n'.join(out['commands']['colab'] + [''] + out['commands']['local']))
            return A.EXIT_OK if out['inputs']['ok'] else A.EXIT_PROVENANCE
        rep = check(cfg, fake=bool(args.fake), procs=args.procs)
        S.save_atomic(rep, r2_dir(cfg) / ('check_report_fake.json' if args.fake else 'check_report.json'))
        _print_summary(rep)
        if rep['status'] == 'pass':
            return A.EXIT_OK
        return A.EXIT_MISSING if rep.get('failing') == ['R2.complete'] or 'not done' in str(rep.get('reason')) \
            else A.EXIT_GATE
    except A.ApiError as e:
        print(f'check_r2 {args.cmd}: {type(e).__name__}: {e}', file=sys.stderr, flush=True)
        return e.exit_code


__all__ = ['run', 'prepare', 'check', 'SUBSETS', 'draw', 'candidates', 'write_plan', 'd1_consistency',
           'stat_metrics', 'stat_criteria', 'old_pnp_metrics', 'old_pnp_criteria', 'exact_mismatch',
           'reseed_compare', 'header_problems', 'overall_status', 'legacy_cfg', 'r2_dir', 'r2_work']

if __name__ == '__main__':
    sys.exit(main())
