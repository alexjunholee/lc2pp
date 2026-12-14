"""Regression gates (spec section 15; contract api.gates_api).

A GateRecord stores the sha256 of every lc2rerun file matching api.GATE_DEPS[gate] and the scope the gate ran
under. A record is valid for a requesting config while
  * it passed and those module hashes are unchanged (no matching file appeared or disappeared): gate_valid;
  * its scope covers the config: the same protocol, every dataset of the config, the same data roots;
  * its external inputs are unchanged: F/R2/R3 the MINIMA weights and tree, the DINOv2 hub checkpoint and the HF
    snapshot (store.external_hashes); R0 the size and sha256 of every replayed artifact (an artifact that changed
    or vanished after the replay invalidates R0).
Records are keyed by (gate, scope) in {work}/regress/gates.json (save_atomic), so a narrower or relocated run never
replaces a wider pass; a re-run with the same scope replaces its own record. Each gate's full report is in
{work}/regress/<gate>/report.json. Records without a scope (before 2026-10-17) cover nothing.

Implemented here (CPU):
  G   regress/check_g.py    GT tables against cam0_to_world, applanix camera vs LiDAR poses, pilot GT files, counts
  F   regress/check_f.py    FAKE plumbing per dataset and direction through plan -> run_shard -> candidates -> metrics
  GR  regress/check_gr.py   stored real estimates (pilot stores, VIVID 04-02) re-scored under the GT tables
  R0  evaluate/legacy.py    replay of regress/manifest_old.yaml (stored artifacts, legacy rules)
  R2  regress/check_r2.py   matching core at pair level: the CPU check of the R2 plans matched on the GPU (prepare,
                            then rr match on the R2 plans, then this check; it fails, naming the missing step, until
                            the R2 stores hold the matches)
Not implemented yet (they report 'fail' with the reason, so require_gates keeps blocking protocol-new matching):
  P   needs tools/import_pilot.py (pilot stores -> chunk store) and an old:pilot evaluation
  R1  retrieval/render reproduction (DINOv3 CLS vs features.pt, LoRA adapters, Boreas legacy, pilot VLADtm)
  R3  end-to-end old-protocol columns (GPU, ~8.2k pairs)
"""
from __future__ import annotations

import dataclasses
import fnmatch
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from lc2rerun import api as A

NOT_IMPLEMENTED = {
    'P': 'needs tools/import_pilot.py and an old:pilot evaluation of the imported stores',
    'R1': 'retrieval/render reproduction gate not implemented (DINOv3 features vs features.pt, LoRA, Boreas legacy)',
    'R3': 'GPU gate: end-to-end old-protocol columns (~8.2k pairs: KITTI old:kitti_pnp_rerank, VIVID dayTwo '
          'old:vivid_zs_fixedqi, Boreas winter old:boreas_meansub)',
}


def _regress_dir(cfg: A.RunConfig) -> Path:
    return Path(cfg.roots.work) / 'regress'


def current_hashes() -> Dict[str, str]:
    from lc2rerun import store as S
    return S.module_hashes(S.package_root())


def dep_hashes(gate: str, current: Mapping[str, str]) -> Dict[str, str]:
    pats = A.GATE_DEPS.get(gate, ())
    return {p: h for p, h in sorted(current.items()) if any(fnmatch.fnmatch(p, pat) for pat in pats)}


# data roots a gate may read (work/store/manuscript never change what a gate measured)
SCOPE_ROOTS = ('kitti', 'vivid', 'vivid_vpr', 'vivid_calib', 'boreas', 'minima', 'lc2pp', 'experiments', 'pilot',
               'hf_model')
EXTERNAL_GATES = ('F', 'R2', 'R3')


def gate_scope(name: str, cfg: A.RunConfig, rep: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """What a run of gate `name` under cfg covers. R0 replays the whole manifest whatever cfg.datasets says."""
    ds = (rep or {}).get('scope_datasets')
    if ds is None:
        ds = list(A.DATASETS) if name == 'R0' else list(cfg.datasets)
    return dict(datasets=sorted(ds), protocol=cfg.protocol,
                roots={k: str(getattr(cfg.roots, k)) for k in SCOPE_ROOTS})


def scope_key(gate: str, scope: Mapping[str, Any]) -> str:
    return f'{gate}|{A.stable_hash(dict(scope), 12)}'


def scope_covers(scope: Mapping[str, Any], cfg: A.RunConfig) -> Optional[str]:
    """None when scope covers cfg, else why not."""
    if not scope:
        return 'unscoped record (written before scope binding); re-run the gate'
    if scope.get('protocol') != cfg.protocol:
        return f'ran under protocol {scope.get("protocol")}, not {cfg.protocol}'
    miss = sorted(set(cfg.datasets) - set(scope.get('datasets') or ()))
    if miss:
        return f'ran on {scope.get("datasets")}, not on {miss}'
    roots = scope.get('roots') or {}
    diff = sorted(k for k in SCOPE_ROOTS if k in roots and roots[k] != str(getattr(cfg.roots, k)))
    if diff:
        return f'ran with other data roots {diff}'
    return None


def _load_records(cfg: A.RunConfig) -> Dict[str, A.GateRecord]:
    from lc2rerun import store as S
    raw = S.load_or_bak(_regress_dir(cfg) / 'gates.json') or {}
    out = {}
    for k, v in raw.items():
        try:
            out[k] = A.GateRecord(**v)
        except TypeError:
            continue
    return out


def _save_record(cfg: A.RunConfig, rec: A.GateRecord) -> None:
    """Merge rec into gates.json under its (gate, scope) key; unscoped (pre-binding) records are dropped."""
    from lc2rerun import store as S
    recs = {k: dataclasses.asdict(v) for k, v in _load_records(cfg).items() if v.scope and '|' in k}
    recs[scope_key(rec.gate, rec.scope)] = dataclasses.asdict(rec)
    S.save_atomic(recs, _regress_dir(cfg) / 'gates.json')


_EXT_CACHE: Dict[str, Dict[str, str]] = {}


def _current_external(cfg: A.RunConfig) -> Dict[str, str]:
    from lc2rerun import store as S
    k = A.stable_hash(dataclasses.asdict(cfg.roots), 12)
    if k not in _EXT_CACHE:
        _EXT_CACHE[k] = S.external_hashes(cfg.roots)
    return _EXT_CACHE[k]


def artifact_identity(paths: Sequence[str], cache=None) -> Dict[str, str]:
    """{path: 'size:mtime_ns:sha256'} of existing files, 'missing' otherwise (R0 binding)."""
    from lc2rerun import store as S
    own = cache is None
    if own:
        cache = S._HashCache(None)
    out = {}
    for a in sorted(set(paths)):
        q = Path(a)
        if not q.is_file():
            out[a] = 'missing'
            continue
        st = q.stat()
        out[a] = f'{st.st_size}:{st.st_mtime_ns}:{cache.sha(q)}'
    return out


def _external_problem(rec: A.GateRecord, cfg: A.RunConfig) -> Optional[str]:
    """None when the gate's external inputs are what it ran on."""
    if rec.gate in EXTERNAL_GATES:
        cur = _current_external(cfg)
        diff = sorted(k for k in set(rec.external_hashes) | set(cur) if rec.external_hashes.get(k) != cur.get(k))
        return f'external inputs changed: {diff}' if diff else None
    if rec.gate == 'R0':
        from lc2rerun import store as S
        if not rec.external_hashes:
            return 'no artifact identities recorded; re-run R0'
        cache = S._HashCache(_regress_dir(cfg) / 'hash_cache.json' if _regress_dir(cfg).exists() else None)
        now = artifact_identity(list(rec.external_hashes), cache)
        cache.save()
        changed = []
        for path, was in rec.external_hashes.items():
            cur = now.get(path, 'missing')
            if was == 'missing' and cur == 'missing':
                continue
            if cur == 'missing' or was == 'missing' or cur.split(':')[0] != was.split(':')[0] or \
                    cur.split(':')[-1] != was.split(':')[-1]:
                changed.append(path)
        return f'{len(changed)} replayed artifacts changed or vanished, e.g. {changed[:2]}' if changed else None
    return None


def _run_impl(name: str, cfg: A.RunConfig) -> Dict[str, Any]:
    if name == 'G':
        from lc2rerun.regress import check_g
        return check_g.run(cfg)
    if name == 'F':
        from lc2rerun.regress import check_f
        return check_f.run(cfg)
    if name == 'GR':
        from lc2rerun.regress import check_gr
        return check_gr.run(cfg)
    if name == 'R2':
        from lc2rerun.regress import check_r2
        return check_r2.run(cfg)
    if name == 'R0':
        from lc2rerun.evaluate import legacy as L
        rep = L.run_manifest(L.MANIFEST, L.roots_from_cfg(cfg.roots), None, verbose=False)
        # pass = no blocking FAIL and every replayed artifact identified (sha256 pinned in the manifest)
        status = 'pass' if rep['passed'] and not rep.get('unpinned_artifacts') else 'fail'
        return dict(status=status, **{k: v for k, v in rep.items() if k != 'passed'})
    if name in NOT_IMPLEMENTED:
        return dict(status='fail', reason=f'not implemented: {NOT_IMPLEMENTED[name]}')
    raise A.ConfigError(f'unknown gate {name!r} (known: {list(A.GATE_ORDER)})')


def run_gate(name: str, cfg: A.RunConfig) -> A.GateRecord:
    """Run one gate (GATE_ORDER), write regress/<name>/report.json and update regress/gates.json (save_atomic)."""
    from lc2rerun import store as S
    from lc2rerun.config import config_hash
    if name not in A.GATE_ORDER:
        raise A.ConfigError(f'unknown gate {name!r} (known: {list(A.GATE_ORDER)})')
    t0 = time.time()
    before = current_hashes()
    rep = _run_impl(name, cfg)
    after = current_hashes()
    if dep_hashes(name, before) != dep_hashes(name, after):
        rep = dict(rep, status='fail', reason='dependency modules changed while the gate ran')
    status = rep.get('status', 'fail')
    if status not in ('pass', 'fail', 'skip'):
        status = 'fail'
    path = _regress_dir(cfg) / name / 'report.json'
    ext: Dict[str, str] = {}
    if name in EXTERNAL_GATES:
        try:
            ext = S.external_hashes(cfg.roots)
            _EXT_CACHE.pop(A.stable_hash(dataclasses.asdict(cfg.roots), 12), None)
        except Exception as e:  # noqa: BLE001
            ext = {'error': repr(e)}
    elif name == 'R0':
        ext = dict(rep.get('artifacts') or {})
    scope = gate_scope(name, cfg, rep)
    rec = A.GateRecord(gate=name, status=status, module_hashes=dep_hashes(name, after), external_hashes=ext,
                       config_hash=config_hash(cfg), started=t0, ended=time.time(), report=str(path),
                       details=dict(protocol=cfg.protocol, run_id=cfg.run_id, datasets=list(cfg.datasets),
                                    summary=_summary(rep)), scope=scope)
    S.save_atomic(dict(record=dataclasses.asdict(rec), report=rep), path)
    _save_record(cfg, rec)
    return rec


def _summary(rep: Mapping[str, Any]) -> Dict[str, Any]:
    checks = rep.get('checks')
    if isinstance(checks, list):
        return {c.get('id', '?'): c.get('status') for c in checks}
    out = {k: rep[k] for k in ('counts', 'reason', 'blocking_failures') if k in rep}
    if isinstance(rep.get('summary'), Mapping):
        out.update(rep['summary'])            # R0: outcome counts
    return out


def gate_valid(rec: A.GateRecord, current: Mapping[str, str]) -> bool:
    """True when rec passed and every module matching GATE_DEPS[rec.gate] has the recorded hash (module binding
    only; record_state adds the scope and external-input checks that require_gates applies)."""
    return rec.status == 'pass' and dep_hashes(rec.gate, current) == dict(rec.module_hashes)


def record_state(rec: A.GateRecord, cfg: A.RunConfig, current: Mapping[str, str]) -> Dict[str, Any]:
    changed = sorted({p for p, _ in set(dep_hashes(rec.gate, current).items()) ^ set(dict(rec.module_hashes).items())})
    out = dict(status=rec.status, ended=rec.ended, report=rec.report, changed_modules=changed,
               scope=dict(rec.scope or {}))
    why = scope_covers(rec.scope, cfg)
    if why:
        return dict(out, state='out of scope', reason=why)
    if rec.status != 'pass':
        return dict(out, state='failed')
    if not gate_valid(rec, current):
        return dict(out, state='stale', reason=f'changed modules {changed}')
    ext = _external_problem(rec, cfg)
    if ext:
        return dict(out, state='stale', reason=ext)
    return dict(out, state='valid')


def valid_record(gate: str, cfg: A.RunConfig) -> Optional[A.GateRecord]:
    """The newest record of `gate` that is valid for cfg (scope, modules, external inputs), or None."""
    cur = current_hashes()
    best = None
    for r in _load_records(cfg).values():
        if r.gate == gate and record_state(r, cfg, cur)['state'] == 'valid' and (best is None or r.ended > best.ended):
            best = r
    return best


_RANK = {'valid': 0, 'stale': 1, 'failed': 2, 'out of scope': 3}


def gates_state(cfg: A.RunConfig) -> Dict[str, Any]:
    """Per gate: the best record for cfg (valid > stale > failed > out of scope; newest first), or 'never run'."""
    cur = current_hashes()
    recs = _load_records(cfg)
    out = {}
    for g in A.GATE_ORDER:
        states = [record_state(r, cfg, cur) for r in recs.values() if r.gate == g]
        if not states:
            out[g] = dict(state='never run')
            continue
        out[g] = min(states, key=lambda st: (_RANK.get(st['state'], 9), -float(st.get('ended') or 0.0)))
        out[g]['n_records'] = len(states)
    return out


def require_gates(names: Sequence[str], cfg: A.RunConfig) -> None:
    """Raise GateError naming each missing/invalid gate (exit EXIT_GATE)."""
    st = gates_state(cfg)
    bad = {g: st.get(g, {}).get('state', 'unknown') for g in names if st.get(g, {}).get('state') != 'valid'}
    if bad:
        detail = '; '.join(f'{g}: {s}' + (f' ({st[g].get("reason")})' if st[g].get('reason') else '')
                           for g, s in bad.items())
        raise A.GateError(f'gates not valid for the current module hashes: {detail}')


__all__ = ['run_gate', 'gate_valid', 'record_state', 'valid_record', 'require_gates', 'gates_state', 'gate_scope',
           'scope_covers', 'scope_key', 'artifact_identity', 'dep_hashes', 'current_hashes', 'NOT_IMPLEMENTED',
           'SCOPE_ROOTS', 'EXTERNAL_GATES']
