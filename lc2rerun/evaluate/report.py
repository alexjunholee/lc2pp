"""Evaluation outputs (spec section 13; contract api.report_api). The only writer under {work}/eval; never edits the
manuscript (tools/facts-accepted.txt is parsed read-only).

evaluate_run(cfg)  every (dataset, setting, direction, evaluation sequence) of the config:
                   matched settings  -> QueryRecords (candidates.build_query_records) -> Table II cell, Table III rows
                                        (eval.table3_directions), Table V cell (Boreas), extras, K sweep
                   retrieval-only    -> retrieval_cell (baselines, Boreas C row, CLS-vs-VLAD sentence)
write_eval(...)    {work}/eval/{run_id}/: per_query.pt, cells.json, tables.md, tables_tex/*.tex, text_numbers.json,
                   cmrnext_pairs.json, manifest.json. Written once: an existing non-empty run directory is refused
                   (config rule 10: run_id is new).
stale_facts(...)   facts-accepted.txt entries whose reason names a superseded artifact or value.

Final evaluation (--final): protocol new, config.validate() clean, every default gate (api.GatesCfg) and every
configured gate valid for this config (modules, scope, external inputs), tau set when the acceptance rule needs it,
and every chunk a used record comes from (and the match chunk of every PnP-variant record) is a gated protocol-new
match (env lc2rerun_gated true, never fake or ungated) whose R2-dependency module hashes and external hashes (MINIMA
weights and tree, DINOv2 hub, HF snapshot) equal the valid R2 record's.
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from lc2rerun import api as A

FACTS_FILE = 'tools/facts-accepted.txt'
SEQ_ORDER = {'kitti360': ['0000', '0003', '0007', '0009', '0010'],
             'vivid': ['campus_val1', 'campus_day2', 'city_day1', 'city_day2', 'city_val1', 'city_val2'],
             'boreas': []}


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Number formatting
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def fmt(x: Optional[float], dec: int = 1) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return '--'
    return format(float(x), f'.{dec}f')


def _jsonable(v: Any) -> Any:
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        return _jsonable(dataclasses.asdict(v))
    if isinstance(v, Mapping):
        return {(f'{k:g}' if isinstance(k, float) else str(k) if not isinstance(k, str) else k): _jsonable(x)
                for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, Path):
        return str(v)
    return v


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Running the evaluation
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def _settings_for(cfg: A.RunConfig, ds: str) -> List[A.SettingCfg]:
    return [s for s in cfg.retrieval.settings if s.datasets is None or ds in s.datasets]


def evaluate_run(cfg: A.RunConfig, *, final: bool = False, pnp_id: Optional[str] = None, K: Optional[int] = None,
                 allow_missing: bool = False, only: Optional[str] = None, log=print) -> Tuple[Dict[str, Any],
                                                                                               Dict[str, list]]:
    """(results, qrecs): results[cell_id] = cell dict; qrecs[family_id] = QueryRecords. Raises MissingPairs
    (exit 2) when a needed record is absent unless allow_missing (then the family is listed under 'missing')."""
    from lc2rerun import store as S
    from lc2rerun.datasets import get_adapter
    from lc2rerun.evaluate import candidates as C
    from lc2rerun.evaluate import metrics as M
    from lc2rerun.match.core import matcher_id_for
    from lc2rerun.retrieval import plugins as PL
    ecfg = cfg.eval
    pid = pnp_id or ecfg.pnp_id
    K_main = int(K or cfg.retrieval.K_max)
    if final:
        _final_checks(cfg)
    results: Dict[str, Any] = {}
    qrecs: Dict[str, list] = {}
    retr_tops: Dict[str, A.Tops] = {}
    missing: List[Dict[str, Any]] = []
    stores: Dict[Tuple[str, str], Any] = {}
    store_reports: Dict[str, Any] = {}
    root = S.store_root(cfg)
    for ds in cfg.datasets:
        ad = get_adapter(ds, cfg)
        for st in _settings_for(cfg, ds):
            for direction in st.directions:
                for seq in ad.sequences('eval'):
                    fam = f'{ds}/{seq}/{direction}/{st.name}'
                    if only and not re.search(only, fam):
                        continue
                    try:
                        tops = PL.load_tops(cfg, ds, seq, direction, st)
                    except A.ConfigError as e:          # e.g. a LoRA setting whose adapter is not trained yet
                        if not allow_missing:
                            raise
                        missing.append(dict(family=fam, what='tops', error=str(e)[:300]))
                        continue
                    if tops is None:
                        if not allow_missing:
                            raise A.MissingPairs([fam], 'tops (run rr retrieve first)')
                        missing.append(dict(family=fam, what='tops'))
                        continue
                    base = dict(ds=ds, seq=seq, direction=direction, setting=st.name, setting_id=tops.setting_id,
                                labels=list(st.labels), n_queries=len(tops.queries.idx), K_max=tops.K_max,
                                queries_hash=tops.queries.hash(), db_hash=tops.db.hash(),
                                adapter_hash=tops.meta.get('adapter_hash'))
                    if not st.match or direction not in ('c2l', 'l2c'):
                        Ks = [k for k in cfg.retrieval.K_eval if k <= tops.K_max]
                        rc = M.retrieval_cell(tops, ad, ecfg, Ks)
                        results[f'retr|{fam}'] = dict(base, table='retrieval', acc1=rc.acc1,
                                                      recall_k={f'R@{k}@{d:g}': v for (k, d), v in rc.recall_k.items()},
                                                      n=rc.n)
                        if ds == 'boreas':
                            retr_tops[fam] = tops
                        continue
                    mid = matcher_id_for(cfg, direction)
                    sk = (ds, mid)
                    if sk not in stores:
                        if not (root / ds / mid).exists():
                            stores[sk] = None
                        else:
                            stores[sk] = S.ChunkStore(root, ds, mid)
                            stores[sk].max_attempts = cfg.compute.max_attempts
                            store_reports[f'{ds}/{mid}'] = stores[sk].merge_report()
                    store = stores[sk]
                    try:
                        if store is None:
                            raise A.MissingPairs([fam], f'store {root / ds / mid} (nothing matched yet)')
                        qr = C.build_query_records(cfg, tops, store, pid, ad)
                    except A.MissingPairs as e:
                        if not allow_missing:
                            raise
                        missing.append(dict(family=fam, what='pairs', n=len(e.keys), example=e.keys[:2]))
                        continue
                    qrecs[fam] = qr
                    k = min(K_main, tops.K_max)
                    t2 = M.table2_cell(qr, ecfg, k)
                    results[f'table2|{fam}'] = dict(base, table='table2', K=k, n=t2.n, retr=t2.retr, pnp=t2.pnp,
                                                    n_ret=t2.n_ret, verif=t2.verif, meta=t2.meta)
                    if direction in ecfg.table3_directions:
                        rows = M.table3_rows(qr, ecfg, k)
                        results[f'table3|{fam}'] = dict(base, table='table3', K=k,
                                                        rows=[dataclasses.asdict(r) for r in rows])
                    if ds == 'boreas':
                        t5 = M.table5_cell(qr, ecfg, k)
                        results[f'table5|{fam}'] = dict(base, table='table5', K=k, **dataclasses.asdict(t5))
                    ex = M.extras(qr, ecfg, k)
                    results[f'extras|{fam}'] = dict(base, table='extras', **ex)          # ex carries K
                    log(f'{fam}: n={t2.n} Retr@5 {fmt(t2.retr.get(5.0))} +PnP@5 {fmt(t2.pnp.get(5.0))} '
                        f'+Verif@5 {fmt(t2.verif.get(5.0))} (n_ret {t2.n_ret})')
    if 'boreas' in cfg.datasets:
        cvv = cls_vs_vlad(cfg, qrecs, retr_tops)
        if cvv:
            results['cls_vs_vlad|boreas'] = dict(table='cls_vs_vlad', pairs=cvv)
    try:
        if final:
            flagged = {cid for r in store_reports.values() for cid in list(r['ungated_chunks']) + list(r['fake_chunks'])}
            used = {c.rec.chunk for qs in qrecs.values() for q in qs for c in q.cands if c.rec is not None and c.rec.chunk}
            if used & flagged:
                raise A.GateError(f'--final refused: records from ungated or fake chunks {sorted(used & flagged)[:5]}')
            final_provenance(cfg, stores, qrecs)
    finally:
        for st_ in stores.values():
            if st_ is not None:
                st_.close()
    results['_meta'] = dict(run_id=cfg.run_id, protocol=cfg.protocol, pnp_id=pid, K=K_main, final=bool(final),
                            missing=missing, stores=store_reports, created=time.time())
    return results, qrecs


def final_gate_names(cfg: A.RunConfig) -> List[str]:
    """The api defaults (before_match + before_final) plus anything else the config lists."""
    d = A.GatesCfg()
    return list(dict.fromkeys(list(d.before_match) + list(d.before_final) + list(cfg.gates.before_match) +
                              list(cfg.gates.before_final)))


def _final_checks(cfg: A.RunConfig) -> None:
    from lc2rerun import config as CF
    from lc2rerun.regress.gates import require_gates
    if cfg.is_legacy:
        raise A.ConfigError('--final is for protocol new only (legacy profiles are regression runs)')
    probs = CF.validate(cfg)
    if probs:
        raise A.ConfigError('--final needs a valid config:\n  - ' + '\n  - '.join(probs))
    acc = cfg.eval.acceptance
    if acc.rule in ('plaus', 'consensus', 'both') and acc.tau is None:
        raise A.ConfigError(f'--final with acceptance {acc.rule}: tau must come from the nested leave-one-'
                            'environment-out first (eval.acceptance.tau)')
    require_gates(final_gate_names(cfg), cfg)


def final_provenance(cfg: A.RunConfig, stores: Mapping[Tuple[str, str], Any],
                     qrecs: Mapping[str, Sequence[A.QueryRecord]]) -> Dict[str, Any]:
    """Raise GateError unless every chunk behind a used record is admissible for a final table (module docstring).
    Returns the check summary."""
    from lc2rerun.match.core import matcher_id_for
    from lc2rerun.regress import gates as GT
    r2 = GT.valid_record('R2', cfg)
    if r2 is None:
        raise A.GateError('--final refused: no valid R2 record for this config (the chunk provenance check needs the '
                          'module and external hashes R2 validated)')
    r2_mod, r2_ext = dict(r2.module_hashes), dict(r2.external_hashes)
    seen: Dict[Tuple[str, str, str], Optional[str]] = {}
    bad: List[str] = []
    for fam, qs in qrecs.items():
        ds, _seq, direction, _st = fam.split('/')
        st = stores.get((ds, matcher_id_for(cfg, direction)))
        if st is None:
            continue
        for q in qs:
            for c in q.cands:
                if c.rec is None:
                    continue
                cids = {c.rec.chunk} if c.rec.chunk else set()
                if c.rec.chunk and c.rec.chunk.startswith('pnp/'):
                    src = st.source_chunk(c.key)
                    if src:
                        cids.add(src)
                for cid in cids:
                    k = (ds, st.matcher_id, cid)
                    if k not in seen:
                        seen[k] = _chunk_problem(st.chunk_header(cid), cid, r2_mod, r2_ext)
                    if seen[k]:
                        bad.append(f'{ds}/{st.matcher_id}/{cid}: {seen[k]}')
    if bad:
        uniq = sorted(set(bad))
        raise A.GateError(f'--final refused: {len(uniq)} chunks are not admissible, e.g. ' + '; '.join(uniq[:4]))
    return dict(chunks=len(seen), r2_ended=r2.ended)


def _chunk_problem(hdr: Optional[A.ChunkHeader], cid: str, r2_mod: Mapping[str, str],
                   r2_ext: Mapping[str, str]) -> Optional[str]:
    from lc2rerun.regress.gates import dep_hashes
    if hdr is None:
        return 'header not found'
    env = {k: str(v).lower() for k, v in (hdr.env or {}).items()}
    if hdr.fake:
        return 'fake matches'
    if env.get('lc2rerun_ungated') in ('1', 'true'):
        return 'ungated'
    variant = cid.startswith('pnp/')
    if not variant and env.get('lc2rerun_gated') != 'true' and not env.get('lc2rerun_import'):
        return f'not a gated protocol-new match (protocol {env.get("lc2rerun_protocol", "?")})'
    mods = dep_hashes('R2', hdr.module_hashes)
    if mods != dict(r2_mod):
        diff = sorted(m for m in set(mods) | set(r2_mod) if mods.get(m) != r2_mod.get(m))
        return f'R2-dependency modules differ from the validated ones: {diff[:4]}'
    if not variant:
        ext = dict(hdr.external_hashes or {})
        diff = sorted(k for k in r2_ext if ext.get(k) != r2_ext.get(k))
        if diff:
            return f'external hashes differ from R2: {diff}'
    return None


def cls_vs_vlad(cfg: A.RunConfig, qrecs: Mapping[str, Sequence[A.QueryRecord]],
                retr_tops: Mapping[str, A.Tops], cls: str = 'ZS-CLS-retr', vlad: str = 'ZS-VLADtm',
                k: int = 10, d: float = 25.0) -> List[Dict[str, Any]]:
    """experiments.tex:668 inputs per Boreas (season, direction): top-10 recall at 25 m of the matched VLADtm
    candidates (cands[:10], whatever K_max is) and of the retrieval-only CLS row evaluated on THE SAME queries (the
    CLS tops restricted to the matched query rows; under boreas.retrieval_population all_local its own population
    is larger). A pair whose populations cannot be aligned carries 'problem' and cls None."""
    from lc2rerun.datasets import get_adapter
    from lc2rerun.evaluate import metrics as M
    ad = get_adapter('boreas', cfg)
    season_of = {drive: season for season, drive in cfg.boreas.queries.items()}
    out = []
    for fam, qr in sorted(qrecs.items()):
        ds, seq, direction, setting = fam.split('/')
        if ds != 'boreas' or setting != vlad or not qr:
            continue
        e: Dict[str, Any] = dict(seq=seq, season=season_of.get(seq), direction=direction, n=len(qr), cls=None,
                                 vlad=M.retrieval_from_qrecs(qr, cfg.eval, [k]).recall_k[(k, float(d))])
        tops = retr_tops.get(f'boreas/{seq}/{direction}/{cls}')
        if tops is None:
            e['problem'] = f'no {cls} tops'
        elif tops.K_max < k:
            e['problem'] = f'{cls} K_max {tops.K_max} < {k}'
        else:
            rows = {(r.seq, int(r.idx)): j for j, r in enumerate(tops.queries.refs())}
            want = [(q.query.seq, int(q.query.idx)) for q in qr]
            miss = [w for w in want if w not in rows]
            if miss:
                e['problem'] = f'{len(miss)} of the {len(want)} matched queries are not in the {cls} population'
            else:
                dist = M.tops_distances(tops, ad, cfg.eval, k)[[rows[w] for w in want]]
                e['cls'] = M.retrieval_from_dists(dist, cfg.eval.kf_m, [k]).recall_k[(k, float(d))]
                e['cls_population'] = ('identical' if len(rows) == len(want)
                                       else f'matched {len(want)} of its {len(rows)} queries')
        out.append(e)
    return out


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Exports
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def _per_query(qrecs: Mapping[str, Sequence[A.QueryRecord]], cfg: A.RunConfig) -> List[Dict[str, Any]]:
    from lc2rerun.evaluate import metrics as M
    from lc2rerun.evaluate import select_accept as SA
    out = []
    K = int(cfg.retrieval.K_max)
    for fam, qs in qrecs.items():
        for q in qs:
            e = M.evaluate_query(q, cfg.eval, min(K, len(q.cands)))
            c = e.c
            out.append(dict(family=fam, run_id=q.run_id, ds=q.ds, seq=q.seq, direction=q.direction,
                            setting_id=q.setting_id, pnp_id=q.pnp_id, query=q.query.id(),
                            selected_rank=None if c is None else c.rank, selected=None if c is None else c.ref.id(),
                            fallback=e.sel.fallback_used, s=e.sel.s, eta=e.sel.eta, rho=e.sel.rho,
                            r_hi=None if c is None or c.rec is None else c.rec.hi_conf_ratio,
                            accepted=bool(e.returned), pnp_ok=e.pnp_ok,
                            T_ab=None if c is None or c.rec is None or c.rec.R is None else
                            np.concatenate([np.asarray(c.rec.R).reshape(3, 3), np.asarray(c.rec.t).reshape(3, 1)], 1),
                            T_gt=None if c is None else c.T_gt, T_w_q=None if c is None else c.T_w_q,
                            T_w_q_gt=q.T_w_q_gt, kf=None if c is None else c.kf,
                            rte=None if c is None else c.rte, rre=None if c is None else c.rre,
                            same_ts=None if c is None else c.same_ts, labels=list(q.labels),
                            cands=[dict(rank=x.rank, ref=x.ref.id(), s=SA.cand_scores(x)[0], eta=SA.cand_scores(x)[1],
                                        rho=SA.cand_scores(x)[2], kf=x.kf, rte=x.rte, rre=x.rre, same_ts=x.same_ts,
                                        err=None if x.rec is None else x.rec.err) for x in q.cands]))
    return out


def _cmrnext_pairs(qrecs: Mapping[str, Sequence[A.QueryRecord]], cfg: A.RunConfig) -> List[Dict[str, Any]]:
    """C->L accepted pairs on KITTI 0000 and 0009 whose candidate is not the same-ts scan (Table I input)."""
    from lc2rerun.evaluate import metrics as M
    out = []
    for fam, qs in qrecs.items():
        ds, seq, direction, setting = fam.split('/')
        if ds != 'kitti360' or seq not in ('0000', '0009') or direction != 'c2l':
            continue
        for q in qs:
            e = M.evaluate_query(q, cfg.eval, min(int(cfg.retrieval.K_max), len(q.cands)))
            if e.returned and not e.c.same_ts:
                out.append(dict(setting=setting, seq=seq, query=q.query.id(), db=e.c.ref.id(), s=e.c.rec.s,
                                rte=e.c.rte, rre=e.c.rre, kf=e.c.kf,
                                T_ab=np.concatenate([np.asarray(e.c.rec.R), np.asarray(e.c.rec.t).reshape(3, 1)], 1),
                                T_gt=e.c.T_gt))
    return out


def _pair(d: Mapping[Any, Any], dec: int = 1) -> str:
    vals = [d.get(5.0, d.get('5')), d.get(25.0, d.get('25'))]
    return '/'.join(fmt(v, dec) for v in vals)


def tables_md(results: Mapping[str, Any]) -> str:
    lines = [f'# Evaluation {results.get("_meta", {}).get("run_id")} ({results.get("_meta", {}).get("protocol")})', '']
    t2 = [v for k, v in results.items() if k.startswith('table2|')]
    if t2:
        lines += ['## Table II cells (Retr. / +PnP / +Verif., 5/25 m, % ; n_ret)', '',
                  '| ds | seq | dir | setting | n | Retr. | +PnP | +Verif. | n_ret | same-ts sel/ret |',
                  '|---|---|---|---|---|---|---|---|---|---|']
        for v in sorted(t2, key=lambda v: (v['ds'], v['setting'], v['direction'], _seq_key(v['ds'], v['seq']))):
            m = v['meta']
            lines.append(f"| {v['ds']} | {v['seq']} | {v['direction']} | {v['setting']} | {v['n']} | {_pair(v['retr'])} "
                         f"| {_pair(v['pnp'])} | {_pair(v['verif'])} | {v['n_ret']} | {m.get('same_ts_selected')}/"
                         f"{m.get('same_ts_returned')} |")
        lines.append('')
    t3 = [v for k, v in results.items() if k.startswith('table3|')]
    if t3:
        lines += ['## Table III rows (N_v, #, P, R_v, F1; correct = pose_ok)', '']
        for v in sorted(t3, key=lambda v: (v['ds'], v['setting'], v['direction'], _seq_key(v['ds'], v['seq']))):
            lines += [f"### {v['ds']} {v['seq']} {v['direction']} {v['setting']}", '',
                      '| s_min | N_v | # | P | R_v | F1 | mean RTE | mean RRE |', '|---|---|---|---|---|---|---|---|']
            for r in v['rows']:
                lines.append(f"| {r['s_min']:.2f} | {r['n_v']} | {r['n_ret']} | {fmt(r['P'])} | {fmt(r['R_v'])} | "
                             f"{fmt(r['F1'])} | {fmt(r['mean_rte'], 3)} | {fmt(r['mean_rre'], 2)} |")
            lines.append('')
    t5 = [v for k, v in results.items() if k.startswith('table5|')]
    if t5:
        lines += ['## Table V cells (Retr.@5, +PnP@5, +Verif.@5 P(n))', '', '| seq | dir | setting | n | Retr.@5 | '
                  '+PnP@5 | +Verif.@5 |', '|---|---|---|---|---|---|---|']
        for v in sorted(t5, key=lambda v: (v['setting'], v['direction'], v['seq'])):
            lines.append(f"| {v['seq']} | {v['direction']} | {v['setting']} | {v['n']} | {fmt(v['retr5'])} | "
                         f"{fmt(v['pnp5'])} | {fmt(v['verif5'])} ({v['n_ret']}) |")
        lines.append('')
    rr = [v for k, v in results.items() if k.startswith('retr|')]
    if rr:
        lines += ['## Retrieval-only rows (Acc@1 5/25 m; recall@K)', '', '| ds | seq | dir | setting | n | Acc@1 | recall |',
                  '|---|---|---|---|---|---|---|']
        for v in sorted(rr, key=lambda v: (v['ds'], v['setting'], v['direction'], _seq_key(v['ds'], v['seq']))):
            rec = ', '.join(f'{k} {fmt(x)}' for k, x in v['recall_k'].items())
            lines.append(f"| {v['ds']} | {v['seq']} | {v['direction']} | {v['setting']} | {v['n']} | "
                         f"{_pair(v['acc1'])} | {rec} |")
        lines.append('')
    miss = results.get('_meta', {}).get('missing') or []
    if miss:
        lines += ['## Missing (not evaluated)', ''] + [f'- {m}' for m in miss] + ['']
    return '\n'.join(lines)


def _seq_key(ds: str, seq: str) -> Tuple[int, str]:
    order = SEQ_ORDER.get(ds, [])
    return (order.index(seq) if seq in order else len(order), seq)


def tables_tex(results: Mapping[str, Any]) -> Dict[str, str]:
    """Row snippets in the manuscript number format: '5/25' pairs with one decimal, '--' when nothing returned,
    '%% shade' (>= 95 %) and '%% underline' (100 %) flags as trailing comments. Snippets only; the manuscript is
    edited by hand after author decisions."""
    out: Dict[str, str] = {}
    t2 = [v for k, v in results.items() if k.startswith('table2|')]
    groups: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
    for v in t2:
        groups.setdefault((v['ds'], v['setting'], v['direction']), []).append(v)
    for (ds, setting, direction), vs in sorted(groups.items()):
        vs = sorted(vs, key=lambda v: _seq_key(ds, v['seq']))
        rows = [f'% {ds} {setting} {direction}: columns ' + ', '.join(v['seq'] for v in vs)]
        for name, key in (('Retr.', 'retr'), ('+PnP', 'pnp'), ('+Verif.', 'verif')):
            cells, flags = [], []
            for v in vs:
                d = v[key]
                cells.append(f'{fmt(d.get(5.0))}/{fmt(d.get(25.0))}')
                if key == 'verif':
                    vals = [x for x in (d.get(5.0), d.get(25.0)) if x is not None]
                    flags.append('underline' if vals and min(vals) >= 100.0 - 1e-9 else
                                 'shade' if vals and min(vals) >= 95.0 else '')
            line = f'{name} & ' + ' & '.join(cells) + r' \\'
            if any(flags):
                line += '  % ' + ' '.join(f'{v["seq"]}:{f}' for v, f in zip(vs, flags) if f)
            rows.append(line)
        out[f'table2_{ds}_{setting}_{direction}.tex'] = '\n'.join(rows) + '\n'
    for k, v in results.items():
        if k.startswith('table3|'):
            rows = [f"% {v['ds']} {v['seq']} {v['direction']} {v['setting']}: s_min & N_v & # & P & R_v & F1"]
            for r in v['rows']:
                rows.append(f"{r['s_min']:.2f} & {r['n_v']} & {r['n_ret']} & {fmt(r['P'])} & {fmt(r['R_v'])} & "
                            f"{fmt(r['F1'])} " + r'\\')
            out[f"table3_{v['ds']}_{v['seq']}_{v['setting']}_{v['direction']}.tex"] = '\n'.join(rows) + '\n'
    t5 = [v for k, v in results.items() if k.startswith('table5|')]
    g5: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for v in t5:
        g5.setdefault((v['setting'], v['direction']), []).append(v)
    for (setting, direction), vs in sorted(g5.items()):
        vs = sorted(vs, key=lambda v: v['seq'])
        rows = [f'% boreas {setting} {direction}: columns ' + ', '.join(v['seq'] for v in vs)]
        rows.append('Retr. & ' + ' & '.join(fmt(v['retr5']) for v in vs) + r' \\')
        rows.append('+PnP & ' + ' & '.join(fmt(v['pnp5']) for v in vs) + r' \\')
        rows.append('+Verif. & ' + ' & '.join(f"{fmt(v['verif5'])} ({v['n_ret']})" for v in vs) + r' \\')
        out[f'table5_{setting}_{direction}.tex'] = '\n'.join(rows) + '\n'
    return out


def _get(results: Mapping[str, Any], kind: str, fam: str) -> Optional[Dict[str, Any]]:
    return results.get(f'{kind}|{fam}')


def text_numbers(results: Mapping[str, Any], cfg: A.RunConfig) -> Dict[str, Any]:
    """Text numbers that are arithmetic on the cells, keyed by manuscript location (spec 13.4). A location whose
    cells are absent from this run is listed with value None."""
    out: Dict[str, Any] = {}

    def put(loc: str, what: str, val: Any, src: Sequence[str]):
        out[loc] = dict(what=what, value=_jsonable(val), sources=list(src))

    lora = 'LoRA'
    f00 = f'kitti360/0000/c2l/{lora}'
    t2, ex, t3 = _get(results, 'table2', f00), _get(results, 'extras', f00), _get(results, 'table3', f00)
    r5 = t2['retr'].get(5.0) if t2 else None
    p5 = t2['pnp'].get(5.0) if t2 else None
    rec5 = ex['topk_recall'].get('5') if ex else None
    put('experiments.tex:339 / cover_letter (37.7 -> 70.9)', 'KITTI 0000 C->L LoRA Retr.@5 -> +PnP@5', [r5, p5], [f00])
    put('experiments.tex:339 / cover_letter (74.6)', f'KITTI 0000 C->L LoRA top-{cfg.retrieval.K_max} recall@5', rec5, [f00])
    put('discussion.tex (74.6 - 70.9 = 3.7 pp)', 'top-K recall@5 minus +PnP@5',
        None if rec5 is None or p5 is None else rec5 - p5, [f00])
    row20 = next((r for r in (t3 or {}).get('rows', []) if abs(r['s_min'] - 0.20) < 1e-9), None)
    put('experiments.tex:349-350 (422 -> 236, 0.193 m / 0.53 deg)', 'KITTI 0000 C->L LoRA: queries -> returned at '
        's_min 0.20, mean RTE / RRE of the returned', None if not (t2 and row20) else
        [t2['n'], row20['n_ret'], row20['mean_rte'], row20['mean_rre']], [f00])
    put('discussion.tex:10 (75 of 311)', 'KITTI 0000 C->L LoRA rejected among pose-correct / pose-correct',
        None if not ex else [ex['rejected_among_pose_ok'], ex['pose_ok_all']], [f00])
    put('experiments.tex:696 (K sweep 37.7 / 62.1 / 70.9)', 'KITTI 0000 C->L LoRA +PnP@5 at K = 1, 5, 10',
        None if not ex else {k: v['pnp'].get(5.0) for k, v in ex['k_sweep'].items()}, [f00])
    f09 = f'kitti360/0009/c2l/{lora}'
    t309 = _get(results, 'table3', f09)
    r09 = next((r for r in (t309 or {}).get('rows', []) if abs(r['s_min'] - 0.20) < 1e-9), None)
    put('experiments.tex:351 (268 returned, 0.229 m / 0.55 deg)', 'KITTI 0009 C->L LoRA returned at 0.20, mean RTE/RRE',
        None if not r09 else [r09['n_ret'], r09['mean_rte'], r09['mean_rre']], [f09])
    fzs = 'kitti360/0000/c2l/ZS-CLS'
    tz = _get(results, 'table2', fzs)
    put('experiments.tex:613 (2.4 %, 9.2 %, 236 -> 23, 100 -> 95.7 %)', 'KITTI 0000 C->L zero-shot Retr.@5, +PnP@5, '
        'n_ret, +Verif.@5', None if not tz else [tz['retr'].get(5.0), tz['pnp'].get(5.0), tz['n_ret'],
                                                 tz['verif'].get(5.0)], [fzs])
    # Boreas sums (returned counts over seasons) and the CLS-vs-VLAD sentence
    for setting in ('ZS-VLADtm', 'LoRA'):
        for d in ('c2l', 'l2c'):
            cells = [v for k, v in results.items() if k.startswith('table5|') and v['setting'] == setting and
                     v['direction'] == d]
            if cells:
                put(f'experiments.tex:667-680 Boreas {setting} {d} returned sum', 'sum of +Verif. n over seasons',
                    sum(v['n_ret'] for v in cells), [f"boreas/{v['seq']}/{d}/{setting}" for v in cells])
    cv = (results.get('cls_vs_vlad|boreas') or {}).get('pairs') or []
    if cv:
        groups = (('six cross-season pairs', ('spring', 'summer', 'fall')), ('two winter pairs', ('winter',)))
        for name, key in (('CLS', 'cls'), ('VLADtm', 'vlad')):
            for label, seasons in groups:
                sel = [p for p in cv if p['season'] in seasons]
                vals = [p[key] for p in sel]
                probs = [f"{p['season']} {p['direction']}: {p['problem']}" for p in sel if p.get('problem')]
                ok = bool(sel) and all(v is not None for v in vals)
                put(f'experiments.tex:668 {name} R@10@25, {label}',
                    'mean of top-10 recall at 25 m, both descriptors on the matched queries (cands[:10])',
                    dict(mean=float(np.mean(vals)) if ok else None,
                         mean_of_rounded=float(np.mean([round(v, 1) for v in vals])) if ok else None,
                         n=len(sel), values={f"{p['season']} {p['direction']}": p[key] for p in sel},
                         problems=probs),
                    [f"boreas/{p['seq']}/{p['direction']}" for p in sel])
    return out


def write_eval(cfg: A.RunConfig, results: Mapping[str, Any], qrecs: Mapping[str, Sequence[A.QueryRecord]]) -> Path:
    """{work}/eval/{run_id}/: per_query.pt (every query: selected rank, s, eta, rho, r_hi, accepted, T_ab
    estimate, T_w_q estimate and GT, kf, rte/rre - accepted or not), cells.json, tables.md, tables_tex/*.tex
    (manuscript number format, '--', 'P(n)', shading/underline flags), text_numbers.json (keyed by manuscript
    location, with the stale tools/facts-accepted.txt entries), cmrnext_pairs.json, manifest.json (config hash,
    module hashes, chunk ids, adapter hashes, query-list hashes, env)."""
    from lc2rerun import config as CF
    from lc2rerun import store as S
    from lc2rerun.evaluate.candidates import chunks_used
    prob = CF.check_run_id_new(cfg)
    if prob:
        raise A.ConfigError(prob)
    d = Path(cfg.roots.work) / 'eval' / cfg.run_id
    d.mkdir(parents=True, exist_ok=True)
    import torch
    S.save_atomic(_per_query(qrecs, cfg), d / 'per_query.pt')
    S.save_atomic(_jsonable(dict(results)), d / 'cells.json')
    S.save_atomic(tables_md(results), d / 'tables.md')
    for name, txt in tables_tex(results).items():
        S.save_atomic(txt, d / 'tables_tex' / name)
    tn = text_numbers(results, cfg)
    superseded = superseded_artifacts()
    tn['_stale_facts'] = stale_facts(Path(cfg.roots.manuscript), superseded)
    S.save_atomic(_jsonable(tn), d / 'text_numbers.json')
    S.save_atomic(_jsonable(_cmrnext_pairs(qrecs, cfg)), d / 'cmrnext_pairs.json')
    chunks = sorted({c for qs in qrecs.values() for c in chunks_used(qs)})
    manifest = dict(run_id=cfg.run_id, protocol=cfg.protocol, config_hash=CF.config_hash(cfg),
                    config_files=CF.config_files(cfg), config=CF.to_plain(cfg), decisions=CF.decisions_report(cfg),
                    module_hashes=S.module_hashes(S.package_root()), env=S.env_versions(), chunks=chunks,
                    families={fam: dict(n=len(qs), setting_id=qs[0].setting_id if qs else None) for fam, qs in qrecs.items()},
                    query_hashes={k: v.get('queries_hash') for k, v in results.items() if isinstance(v, dict) and 'queries_hash' in v},
                    adapter_hashes={k: v.get('adapter_hash') for k, v in results.items()
                                    if isinstance(v, dict) and v.get('adapter_hash')},
                    final=bool(results.get('_meta', {}).get('final')), torch=torch.__version__, written=time.time())
    try:
        from lc2rerun.regress.gates import gates_state
        manifest['gates'] = gates_state(cfg)
    except Exception as e:  # noqa: BLE001 - the manifest records what it can
        manifest['gates'] = f'unavailable: {e!r}'
    S.save_atomic(_jsonable(manifest), d / 'manifest.json')
    return d


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Stale facts
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def superseded_artifacts() -> List[str]:
    """Artifact directory names of every old result the rerun supersedes (from regress/manifest_old.yaml)."""
    from lc2rerun.evaluate import legacy as L
    names = set()
    try:
        for e in L.load_manifest(L.MANIFEST):
            for p in L.entry_artifacts(e):
                parts = Path(str(p)).parts
                for part in parts:
                    if re.search(r'(20\d{6}|pnp_rerank|pipeline_|zeroshot|confhi|fixedqi|lora_within|r80)', part):
                        names.add(part)
    except Exception:  # noqa: BLE001
        pass
    names |= {'pnp_rerank_table23_r80_20261015', 'pnp_rerank_table23_r80_k5_20261015', '_k5_20261015',
              'pnp_rerank_0009_lora_within_20260402_114433', 'lora_within_20260402_114433'}
    return sorted(names)


def stale_facts(manuscript_root: Path, superseded: Sequence[str]) -> List[Dict[str, str]]:
    """Read-only parse of tools/facts-accepted.txt: entries whose reason names a superseded artifact or value."""
    p = Path(manuscript_root) / FACTS_FILE
    if not p.exists():
        return []
    out = []
    for i, line in enumerate(p.read_text().splitlines(), 1):
        s = line.strip()
        if not s or s.startswith('#') or '\t' not in s:
            continue
        rel, rest = s.split('\t', 1)
        value, _, reason = rest.partition('#')
        hits = [x for x in superseded if x and x in reason]
        if hits:
            out.append(dict(line=str(i), file=rel.strip(), value=value.strip(), reason=reason.strip(),
                            superseded=', '.join(hits)))
    return out


__all__ = ['evaluate_run', 'write_eval', 'stale_facts', 'tables_md', 'tables_tex', 'text_numbers', 'fmt',
           'superseded_artifacts']
