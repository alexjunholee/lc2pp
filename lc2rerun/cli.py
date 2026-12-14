"""Command line of the LC2++ rerun harness (spec sections 5 and 17; contract api.cli_api).

    cd ~/ws_xloc/lc2pp/rerun_20261017
    python3 -m lc2rerun.cli <command> [--config configs/base.yaml [overlay ...]] [--set key=value ...] [options]

CPU steps locally: prefix CUDA_VISIBLE_DEVICES= nice -n 19. Never python -I (local packages live in ~/.local) and
never from /tmp or the session scratchpad (a stray inspect.py there shadows the stdlib); main() refuses both.

Commands (rr = python3 -m lc2rerun.cli)
  frames | prepare     frame tables, GT tables, query and DB lists; adapter.validate()  -> {work}/frames, gt, queries
  render               depth npz cache of every DB, query and LoRA-training row         -> {work}/depth
  retrieve | describe  tops of every (dataset, sequence, direction, setting) [--setting --dataset --seq --direction]
  plan                 --shards N                                                        -> {work}/plan/{plan_id}/
  match                --plan P --shard i/N [--fake] [--limit n] [--ungated]             -> store chunks
  merge                [--from DIR] store index, duplicates, mixed module hashes
  pnp-variants         --presets capnone[,...] --procs N                                 -> pnp/{pnp_id}/ records
  report | evaluate    [--pnp-id --K --final --allow-missing --only REGEX --dry]          -> {work}/eval/{run_id}/
  replay               gate R0 replay of the stored legacy artifacts [--only REGEX --json OUT]
  regress              --gate G|F|GR|R0|P|R1|R2|R3|cpu|all                               -> {work}/regress/gates.json
  bundle-for-colab     --dataset D|code --out DIR [--kind match|retrieval|train --plan P --dry-run --max-keys n]
                                                                                    -> tar parts, 40 MB chunks
  status               gates, stores, plans, free space
  bench                --pairs 100 --procs 1,2,3 --pnp-workers 0,6,10                     -> {work}/bench.json
  show-config          the merged config, its hash, validation problems and the open decisions it runs
  train-lora           [--ds D] [--train-seq S] [--dry-run | --summary]: every adapter the config's LoRA settings
                       read (default) or one; GPU (compute.device)                    -> {work}/adapters/{ds}/{seq}/{recipe}
  import-pilot / dt-diag   need modules that are not implemented yet (exit 5 with the reason)
Exit codes: 0 ok, 2 missing/retry-able, 3 provenance, 4 gate, 5 config (api.EXIT_*).

Only the standard library and lc2rerun.api are imported at module level: spawned PnP workers re-import __main__
(this module under `python3 -m`), so torch and friends are imported inside the commands.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sys
import sysconfig
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from lc2rerun import api as A

RERUN_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = RERUN_ROOT / 'configs' / 'base.yaml'
HF_ENV = {'DINO_WEIGHTS': '/nonexistent/dinov3.pth', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
          'MPLBACKEND': 'Agg', 'PYTHONUNBUFFERED': '1', 'USE_TF': '0', 'USE_FLAX': '0', 'USE_JAX': '0'}


def log(msg: str) -> None:
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Environment guard
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def guard_problems(cwd: Optional[str] = None) -> List[str]:
    """Why this interpreter must not run the harness (empty = fine)."""
    out = []
    if sys.flags.isolated:
        out.append('python -I (isolated mode) drops ~/.local (numpy, torch, cv2) and ignores PYTHONUNBUFFERED; run '
                   'python3 -m lc2rerun.cli without -I')
    cwd = os.path.realpath(cwd or os.getcwd())
    if cwd == '/tmp' or cwd.startswith('/tmp/'):
        out.append(f'cwd {cwd} is under /tmp: a stray module there (e.g. inspect.py) shadows the stdlib; run from '
                   f'{RERUN_ROOT}')
    stdlib = os.path.realpath(sysconfig.get_paths()['stdlib'])
    for mod in ('inspect', 'types', 'json'):
        spec = importlib.util.find_spec(mod)
        origin = os.path.realpath(spec.origin) if spec is not None and spec.origin else None
        if origin is None or not origin.startswith(stdlib + os.sep):
            out.append(f'stdlib module {mod!r} resolves to {origin} (outside {stdlib}); a file in the cwd or on '
                       'PYTHONPATH shadows it')
    return out


BUNDLE_ENV = RERUN_ROOT / 'work' / 'bundle_env.json'    # shipped only inside the Colab code bundle


def set_env() -> None:
    for k, v in HF_ENV.items():
        os.environ.setdefault(k, v)
    # On a Colab VM the code bundle unpacks the DINOv3 HF cache and the torch-hub DINOv2 checkpoint at the absolute
    # paths they had on the build host (HOME there is /root): point HF_HOME / TORCH_HOME at them, so the offline HF
    # load and RoMa find them and store.external_hashes hashes the same files as the gates did.
    if BUNDLE_ENV.is_file():
        try:
            env = json.loads(BUNDLE_ENV.read_text())
        except ValueError:
            env = {}
        for k in ('HF_HOME', 'TORCH_HOME'):
            v = env.get(k)
            if v and k not in os.environ and Path(v).is_dir():
                os.environ[k] = str(v)
    try:
        sys.stdout.reconfigure(line_buffering=True)
        sys.stderr.reconfigure(line_buffering=True)
    except (AttributeError, ValueError):
        pass


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Shared helpers
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

# commands whose outputs feed matching or a final table: --no-validate (inspection only) is refused for them
VALIDATED_COMMANDS = ('plan', 'match', 'pnp-variants', 'report', 'regress')


def load_cfg(args) -> A.RunConfig:
    from lc2rerun import config as CF
    paths = args.config or [str(DEFAULT_CONFIG)]
    overrides = CF.parse_override_args(args.set or [])
    if getattr(args, 'no_validate', False):
        cmd = ALIASES.get(args.cmd, args.cmd)
        if cmd in VALIDATED_COMMANDS:
            raise A.ConfigError(f'--no-validate is for inspection only; {cmd} always validates the config '
                                f'(refused for {", ".join(VALIDATED_COMMANDS)})')
        return CF.load_config_unchecked(paths, overrides)
    return CF.load_config(paths, overrides)


def done_marker(cfg: A.RunConfig, step: str, payload: Dict[str, Any]) -> Path:
    from lc2rerun import config as CF
    from lc2rerun import store as S
    p = Path(cfg.roots.work) / 'done' / f'{step}__{CF.config_hash(cfg)}.done.json'
    S.save_atomic(dict(step=step, run_id=cfg.run_id, protocol=cfg.protocol, config_hash=CF.config_hash(cfg),
                       finished=time.time(), **payload), p)
    return p


def _datasets(cfg: A.RunConfig, only: Optional[str]) -> List[str]:
    if only:
        if only not in cfg.datasets:
            raise A.ConfigError(f'--dataset {only} is not in the config datasets {cfg.datasets}')
        return [only]
    return list(cfg.datasets)


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Commands
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def cmd_frames(cfg: A.RunConfig, args) -> int:
    """Frame tables, GT tables, query and DB lists of every sequence the run reads."""
    import numpy as np
    from lc2rerun import store as S
    from lc2rerun.datasets import get_adapter
    from lc2rerun.retrieval.plugins import query_list
    work = Path(cfg.roots.work)
    summary: Dict[str, Any] = {}
    code = A.EXIT_OK
    for ds in _datasets(cfg, args.dataset):
        ad = get_adapter(ds, cfg)
        probs = ad.validate()
        if probs:
            log(f'{ds}: adapter.validate() problems:\n  - ' + '\n  - '.join(probs))
            if not args.no_validate:
                code = A.EXIT_CONFIG
                summary[ds] = dict(problems=probs)
                continue
        seqs = list(dict.fromkeys(ad.sequences('eval') + ad.sequences('map') + ad.sequences('train')))
        info: Dict[str, Any] = {}
        if hasattr(ad, 'freeze_queries'):                  # VIVID: freeze the protocol-invariant query draw
            for seq in ad.sequences('eval'):
                fp = ad.freeze_queries(seq)
                if fp is not None:
                    log(f'{ds}/{seq}: query list frozen in {fp}')
        for seq in seqs:
            ft = ad.frame_table(seq)
            gt = ad.gt_table(seq)
            S.save_atomic(dict(ds=ds, seq=seq, hash=ft.hash(), rule=ft.rule, n=len(ft), gt_rows=len(ft.gt_rows())),
                          work / 'frames' / ds / f'{seq}.summary.json')
            S.save_atomic(dict(T_w_rgb=gt.T_w_rgb, T_w_dep=gt.T_w_dep, has_rgb=gt.has_rgb, has_dep=gt.has_dep),
                          work / 'gt' / ds / f'{seq}__{gt.gt_id}.npz')
            info[seq] = dict(rows=len(ft), gt_rows=len(ft.gt_rows()), gt_id=gt.gt_id, world=gt.world_id)
            if hasattr(ad, 'summary'):
                try:
                    info[seq]['summary'] = ad.summary(seq)
                except Exception as e:  # noqa: BLE001
                    info[seq]['summary_error'] = repr(e)
        for seq in ad.sequences('eval'):
            for st in cfg.retrieval.settings:
                if st.datasets is not None and ds not in st.datasets:
                    continue
                for d in st.directions:
                    ql = query_list(ad, seq, d, st)
                    db = ad.db(seq, d)
                    S.save_atomic(dict(ds=ds, seq=seq, direction=d, rule=ql.rule, idx=ql.idx, hash=ql.hash(),
                                       query_seq=ql.seq, meta=ql.meta, db_hash=db.hash(), db_n=len(db.refs),
                                       db_rule=db.rule), work / 'queries' / ds / f'{seq}__{d}__{ql.hash()}.json')
                    info[seq].setdefault('lists', {})[f'{st.name}/{d}'] = dict(queries=len(ql.idx), db=len(db.refs))
        if hasattr(ad, 'save_frame_tables'):
            ad.save_frame_tables(seqs)
        summary[ds] = info
        for seq, v in info.items():
            lists = ', '.join(f'{k}: {x["queries"]}q/{x["db"]}db' for k, x in v.get('lists', {}).items())
            log(f'{ds}/{seq}: {v["rows"]} rows, {v["gt_rows"]} GT rows ({v["gt_id"]}) {lists}')
    done_marker(cfg, 'frames', dict(summary={k: list(v) for k, v in summary.items()}))
    S.save_atomic(summary, work / 'frames' / f'summary__{cfg.run_id}.json')
    return code


def _render_rows(cfg: A.RunConfig, ds: str) -> List[tuple]:
    """(ref, variant) pairs to render: query rows (query role), DB rows (db role) of every evaluated direction, and
    LoRA training rows (train depth variant when the adapter defines one)."""
    from lc2rerun.datasets import get_adapter
    from lc2rerun.retrieval.plugins import query_list
    ad = get_adapter(ds, cfg)
    todo = {}
    for seq in ad.sequences('eval'):
        for st in cfg.retrieval.settings:
            if st.datasets is not None and ds not in st.datasets:
                continue
            for d in st.directions:
                ql = query_list(ad, seq, d, st)
                for r in ql.refs():
                    todo[(r, 'query')] = ad.depth_variant(r.seq, 'query')
                for r in ad.db(seq, d).refs:
                    todo[(r, 'db')] = ad.depth_variant(r.seq, 'db')
    for seq in ad.sequences('train'):
        try:
            rows = ad.train_rows(seq, 'lora')
        except Exception:  # noqa: BLE001 - a dataset without LoRA rows for this sequence
            rows = []
        for r in rows:
            try:
                dv = ad.depth_variant(r.seq, 'train')
            except Exception:  # noqa: BLE001 - adapters without a 'train' role use the DB variant
                dv = ad.depth_variant(r.seq, 'db')
            todo[(r, 'train')] = dv
    seen = {}
    for (r, _), v in todo.items():
        seen[(r, v.id())] = (r, v)
    return list(seen.values())


def _render_worker(job):
    """Render-only: writes the npz files and never fills the in-RAM LRU (rr render reads nothing back)."""
    cfg, items = job
    from lc2rerun import render as R
    from lc2rerun.datasets import get_adapter
    n = 0
    for ds, ref, vid_obj in items:
        R.ensure_cached(get_adapter(ds, cfg), ref, vid_obj, Path(cfg.roots.work))
        n += 1
    return n


def cmd_render(cfg: A.RunConfig, args) -> int:
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import multiprocessing as mp
    from lc2rerun import render as R
    from lc2rerun.datasets import get_adapter
    total = 0
    for ds in _datasets(cfg, args.dataset):
        ad = get_adapter(ds, cfg)
        rows = _render_rows(cfg, ds)
        todo = [(ds, r, v) for r, v in rows if not R.cache_path(ad, r, v, Path(cfg.roots.work)).exists()]
        if args.limit:
            todo = todo[: int(args.limit)]
        log(f'{ds}: {len(rows)} depth maps needed, {len(todo)} to render with {args.procs} processes')
        t0 = time.time()
        if int(args.procs) <= 1:
            for i, (d, r, v) in enumerate(todo):
                R.ensure_cached(ad, r, v, Path(cfg.roots.work))
                if (i + 1) % 200 == 0:
                    log(f'  {i + 1}/{len(todo)} ({(time.time() - t0) / (i + 1):.2f} s/map)')
        else:
            chunks = [todo[i::int(args.procs) * 4] for i in range(int(args.procs) * 4)]
            with ProcessPoolExecutor(int(args.procs), mp_context=mp.get_context('spawn')) as pool:
                futs = [pool.submit(_render_worker, (cfg, c)) for c in chunks if c]
                done = 0
                for f in as_completed(futs):
                    done += f.result()
                    log(f'  {done}/{len(todo)} rendered ({time.time() - t0:.0f} s)')
        total += len(todo)
    done_marker(cfg, 'render', dict(rendered=total))
    return A.EXIT_OK


def cmd_retrieve(cfg: A.RunConfig, args) -> int:
    from lc2rerun.datasets import get_adapter
    from lc2rerun.evaluate import metrics as M
    from lc2rerun.retrieval import plugins as PL
    names = [args.setting] if args.setting else [s.name for s in cfg.retrieval.settings]
    out = []
    for name in names:
        st = [s for s in cfg.retrieval.settings if s.name == name]
        if len(st) != 1:
            raise A.ConfigError(f'setting {name!r} not found (or not unique)')
        st = st[0]
        for ds in _datasets(cfg, args.dataset):
            if st.datasets is not None and ds not in st.datasets:
                continue
            ad = get_adapter(ds, cfg)
            for seq in ad.sequences('eval'):
                if args.seq and seq != args.seq:
                    continue
                for d in st.directions:
                    if args.direction and d != args.direction:
                        continue
                    t0 = time.time()
                    tops = PL.run_retrieval(cfg, ds, seq, d, st)
                    Ks = [k for k in cfg.retrieval.K_eval if k <= tops.K_max]
                    try:
                        rc = M.retrieval_cell(tops, ad, cfg.eval, Ks)
                        acc = '/'.join(f'{rc.acc1[k]:.1f}' for k in sorted(rc.acc1))
                        rk = max(Ks)
                        rec = '/'.join(f'{rc.recall_k[(rk, k)]:.1f}' for k in sorted(rc.acc1))
                        msg = f'Acc@1 {acc}, R@{rk} {rec}'
                    except Exception as e:  # noqa: BLE001 - a summary failure must not lose the tops
                        msg = f'(summary failed: {e!r})'
                    log(f'{ds}/{seq}/{d}/{name}: {len(tops.queries.idx)} queries, setting {tops.setting_id}, '
                        f'{msg} ({time.time() - t0:.0f} s)')
                    out.append(dict(ds=ds, seq=seq, direction=d, setting=name, setting_id=tops.setting_id))
    done_marker(cfg, 'retrieve', dict(tops=out))
    return A.EXIT_OK


def cmd_plan(cfg: A.RunConfig, args) -> int:
    from lc2rerun.match import core
    pid = core.plan_pairs(cfg, int(args.shards or cfg.compute.shards))
    print(pid)
    done_marker(cfg, 'plan', dict(plan_id=pid))
    return A.EXIT_OK


def cmd_match(cfg: A.RunConfig, args) -> int:
    from lc2rerun.match import core
    i, n = (int(x) for x in args.shard.split('/'))
    return core.run_shard(cfg, args.plan, i, n, fake=bool(args.fake), limit=args.limit, ungated=bool(args.ungated))


def cmd_merge(cfg: A.RunConfig, args) -> int:
    from lc2rerun import store as S
    root = S.store_root(cfg)
    if args.src:
        rep = S.import_chunks(Path(args.src), root)
        log(f'imported from {args.src}: {json.dumps(rep, default=str)[:400]}')
    out = {}
    for ds in cfg.datasets:
        d = root / ds
        if not d.is_dir():
            continue
        for mid in sorted(p.name for p in d.iterdir() if p.is_dir()):
            st = S.ChunkStore(root, ds, mid)
            rep = st.write_index(Path(cfg.roots.work) / 'store_index' / f'{ds}__{mid}.json')
            st.close()
            out[f'{ds}/{mid}'] = rep
            log(f'{ds}/{mid}: {rep["n_keys"]} keys {rep["states"]}, {rep["n_chunks"]} chunks, '
                f'{len(rep["duplicates"])} duplicates, mixed modules {rep["mixed_modules"]}, '
                f'{len(rep["ungated_chunks"])} ungated, {len(rep["fake_chunks"])} fake, problems {len(rep["problems"])}')
    return A.EXIT_OK


def cmd_pnp_variants(cfg: A.RunConfig, args) -> int:
    from lc2rerun.match import core
    counts = core.pnp_variants(cfg, [p for p in args.presets.split(',') if p], int(args.procs))
    print(json.dumps(counts))
    return A.EXIT_OK


def cmd_report(cfg: A.RunConfig, args) -> int:
    from lc2rerun.evaluate import report as RP
    res, qrecs = RP.evaluate_run(cfg, final=bool(args.final), pnp_id=args.pnp_id, K=args.K,
                                 allow_missing=bool(args.allow_missing), only=args.only, log=log)
    print(RP.tables_md(res))
    if args.dry:
        return A.EXIT_OK
    d = RP.write_eval(cfg, res, qrecs)
    log(f'wrote {d}')
    return A.EXIT_MISSING if res['_meta']['missing'] else A.EXIT_OK


def cmd_replay(cfg: Optional[A.RunConfig], args) -> int:
    from lc2rerun.evaluate import legacy as L
    roots = L.roots_from_cfg(cfg.roots) if cfg is not None else None
    rep = L.run_manifest(L.MANIFEST, roots, args.only, verbose=not args.quiet)
    if args.json:
        from lc2rerun import store as S
        S.save_atomic(rep, Path(args.json))
    return A.EXIT_OK if rep['passed'] else A.EXIT_GATE


def cmd_regress(cfg: A.RunConfig, args) -> int:
    from lc2rerun.regress import gates
    names = {'all': list(A.GATE_ORDER), 'cpu': ['G', 'F', 'GR', 'R0']}.get(args.gate, args.gate.split(','))
    worst = A.EXIT_OK
    for g in names:
        t0 = time.time()
        rec = gates.run_gate(g, cfg)
        log(f'gate {g}: {rec.status.upper()} ({time.time() - t0:.0f} s) {json.dumps(rec.details.get("summary"), default=str)[:600]}')
        if rec.status != 'pass':
            worst = A.EXIT_GATE
    return worst


def cmd_bundle(cfg: A.RunConfig, args) -> int:
    from lc2rerun.tools import bundle as B
    man = B.bundle_plan(cfg, args.dataset, Path(args.out), plan_id=args.plan, dry_run=bool(args.dry_run),
                        max_keys=args.max_keys, kind=args.kind, log=log)
    print(json.dumps({k: v for k, v in man.items() if k != 'env'}, indent=1, default=str))
    return A.EXIT_OK


def cmd_status(cfg: A.RunConfig, args) -> int:
    from lc2rerun import store as S
    from lc2rerun.match import core
    from lc2rerun.regress import gates
    st = gates.gates_state(cfg)
    print('gates:')
    for g, v in st.items():
        extra = f' ({v["reason"]})' if v.get('reason') else ''
        scope = v.get('scope') or {}
        if scope and v['state'] == 'valid':
            extra += f' [{",".join(scope.get("datasets", []))}; {scope.get("protocol")}]'
        print(f'  {g:3s} {v["state"]}{extra}')
    root = S.store_root(cfg)
    print(f'store {root}:')
    for ds in cfg.datasets:
        d = root / ds
        if not d.is_dir():
            continue
        for mid in sorted(p.name for p in d.iterdir() if p.is_dir()):
            s = S.ChunkStore(root, ds, mid)
            ks = s.key_status()
            states = {x: sum(v.state == x for v in ks.values()) for x in ('done', 'err', 'failed_final')}
            print(f'  {ds}/{mid}: {len(ks)} keys {states}, {len(s.match_chunks())} chunks')
            s.close()
    pd = Path(cfg.roots.work) / 'plan'
    plans = sorted(pd.glob('*/plan.json'), key=lambda p: p.stat().st_mtime) if pd.is_dir() else []
    for p in plans[-3:] if not args.plan else [pd / args.plan / 'plan.json']:
        pid = p.parent.name
        try:
            rows = core.shard_status(cfg, pid)
        except A.ApiError as e:
            print(f'plan {pid}: {e}')
            continue
        print(f'plan {pid}: ' + '; '.join(f'shard {r["shard"]}: {r["done"]}/{r["keys"]} done, {r["err"]} err, '
                                         f'{r["failed_final"]} final, {r["missing"]} missing' for r in rows))
    seen = set()
    for path in (Path(cfg.roots.work), S.store_root(cfg)):
        p = path if path.exists() else path.parent
        if p in seen:
            continue
        seen.add(p)
        u = shutil.disk_usage(p)
        print(f'free on {p}: {u.free / 1e9:.1f} GB of {u.total / 1e9:.0f} GB')
    return A.EXIT_OK


def cmd_bench(cfg: A.RunConfig, args) -> int:
    from lc2rerun.match import core
    out = core.bench(cfg, int(args.pairs), [int(x) for x in args.procs.split(',')],
                     [int(x) for x in args.pnp_workers.split(',')])
    print(json.dumps(out.get('recommended'), default=str))
    return A.EXIT_OK


def cmd_show_config(cfg: A.RunConfig, args) -> int:
    from lc2rerun import config as CF
    print(CF.dump_yaml(cfg))
    print(f'# config_hash: {CF.config_hash(cfg)}')
    print(f'# files: {CF.config_files(cfg)}')
    probs = CF.validate(cfg)
    print('# validate: ' + ('ok' if not probs else f'{len(probs)} problem(s)'))
    for p in probs:
        print(f'#   - {p}')
    if args.decisions:
        for d in CF.decisions_report(cfg):
            print(f'# {d["id"]}: {json.dumps(d["value"], default=str)}  (default: {d["default"]})')
    return A.EXIT_OK if not probs else A.EXIT_CONFIG


def cmd_train_lora(cfg: A.RunConfig, args) -> int:
    """Train (or reuse) the LoRA adapters the config's LoRA settings read: every training sequence of every dataset
    by default, or --ds / --train-seq. --dry-run prints each training plan (rows, split, variants, eval-query check)
    without torch; --summary prints the trained adapters' validation metrics (the Q26 A/B compares two configs)."""
    from lc2rerun.retrieval import lora_train as LT
    if args.train_seq and not args.dataset and len(cfg.datasets) > 1:
        raise A.ConfigError('--train-seq needs --ds (the config has several datasets)')
    out_root = Path(cfg.roots.work) / 'adapters'
    jobs = []
    for ds in _datasets(cfg, args.dataset):
        seqs = [args.train_seq] if args.train_seq else LT.needed_train_seqs(cfg, ds)
        if not seqs:
            log(f'{ds}: no LoRA setting runs on {ds}; nothing to train')
        jobs += [(ds, s) for s in seqs]
    if args.summary:
        for ds in dict.fromkeys(d for d, _ in jobs):
            for row in LT.summarize(cfg, out_root, [ds], [s for d, s in jobs if d == ds]):
                print(json.dumps(row, default=str))
        return A.EXIT_OK
    if args.dry_run:
        for ds, seq in jobs:
            plan = LT.training_plan(cfg, ds, seq)
            rh = LT.recipe_hash(cfg, ds)
            d = out_root / ds / seq / rh
            print(json.dumps(dict(plan.summary(), recipe_hash=rh, target=str(d / plan.ckpt_dir),
                                  exists=(d / LT.LOG_NAME).exists(), epochs=LT.epochs_of(cfg, ds),
                                  neg_rule=cfg.lora.neg_rule, revisit_negatives=cfg.lora.revisit_negatives),
                             default=str))
        return A.EXIT_OK
    done = []
    for ds, seq in jobs:
        t0 = time.time()
        p = LT.train_lora(cfg, ds, seq, out_root)
        log(f'{ds}/{seq}: adapter {p} ({time.time() - t0:.0f} s)')
        done.append(dict(ds=ds, train_seq=seq, recipe_hash=LT.recipe_hash(cfg, ds), adapter=str(p)))
    done_marker(cfg, 'train-lora', dict(adapters=done))
    return A.EXIT_OK


def cmd_missing_module(module: str, what: str):
    def run(cfg: A.RunConfig, args) -> int:
        try:
            importlib.import_module(module)
        except ModuleNotFoundError:
            log(f'{what}: {module} is not implemented yet (see docs/STATUS.md)')
            return A.EXIT_CONFIG
        mod = importlib.import_module(module)
        if module.endswith('import_pilot'):
            print(json.dumps(mod.import_pilot(cfg, Path(args.src or cfg.roots.pilot)), default=str))
        elif module.endswith('dt_diag'):
            print(json.dumps(mod.dt_diag(cfg, args.seq), default=str))
        return A.EXIT_OK
    return run


COMMANDS = {
    'frames': cmd_frames, 'prepare': cmd_frames, 'render': cmd_render, 'retrieve': cmd_retrieve,
    'describe': cmd_retrieve, 'plan': cmd_plan, 'match': cmd_match, 'merge': cmd_merge,
    'pnp-variants': cmd_pnp_variants, 'report': cmd_report, 'evaluate': cmd_report, 'replay': cmd_replay,
    'regress': cmd_regress, 'bundle-for-colab': cmd_bundle, 'bundle': cmd_bundle, 'status': cmd_status,
    'bench': cmd_bench, 'show-config': cmd_show_config,
    'train-lora': cmd_train_lora,
    'import-pilot': cmd_missing_module('lc2rerun.tools.import_pilot', 'import-pilot'),
    'dt-diag': cmd_missing_module('lc2rerun.tools.dt_diag', 'dt-diag'),
}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog='python3 -m lc2rerun.cli', description='LC2++ rerun harness')
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--config', nargs='+', action='extend', default=None,
                        help='YAML files in merge order (default configs/base.yaml)')
    common.add_argument('--set', action='append', default=[], metavar='KEY=VALUE', help='dotted override')
    common.add_argument('--no-validate', action='store_true',
                        help='skip config / adapter validation (inspection only; refused for plan, match, '
                             'pnp-variants, report and regress)')
    sub = ap.add_subparsers(dest='cmd', required=True)

    def add(name: str, help_: str, *aliases: str) -> argparse.ArgumentParser:
        return sub.add_parser(name, parents=[common], help=help_, aliases=list(aliases))

    p = add('frames', 'frame/GT tables, query and DB lists', 'prepare')
    p.add_argument('--dataset')
    p = add('render', 'depth npz cache')
    p.add_argument('--dataset')
    p.add_argument('--procs', type=int, default=1)
    p.add_argument('--limit', type=int)
    p = add('retrieve', 'tops of every setting', 'describe')
    p.add_argument('--setting')
    p.add_argument('--dataset')
    p.add_argument('--seq')
    p.add_argument('--direction')
    p = add('plan', 'pair plan')
    p.add_argument('--shards', type=int)
    p = add('match', 'match one shard')
    p.add_argument('--plan', required=True)
    p.add_argument('--shard', required=True, help='i/N')
    p.add_argument('--fake', action='store_true')
    p.add_argument('--limit', type=int)
    p.add_argument('--ungated', action='store_true')
    p = add('merge', 'store index / import a backup')
    p.add_argument('--from', dest='src')
    p = add('pnp-variants', 'CPU PnP presets from stored matches')
    p.add_argument('--presets', required=True)
    p.add_argument('--procs', type=int, default=8)
    p = add('report', 'evaluate and write {work}/eval/{run_id}', 'evaluate')
    p.add_argument('--pnp-id')
    p.add_argument('--K', type=int)
    p.add_argument('--final', action='store_true')
    p.add_argument('--allow-missing', action='store_true')
    p.add_argument('--only')
    p.add_argument('--dry', action='store_true', help='print the tables, write nothing')
    p = add('replay', 'gate R0 replay of stored artifacts')
    p.add_argument('--only')
    p.add_argument('--json')
    p.add_argument('-q', '--quiet', action='store_true')
    p = add('regress', 'run gates')
    p.add_argument('--gate', required=True)
    p = add('bundle-for-colab', 'Colab bundle', 'bundle')
    p.add_argument('--dataset', required=True)
    p.add_argument('--kind', choices=['match', 'retrieval', 'train', 'inputs224'], default='match',
                   help='match: what a GPU match run of the plan reads; retrieval: P1 inputs (query/DB/training '
                        'depth npz and retrieval/training camera images of every evaluation sequence); train: what '
                        'rr train-lora reads (training/validation rows of every adapter the config needs)')
    p.add_argument('--out', required=True)
    p.add_argument('--plan')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--max-keys', type=int)
    p = add('status', 'gates, stores, plans, free space')
    p.add_argument('--plan')
    p = add('bench', 'stage timings and throughput')
    p.add_argument('--pairs', type=int, default=100)
    p.add_argument('--procs', default='1')
    p.add_argument('--pnp-workers', default='0,6,10')
    p = add('show-config', 'merged config, hash, problems')
    p.add_argument('--decisions', action='store_true')
    p = add('train-lora', 'train the LoRA adapters the config needs (March recipe)')
    p.add_argument('--ds', '--dataset', dest='dataset', help='one dataset (default: every dataset of the config)')
    p.add_argument('--train-seq', help='one training sequence (default: every one the LoRA settings read)')
    g = p.add_mutually_exclusive_group()
    g.add_argument('--dry-run', action='store_true', help='print the training plans; no torch, nothing written')
    g.add_argument('--summary', action='store_true', help='print the trained adapters and their validation metrics')
    p = add('import-pilot', 'pilot stores -> chunk store (not implemented yet)')
    p.add_argument('--src')
    p = add('dt-diag', 'camera time offset / clock fit (not implemented yet)')
    p.add_argument('--seq', required=True)
    return ap


ALIASES = {'prepare': 'frames', 'describe': 'retrieve', 'evaluate': 'report', 'bundle': 'bundle-for-colab'}


def main(argv: Optional[Sequence[str]] = None) -> int:
    """python3 -m lc2rerun.cli <cmd> --config configs/base.yaml [overlay ...]; commands of spec section 14.
    Refuses python -I (local packages live in ~/.local) and a cwd under /tmp; checks that stdlib modules
    (inspect, types, json) are not shadowed; returns an EXIT_* code."""
    probs = guard_problems()
    if probs:
        for p in probs:
            print(f'lc2rerun: refusing to run: {p}', file=sys.stderr, flush=True)
        return A.EXIT_CONFIG
    set_env()
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    cmd = ALIASES.get(args.cmd, args.cmd)
    try:
        if cmd == 'replay' and not args.config:
            cfg = None
        else:
            cfg = load_cfg(args)
        return int(COMMANDS[cmd](cfg, args))
    except A.ApiError as e:
        print(f'lc2rerun {cmd}: {type(e).__name__}: {e}', file=sys.stderr, flush=True)
        return e.exit_code
    except KeyboardInterrupt:
        print(f'lc2rerun {cmd}: interrupted', file=sys.stderr, flush=True)
        return A.EXIT_MISSING


if __name__ == '__main__':
    sys.exit(main())
