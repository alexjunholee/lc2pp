"""YAML configuration: load, schema conversion, validator, hash and dump (spec section 16; contract api.config_api).

Files
  configs/base.yaml                  every field of api.RunConfig at its protocol-new default, each open author
                                     decision commented with its id (Q1..Q37)
  configs/{kitti360,vivid,boreas}.yaml   one dataset each (extends base.yaml)
  configs/old/<profile>.yaml         legacy profiles (protocol old:<profile>); they extend a dataset file
  configs/new_*.yaml, hosts/*.yaml   overlays
A file may name its parent with 'extends: <path relative to the file>'. Several files given to load_config are merged
in order (later wins); mappings merge key by key, every other value (lists included) is replaced. Dotted overrides
(e.g. {'eval.selection': 'argmax_eta'}) are applied last.

Conversion is strict: an unknown key, a wrong type or a YAML 1.1 surprise (unquoted on/off/yes/no read as booleans,
unquoted 0000 read as the integer 0) raises ConfigError naming the path, so a typo can never fall back to a default.

validate(cfg) returns every problem (empty = valid); load_config raises ConfigError (exit 5) with the full list.
Rule 10 of spec 16.2 ("run_id is new under {work}/eval") is checked where outputs are written (report.write_eval,
check_run_id_new), not here, so a finished run's config can still be loaded to read its outputs.
"""
from __future__ import annotations

import copy
import dataclasses
import os
import typing
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from . import api as A

RERUN_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = RERUN_ROOT / 'configs'
LEGACY_DIR = CONFIG_DIR / 'old'

# query rules allowed under protocol new, per dataset (legacy rules are refused there)
NEW_QUERY_RULES = {'kitti360': ('eval_block',), 'vivid': ('uniform_gt', 'viable_fixed'),
                   'boreas': ('route_uniform', 'all_local')}
LORA_CKPTS_NEW = ('last', 'best_val', 'inner_val')
VIVID_SOURCES = ('vpr_raw', 'img')
KISS_ICP_SEQS = ('0000', '0009')
YAML_BOOL_WORDS = "on/off/yes/no/true/false (quote them, e.g. baselines: 'off')"


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# YAML files
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def _read_yaml(path: Path) -> Dict[str, Any]:
    import yaml
    try:
        doc = yaml.safe_load(Path(path).read_text())
    except FileNotFoundError:
        raise A.ConfigError(f'config file {path} not found') from None
    except yaml.YAMLError as e:
        raise A.ConfigError(f'{path}: YAML error: {e}') from None
    if doc is None:
        return {}
    if not isinstance(doc, dict):
        raise A.ConfigError(f'{path}: top level must be a mapping, got {type(doc).__name__}')
    return doc


def deep_merge(base: Mapping[str, Any], over: Mapping[str, Any]) -> Dict[str, Any]:
    """Mappings merge key by key; every other value (lists, scalars) is replaced."""
    out = copy.deepcopy(dict(base))
    for k, v in over.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_tree(path: Path, _seen: Optional[Tuple[str, ...]] = None) -> Dict[str, Any]:
    """One YAML file with its 'extends' chain resolved (parent first). Returns the merged mapping without 'extends'
    plus '_files' (the chain, parent first)."""
    path = Path(path).resolve()
    seen = _seen or ()
    if str(path) in seen:
        raise A.ConfigError(f'extends cycle: {" -> ".join(seen + (str(path),))}')
    doc = _read_yaml(path)
    parent = doc.pop('extends', None)
    files = [str(path)]
    if parent:
        parents = parent if isinstance(parent, list) else [parent]
        merged: Dict[str, Any] = {}
        pfiles: List[str] = []
        for p in parents:
            pp = (path.parent / str(p)).resolve()
            sub = load_tree(pp, seen + (str(path),))
            pfiles += sub.pop('_files')
            merged = deep_merge(merged, sub)
        doc = deep_merge(merged, doc)
        files = pfiles + files
    doc['_files'] = files
    return doc


def apply_overrides(tree: Dict[str, Any], overrides: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Dotted overrides {'a.b.c': value}; a string value is parsed as YAML ('argmax_eta', '[1, 5]', 'null')."""
    import yaml
    out = copy.deepcopy(tree)
    for dotted, val in (overrides or {}).items():
        if isinstance(val, str):
            try:
                val = yaml.safe_load(val) if val != '' else ''
            except yaml.YAMLError:
                pass
        node = out
        parts = str(dotted).split('.')
        for p in parts[:-1]:
            if not isinstance(node.get(p), dict):
                node[p] = {} if node.get(p) is None else node[p]
                if not isinstance(node[p], dict):
                    raise A.ConfigError(f'override {dotted}: {p} is not a mapping')
            node = node[p]
        node[parts[-1]] = val
    return out


def parse_override_args(items: Sequence[str]) -> Dict[str, str]:
    """['eval.selection=argmax_eta', ...] -> {'eval.selection': 'argmax_eta'}."""
    out = {}
    for it in items or ():
        if '=' not in it:
            raise A.ConfigError(f'override {it!r} must be key=value')
        k, v = it.split('=', 1)
        out[k.strip()] = v
    return out


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Mapping -> dataclasses (strict)
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

_HINTS: Dict[type, Dict[str, Any]] = {}


def _hints(cls: type) -> Dict[str, Any]:
    if cls not in _HINTS:
        _HINTS[cls] = typing.get_type_hints(cls, vars(A))
    return _HINTS[cls]


def _bad(path: str, want: str, v: Any) -> A.ConfigError:
    hint = ''
    if isinstance(v, bool):
        hint = f'; YAML reads unquoted {YAML_BOOL_WORDS} as booleans'
    elif isinstance(v, int) and want == 'str':
        hint = "; quote names that look like numbers (e.g. '0000')"
    return A.ConfigError(f'{path}: expected {want}, got {type(v).__name__} {v!r}{hint}')


def convert(tp: Any, v: Any, path: str) -> Any:
    """Convert a YAML value to the annotated type (strict)."""
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)
    if tp is Any:
        return v
    if origin is typing.Union:
        if v is None and type(None) in args:
            return None
        errs = []
        for a in args:
            if a is type(None):
                continue
            try:
                return convert(a, v, path)
            except A.ConfigError as e:
                errs.append(str(e))
        raise A.ConfigError(errs[0] if len(errs) == 1 else f'{path}: no type of {tp} fits {v!r}: {errs}')
    if origin is typing.Literal:
        if v not in args:
            raise A.ConfigError(f'{path}: {v!r} not one of {args}')
        return v
    if dataclasses.is_dataclass(tp):
        if isinstance(v, tp):
            return v
        if not isinstance(v, Mapping):
            raise _bad(path, f'mapping for {tp.__name__}', v)
        return build(tp, v, path)
    if origin in (list, List):
        if not isinstance(v, (list, tuple)):
            raise _bad(path, 'list', v)
        (item,) = args or (Any,)
        return [convert(item, x, f'{path}[{i}]') for i, x in enumerate(v)]
    if origin in (tuple, Tuple):
        if not isinstance(v, (list, tuple)):
            raise _bad(path, 'list (tuple)', v)
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(convert(args[0], x, f'{path}[{i}]') for i, x in enumerate(v))
        if args and len(v) != len(args):
            raise A.ConfigError(f'{path}: expected {len(args)} items, got {len(v)}')
        return tuple(convert(a, x, f'{path}[{i}]') for i, (a, x) in enumerate(zip(args, v))) if args else tuple(v)
    if origin in (dict, Dict):
        if not isinstance(v, Mapping):
            raise _bad(path, 'mapping', v)
        kt, vt = args or (Any, Any)
        out = {}
        for k, x in v.items():
            if kt is str and not isinstance(k, str):
                raise A.ConfigError(f'{path}: key {k!r} must be a string (quote it, e.g. \'0000\')')
            out[k] = convert(vt, x, f'{path}.{k}')
        return out
    if tp is str:
        if not isinstance(v, str):
            raise _bad(path, 'str', v)
        return v
    if tp is bool:
        if not isinstance(v, bool):
            raise _bad(path, 'bool', v)
        return v
    if tp is int:
        if isinstance(v, bool):
            raise _bad(path, 'int', v)
        if isinstance(v, int):
            return v
        if isinstance(v, float) and v.is_integer():
            return int(v)
        raise _bad(path, 'int', v)
    if tp is float:
        if isinstance(v, bool):
            raise _bad(path, 'float', v)
        if isinstance(v, (int, float)):
            return float(v)
        if isinstance(v, str):
            try:
                return float(v)               # PyYAML reads 1e-3 (no dot) as a string
            except ValueError:
                pass
        raise _bad(path, 'float', v)
    if isinstance(tp, type):
        if isinstance(v, tp):
            return v
        raise _bad(path, tp.__name__, v)
    return v


def build(cls: type, data: Mapping[str, Any], path: str = '') -> Any:
    """Strict dataclass construction from a mapping (unknown keys raise)."""
    hints = _hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(str(k) for k in data if k not in names)
    if unknown:
        raise A.ConfigError(f'{path or cls.__name__}: unknown key(s) {unknown}; allowed {sorted(names)}')
    kw = {}
    for f in dataclasses.fields(cls):
        if f.name in data:
            kw[f.name] = convert(hints[f.name], data[f.name], f'{path}.{f.name}' if path else f.name)
        elif f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
            raise A.ConfigError(f'{path or cls.__name__}: required key {f.name!r} missing')
    return cls(**kw)


def to_plain(obj: Any) -> Any:
    """Dataclasses / tuples -> plain YAML-safe structures."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_plain(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, Mapping):
        return {k: to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_plain(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Contract functions
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def load_config(paths: Sequence[str], overrides: Optional[Mapping[str, Any]] = None) -> A.RunConfig:
    """Load configs/base.yaml-style YAML files in order (later override earlier; a profile file may name its
    parent with 'extends:'), apply dotted overrides, build RunConfig and run validate(); raise ConfigError."""
    cfg = load_config_unchecked(paths, overrides)
    probs = validate(cfg)
    if probs:
        raise A.ConfigError(f'{len(probs)} config problem(s):\n  - ' + '\n  - '.join(probs))
    return cfg


def load_config_unchecked(paths: Sequence[str], overrides: Optional[Mapping[str, Any]] = None) -> A.RunConfig:
    """load_config without validate() (tests, dump of an invalid config, the validator itself)."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    if not paths:
        raise A.ConfigError('no config file given')
    tree: Dict[str, Any] = {}
    files: List[str] = []
    for p in paths:
        t = load_tree(Path(p))
        files += t.pop('_files')
        tree = deep_merge(tree, t)
    tree = apply_overrides(tree, overrides)
    tree.pop('_files', None)
    if 'run_id' not in tree:
        raise A.ConfigError(f'run_id missing (files {files})')
    cfg = build(A.RunConfig, tree)
    cfg.__dict__['_files'] = files              # provenance only (not a dataclass field, not hashed)
    return cfg


def config_hash(cfg: A.RunConfig) -> str:
    """stable_hash of the config without run_id/notes/roots.work/roots.store/compute (things that do not change
    results)."""
    d = dataclasses.asdict(cfg)
    for k in ('run_id', 'notes', 'compute'):
        d.pop(k, None)
    d['roots'] = {k: v for k, v in d['roots'].items() if k not in ('work', 'store')}
    return A.stable_hash(d)


def dump_yaml(cfg: A.RunConfig) -> str:
    import yaml
    return yaml.safe_dump(to_plain(cfg), sort_keys=False, default_flow_style=None, width=120)


def config_files(cfg: A.RunConfig) -> List[str]:
    return list(cfg.__dict__.get('_files', []))


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Validator
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def known_profiles() -> List[str]:
    return sorted(p.stem for p in LEGACY_DIR.glob('*.yaml')) if LEGACY_DIR.is_dir() else []


def _values(v: Any) -> List[Any]:
    """Values a choices/legacy rule applies to: dict values per entry, everything else as itself."""
    if isinstance(v, Mapping):
        return list(v.values())
    return [v]


def _norm(x: Any) -> Any:
    return tuple(_norm(y) for y in x) if isinstance(x, (list, tuple)) else x


def _in(v: Any, seq: Sequence[Any]) -> bool:
    """Membership with lists == tuples and booleans never equal to 0/1."""
    for s in seq:
        if isinstance(v, bool) != isinstance(s, bool):
            continue
        try:
            if _norm(v) == _norm(s):
                return True
        except Exception:  # noqa: BLE001 - incomparable values are simply not equal
            continue
    return False


def _walk(obj: Any, prefix: str = ''):
    """(dotted path, Field, value) over every field of a config dataclass, recursing into nested dataclasses and
    lists of dataclasses (QueryRule is a value, not a section)."""
    for f in dataclasses.fields(obj):
        v = getattr(obj, f.name)
        path = f'{prefix}{f.name}'
        yield path, f, v
        if dataclasses.is_dataclass(v) and not isinstance(v, A.QueryRule):
            yield from _walk(v, path + '.')
        elif isinstance(v, list) and v and all(dataclasses.is_dataclass(x) for x in v):
            for i, x in enumerate(v):
                yield from _walk(x, f'{path}[{i}].')


def _schema_problems(cfg: A.RunConfig) -> List[str]:
    out = []
    new = not cfg.is_legacy
    for path, f, v in _walk(cfg):
        md = f.metadata or {}
        choices, legacy = md.get('choices'), md.get('legacy') or ()
        if not new:
            continue
        for x in _values(v):
            if legacy and _in(x, legacy):
                dec = f' (open decision {md["decision"]})' if md.get('decision') else ''
                out.append(f'{path} = {x!r} is legacy-only (protocol old:*){dec}')
            elif choices is not None and not _in(x, choices):
                out.append(f'{path} = {x!r} not in {list(choices)} under protocol new')
    return out


def _vivid_dt_problems(cfg: A.RunConfig) -> List[str]:
    vc = cfg.vivid
    seqs = list(vc.eval_seqs) + list(vc.train_seq.values())
    if vc.db.startswith('cross:'):
        m = vc.db[6:]
        if m not in ('', 'train'):
            seqs.append(m)
    out = []
    fitted: Dict[str, float] = {}
    if vc.dt_source == 'fitted':
        p = vc.dt_fitted_file
        if not p or not Path(p).exists():
            return [f'vivid.dt_source fitted needs an existing vivid.dt_fitted_file (got {p!r})']
        import json
        try:
            blob = json.loads(Path(p).read_text())
        except ValueError as e:
            return [f'vivid.dt_fitted_file {p}: not JSON ({e})']
        if isinstance(blob, dict) and isinstance(blob.get('dt'), dict):
            blob = blob['dt']
        if isinstance(blob, dict) and 'seq' in blob and 'dt' in blob:
            fitted = {str(blob['seq']): blob['dt']}
        elif isinstance(blob, dict):
            fitted = {str(k): (v['dt'] if isinstance(v, dict) else v) for k, v in blob.items()}
    diag: Dict[str, Any] = {}
    if vc.dt_source == 'diag' or vc.pose_time == 'diag':
        p = vc.diag_file
        if not p or not Path(p).exists():
            return out + [f'vivid.dt_source / pose_time diag need an existing vivid.diag_file (tools/dt_diag.py '
                          f'clocks.json; got {p!r})']
        import json
        try:
            blob = json.loads(Path(p).read_text())
        except ValueError as e:
            return out + [f'vivid.diag_file {p}: not JSON ({e})']
        if blob.get('format') != 'lc2rerun.dt_diag.clocks.v1':
            return out + [f'vivid.diag_file {p}: format {blob.get("format")!r} is not lc2rerun.dt_diag.clocks.v1']
        diag = blob.get('sessions') or {}
    for s in dict.fromkeys(seqs):
        if vc.dt_source == 'eval':
            ok = s in vc.dt_offset
        elif vc.dt_source == 'march':
            ok = s in vc.dt_march or s in vc.dt_offset
        elif vc.dt_source == 'fitted':
            ok = s in fitted
        elif vc.dt_source == 'line':
            ok = s in vc.dt_line_seqs     # one clock line for the recording day; a sequence off that day has none
        elif vc.dt_source == 'diag':
            ok = s in diag and 'rigid' in (diag[s].get('camera_dt') or {})
        else:
            ok = True     # the schema check reports the unknown dt_source
        if not ok:
            out.append(f'VIVID {s}: no camera dt under vivid.dt_source {vc.dt_source!r} (one dt per sequence, '
                       f'used by match/retrieval/train/GT; city_val1/val2 need dt_source fitted with dt-diag)')
        if vc.pose_time == 'diag' and not (s in diag and 'dt_slam' in diag[s]):
            out.append(f'VIVID {s}: vivid.pose_time diag needs dt_slam for {s} in vivid.diag_file')
    return out


def _env_of(seq: str) -> str:
    return 'campus' if seq.startswith('campus') else 'city'


def validate(cfg: A.RunConfig) -> List[str]:
    """Return all problems (empty = valid): values outside 'choices' under protocol new, legacy_only_values()
    under protocol new, cross-field rules of spec section 13 (one dt per sequence used everywhere; lora.fill_px
    equals depth.fill_px; no city sequence evaluated with an adapter trained on it; acc5 query side labelled;
    one eval.pnp_id per run; cross-session VIVID needs alignment_file; run_id new)."""
    out: List[str] = []
    new = not cfg.is_legacy
    # protocol / identity
    if cfg.protocol != 'new' and not cfg.protocol.startswith('old:'):
        out.append(f"protocol must be 'new' or 'old:<profile>', got {cfg.protocol!r}")
    if cfg.is_legacy:
        prof = cfg.protocol[4:]
        if prof not in known_profiles():
            out.append(f'protocol {cfg.protocol}: no configs/old/{prof}.yaml (known: {known_profiles()})')
    if not cfg.run_id or any(c in cfg.run_id for c in ' /|@#\n'):
        out.append(f'run_id {cfg.run_id!r} must be non-empty without spaces or / | @ #')
    bad_ds = [d for d in cfg.datasets if d not in A.DATASETS]
    if bad_ds:
        out.append(f'datasets {bad_ds} unknown (allowed {list(A.DATASETS)})')
    if len(set(cfg.datasets)) != len(cfg.datasets):
        out.append(f'datasets {cfg.datasets} repeat an entry')
    # 1. choices and legacy-only values
    out += _schema_problems(cfg)
    # retrieval settings
    names = [s.name for s in cfg.retrieval.settings]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        out.append(f'retrieval.settings: names {dup} are not unique')
    for i, s in enumerate(cfg.retrieval.settings):
        p = f'retrieval.settings[{i}] ({s.name})'
        bad = [d for d in s.directions if d not in ('c2l', 'l2c', 'c2c', 'l2l')]
        if bad:
            out.append(f'{p}: directions {bad} unknown')
        if s.datasets is not None and [d for d in s.datasets if d not in A.DATASETS]:
            out.append(f'{p}: datasets {s.datasets} include unknown names')
        if s.match and [d for d in s.directions if d not in ('c2l', 'l2c')]:
            out.append(f'{p}: match: true runs c2l/l2c only (c2c/l2l rows are retrieval-only or deferred)')
        if s.readout not in ('cls', 'vlad'):
            out.append(f'{p}: readout {s.readout!r} not in [cls, vlad]')
        ext = s.external or {}
        if new and ext.get('adapter_dirs'):
            out.append(f'{p}: external.adapter_dirs (old checkpoints) is legacy-only')
        trained = set(ext.get('train_seqs') or ())
        if new and trained:
            ev = set(cfg.kitti360.seqs) | set(cfg.vivid.eval_seqs)
            if trained & ev:
                out.append(f'{p}: baseline trained on evaluation sequence(s) {sorted(trained & ev)}')
        if s.plugin == 'external' and not ext.get('files'):
            out.append(f'{p}: plugin external needs external.files')
    # 9. K
    if cfg.retrieval.K_eval and int(cfg.retrieval.K_max) < max(cfg.retrieval.K_eval):
        out.append(f'retrieval.K_max {cfg.retrieval.K_max} < max(retrieval.K_eval) {max(cfg.retrieval.K_eval)}')
    if any(int(k) < 1 for k in cfg.retrieval.K_eval):
        out.append('retrieval.K_eval entries must be >= 1')
    # PnP presets
    for n in cfg.matching.pnp_at_match:
        if n not in A.PNP_PRESETS:
            out.append(f'matching.pnp_at_match: unknown preset {n!r} ({sorted(A.PNP_PRESETS)})')
    if not cfg.matching.pnp_at_match:
        out.append('matching.pnp_at_match is empty')
    if cfg.eval.pnp_id not in A.PNP_PRESETS:
        out.append(f'eval.pnp_id {cfg.eval.pnp_id!r} is not a PnP preset ({sorted(A.PNP_PRESETS)})')
    if [d for d in cfg.eval.table3_directions if d not in ('c2l', 'l2c')]:
        out.append(f'eval.table3_directions {cfg.eval.table3_directions} must be c2l/l2c')
    # 3. LoRA fill
    if new and cfg.lora.fill_px is not None and int(cfg.lora.fill_px) != int(cfg.depth.fill_px):
        out.append(f'lora.fill_px {cfg.lora.fill_px} != depth.fill_px {cfg.depth.fill_px} (LoRA must train on the '
                   'evaluation depth)')
    if new:
        for ds, c in cfg.lora.ckpt.items():
            if c not in LORA_CKPTS_NEW and c != 'best_on_eval':
                out.append(f'lora.ckpt.{ds} = {c!r} not in {list(LORA_CKPTS_NEW)}')
    # query rules
    if new:
        for ds, rule in (('kitti360', cfg.kitti360.queries), ('vivid', cfg.vivid.queries),
                         ('boreas', cfg.boreas.query_rule)):
            if ds in cfg.datasets and rule.rule not in NEW_QUERY_RULES[ds]:
                out.append(f'{ds} query rule {rule.rule!r} is legacy-only (protocol new allows {list(NEW_QUERY_RULES[ds])})')
    # VIVID
    if 'vivid' in cfg.datasets:
        vc = cfg.vivid
        out += _vivid_dt_problems(cfg)
        for purpose in ('match', 'retrieval', 'train'):
            for k, src in getattr(vc.camera_source, purpose).items():
                if src not in VIVID_SOURCES:
                    out.append(f'vivid.camera_source.{purpose}.{k} = {src!r} not in {list(VIVID_SOURCES)}')
        # 4. no evaluation of the training session of its environment
        if new:
            for s in vc.eval_seqs:
                if vc.train_seq.get(_env_of(s)) == s:
                    out.append(f'vivid.eval_seqs: {s} is the {_env_of(s)} LoRA training session (legacy-only)')
        # 6. cross-session DB (protocol new: the per-row, per-pass GT v3 of tools/xsession_gt.py)
        if vc.db != 'within':
            if not vc.db.startswith('cross:'):
                out.append(f"vivid.db must be 'within' or 'cross:<session>', got {vc.db!r}")
            elif not vc.alignment_file or not Path(vc.alignment_file).exists():
                out.append(f'vivid.db {vc.db!r} needs an existing vivid.alignment_file (no-GPS session alignment, Q2)')
            elif new:
                import json
                try:
                    blob = json.loads(Path(vc.alignment_file).read_text())
                except ValueError as e:
                    blob = {}
                    out.append(f'vivid.alignment_file {vc.alignment_file}: not JSON ({e})')
                if blob and blob.get('format') != 'lc2rerun.xsession_gt.v3':
                    out.append(f'vivid.alignment_file {vc.alignment_file}: the single rigid session alignment is '
                               'legacy-only; protocol new needs the GT v3 file (format lc2rerun.xsession_gt.v3)')
                elif blob:
                    m = vc.db[6:]
                    for s in vc.eval_seqs:
                        sess = (blob.get('sessions') or {}).get(s)
                        want = vc.train_seq.get(_env_of(s)) if m in ('', 'train') else m
                        if not sess or sess.get('map') != want:
                            out.append(f'vivid.alignment_file has no {s} -> {want} GT')
                        elif sess.get('convention') == 'slam' and vc.pose_time != 'diag':
                            out.append(f'vivid.alignment_file: the {s} GT uses the SLAM pose-time convention; it '
                                       'needs vivid.pose_time diag')
        if vc.queries.rule == 'uniform_gt' and (vc.queries.n is None or vc.queries.seed is None):
            out.append('vivid.queries uniform_gt needs n and seed')
    # 5. acc5
    if cfg.depth.variant == 'acc5':
        l2c = [s for s in cfg.retrieval.settings if 'l2c' in s.directions and s.match]
        if cfg.depth.acc_query_side == 'gt_upper_bound':
            unl = [s.name for s in l2c if 'upper_bound' not in s.labels]
            if unl:
                out.append(f'depth acc5 with acc_query_side gt_upper_bound: L->C settings {unl} need the label '
                           "'upper_bound'")
        elif cfg.depth.acc_query_side == 'odometry':
            if 'kitti360' in cfg.datasets:
                if cfg.kitti360.acc_odometry != 'kiss_icp':
                    out.append('depth acc5 odometry on KITTI needs kitti360.acc_odometry: kiss_icp')
                miss = [s for s in cfg.kitti360.seqs if s not in KISS_ICP_SEQS]
                if miss:
                    out.append(f'KITTI acc5 odometry: no KISS-ICP odometry for {miss} (exists for {list(KISS_ICP_SEQS)})')
            for ds in ('vivid', 'boreas'):
                if ds in cfg.datasets and l2c:
                    out.append(f'depth acc5 odometry: no odometry source for {ds} (use gt_upper_bound with the label)')
        if cfg.depth.acc_deskew and 'vivid' in cfg.datasets:
            out.append('depth.acc_deskew is not implemented for VIVID')
    # 7. Boreas other_drive
    if 'boreas' in cfg.datasets and cfg.boreas.lora_train == 'other_drive':
        p = Path(cfg.roots.boreas) / cfg.boreas.other_drive / 'applanix' / 'camera_poses.csv'
        if not p.exists():
            out.append(f'boreas.lora_train other_drive needs applanix poses ({p} missing)')
    # 8. acceptance
    acc = cfg.eval.acceptance
    if acc.rule in ('plaus', 'both') and (not acc.bounds_file or not Path(acc.bounds_file).exists()):
        out.append(f'eval.acceptance.rule {acc.rule} needs an existing bounds_file (Q37)')
    if acc.rule == 'rho' and acc.rho_min is None:
        out.append("eval.acceptance.rule rho needs rho_min")
    if not 0.0 <= float(acc.s_min) <= 1.0:
        out.append(f'eval.acceptance.s_min {acc.s_min} outside [0, 1]')
    # compute
    if int(cfg.compute.shards) < 1 or int(cfg.compute.flush_every) < 1:
        out.append('compute.shards and compute.flush_every must be >= 1')
    # gates (2026-10-17 review): protocol new cannot drop a default gate, and only the pilot profiles may match
    # ungated (legacy matching is never gated; its chunks go to a separate store and never enter --final)
    out += gate_problems(cfg)
    if new and (len(cfg.eval.pose_ok) != 2 or cfg.eval.pose_ok[1] is None):
        out.append(f'eval.pose_ok {list(cfg.eval.pose_ok)}: a pose criterion without a rotation term (rte only) is '
                   'legacy-only')
    return out


def gate_problems(cfg: A.RunConfig) -> List[str]:
    out = []
    g, dflt = cfg.gates, A.GatesCfg()
    unknown = [x for x in list(g.before_match) + list(g.before_final) if x not in A.GATE_ORDER]
    if unknown:
        out.append(f'gates: unknown gate names {unknown} (known {list(A.GATE_ORDER)})')
    if not cfg.is_legacy:
        miss = [x for x in dflt.before_match if x not in g.before_match]
        if miss:
            out.append(f'gates.before_match lacks {miss} under protocol new (it must contain {dflt.before_match})')
        miss = [x for x in dflt.before_final if x not in g.before_final]
        if miss:
            out.append(f'gates.before_final lacks {miss} under protocol new (it must contain {dflt.before_final})')
    if g.allow_ungated and not cfg.protocol.startswith('old:pilot'):
        out.append(f'gates.allow_ungated: true is allowed only under the pilot profiles (old:pilot*), not '
                   f'{cfg.protocol}')
    return out


def check_run_id_new(cfg: A.RunConfig) -> Optional[str]:
    """Rule 10 of spec 16.2: the problem string when {work}/eval/{run_id} already holds outputs, else None."""
    d = Path(cfg.roots.work) / 'eval' / cfg.run_id
    if d.exists() and any(d.iterdir()):
        return f'run_id {cfg.run_id!r} already has outputs under {d}; choose a new run_id (outputs are written once)'
    return None


def decisions_report(cfg: A.RunConfig) -> List[Dict[str, Any]]:
    """Every open author decision with the value this config runs (for rr show-config and the eval manifest)."""
    out = []
    for d in A.OPEN_DECISIONS:
        vals = {}
        for p in d.paths:
            node: Any = cfg
            try:
                for part in p.split('.'):
                    node = getattr(node, part)
                vals[p] = to_plain(node)
            except AttributeError:
                vals[p] = '?'
        out.append(dict(id=d.id, paths=list(d.paths), value=vals, default=d.default, question=d.question))
    return out


__all__ = ['load_config', 'load_config_unchecked', 'validate', 'gate_problems', 'config_hash', 'dump_yaml', 'check_run_id_new',
           'decisions_report', 'known_profiles', 'parse_override_args', 'deep_merge', 'build', 'to_plain',
           'CONFIG_DIR', 'RERUN_ROOT']
