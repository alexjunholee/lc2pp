"""Append-only chunk store of raw matches and PnP records (docs/RERUN_SPEC_v2.md section 11.3; api.MatchStore).

Layout (one store per (dataset, matcher_id)):

    {root}/{ds}/{matcher_id}/{writer}/c{n:06d}.m.npz             MatchRecords of <= flush_every keys (written FIRST)
    {root}/{ds}/{matcher_id}/{writer}/c{n:06d}.p.pkl             PairRecords + ChunkHeader (written LAST = commit)
    {root}/{ds}/{matcher_id}/pnp/{pnp_id}/{writer}/v{n:06d}.p.pkl  post-hoc PnP variant records (records only)
    {root}/{ds}/{matcher_id}/orphans/{writer}/                   .m.npz found without their .p.pkl (never read)

Rules
  * Every chunk file is written once: bytes go to <name>.tmp, are fsynced, then os.replace'd; the directory is
    fsynced. Nothing is appended to or rewritten in an existing file, and chunk numbers are never reused (orphans
    keep their number), so a by-name backup (rsync --ignore-existing) never pairs a new .p.pkl with an old .m.npz.
  * A key is committed iff it appears in a .p.pkl whose .m.npz (same number, sha256 recorded inside the .p.pkl)
    exists. The done-set is built from the small .p.pkl files only.
  * One writer directory has one live writer (fcntl lock on {writer}/.lock). Orphans and stale .tmp files are cleaned
    only by the writer of that directory, on open, under its lock. A read-only open (rr status / plan / report /
    merge) never moves or deletes anything, so a file that a copier is still bringing in (rsync, import_chunks) is
    never mistaken for an orphan. Backups enter a store only through import_chunks, which copies .m.npz then
    .p.pkl under the destination writer directory's lock.
  * Legacy protocols (old:<profile>) use their own root {store}/_legacy/<profile> (store_root), so chunks matched
    under an old protocol are never reused as 'done' by protocol new, and never reach a --final evaluation.
  * Resolution of several records of one (key, pnp_id) (retries, local + Colab duplicates, imported pilot pairs):
    a non-err record beats any err record; among non-err records seeded=True beats seeded=False, then the earliest
    commit (ChunkHeader.ended) wins; among err records the latest attempt wins. Duplicates are logged.
  * KeyStatus (match-time records only): 'done' when a non-err record exists, else 'failed_final' when the number
    of attempts reached max_attempts, else 'err' (retried on resume).

Also here: save_atomic / load_or_bak for single mutable files (previous version kept as .bak), per-module sha256
hashes (gate binding), external hashes (MINIMA weights, MINIMA + RoMa source tree, DINOv2 hub weights used by RoMa,
HF snapshot), environment versions, chunk import from a backup tree, the merge index, and md5 manifests for the
Colab backup.
"""
from __future__ import annotations

import dataclasses
import errno
import fcntl
import hashlib
import io
import json
import os
import pickle
import platform
import re
import shutil
import socket
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from . import api as A

FORMAT = 'lc2rerun.chunk.v1'
COMPRESS = True                 # savez_compressed for .m.npz (int16 pixels, float16 conf; ~140 KB/pair raw)
M_CACHE_CHUNKS = 4              # decoded .m.npz chunks kept in RAM by matches()
_C_RE = re.compile(r'^c(\d{6})\.(m\.npz|p\.pkl)$')
_V_RE = re.compile(r'^v(\d{6})\.p\.pkl$')
_ANY_N_RE = re.compile(r'^[cv](\d{6})\.')
RESERVED_DIRS = ('pnp', 'orphans')


class StoreBusy(A.ApiError):
    """Another live process holds this writer directory (the same shard started twice). Retry later."""
    exit_code = A.EXIT_MISSING


class StoreReadOnly(A.ApiError):
    exit_code = A.EXIT_CONFIG


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Low-level atomic writes
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════


def _fsync_dir(d: Path) -> None:
    try:
        fd = os.open(str(d), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _test_hook(stage: str, n: int) -> None:
    """Crash-test hook (tests/test_core.py): LC2RERUN_STORE_KILL_AT='<stage>:<n>' makes the writer stop at <stage>
    ('m_partial', 'm_done', 'p_partial', 'v_partial') of chunk number n and write the marker file
    LC2RERUN_STORE_KILL_MARK. LC2RERUN_STORE_KILL_MODE 'exit' (default) then ends the process with os._exit(137)
    (no finally, no atexit, no flush: the on-disk state of a SIGKILL); 'sleep' waits to be SIGKILLed externally."""
    spec = os.environ.get('LC2RERUN_STORE_KILL_AT')
    if not spec:
        return
    st, _, nn = spec.partition(':')
    if st != stage or (nn and int(nn) != n):
        return
    mark = os.environ.get('LC2RERUN_STORE_KILL_MARK')
    if mark:
        Path(mark).write_text(f'{stage}:{n}\n')
    if os.environ.get('LC2RERUN_STORE_KILL_MODE', 'exit') == 'sleep':
        time.sleep(3600)
    os._exit(137)


def _write_once(path: Path, data: bytes, stage: str = '', n: int = -1) -> None:
    """Write bytes to a new file: <name>.tmp, fsync, os.replace, fsync dir. Refuses to overwrite."""
    if path.exists():
        raise FileExistsError(f'{path} exists; store files are written once')
    tmp = path.with_name(path.name + '.tmp')
    partial = bool(stage) and os.environ.get('LC2RERUN_STORE_KILL_AT', '').split(':')[0] == stage + '_partial'
    with open(tmp, 'wb') as f:
        if partial:                      # crash test: half the bytes on disk, then (maybe) stop for SIGKILL
            half = len(data) // 2
            f.write(data[:half])
            f.flush()
            os.fsync(f.fileno())
            _test_hook(stage + '_partial', n)
            f.write(data[half:])
        else:
            f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)
    if stage:
        _test_hook(stage + '_done', n)


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: Path, bufsize: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(bufsize), b''):
            h.update(chunk)
    return h.hexdigest()


def md5_file(path: Path, bufsize: int = 1 << 22) -> str:
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(bufsize), b''):
            h.update(chunk)
    return h.hexdigest()


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# save_atomic / load_or_bak (single mutable files: gates.json, plans, tops, indices)
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════


def _json_default(o: Any) -> Any:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    if dataclasses.is_dataclass(o) and not isinstance(o, type):
        return dataclasses.asdict(o)
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    raise TypeError(f'not JSON serialisable: {type(o).__name__}')


def _serialise(obj: Any, path: Path) -> bytes:
    ext = path.suffix.lower()
    if ext == '.json':
        return json.dumps(obj, default=_json_default, indent=1, sort_keys=False).encode()
    if ext == '.pkl':
        return pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    if ext == '.npz':
        buf = io.BytesIO()
        np.savez_compressed(buf, **dict(obj))
        return buf.getvalue()
    if ext == '.npy':
        buf = io.BytesIO()
        np.save(buf, np.asarray(obj), allow_pickle=False)
        return buf.getvalue()
    if ext == '.pt':
        import torch
        buf = io.BytesIO()
        torch.save(obj, buf)
        return buf.getvalue()
    if ext in ('.yaml', '.yml'):
        import yaml
        return yaml.safe_dump(obj, sort_keys=False).encode()
    if isinstance(obj, bytes):
        return obj
    if isinstance(obj, str):
        return obj.encode()
    raise ValueError(f'save_atomic: no serialiser for {path.name} ({type(obj).__name__})')


def _deserialise(path: Path, fmt: Optional[Path] = None) -> Any:
    """Load path; the format comes from fmt (the original name, for a .bak copy) or from path itself."""
    ext = (fmt or path).suffix.lower()
    if ext == '.json':
        with open(path) as f:
            return json.load(f)
    if ext == '.pkl':
        with open(path, 'rb') as f:
            return pickle.load(f)
    if ext == '.npz':
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    if ext == '.npy':
        return np.load(path, allow_pickle=False)
    if ext == '.pt':
        import torch
        return torch.load(path, map_location='cpu', weights_only=False)
    if ext in ('.yaml', '.yml'):
        import yaml
        with open(path) as f:
            return yaml.safe_load(f)
    return path.read_text()


def save_atomic(obj: Any, path: Path) -> None:
    """Write to path.tmp, fsync, os.replace (single files such as gates.json, plans, tops). Keeps the previous
    version as .bak (pilot behaviour) for mutable files only."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = _serialise(obj, path)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    if path.exists():        # a mutable file: keep the previous version; path itself never disappears
        bak = path.with_name(path.name + '.bak')
        try:
            if bak.exists() or bak.is_symlink():
                bak.unlink()
            os.link(path, bak)
        except OSError:
            shutil.copy2(path, bak)
    os.replace(tmp, path)
    _fsync_dir(path.parent)


def load_or_bak(path: Path) -> Any:
    """Load path, or its .bak when path is missing or unreadable. None when neither exists; raises when both exist
    and neither can be read (data is never silently replaced by an empty object)."""
    path = Path(path)
    errs = []
    for p in (path, path.with_name(path.name + '.bak')):
        if p.exists():
            try:
                obj = _deserialise(p, path)
                if p != path:
                    print(f'[store] {path.name} unreadable or missing; using {p.name}', file=sys.stderr, flush=True)
                return obj
            except Exception as e:  # noqa: BLE001 - report and try the backup
                errs.append(f'{p.name}: {e!r}')
    if errs:
        raise OSError(f'cannot read {path} or its .bak: {errs}')
    return None


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Records <-> plain dicts (pickles never depend on class layout)
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

_PR_FIELDS = tuple(f.name for f in dataclasses.fields(A.PairRecord))
_CH_FIELDS = tuple(f.name for f in dataclasses.fields(A.ChunkHeader))


def _pr_to_dict(r: A.PairRecord) -> Dict[str, Any]:
    return {k: getattr(r, k) for k in _PR_FIELDS}


def _pr_from_dict(d: Dict[str, Any]) -> A.PairRecord:
    return A.PairRecord(**{k: d[k] for k in _PR_FIELDS if k in d})


def _ch_to_dict(h: A.ChunkHeader) -> Dict[str, Any]:
    return {k: getattr(h, k) for k in _CH_FIELDS}


def _ch_from_dict(d: Dict[str, Any]) -> A.ChunkHeader:
    kw = {k: d[k] for k in _CH_FIELDS if k in d}
    if 'load_avg' in kw:
        kw['load_avg'] = tuple(kw['load_avg'])
    return A.ChunkHeader(**kw)


def pnp_full_id(pnp_id: str) -> str:
    """Accept a preset name ('cap30') or a full PnPConfig.pnp_id(); return the full id records carry."""
    return A.PNP_PRESETS[pnp_id].pnp_id() if pnp_id in A.PNP_PRESETS else pnp_id


def _check_name(s: str, what: str) -> str:
    if not s or '/' in s or s in ('.', '..') or s.startswith('.') or any(c in s for c in A.FORBIDDEN_IN_IDS):
        raise ValueError(f'invalid {what} {s!r}')
    return s


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# The chunk store
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════


@dataclasses.dataclass
class _Chunk:
    chunk_id: str
    kind: str                     # 'match' | 'pnp'
    path: Path                    # the .p.pkl
    header: A.ChunkHeader
    keys: List[str]
    slots: List[int]
    m_path: Optional[Path]
    m_sha: Optional[str]
    m_size: Optional[int]
    ts: float


@dataclasses.dataclass
class _Occ:
    """One occurrence of a key in a match-time chunk."""
    chunk_id: str
    slot: int
    err: bool
    attempt: int
    seeded: bool
    ts: float
    recs: Dict[str, A.PairRecord] = dataclasses.field(default_factory=dict)   # pnp_id -> record of this occurrence


def _rank(err: bool, attempt: int, seeded: bool, ts: float, chunk_id: str) -> Tuple:
    """Smaller is better: non-err first (seeded, then earliest commit); err records: latest attempt first."""
    if not err:
        return (0, 0 if seeded else 1, ts, chunk_id)
    return (1, -int(attempt), -ts, chunk_id)


class _DirLock:
    def __init__(self, d: Path, blocking: bool = False):
        d.mkdir(parents=True, exist_ok=True)
        self.path = d / '.lock'
        self.fd = os.open(str(self.path), os.O_RDWR | os.O_CREAT, 0o664)
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except OSError as e:
            os.close(self.fd)
            self.fd = None
            if e.errno in (errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES):
                raise StoreBusy(f'writer directory {d} is locked by another live process') from None
            raise

    def release(self) -> None:
        if self.fd is not None:
            try:
                fcntl.flock(self.fd, fcntl.LOCK_UN)
            finally:
                os.close(self.fd)
                self.fd = None


class ChunkStore:
    """api.MatchStore implementation. writer None = read-only merged view over every writer directory."""

    def __init__(self, root: Path, ds: str, matcher_id: str, writer: Optional[str] = None, *, verify: bool = True):
        self.root = Path(root)
        self.ds = _check_name(ds, 'dataset')
        self.matcher_id = _check_name(matcher_id, 'matcher_id')
        self.writer = _check_name(writer, 'writer') if writer is not None else None
        if self.writer in RESERVED_DIRS:
            raise ValueError(f'writer name {self.writer!r} is reserved')
        self.base = self.root / ds / matcher_id
        self.verify = verify
        self.max_attempts = A.MAX_ATTEMPTS
        self.problems: List[str] = []
        self.duplicates: List[Dict[str, Any]] = []
        self._chunks: Dict[str, _Chunk] = {}
        self._occ: Dict[str, List[_Occ]] = {}
        self._recs: Dict[Tuple[str, str], Tuple[Tuple, A.PairRecord]] = {}
        self._status_cache: Optional[Dict[str, A.KeyStatus]] = None
        self._mcache: 'OrderedDict[str, Dict[str, np.ndarray]]' = OrderedDict()
        self._verified: set = set()
        self._locks: Dict[Path, _DirLock] = {}
        self._next_n: Dict[Path, int] = {}
        if self.writer is not None:
            self._lock_dir(self.base / self.writer)
        self.refresh()

    # ── locking and housekeeping ──────────────────────────────────────────────────────────────────────────

    def _lock_dir(self, d: Path) -> None:
        if d not in self._locks:
            self._locks[d] = _DirLock(d)

    def close(self) -> None:
        for lk in self._locks.values():
            lk.release()
        self._locks.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass

    def _writer_dirs(self) -> List[Path]:
        if not self.base.is_dir():
            return []
        return sorted(p for p in self.base.iterdir() if p.is_dir() and p.name not in RESERVED_DIRS
                      and not p.name.startswith('.'))

    def _variant_dirs(self) -> List[Tuple[str, Path]]:
        pd = self.base / 'pnp'
        out = []
        if pd.is_dir():
            for v in sorted(pd.iterdir()):
                if v.is_dir():
                    out += [(v.name, w) for w in sorted(v.iterdir()) if w.is_dir() and not w.name.startswith('.')]
        return out

    def _clean_dir(self, d: Path, writer_name: str) -> None:
        """Move orphan .m.npz (no .p.pkl) to orphans/, delete stale .tmp files. Only under the directory's lock."""
        held = d in self._locks
        lk = None
        if not held:
            try:
                lk = _DirLock(d)
            except StoreBusy:
                return                       # a live writer: its uncommitted files are not orphans
            except OSError as e:
                self.problems.append(f'cannot lock {d} for orphan cleanup: {e!r}')
                return
        try:
            names = {p.name for p in d.iterdir()}
            for name in sorted(names):
                p = d / name
                if name.endswith('.tmp'):
                    try:
                        p.unlink()
                        self.problems.append(f'removed stale {p}')
                    except OSError as e:
                        self.problems.append(f'cannot remove stale {p}: {e!r}')
                    continue
                m = _C_RE.match(name)
                if m and m.group(2) == 'm.npz' and f'c{m.group(1)}.p.pkl' not in names:
                    od = self.base / 'orphans' / writer_name
                    try:
                        od.mkdir(parents=True, exist_ok=True)
                        dst = od / name
                        if dst.exists():
                            dst = od / f'{name}.{int(time.time())}'
                        os.replace(p, dst)
                        _fsync_dir(d)
                        self.problems.append(f'orphan {p.name} of {writer_name} moved to {dst}')
                    except OSError as e:
                        self.problems.append(f'cannot move orphan {p}: {e!r}')
        finally:
            if lk is not None:
                lk.release()

    def _alloc_n(self, d: Path, writer_name: str) -> int:
        """Next chunk number of a writer directory: never reuses a number seen in the directory or its orphans."""
        if d not in self._next_n:
            mx = 0
            for dd in (d, self.base / 'orphans' / writer_name):
                if dd.is_dir():
                    for p in dd.iterdir():
                        m = _ANY_N_RE.match(p.name)
                        if m:
                            mx = max(mx, int(m.group(1)))
            self._next_n[d] = mx + 1
        n = self._next_n[d]
        self._next_n[d] = n + 1
        return n

    # ── index ─────────────────────────────────────────────────────────────────────────────────────────────

    def refresh(self) -> None:
        """Scan every writer and variant directory for chunks not loaded yet (cheap: .p.pkl files only). Only a
        writer cleans, and only its own directory (which it holds the lock of)."""
        if self.writer is not None:
            own = self.base / self.writer
            if own.is_dir():
                self._clean_dir(own, self.writer)
        for d in self._writer_dirs():
            for p in sorted(d.glob('c*.p.pkl')):
                m = _C_RE.match(p.name)
                if not m:
                    continue
                cid = f'{d.name}/c{m.group(1)}'
                if cid not in self._chunks:
                    self._load_chunk(p, cid, 'match')
        for vid, d in self._variant_dirs():
            for p in sorted(d.glob('v*.p.pkl')):
                m = _V_RE.match(p.name)
                if not m:
                    continue
                cid = f'pnp/{vid}/{d.name}/v{m.group(1)}'
                if cid not in self._chunks:
                    self._load_chunk(p, cid, 'pnp')

    def _load_chunk(self, p: Path, cid: str, kind: str) -> None:
        try:
            with open(p, 'rb') as f:
                payload = pickle.load(f)
        except Exception as e:  # noqa: BLE001
            self.problems.append(f'unreadable chunk {p}: {e!r} (keys treated as missing)')
            return
        if not isinstance(payload, dict) or payload.get('format') != FORMAT:
            self.problems.append(f'{p}: unknown chunk format {payload.get("format") if isinstance(payload, dict) else type(payload)}')
            return
        hdr = _ch_from_dict(payload['header'])
        if hdr.matcher_id != self.matcher_id:
            raise A.ProvenanceError(f'{p}: chunk of matcher {hdr.matcher_id!r} inside the {self.matcher_id!r} store')
        m_path = None
        if payload.get('m_file'):
            m_path = p.parent / payload['m_file']
            if not m_path.exists():
                self.problems.append(f'{cid}: committed records but {m_path.name} is missing; chunk skipped')
                return
            if payload.get('m_size') is not None and m_path.stat().st_size != payload['m_size']:
                self.problems.append(f'{cid}: {m_path.name} has {m_path.stat().st_size} B, header says '
                                     f'{payload["m_size"]}; chunk skipped')
                return
        recs = [_pr_from_dict(d) for d in payload['records']]
        ch = _Chunk(cid, kind, p, hdr, list(payload['keys']), list(payload['slots']), m_path, payload.get('m_sha'),
                    payload.get('m_size'), float(hdr.ended or hdr.started or p.stat().st_mtime))
        self._add_chunk(ch, recs)

    def _add_chunk(self, ch: _Chunk, recs: Sequence[A.PairRecord]) -> None:
        self._chunks[ch.chunk_id] = ch
        self._status_cache = None
        by_key: Dict[str, List[A.PairRecord]] = {}
        for r in recs:
            by_key.setdefault(r.key, []).append(r)
            rk = _rank(bool(r.err), r.attempt, r.seeded, ch.ts, ch.chunk_id)
            k = (r.key, r.pnp_id)
            old = self._recs.get(k)
            if old is None or rk < old[0]:
                if old is not None and not old[1].err and not r.err:
                    self.duplicates.append(dict(key=r.key, pnp_id=r.pnp_id, kept=ch.chunk_id, dropped=old[1].chunk))
                self._recs[k] = (rk, r)
            elif not r.err and not old[1].err:
                self.duplicates.append(dict(key=r.key, pnp_id=r.pnp_id, kept=old[1].chunk, dropped=ch.chunk_id))
        if ch.kind != 'match':
            return
        for key, slot in zip(ch.keys, ch.slots):
            rs = by_key.get(key, [])
            if not rs:
                self.problems.append(f'{ch.chunk_id}: key without records {key[:80]}')
                continue
            err = all(bool(r.err) for r in rs)
            self._occ.setdefault(key, []).append(
                _Occ(ch.chunk_id, int(slot), err, max(int(r.attempt) for r in rs), all(r.seeded for r in rs), ch.ts,
                     {r.pnp_id: r for r in rs}))

    def _best_occ(self, key: str, need_matches: bool = False) -> Optional[_Occ]:
        occ = self._occ.get(key)
        if not occ:
            return None
        cands = [o for o in occ if not need_matches or (not o.err and o.slot >= 0)]
        if not cands:
            return None
        return min(cands, key=lambda o: _rank(o.err, o.attempt, o.seeded, o.ts, o.chunk_id))

    def _status_one(self, key: str) -> Optional[A.KeyStatus]:
        occ = self._occ.get(key)
        if not occ:
            return None
        attempts = max(o.attempt for o in occ)
        best = self._best_occ(key)
        if any(not o.err for o in occ):
            state = 'done'
        elif attempts >= self.max_attempts:
            state = 'failed_final'
        else:
            state = 'err'
        return A.KeyStatus(state, attempts, best.chunk_id)

    # ── api.MatchStore ───────────────────────────────────────────────────────────────────────────────────

    def key_status(self) -> Dict[str, A.KeyStatus]:
        """Status of every committed key (match-time pnp records), from the .p.pkl files only."""
        if self._status_cache is None:
            self._status_cache = {k: self._status_one(k) for k in self._occ}
        return dict(self._status_cache)

    def todo(self, needed: Iterable[str], max_attempts: int = A.MAX_ATTEMPTS) -> List[str]:
        """Needed keys that are missing or err with attempts < max_attempts, in input order."""
        out, seen = [], set()
        for k in needed:
            k = str(k)
            if k in seen:
                continue
            seen.add(k)
            occ = self._occ.get(k)
            if not occ:
                out.append(k)
                continue
            if any(not o.err for o in occ):
                continue
            if max(o.attempt for o in occ) < max_attempts:
                out.append(k)
        return out

    def attempts(self, key: str) -> int:
        occ = self._occ.get(str(key))
        return max((o.attempt for o in occ), default=0) if occ else 0

    def commit_chunk(self, items: Sequence[Tuple[A.PairKey, Optional[A.MatchRecord], List[A.PairRecord]]],
                     header: A.ChunkHeader) -> str:
        """Atomically commit one chunk (matches first, records last). Returns the chunk id. Raises ProvenanceError
        when header.matcher_id differs from the store's."""
        if self.writer is None:
            raise StoreReadOnly('commit_chunk on a read-only store (open_store(..., writer=...))')
        if header.matcher_id != self.matcher_id:
            raise A.ProvenanceError(f'chunk header matcher {header.matcher_id!r} != store {self.matcher_id!r}')
        if not items:
            raise ValueError('commit_chunk: empty chunk')
        pnp_ids = set(header.pnp_ids)
        keys, slots, recs = [], [], []
        mk_a, mk_b, conf, d1, offs, Ks, sa, sb, mkeys = [], [], [], [], [0], [], [], [], []
        for key, m, rs in items:
            ks = key.key_str() if isinstance(key, A.PairKey) else str(key)
            pk = key if isinstance(key, A.PairKey) else A.PairKey.parse(ks)
            if pk.matcher_id != self.matcher_id:
                raise A.ProvenanceError(f'key of matcher {pk.matcher_id!r} committed to the {self.matcher_id!r} store')
            if pk.a.frame.ds != self.ds or pk.b.frame.ds != self.ds:
                raise A.ProvenanceError(f'key of dataset {pk.a.frame.ds}/{pk.b.frame.ds} in the {self.ds!r} store')
            if ks in keys:
                raise ValueError(f'key twice in one chunk: {ks[:100]}')
            if not rs:
                raise ValueError(f'no records for {ks[:100]}')
            for r in rs:
                if r.key != ks:
                    raise ValueError(f'record key {r.key[:80]} != item key {ks[:80]}')
                if r.pnp_id not in pnp_ids:
                    raise A.ProvenanceError(f'record pnp_id {r.pnp_id} not in header.pnp_ids {sorted(pnp_ids)}')
            if m is not None and any(r.err for r in rs):
                raise ValueError(f'err records must come without matches: {ks[:80]}')
            if m is None and not all(r.err for r in rs):
                raise ValueError(f'non-err records need their matches (no committed key lacks matches): {ks[:80]}')
            keys.append(ks)
            if m is not None:
                slots.append(len(mkeys))
                mkeys.append(ks)
                mk_a.append(np.asarray(m.mk_a, np.int16).reshape(-1, 2))
                mk_b.append(np.asarray(m.mk_b, np.int16).reshape(-1, 2))
                conf.append(np.asarray(m.conf, np.float16).reshape(-1))
                d1.append(np.asarray(m.d1, np.float32).reshape(-1))
                if not (len(mk_a[-1]) == len(mk_b[-1]) == len(conf[-1]) == len(d1[-1])):
                    raise ValueError(f'match arrays of different length: {ks[:80]}')
                offs.append(offs[-1] + len(conf[-1]))
                Ks.append(np.asarray(m.K, np.float64).reshape(3, 3))
                sa.append(tuple(int(v) for v in m.size_a))
                sb.append(tuple(int(v) for v in m.size_b))
            else:
                slots.append(-1)
            recs.extend(rs)
        d = self.base / self.writer
        d.mkdir(parents=True, exist_ok=True)
        n = self._alloc_n(d, self.writer)
        cid = f'{self.writer}/c{n:06d}'
        m_file = m_sha = m_size = None
        if mkeys:
            buf = io.BytesIO()
            (np.savez_compressed if COMPRESS else np.savez)(
                buf, keys=np.array(mkeys), offsets=np.asarray(offs, np.int64),
                mk_a=np.concatenate(mk_a) if mk_a else np.zeros((0, 2), np.int16),
                mk_b=np.concatenate(mk_b) if mk_b else np.zeros((0, 2), np.int16),
                conf=np.concatenate(conf) if conf else np.zeros(0, np.float16),
                d1=np.concatenate(d1) if d1 else np.zeros(0, np.float32),
                K=np.stack(Ks), size_a=np.asarray(sa, np.int32), size_b=np.asarray(sb, np.int32))
            data = buf.getvalue()
            m_file, m_sha, m_size = f'c{n:06d}.m.npz', _sha256_bytes(data), len(data)
            _write_once(d / m_file, data, stage='m', n=n)
        now = time.time()
        hdr = dataclasses.replace(header, chunk_id=cid, writer=self.writer, n_items=len(items),
                                  ended=header.ended or now, started=header.started or now)
        recs = [dataclasses.replace(r, chunk=cid) for r in recs]
        payload = dict(format=FORMAT, header=_ch_to_dict(hdr), keys=keys, slots=slots,
                       records=[_pr_to_dict(r) for r in recs], m_file=m_file, m_sha=m_sha, m_size=m_size)
        p = d / f'c{n:06d}.p.pkl'
        _write_once(p, pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL), stage='p', n=n)
        self._add_chunk(_Chunk(cid, 'match', p, hdr, keys, slots, (d / m_file) if m_file else None, m_sha, m_size,
                               float(hdr.ended)), recs)
        if m_file:
            self._verified.add(cid)
        return cid

    def record(self, key: str, pnp_id: str) -> Optional[A.PairRecord]:
        """Best record of (key, pnp_id): non-err beats err. A key that is done at match time but whose variant
        record is missing or a stale err returns None (run pnp-variants). A failed_final key returns its final err
        record (relabelled to pnp_id when the variant was never written), so evaluation can count it as a candidate
        without a pose. pnp_id may be a preset name."""
        key, pid = str(key), pnp_full_id(pnp_id)
        hit = self._recs.get((key, pid))
        if hit is not None and not hit[1].err:
            return hit[1]
        st = self._status_one(key)
        if st is not None and st.state == 'done':
            return None
        if hit is not None:
            return hit[1]
        if st is not None and st.state == 'failed_final':
            errs = [r for r in self._match_time_records(key) if r.err]
            if errs:
                src = max(errs, key=lambda r: r.attempt)
                return dataclasses.replace(src, pnp_id=pid)
        return None

    def _match_time_records(self, key: str) -> List[A.PairRecord]:
        return [r for o in self._occ.get(key, []) for r in o.recs.values()]

    def status(self, key: str) -> Optional[A.KeyStatus]:
        """KeyStatus of one key (None = never committed)."""
        return self._status_one(str(key))

    def source_record(self, key: str) -> Optional[A.PairRecord]:
        """A non-err match-time record of the occurrence whose matches matches(key) returns (pnp-variants copy
        its attempt, seed, seeded flag and t_match)."""
        o = self._best_occ(str(key), need_matches=True)
        if o is None or not o.recs:
            return None
        return o.recs[sorted(o.recs)[0]]

    def final_record(self, key: str, pnp_id: str) -> Optional[A.PairRecord]:
        """record() restricted to what evaluation may use: a non-err record, or the err record of a failed_final
        key. A retry-able err key returns None (it is still missing)."""
        r = self.record(key, pnp_id)
        if r is None or not r.err:
            return r
        st = self._status_one(str(key))
        return r if st is not None and st.state == 'failed_final' else None

    def matches(self, key: str) -> Optional[A.MatchRecord]:
        o = self._best_occ(str(key), need_matches=True)
        if o is None:
            return None
        z = self._load_m(o.chunk_id)
        if str(z['keys'][o.slot]) != str(key):
            raise A.ProvenanceError(f'{o.chunk_id} slot {o.slot} holds another key')
        return self._slice(z, o.slot)

    @staticmethod
    def _slice(z: Dict[str, np.ndarray], slot: int) -> A.MatchRecord:
        s, e = int(z['offsets'][slot]), int(z['offsets'][slot + 1])
        return A.MatchRecord(z['mk_a'][s:e].copy(), z['mk_b'][s:e].copy(), z['conf'][s:e].copy(), z['d1'][s:e].copy(),
                             z['K'][slot].copy(), tuple(int(v) for v in z['size_a'][slot]),
                             tuple(int(v) for v in z['size_b'][slot]))

    def _load_m(self, chunk_id: str) -> Dict[str, np.ndarray]:
        if chunk_id in self._mcache:
            self._mcache.move_to_end(chunk_id)
            return self._mcache[chunk_id]
        ch = self._chunks[chunk_id]
        if ch.m_path is None:
            raise KeyError(f'{chunk_id} has no matches file')
        data = ch.m_path.read_bytes()
        if self.verify and chunk_id not in self._verified:
            if ch.m_sha and _sha256_bytes(data) != ch.m_sha:
                raise A.ProvenanceError(f'{ch.m_path}: sha256 differs from the one recorded at commit')
            self._verified.add(chunk_id)
        with np.load(io.BytesIO(data), allow_pickle=False) as zf:
            z = {k: zf[k] for k in zf.files}
        self._mcache[chunk_id] = z
        while len(self._mcache) > M_CACHE_CHUNKS:
            self._mcache.popitem(last=False)
        return z

    def records(self, pnp_id: str) -> Iterator[A.PairRecord]:
        pid = pnp_full_id(pnp_id)
        for (k, p) in sorted(self._recs):
            if p == pid:
                yield self._recs[(k, p)][1]

    def add_pnp_variant(self, pnp_id: str, records: Sequence[A.PairRecord], header: A.ChunkHeader) -> str:
        """Commit post-hoc PnP records (CPU recomputation) as an immutable variant chunk."""
        if self.writer is None:
            raise StoreReadOnly('add_pnp_variant on a read-only store')
        if header.matcher_id != self.matcher_id:
            raise A.ProvenanceError(f'variant header matcher {header.matcher_id!r} != store {self.matcher_id!r}')
        pid = pnp_full_id(pnp_id)
        if not records:
            raise ValueError('add_pnp_variant: no records')
        seen = set()
        for r in records:
            if r.pnp_id != pid:
                raise ValueError(f'record pnp_id {r.pnp_id} != variant {pid}')
            if r.key in seen:
                raise ValueError(f'key twice in one variant chunk: {r.key[:80]}')
            seen.add(r.key)
        d = self.base / 'pnp' / pid / self.writer
        self._lock_dir(d)
        n = self._alloc_n(d, f'pnp-{pid}-{self.writer}')
        cid = f'pnp/{pid}/{self.writer}/v{n:06d}'
        now = time.time()
        hdr = dataclasses.replace(header, chunk_id=cid, writer=self.writer, n_items=len(records), pnp_ids=[pid],
                                  ended=header.ended or now, started=header.started or now)
        recs = [r if r.chunk else dataclasses.replace(r, chunk=cid) for r in records]
        payload = dict(format=FORMAT, header=_ch_to_dict(hdr), keys=[r.key for r in recs], slots=[-1] * len(recs),
                       records=[_pr_to_dict(r) for r in recs], m_file=None, m_sha=None, m_size=None)
        p = d / f'v{n:06d}.p.pkl'
        _write_once(p, pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL), stage='v', n=n)
        self._add_chunk(_Chunk(cid, 'pnp', p, hdr, [r.key for r in recs], [-1] * len(recs), None, None, None,
                               float(hdr.ended)), recs)
        return cid

    # ── extras used by core, evaluation, gates and merge ─────────────────────────────────────────────────

    def keys(self) -> List[str]:
        return sorted(self._occ)

    def chunk_header(self, chunk_id: str) -> Optional[A.ChunkHeader]:
        c = self._chunks.get(chunk_id)
        return None if c is None else c.header

    def source_chunk(self, key: str) -> Optional[str]:
        """Chunk id of the match-time occurrence whose matches matches(key) returns."""
        o = self._best_occ(str(key), need_matches=True)
        return None if o is None else o.chunk_id

    def chunk_headers(self, kind: Optional[str] = None) -> List[A.ChunkHeader]:
        return [c.header for c in self._chunks.values() if kind is None or c.kind == kind]

    def match_chunks(self) -> List[str]:
        return sorted(c for c, ch in self._chunks.items() if ch.kind == 'match' and ch.m_path is not None)

    def match_time_pnp_ids(self) -> List[str]:
        return sorted({p for ch in self._chunks.values() if ch.kind == 'match' for p in ch.header.pnp_ids})

    def chunk_items(self, chunk_id: str) -> Iterator[Tuple[str, A.MatchRecord]]:
        """(key, MatchRecord) of every slot of a match chunk whose occurrence there is the key's best one."""
        ch = self._chunks[chunk_id]
        if ch.m_path is None:
            return
        z = self._load_m(chunk_id)
        for key, slot in zip(ch.keys, ch.slots):
            if slot < 0:
                continue
            o = self._best_occ(key, need_matches=True)
            if o is not None and o.chunk_id == chunk_id:
                yield key, self._slice(z, slot)

    def index(self) -> Dict[str, Tuple[str, str, int]]:
        """Merged key -> (writer, chunk id, slot) of the matches each key resolves to (slot -1 = err only)."""
        out = {}
        for key in self._occ:
            o = self._best_occ(key, need_matches=True) or self._best_occ(key)
            out[key] = (o.chunk_id.split('/')[0], o.chunk_id, o.slot)
        return out

    def verify_all(self) -> List[str]:
        """sha256 of every .m.npz against its commit record; returns the problems (empty = intact)."""
        bad = []
        for cid in self.match_chunks():
            ch = self._chunks[cid]
            if ch.m_sha and sha256_file(ch.m_path) != ch.m_sha:
                bad.append(f'{cid}: sha256 mismatch')
        return bad

    def merge_report(self, module_prefix: str = 'match/') -> Dict[str, Any]:
        """For rr merge: writers, chunk counts, duplicates, problems, ungated and fake chunks, and the distinct
        hashes of the match/* modules among the chunks (only hashes with a valid R2 may enter a final evaluation)."""
        mixed: Dict[str, Dict[str, int]] = {}
        ungated, fake, writers = [], [], set()
        for c in self._chunks.values():
            writers.add(c.header.writer)
            if c.header.fake:
                fake.append(c.chunk_id)
            if str(c.header.env.get('lc2rerun_ungated', '')).lower() in ('1', 'true'):
                ungated.append(c.chunk_id)
            for mod, h in c.header.module_hashes.items():
                if mod.startswith(module_prefix) or mod in ('store.py', 'api.py', 'render.py'):
                    mixed.setdefault(mod, {})
                    mixed[mod][h] = mixed[mod].get(h, 0) + 1
        st = self.key_status()
        return dict(ds=self.ds, matcher_id=self.matcher_id, writers=sorted(writers),
                    n_chunks=sum(c.kind == 'match' for c in self._chunks.values()),
                    n_variant_chunks=sum(c.kind == 'pnp' for c in self._chunks.values()),
                    n_keys=len(st), states={s: sum(v.state == s for v in st.values()) for s in ('done', 'err', 'failed_final')},
                    duplicates=self.duplicates, problems=self.problems, ungated_chunks=ungated, fake_chunks=fake,
                    module_hashes={m: h for m, h in mixed.items()},
                    mixed_modules=sorted(m for m, h in mixed.items() if len(h) > 1))

    def write_index(self, path: Path) -> Dict[str, Any]:
        rep = self.merge_report()
        save_atomic(dict(report=rep, index=self.index()), Path(path))
        return rep


def open_store(root: Path, ds: str, matcher_id: str, writer: Optional[str] = None) -> A.MatchStore:
    """Open the chunk store; writer None = read-only (merged view over every writer directory)."""
    return ChunkStore(Path(root), ds, matcher_id, writer)


LEGACY_ROOT = '_legacy'


def store_root(cfg: Any) -> Path:
    """cfg.roots.store, or {work}/store, for protocol new; {that}/_legacy/<profile> for protocol old:<profile>
    (legacy matching never shares keys with protocol new: a chunk matched under an old protocol is never 'done' for
    a protocol-new plan)."""
    base = Path(cfg.roots.store) if getattr(cfg.roots, 'store', None) else Path(cfg.roots.work) / 'store'
    proto = getattr(cfg, 'protocol', 'new')
    if isinstance(proto, str) and proto.startswith('old:'):
        return base / LEGACY_ROOT / _check_name(proto[4:], 'legacy profile')
    return base


def host_name() -> str:
    """Writer host id: LC2RERUN_HOST or the hostname (unique per Colab VM), sanitised to [A-Za-z0-9_-]."""
    h = os.environ.get('LC2RERUN_HOST') or socket.gethostname().split('.')[0] or 'host'
    return re.sub(r'[^A-Za-z0-9_-]', '_', h)[:40]


def writer_id(shard: int) -> str:
    return f'{host_name()}-w{int(shard):02d}'


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Backup import, md5 manifests
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════


def _copy_once(src: Path, dst: Path) -> str:
    """'copied' | 'same' | raises ProvenanceError when dst exists with other content."""
    if dst.exists():
        if dst.stat().st_size == src.stat().st_size and sha256_file(dst) == sha256_file(src):
            return 'same'
        raise A.ProvenanceError(f'{dst} exists with different content than {src} (chunk names are never reused)')
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + '.tmp')
    shutil.copyfile(src, tmp)
    with open(tmp, 'rb') as f:
        os.fsync(f.fileno())
    os.replace(tmp, dst)
    _fsync_dir(dst.parent)
    return 'copied'


def import_chunks(src_root: Path, dst_root: Path) -> Dict[str, Any]:
    """Copy committed chunks from a backup tree laid out like a store root ({ds}/{matcher}/{writer}/...) into the
    local store root, by name, never overwriting: the .m.npz first (verified against the sha256 in its .p.pkl), then
    the .p.pkl, both under the destination writer directory's lock (a live writer of that name makes the directory
    busy: its chunks are skipped and reported). Uncommitted .m.npz files are not copied. Returns counts and
    problems."""
    src_root, dst_root = Path(src_root), Path(dst_root)
    out = dict(copied=0, same=0, skipped=0, busy=0, problems=[])
    locks: Dict[Path, Optional[_DirLock]] = {}
    try:
        for p in sorted(src_root.rglob('*.p.pkl')):
            rel = p.relative_to(src_root)
            if 'orphans' in rel.parts:
                continue
            ddir = (dst_root / rel).parent
            if ddir not in locks:
                try:
                    locks[ddir] = _DirLock(ddir)
                except StoreBusy as e:
                    locks[ddir] = None
                    out['problems'].append(f'{ddir}: {e}; its chunks were not imported')
            if locks[ddir] is None:
                out['busy'] += 1
                continue
            _import_one(p, rel, dst_root, out)
    finally:
        for lk in locks.values():
            if lk is not None:
                lk.release()
    return out


def _import_one(p: Path, rel: Path, dst_root: Path, out: Dict[str, Any]) -> None:
    """One committed chunk (.m.npz first, then .p.pkl) into dst_root; the caller holds the directory lock."""
    try:
        with open(p, 'rb') as f:
            payload = pickle.load(f)
        if payload.get('format') != FORMAT:
            raise ValueError('unknown format')
    except Exception as e:  # noqa: BLE001
        out['problems'].append(f'{rel}: unreadable ({e!r})')
        out['skipped'] += 1
        return
    if payload.get('m_file'):
        m = p.parent / payload['m_file']
        if not m.exists() or sha256_file(m) != payload.get('m_sha'):
            out['problems'].append(f'{rel}: matches file missing or sha256 mismatch; not imported')
            out['skipped'] += 1
            return
        out[_copy_once(m, dst_root / rel.parent / m.name)] += 1
    out[_copy_once(p, dst_root / rel)] += 1


def md5_manifest(base: Path, out: Optional[Path] = None, prev: Optional[Path] = None) -> Dict[str, Tuple[int, str]]:
    """md5 of every committed chunk file under base (relative path -> (size, md5)); chunk files are immutable, so
    entries of a previous manifest with the same size are reused. Written as 'md5  size  relpath' lines."""
    base = Path(base)
    known: Dict[str, Tuple[int, str]] = {}
    if prev is not None and Path(prev).exists():
        for line in Path(prev).read_text().splitlines():
            parts = line.split(None, 2)
            if len(parts) == 3:
                known[parts[2]] = (int(parts[1]), parts[0])
    res: Dict[str, Tuple[int, str]] = {}
    for p in sorted(base.rglob('*')):
        if not p.is_file() or not (p.name.endswith('.m.npz') or p.name.endswith('.p.pkl')):
            continue
        rel = p.relative_to(base).as_posix()
        if 'orphans/' in rel:
            continue
        size = p.stat().st_size
        res[rel] = known[rel] if rel in known and known[rel][0] == size else (size, md5_file(p))
    if out is not None:
        save_atomic(''.join(f'{md5}  {size}  {rel}\n' for rel, (size, md5) in res.items()), Path(out))
    return res


def verify_md5_manifest(base: Path, manifest: Path) -> List[str]:
    """Problems of a copy against an md5 manifest (missing files, size or md5 differences)."""
    bad = []
    for line in Path(manifest).read_text().splitlines():
        parts = line.split(None, 2)
        if len(parts) != 3:
            continue
        md5, size, rel = parts[0], int(parts[1]), parts[2]
        p = Path(base) / rel
        if not p.exists():
            bad.append(f'missing {rel}')
        elif p.stat().st_size != size or md5_file(p) != md5:
            bad.append(f'differs {rel}')
    return bad


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Provenance hashes and environment
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════


def module_hashes(pkg_root: Path) -> Dict[str, str]:
    """{relative path: sha256} of every .py/.yaml file of lc2rerun (per-module gate binding)."""
    pkg_root = Path(pkg_root)
    out = {}
    for p in sorted(pkg_root.rglob('*')):
        if p.is_file() and p.suffix in ('.py', '.yaml', '.yml') and '__pycache__' not in p.parts:
            out[p.relative_to(pkg_root).as_posix()] = sha256_file(p)
    return out


def package_root() -> Path:
    return Path(__file__).resolve().parent


class _HashCache:
    """sha256 of large immutable files keyed by (path, size, mtime_ns), kept under {work}/regress/."""

    def __init__(self, path: Optional[Path]):
        self.path = path
        self.data: Dict[str, Any] = {}
        self.dirty = False
        if path is not None:
            try:
                self.data = load_or_bak(path) or {}
            except OSError:
                self.data = {}

    def sha(self, p: Path) -> str:
        st = p.stat()
        k = str(p.resolve())
        e = self.data.get(k)
        if e and e[0] == st.st_size and e[1] == st.st_mtime_ns:
            return e[2]
        h = sha256_file(p)
        self.data[k] = [st.st_size, st.st_mtime_ns, h]
        self.dirty = True
        return h

    def save(self) -> None:
        if self.dirty and self.path is not None:
            try:
                save_atomic(self.data, self.path)
            except OSError:
                pass


def _tree_hash(root: Path, subs: Sequence[str], cache: _HashCache) -> str:
    h = hashlib.sha256()
    for sub in subs:
        base = root / sub
        files = [base] if base.is_file() else sorted(q for q in base.rglob('*') if q.is_file()) if base.exists() else []
        for q in files:
            if '__pycache__' in q.parts or '.git' in q.parts or q.suffix == '.pyc':
                continue
            h.update(q.relative_to(root).as_posix().encode() + b'\0' + cache.sha(q).encode() + b'\n')
    return h.hexdigest()


def external_hashes(roots: A.RootsCfg) -> Dict[str, str]:
    """sha256 of MINIMA weights/minima_roma.pth, a tree hash of MINIMA src + RoMa_minima, the HF snapshot id."""
    work = Path(roots.work)
    cache_path = work / 'regress' / 'hash_cache.json' if work.exists() else None
    cache = _HashCache(cache_path)
    out: Dict[str, str] = {}
    mini = Path(roots.minima)
    w = mini / 'weights' / 'minima_roma.pth'
    out['minima_roma_weights'] = cache.sha(w) if w.exists() else 'missing'
    out['minima_tree'] = (_tree_hash(mini, ('load_model.py', 'src', 'third_party/RoMa_minima'), cache)
                          if mini.exists() else 'missing')
    hub = Path(os.environ.get('TORCH_HOME', Path.home() / '.cache' / 'torch')) / 'hub' / 'checkpoints'
    dv = hub / 'dinov2_vitl14_pretrain.pth'          # RoMa outdoor loads its DINOv2 encoder from the hub cache
    out['dinov2_vitl14_hub'] = cache.sha(dv) if dv.exists() else 'missing'
    hf_home = Path(os.environ.get('HF_HOME', Path.home() / '.cache' / 'huggingface'))
    repo = hf_home / 'hub' / ('models--' + roots.hf_model.replace('/', '--'))
    ref = repo / 'refs' / 'main'
    if ref.exists():
        snap = ref.read_text().strip()
        sd = repo / 'snapshots' / snap
        files = sorted(q for q in sd.rglob('*') if q.is_file() or q.is_symlink()) if sd.exists() else []
        # snapshot entries are symlinks to blobs named by their content hash: the blob names identify the content
        h = hashlib.sha256()
        for q in files:
            h.update(q.relative_to(sd).as_posix().encode() + b'\0' + os.path.basename(os.path.realpath(q)).encode() + b'\n')
        out['hf_snapshot'] = f'{roots.hf_model}@{snap}:{h.hexdigest()[:16]}'
    else:
        out['hf_snapshot'] = 'missing'
    cache.save()
    return out


def env_versions() -> Dict[str, str]:
    """Versions of python and the numeric stack, from package metadata (never imports torch and never initialises
    CUDA: the GPU name is read only when this process already initialised CUDA)."""
    from importlib import metadata
    out = dict(python=platform.python_version(), platform=platform.platform(), host=host_name(),
               cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>'))
    for dist, name in (('numpy', 'numpy'), ('opencv-python', 'cv2'), ('opencv-contrib-python', 'cv2_contrib'),
                       ('opencv-python-headless', 'cv2_headless'), ('torch', 'torch'), ('torchvision', 'torchvision'),
                       ('transformers', 'transformers'), ('peft', 'peft'), ('xformers', 'xformers'),
                       ('scikit-learn', 'sklearn'), ('scipy', 'scipy'), ('pillow', 'PIL'), ('PyYAML', 'yaml')):
        try:
            out[name] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            pass
    cv2 = sys.modules.get('cv2')
    if cv2 is not None:
        out['cv2_runtime'] = getattr(cv2, '__version__', '?')
    torch = sys.modules.get('torch')
    if torch is not None:
        out['torch_cuda'] = str(getattr(torch.version, 'cuda', None))
        try:
            out['cudnn'] = str(torch.backends.cudnn.version())
        except Exception:  # noqa: BLE001
            pass
        try:
            if torch.cuda.is_initialized():
                out['gpu'] = torch.cuda.get_device_name(torch.cuda.current_device())
        except Exception:  # noqa: BLE001
            pass
    return {k: str(v) for k, v in out.items()}
