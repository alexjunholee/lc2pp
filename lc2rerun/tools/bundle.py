"""Colab bundles (spec 19.2; contract api.bundle_api). Identical absolute paths on the VM (the pilot convention).

bundle(cfg, ds, out)       ds in kitti360 | vivid | boreas: everything a GPU match run of the newest plan that holds
                           pairs of ds reads, and nothing else (kind 'match'):
                             * the plan directory ({work}/plan/{plan_id}/) and, for Boreas, the prepared frame tables
                               ({work}/frames/boreas/*.boreas_rows.json, written by `rr frames`);
                             * calibration, pose and timelist files the adapter reads to build its frame/GT tables;
                             * the camera image of every rgb side of a planned key (Boreas PNGs pre-resized to
                               979 x 819 with the same cv2.resize, lossless, so load_rgb returns identical pixels);
                             * the depth npz cache file of every depth side and lift depth ({work}/depth/...), rendered
                               here first when missing (CPU, render.ensure_cached: no in-RAM LRU);
                             * placeholders.json: directory listings the adapters glob (KITTI image_00 and velodyne,
                               VIVID pcd and camera sources), recreated as empty files on the VM. Every scan reader
                               refuses a 0-byte file and render.get_depth refuses to render from one, so a
                               placeholder never becomes an all-zero depth map;
                             * {plan}/bundle_{ds}.json (inside the tar only): kind, partial and, for a partial bundle
                               (--max-keys), its keys. On the VM run_shard refuses keys outside a partial bundle and
                               refuses to start when a needed depth npz is missing (it never renders there);
                           never VLAD descriptors and never raw scans.
bundle_plan(..., kind='retrieval')   P1 inputs of ds (retrieve / describe / train-lora on Colab): the depth npz and
                           the retrieval / training camera images of every query, DB, LoRA-training and VLAD-mean row
                           of every evaluation sequence, plus the same metadata; no plan needed. Written to
                           out/{ds}-retrieval.
bundle_plan(..., kind='train')   what `rr train-lora` reads for ds, from the trainer's own plans
                           (lora_train.training_plan, so the rows cannot drift from the training): the training-camera
                           image and training-depth npz of every training and validation row of every adapter the
                           config needs, the metadata of the training sequences and of the evaluation sequences (the
                           trainer asserts that no evaluation query trains), and for VIVID also the listings of every
                           camera source present (invariant query pool), the clock-line stamps (dt_source line), the
                           fitted dt / alignment file and the frozen query draws (vivid_complete_meta). The DINOv3 HF
                           cache comes with the code bundle. Written to out/{ds}-train.
bundle(cfg, 'code', out)   lc2rerun + configs + docs + tests (no scratch .tmp_* trees), MINIMA (load_model.py, src,
                           third_party/RoMa_minima, weights/minima_roma.pth), the DINOv3 HF cache of roots.hf_model and
                           the torch-hub DINOv2 ViT-L/14 checkpoint RoMa loads (at their build-host paths, with
                           work/bundle_env.json telling cli.set_env to export HF_HOME / TORCH_HOME there), the gate
                           records work/regress/gates.json + regress/*/report.json and the R0 artifacts they are bound
                           to, so require_gates holds on the VM (same module hashes, roots and inputs).
Output: out/{ds}/part{NN}.tar (~400 MB each), placeholders.json, manifest.json, and every tar split into 40 MB
chunks {name}.{NNN} listed in chunk_md5.txt (md5 of the whole file); the tars are removed once split.

On the VM:  python3 -m lc2rerun.tools.bundle assemble DIR   join the chunks into {part}.tmp, check the md5, rename; a
                                                            part already assembled with its md5 is kept; chunks stay
            python3 -m lc2rerun.tools.bundle setup DIR [--root /] [--keep-chunks]   check each part's md5, extract to
                                                            /, create the placeholders, then remove the chunks
VM-side gates (R2, R3) merge their records into the shipped gates.json (regress.gates keys records by gate and
scope), so the local gate records stay valid next to them.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from lc2rerun import api as A

PART_BYTES = 400 * 10 ** 6
CHUNK_BYTES = 40 * 10 ** 6


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Planned keys
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def plan_keys(cfg: A.RunConfig, ds: str, plan_id: Optional[str] = None) -> Tuple[str, List[A.PairKey]]:
    """(plan_id, keys of ds) of the given plan, or of the newest plan that holds keys of ds."""
    from lc2rerun import store as S
    pd = Path(cfg.roots.work) / 'plan'
    plans = [pd / plan_id / 'plan.json'] if plan_id else sorted(pd.glob('*/plan.json'), key=lambda p: p.stat().st_mtime,
                                                                reverse=True)
    for p in plans:
        meta = S.load_or_bak(p)
        if meta is None:
            continue
        keys = []
        for i in range(int(meta['n_shards'])):
            sh = S.load_or_bak(p.parent / f'shard_{i:02d}.json') or {'keys': []}
            keys += [k for k in (A.PairKey.parse(s) for s in sh['keys']) if k.a.frame.ds == ds]
        if keys or plan_id:
            return meta['plan_id'], keys
    raise A.ConfigError(f'no plan with {ds} pairs under {pd} (run rr plan first)')


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# File lists per dataset
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def _listing(d: Path, suffix: str) -> List[str]:
    return sorted(p for p in os.listdir(d) if p.endswith(suffix)) if d.is_dir() else []


def dataset_files(cfg: A.RunConfig, ds: str, keys: Sequence[A.PairKey], *, render: bool = True,
                  log=print) -> Dict[str, Any]:
    """{files: {abs path: source path or None}, resized: {abs path: (W, H)}, placeholders: {dir: [names]},
    depth: n, images: n}. files maps the VM path to the local file to pack (None = itself)."""
    sides: Set[Tuple[A.FrameRef, str, str]] = set()
    for k in keys:
        for s in (k.a, k.b):
            sides.add((s.frame, s.appearance, s.variant))
        sides.add((k.b.frame, 'depth', k.lift))
    return side_files(cfg, ds, sides, render=render, log=log)


def retrieval_sides(cfg: A.RunConfig, ds: str) -> Set[Tuple[A.FrameRef, str, str]]:
    """(row, appearance, variant id) of every input a retrieval / LoRA run of ds reads: query and DB rows of every
    evaluation sequence, setting and direction (retrieval camera, query/DB depth), the VLAD vocabulary / mean rows
    and the LoRA training and validation rows (training camera and depth)."""
    from lc2rerun.datasets import get_adapter
    from lc2rerun.retrieval import plugins as PL
    ad = get_adapter(ds, cfg)
    out: Set[Tuple[A.FrameRef, str, str]] = set()

    def both(ref: A.FrameRef, purpose: str, roles: Sequence[str]) -> None:
        out.add((ref, 'rgb', ad.cam_variant(ref.seq, purpose).id()))
        for role in roles:
            try:
                out.add((ref, 'depth', ad.depth_variant(ref.seq, role).id()))
            except ValueError:               # adapters without a 'train' depth role use the DB variant
                pass
    for seq in ad.sequences('eval'):
        for st in cfg.retrieval.settings:
            if st.datasets is not None and ds not in st.datasets:
                continue
            for d in st.directions:
                ql = PL.query_list(ad, seq, d, st)
                db = ad.db(seq, d)
                for r in ql.refs():
                    both(r, 'retrieval', ('query',))
                for r in db.refs:
                    both(r, 'retrieval', ('db',))
                for rows in PL.train_rows(ad, seq, db.refs).values():
                    for r in rows:
                        both(r, 'retrieval', ('query', 'db'))
    for seq in ad.sequences('train'):
        rows: List[A.FrameRef] = []
        for purpose in ('lora', 'lora_val'):
            try:
                rows += list(ad.train_rows(seq, purpose))
            except Exception:  # noqa: BLE001 - a dataset without LoRA rows for this sequence / purpose
                pass
        for r in rows:
            both(r, 'train', ('train', 'db'))
    return out


def train_sides(cfg: A.RunConfig, ds: str) -> Tuple[Set[Tuple[A.FrameRef, str, str]], List[str], List[Dict[str, Any]]]:
    """(sides, metadata-only sequences, per-adapter summary) of `rr train-lora` on ds: the training camera and the
    training depth of every training and validation row of every adapter the config needs, taken from
    lora_train.training_plan itself, and the sequences of every evaluation query list (the trainer's eval-query
    check builds them on the VM)."""
    from lc2rerun.retrieval import lora_train as LT
    out: Set[Tuple[A.FrameRef, str, str]] = set()
    meta: Set[str] = set()
    adapters = []
    for seq in LT.needed_train_seqs(cfg, ds):
        plan = LT.training_plan(cfg, ds, seq)
        for r in list(plan.train) + list(plan.val):
            out.add((r, 'rgb', plan.cam_variant))
            out.add((r, 'depth', plan.depth_variant))
        meta |= set(plan.query_seqs)
        adapters.append(dict(train_seq=seq, recipe_hash=LT.recipe_hash(cfg, ds), n_train=len(plan.train),
                             n_val=len(plan.val), cam_variant=plan.cam_variant, depth_variant=plan.depth_variant))
    if not adapters:
        raise A.ConfigError(f'bundle --kind train: no LoRA setting of the config runs on {ds}')
    return out, sorted(meta), adapters


def vivid_complete_meta(cfg: A.RunConfig, ad: Any, seqs: Iterable[str]) -> Tuple[Dict[str, Optional[str]],
                                                                                  Dict[str, List[str]]]:
    """VIVID inputs beyond each sequence's timelists, poses, pcd listing and configured camera sources:
      * the listing of EVERY camera source that exists (invariant_pool draws over vpr_raw and img wherever they exist;
        with only the configured source listed, campus_day2 under protocol_20261017 has 914 pool rows instead of 913
        and the uniform draw changes);
      * img_timelists.txt + range_timelists.txt of every vivid.dt_line_seqs session (clock_line; the invariant pool
        reads them under every dt_source);
      * dt_source fitted: vivid.dt_fitted_file; a cross-session DB: vivid.alignment_file;
      * the frozen query draws {work}/queries/vivid/frozen/* of the evaluation sequences (queries() checks them).
    Returns (files, placeholders)."""
    from lc2rerun.datasets import vivid as V
    vc = cfg.vivid
    root = Path(cfg.roots.vivid)
    files: Dict[str, Optional[str]] = {}
    ph: Dict[str, List[str]] = {}
    for s in sorted(set(seqs)):
        for src in V.SOURCES:
            d = ad._source_dir(s, src)
            if d.is_dir():
                ph[str(d)] = _listing(d, '.png')
    # the invariant query pool evaluates the day-line clock as one of its alternatives whatever the run's own
    # dt_source is (2026-10-18: a diag-clock run on the VM failed without these), so ship them always
    for s in vc.dt_line_seqs:
        for f in ('img_timelists.txt', 'range_timelists.txt'):
            if (root / s / f).exists():
                files[str(root / s / f)] = None
    if vc.dt_source == 'fitted' and vc.dt_fitted_file:
        files[str(vc.dt_fitted_file)] = None
    if vc.db != 'within' and vc.alignment_file and Path(vc.alignment_file).exists():
        files[str(vc.alignment_file)] = None
    if 'diag' in (vc.dt_source, getattr(vc, 'pose_time', 'stamp')) and getattr(vc, 'diag_file', None):
        files[str(vc.diag_file)] = None            # tools/dt_diag.py clocks.json (GT v3)
    if hasattr(ad, '_frozen_path') and vc.queries.rule == 'uniform_gt':
        for s in ad.sequences('eval'):
            p = ad._frozen_path(s, vc.queries)
            if p.exists():
                files[str(p)] = None
    return files, ph


def side_files(cfg: A.RunConfig, ds: str, sides: Iterable[Tuple[A.FrameRef, str, str]], *, render: bool = True,
               log=print, meta_seqs: Iterable[str] = (), complete_meta: bool = True) -> Dict[str, Any]:
    """files / resized / placeholders of a set of (row, appearance, variant id) sides plus the metadata the adapter
    reads on the VM. Depth npz missing locally are rendered first (render.ensure_cached: no in-RAM LRU).
    meta_seqs: further sequences whose metadata (not pixels) the VM needs. complete_meta: VIVID also ships
    vivid_complete_meta (kind train)."""
    from lc2rerun import render as R
    from lc2rerun.datasets import get_adapter
    ad = get_adapter(ds, cfg)
    work = Path(cfg.roots.work)
    files: Dict[str, Optional[str]] = {}
    resized: Dict[str, Tuple[int, int]] = {}
    full_size: Set[str] = set()
    placeholders: Dict[str, List[str]] = {}
    sides = set(sides)
    seqs: Set[str] = {ref.seq for ref, _, _ in sides} | set(meta_seqs)

    cam_cache: Dict[Tuple[str, str], A.CamVariant] = {}
    dep_cache: Dict[Tuple[str, str], A.DepthVariant] = {}

    def cam_variant(ref: A.FrameRef, vid: str) -> A.CamVariant:
        k = (ref.seq, vid)
        if k not in cam_cache:
            for purpose in ('match', 'retrieval', 'train'):
                cv = ad.cam_variant(ref.seq, purpose)
                if cv.id() == vid:
                    cam_cache[k] = cv
                    break
            else:
                raise A.ProvenanceError(f'{ref.id()}: camera variant {vid} not produced by this config')
        return cam_cache[k]

    def dep_variant(ref: A.FrameRef, vid: str) -> A.DepthVariant:
        k = (ref.seq, vid)
        if k not in dep_cache:
            for role in ('db', 'query', 'train'):
                try:
                    dv = ad.depth_variant(ref.seq, role)
                except ValueError:            # adapters without a 'train' depth role
                    continue
                if dv.id() == vid:
                    dep_cache[k] = dv
                    break
            else:
                raise A.ProvenanceError(f'{ref.id()}: depth variant {vid} not produced by this config')
        return dep_cache[k]

    n_depth = n_img = n_rendered = n_unrendered = 0
    t0 = time.time()
    for i, (ref, app, vid) in enumerate(sorted(sides, key=lambda x: (x[0].seq, x[0].idx, x[1], x[2]))):
        if app == 'rgb':
            cv = cam_variant(ref, vid)
            if ds == 'vivid':
                p = str(ad.rgb_path(ref, cv))
            else:
                p = ad.frame_table(ref.seq).frames[ref.idx].cam_path
            if not p:
                raise A.ProvenanceError(f'{ref.id()} has no camera image')
            files[p] = None
            if ds == 'boreas' and cv.scale != 1.0:
                if resized.get(p, tuple(cv.size)) != tuple(cv.size):
                    full_size.add(p)                  # one image at two sizes: ship the original
                resized[p] = tuple(cv.size)
            elif ds == 'boreas':
                full_size.add(p)
            n_img += 1
        else:
            dv = dep_variant(ref, vid)
            cp = R.cache_path(ad, ref, dv, work)
            if not cp.exists():
                if not render:                    # dry run: count what a real build would render
                    n_unrendered += 1
                    continue
                R.ensure_cached(ad, ref, dv, work)
                n_rendered += 1
            files[str(cp)] = None
            files[str(cp.parent / 'depth_meta.json')] = None
            n_depth += 1
        if (i + 1) % 2000 == 0:
            log(f'  {ds}: {i + 1}/{len(sides)} sides ({n_rendered} rendered, {time.time() - t0:.0f} s)')
    # metadata the adapter reads to build frame / GT tables on the VM
    if ds == 'kitti360':
        root = Path(cfg.roots.kitti)
        for f in ('calib_cam_to_velo.txt', 'calib_cam_to_pose.txt', 'perspective.txt'):
            files[str(root / 'calibration' / f)] = None
        for s in sorted(seqs):
            for p in (ad.pose_file(s), ad.cam0_to_world_file(s)):
                if p.exists():
                    files[str(p)] = None
            placeholders[str(ad.img_dir(s))] = _listing(ad.img_dir(s), '.png')
            placeholders[str(ad.velo_dir(s))] = _listing(ad.velo_dir(s), '.bin')
            if ad.cam_dir(s) != ad.img_dir(s):            # kitti360.camera image_00_rect_rgb: rows live in the root
                placeholders[str(ad.cam_dir(s))] = _listing(ad.cam_dir(s), '.png')
    elif ds == 'vivid':
        root = Path(cfg.roots.vivid)
        files[str(Path(cfg.roots.vivid_calib))] = None
        for s in sorted(seqs):
            for p in (root / s / 'range_timelists.txt', root / s / 'poses' / 'poses.txt'):
                files[str(p)] = None
            placeholders[str(root / s / 'pcd')] = _listing(root / s / 'pcd', '.pcd')
            for purpose in ('match', 'retrieval', 'train'):
                src = ad.cam_variant(s, purpose).source
                d = ad._source_dir(s, src)
                placeholders[str(d)] = _listing(d, '.png')
        if complete_meta:
            more_files, more_ph = vivid_complete_meta(cfg, ad, seqs)
            files.update(more_files)
            placeholders.update(more_ph)
    elif ds == 'boreas':
        root = Path(cfg.roots.boreas)
        ad.save_frame_tables(sorted(seqs))
        drives = sorted({ad._parse(s)[0] for s in seqs})
        for s in sorted(seqs):
            files[str(ad._frames_path(s))] = None
        for d in drives:
            for f in ('calib/T_camera_lidar.txt', 'calib/P_camera.txt', 'applanix/camera_poses.csv',
                      'applanix/lidar_poses.csv'):
                p = root / d / f
                if p.exists():
                    files[str(p)] = None
            for f in sorted((root / d / 'calib').glob('*')):
                files[str(f)] = None
    for p in full_size:
        resized.pop(p, None)
    for k in list(placeholders):
        placeholders[k] = [n for n in placeholders[k] if str(Path(k) / n) not in files]
    return dict(files=files, resized=resized, placeholders=placeholders, depth=n_depth, images=n_img,
                rendered=n_rendered, depth_to_render=n_unrendered, seqs=sorted(seqs))


SKIP_PARTS = ('__pycache__', '.git', '.pytest_cache')
SKIP_PREFIXES = ('.tmp',)          # tests/.tmp_pytest, .tmp_cli, ... scratch trees


def cache_homes() -> Dict[str, Path]:
    return dict(HF_HOME=Path(os.environ.get('HF_HOME', Path.home() / '.cache' / 'huggingface')),
                TORCH_HOME=Path(os.environ.get('TORCH_HOME', Path.home() / '.cache' / 'torch')))


def code_files(cfg: A.RunConfig) -> Dict[str, Optional[str]]:
    from lc2rerun.config import RERUN_ROOT
    from lc2rerun.evaluate import legacy as L
    files: Dict[str, Optional[str]] = {}

    def skipped(p: Path, base: Path) -> bool:
        rel = p.relative_to(base).parts
        return (any(x in SKIP_PARTS for x in rel) or any(x.startswith(SKIP_PREFIXES) for x in rel)
                or p.suffix == '.pyc')

    def add_tree(base: Path) -> None:
        if base.is_file():
            files[str(base)] = None
            return
        for p in sorted(base.rglob('*')):
            if p.is_file() and not skipped(p, base):
                files[str(p)] = None

    # LC2RERUN_CODE_LIGHT=1 (2026-10-17): a code bundle for retrieval / LoRA runs only - no MINIMA weights, no
    # DINOv2 ViT-L checkpoint (RoMa) and no R0 artifacts; the upload link is slow and those runs never match.
    light = os.environ.get('LC2RERUN_CODE_LIGHT') == '1'
    for sub in ('lc2rerun', 'configs', 'docs', 'tests'):
        add_tree(RERUN_ROOT / sub)
    if (RERUN_ROOT / 'pytest.ini').exists():
        files[str(RERUN_ROOT / 'pytest.ini')] = None
    mini = Path(cfg.roots.minima)
    for sub in ('load_model.py', 'src', 'third_party/RoMa_minima', 'weights/minima_roma.pth'):
        if light and sub.startswith('weights'):
            continue
        if (mini / sub).exists():
            add_tree(mini / sub)
    homes = cache_homes()
    repo = homes['HF_HOME'] / 'hub' / ('models--' + cfg.roots.hf_model.replace('/', '--'))
    if repo.exists():
        for p in sorted(repo.rglob('*')):
            if p.is_file() or p.is_symlink():
                files[str(p)] = None
    dv = homes['TORCH_HOME'] / 'hub' / 'checkpoints' / 'dinov2_vitl14_pretrain.pth'
    if dv.exists() and not light:
        files[str(dv)] = None
    # gate records (bound to module hashes, scope and inputs that are identical on the VM) and the R0 artifacts
    reg = Path(cfg.roots.work) / 'regress'
    if (reg / 'gates.json').exists():
        files[str(reg / 'gates.json')] = None
        for rp in sorted(reg.glob('*/report.json')):
            files[str(rp)] = None
    if light:
        return files
    for e in L.load_manifest_roots(L.MANIFEST, L.roots_from_cfg(cfg.roots)):
        for a in L.entry_artifacts(e):
            if Path(a).is_file():
                files[str(a)] = None
    return files


def code_synthetic(cfg: A.RunConfig) -> Dict[str, bytes]:
    """Files that exist only inside the code bundle: work/bundle_env.json (read by cli.set_env on the VM)."""
    from lc2rerun.cli import BUNDLE_ENV
    env = {k: str(v) for k, v in cache_homes().items()}
    return {str(BUNDLE_ENV): json.dumps(env, indent=1).encode()}


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Packing
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def _add_bytes(tf: tarfile.TarFile, path: str, data: bytes) -> int:
    import io
    ti = tarfile.TarInfo(path.lstrip('/'))
    ti.size = len(data)
    ti.mtime = int(time.time())
    ti.mode = 0o644
    tf.addfile(ti, io.BytesIO(data))
    return len(data)


def _add(tf: tarfile.TarFile, path: str, resized: Optional[Tuple[int, int]]) -> int:
    arc = path.lstrip('/')
    p = Path(path)
    if resized is not None:
        import io
        import cv2
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise OSError(f'unreadable {path}')
        if img.shape[:2] != (resized[1], resized[0]):
            img = cv2.resize(img, resized)
        ok, buf = cv2.imencode('.png', img)
        if not ok:
            raise OSError(f'cannot encode {path}')
        data = buf.tobytes()
        ti = tarfile.TarInfo(arc)
        ti.size = len(data)
        ti.mtime = int(p.stat().st_mtime)
        ti.mode = 0o644
        tf.addfile(ti, io.BytesIO(data))
        return len(data)
    if p.is_symlink():
        tf.add(path, arcname=arc, recursive=False)
        return 0
    tf.add(path, arcname=arc, recursive=False)
    return p.stat().st_size


def split_file(path: Path, chunk: int = CHUNK_BYTES) -> List[Path]:
    out = []
    with open(path, 'rb') as f:
        i = 0
        while True:
            b = f.read(chunk)
            if not b:
                break
            q = path.with_name(f'{path.name}.{i:03d}')
            with open(q, 'wb') as g:
                g.write(b)
            out.append(q)
            i += 1
    return out


def pack(files: Dict[str, Optional[str]], out: Path, resized: Optional[Dict[str, Tuple[int, int]]] = None,
         part_bytes: int = PART_BYTES, chunk_bytes: int = CHUNK_BYTES, log=print,
         synthetic: Optional[Dict[str, bytes]] = None) -> Dict[str, Any]:
    """synthetic: {VM path: bytes} written into the tars without a local file (bundle markers, bundle_env.json)."""
    out.mkdir(parents=True, exist_ok=True)
    resized = resized or {}
    synthetic = dict(synthetic or {})
    parts: List[Path] = []
    tf, size = None, 0
    n = 0
    for path in sorted(set(files) | set(synthetic)):
        if tf is None or size > part_bytes:
            if tf is not None:
                tf.close()
            parts.append(out / f'part{len(parts):02d}.tar')
            tf = tarfile.open(parts[-1], 'w')
            size = 0
        if path in synthetic:
            size += _add_bytes(tf, path, synthetic[path])
        else:
            size += _add(tf, path, resized.get(path))
        n += 1
    if tf is not None:
        tf.close()
    lines, chunks = [], 0
    for p in parts:
        md5 = _md5(p)
        lines.append(f'{p.name} {md5}')
        chunks += len(split_file(p, chunk_bytes))
        p.unlink()
    (out / 'chunk_md5.txt').write_text('\n'.join(lines) + '\n')
    return dict(parts=[p.name for p in parts], chunks=chunks, files=n)


def bundle(cfg: A.RunConfig, ds: str, out: Path) -> Dict[str, Any]:
    """Per-dataset Colab bundle: frames, poses, calibration, the camera images the plan needs, npz depth, tops
    (never VLAD descriptors), manifest, tar parts of ~400 MB split into 40 MB chunks with md5; ds 'code' bundles
    MINIMA src + RoMa + weights, the DINOv3 HF cache and lc2rerun. Identical absolute paths on the VM."""
    return bundle_plan(cfg, ds, Path(out))


def bundle_plan(cfg: A.RunConfig, ds: str, out: Path, plan_id: Optional[str] = None, dry_run: bool = False,
                max_keys: Optional[int] = None, log=print, kind: str = 'match') -> Dict[str, Any]:
    from lc2rerun import store as S
    from lc2rerun.match.core import BUNDLE_MARKER
    if kind not in ('match', 'retrieval', 'train', 'inputs224'):
        raise A.ConfigError(f'bundle kind {kind!r} unknown (match | retrieval | train | inputs224)')
    out = Path(out) / (ds if kind == 'match' or ds == 'code' else f'{ds}-{kind}')
    t0 = time.time()
    synthetic: Dict[str, bytes] = {}
    if ds == 'code':
        files, resized, ph, info = code_files(cfg), {}, {}, {}
        synthetic = code_synthetic(cfg)
        pid = None
    elif ds not in A.DATASETS:
        raise A.ConfigError(f'bundle: dataset {ds!r} unknown (or "code")')
    elif kind == 'retrieval':
        if max_keys is not None:
            raise A.ConfigError('--max-keys applies to match bundles only')
        info = side_files(cfg, ds, retrieval_sides(cfg, ds), render=not dry_run, log=log)
        files, resized, ph = info.pop('files'), info.pop('resized'), info.pop('placeholders')
        pid = None
    elif kind == 'inputs224':
        # retrieval + LoRA runs on Colab from the 224 x 224 input cache (tools/inputs224.py), not the full images:
        # the cache PNGs, the metadata of every sequence they touch, and one real camera image per KITTI
        # sequence (Kitti360Adapter.validate reads it). Run with LC2RERUN_INPUT_CACHE=read on the VM.
        if max_keys is not None:
            raise A.ConfigError('--max-keys applies to match bundles only')
        from lc2rerun.tools import inputs224 as I224
        sides = I224.sides_of(cfg, ds)
        f224 = I224.build(cfg, ds, sides, log=log) if not dry_run else {}
        seqs224 = sorted({r.seq for r, _, _ in sides})
        info = side_files(cfg, ds, [], render=False, log=log, meta_seqs=seqs224, complete_meta=True)
        files, resized, ph = info.pop('files'), info.pop('resized'), info.pop('placeholders')
        files.update(f224)
        if ds == 'kitti360':
            from lc2rerun.datasets import get_adapter
            kad = get_adapter(ds, cfg)
            for s_ in seqs224:
                files[kad.frame_table(s_).frames[0].cam_path] = None
        for k in list(ph):
            ph[k] = [n for n in ph[k] if str(Path(k) / n) not in files]
        info.update(inputs224=len(f224), sides=len(sides))
        pid = None
    elif kind == 'train':
        if max_keys is not None:
            raise A.ConfigError('--max-keys applies to match bundles only')
        sides, meta_seqs, adapters = train_sides(cfg, ds)
        info = side_files(cfg, ds, sides, render=not dry_run, log=log, meta_seqs=meta_seqs, complete_meta=True)
        files, resized, ph = info.pop('files'), info.pop('resized'), info.pop('placeholders')
        info['adapters'] = adapters
        pid = None
    else:
        pid, keys = plan_keys(cfg, ds, plan_id)
        n_all = len(keys)
        if max_keys is not None:
            keys = keys[: int(max_keys)]
        info = dataset_files(cfg, ds, keys, render=not dry_run, log=log)
        files, resized, ph = info.pop('files'), info.pop('resized'), info.pop('placeholders')
        plan_dir = Path(cfg.roots.work) / 'plan' / pid
        for p in sorted(plan_dir.glob('*.json')):
            if not p.name.startswith('bundle_'):
                files[str(p)] = None
        partial = len(keys) < n_all
        marker = dict(ds=ds, plan_id=pid, kind='match', partial=partial, n_keys=len(keys), n_plan_keys=n_all,
                      created=time.time(), keys=[k.key_str() for k in keys] if partial else None)
        synthetic[str(plan_dir / BUNDLE_MARKER.format(ds=ds))] = json.dumps(marker).encode()
        info['keys'] = len(keys)
    missing = [p for p in files if not Path(p).exists() and not Path(p).is_symlink()]
    if missing:
        raise A.ConfigError(f'bundle {ds}: {len(missing)} files missing, e.g. {missing[:3]}')
    total = sum(Path(p).stat().st_size for p in files if Path(p).is_file())
    manifest = dict(ds=ds, kind='code' if ds == 'code' else kind, plan_id=pid, created=time.time(),
                    n_files=len(files) + len(synthetic), bytes_raw=total, resized_images=len(resized),
                    placeholder_dirs=len(ph), placeholders=sum(len(v) for v in ph.values()),
                    partial=max_keys is not None, synthetic=sorted(synthetic), **info, env=S.env_versions())
    if dry_run:
        manifest['dry_run'] = True
        log(f'bundle {ds} (dry run): {len(files)} files, {total / 1e9:.2f} GB before resizing/compression'
            + (f'; {info.get("depth_to_render")} depth maps not rendered yet (not counted)'
               if info.get('depth_to_render') else ''))
        return manifest
    if out.exists() and any(out.iterdir()):
        raise A.ConfigError(f'{out} is not empty; bundles are written once')
    rep = pack(files, out, resized, log=log, synthetic=synthetic)
    (out / 'placeholders.json').write_text(json.dumps(ph))
    manifest.update(rep, seconds=round(time.time() - t0, 1))
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1, default=str))
    log(f'bundle {ds}: {len(files)} files in {len(rep["parts"])} parts / {rep["chunks"]} chunks under {out}')
    return manifest


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# VM side
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def _md5_list(d: Path) -> List[Tuple[str, str]]:
    out = []
    for line in (d / 'chunk_md5.txt').read_text().split('\n'):
        if line.strip():
            name, md5 = line.split()
            out.append((name, md5))
    return out


def assemble(d: Path) -> List[str]:
    """Join {name}.NNN chunks into {name}.tmp, check the md5 of chunk_md5.txt and rename; returns the problems.
    Idempotent: a part already assembled with its recorded md5 is kept (a re-run notebook cell), and a part without
    chunks is never written. Chunks are kept (setup removes them once the parts are extracted)."""
    d = Path(d)
    bad = []
    for name, md5 in _md5_list(d):
        target = d / name
        if target.exists() and _md5(target) == md5:
            continue
        parts = sorted(d.glob(f'{name}.[0-9][0-9][0-9]'))
        if not parts:
            bad.append(f'{name}: no chunks' + (' and the assembled part has another md5' if target.exists() else ''))
            continue
        tmp = d / f'{name}.tmp'
        h = hashlib.md5()
        with open(tmp, 'wb') as fo:
            for p in parts:
                b = p.read_bytes()
                h.update(b)
                fo.write(b)
        if h.hexdigest() != md5:
            tmp.unlink()
            bad.append(f'{name}: md5 mismatch ({len(parts)} chunks)')
            continue
        os.replace(tmp, target)
    return bad


def setup(d: Path, root: str = '/', keep_chunks: bool = False) -> Dict[str, int]:
    """Check every part against chunk_md5.txt, extract it to root (absolute paths), create the empty placeholder
    files, then remove the chunks of the extracted parts (unless keep_chunks)."""
    d = Path(d)
    n_files = 0
    md5s = dict(_md5_list(d)) if (d / 'chunk_md5.txt').exists() else {}
    tars = sorted(d.glob('part*.tar'))
    if md5s:
        missing = sorted(set(md5s) - {t.name for t in tars})
        if missing:
            raise OSError(f'{d}: parts {missing} are not assembled (run assemble first)')
        for t in tars:
            if t.name in md5s and _md5(t) != md5s[t.name]:
                raise OSError(f'{t}: md5 differs from chunk_md5.txt; re-run assemble')
    for t in tars:
        with tarfile.open(t) as tf:
            members = tf.getmembers()
            for m in members:
                if m.name.startswith('/') or '..' in Path(m.name).parts:
                    raise OSError(f'{t.name}: unsafe member {m.name}')
            tf.extractall(root)
            n_files += len(members)
    made = 0
    php = d / 'placeholders.json'
    if php.exists():
        for dd, names in json.loads(php.read_text()).items():
            target = Path(root) / dd.lstrip('/')
            target.mkdir(parents=True, exist_ok=True)
            for n in names:
                p = target / n
                if not p.exists():
                    p.touch()
                    made += 1
    removed = 0
    if not keep_chunks:
        for t in tars:
            for c in d.glob(f'{t.name}.[0-9][0-9][0-9]'):
                c.unlink()
                removed += 1
    return dict(files=n_files, placeholders=made, chunks_removed=removed)


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description='Colab bundle helpers (VM side)')
    sub = ap.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('assemble')
    a.add_argument('dir', type=Path)
    s = sub.add_parser('setup')
    s.add_argument('dir', type=Path)
    s.add_argument('--root', default='/')
    s.add_argument('--keep-chunks', action='store_true')
    args = ap.parse_args(argv)
    if args.cmd == 'assemble':
        bad = assemble(args.dir)
        print('\n'.join(bad) if bad else 'all chunks ok')
        return 0 if not bad else 1
    print(setup(args.dir, args.root, keep_chunks=args.keep_chunks))
    return 0


__all__ = ['bundle', 'bundle_plan', 'plan_keys', 'dataset_files', 'side_files', 'retrieval_sides', 'train_sides',
           'vivid_complete_meta', 'code_files', 'code_synthetic', 'cache_homes', 'pack', 'assemble', 'setup']

if __name__ == '__main__':
    sys.exit(main())
