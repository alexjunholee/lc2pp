"""Build the 224 x 224 retrieval / LoRA input cache (retrieval/plugins.py ImageSource, LC2RERUN_INPUT_CACHE).

  python3 -m lc2rerun.tools.inputs224 build --config <yaml...> [--set k=v] --dataset DS [--procs 8]
  python3 -m lc2rerun.tools.inputs224 check --config <yaml...> --dataset DS [--n 200]

build writes one PNG per (row, modality, variant) that a retrieval or LoRA run of DS reads (bundle.retrieval_sides
and bundle.train_sides), using ImageSource itself, so the cached pixels are the processor inputs bit for bit.
check recomputes a random sample from the full-resolution inputs and compares it with the cache (must be equal).
The Colab bundle kind 'inputs224' (tools/bundle.py) ships the cache plus the metadata instead of the full images.
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from lc2rerun import api as A

Side = Tuple[A.FrameRef, str, str]          # (row, 'rgb' | 'depth', variant id)


def sides_of(cfg: A.RunConfig, ds: str) -> Set[Side]:
    from lc2rerun.tools import bundle as B
    sides = set(B.retrieval_sides(cfg, ds))
    try:
        tsides, _, _ = B.train_sides(cfg, ds)
        sides |= set(tsides)
    except A.ConfigError:                    # no LoRA setting runs on ds
        pass
    return sides


def _source_for(ad: Any, cfg: A.RunConfig, side: Side):
    """(ImageSource, modality, role) whose ImageSource.variant(...) equals the side's variant id."""
    from lc2rerun.retrieval import plugins as PL
    from lc2rerun.retrieval.lora_train import TrainCamera
    ref, app, vid = side
    if app == 'rgb':
        if ad.cam_variant(ref.seq, 'retrieval').id() == vid:
            return PL.ImageSource(ad, cfg), 'rgb', 'query'
        if ad.cam_variant(ref.seq, 'train').id() == vid:
            return PL.ImageSource(TrainCamera(ad), cfg), 'rgb', 'query'
        raise A.ProvenanceError(f'{ref.id()}: camera variant {vid} is neither the retrieval nor the train variant')
    for role in ('query', 'db', 'train'):
        try:
            if ad.depth_variant(ref.seq, role).id() == vid:
                return PL.ImageSource(ad, cfg), 'depth', role
        except ValueError:
            continue
    raise A.ProvenanceError(f'{ref.id()}: depth variant {vid} is not produced by this config')


_W: Dict[str, Any] = {}


def _init(cfg: A.RunConfig, ds: str) -> None:
    from lc2rerun.datasets import get_adapter
    os.environ['LC2RERUN_INPUT_CACHE'] = 'write'
    _W['cfg'], _W['ad'] = cfg, get_adapter(ds, cfg)
    _W['src'] = {}


def _work(items: Sequence[Tuple[str, int, str, str]]) -> List[str]:
    out = []
    cfg, ad = _W['cfg'], _W['ad']
    for ds, idx, seq_app_vid, seq in items:
        app, vid = seq_app_vid.split('|', 1)
        ref = A.FrameRef(ds, seq, idx)
        k = (seq, app, vid)
        if k not in _W['src']:
            _W['src'][k] = _source_for(ad, cfg, (ref, app, vid))
        src, modality, role = _W['src'][k]
        cp = src.cache_path(ref, modality, vid)
        if not cp.exists():
            img = src._compute(ref, modality, role)
            src.write_cache(ref, modality, vid, img)
        out.append(str(cp))
    return out


def build(cfg: A.RunConfig, ds: str, sides: Optional[Set[Side]] = None, procs: int = 8, log=print) -> Dict[str, None]:
    """Write the cache for every side (existing files are kept) and return {cache path: None} plus the per-key
    input_meta.json files, for the bundle."""
    from pathlib import Path
    sides = sides_of(cfg, ds) if sides is None else sides
    items = sorted((r.ds, r.idx, f'{app}|{vid}', r.seq) for r, app, vid in sides)
    chunks = [items[i:i + 200] for i in range(0, len(items), 200)]
    t0, paths = time.time(), []
    if procs <= 1:
        _init(cfg, ds)
        for c in chunks:
            paths += _work(c)
    else:
        with ProcessPoolExecutor(procs, initializer=_init, initargs=(cfg, ds)) as ex:
            for i, res in enumerate(ex.map(_work, chunks)):
                paths += res
                if (i + 1) % 20 == 0:
                    log(f'  inputs224 {ds}: {len(paths)}/{len(items)} ({time.time() - t0:.0f} s)')
    files: Dict[str, None] = {p: None for p in paths}
    for p in {str(Path(p).parent.parent / 'input_meta.json') for p in paths}:
        files[p] = None
    log(f'inputs224 {ds}: {len(paths)} inputs ({len(sides)} sides) in {time.time() - t0:.0f} s')
    return files


def check(cfg: A.RunConfig, ds: str, n: int = 200, seed: int = 0, log=print) -> Dict[str, Any]:
    """Recompute n random cached inputs from the full-resolution data and compare pixels (must be identical)."""
    from PIL import Image
    from lc2rerun.datasets import get_adapter
    ad = get_adapter(ds, cfg)
    sides = sorted(sides_of(cfg, ds), key=lambda s: (s[0].seq, s[0].idx, s[1], s[2]))
    random.Random(seed).shuffle(sides)
    same = diff = missing = 0
    worst = 0
    for side in sides[:n]:
        src, modality, role = _source_for(ad, cfg, side)
        cp = src.cache_path(side[0], modality, side[2])
        if not cp.exists():
            missing += 1
            continue
        with Image.open(cp) as im:
            a = np.asarray(im.convert('RGB'))
        b = np.asarray(src._compute(side[0], modality, role))
        if a.shape == b.shape and np.array_equal(a, b):
            same += 1
        else:
            diff += 1
            worst = max(worst, int(np.abs(a.astype(int) - b.astype(int)).max()) if a.shape == b.shape else 999)
    rep = dict(ds=ds, checked=same + diff, identical=same, different=diff, missing=missing, max_abs_diff=worst)
    log(f'inputs224 check {ds}: {rep}')
    return rep


def main(argv: Optional[Sequence[str]] = None) -> int:
    from lc2rerun import config as C
    ap = argparse.ArgumentParser(prog='python3 -m lc2rerun.tools.inputs224')
    ap.add_argument('cmd', choices=['build', 'check'])
    ap.add_argument('--config', nargs='+', default=['configs/base.yaml'])
    ap.add_argument('--set', action='append', default=[], metavar='KEY=VALUE')
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--n', type=int, default=200)
    a = ap.parse_args(argv)
    import yaml
    over = {}
    for kv in a.set:
        k, v = kv.split('=', 1)
        over[k] = yaml.safe_load(v)
    cfg = C.load_config(a.config, over)
    if a.cmd == 'build':
        build(cfg, a.dataset, procs=a.procs)
        return 0
    rep = check(cfg, a.dataset, n=a.n)
    return 0 if rep['different'] == 0 and rep['missing'] == 0 and rep['checked'] > 0 else 1


if __name__ == '__main__':
    sys.exit(main())
