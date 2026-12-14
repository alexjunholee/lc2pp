"""Matchers: MINIMA-RoMa large (the only real matcher of the reported tables) and the GT-projected FAKE matcher.

The matcher is always called as matcher(img_a, img_b): a gives the 2D points, b's matched pixels are lifted with the
lift depth (api.PairKey). BGR uint8 inputs, as cv2.imread and render.depth_to_gray3ch produce them.

MINIMA-RoMa is loaded exactly as every legacy script did, from the MINIMA directory:
    load_model('roma', Namespace(method='roma', ckpt='./weights/minima_roma.pth', ckpt2='large'), use_path=False)
and returns mkpts0 / mkpts1 / mconf (RoMa samples about 10,000 matches; confidences are 1.0 or <= 0.05). RoMa's
multinomial sampling is the only random stage of matching, so run_shard seeds torch per pair (seed_all).

FAKE matches (plumbing test only, gate F; NOT a GT validation, because they are built from the same GT tables the
evaluation uses): pilot fake_matches - 500 pixels with 0.1 < depth < 30 m on the lift depth, lifted, moved into the
a camera by the ground truth T_ab, projected, 1 px Gaussian noise, rng default_rng(0), confidence 0.99.
torch is imported lazily: this module is importable without it.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .. import api as A

REAL_MATCHERS = ('minima_roma_large',)
ORDER_SUFFIX_BA = '+ba'   # legacy matching.order: query_first with the query on side b (Boreas L->C): matcher(b, a)


def base_matcher_id(matcher_id: str) -> str:
    return matcher_id[: -len(ORDER_SUFFIX_BA)] if matcher_id.endswith(ORDER_SUFFIX_BA) else matcher_id


class MinimaMatcher:
    """Wraps DataIOWrapper.from_cv_imgs: RawMatches in pixel coordinates of img_a / img_b (float64), conf float32."""

    def __init__(self, fn: Callable, matcher_id: str):
        self.fn = fn
        self.matcher_id = matcher_id
        self.last_match_time: Optional[float] = None   # RoMa forward time measured inside MINIMA (cuda-synchronised)

    def __call__(self, img_a: np.ndarray, img_b: np.ndarray) -> A.RawMatches:
        res = self.fn(img_a, img_b)
        mk0, mk1 = res['mkpts0'], res['mkpts1']
        mconf = np.asarray(res.get('mconf', np.ones(len(mk0))), dtype=np.float32).reshape(-1)
        self.last_match_time = res.get('match_time')
        return A.RawMatches(np.asarray(mk0, np.float64).reshape(-1, 2), np.asarray(mk1, np.float64).reshape(-1, 2), mconf)


def load_matcher(matcher_id: str, roots: A.RootsCfg, gpu_frac: Optional[float] = None) -> A.Matcher:
    """MINIMA-RoMa large: chdir(roots.minima), load_model('roma', Namespace(method='roma',
    ckpt='./weights/minima_roma.pth', ckpt2='large'), use_path=False). Call only AFTER the PnP pool exists."""
    base = base_matcher_id(matcher_id)
    if base not in REAL_MATCHERS:
        raise A.ConfigError(f'unknown matcher {matcher_id!r} (real matchers: {REAL_MATCHERS}; use fake_matcher for '
                            f'the plumbing test)')
    import torch
    if gpu_frac:
        torch.cuda.set_per_process_memory_fraction(float(gpu_frac))
    minima = str(Path(roots.minima).resolve())
    if minima not in sys.path:
        sys.path.insert(0, minima)
    cwd = os.getcwd()
    before = list(sys.path)
    os.chdir(minima)
    try:
        from load_model import load_model
        fn = load_model('roma', argparse.Namespace(method='roma', ckpt='./weights/minima_roma.pth', ckpt2='large'),
                        use_path=False)
    finally:
        # load_roma appends the relative './third_party/RoMa_minima/'; keep it valid after leaving MINIMA
        for i, p in enumerate(sys.path):
            if p not in before and p and not os.path.isabs(p):
                sys.path[i] = os.path.abspath(os.path.join(minima, p))
        os.chdir(cwd)
    return MinimaMatcher(fn, matcher_id)


class FakeMatcher:
    """GT-projected matches for the plumbing test. run_shard calls bind(key) before every call (the Matcher protocol
    passes images only, and the fake needs the pair's GT and lift depth)."""
    matcher_id = 'fake'

    def __init__(self, gt_lookup: Callable[[A.PairKey], np.ndarray], depth_lookup: Callable[[A.PairKey], np.ndarray],
                 calib_lookup: Callable[[A.PairKey], A.Calib], n: int = 500, noise_px: float = 1.0, seed: int = 0,
                 depth_max: float = 30.0):
        self.gt_lookup, self.depth_lookup, self.calib_lookup = gt_lookup, depth_lookup, calib_lookup
        self.n, self.noise_px, self.seed, self.depth_max = n, noise_px, seed, depth_max
        self.key: Optional[A.PairKey] = None
        self.last_match_time: Optional[float] = None

    def bind(self, key: A.PairKey) -> None:
        self.key = key

    def __call__(self, img_a: np.ndarray, img_b: np.ndarray) -> A.RawMatches:
        if self.key is None:
            raise RuntimeError('FakeMatcher.bind(key) must precede every call')
        t0 = time.perf_counter()
        dm = np.asarray(self.depth_lookup(self.key))
        T_ab = np.asarray(self.gt_lookup(self.key), np.float64)
        calib = self.calib_lookup(self.key)
        rng = np.random.default_rng(self.seed)
        v, u = np.nonzero((dm > 0.1) & (dm < self.depth_max))
        if len(u) == 0:
            z = np.zeros((0, 2))
            return A.RawMatches(z, z.copy(), np.zeros(0, np.float32))
        i = rng.choice(len(u), min(self.n, len(u)), replace=False)
        u, v = u[i].astype(np.float64), v[i].astype(np.float64)
        d = dm[v.astype(int), u.astype(int)]
        K = np.asarray(calib.K, np.float64)
        X = np.stack([(u - K[0, 2]) * d / K[0, 0], (v - K[1, 2]) * d / K[1, 1], d, np.ones_like(d)])
        Xa = (T_ab @ X)[:3]
        front = Xa[2] > 0.1
        pa = (K @ Xa[:, front])[:2] / Xa[2, front]
        inside = (pa[0] >= 0) & (pa[0] < calib.W) & (pa[1] >= 0) & (pa[1] < calib.H)
        mk_b = np.stack([u[front][inside], v[front][inside]], 1)
        mk_a = pa[:, inside].T + rng.normal(0, self.noise_px, (int(inside.sum()), 2))
        self.last_match_time = time.perf_counter() - t0
        return A.RawMatches(mk_a, mk_b, np.full(len(mk_a), 0.99, np.float32))


def fake_matcher(gt_lookup: Callable[[A.PairKey], np.ndarray], depth_lookup: Callable[[A.PairKey], np.ndarray],
                 calib_lookup: Callable[[A.PairKey], A.Calib]) -> A.Matcher:
    """Synthetic matches from the GT (plumbing test only; NOT a GT validation). 500 points, 1 px noise, rng 0."""
    return FakeMatcher(gt_lookup, depth_lookup, calib_lookup)


def seed_all(seed: int) -> None:
    """torch.manual_seed(seed) and torch.cuda.manual_seed_all(seed) (cv2 RANSAC needs no seed)."""
    import torch
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))   # lazy when CUDA is not initialised; never initialises it
