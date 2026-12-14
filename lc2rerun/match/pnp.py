"""P3P-RANSAC on stored (dequantised) matches - numpy + cv2 only, imported by spawned PnP workers.

Every PnP computation of the harness, at match time or later on CPU (pnp-variants, gates R2/GR, import-pilot),
calls pnp_from_matches(record, PnPConfig) on api.decode_matches(record), so a recomputation equals the stored
record exactly: cv2.solvePnPRansac with SOLVEPNP_P3P (non-USAC) uses a fixed internal RNG, so identical inputs give
identical outputs whatever the thread count, and cv2.setRNGSeed is not needed.

Arithmetic (bit-identical to the legacy code on identical inputs):
  * run_pnp of eval_zeroshot_kitti_all.py / eval_zeroshot_refill.py / boreas_pipeline_meansub.py:
      has_d = (d > 0.1) & (d < 30); >= 10 valid; X = ((u - cx) d / fx, (v - cy) d / fy, d) at the (float) b pixel,
      d read at the truncated b pixel (MatchRecord.d1); solvePnPRansac(X, x_a, K, zeros(4), 10000 it, 5 px, 0.999,
      P3P); ok needs >= 6 inliers; rho = inliers / n_valid;
  * pnp_variant of pilot posthoc_variants.py for the processing presets (conf95, mindepth3, bonnet, depth80,
    reproj3, reproj8, lo) and its 8x8 inlier coverage on img_a.

The pool (make_pool) uses the spawn context and is created before the matcher initialises CUDA; workers run with
one thread and at the configured niceness (env LC2RERUN_NICE, set by the caller before make_pool).
"""
from __future__ import annotations

import multiprocessing as mp
import os
import time
from concurrent.futures import Future, ProcessPoolExecutor
from typing import Any, Callable, List, Tuple

import cv2
import numpy as np

from .. import api as A

METHOD_FLAGS = {'p3p': cv2.SOLVEPNP_P3P, 'ap3p': cv2.SOLVEPNP_AP3P, 'epnp': cv2.SOLVEPNP_EPNP,
                'sqpnp': cv2.SOLVEPNP_SQPNP}
THREAD_VARS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
               'VECLIB_MAXIMUM_THREADS')
_TP_LIMITS = None   # threadpoolctl handle kept alive in workers


def lift(mk_b: np.ndarray, d1: np.ndarray, K: np.ndarray) -> np.ndarray:
    """b pixels + lift depth -> 3D points in the b camera: ((u - cx) d / fx, (v - cy) d / fy, d) (legacy order)."""
    return np.stack([(mk_b[:, 0] - K[0, 2]) * d1 / K[0, 0], (mk_b[:, 1] - K[1, 2]) * d1 / K[1, 1], d1], 1)


def match_filter(mk_a: np.ndarray, conf: np.ndarray, d1: np.ndarray, cfg: A.PnPConfig, H_a: int) -> np.ndarray:
    """PnPConfig filter, in this order: depth_min < d1 < depth_max (None = no cap), conf >= conf_min,
    d1 >= lift_min, a-pixel row < (1 - bonnet_frac) * H_a."""
    keep = d1 > cfg.depth_min
    if cfg.depth_max is not None:
        keep &= d1 < cfg.depth_max
    if cfg.conf_min is not None:
        keep &= conf >= cfg.conf_min
    if cfg.lift_min is not None:
        keep &= d1 >= cfg.lift_min
    if cfg.bonnet_frac:
        keep &= mk_a[:, 1] < (1 - cfg.bonnet_frac) * H_a
    return keep


def _fail(n_valid: int, t0: float) -> A.PnPResult:
    return A.PnPResult(False, None, None, 0, int(n_valid), 0.0, 0.0, time.perf_counter() - t0)


def pnp_from_matches(m: A.MatchRecord, cfg: A.PnPConfig) -> A.PnPResult:
    """P3P-RANSAC on decode_matches(m) with the cfg filter; 3D = lift(mk_b, d1, K); 2D = mk_a."""
    t0 = time.perf_counter()
    if cfg.method not in METHOD_FLAGS:
        raise ValueError(f'unknown PnP method {cfg.method!r}')
    if cfg.refine not in ('none', 'lo'):
        raise ValueError(f'unknown PnP refinement {cfg.refine!r}')
    if m.n == 0:
        return _fail(0, t0)
    mk_a, mk_b, conf, d1 = A.decode_matches(m)
    W_a, H_a = int(m.size_a[0]), int(m.size_a[1])
    keep = match_filter(mk_a, conf, d1, cfg, H_a)
    n_valid = int(keep.sum())
    if n_valid < cfg.min_valid:
        return _fail(n_valid, t0)
    K = np.asarray(m.K, np.float64)
    X = lift(mk_b[keep], d1[keep], K).astype(np.float64)
    x = mk_a[keep].astype(np.float64)
    try:
        ok, rvec, tvec, inl = cv2.solvePnPRansac(X, x, K, np.zeros(4), iterationsCount=int(cfg.iters),
                                                 reprojectionError=float(cfg.reproj_px),
                                                 confidence=float(cfg.confidence), flags=METHOD_FLAGS[cfg.method])
    except cv2.error:                       # degenerate input; the legacy scripts would have crashed here
        return _fail(n_valid, t0)
    if not ok or inl is None or len(inl) < cfg.min_inliers:
        return _fail(n_valid, t0)
    inl = inl.reshape(-1)
    if cfg.refine == 'lo':                  # posthoc_variants 'lo': iterative refinement on the inliers, recount
        ok2, rvec2, tvec2 = cv2.solvePnP(X[inl], x[inl], K, np.zeros(4), rvec.copy(), tvec.copy(),
                                         useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
        if ok2:
            rvec, tvec = rvec2, tvec2
            proj, _ = cv2.projectPoints(X, rvec, tvec, K, np.zeros(4))
            inl = np.nonzero(np.linalg.norm(proj.reshape(-1, 2) - x, axis=1) < float(cfg.reproj_px))[0]
            if len(inl) < cfg.min_inliers:
                return _fail(n_valid, t0)
    R, _ = cv2.Rodrigues(rvec)
    gx = np.clip((x[inl, 0] / W_a * 8).astype(int), 0, 7)
    gy = np.clip((x[inl, 1] / H_a * 8).astype(int), 0, 7)
    cov = float(len(set(zip(gx.tolist(), gy.tolist()))) / 64.0)
    n_inl = int(len(inl))
    return A.PnPResult(True, np.asarray(R, np.float64), np.asarray(tvec, np.float64).reshape(3), n_inl, n_valid,
                       n_inl / n_valid, cov, time.perf_counter() - t0)


def effective_config(cfg: A.PnPConfig, ds: str) -> A.PnPConfig:
    """The bonnet preset applies to VIVID only; KITTI and Boreas run it as cap30 (posthoc_variants: bonnet 0) while
    their records keep the preset's pnp_id, so one eval.pnp_id works for every dataset."""
    import dataclasses
    if cfg.bonnet_frac and ds != 'vivid':
        return dataclasses.replace(cfg, bonnet_frac=0.0)
    return cfg


def pnp_job(job: Tuple[str, A.MatchRecord, Tuple[A.PnPConfig, ...]]) -> Tuple[str, List[A.PnPResult]]:
    """Worker entry point: (key_str, record, configs) -> (key_str, results in config order)."""
    key_str, m, configs = job
    return key_str, [pnp_from_matches(m, c) for c in configs]


def _ping(_: Any = None) -> int:
    return os.getpid()


def worker_init() -> None:
    """cv2.setNumThreads(1); OMP/OPENBLAS/MKL threads 1; os.nice(compute.nice)."""
    global _TP_LIMITS
    for v in THREAD_VARS:
        os.environ[v] = '1'
    try:
        cv2.setNumThreads(1)
    except Exception:  # noqa: BLE001
        pass
    try:
        from threadpoolctl import threadpool_limits
        _TP_LIMITS = threadpool_limits(1)
    except Exception:  # noqa: BLE001
        pass
    try:
        target = int(os.environ.get('LC2RERUN_NICE', '10'))
        cur = os.nice(0)
        if target > cur:
            os.nice(target - cur)
    except (OSError, ValueError):
        pass


class InlinePool:
    """make_pool(0): runs every job in the calling process (bench with 0 PnP workers, tests)."""

    def submit(self, fn: Callable, *args, **kw) -> Future:
        f: Future = Future()
        try:
            f.set_result(fn(*args, **kw))
        except BaseException as e:  # noqa: BLE001
            f.set_exception(e)
        return f

    def map(self, fn: Callable, it, chunksize: int = 1):
        return map(fn, it)

    def shutdown(self, wait: bool = True, cancel_futures: bool = False) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.shutdown()


def make_pool(n_workers: int, context: str = 'spawn'):
    """concurrent.futures.ProcessPoolExecutor(n_workers, mp_context=get_context(context),
    initializer=worker_init). Must be created before any CUDA initialisation in the parent."""
    if n_workers <= 0:
        return InlinePool()
    if context == 'fork':
        raise A.ConfigError('the PnP pool never forks (CUDA); use spawn or forkserver')
    ctx = mp.get_context(context)
    saved = {v: os.environ.get(v) for v in THREAD_VARS}
    os.environ.update({v: '1' for v in THREAD_VARS})   # children import numpy/cv2 with one thread
    try:
        ex = ProcessPoolExecutor(max_workers=int(n_workers), mp_context=ctx, initializer=worker_init)
        # Workers are spawned on demand at submit time: start all of them now, while the env says one thread and
        # before the caller loads the matcher.
        futs = [ex.submit(_ping) for _ in range(int(n_workers))]
        for f in futs:
            f.result(timeout=600)
    finally:
        for v, old in saved.items():
            if old is None:
                os.environ.pop(v, None)
            else:
                os.environ[v] = old
    return ex
