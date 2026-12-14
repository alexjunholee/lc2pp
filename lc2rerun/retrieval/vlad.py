"""VLAD vocabulary, encoding and mean policies (contract api.vlad_api).

The arithmetic is that of refill_20261016/retrieval_vlad_test.py (build_vlad, vlad_desc) and
pilot_20261016/vlad_trainmean.py, so descriptors and top-K lists match the pilot bit for bit:
  vocabulary  rng = default_rng(seed); idx = rng.choice(len(flat), min(max_tokens, len(flat)), replace=False);
              MiniBatchKMeans(n_words, batch_size=4096, n_init=3, random_state=seed).fit(flat[idx]) on the
              flattened DB-modality tokens (float32 of the float16-rounded tokens); fitted locally on CPU and shipped
              (sklearn differs on Colab)
  encode      per frame: hard assignment by argmin of the broadcast squared distance, residual sums per word,
              intra-normalisation (max(norm, 1e-12)), flatten, L2 (max(norm, 1e-12))
  centre      subtract a mean AFTER aggregation and L2-normalise rows (no epsilon, as the pilot)
Mean policies (VladCfg.mean): 'train_seq' (VLADtm: query mean from rows that are never queries, DB mean from the DB),
'none' (no query mean; the DB mean is still subtracted, as vlad_trainmean 'no query mean'), legacy 'transductive'
(query mean over the query set, retrieval_vlad_test.vlad_desc / Boreas meansub).
fit_vocab_streaming() draws the same sample without holding every token in memory (the index depends only on the
total token count), so long sequences can be streamed batch by batch.
"""
from __future__ import annotations

from typing import Iterable, Optional, Tuple

import numpy as np

from lc2rerun import api as A


def vocab_sample_index(n_total: int, cfg: A.VladCfg) -> np.ndarray:
    """Positions (into the flattened [N * T] token array) of the vocabulary sample, in draw order."""
    return np.random.default_rng(cfg.seed).choice(n_total, min(cfg.max_tokens, n_total), replace=False)


def _kmeans(sample: np.ndarray, cfg: A.VladCfg) -> np.ndarray:
    from sklearn.cluster import MiniBatchKMeans
    km = MiniBatchKMeans(n_clusters=cfg.n_words, batch_size=4096, n_init=3, random_state=cfg.seed)
    return km.fit(np.asarray(sample, np.float32)).cluster_centers_.astype(np.float32)


def fit_vocab(tokens: np.ndarray, cfg: A.VladCfg) -> np.ndarray:
    """64 centres: rng default_rng(seed) picks <= max_tokens tokens of the flattened DB-modality tokens,
    MiniBatchKMeans(n_clusters, batch_size=4096, n_init=3, random_state=seed); float32. Always fitted locally on
    CPU and shipped (sklearn versions differ on Colab)."""
    tokens = np.asarray(tokens)
    flat = tokens.reshape(-1, tokens.shape[-1]).astype(np.float32)
    idx = vocab_sample_index(len(flat), cfg)
    return _kmeans(flat[idx], cfg)


def fit_vocab_streaming(n_frames: int, n_tokens: int,
                        token_batches: Iterable[Tuple[int, np.ndarray]], cfg: A.VladCfg) -> np.ndarray:
    """fit_vocab over token batches (start frame, tokens [B, T, D]) arriving in frame order; identical result
    to fit_vocab on the concatenated tokens."""
    idx = vocab_sample_index(n_frames * n_tokens, cfg)
    order = np.argsort(idx, kind='stable')
    sorted_idx = idx[order]
    picked = []
    j = 0
    for start, tok in token_batches:
        tok = np.asarray(tok)
        lo, hi = start * n_tokens, (start + len(tok)) * n_tokens
        k = int(np.searchsorted(sorted_idx, hi, side='left'))
        if k > j:
            pos = sorted_idx[j:k] - lo
            if pos.min() < 0:
                raise ValueError('token batches must arrive in frame order without gaps')
            flat = tok.reshape(-1, tok.shape[-1])
            picked.append(flat[pos].astype(np.float32))
        j = k
    if j != len(sorted_idx):
        raise ValueError(f'token batches covered {j} of {len(sorted_idx)} sampled positions')
    sample_sorted = np.concatenate(picked) if picked else np.zeros((0, 0), np.float32)
    sample = np.empty_like(sample_sorted)
    sample[order] = sample_sorted
    return _kmeans(sample, cfg)


def encode_one(tokens: np.ndarray, centers: np.ndarray, intra_norm: bool = True) -> np.ndarray:
    """retrieval_vlad_test.build_vlad for one frame (tokens [T, D] float32)."""
    a = np.argmin(((tokens[:, None, :] - centers[None]) ** 2).sum(-1), axis=1)
    v = np.zeros_like(centers, dtype=np.float32)
    for k in range(len(centers)):
        m = a == k
        if m.any():
            v[k] = (tokens[m] - centers[k]).sum(0)
    if intra_norm:
        v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    v = v.reshape(-1)
    return v / max(np.linalg.norm(v), 1e-12)


def encode(tokens: np.ndarray, centers: np.ndarray, intra_norm: bool = True) -> np.ndarray:
    """Hard-assignment VLAD per frame (squared-distance argmin), residual sums, intra-normalisation (optional),
    flatten, L2. [N, 64 * 768] float32. Same arithmetic as retrieval_vlad_test.build_vlad."""
    tokens = np.asarray(tokens)
    centers = np.asarray(centers, np.float32)
    if tokens.ndim == 2:
        tokens = tokens[None]
    out = np.empty((len(tokens), centers.size), np.float32)
    for i, t in enumerate(tokens):
        out[i] = encode_one(np.asarray(t, np.float32), centers, intra_norm)
    return out


def mean_of(v: np.ndarray) -> np.ndarray:
    """Mean VLAD (np.mean over rows of float32, as db.mean(0) / tq.mean(0) in the pilot)."""
    return np.asarray(v, np.float32).mean(0)


def centre(v: np.ndarray, mean: Optional[np.ndarray]) -> np.ndarray:
    """Subtract a mean vector (after aggregation) and L2-normalise rows."""
    x = np.asarray(v, np.float32)
    x = x - np.asarray(mean, np.float32) if mean is not None else x.copy()
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def legacy_boreas_vlad(patch_tokens, centers: np.ndarray, intra_norm: bool = True) -> np.ndarray:
    """boreas_pipeline_meansub.build_vlad_single (torch.cdist assignment, F.normalize) for legacy plug-ins:
    patch_tokens [N, P, D] torch or numpy; intra_norm False = boreas_pipeline_lora (global L2 only)."""
    import torch
    import torch.nn.functional as F
    pt = torch.as_tensor(np.asarray(patch_tokens) if not torch.is_tensor(patch_tokens) else patch_tokens).float()
    ct = torch.from_numpy(np.asarray(centers, np.float32)).float()
    out = np.empty((pt.shape[0], ct.numel()), np.float32)
    for i in range(pt.shape[0]):
        p = pt[i]
        assigns = torch.cdist(p.unsqueeze(0), ct.unsqueeze(0)).squeeze(0).argmin(dim=1)
        v = torch.zeros_like(ct)
        for k in range(ct.shape[0]):
            m = assigns == k
            if m.any():
                v[k] = (p[m] - ct[k]).sum(dim=0)
        if intra_norm:
            v = F.normalize(v, dim=1)
        out[i] = F.normalize(v.flatten(), dim=0).numpy()
    return out


def legacy_permodal(q: np.ndarray, d: np.ndarray, q_mean: Optional[np.ndarray] = None
                    ) -> Tuple[np.ndarray, np.ndarray]:
    """boreas normalize_vlads_permodal: subtract the query-set (or a given) mean and the DB mean, L2 with +1e-8."""
    qm = q.mean(0) if q_mean is None else q_mean
    qc, dc = q - qm, d - d.mean(0)
    return (qc / (np.linalg.norm(qc, axis=1, keepdims=True) + 1e-8),
            dc / (np.linalg.norm(dc, axis=1, keepdims=True) + 1e-8))


__all__ = ['fit_vocab', 'fit_vocab_streaming', 'vocab_sample_index', 'encode', 'encode_one', 'centre', 'mean_of',
           'legacy_boreas_vlad', 'legacy_permodal']
