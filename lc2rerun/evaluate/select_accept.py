"""Candidate selection and pose acceptance (spec section 12; contract api.select_api).

Selection runs over cands[:K] in rank order. Ties go to the first maximum (Python max over range(), as every legacy
script: eval_zeroshot_kitti_all.derive_results_for_k, eval_pnp_rerank_0009_within.py:587, run_pilot.py js/je,
posthoc_variants.decide). A candidate without a PnP hypothesis (rec None, failed_final, err, or pnp_ok False) has
s = eta = rho = 0, so it can only be selected through the fallback.

  argmax_s        key (s, eta)          default (Q11); most reported cells
  argmax_eta      key (eta, s)          manuscript IV-C4 / Alg. 1 / V-B1
  argmax_rho      key rho               legacy (Table IV, Fig. 6)
  argmax_s_strict strict s > best       legacy Boreas (boreas_pipeline_meansub.py:384): best starts at s = 0, only
                                        pnp_ok candidates qualify, no fallback

Fallback when no candidate of cands[:K] has a hypothesis (Q12): 'rank1' selects rank 1 (pnp_ok False, so +PnP counts
its keyframe and K = 1 equals Retr.), 'none' selects nothing (counted as wrong).

Acceptance of the selected candidate (Q13) never accepts a selection without pnp_ok:
  s          s >= s_min
  rho        rho >= rho_min                                                   (legacy)
  plaus      plausible(R_ab, t_ab; g, bounds) and s >= tau                    (posthoc_variants 'plaus')
  consensus  another pnp_ok candidate's T_w_q within consensus_m and consensus_deg (strict <), and s >= tau
  both       plaus and consensus and s >= tau
tau defaults to s_min while it is unset (it must come from the nested leave-one-environment-out before a final run;
config.validate enforces that, not this module). Candidate.plaus is used when candidates.py attached it; otherwise
geometry.plausible is evaluated with the given g and bounds.
"""
from __future__ import annotations

import dataclasses
from typing import List, Mapping, Optional, Sequence, Tuple

import numpy as np

from lc2rerun import api as A

SELECTION_RULES = ('argmax_s', 'argmax_eta', 'argmax_rho', 'argmax_s_strict')
FALLBACKS = ('rank1', 'none')
ACCEPT_RULES = ('s', 'rho', 'plaus', 'consensus', 'both')


def has_pose(c: A.Candidate) -> bool:
    """True when the candidate carries a PnP hypothesis (stored record with pnp_ok)."""
    return c.rec is not None and bool(c.rec.pnp_ok) and not c.rec.err


def cand_scores(c: A.Candidate) -> Tuple[float, int, float]:
    """(s, eta, rho) with failed candidates at zero (spec section 12)."""
    if not has_pose(c):
        return 0.0, 0, 0.0
    r = c.rec
    return float(r.s), int(r.inliers), float(r.ratio)


def _first_max(n: int, key) -> int:
    return max(range(n), key=key)


def select(cands: Sequence[A.Candidate], K: int, rule: str, fallback: str) -> A.Selection:
    """argmax over cands[:K], first maximum in rank order; failed candidates have s = eta = rho = 0.
    argmax_s key (s, eta); argmax_eta key (eta, s); argmax_rho key rho (legacy); argmax_s_strict (Boreas legacy:
    strict s > best over pnp_ok, no fallback). fallback 'rank1' selects rank 1 (pnp_ok False) when no candidate
    has a hypothesis; 'none' selects nothing."""
    if rule not in SELECTION_RULES:
        raise ValueError(f'unknown selection rule {rule!r}; expected one of {SELECTION_RULES}')
    if fallback not in FALLBACKS:
        raise ValueError(f'unknown fallback {fallback!r}; expected one of {FALLBACKS}')
    if K < 1:
        raise ValueError(f'K must be >= 1, got {K}')
    cs = list(cands[:K])
    _check_rank_order(cs)
    if not cs:
        return A.Selection(None, False, 0.0, 0, 0.0, False)
    sc = [cand_scores(c) for c in cs]
    if rule == 'argmax_s_strict':
        best_s, j = 0.0, None
        for i, c in enumerate(cs):
            if has_pose(c) and sc[i][0] > best_s:
                best_s, j = sc[i][0], i
        if j is None:
            return A.Selection(None, False, 0.0, 0, 0.0, False)
        return A.Selection(j, False, sc[j][0], sc[j][1], sc[j][2], False)
    if not any(has_pose(c) for c in cs):
        if fallback == 'rank1':
            return A.Selection(0, True, 0.0, 0, 0.0, False)
        return A.Selection(None, False, 0.0, 0, 0.0, False)
    if rule == 'argmax_s':
        j = _first_max(len(cs), lambda i: (sc[i][0], sc[i][1]))
    elif rule == 'argmax_eta':
        j = _first_max(len(cs), lambda i: (sc[i][1], sc[i][0]))
    else:  # argmax_rho
        j = _first_max(len(cs), lambda i: sc[i][2])
    return A.Selection(j, False, sc[j][0], sc[j][1], sc[j][2], False)


def _check_rank_order(cs: Sequence[A.Candidate]) -> None:
    ranks = [c.rank for c in cs]
    if any(b <= a for a, b in zip(ranks, ranks[1:])):
        raise ValueError(f'candidates must be in increasing rank order, got ranks {ranks}')


def _rot_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(np.asarray(R, np.float64)) - 1) / 2, -1, 1))))


def _plaus(c: A.Candidate, g: Optional[np.ndarray], bounds: Optional[Mapping[str, float]]) -> bool:
    if c.plaus is not None:
        return bool(c.plaus)
    if g is None or bounds is None:
        raise ValueError('plausibility acceptance needs Candidate.plaus or both g and bounds')
    from lc2rerun import geometry  # lazy: keeps this module importable without the geometry implementation
    return bool(geometry.plausible(c.rec.R, c.rec.t, g, bounds))


def consensus(sel_index: int, cands: Sequence[A.Candidate], acc: A.AcceptCfg) -> bool:
    """Another candidate with a pose puts the query within consensus_m and consensus_deg (strict) of the selected
    one (posthoc_variants.decide). Uses Candidate.T_w_q (geometry.query_world, attached by candidates.py)."""
    c = cands[sel_index]
    if c.T_w_q is None:
        return False
    Ts = np.asarray(c.T_w_q, np.float64)
    for k, w in enumerate(cands):
        if k == sel_index or not has_pose(w) or w.T_w_q is None:
            continue
        Tw = np.asarray(w.T_w_q, np.float64)
        if (np.linalg.norm(Ts[:3, 3] - Tw[:3, 3]) < acc.consensus_m
                and _rot_deg(Ts[:3, :3].T @ Tw[:3, :3]) < acc.consensus_deg):
            return True
    return False


def accept(sel: A.Selection, cands: Sequence[A.Candidate], acc: A.AcceptCfg, g: Optional[np.ndarray],
           bounds: Optional[Mapping[str, float]] = None) -> bool:
    """Acceptance of the selected candidate (rules s | rho | plaus | consensus | both); never accepts a
    selection without pnp_ok."""
    if acc.rule not in ACCEPT_RULES:
        raise ValueError(f'unknown acceptance rule {acc.rule!r}; expected one of {ACCEPT_RULES}')
    if sel.index is None:
        return False
    c = cands[sel.index]
    if not has_pose(c):
        return False
    s = float(c.rec.s)
    if acc.rule == 's':
        return s >= acc.s_min
    if acc.rule == 'rho':
        if acc.rho_min is None:
            raise ValueError("acceptance rule 'rho' needs eval.acceptance.rho_min")
        return float(c.rec.ratio) >= acc.rho_min
    tau = acc.s_min if acc.tau is None else acc.tau
    if s < tau:
        return False
    if acc.rule == 'plaus':
        return _plaus(c, g, bounds)
    if acc.rule == 'consensus':
        return consensus(sel.index, cands, acc)
    return _plaus(c, g, bounds) and consensus(sel.index, cands, acc)


def with_threshold(acc: A.AcceptCfg, thr: float) -> A.AcceptCfg:
    """The acceptance rule with its score threshold replaced by thr (the Table III s_min sweep): s_min for 's',
    rho_min for the legacy 'rho' rule, tau (and s_min) for plaus / consensus / both."""
    if acc.rule == 'rho':
        return dataclasses.replace(acc, rho_min=float(thr))
    if acc.rule == 's':
        return dataclasses.replace(acc, s_min=float(thr))
    return dataclasses.replace(acc, s_min=float(thr), tau=float(thr))


def decide(cands: Sequence[A.Candidate], K: int, ecfg: A.EvalCfg, g: Optional[np.ndarray] = None,
           bounds: Optional[Mapping[str, float]] = None, acc: Optional[A.AcceptCfg] = None) -> A.Selection:
    """select() + accept() under one EvalCfg; returns the Selection with .accepted filled. Consensus looks at
    cands[:K] only (the candidates PnP saw)."""
    sel = select(cands, K, ecfg.selection, ecfg.fallback)
    ok = accept(sel, list(cands[:K]), acc or ecfg.acceptance, g, bounds)
    return dataclasses.replace(sel, accepted=bool(ok))


def selected(cands: Sequence[A.Candidate], sel: A.Selection) -> Optional[A.Candidate]:
    return None if sel.index is None else cands[sel.index]


__all__: List[str] = ['select', 'accept', 'decide', 'with_threshold', 'consensus', 'cand_scores', 'has_pose',
                      'selected', 'SELECTION_RULES', 'FALLBACKS', 'ACCEPT_RULES']
