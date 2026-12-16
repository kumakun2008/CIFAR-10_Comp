#!/usr/bin/env python3
"""
Leak-Free Nested 5-Fold CV Ensemble Temperature & Weight Optimizer (v5 Spec Section 4.6)

Implements:
- Per-model temperature calibration (T_m in [0.3, 3.0]) via L-BFGS-B minimizing NLL
  (with pure-Python golden-section fallback when numpy/scipy are absent).
- Constrained ensemble fusion weight optimization (w_m in [0.0, 0.85], sum(w)=1.0,
  L2 regularization 1e-4 toward uniform) via SLSQP inside Nested 5-Fold Stratified CV
  (StratifiedKFold(n_splits=5, shuffle=True, random_state=42)).
- NLL as primary evaluation & selection metric, error count as secondary metric.
- Supports 50,000-sample 5-Fold OOF raw logits, 5,000-sample Val raw logits (and leak-free
  mixed 50k OOF + 5k Val alignment), per-model TTA selection (ViT 2-View vs ConvNeXt 1v/2v),
  auto-pruning of weight-0 models, error Jaccard overlap, and exact two-sided McNemar test.
- Zero Test Leakage: Test caches are NEVER read or evaluated unless --eval-test is explicitly
  passed. Outputs `ensemble_opt_summary.json` and `v5_frozen_ensemble.json`.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import pickle
import random
import sys
from pathlib import Path
from typing import Any

try:
    import numpy as np  # type: ignore
except ImportError:
    np = None  # type: ignore

try:
    from scipy.optimize import minimize as scipy_minimize  # type: ignore
    from scipy.special import log_softmax as scipy_log_softmax  # type: ignore
except ImportError:
    scipy_minimize = None  # type: ignore
    scipy_log_softmax = None  # type: ignore

try:
    from sklearn.model_selection import StratifiedKFold  # type: ignore
except ImportError:
    StratifiedKFold = None  # type: ignore

SEED = 1234
VALID_RATIO = 0.9
CV_SEED = 42

DEFAULT_MIN_WEIGHT = 0.0
DEFAULT_MAX_WEIGHT = 0.85
DEFAULT_MIN_TEMP = 0.3
DEFAULT_MAX_TEMP = 3.0
DEFAULT_REG_LAMBDA = 1e-4
DEFAULT_CV_FOLDS = 5

MODEL_CATALOG = [
    {
        'key': 'eva02',
        'short_name': 'EVA-02-L',
        'is_vit': True,
        'v5_oof_cache': 'v5_eva02_oof_5fold_logits.pt',
        'v5_val_cache': 'v5_eva02_val_logits.pt',
        'v5_test_cache': 'v5_eva02_test_logits.pt',
        'v5_full_ckpt': 'v5_eva02_full50k.pt',
        'v5_val_ckpt': 'v5_eva02_best.pt',
        'val_eval_cache': 'eva02_large_336_val_eval.pt',
        'test_eval_cache': 'eva02_large_336_test_eval.pt',
        'val_test_eval_cache': 'valmodel_eva02_large_336_test_eval.pt',
    },
    {
        'key': 'dinov3',
        'short_name': 'DINOv3-L',
        'is_vit': True,
        'v5_oof_cache': 'v5_dinov3_oof_5fold_logits.pt',
        'v5_val_cache': 'v5_dinov3_val_logits.pt',
        'v5_test_cache': 'v5_dinov3_test_logits.pt',
        'v5_full_ckpt': 'v5_dinov3_full50k.pt',
        'v5_val_ckpt': 'v5_dinov3_best.pt',
        'val_eval_cache': 'dinov3_large_val_eval.pt',
        'test_eval_cache': 'dinov3_large_test_eval.pt',
        'val_test_eval_cache': 'valmodel_dinov3_large_test_eval.pt',
    },
    {
        'key': 'dinov2',
        'short_name': 'DINOv2-L',
        'is_vit': True,
        'v5_oof_cache': 'v5_dinov2_oof_5fold_logits.pt',
        'v5_val_cache': 'v5_dinov2_val_logits.pt',
        'v5_test_cache': 'v5_dinov2_test_logits.pt',
        'v5_full_ckpt': 'v5_dinov2_full50k.pt',
        'v5_val_ckpt': 'v5_dinov2_best.pt',
        'val_eval_cache': 'dinov2_large_336_val_eval.pt',
        'test_eval_cache': 'dinov2_large_336_test_eval.pt',
        'val_test_eval_cache': 'valmodel_dinov2_large_336_test_eval.pt',
    },
    {
        'key': 'siglip2',
        'short_name': 'SigLIP2-SO400M',
        'is_vit': True,
        'v5_oof_cache': 'v5_siglip2_oof_5fold_logits.pt',
        'v5_val_cache': 'v5_siglip2_val_logits.pt',
        'v5_test_cache': 'v5_siglip2_test_logits.pt',
        'v5_full_ckpt': 'v5_siglip2_full50k.pt',
        'v5_val_ckpt': 'v5_siglip2_best.pt',
        'val_eval_cache': 'siglip2_so400m_336_val_eval.pt',
        'test_eval_cache': 'siglip2_so400m_336_test_eval.pt',
        'val_test_eval_cache': 'valmodel_siglip2_so400m_336_test_eval.pt',
    },
    {
        'key': 'convnext',
        'short_name': 'ConvNeXt-L',
        'is_vit': False,
        'v5_oof_cache': 'v5_convnext_oof_5fold_logits.pt',
        'v5_val_cache': 'v5_convnext_val_logits.pt',
        'v5_test_cache': 'v5_convnext_test_logits.pt',
        'v5_full_ckpt': 'v5_convnext_full50k.pt',
        'v5_val_ckpt': 'v5_convnext_best.pt',
        'val_eval_cache': 'convnext_large_336_val_eval.pt',
        'test_eval_cache': 'convnext_large_336_test_eval.pt',
        'val_test_eval_cache': 'valmodel_convnext_large_336_test_eval.pt',
    },
]

_BY_KEY = {m['key']: m for m in MODEL_CATALOG}


# ==============================================================================
# Shared Helpers & NLL-Primary Scoring
# ==============================================================================

def _resolve_weight_bounds(m_count: int, min_weight: float, max_weight: float) -> tuple[float, float]:
    u = 1.0 / max(1, m_count)
    eff_min = max(0.0, min(float(min_weight), u))
    eff_max = min(1.0, max(float(max_weight), u))
    if eff_min > eff_max:
        eff_min = u
        eff_max = u
    return eff_min, eff_max


def _weight_l2_penalty(weights: list[float]) -> float:
    if not weights:
        return 0.0
    u = 1.0 / len(weights)
    return sum((float(w) - u) ** 2 for w in weights)


def _select_score_key(
    oof_nll: float,
    oof_errors: int,
    weights: list[float] | None = None,
    val_nll: float | None = None,
    val_errors: int | None = None,
) -> tuple[float, int, float, float, int]:
    """NLL-primary selection key (Section 2.6 & Section 5): OOF NLL -> OOF errors -> L2 reg."""
    return (
        round(float(oof_nll), 8),
        int(oof_errors),
        round(_weight_l2_penalty(weights or []), 8),
        round(float(val_nll if val_nll is not None else oof_nll), 8),
        int(val_errors if val_errors is not None else oof_errors),
    )


def _make_stratified_splits(targets: list[int], n_splits: int = DEFAULT_CV_FOLDS, seed: int = CV_SEED) -> list[tuple[list[int], list[int]]]:
    n = len(targets)
    if n < 2:
        return [([], list(range(n)))]
    if StratifiedKFold is not None and np is not None:
        counts: dict[int, int] = {}
        for y in targets:
            counts[int(y)] = counts.get(int(y), 0) + 1
        min_cls = min(counts.values()) if counts else 0
        eff_k = max(2, min(int(n_splits), min_cls)) if min_cls >= 2 else 0
        if eff_k >= 2:
            skf = StratifiedKFold(n_splits=eff_k, shuffle=True, random_state=seed)
            y_arr = np.asarray(targets, dtype=np.int64)
            return [(tr.tolist(), va.tolist()) for tr, va in skf.split(np.zeros(n), y_arr)]

    k = max(2, min(int(n_splits), n // 2)) if n >= 4 else 1
    if k < 2:
        return [(list(range(n)), list(range(n)))]
    by_cls: dict[int, list[int]] = {}
    for idx, y in enumerate(targets):
        by_cls.setdefault(int(y), []).append(idx)
    rng = random.Random(seed)
    folds: list[list[int]] = [[] for _ in range(k)]
    cursor = 0
    for cls in sorted(by_cls.keys()):
        idxs = list(by_cls[cls])
        rng.shuffle(idxs)
        for idx in idxs:
            folds[cursor % k].append(idx)
            cursor += 1
    splits: list[tuple[list[int], list[int]]] = []
    for f in folds:
        if not f:
            continue
        va = sorted(f)
        va_set = set(va)
        tr = [i for i in range(n) if i not in va_set]
        splits.append((tr, va))
    return splits


def _to_2d_float_lists(mat: Any) -> list[list[float]]:
    if hasattr(mat, 'detach'):
        mat = mat.detach().cpu().float().tolist()
    elif np is not None and isinstance(mat, np.ndarray):
        mat = mat.astype(np.float64).tolist()
    return [[float(v) for v in row] for row in mat]


def _to_int_list(y: Any) -> list[int]:
    if hasattr(y, 'detach'):
        return [int(v) for v in y.detach().cpu().tolist()]
    if np is not None and isinstance(y, np.ndarray):
        return [int(v) for v in y.tolist()]
    return [int(v) for v in y]


# ==============================================================================
# Pure-Python Logit & Probability Math (Exact Reference / Fallback)
# ==============================================================================

def _log_softmax_row_py(row: list[float]) -> list[float]:
    m = max(row)
    exps = [math.exp(v - m) for v in row]
    lse = m + math.log(sum(exps))
    return [v - lse for v in row]


def _log_softmax_mat_py(logits: list[list[float]], temp: float = 1.0) -> list[list[float]]:
    inv_t = 1.0 / max(1e-8, float(temp))
    out: list[list[float]] = []
    for row in logits:
        scaled = [v * inv_t for v in row]
        out.append(_log_softmax_row_py(scaled))
    return out


def _eval_logprobs_metrics_py(log_probs: list[list[float]], targets: list[int]) -> tuple[float, float, int, list[int]]:
    n = len(targets)
    nll_sum = 0.0
    correct = 0
    preds: list[int] = []
    for row, y in zip(log_probs, targets):
        nll_sum -= row[y]
        best_c = max(range(len(row)), key=lambda c: row[c])
        preds.append(best_c)
        if best_c == y:
            correct += 1
    return nll_sum / max(1, n), correct / max(1, n), n - correct, preds


def _combine_logprobs_py(
    lp_list: list[list[list[float]]],
    weights: list[float],
    fusion: str = 'log_prob',
) -> list[list[float]]:
    m_count = len(lp_list)
    n_samples = len(lp_list[0])
    n_classes = len(lp_list[0][0])
    w_sum = sum(weights) or 1.0
    wn = [w / w_sum for w in weights]
    out: list[list[float]] = []

    if fusion == 'prob':
        for i in range(n_samples):
            probs = [0.0] * n_classes
            for m in range(m_count):
                wm = wn[m]
                if wm == 0.0:
                    continue
                row = lp_list[m][i]
                for c in range(n_classes):
                    probs[c] += wm * math.exp(row[c])
            out.append([math.log(max(min(p, 1.0), 1e-12)) for p in probs])
        return out

    # Default: log_prob (PoE)
    for i in range(n_samples):
        comb = [0.0] * n_classes
        for m in range(m_count):
            wm = wn[m]
            if wm == 0.0:
                continue
            row = lp_list[m][i]
            for c in range(n_classes):
                comb[c] += wm * row[c]
        out.append(_log_softmax_row_py(comb))
    return out


def _fit_temperature_py(
    logits: list[list[float]],
    targets: list[int],
    bounds: tuple[float, float] = (DEFAULT_MIN_TEMP, DEFAULT_MAX_TEMP),
) -> float:
    lo = min(float(bounds[0]), float(bounds[1]))
    hi = max(float(bounds[0]), float(bounds[1]))

    def _nll(t_val: float) -> float:
        inv_t = 1.0 / max(1e-8, t_val)
        s = 0.0
        for row, y in zip(logits, targets):
            scaled = [v * inv_t for v in row]
            m = max(scaled)
            lse = m + math.log(sum(math.exp(v - m) for v in scaled))
            s -= (scaled[y] - lse)
        return s / max(1, len(targets))

    n_grid = 40
    step = (hi - lo) / n_grid if hi > lo else 0.0
    cands = [lo + i * step for i in range(n_grid + 1)]
    if lo <= 1.0 <= hi:
        cands.append(1.0)
    best_t = min(cands, key=_nll)

    # Golden-section refinement in local bracket around coarse optimum
    a = max(lo, best_t - max(2.0 * step, 0.15))
    b = min(hi, best_t + max(2.0 * step, 0.15))
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc, fd = _nll(c), _nll(d)
    for _ in range(36):
        if abs(b - a) < 1e-6:
            break
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = _nll(c)
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = _nll(d)
    cand_final = [a, b, 0.5 * (a + b), lo, hi, best_t]
    return float(min(cand_final, key=_nll))


def _fit_weights_constrained_py(
    lp_list: list[list[list[float]]],
    targets: list[int],
    fusion: str,
    eff_min: float,
    eff_max: float,
    reg_lambda: float,
) -> list[float]:
    m_count = len(lp_list)
    if m_count <= 1 or eff_max <= eff_min + 1e-9:
        return [1.0 / max(1, m_count)] * m_count

    w = [1.0 / m_count] * m_count

    def _obj(cand_w: list[float]) -> float:
        comb_lp = _combine_logprobs_py(lp_list, cand_w, fusion=fusion)
        nll, _, _, _ = _eval_logprobs_metrics_py(comb_lp, targets)
        return nll + reg_lambda * _weight_l2_penalty(cand_w)

    best_obj = _obj(w)
    for step in (0.25, 0.10, 0.05, 0.02, 0.01, 0.002):
        improved = True
        while improved:
            improved = False
            for i in range(m_count):
                for j in range(m_count):
                    if i == j:
                        continue
                    max_delta = min(eff_max - w[i], w[j] - eff_min)
                    if max_delta <= 1e-9:
                        continue
                    deltas = [min(step, max_delta)]
                    if max_delta > step + 1e-9:
                        deltas.append(max_delta)
                    for delta in deltas:
                        cand_w = list(w)
                        cand_w[i] = min(eff_max, cand_w[i] + delta)
                        cand_w[j] = max(eff_min, cand_w[j] - delta)
                        s = sum(cand_w)
                        if s <= 0:
                            continue
                        cand_w = [cw / s for cw in cand_w]
                        if any(cw < eff_min - 1e-7 or cw > eff_max + 1e-7 for cw in cand_w):
                            continue
                        cand_obj = _obj(cand_w)
                        if cand_obj < best_obj - 1e-9:
                            w = cand_w
                            best_obj = cand_obj
                            improved = True
                            break
    return w


# ==============================================================================
# Spec Section 4.6 Core Functions (NumPy/SciPy Fast Path + Pure-Python Fallback)
# ==============================================================================

def fit_temperature(
    logits: Any,
    y: Any,
    bounds: tuple[float, float] = (DEFAULT_MIN_TEMP, DEFAULT_MAX_TEMP),
) -> float:
    """
    Fit scalar temperature T in `bounds` minimizing NLL on raw logits.
    Implements Spec Section 4.6 `fit_temperature`.
    """
    if np is not None and scipy_minimize is not None and scipy_log_softmax is not None:
        logits_np = (
            logits.detach().cpu().float().numpy()
            if hasattr(logits, 'detach')
            else np.asarray(logits, dtype=np.float64)
        )
        y_np = (
            y.detach().cpu().numpy().astype(np.int64)
            if hasattr(y, 'detach')
            else np.asarray(y, dtype=np.int64)
        )
        row_idx = np.arange(len(y_np))

        def nll(t):
            lp = scipy_log_softmax(logits_np / t[0], axis=-1)
            return -float(np.mean(lp[row_idx, y_np]))

        lo, hi = min(float(bounds[0]), float(bounds[1])), max(float(bounds[0]), float(bounds[1]))
        x0 = min(max(1.0, lo), hi)
        res = scipy_minimize(nll, x0=[x0], bounds=[(lo, hi)], method='L-BFGS-B')
        return float(np.clip(res.x[0], lo, hi))

    return _fit_temperature_py(_to_2d_float_lists(logits), _to_int_list(y), bounds=bounds)


def evaluate_ensemble_nested_cv(
    model_logits: dict[str, Any],
    y: Any,
    fusion: str = 'log_prob',
    n_splits: int = DEFAULT_CV_FOLDS,
    seed: int = CV_SEED,
    temp_bounds: tuple[float, float] = (DEFAULT_MIN_TEMP, DEFAULT_MAX_TEMP),
    weight_bounds: tuple[float, float] = (DEFAULT_MIN_WEIGHT, DEFAULT_MAX_WEIGHT),
    reg_lambda: float = DEFAULT_REG_LAMBDA,
    return_oof_preds: bool = False,
) -> dict[str, Any]:
    """
    2-stage Nested Stratified K-Fold CV (Spec Section 4.6):
    1) Inside each fold train split, fit per-model temperature T_m in temp_bounds.
    2) Optimize convex weights w_m in weight_bounds (L2 reg toward uniform) minimizing NLL.
    3) Score strictly out-of-fold predictions on validation fold.
    """
    if fusion not in ('log_prob', 'prob'):
        raise ValueError(f'Unsupported fusion={fusion!r}; expected "log_prob" or "prob"')
    names = list(model_logits.keys())
    m_count = len(names)
    if m_count == 0:
        raise ValueError('model_logits must contain at least one model')

    y_list = _to_int_list(y)
    n_samples = len(y_list)
    splits = _make_stratified_splits(y_list, n_splits=n_splits, seed=seed)
    eff_min, eff_max = _resolve_weight_bounds(m_count, weight_bounds[0], weight_bounds[1])

    use_scipy = (np is not None and scipy_minimize is not None and scipy_log_softmax is not None)
    if use_scipy:
        y_np = np.asarray(y_list, dtype=np.int64)
        logits_np = {
            n: (
                model_logits[n].detach().cpu().float().numpy().astype(np.float64)
                if hasattr(model_logits[n], 'detach')
                else np.asarray(model_logits[n], dtype=np.float64)
            )
            for n in names
        }
        n_classes = int(logits_np[names[0]].shape[1])
        oof_ens_lp = np.zeros((n_samples, n_classes), dtype=np.float64)
        fold_weights: list[list[float]] = []
        fold_temps: list[list[float]] = []

        for tr_idx_list, va_idx_list in splits:
            tr_idx = np.asarray(tr_idx_list, dtype=np.int64)
            va_idx = np.asarray(va_idx_list, dtype=np.int64)
            y_tr = y_np[tr_idx]
            tr_rows = np.arange(len(tr_idx))

            temps = [fit_temperature(logits_np[n][tr_idx], y_tr, bounds=temp_bounds) for n in names]
            tr_lps = [scipy_log_softmax(logits_np[n][tr_idx] / t, axis=-1) for n, t in zip(names, temps)]
            va_lps = [scipy_log_softmax(logits_np[n][va_idx] / t, axis=-1) for n, t in zip(names, temps)]
            tr_probs = [np.exp(lp) for lp in tr_lps] if fusion == 'prob' else None

            if m_count == 1:
                w_opt = np.array([1.0], dtype=np.float64)
            else:
                def obj(w):
                    w_norm = w / np.sum(w)
                    if fusion == 'log_prob':
                        comb = sum(wi * lp for wi, lp in zip(w_norm, tr_lps))
                        comb_lp = scipy_log_softmax(comb, axis=-1)
                    else:
                        assert tr_probs is not None
                        comb_p = sum(wi * p for wi, p in zip(w_norm, tr_probs))
                        comb_lp = np.log(np.clip(comb_p, 1e-12, 1.0))
                    nll = -float(np.mean(comb_lp[tr_rows, y_tr]))
                    reg = float(reg_lambda) * float(np.sum((w_norm - 1.0 / m_count) ** 2))
                    return nll + reg

                res = scipy_minimize(
                    obj,
                    x0=np.ones(m_count, dtype=np.float64) / m_count,
                    bounds=[(eff_min, eff_max)] * m_count,
                    constraints={'type': 'eq', 'fun': lambda w: float(np.sum(w)) - 1.0},
                    method='SLSQP',
                    options={'maxiter': 200, 'ftol': 1e-9},
                )
                w_opt = np.clip(np.asarray(res.x, dtype=np.float64), eff_min, eff_max)
                w_sum = float(np.sum(w_opt))
                if not np.isfinite(w_sum) or w_sum <= 0:
                    w_opt = np.ones(m_count, dtype=np.float64) / m_count
                else:
                    w_opt = w_opt / w_sum

            fold_weights.append([float(v) for v in w_opt.tolist()])
            fold_temps.append([float(t) for t in temps])

            if fusion == 'log_prob':
                comb_va = sum(wi * lp for wi, lp in zip(w_opt, va_lps))
                oof_ens_lp[va_idx] = scipy_log_softmax(comb_va, axis=-1)
            else:
                comb_va_p = sum(wi * np.exp(lp) for wi, lp in zip(w_opt, va_lps))
                oof_ens_lp[va_idx] = np.log(np.clip(comb_va_p, 1e-12, 1.0))

        preds_np = oof_ens_lp.argmax(axis=-1)
        oof_nll = float(-np.mean(oof_ens_lp[np.arange(n_samples), y_np]))
        oof_acc = float(np.mean(preds_np == y_np))
        oof_err = int(np.sum(preds_np != y_np))
        mean_w = np.mean(np.asarray(fold_weights, dtype=np.float64), axis=0)
        mean_w = mean_w / np.sum(mean_w)
        mean_t = np.mean(np.asarray(fold_temps, dtype=np.float64), axis=0)
        out: dict[str, Any] = {
            'fusion': fusion,
            'nll': oof_nll,
            'acc': oof_acc,
            'errors': oof_err,
            'total': n_samples,
            'n_folds': len(splits),
            'mean_weights': {n: round(float(w), 6) for n, w in zip(names, mean_w.tolist())},
            'mean_temps': {n: round(float(t), 4) for n, t in zip(names, mean_t.tolist())},
            'fold_weights': [[round(v, 6) for v in fw] for fw in fold_weights],
            'fold_temps': [[round(v, 4) for v in ft] for ft in fold_temps],
        }
        if return_oof_preds:
            out['oof_preds'] = [int(v) for v in preds_np.tolist()]
        return out

    # Pure-Python fallback
    logits_py = {n: _to_2d_float_lists(model_logits[n]) for n in names}
    n_classes = len(logits_py[names[0]][0])
    oof_ens_lp_py: list[list[float]] = [[0.0] * n_classes for _ in range(n_samples)]
    fold_weights = []
    fold_temps = []

    for tr_idx, va_idx in splits:
        y_tr = [y_list[i] for i in tr_idx]
        temps = [_fit_temperature_py([logits_py[n][i] for i in tr_idx], y_tr, bounds=temp_bounds) for n in names]
        tr_lps = [_log_softmax_mat_py([logits_py[n][i] for i in tr_idx], temp=t) for n, t in zip(names, temps)]
        va_lps = [_log_softmax_mat_py([logits_py[n][i] for i in va_idx], temp=t) for n, t in zip(names, temps)]

        w_opt = _fit_weights_constrained_py(tr_lps, y_tr, fusion=fusion, eff_min=eff_min, eff_max=eff_max, reg_lambda=reg_lambda)
        fold_weights.append([float(v) for v in w_opt])
        fold_temps.append([float(t) for t in temps])

        comb_va = _combine_logprobs_py(va_lps, w_opt, fusion=fusion)
        for pos, row in zip(va_idx, comb_va):
            oof_ens_lp_py[pos] = row

    oof_nll, oof_acc, oof_err, oof_preds = _eval_logprobs_metrics_py(oof_ens_lp_py, y_list)
    mean_w = [sum(fw[m] for fw in fold_weights) / len(fold_weights) for m in range(m_count)]
    w_s = sum(mean_w) or 1.0
    mean_w = [w / w_s for w in mean_w]
    mean_t = [sum(ft[m] for ft in fold_temps) / len(fold_temps) for m in range(m_count)]

    out = {
        'fusion': fusion,
        'nll': float(oof_nll),
        'acc': float(oof_acc),
        'errors': int(oof_err),
        'total': n_samples,
        'n_folds': len(splits),
        'mean_weights': {n: round(float(w), 6) for n, w in zip(names, mean_w)},
        'mean_temps': {n: round(float(t), 4) for n, t in zip(names, mean_t)},
        'fold_weights': [[round(v, 6) for v in fw] for fw in fold_weights],
        'fold_temps': [[round(v, 4) for v in ft] for ft in fold_temps],
    }
    if return_oof_preds:
        out['oof_preds'] = oof_preds
    return out


def evaluate_single_model_nested_cv(
    logits: Any,
    y: Any,
    n_splits: int = DEFAULT_CV_FOLDS,
    seed: int = CV_SEED,
    temp_bounds: tuple[float, float] = (DEFAULT_MIN_TEMP, DEFAULT_MAX_TEMP),
    return_oof_preds: bool = False,
) -> dict[str, Any]:
    """Evaluate a single model both uncalibrated (T=1) and Nested-CV temperature-calibrated."""
    y_list = _to_int_list(y)
    n_samples = len(y_list)

    if np is not None and scipy_log_softmax is not None:
        logits_np = (
            logits.detach().cpu().float().numpy().astype(np.float64)
            if hasattr(logits, 'detach')
            else np.asarray(logits, dtype=np.float64)
        )
        y_np = np.asarray(y_list, dtype=np.int64)
        raw_lp = scipy_log_softmax(logits_np, axis=-1)
        raw_preds = raw_lp.argmax(axis=-1)
        raw_nll = float(-np.mean(raw_lp[np.arange(n_samples), y_np]))
        raw_acc = float(np.mean(raw_preds == y_np))
        raw_err = int(np.sum(raw_preds != y_np))
    else:
        logits_py = _to_2d_float_lists(logits)
        raw_lp_py = _log_softmax_mat_py(logits_py, temp=1.0)
        raw_nll, raw_acc, raw_err, raw_preds_list = _eval_logprobs_metrics_py(raw_lp_py, y_list)
        raw_preds = raw_preds_list

    cal = evaluate_ensemble_nested_cv(
        {'single': logits},
        y_list,
        fusion='log_prob',
        n_splits=n_splits,
        seed=seed,
        temp_bounds=temp_bounds,
        weight_bounds=(1.0, 1.0),
        reg_lambda=0.0,
        return_oof_preds=return_oof_preds,
    )
    out = {
        'raw_nll': float(raw_nll),
        'raw_acc': float(raw_acc),
        'raw_errors': int(raw_err),
        'cal_nll': float(cal['nll']),
        'cal_acc': float(cal['acc']),
        'cal_errors': int(cal['errors']),
        'total': n_samples,
        'mean_temp': float(cal['mean_temps']['single']),
    }
    if return_oof_preds:
        out['oof_preds'] = cal['oof_preds']
        out['raw_preds'] = [int(v) for v in (raw_preds.tolist() if hasattr(raw_preds, 'tolist') else raw_preds)]
    return out


# ==============================================================================
# Diversity & Statistical Significance Diagnostics (Stage 2 / Stage 4 Gates)
# ==============================================================================

def compute_error_jaccard(preds_a: Any, preds_b: Any, y: Any) -> dict[str, Any]:
    """Compute Jaccard similarity between error sets of two models."""
    pa = _to_int_list(preds_a)
    pb = _to_int_list(preds_b)
    yt = _to_int_list(y)
    if not (len(pa) == len(pb) == len(yt)):
        raise ValueError('Mismatched lengths in compute_error_jaccard')
    err_a = {i for i, (p, t) in enumerate(zip(pa, yt)) if p != t}
    err_b = {i for i, (p, t) in enumerate(zip(pb, yt)) if p != t}
    inter = len(err_a & err_b)
    union = len(err_a | err_b)
    jaccard = float(inter / union) if union > 0 else 0.0
    return {
        'err_a': len(err_a),
        'err_b': len(err_b),
        'intersection': inter,
        'union': union,
        'jaccard': round(jaccard, 6),
    }


def compute_pairwise_error_jaccard(model_preds: dict[str, Any], y: Any) -> dict[str, dict[str, Any]]:
    names = list(model_preds.keys())
    out: dict[str, dict[str, Any]] = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            res = compute_error_jaccard(model_preds[a], model_preds[b], y)
            out.setdefault(a, {})[b] = res
            out.setdefault(b, {})[a] = {
                'err_a': res['err_b'],
                'err_b': res['err_a'],
                'intersection': res['intersection'],
                'union': res['union'],
                'jaccard': res['jaccard'],
            }
    return out


def compute_mcnemar_exact(preds_a: Any, preds_b: Any, y: Any) -> dict[str, Any]:
    """Exact two-sided binomial McNemar test between two classifiers."""
    pa = _to_int_list(preds_a)
    pb = _to_int_list(preds_b)
    yt = _to_int_list(y)
    if not (len(pa) == len(pb) == len(yt)):
        raise ValueError('Mismatched lengths in compute_mcnemar_exact')

    n01 = 0  # A correct, B wrong
    n10 = 0  # A wrong, B correct
    both_wrong = 0
    both_right = 0
    for a, b, t in zip(pa, pb, yt):
        ca = (a == t)
        cb = (b == t)
        if ca and cb:
            both_right += 1
        elif ca and not cb:
            n01 += 1
        elif not ca and cb:
            n10 += 1
        else:
            both_wrong += 1

    n_disc = n01 + n10
    if n_disc == 0:
        p_val = 1.0
    else:
        k_min = min(n01, n10)
        # Exact binomial tail: 2 * sum_{k=0..k_min} C(n_disc, k) * 0.5^n_disc
        tail = sum(math.comb(n_disc, k) for k in range(k_min + 1)) * (0.5 ** n_disc)
        p_val = min(1.0, 2.0 * tail)

    return {
        'both_correct': both_right,
        'both_wrong': both_wrong,
        'n01_a_right_b_wrong': n01,
        'n10_a_wrong_b_right': n10,
        'discordant_total': n_disc,
        'p_value': float(p_val),
    }


# ==============================================================================
# Backward-Compatible List API (NLL-Primary, Optional Test, Nested CV)
# ==============================================================================

def _probs_to_log_logits_py(probs_mat: list[list[float]]) -> list[list[float]]:
    return [[math.log(max(float(p), 1e-12)) for p in row] for row in probs_mat]


def optimize_weights_and_temps_from_lists(
    val_probs_list: list[list[list[float]]],
    val_targets: list[int],
    test_probs_list: list[list[list[float]]] | None,
    test_targets: list[int] | None,
    model_names: list[str],
    tta_label: str = '2-View HFlip TTA',
    min_weight: float = DEFAULT_MIN_WEIGHT,
    max_weight: float = DEFAULT_MAX_WEIGHT,
    min_temp: float = DEFAULT_MIN_TEMP,
    max_temp: float = DEFAULT_MAX_TEMP,
    cv_folds: int = DEFAULT_CV_FOLDS,
    reg_lambda: float = DEFAULT_REG_LAMBDA,
) -> dict[str, Any]:
    """
    Backward-compatible optimizer accepting probability (or log-prob) lists.
    Strictly uses NLL-primary Nested 5-Fold CV on Val/OOF and keeps Test sealed
    whenever test_probs_list is None.
    """
    m_count = len(val_probs_list)
    if m_count == 0 or len(model_names) != m_count:
        raise ValueError('Mismatched model counts in optimize_weights_and_temps_from_lists')
    if test_probs_list is not None and len(test_probs_list) != m_count:
        raise ValueError('Mismatched test_probs_list length')

    val_logits_dict = {n: _probs_to_log_logits_py(p) for n, p in zip(model_names, val_probs_list)}
    n_val = len(val_targets)
    n_test = len(test_targets) if test_targets is not None else 0
    eff_min, eff_max = _resolve_weight_bounds(m_count, min_weight, max_weight)

    results: dict[str, Any] = {}
    equal_w = {n: round(1.0 / m_count, 6) for n in model_names}
    ones_t = {n: 1.0 for n in model_names}

    for fusion, mode_key, mode_label in (('log_prob', 'poe', '対数確率融合'), ('prob', 'arith', '確率平均')):
        # Equal-weight uncalibrated baseline
        eq_lps = [_log_softmax_mat_py(val_logits_dict[n], 1.0) for n in model_names]
        eq_comb = _combine_logprobs_py(eq_lps, [1.0 / m_count] * m_count, fusion=fusion)
        eq_nll, eq_acc, eq_err, _ = _eval_logprobs_metrics_py(eq_comb, val_targets)
        eq_dict = {'nll': eq_nll, 'acc': eq_acc, 'errors': eq_err, 'total': n_val}
        eq_entry: dict[str, Any] = {
            'mode': mode_key,
            'fusion': fusion,
            'variant': 'equal',
            'reg_lambda': 0.0,
            'weights': dict(equal_w),
            'temperatures': dict(ones_t),
            'oof_val': dict(eq_dict),
            'val': eq_dict,
            'test': None,
        }
        if test_probs_list is not None and test_targets is not None:
            t_lps = [_log_softmax_mat_py(_probs_to_log_logits_py(p), 1.0) for p in test_probs_list]
            t_comb = _combine_logprobs_py(t_lps, [1.0 / m_count] * m_count, fusion=fusion)
            t_nll, t_acc, t_err, _ = _eval_logprobs_metrics_py(t_comb, test_targets)
            eq_entry['test'] = {'nll': t_nll, 'acc': t_acc, 'errors': t_err, 'total': n_test}
        results[f'{tta_label} | {mode_label} (Equal)'] = eq_entry

        # 2-stage Nested CV (Calibrated + L2 Regularized)
        nested = evaluate_ensemble_nested_cv(
            val_logits_dict,
            val_targets,
            fusion=fusion,
            n_splits=cv_folds,
            seed=CV_SEED,
            temp_bounds=(min_temp, max_temp),
            weight_bounds=(eff_min, eff_max),
            reg_lambda=reg_lambda,
        )
        # Full-Val fitted parameters for inference export
        full_temps = {
            n: round(fit_temperature(val_logits_dict[n], val_targets, bounds=(min_temp, max_temp)), 4)
            for n in model_names
        }
        cal_val_lps = [_log_softmax_mat_py(val_logits_dict[n], full_temps[n]) for n in model_names]
        full_w_list = _fit_weights_constrained_py(
            cal_val_lps, val_targets, fusion=fusion, eff_min=eff_min, eff_max=eff_max, reg_lambda=reg_lambda
        )
        full_val_comb = _combine_logprobs_py(cal_val_lps, full_w_list, fusion=fusion)
        full_val_nll, full_val_acc, full_val_err, _ = _eval_logprobs_metrics_py(full_val_comb, val_targets)

        mean_weights = nested['mean_weights']
        mean_temps = nested['mean_temps']
        cal_entry: dict[str, Any] = {
            'mode': mode_key,
            'fusion': fusion,
            'variant': 'nested_cv_cal_reg',
            'reg_lambda': float(reg_lambda),
            'weights': mean_weights,
            'full_fit_weights': {n: round(w, 6) for n, w in zip(model_names, full_w_list)},
            'temperatures': mean_temps,
            'full_fit_temperatures': full_temps,
            'oof_val': {'nll': nested['nll'], 'acc': nested['acc'], 'errors': nested['errors'], 'total': n_val},
            'val': {'nll': full_val_nll, 'acc': full_val_acc, 'errors': full_val_err, 'total': n_val},
            'test': None,
        }
        if test_probs_list is not None and test_targets is not None:
            t_cal_lps = [
                _log_softmax_mat_py(_probs_to_log_logits_py(p), mean_temps[n])
                for n, p in zip(model_names, test_probs_list)
            ]
            t_w = [mean_weights[n] for n in model_names]
            t_comb = _combine_logprobs_py(t_cal_lps, t_w, fusion=fusion)
            t_nll, t_acc, t_err, _ = _eval_logprobs_metrics_py(t_comb, test_targets)
            cal_entry['test'] = {'nll': t_nll, 'acc': t_acc, 'errors': t_err, 'total': n_test}

        results[f'{tta_label} | {mode_label} (Nested-CV Cal+Reg)'] = cal_entry

    best_method = min(
        results.keys(),
        key=lambda k: _select_score_key(
            results[k]['oof_val']['nll'],
            results[k]['oof_val']['errors'],
            list(results[k]['weights'].values()),
            results[k]['val']['nll'],
            results[k]['val']['errors'],
        ),
    )
    best_entry = results[best_method]
    best_val_payload = {
        'method': best_method,
        **best_entry['val'],
        'oof_acc': best_entry['oof_val']['acc'],
        'oof_nll': best_entry['oof_val']['nll'],
        'oof_errors': best_entry['oof_val']['errors'],
    }
    return {
        'tta_label': tta_label,
        'constraints': {
            'min_weight': round(float(min_weight), 4),
            'max_weight': round(float(max_weight), 4),
            'eff_min_weight': round(eff_min, 4),
            'eff_max_weight': round(eff_max, 4),
            'min_temp': round(float(min_temp), 3),
            'max_temp': round(float(max_temp), 3),
            'reg_lambda': float(reg_lambda),
            'cv_folds': int(cv_folds),
            'cv_seed': CV_SEED,
        },
        'temperatures': dict(best_entry['temperatures']),
        'methods': results,
        'best_val_method': best_method,
        'weights': dict(best_entry['weights']),
        'best_oof_val_result': {'method': best_method, **best_entry['oof_val']},
        'best_val_result': best_val_payload,
        'best_test_result': {'method': best_method, **best_entry['test']} if best_entry['test'] is not None else None,
    }


# ==============================================================================
# Cache Loading, Logit Extraction, Alignment & Freezing
# ==============================================================================

def _find_cifar10_batches_dir(data_dir: str = '') -> str | None:
    candidates = [
        data_dir,
        '/content/data',
        '/content/persistent/data',
        '/content/persistent/.data',
        '/content/persistent',
        '.data',
    ]
    for root in candidates:
        if not root:
            continue
        bdir = os.path.join(root, 'cifar-10-batches-py')
        if os.path.isfile(os.path.join(bdir, 'data_batch_1')) and os.path.isfile(os.path.join(bdir, 'test_batch')):
            return bdir
    return None


def _load_cifar10_train_targets_and_val_idx(batches_dir: str) -> tuple[list[int], list[int]]:
    import torch

    train_targets: list[int] = []
    for idx in range(1, 6):
        with open(os.path.join(batches_dir, f'data_batch_{idx}'), 'rb') as f:
            entry = pickle.load(f, encoding='latin1')
            train_targets.extend(entry['labels'])

    n_all = len(train_targets)
    n_train = int(n_all * VALID_RATIO)
    gen = torch.Generator().manual_seed(SEED)
    perm = torch.randperm(n_all, generator=gen)
    valid_idx = [int(i) for i in perm[n_train:].tolist()]
    return [int(v) for v in train_targets], valid_idx


def _load_cifar10_test_targets(batches_dir: str) -> list[int]:
    with open(os.path.join(batches_dir, 'test_batch'), 'rb') as f:
        test_entry = pickle.load(f, encoding='latin1')
        return [int(v) for v in test_entry['labels']]


def extract_logits_from_cache(obj: dict[str, Any], view: str = '2v'):
    """
    Extract raw float32 logits from either v5 raw-logit caches or legacy v4 prob caches.
    Supported views: '1v' (orig), '2v' (orig+hflip mean), '8v' (legacy multi-scale).
    """
    import torch

    views_dict = obj.get('views') if isinstance(obj.get('views'), dict) else {}

    def _to_np_or_t(val):
        if np is not None:
            return val.detach().cpu().float().numpy().astype(np.float64) if torch.is_tensor(val) else np.asarray(val, dtype=np.float64)
        return val.detach().cpu().float().tolist() if torch.is_tensor(val) else val

    if view == '1v':
        for k in ('logits_1v', 'logits_orig'):
            if k in obj and obj[k] is not None:
                return _to_np_or_t(obj[k])
        if 'orig' in views_dict:
            return _to_np_or_t(views_dict['orig'])
    elif view == '2v':
        if 'logits_2v' in obj and obj['logits_2v'] is not None:
            return _to_np_or_t(obj['logits_2v'])
        if 'logits_orig' in obj and 'logits_hflip' in obj:
            return _to_np_or_t(0.5 * (obj['logits_orig'].float() + obj['logits_hflip'].float()))
        if 'orig' in views_dict and 'hflip' in views_dict:
            return _to_np_or_t(0.5 * (views_dict['orig'].float() + views_dict['hflip'].float()))
        if 'tta2_probs' in obj and obj['tta2_probs'] is not None:
            return _to_np_or_t(obj['tta2_probs'].float().clamp(min=1e-12).log())
    elif view == '8v':
        if 'logits_8v' in obj and obj['logits_8v'] is not None:
            return _to_np_or_t(obj['logits_8v'])
        if 'tta_probs' in obj and obj['tta_probs'] is not None:
            return _to_np_or_t(obj['tta_probs'].float().clamp(min=1e-12).log())

    return None


def _torch_load(path: Path) -> Any:
    import torch

    try:
        return torch.load(path, map_location='cpu', weights_only=False)
    except TypeError:
        return torch.load(path, map_location='cpu')


def _prune_and_renormalize_weights(weights: dict[str, float], threshold: float = 1e-4) -> dict[str, float]:
    kept = {k: (float(v) if float(v) >= threshold else 0.0) for k, v in weights.items()}
    tot = sum(kept.values())
    if tot <= 0:
        n = max(1, len(kept))
        return {k: round(1.0 / n, 6) for k in kept}
    return {k: round(v / tot, 6) for k, v in kept.items()}


def _optimize_logit_bundle(
    model_logits_by_view: dict[str, dict[str, Any]],
    model_meta: dict[str, dict[str, Any]],
    y: list[int],
    bundle_name: str,
    min_weight: float,
    max_weight: float,
    min_temp: float,
    max_temp: float,
    reg_lambda: float,
    cv_folds: int,
) -> dict[str, Any]:
    """
    Evaluate single-model calibrated Nested CV, candidate TTA schemes
    (all_2v, vit_2v_cnn_1v, all_1v), and both fusion modes (log_prob, prob).
    """
    model_names = list(model_meta.keys())
    single_models: dict[str, Any] = {}
    single_preds: dict[str, dict[str, Any]] = {}

    for mname in model_names:
        views_avail = model_logits_by_view[mname]
        single_models[mname] = {}
        single_preds[mname] = {}
        for vk, v_logits in views_avail.items():
            sm = evaluate_single_model_nested_cv(
                v_logits,
                y,
                n_splits=cv_folds,
                seed=CV_SEED,
                temp_bounds=(min_temp, max_temp),
                return_oof_preds=True,
            )
            oof_p = sm.pop('oof_preds')
            sm.pop('raw_preds', None)
            single_models[mname][vk] = sm
            single_preds[mname][vk] = oof_p

    # Determine ConvNeXt preferred view (1v vs 2v by calibrated NLL)
    conv_pref_view = None
    if 'ConvNeXt-L' in single_models:
        c_views = single_models['ConvNeXt-L']
        if '1v' in c_views and '2v' in c_views:
            conv_pref_view = '1v' if c_views['1v']['cal_nll'] <= c_views['2v']['cal_nll'] else '2v'
        elif '1v' in c_views:
            conv_pref_view = '1v'
        elif '2v' in c_views:
            conv_pref_view = '2v'

    # Build TTA view schemes to compare leak-free
    schemes: dict[str, dict[str, str]] = {}
    if all('2v' in model_logits_by_view[m] for m in model_names):
        schemes['2-View HFlip TTA'] = {m: '2v' for m in model_names}
    if any(not model_meta[m].get('is_vit', True) for m in model_names):
        mixed_map: dict[str, str] = {}
        ok_mixed = True
        for m in model_names:
            if model_meta[m].get('is_vit', True):
                if '2v' in model_logits_by_view[m]:
                    mixed_map[m] = '2v'
                elif '1v' in model_logits_by_view[m]:
                    mixed_map[m] = '1v'
                else:
                    ok_mixed = False
            else:
                if '1v' in model_logits_by_view[m]:
                    mixed_map[m] = '1v'
                elif '2v' in model_logits_by_view[m]:
                    mixed_map[m] = '2v'
                else:
                    ok_mixed = False
        if ok_mixed and mixed_map not in schemes.values():
            schemes['ViT 2-View + CNN 1-View'] = mixed_map
    if all('1v' in model_logits_by_view[m] for m in model_names):
        s_1v = {m: '1v' for m in model_names}
        if s_1v not in schemes.values():
            schemes['1-View Single'] = s_1v
    if all('8v' in model_logits_by_view[m] for m in model_names):
        schemes['8-View Multi-Scale TTA'] = {m: '8v' for m in model_names}
    if not schemes:
        # Fallback: pick each model's first available view
        schemes['Available Views'] = {m: next(iter(model_logits_by_view[m].keys())) for m in model_names}

    methods: dict[str, Any] = {}
    best_preds_map: dict[str, list[int]] = {}
    for tta_label, view_map in schemes.items():
        logits_input = {m: model_logits_by_view[m][view_map[m]] for m in model_names}

        # Equal-weight baseline (Calibrated & Uncalibrated)
        for fusion, mode_key, mode_label in (('log_prob', 'poe', '対数確率融合'), ('prob', 'arith', '確率平均')):
            eq_res = evaluate_ensemble_nested_cv(
                logits_input,
                y,
                fusion=fusion,
                n_splits=cv_folds,
                seed=CV_SEED,
                temp_bounds=(1.0, 1.0),
                weight_bounds=(1.0 / max(1, len(model_names)), 1.0 / max(1, len(model_names))),
                reg_lambda=0.0,
                return_oof_preds=False,
            )
            methods[f'{tta_label} | {mode_label} (Equal T=1)'] = {
                'tta_label': tta_label,
                'view_map': dict(view_map),
                'mode': mode_key,
                'fusion': fusion,
                'variant': 'equal',
                'reg_lambda': 0.0,
                'weights': eq_res['mean_weights'],
                'temperatures': eq_res['mean_temps'],
                'oof_val': {'nll': eq_res['nll'], 'acc': eq_res['acc'], 'errors': eq_res['errors'], 'total': eq_res['total']},
                'val': {'nll': eq_res['nll'], 'acc': eq_res['acc'], 'errors': eq_res['errors'], 'total': eq_res['total']},
                'test': None,
            }

            opt_res = evaluate_ensemble_nested_cv(
                logits_input,
                y,
                fusion=fusion,
                n_splits=cv_folds,
                seed=CV_SEED,
                temp_bounds=(min_temp, max_temp),
                weight_bounds=(min_weight, max_weight),
                reg_lambda=reg_lambda,
                return_oof_preds=True,
            )
            opt_preds = opt_res.pop('oof_preds')
            # Fit full-split parameters for downstream Stage 5 inference
            full_temps = {
                m: round(fit_temperature(logits_input[m], y, bounds=(min_temp, max_temp)), 4)
                for m in model_names
            }
            pruned_weights = _prune_and_renormalize_weights(opt_res['mean_weights'], threshold=1e-4)
            m_key = f'{tta_label} | {mode_label} (Nested-CV Cal+Reg)'
            best_preds_map[m_key] = opt_preds
            methods[m_key] = {
                'tta_label': tta_label,
                'view_map': dict(view_map),
                'mode': mode_key,
                'fusion': fusion,
                'variant': 'nested_cv_cal_reg',
                'reg_lambda': float(reg_lambda),
                'weights': pruned_weights,
                'raw_mean_weights': opt_res['mean_weights'],
                'temperatures': opt_res['mean_temps'],
                'full_fit_temperatures': full_temps,
                'oof_val': {'nll': opt_res['nll'], 'acc': opt_res['acc'], 'errors': opt_res['errors'], 'total': opt_res['total']},
                'val': {'nll': opt_res['nll'], 'acc': opt_res['acc'], 'errors': opt_res['errors'], 'total': opt_res['total']},
                'test': None,
            }

    best_method = min(
        methods.keys(),
        key=lambda k: _select_score_key(
            methods[k]['oof_val']['nll'],
            methods[k]['oof_val']['errors'],
            list(methods[k]['weights'].values()),
        ),
    )
    best_entry = methods[best_method]

    # Compare against best single calibrated model (e.g., EVA-02-L)
    best_single_name = None
    best_single_view = None
    best_single_res = None
    for mname, vmap in single_models.items():
        for vk, sres in vmap.items():
            if best_single_res is None or (sres['cal_nll'], sres['cal_errors']) < (best_single_res['cal_nll'], best_single_res['cal_errors']):
                best_single_name = mname
                best_single_view = vk
                best_single_res = sres

    best_view_preds = {
        m: single_preds[m][best_entry['view_map'][m]]
        for m in model_names
        if best_entry['view_map'][m] in single_preds[m]
    }
    jaccard_matrix = compute_pairwise_error_jaccard(best_view_preds, y) if len(best_view_preds) >= 2 else {}

    mcnemar_vs_best_single = None
    if best_method in best_preds_map and best_single_name and best_single_view:
        mcnemar_vs_best_single = compute_mcnemar_exact(
            best_preds_map[best_method],
            single_preds[best_single_name][best_single_view],
            y,
        )

    gate_passed = False
    delta_nll = None
    if best_single_res is not None:
        delta_nll = round(float(best_entry['oof_val']['nll']) - float(best_single_res['cal_nll']), 6)
        gate_passed = (delta_nll < 0.0)

    return {
        'bundle_name': bundle_name,
        'n_samples': len(y),
        'models': model_names,
        'single_models': single_models,
        'convnext_preferred_view': conv_pref_view,
        'methods': methods,
        'best_val_method': best_method,
        'best_tta': best_entry['tta_label'],
        'fusion': best_entry['fusion'],
        'view_map': best_entry['view_map'],
        'weights': best_entry['weights'],
        'temperatures': best_entry['temperatures'],
        'best_oof_val_result': {'method': best_method, **best_entry['oof_val']},
        'best_val_result': {
            'method': best_method,
            **best_entry['val'],
            'oof_acc': best_entry['oof_val']['acc'],
            'oof_nll': best_entry['oof_val']['nll'],
            'oof_errors': best_entry['oof_val']['errors'],
        },
        'best_test_result': None,
        'best_single_calibrated': {
            'model': best_single_name,
            'view': best_single_view,
            **(best_single_res or {}),
        } if best_single_res else None,
        'delta_nll_vs_best_single': delta_nll,
        'gate_passed': gate_passed,
        'pairwise_error_jaccard': jaccard_matrix,
        'mcnemar_vs_best_single': mcnemar_vs_best_single,
    }


def _build_frozen_ensemble_config(
    ckpt_dir: Path,
    selected_bundle: dict[str, Any],
    discovered_meta: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    weights = selected_bundle['weights']
    temps = selected_bundle['temperatures']
    view_map = selected_bundle['view_map']

    frozen_models: list[dict[str, Any]] = []
    for short_name, meta in discovered_meta.items():
        w = float(weights.get(short_name, 0.0))
        t = float(temps.get(short_name, 1.0))
        tta_v = view_map.get(short_name, '2v')
        key = meta['key']

        # Determine which checkpoint(s) Stage 5 should load
        mode = meta['mode']  # '5fold' | 'full50k' | 'val45k' | 'legacy'
        checkpoints: list[str] = []
        if mode == '5fold':
            checkpoints = [str(ckpt_dir / f'v5_{key}_fold{f}_best.pt') for f in range(5)]
        elif mode == 'full50k':
            checkpoints = [str(ckpt_dir / f'v5_{key}_full50k.pt')]
        elif mode == 'val45k':
            cand_ckpt = ckpt_dir / f'v5_{key}_best.pt'
            if not cand_ckpt.is_file() and (ckpt_dir / f'v5_{key}_val_best.pt').is_file():
                cand_ckpt = ckpt_dir / f'v5_{key}_val_best.pt'
            checkpoints = [str(cand_ckpt)]
        elif meta.get('ckpt_path'):
            checkpoints = [str(meta['ckpt_path'])]

        frozen_models.append({
            'key': key,
            'short_name': short_name,
            'mode': mode,
            'checkpoints': checkpoints,
            'eval_image_size': int(meta.get('eval_image_size', 224)),
            'eval_image_sizes_per_fold': meta.get('eval_image_sizes_per_fold'),
            'input_norm': meta.get('input_norm'),
            'variant': meta.get('variant'),
            'tta_view': tta_v,
            'temperature': round(t, 4),
            'weight': round(w, 6),
            'active': bool(w > 0.0),
        })

    return {
        'version': 'v5',
        'generated_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'source_bundle': selected_bundle['bundle_name'],
        'best_method': selected_bundle['best_val_method'],
        'fusion': selected_bundle['fusion'],
        'oof_nll': selected_bundle['best_oof_val_result']['nll'],
        'oof_acc': selected_bundle['best_oof_val_result']['acc'],
        'oof_errors': selected_bundle['best_oof_val_result']['errors'],
        'oof_total': selected_bundle['best_oof_val_result']['total'],
        'gate_passed': bool(selected_bundle.get('gate_passed')),
        'models': frozen_models,
    }


def _discover_v5_and_legacy_caches(
    ckpt_dir: Path,
    selected_keys: list[str] | None,
    source_mode: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """
    Returns (oof50k_caches, val5k_caches, legacy_caches) keyed by short_name,
    plus metadata per model.
    """
    oof50k: dict[str, dict[str, Any]] = {}
    val5k: dict[str, dict[str, Any]] = {}
    legacy: dict[str, dict[str, Any]] = {}

    for spec in MODEL_CATALOG:
        key = spec['key']
        if selected_keys is not None and key not in selected_keys:
            continue
        short_name = spec['short_name']

        oof_p = ckpt_dir / spec['v5_oof_cache']
        val_p = ckpt_dir / spec['v5_val_cache']
        leg_p = ckpt_dir / spec['val_eval_cache']

        if source_mode in ('auto', 'oof50k') and oof_p.is_file():
            obj = _torch_load(oof_p)
            views = {}
            for v in ('1v', '2v'):
                lg = extract_logits_from_cache(obj, view=v)
                if lg is not None:
                    views[v] = lg
            if views:
                oof50k[short_name] = {
                    'spec': spec,
                    'obj': obj,
                    'views': views,
                    'eval_image_size': int(obj.get('eval_image_size', 224)),
                    'eval_image_sizes_per_fold': obj.get('eval_image_sizes_per_fold'),
                    'input_norm': obj.get('input_norm'),
                    'variant': obj.get('variant'),
                    'cache_path': str(oof_p),
                }

        if source_mode in ('auto', 'oof50k', 'val5k') and val_p.is_file():
            obj = _torch_load(val_p)
            views = {}
            for v in ('1v', '2v'):
                lg = extract_logits_from_cache(obj, view=v)
                if lg is not None:
                    views[v] = lg
            if views:
                full_ckpt = ckpt_dir / spec['v5_full_ckpt']
                full_hist_p = ckpt_dir / f'v5_{key}_full50k_history.json'
                eval_sz = int(obj.get('eval_image_size', 224))
                in_norm = obj.get('input_norm')
                if full_ckpt.is_file() and full_hist_p.is_file():
                    try:
                        fh = json.loads(full_hist_p.read_text(encoding='utf-8'))
                        if fh.get('final_res'):
                            eval_sz = int(fh['final_res'])
                        if fh.get('input_norm') is not None:
                            in_norm = fh['input_norm']
                    except Exception:
                        pass
                val5k[short_name] = {
                    'spec': spec,
                    'obj': obj,
                    'views': views,
                    'mode': 'full50k' if full_ckpt.is_file() else 'val45k',
                    'eval_image_size': eval_sz,
                    'input_norm': in_norm,
                    'variant': obj.get('variant'),
                    'cache_path': str(val_p),
                }

        if source_mode in ('auto', 'legacy') and leg_p.is_file():
            obj = _torch_load(leg_p)
            views = {}
            for v in ('2v', '8v'):
                lg = extract_logits_from_cache(obj, view=v)
                if lg is not None:
                    views[v] = lg
            if views:
                legacy[short_name] = {
                    'spec': spec,
                    'obj': obj,
                    'views': views,
                    'mode': 'legacy',
                    'eval_image_size': int(obj.get('eval_image_size', 224)),
                    'input_norm': obj.get('input_norm'),
                    'cache_path': str(leg_p),
                }

    return oof50k, val5k, legacy


def main() -> int:
    parser = argparse.ArgumentParser(
        description='Leak-free Nested 5-Fold CV ensemble optimizer (v5 Spec Section 4.6, NLL-primary)'
    )
    default_ckpt = (
        '/content/persistent/checkpoints_v4_998'
        if os.path.isdir('/content/persistent/checkpoints_v4_998')
        else './checkpoints_v4_998'
    )
    parser.add_argument('--ckpt-dir', default=default_ckpt, help='Checkpoint directory')
    parser.add_argument('--data-dir', default='', help='Optional CIFAR-10 root directory')
    parser.add_argument('--out', default='', help='Output JSON path (default: <ckpt-dir>/ensemble_opt_summary.json)')
    parser.add_argument('--frozen-out', default='', help='Frozen ensemble config path (default: <ckpt-dir>/v5_frozen_ensemble.json)')
    parser.add_argument(
        '--source',
        default='auto',
        choices=['auto', 'oof50k', 'val5k', 'legacy'],
        help='Logit cache source to optimize over (default: auto)',
    )
    parser.add_argument('--models', default='all', help='Comma-separated model keys or "all"')
    parser.add_argument('--min-weight', type=float, default=DEFAULT_MIN_WEIGHT, help=f'Minimum model weight floor (default: {DEFAULT_MIN_WEIGHT})')
    parser.add_argument('--max-weight', type=float, default=DEFAULT_MAX_WEIGHT, help=f'Maximum model weight cap (default: {DEFAULT_MAX_WEIGHT})')
    parser.add_argument('--min-temp', type=float, default=DEFAULT_MIN_TEMP, help=f'Minimum temperature bound (default: {DEFAULT_MIN_TEMP})')
    parser.add_argument('--max-temp', type=float, default=DEFAULT_MAX_TEMP, help=f'Maximum temperature bound (default: {DEFAULT_MAX_TEMP})')
    parser.add_argument('--reg-lambda', type=float, default=DEFAULT_REG_LAMBDA, help=f'L2 uniform weight penalty (default: {DEFAULT_REG_LAMBDA})')
    parser.add_argument('--cv-folds', type=int, default=DEFAULT_CV_FOLDS, help=f'Stratified K-fold CV count (default: {DEFAULT_CV_FOLDS})')
    parser.add_argument(
        '--eval-test',
        action='store_true',
        default=False,
        help='Explicitly evaluate frozen parameters on Test caches (DISABLED by default to prevent test leakage)',
    )
    args = parser.parse_args()

    if not (0.0 <= args.min_weight <= args.max_weight <= 1.0):
        raise ValueError(f'Invalid weight bounds: min={args.min_weight}, max={args.max_weight}')
    if not (0.05 <= args.min_temp <= args.max_temp):
        raise ValueError(f'Invalid temp bounds: min={args.min_temp}, max={args.max_temp}')
    if args.cv_folds < 2:
        raise ValueError(f'--cv-folds must be >= 2 (got {args.cv_folds})')

    ckpt_dir = Path(args.ckpt_dir)
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f'Checkpoint directory not found: {ckpt_dir}')

    selected_keys: list[str] | None = None
    if args.models and args.models.strip().lower() != 'all':
        selected_keys = [m.strip().lower() for m in args.models.split(',') if m.strip()]
        invalid = [k for k in selected_keys if k not in _BY_KEY]
        if invalid:
            raise ValueError(f'Unknown model keys: {invalid}. Choose from {list(_BY_KEY.keys())}')

    batches_dir = _find_cifar10_batches_dir(args.data_dir)
    if batches_dir is None:
        raise FileNotFoundError('CIFAR-10 cifar-10-batches-py directory not found. Pass --data-dir.')
    y_all, valid_idx = _load_cifar10_train_targets_and_val_idx(batches_dir)
    y_valid = [y_all[i] for i in valid_idx]

    oof50k, val5k, legacy = _discover_v5_and_legacy_caches(ckpt_dir, selected_keys, args.source)

    oof50k_summary = None
    val5k_summary = None
    legacy_summary = None
    selected_bundle = None
    discovered_meta: dict[str, dict[str, Any]] = {}

    # 1. Pure 50k OOF Nested CV if at least 1 5-fold model exists
    if oof50k and args.source in ('auto', 'oof50k'):
        oof_logits_by_view = {m: info['views'] for m, info in oof50k.items()}
        oof_meta_flags = {m: {'is_vit': info['spec']['is_vit']} for m, info in oof50k.items()}
        oof50k_summary = _optimize_logit_bundle(
            oof_logits_by_view,
            oof_meta_flags,
            y_all,
            bundle_name='oof50k',
            min_weight=args.min_weight,
            max_weight=args.max_weight,
            min_temp=args.min_temp,
            max_temp=args.max_temp,
            reg_lambda=args.reg_lambda,
            cv_folds=args.cv_folds,
        )

    # 2. Mixed 50k OOF (sliced leak-free at valid_idx) + 5k Val logits (for non-5-fold models)
    if args.source in ('auto', 'val5k') and (val5k or oof50k):
        aligned_logits: dict[str, dict[str, Any]] = {}
        aligned_flags: dict[str, dict[str, Any]] = {}
        aligned_meta: dict[str, dict[str, Any]] = {}
        for spec in MODEL_CATALOG:
            sname = spec['short_name']
            if sname in oof50k:
                # 5-fold OOF sliced at valid_idx has zero leakage (sample i was OOF in its fold)
                sliced_views = {}
                for vk, arr in oof50k[sname]['views'].items():
                    if np is not None and isinstance(arr, np.ndarray):
                        sliced_views[vk] = arr[valid_idx]
                    else:
                        sliced_views[vk] = [arr[i] for i in valid_idx]
                aligned_logits[sname] = sliced_views
                aligned_flags[sname] = {'is_vit': spec['is_vit']}
                aligned_meta[sname] = {
                    'key': spec['key'],
                    'mode': '5fold',
                    'eval_image_size': oof50k[sname]['eval_image_size'],
                    'eval_image_sizes_per_fold': oof50k[sname].get('eval_image_sizes_per_fold'),
                    'input_norm': oof50k[sname]['input_norm'],
                    'variant': oof50k[sname].get('variant'),
                }
            elif sname in val5k:
                aligned_logits[sname] = val5k[sname]['views']
                aligned_flags[sname] = {'is_vit': spec['is_vit']}
                aligned_meta[sname] = {
                    'key': spec['key'],
                    'mode': val5k[sname]['mode'],
                    'eval_image_size': val5k[sname]['eval_image_size'],
                    'input_norm': val5k[sname]['input_norm'],
                    'variant': val5k[sname].get('variant'),
                }

        if aligned_logits:
            # Prefer full 50k OOF bundle if ALL found models have 50k OOF caches
            all_have_oof = bool(oof50k) and (set(aligned_logits.keys()) == set(oof50k.keys()))
            if not all_have_oof:
                val5k_summary = _optimize_logit_bundle(
                    aligned_logits,
                    aligned_flags,
                    y_valid,
                    bundle_name='val5k_aligned',
                    min_weight=args.min_weight,
                    max_weight=args.max_weight,
                    min_temp=args.min_temp,
                    max_temp=args.max_temp,
                    reg_lambda=args.reg_lambda,
                    cv_folds=args.cv_folds,
                )
            discovered_meta = aligned_meta

    if oof50k_summary is not None and val5k_summary is None:
        selected_bundle = oof50k_summary
        for sname, info in oof50k.items():
            discovered_meta[sname] = {
                'key': info['spec']['key'],
                'mode': '5fold',
                'eval_image_size': info['eval_image_size'],
                'eval_image_sizes_per_fold': info.get('eval_image_sizes_per_fold'),
                'input_norm': info['input_norm'],
                'variant': info.get('variant'),
            }
    elif val5k_summary is not None:
        selected_bundle = val5k_summary
    elif legacy and args.source in ('auto', 'legacy'):
        leg_logits = {m: info['views'] for m, info in legacy.items()}
        leg_flags = {m: {'is_vit': info['spec']['is_vit']} for m, info in legacy.items()}
        legacy_summary = _optimize_logit_bundle(
            leg_logits,
            leg_flags,
            y_valid,
            bundle_name='legacy_val5k',
            min_weight=args.min_weight,
            max_weight=args.max_weight,
            min_temp=args.min_temp,
            max_temp=args.max_temp,
            reg_lambda=args.reg_lambda,
            cv_folds=args.cv_folds,
        )
        selected_bundle = legacy_summary
        for sname, info in legacy.items():
            discovered_meta[sname] = {
                'key': info['spec']['key'],
                'mode': 'legacy',
                'eval_image_size': info['eval_image_size'],
                'input_norm': info['input_norm'],
            }

    if selected_bundle is None:
        raise RuntimeError(f'No compatible v5 or legacy logit/eval caches found in {ckpt_dir}')

    # Group methods by TTA label for web dashboard backward compatibility (`by_tta`)
    by_tta: dict[str, Any] = {}
    for m_name, m_entry in selected_bundle['methods'].items():
        t_lbl = m_entry['tta_label']
        bucket = by_tta.setdefault(t_lbl, {'tta_label': t_lbl, 'methods': {}, 'weights': {}, 'temperatures': {}})
        bucket['methods'][m_name] = m_entry
        if m_name == selected_bundle['best_val_method']:
            bucket['weights'] = selected_bundle['weights']
            bucket['temperatures'] = selected_bundle['temperatures']

    # Optional explicit Test evaluation ONLY when --eval-test is passed
    best_test_result = None
    if args.eval_test:
        y_test = _load_cifar10_test_targets(batches_dir)
        test_logits_by_model: dict[str, Any] = {}
        ok_test = True
        for sname in selected_bundle['models']:
            spec = next(s for s in MODEL_CATALOG if s['short_name'] == sname)
            view_k = selected_bundle['view_map'][sname]
            t_candidates = [
                ckpt_dir / spec['v5_test_cache'],
                ckpt_dir / spec['test_eval_cache'],
                ckpt_dir / spec['val_test_eval_cache'],
            ]
            t_path = next((p for p in t_candidates if p.is_file()), None)
            if t_path is None:
                ok_test = False
                break
            t_obj = _torch_load(t_path)
            lg = extract_logits_from_cache(t_obj, view=view_k)
            if lg is None:
                ok_test = False
                break
            test_logits_by_model[sname] = lg

        if ok_test and test_logits_by_model:
            w_list = [selected_bundle['weights'][m] for m in selected_bundle['models']]
            t_map = selected_bundle['temperatures']
            t_lps = [
                _log_softmax_mat_py(_to_2d_float_lists(test_logits_by_model[m]), temp=t_map[m])
                for m in selected_bundle['models']
            ]
            comb_test = _combine_logprobs_py(t_lps, w_list, fusion=selected_bundle['fusion'])
            t_nll, t_acc, t_err, _ = _eval_logprobs_metrics_py(comb_test, y_test)
            best_test_result = {
                'method': selected_bundle['best_val_method'],
                'nll': float(t_nll),
                'acc': float(t_acc),
                'errors': int(t_err),
                'total': len(y_test),
            }
            selected_bundle['methods'][selected_bundle['best_val_method']]['test'] = dict(best_test_result)

    frozen_cfg = _build_frozen_ensemble_config(ckpt_dir, selected_bundle, discovered_meta)
    frozen_path = Path(args.frozen_out) if args.frozen_out else (ckpt_dir / 'v5_frozen_ensemble.json')
    out_path = Path(args.out) if args.out else (ckpt_dir / 'ensemble_opt_summary.json')

    constraints = {
        'min_weight': round(float(args.min_weight), 4),
        'max_weight': round(float(args.max_weight), 4),
        'min_temp': round(float(args.min_temp), 3),
        'max_temp': round(float(args.max_temp), 3),
        'reg_lambda': float(args.reg_lambda),
        'cv_folds': int(args.cv_folds),
        'cv_seed': CV_SEED,
    }

    summary = {
        'version': 'v5',
        'generated_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'source_bundle': selected_bundle['bundle_name'],
        'test_sealed': not bool(args.eval_test),
        'models': selected_bundle['models'],
        'constraints': constraints,
        'best_tta': selected_bundle['best_tta'],
        'best_val_method': selected_bundle['best_val_method'],
        'fusion': selected_bundle['fusion'],
        'view_map': selected_bundle['view_map'],
        'weights': selected_bundle['weights'],
        'temperatures': selected_bundle['temperatures'],
        'best_oof_val_result': selected_bundle['best_oof_val_result'],
        'best_val_result': selected_bundle['best_val_result'],
        'best_test_result': best_test_result,
        'best_single_calibrated': selected_bundle['best_single_calibrated'],
        'delta_nll_vs_best_single': selected_bundle['delta_nll_vs_best_single'],
        'gate_passed': selected_bundle['gate_passed'],
        'convnext_preferred_view': selected_bundle['convnext_preferred_view'],
        'single_models': selected_bundle['single_models'],
        'pairwise_error_jaccard': selected_bundle['pairwise_error_jaccard'],
        'mcnemar_vs_best_single': selected_bundle['mcnemar_vs_best_single'],
        'oof50k_summary': oof50k_summary,
        'val5k_aligned_summary': val5k_summary,
        'by_tta': by_tta,
        'frozen_config_path': str(frozen_path),
    }

    def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + '.tmp')
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        os.replace(tmp, path)

    _atomic_write_json(frozen_path, frozen_cfg)
    _atomic_write_json(out_path, summary)

    vo = selected_bundle['best_oof_val_result']
    print(f"[Ensemble Opt v5 OK] Source={selected_bundle['bundle_name']} | Models={selected_bundle['models']} | Fusion={selected_bundle['fusion']}")
    print(f"  Method      : {selected_bundle['best_val_method']}")
    print(f"  View Map    : {selected_bundle['view_map']}")
    print(f"  Weights     : {selected_bundle['weights']}")
    print(f"  Temperatures: {selected_bundle['temperatures']}")
    print(f"  OOF/Val     : NLL={vo['nll']:.5f} | Acc={vo['acc']*100:.2f}% | Err={vo['errors']}/{vo['total']}")
    if selected_bundle['best_single_calibrated']:
        bs = selected_bundle['best_single_calibrated']
        print(f"  Best Single : {bs['model']} ({bs['view']}) Cal NLL={bs['cal_nll']:.5f} | Delta={selected_bundle['delta_nll_vs_best_single']:+.5f} | Gate={selected_bundle['gate_passed']}")
    if best_test_result is not None:
        print(f"  Test (EXPLICIT): {best_test_result['acc']*100:.2f}% (err={best_test_result['errors']}/{best_test_result['total']}, NLL={best_test_result['nll']:.5f})")
    else:
        print('  Test        : SEALED (Zero Test Leakage — evaluate once in Stage 5)')
    print(f"  FrozenCfg   : {frozen_path}")
    print(f"  Summary     : {out_path}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
