#!/usr/bin/env python3
"""
Leak-Free Validation-Only Ensemble Weight & Temperature Optimizer

Strictly fits per-model temperature scaling (T in [0.5, 2.0]) and convex ensemble
weights (w >= 0, sum(w) = 1) using ONLY the 5,000-image validation split (`*_val_eval.pt`),
then evaluates the Validation-selected parameters ONCE on the 10,000-image test split
(`*_test_eval.pt` or `valmodel_*_test_eval.pt`).

Saves `ensemble_opt_summary.json` into `--ckpt-dir` (and optionally uploads to GCS).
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

SEED = 1234
VALID_RATIO = 0.9

DEFAULT_MIN_WEIGHT = 0.05
DEFAULT_MAX_WEIGHT = 0.55
DEFAULT_MIN_TEMP = 0.75
DEFAULT_MAX_TEMP = 2.00
DEFAULT_CV_FOLDS = 5
DEFAULT_REG_GRID = (0.005, 0.02, 0.05, 0.15, 0.40)

MODEL_CATALOG = [
    {
        'key': 'dinov2',
        'short_name': 'DINOv2-L',
        'val_eval_cache': 'dinov2_large_336_val_eval.pt',
        'test_eval_cache': 'dinov2_large_336_test_eval.pt',
        'val_test_eval_cache': 'valmodel_dinov2_large_336_test_eval.pt',
    },
    {
        'key': 'eva02',
        'short_name': 'EVA-02-L',
        'val_eval_cache': 'eva02_large_336_val_eval.pt',
        'test_eval_cache': 'eva02_large_336_test_eval.pt',
        'val_test_eval_cache': 'valmodel_eva02_large_336_test_eval.pt',
    },
    {
        'key': 'siglip2',
        'short_name': 'SigLIP2-SO400M',
        'val_eval_cache': 'siglip2_so400m_336_val_eval.pt',
        'test_eval_cache': 'siglip2_so400m_336_test_eval.pt',
        'val_test_eval_cache': 'valmodel_siglip2_so400m_336_test_eval.pt',
    },
    {
        'key': 'convnext',
        'short_name': 'ConvNeXt-L',
        'val_eval_cache': 'convnext_large_336_val_eval.pt',
        'test_eval_cache': 'convnext_large_336_test_eval.pt',
        'val_test_eval_cache': 'valmodel_convnext_large_336_test_eval.pt',
    },
]


# ==============================================================================
# Shared Regularization, Stratified CV & Scoring Helpers
# ==============================================================================

def _resolve_weight_bounds(m_count: int, min_weight: float, max_weight: float) -> tuple[float, float]:
    u = 1.0 / max(1, m_count)
    eff_min = max(0.0, min(float(min_weight), u))
    eff_max = min(1.0, max(float(max_weight), u))
    if eff_min > eff_max:
        eff_min = u
        eff_max = u
    return eff_min, eff_max


def _make_stratified_folds(targets: list[int], n_folds: int = DEFAULT_CV_FOLDS, seed: int = SEED) -> list[list[int]]:
    n = len(targets)
    if n < 4:
        return [list(range(n))]
    k = max(2, min(int(n_folds), n // 2))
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
    return [sorted(f) for f in folds if f]


def _weight_l2_penalty(weights: list[float]) -> float:
    if not weights:
        return 0.0
    u = 1.0 / len(weights)
    return sum((float(w) - u) ** 2 for w in weights)


def _select_score_key(
    oof_acc: float,
    oof_nll: float,
    val_acc: float,
    val_nll: float,
    weights: list[float],
) -> tuple[float, float, float, float, float]:
    return (
        -round(float(oof_acc), 8),
        round(float(oof_nll), 8),
        -round(float(val_acc), 8),
        round(float(val_nll), 8),
        round(_weight_l2_penalty(weights), 8),
    )


# ==============================================================================
# Pure-Python Reference Implementation (Testable without torch/numpy)
# ==============================================================================

def _apply_temp_row(probs: list[float], temp: float) -> list[float]:
    inv_t = 1.0 / max(1e-6, temp)
    scaled = [max(p, 1e-12) ** inv_t for p in probs]
    s = sum(scaled)
    if s <= 0:
        n = len(probs)
        return [1.0 / n] * n
    return [v / s for v in scaled]


def _eval_probs_metrics_py(probs_mat: list[list[float]], targets: list[int]) -> tuple[float, float, int]:
    n = len(targets)
    nll_sum = 0.0
    correct = 0
    for row, y in zip(probs_mat, targets):
        p_y = max(row[y], 1e-12)
        nll_sum -= math.log(p_y)
        best_c = max(range(len(row)), key=lambda c: row[c])
        if best_c == y:
            correct += 1
    return nll_sum / max(1, n), correct / max(1, n), n - correct


def _combine_probs_py(
    probs_list: list[list[list[float]]],
    weights: list[float],
    mode: str = 'arith',
) -> list[list[float]]:
    n_models = len(probs_list)
    n_samples = len(probs_list[0])
    n_classes = len(probs_list[0][0])
    w_sum = sum(weights) or 1.0
    wn = [w / w_sum for w in weights]
    out: list[list[float]] = []

    if mode == 'arith':
        for i in range(n_samples):
            row = [0.0] * n_classes
            for m in range(n_models):
                wm = wn[m]
                pm = probs_list[m][i]
                for c in range(n_classes):
                    row[c] += wm * pm[c]
            out.append(row)
        return out

    # Log-Prob PoE
    for i in range(n_samples):
        logits = [0.0] * n_classes
        for m in range(n_models):
            wm = wn[m]
            pm = probs_list[m][i]
            for c in range(n_classes):
                logits[c] += wm * math.log(max(pm[c], 1e-12))
        m_max = max(logits)
        exps = [math.exp(v - m_max) for v in logits]
        s = sum(exps)
        out.append([e / s for e in exps])
    return out


def _fit_temp_py(
    probs_mat: list[list[float]],
    targets: list[int],
    min_temp: float = DEFAULT_MIN_TEMP,
    max_temp: float = DEFAULT_MAX_TEMP,
) -> float:
    lo = min(float(min_temp), float(max_temp))
    hi = max(float(min_temp), float(max_temp))
    best_t = min(max(1.0, lo), hi)
    best_score = (float('inf'), 0.0)
    steps = max(1, int(round((hi - lo) / 0.05)))
    coarse_grid = [round(min(hi, lo + 0.05 * i), 4) for i in range(steps + 1)]
    if hi not in coarse_grid:
        coarse_grid.append(round(hi, 4))
    if lo <= 1.0 <= hi and 1.0 not in coarse_grid:
        coarse_grid.append(1.0)

    for t in coarse_grid:
        cand = [_apply_temp_row(r, t) for r in probs_mat]
        nll, acc, _ = _eval_probs_metrics_py(cand, targets)
        sc = (nll, -acc)
        if sc < best_score:
            best_score = sc
            best_t = t

    fine_grid = [round(max(lo, min(hi, best_t + 0.01 * d)), 4) for d in range(-4, 5)]
    for t in fine_grid:
        cand = [_apply_temp_row(r, t) for r in probs_mat]
        nll, acc, _ = _eval_probs_metrics_py(cand, targets)
        sc = (nll, -acc)
        if sc < best_score:
            best_score = sc
            best_t = t
    return round(float(best_t), 4)


def _fit_weights_constrained_py(
    probs_list: list[list[list[float]]],
    targets: list[int],
    mode: str,
    eff_min: float,
    eff_max: float,
    reg_lambda: float,
) -> tuple[list[float], float, float, int]:
    m_count = len(probs_list)
    w = [1.0 / m_count] * m_count
    init_probs = _combine_probs_py(probs_list, w, mode=mode)
    best_nll, best_acc, best_err = _eval_probs_metrics_py(init_probs, targets)
    best_obj = (best_nll + reg_lambda * _weight_l2_penalty(w), -best_acc)

    if m_count <= 1 or eff_max <= eff_min + 1e-9:
        return w, best_nll, best_acc, best_err

    for step in (0.10, 0.05, 0.02, 0.01):
        improved = True
        while improved:
            improved = False
            for i in range(m_count):
                for j in range(m_count):
                    if i == j:
                        continue
                    if w[i] + step > eff_max + 1e-9 or w[j] - step < eff_min - 1e-9:
                        continue
                    cand_w = list(w)
                    cand_w[i] = min(eff_max, round(cand_w[i] + step, 6))
                    cand_w[j] = max(eff_min, round(cand_w[j] - step, 6))
                    s = sum(cand_w)
                    if s <= 0:
                        continue
                    cand_w = [cw / s for cw in cand_w]
                    if any(cw < eff_min - 1e-9 or cw > eff_max + 1e-9 for cw in cand_w):
                        continue
                    c_probs = _combine_probs_py(probs_list, cand_w, mode=mode)
                    c_nll, c_acc, c_err = _eval_probs_metrics_py(c_probs, targets)
                    c_obj = (c_nll + reg_lambda * _weight_l2_penalty(cand_w), -c_acc)
                    if c_obj[0] < best_obj[0] - 1e-9 or (abs(c_obj[0] - best_obj[0]) <= 1e-9 and c_obj[1] < best_obj[1]):
                        w = cand_w
                        best_nll, best_acc, best_err = c_nll, c_acc, c_err
                        best_obj = c_obj
                        improved = True

    return w, best_nll, best_acc, best_err


def optimize_weights_and_temps_from_lists(
    val_probs_list: list[list[list[float]]],
    val_targets: list[int],
    test_probs_list: list[list[list[float]]],
    test_targets: list[int],
    model_names: list[str],
    tta_label: str = '8-View Multi-Scale TTA',
    min_weight: float = DEFAULT_MIN_WEIGHT,
    max_weight: float = DEFAULT_MAX_WEIGHT,
    min_temp: float = DEFAULT_MIN_TEMP,
    max_temp: float = DEFAULT_MAX_TEMP,
    cv_folds: int = DEFAULT_CV_FOLDS,
    reg_grid: tuple[float, ...] = DEFAULT_REG_GRID,
) -> dict[str, Any]:
    """Fit per-model temperatures and constrained L2-regularized weights strictly on Val with K-fold OOF CV."""
    m_count = len(val_probs_list)
    if m_count == 0 or len(test_probs_list) != m_count or len(model_names) != m_count:
        raise ValueError('Mismatched model counts in optimize_weights_and_temps_from_lists')

    n_val = len(val_targets)
    n_test = len(test_targets)
    eff_min, eff_max = _resolve_weight_bounds(m_count, min_weight, max_weight)
    folds = _make_stratified_folds(val_targets, n_folds=cv_folds, seed=SEED)
    use_cv = (len(folds) >= 2 and n_val >= 4 and m_count > 1)

    # Full-Val temperature calibration + fold-isolated calibrated slices (zero fold leakage)
    full_temps = [_fit_temp_py(val_probs_list[m], val_targets, min_temp=min_temp, max_temp=max_temp) for m in range(m_count)]
    cal_val_list = [[_apply_temp_row(r, full_temps[m]) for r in val_probs_list[m]] for m in range(m_count)]
    cal_test_list = [[_apply_temp_row(r, full_temps[m]) for r in test_probs_list[m]] for m in range(m_count)]

    fold_bundles: list[dict[str, Any]] = []
    if use_cv:
        for fold_val_idx in folds:
            val_set = set(fold_val_idx)
            tr_idx = [i for i in range(n_val) if i not in val_set]
            tr_targets = [val_targets[i] for i in tr_idx]
            raw_tr = [[val_probs_list[m][i] for i in tr_idx] for m in range(m_count)]
            raw_va = [[val_probs_list[m][i] for i in fold_val_idx] for m in range(m_count)]
            cal_tr = []
            cal_va = []
            for m in range(m_count):
                f_temp = _fit_temp_py(raw_tr[m], tr_targets, min_temp=min_temp, max_temp=max_temp)
                cal_tr.append([_apply_temp_row(r, f_temp) for r in raw_tr[m]])
                cal_va.append([_apply_temp_row(r, f_temp) for r in raw_va[m]])
            fold_bundles.append({
                'va_idx': fold_val_idx,
                'tr_targets': tr_targets,
                'raw_tr': raw_tr,
                'raw_va': raw_va,
                'cal_tr': cal_tr,
                'cal_va': cal_va,
            })

    results: dict[str, Any] = {}
    equal_w = [1.0 / m_count] * m_count

    for mode, mode_label in (('arith', '確率平均'), ('poe', '対数確率融合')):
        # 1. Equal-weight uncalibrated baseline (OOF == Val since 0 fitted params)
        eq_val_nll, eq_val_acc, eq_val_err = _eval_probs_metrics_py(
            _combine_probs_py(val_probs_list, equal_w, mode=mode), val_targets
        )
        eq_test_nll, eq_test_acc, eq_test_err = _eval_probs_metrics_py(
            _combine_probs_py(test_probs_list, equal_w, mode=mode), test_targets
        )
        eq_val_dict = {'nll': eq_val_nll, 'acc': eq_val_acc, 'errors': eq_val_err, 'total': n_val}
        results[f'{tta_label} | {mode_label} (Equal)'] = {
            'mode': mode,
            'variant': 'equal',
            'reg_lambda': 0.0,
            'weights': {n: round(w, 4) for n, w in zip(model_names, equal_w)},
            'temperatures': {n: 1.0 for n in model_names},
            'oof_val': dict(eq_val_dict),
            'val': eq_val_dict,
            'test': {'nll': eq_test_nll, 'acc': eq_test_acc, 'errors': eq_test_err, 'total': n_test},
        }

        # 2 & 3. Regularized T=1 and Cal+Reg across L2 penalty grid using Stratified K-fold OOF CV
        variants = [
            ('reg_t1', f'{tta_label} | {mode_label} (Val-Opt Reg, T=1)', False, val_probs_list, test_probs_list, [1.0] * m_count),
            ('cal_reg', f'{tta_label} | {mode_label} (Val-Opt Cal+Reg)', True, cal_val_list, cal_test_list, full_temps),
        ]
        for var_key, method_name, use_cal, src_val, src_test, var_temps in variants:
            best_cand: dict[str, Any] | None = None
            for reg_lam in reg_grid:
                full_w, full_val_nll, full_val_acc, full_val_err = _fit_weights_constrained_py(
                    src_val, val_targets, mode, eff_min, eff_max, float(reg_lam)
                )
                if use_cv:
                    oof_preds: list[list[float]] = [[] for _ in range(n_val)]
                    for fb in fold_bundles:
                        tr_p = fb['cal_tr'] if use_cal else fb['raw_tr']
                        va_p = fb['cal_va'] if use_cal else fb['raw_va']
                        fold_w, _, _, _ = _fit_weights_constrained_py(
                            tr_p, fb['tr_targets'], mode, eff_min, eff_max, float(reg_lam)
                        )
                        fold_va_pred = _combine_probs_py(va_p, fold_w, mode=mode)
                        for idx, row in zip(fb['va_idx'], fold_va_pred):
                            oof_preds[idx] = row
                    oof_nll, oof_acc, oof_err = _eval_probs_metrics_py(oof_preds, val_targets)
                else:
                    oof_nll, oof_acc, oof_err = full_val_nll, full_val_acc, full_val_err

                score = _select_score_key(oof_acc, oof_nll, full_val_acc, full_val_nll, full_w)
                if best_cand is None or score < best_cand['score']:
                    best_cand = {
                        'score': score,
                        'reg_lambda': float(reg_lam),
                        'weights': full_w,
                        'oof_val': {'nll': oof_nll, 'acc': oof_acc, 'errors': oof_err, 'total': n_val},
                        'val': {'nll': full_val_nll, 'acc': full_val_acc, 'errors': full_val_err, 'total': n_val},
                    }

            assert best_cand is not None
            test_nll, test_acc, test_err = _eval_probs_metrics_py(
                _combine_probs_py(src_test, best_cand['weights'], mode=mode), test_targets
            )
            results[method_name] = {
                'mode': mode,
                'variant': var_key,
                'reg_lambda': best_cand['reg_lambda'],
                'weights': {n: round(val, 4) for n, val in zip(model_names, best_cand['weights'])},
                'temperatures': {n: round(t, 3) for n, t in zip(model_names, var_temps)},
                'oof_val': best_cand['oof_val'],
                'val': best_cand['val'],
                'test': {'nll': test_nll, 'acc': test_acc, 'errors': test_err, 'total': n_test},
            }

    best_method = min(
        results.keys(),
        key=lambda k: _select_score_key(
            results[k]['oof_val']['acc'],
            results[k]['oof_val']['nll'],
            results[k]['val']['acc'],
            results[k]['val']['nll'],
            list(results[k]['weights'].values()),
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
            'cv_folds': int(len(folds) if use_cv else 1),
        },
        'temperatures': dict(best_entry['temperatures']),
        'methods': results,
        'best_val_method': best_method,
        'weights': dict(best_entry['weights']),
        'best_oof_val_result': {'method': best_method, **best_entry['oof_val']},
        'best_val_result': best_val_payload,
        'best_test_result': {'method': best_method, **best_entry['test']},
    }


# ==============================================================================
# PyTorch Fast Path for Real Checkpoints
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


def _load_cifar10_targets_py(batches_dir: str):
    import torch

    train_targets: list[int] = []
    for idx in range(1, 6):
        with open(os.path.join(batches_dir, f'data_batch_{idx}'), 'rb') as f:
            entry = pickle.load(f, encoding='latin1')
            train_targets.extend(entry['labels'])

    with open(os.path.join(batches_dir, 'test_batch'), 'rb') as f:
        test_entry = pickle.load(f, encoding='latin1')
        test_targets: list[int] = list(test_entry['labels'])

    y_all = torch.tensor(train_targets, dtype=torch.long)
    y_test = torch.tensor(test_targets, dtype=torch.long)

    n_train = int(len(y_all) * VALID_RATIO)
    gen = torch.Generator().manual_seed(SEED)
    perm = torch.randperm(len(y_all), generator=gen)
    valid_idx = perm[n_train:]
    return y_all[valid_idx], y_test


def _apply_temp_tensor(probs, temp: float):
    import torch.nn.functional as F
    inv_t = 1.0 / max(1e-6, float(temp))
    return F.softmax(probs.float().clamp(min=1e-12).log() * inv_t, dim=-1)


def _eval_tensor(probs, targets) -> tuple[float, float, int]:
    import torch.nn.functional as F
    n = targets.numel()
    nll = F.nll_loss(probs.clamp(min=1e-12).log(), targets).item()
    correct = int((probs.argmax(dim=-1) == targets).sum().item())
    return float(nll), float(correct / max(1, n)), int(n - correct)


def _combine_tensors(probs_stack, weights_list: list[float], mode: str):
    import torch
    import torch.nn.functional as F
    w = torch.tensor(weights_list, dtype=torch.float32).view(-1, 1, 1)
    w = w / w.sum()
    if mode == 'arith':
        return (probs_stack * w).sum(dim=0)
    log_p = probs_stack.clamp(min=1e-12).log()
    return F.softmax((log_p * w).sum(dim=0), dim=-1)


def _fit_temp_torch(
    probs_t,
    targets_t,
    min_temp: float = DEFAULT_MIN_TEMP,
    max_temp: float = DEFAULT_MAX_TEMP,
) -> float:
    import torch.nn.functional as F

    lo = min(float(min_temp), float(max_temp))
    hi = max(float(min_temp), float(max_temp))
    log_p = probs_t.float().clamp(min=1e-12).log()
    best_t = min(max(1.0, lo), hi)
    best_score = (float('inf'), 0.0)
    steps = max(1, int(round((hi - lo) / 0.05)))
    coarse_grid = [round(min(hi, lo + 0.05 * i), 4) for i in range(steps + 1)]
    if hi not in coarse_grid:
        coarse_grid.append(round(hi, 4))
    if lo <= 1.0 <= hi and 1.0 not in coarse_grid:
        coarse_grid.append(1.0)

    def _eval_t(t_val: float) -> tuple[float, float]:
        ls = F.log_softmax(log_p * (1.0 / max(1e-6, float(t_val))), dim=-1)
        nll = F.nll_loss(ls, targets_t).item()
        acc = float((ls.argmax(dim=-1) == targets_t).sum().item() / max(1, targets_t.numel()))
        return float(nll), acc

    for t in coarse_grid:
        nll, acc = _eval_t(t)
        sc = (nll, -acc)
        if sc < best_score:
            best_score = sc
            best_t = t

    for d in range(-4, 5):
        t = round(max(lo, min(hi, best_t + 0.01 * d)), 4)
        nll, acc = _eval_t(t)
        sc = (nll, -acc)
        if sc < best_score:
            best_score = sc
            best_t = t
    return round(float(best_t), 4)


def _fit_weights_constrained_torch(
    probs_stack,
    targets_t,
    mode: str,
    eff_min: float,
    eff_max: float,
    reg_lambda: float,
) -> tuple[list[float], float, float, int]:
    import torch
    import torch.nn.functional as F

    m_count = int(probs_stack.size(0))
    n_samples = int(targets_t.numel())
    w = [1.0 / m_count] * m_count
    log_stack = probs_stack.clamp(min=1e-12).log() if mode != 'arith' else None

    def _eval_w(weights_list: list[float]) -> tuple[float, float, int]:
        wt = torch.tensor(weights_list, dtype=torch.float32).view(-1, 1, 1)
        wt = wt / wt.sum()
        if mode == 'arith':
            p = (probs_stack * wt).sum(dim=0)
            nll = F.nll_loss(p.clamp(min=1e-12).log(), targets_t).item()
            correct = int((p.argmax(dim=-1) == targets_t).sum().item())
        else:
            assert log_stack is not None
            ls = F.log_softmax((log_stack * wt).sum(dim=0), dim=-1)
            nll = F.nll_loss(ls, targets_t).item()
            correct = int((ls.argmax(dim=-1) == targets_t).sum().item())
        return float(nll), float(correct / max(1, n_samples)), int(n_samples - correct)

    best_nll, best_acc, best_err = _eval_w(w)
    best_obj = (best_nll + reg_lambda * _weight_l2_penalty(w), -best_acc)

    if m_count <= 1 or eff_max <= eff_min + 1e-9:
        return w, best_nll, best_acc, best_err

    for step in (0.10, 0.05, 0.02, 0.01):
        improved = True
        while improved:
            improved = False
            for i in range(m_count):
                for j in range(m_count):
                    if i == j:
                        continue
                    if w[i] + step > eff_max + 1e-9 or w[j] - step < eff_min - 1e-9:
                        continue
                    cand_w = list(w)
                    cand_w[i] = min(eff_max, round(cand_w[i] + step, 6))
                    cand_w[j] = max(eff_min, round(cand_w[j] - step, 6))
                    s = sum(cand_w)
                    if s <= 0:
                        continue
                    cand_w = [cw / s for cw in cand_w]
                    if any(cw < eff_min - 1e-9 or cw > eff_max + 1e-9 for cw in cand_w):
                        continue
                    c_nll, c_acc, c_err = _eval_w(cand_w)
                    c_obj = (c_nll + reg_lambda * _weight_l2_penalty(cand_w), -c_acc)
                    if c_obj[0] < best_obj[0] - 1e-9 or (abs(c_obj[0] - best_obj[0]) <= 1e-9 and c_obj[1] < best_obj[1]):
                        w = cand_w
                        best_nll, best_acc, best_err = c_nll, c_acc, c_err
                        best_obj = c_obj
                        improved = True

    return w, best_nll, best_acc, best_err


def optimize_with_torch(
    val_probs_tensors: list[Any],
    y_valid,
    test_probs_tensors: list[Any],
    y_test,
    model_names: list[str],
    tta_label: str,
    min_weight: float = DEFAULT_MIN_WEIGHT,
    max_weight: float = DEFAULT_MAX_WEIGHT,
    min_temp: float = DEFAULT_MIN_TEMP,
    max_temp: float = DEFAULT_MAX_TEMP,
    cv_folds: int = DEFAULT_CV_FOLDS,
    reg_grid: tuple[float, ...] = DEFAULT_REG_GRID,
) -> dict[str, Any]:
    import torch

    m_count = len(val_probs_tensors)
    raw_val_stack = torch.stack([p.float() for p in val_probs_tensors], dim=0)
    raw_test_stack = torch.stack([p.float() for p in test_probs_tensors], dim=0)
    n_val = int(y_valid.numel())
    n_test = int(y_test.numel())
    n_classes = int(raw_val_stack.size(-1))

    eff_min, eff_max = _resolve_weight_bounds(m_count, min_weight, max_weight)
    folds = _make_stratified_folds([int(v) for v in y_valid.tolist()], n_folds=cv_folds, seed=SEED)
    use_cv = (len(folds) >= 2 and n_val >= 4 and m_count > 1)

    full_temps = [_fit_temp_torch(raw_val_stack[m], y_valid, min_temp=min_temp, max_temp=max_temp) for m in range(m_count)]
    cal_val_stack = torch.stack([_apply_temp_tensor(raw_val_stack[m], full_temps[m]) for m in range(m_count)], dim=0)
    cal_test_stack = torch.stack([_apply_temp_tensor(raw_test_stack[m], full_temps[m]) for m in range(m_count)], dim=0)

    fold_bundles: list[dict[str, Any]] = []
    if use_cv:
        for fold_val_idx in folds:
            val_set = set(fold_val_idx)
            tr_idx = [i for i in range(n_val) if i not in val_set]
            tr_idx_t = torch.tensor(tr_idx, dtype=torch.long)
            va_idx_t = torch.tensor(fold_val_idx, dtype=torch.long)
            tr_targets_t = y_valid[tr_idx_t]
            raw_tr = raw_val_stack[:, tr_idx_t, :]
            raw_va = raw_val_stack[:, va_idx_t, :]
            cal_tr_parts = []
            cal_va_parts = []
            for m in range(m_count):
                f_temp = _fit_temp_torch(raw_tr[m], tr_targets_t, min_temp=min_temp, max_temp=max_temp)
                cal_tr_parts.append(_apply_temp_tensor(raw_tr[m], f_temp))
                cal_va_parts.append(_apply_temp_tensor(raw_va[m], f_temp))
            fold_bundles.append({
                'va_idx_t': va_idx_t,
                'tr_targets_t': tr_targets_t,
                'raw_tr': raw_tr,
                'raw_va': raw_va,
                'cal_tr': torch.stack(cal_tr_parts, dim=0),
                'cal_va': torch.stack(cal_va_parts, dim=0),
            })

    results: dict[str, Any] = {}
    equal_w = [1.0 / m_count] * m_count

    for mode, mode_label in (('arith', '確率平均'), ('poe', '対数確率融合')):
        eq_val_nll, eq_val_acc, eq_val_err = _eval_tensor(_combine_tensors(raw_val_stack, equal_w, mode), y_valid)
        eq_test_nll, eq_test_acc, eq_test_err = _eval_tensor(_combine_tensors(raw_test_stack, equal_w, mode), y_test)
        eq_val_dict = {'nll': eq_val_nll, 'acc': eq_val_acc, 'errors': eq_val_err, 'total': n_val}
        results[f'{tta_label} | {mode_label} (Equal)'] = {
            'mode': mode,
            'variant': 'equal',
            'reg_lambda': 0.0,
            'weights': {n: round(val, 4) for n, val in zip(model_names, equal_w)},
            'temperatures': {n: 1.0 for n in model_names},
            'oof_val': dict(eq_val_dict),
            'val': eq_val_dict,
            'test': {'nll': eq_test_nll, 'acc': eq_test_acc, 'errors': eq_test_err, 'total': n_test},
        }

        variants = [
            ('reg_t1', f'{tta_label} | {mode_label} (Val-Opt Reg, T=1)', False, raw_val_stack, raw_test_stack, [1.0] * m_count),
            ('cal_reg', f'{tta_label} | {mode_label} (Val-Opt Cal+Reg)', True, cal_val_stack, cal_test_stack, full_temps),
        ]
        for var_key, method_name, use_cal, src_val, src_test, var_temps in variants:
            best_cand: dict[str, Any] | None = None
            for reg_lam in reg_grid:
                full_w, full_val_nll, full_val_acc, full_val_err = _fit_weights_constrained_torch(
                    src_val, y_valid, mode, eff_min, eff_max, float(reg_lam)
                )
                if use_cv:
                    oof_probs = torch.empty((n_val, n_classes), dtype=torch.float32)
                    for fb in fold_bundles:
                        tr_p = fb['cal_tr'] if use_cal else fb['raw_tr']
                        va_p = fb['cal_va'] if use_cal else fb['raw_va']
                        fold_w, _, _, _ = _fit_weights_constrained_torch(
                            tr_p, fb['tr_targets_t'], mode, eff_min, eff_max, float(reg_lam)
                        )
                        oof_probs[fb['va_idx_t']] = _combine_tensors(va_p, fold_w, mode)
                    oof_nll, oof_acc, oof_err = _eval_tensor(oof_probs, y_valid)
                else:
                    oof_nll, oof_acc, oof_err = full_val_nll, full_val_acc, full_val_err

                score = _select_score_key(oof_acc, oof_nll, full_val_acc, full_val_nll, full_w)
                if best_cand is None or score < best_cand['score']:
                    best_cand = {
                        'score': score,
                        'reg_lambda': float(reg_lam),
                        'weights': full_w,
                        'oof_val': {'nll': oof_nll, 'acc': oof_acc, 'errors': oof_err, 'total': n_val},
                        'val': {'nll': full_val_nll, 'acc': full_val_acc, 'errors': full_val_err, 'total': n_val},
                    }

            assert best_cand is not None
            test_nll, test_acc, test_err = _eval_tensor(
                _combine_tensors(src_test, best_cand['weights'], mode), y_test
            )
            results[method_name] = {
                'mode': mode,
                'variant': var_key,
                'reg_lambda': best_cand['reg_lambda'],
                'weights': {n: round(val, 4) for n, val in zip(model_names, best_cand['weights'])},
                'temperatures': {n: round(t, 3) for n, t in zip(model_names, var_temps)},
                'oof_val': best_cand['oof_val'],
                'val': best_cand['val'],
                'test': {'nll': test_nll, 'acc': test_acc, 'errors': test_err, 'total': n_test},
            }

    best_method = min(
        results.keys(),
        key=lambda k: _select_score_key(
            results[k]['oof_val']['acc'],
            results[k]['oof_val']['nll'],
            results[k]['val']['acc'],
            results[k]['val']['nll'],
            list(results[k]['weights'].values()),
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
            'cv_folds': int(len(folds) if use_cv else 1),
        },
        'temperatures': dict(best_entry['temperatures']),
        'methods': results,
        'best_val_method': best_method,
        'weights': dict(best_entry['weights']),
        'best_oof_val_result': {'method': best_method, **best_entry['oof_val']},
        'best_val_result': best_val_payload,
        'best_test_result': {'method': best_method, **best_entry['test']},
    }


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def main() -> int:
    parser = argparse.ArgumentParser(description='Leak-free Val-only CIFAR-10 ensemble optimizer (OOF CV + L2 reg)')
    default_ckpt = (
        '/content/persistent/checkpoints_v4_998'
        if os.path.isdir('/content/persistent/checkpoints_v4_998')
        else './checkpoints_v4_998'
    )
    parser.add_argument('--ckpt-dir', default=default_ckpt, help='Checkpoint directory containing *_val_eval.pt / *_test_eval.pt')
    parser.add_argument('--data-dir', default='', help='Optional CIFAR-10 root directory')
    parser.add_argument('--out', default='', help='Output JSON path (default: <ckpt-dir>/ensemble_opt_summary.json)')
    parser.add_argument('--min-weight', type=float, default=DEFAULT_MIN_WEIGHT, help=f'Minimum model weight floor (default: {DEFAULT_MIN_WEIGHT})')
    parser.add_argument('--max-weight', type=float, default=DEFAULT_MAX_WEIGHT, help=f'Maximum model weight cap (default: {DEFAULT_MAX_WEIGHT})')
    parser.add_argument('--min-temp', type=float, default=DEFAULT_MIN_TEMP, help=f'Minimum temperature bound (default: {DEFAULT_MIN_TEMP})')
    parser.add_argument('--max-temp', type=float, default=DEFAULT_MAX_TEMP, help=f'Maximum temperature bound (default: {DEFAULT_MAX_TEMP})')
    parser.add_argument('--cv-folds', type=int, default=DEFAULT_CV_FOLDS, help=f'Stratified K-fold CV count on Val (default: {DEFAULT_CV_FOLDS})')
    args = parser.parse_args()

    if not (0.0 <= args.min_weight <= args.max_weight <= 1.0):
        raise ValueError(f'Invalid weight bounds: min={args.min_weight}, max={args.max_weight}')
    if not (0.1 <= args.min_temp <= args.max_temp):
        raise ValueError(f'Invalid temp bounds: min={args.min_temp}, max={args.max_temp}')
    if args.cv_folds < 2:
        raise ValueError(f'--cv-folds must be >= 2 (got {args.cv_folds})')

    import torch

    ckpt_dir = Path(args.ckpt_dir)
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f'Checkpoint directory not found: {ckpt_dir}')

    batches_dir = _find_cifar10_batches_dir(args.data_dir)
    if batches_dir is None:
        raise FileNotFoundError('CIFAR-10 cifar-10-batches-py directory not found. Pass --data-dir.')
    y_valid, y_test = _load_cifar10_targets_py(batches_dir)

    model_names: list[str] = []
    val_tta2_list: list[Any] = []
    val_tta8_list: list[Any] = []
    test_tta2_list: list[Any] = []
    test_tta8_list: list[Any] = []
    used_test_sources: dict[str, str] = {}

    def _torch_load(path: Path):
        try:
            return torch.load(path, map_location='cpu', weights_only=False)
        except TypeError:
            return torch.load(path, map_location='cpu')

    for spec in MODEL_CATALOG:
        val_cache = ckpt_dir / spec['val_eval_cache']
        test_cache = ckpt_dir / spec['test_eval_cache']
        val_test_cache = ckpt_dir / spec['val_test_eval_cache']
        chosen_test = test_cache if test_cache.is_file() else (val_test_cache if val_test_cache.is_file() else None)
        if not val_cache.is_file() or chosen_test is None:
            continue

        v_obj = _torch_load(val_cache)
        t_obj = _torch_load(chosen_test)
        if 'tta_probs' not in v_obj or 'tta_probs' not in t_obj:
            continue

        model_names.append(spec['short_name'])
        val_tta8_list.append(v_obj['tta_probs'])
        test_tta8_list.append(t_obj['tta_probs'])
        if 'tta2_probs' in v_obj and 'tta2_probs' in t_obj:
            val_tta2_list.append(v_obj['tta2_probs'])
            test_tta2_list.append(t_obj['tta2_probs'])
        used_test_sources[spec['short_name']] = chosen_test.name

    if not model_names:
        raise RuntimeError(f'No matching *_val_eval.pt + *_test_eval.pt pairs found in {ckpt_dir}')

    opt_8v = optimize_with_torch(
        val_tta8_list, y_valid, test_tta8_list, y_test, model_names, '8-View Multi-Scale TTA',
        min_weight=args.min_weight, max_weight=args.max_weight,
        min_temp=args.min_temp, max_temp=args.max_temp, cv_folds=args.cv_folds,
    )
    by_tta: dict[str, Any] = {'8-View Multi-Scale TTA': opt_8v}
    if len(val_tta2_list) == len(model_names):
        by_tta['2-View HFlip TTA'] = optimize_with_torch(
            val_tta2_list, y_valid, test_tta2_list, y_test, model_names, '2-View HFlip TTA',
            min_weight=args.min_weight, max_weight=args.max_weight,
            min_temp=args.min_temp, max_temp=args.max_temp, cv_folds=args.cv_folds,
        )

    best_tta_key = min(
        by_tta.keys(),
        key=lambda k: _select_score_key(
            by_tta[k]['best_val_result'].get('oof_acc', by_tta[k]['best_val_result']['acc']),
            by_tta[k]['best_val_result'].get('oof_nll', by_tta[k]['best_val_result']['nll']),
            by_tta[k]['best_val_result']['acc'],
            by_tta[k]['best_val_result']['nll'],
            list(by_tta[k]['weights'].values()),
        ),
    )
    overall_best = by_tta[best_tta_key]

    summary = {
        'generated_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'models': model_names,
        'test_eval_sources': used_test_sources,
        'constraints': overall_best['constraints'],
        'best_tta': best_tta_key,
        'weights': overall_best['weights'],
        'temperatures': overall_best['temperatures'],
        'best_oof_val_result': overall_best['best_oof_val_result'],
        'best_val_result': overall_best['best_val_result'],
        'best_test_result': overall_best['best_test_result'],
        'by_tta': by_tta,
    }

    out_path = Path(args.out) if args.out else (ckpt_dir / 'ensemble_opt_summary.json')
    _atomic_write_json(out_path, summary)

    vo = overall_best['best_oof_val_result']
    vt = overall_best['best_val_result']
    tt = overall_best['best_test_result']
    print(f"[Ensemble Opt OK] Models={model_names} | Selected={tt['method']} | Constraints={summary['constraints']}")
    print(f"  Weights     : {summary['weights']}")
    print(f"  Temperatures: {summary['temperatures']}")
    print(f"  OOF Val     : {vo['acc']*100:.2f}% (err={vo['errors']}/{vo['total']}, NLL={vo['nll']:.4f})")
    print(f"  Full Val    : {vt['acc']*100:.2f}% (err={vt['errors']}/{vt['total']}, NLL={vt['nll']:.4f})")
    print(f"  Test        : {tt['acc']*100:.2f}% (err={tt['errors']}/{tt['total']}, NLL={tt['nll']:.4f})")
    print(f"  Saved       : {out_path}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
