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
import sys
from pathlib import Path
from typing import Any

SEED = 1234
VALID_RATIO = 0.9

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


def optimize_weights_and_temps_from_lists(
    val_probs_list: list[list[list[float]]],
    val_targets: list[int],
    test_probs_list: list[list[list[float]]],
    test_targets: list[int],
    model_names: list[str],
    tta_label: str = '8-View Multi-Scale TTA',
) -> dict[str, Any]:
    """Fit per-model temperatures and convex ensemble weights strictly on validation data."""
    m_count = len(val_probs_list)
    if m_count == 0 or len(test_probs_list) != m_count or len(model_names) != m_count:
        raise ValueError('Mismatched model counts in optimize_weights_and_temps_from_lists')

    temps: list[float] = []
    cal_val_list: list[list[list[float]]] = []
    cal_test_list: list[list[list[float]]] = []

    coarse_grid = [round(0.50 + 0.05 * i, 2) for i in range(31)]  # 0.50..2.00
    for m in range(m_count):
        best_t = 1.0
        best_score = (float('inf'), 0.0)
        for t in coarse_grid:
            cand = [_apply_temp_row(r, t) for r in val_probs_list[m]]
            nll, acc, _ = _eval_probs_metrics_py(cand, val_targets)
            sc = (nll, -acc)
            if sc < best_score:
                best_score = sc
                best_t = t

        fine_grid = [
            round(max(0.50, min(2.00, best_t + 0.01 * d)), 2)
            for d in range(-4, 5)
        ]
        for t in fine_grid:
            cand = [_apply_temp_row(r, t) for r in val_probs_list[m]]
            nll, acc, _ = _eval_probs_metrics_py(cand, val_targets)
            sc = (nll, -acc)
            if sc < best_score:
                best_score = sc
                best_t = t

        temps.append(best_t)
        cal_val_list.append([_apply_temp_row(r, best_t) for r in val_probs_list[m]])
        cal_test_list.append([_apply_temp_row(r, best_t) for r in test_probs_list[m]])

    results: dict[str, Any] = {}
    equal_w = [1.0 / m_count] * m_count

    for mode, mode_label in (('arith', '確率平均'), ('poe', '対数確率融合')):
        # Equal-weight uncalibrated baseline
        eq_val_probs = _combine_probs_py(val_probs_list, equal_w, mode=mode)
        eq_val_nll, eq_val_acc, eq_val_err = _eval_probs_metrics_py(eq_val_probs, val_targets)
        eq_test_probs = _combine_probs_py(test_probs_list, equal_w, mode=mode)
        eq_test_nll, eq_test_acc, eq_test_err = _eval_probs_metrics_py(eq_test_probs, test_targets)
        results[f'{tta_label} | {mode_label} (Equal)'] = {
            'mode': mode,
            'weights': {n: round(w, 4) for n, w in zip(model_names, equal_w)},
            'temperatures': {n: 1.0 for n in model_names},
            'val': {'nll': eq_val_nll, 'acc': eq_val_acc, 'errors': eq_val_err, 'total': len(val_targets)},
            'test': {'nll': eq_test_nll, 'acc': eq_test_acc, 'errors': eq_test_err, 'total': len(test_targets)},
        }

        # Coordinate descent on simplex over temperature-calibrated Val probs
        w = list(equal_w)
        best_val_probs = _combine_probs_py(cal_val_list, w, mode=mode)
        best_nll, best_acc, best_err = _eval_probs_metrics_py(best_val_probs, val_targets)
        best_key = (best_nll, -best_acc)

        if m_count > 1:
            for step in (0.20, 0.10, 0.05, 0.02, 0.01):
                improved = True
                while improved:
                    improved = False
                    for i in range(m_count):
                        for j in range(m_count):
                            if i == j or w[j] + 1e-9 < step:
                                continue
                            cand_w = list(w)
                            cand_w[i] = round(cand_w[i] + step, 6)
                            cand_w[j] = round(max(0.0, cand_w[j] - step), 6)
                            s = sum(cand_w)
                            cand_w = [cw / s for cw in cand_w]
                            c_probs = _combine_probs_py(cal_val_list, cand_w, mode=mode)
                            c_nll, c_acc, c_err = _eval_probs_metrics_py(c_probs, val_targets)
                            c_key = (c_nll, -c_acc)
                            if c_key[0] < best_key[0] - 1e-9 or (abs(c_key[0] - best_key[0]) <= 1e-9 and c_key[1] < best_key[1]):
                                w = cand_w
                                best_nll, best_acc, best_err = c_nll, c_acc, c_err
                                best_key = c_key
                                improved = True

        opt_test_probs = _combine_probs_py(cal_test_list, w, mode=mode)
        opt_test_nll, opt_test_acc, opt_test_err = _eval_probs_metrics_py(opt_test_probs, test_targets)
        results[f'{tta_label} | {mode_label} (Val-Opt)'] = {
            'mode': mode,
            'weights': {n: round(val, 4) for n, val in zip(model_names, w)},
            'temperatures': {n: round(t, 3) for n, t in zip(model_names, temps)},
            'val': {'nll': best_nll, 'acc': best_acc, 'errors': best_err, 'total': len(val_targets)},
            'test': {'nll': opt_test_nll, 'acc': opt_test_acc, 'errors': opt_test_err, 'total': len(test_targets)},
        }

    # Select best method strictly on Validation
    best_method = min(
        results.keys(),
        key=lambda k: (results[k]['val']['nll'], -results[k]['val']['acc']),
    )
    best_entry = results[best_method]
    return {
        'tta_label': tta_label,
        'temperatures': {n: round(t, 3) for n, t in zip(model_names, temps)},
        'methods': results,
        'best_val_method': best_method,
        'weights': best_entry['weights'],
        'best_val_result': {'method': best_method, **best_entry['val']},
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
    import torch
    inv_t = 1.0 / max(1e-6, float(temp))
    scaled = probs.clamp(min=1e-12).pow(inv_t)
    return scaled / scaled.sum(dim=-1, keepdim=True)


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


def optimize_with_torch(
    val_probs_tensors: list[Any],
    y_valid,
    test_probs_tensors: list[Any],
    y_test,
    model_names: list[str],
    tta_label: str,
) -> dict[str, Any]:
    import torch

    m_count = len(val_probs_tensors)
    temps: list[float] = []
    cal_val: list[Any] = []
    cal_test: list[Any] = []

    for m in range(m_count):
        best_t = 1.0
        best_score = (float('inf'), 0.0)
        for i in range(31):
            t = round(0.50 + 0.05 * i, 2)
            cand = _apply_temp_tensor(val_probs_tensors[m], t)
            nll, acc, _ = _eval_tensor(cand, y_valid)
            sc = (nll, -acc)
            if sc < best_score:
                best_score = sc
                best_t = t
        for d in range(-4, 5):
            t = round(max(0.50, min(2.00, best_t + 0.01 * d)), 2)
            cand = _apply_temp_tensor(val_probs_tensors[m], t)
            nll, acc, _ = _eval_tensor(cand, y_valid)
            sc = (nll, -acc)
            if sc < best_score:
                best_score = sc
                best_t = t
        temps.append(best_t)
        cal_val.append(_apply_temp_tensor(val_probs_tensors[m], best_t))
        cal_test.append(_apply_temp_tensor(test_probs_tensors[m], best_t))

    raw_val_stack = torch.stack([p.float() for p in val_probs_tensors], dim=0)
    raw_test_stack = torch.stack([p.float() for p in test_probs_tensors], dim=0)
    cal_val_stack = torch.stack(cal_val, dim=0)
    cal_test_stack = torch.stack(cal_test, dim=0)

    results: dict[str, Any] = {}
    equal_w = [1.0 / m_count] * m_count

    for mode, mode_label in (('arith', '確率平均'), ('poe', '対数確率融合')):
        eq_val_nll, eq_val_acc, eq_val_err = _eval_tensor(_combine_tensors(raw_val_stack, equal_w, mode), y_valid)
        eq_test_nll, eq_test_acc, eq_test_err = _eval_tensor(_combine_tensors(raw_test_stack, equal_w, mode), y_test)
        results[f'{tta_label} | {mode_label} (Equal)'] = {
            'mode': mode,
            'weights': {n: round(val, 4) for n, val in zip(model_names, equal_w)},
            'temperatures': {n: 1.0 for n in model_names},
            'val': {'nll': eq_val_nll, 'acc': eq_val_acc, 'errors': eq_val_err, 'total': int(y_valid.numel())},
            'test': {'nll': eq_test_nll, 'acc': eq_test_acc, 'errors': eq_test_err, 'total': int(y_test.numel())},
        }

        w = list(equal_w)
        best_nll, best_acc, best_err = _eval_tensor(_combine_tensors(cal_val_stack, w, mode), y_valid)
        if m_count > 1:
            for step in (0.20, 0.10, 0.05, 0.02, 0.01):
                improved = True
                while improved:
                    improved = False
                    for i in range(m_count):
                        for j in range(m_count):
                            if i == j or w[j] + 1e-9 < step:
                                continue
                            cand_w = list(w)
                            cand_w[i] = round(cand_w[i] + step, 6)
                            cand_w[j] = round(max(0.0, cand_w[j] - step), 6)
                            s = sum(cand_w)
                            cand_w = [cw / s for cw in cand_w]
                            c_nll, c_acc, c_err = _eval_tensor(_combine_tensors(cal_val_stack, cand_w, mode), y_valid)
                            if (c_nll < best_nll - 1e-9) or (abs(c_nll - best_nll) <= 1e-9 and c_acc > best_acc):
                                w = cand_w
                                best_nll, best_acc, best_err = c_nll, c_acc, c_err
                                improved = True

        opt_test_nll, opt_test_acc, opt_test_err = _eval_tensor(_combine_tensors(cal_test_stack, w, mode), y_test)
        results[f'{tta_label} | {mode_label} (Val-Opt)'] = {
            'mode': mode,
            'weights': {n: round(val, 4) for n, val in zip(model_names, w)},
            'temperatures': {n: round(t, 3) for n, t in zip(model_names, temps)},
            'val': {'nll': best_nll, 'acc': best_acc, 'errors': best_err, 'total': int(y_valid.numel())},
            'test': {'nll': opt_test_nll, 'acc': opt_test_acc, 'errors': opt_test_err, 'total': int(y_test.numel())},
        }

    best_method = min(
        results.keys(),
        key=lambda k: (results[k]['val']['nll'], -results[k]['val']['acc']),
    )
    best_entry = results[best_method]
    return {
        'tta_label': tta_label,
        'temperatures': {n: round(t, 3) for n, t in zip(model_names, temps)},
        'methods': results,
        'best_val_method': best_method,
        'weights': best_entry['weights'],
        'best_val_result': {'method': best_method, **best_entry['val']},
        'best_test_result': {'method': best_method, **best_entry['test']},
    }


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def main() -> int:
    parser = argparse.ArgumentParser(description='Leak-free Val-only CIFAR-10 ensemble optimizer')
    default_ckpt = (
        '/content/persistent/checkpoints_v4_998'
        if os.path.isdir('/content/persistent/checkpoints_v4_998')
        else './checkpoints_v4_998'
    )
    parser.add_argument('--ckpt-dir', default=default_ckpt, help='Checkpoint directory containing *_val_eval.pt / *_test_eval.pt')
    parser.add_argument('--data-dir', default='', help='Optional CIFAR-10 root directory')
    parser.add_argument('--out', default='', help='Output JSON path (default: <ckpt-dir>/ensemble_opt_summary.json)')
    args = parser.parse_args()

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

    opt_8v = optimize_with_torch(val_tta8_list, y_valid, test_tta8_list, y_test, model_names, '8-View Multi-Scale TTA')
    by_tta: dict[str, Any] = {'8-View Multi-Scale TTA': opt_8v}
    if len(val_tta2_list) == len(model_names):
        by_tta['2-View HFlip TTA'] = optimize_with_torch(
            val_tta2_list, y_valid, test_tta2_list, y_test, model_names, '2-View HFlip TTA'
        )

    best_tta_key = min(
        by_tta.keys(),
        key=lambda k: (by_tta[k]['best_val_result']['nll'], -by_tta[k]['best_val_result']['acc']),
    )
    overall_best = by_tta[best_tta_key]

    summary = {
        'generated_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'models': model_names,
        'test_eval_sources': used_test_sources,
        'best_tta': best_tta_key,
        'weights': overall_best['weights'],
        'temperatures': overall_best['temperatures'],
        'best_val_result': overall_best['best_val_result'],
        'best_test_result': overall_best['best_test_result'],
        'by_tta': by_tta,
    }

    out_path = Path(args.out) if args.out else (ckpt_dir / 'ensemble_opt_summary.json')
    _atomic_write_json(out_path, summary)

    vt = overall_best['best_val_result']
    tt = overall_best['best_test_result']
    print(f"[Ensemble Opt OK] Models={model_names} | Selected={tt['method']}")
    print(f"  Weights     : {summary['weights']}")
    print(f"  Temperatures: {summary['temperatures']}")
    print(f"  Val         : {vt['acc']*100:.2f}% (err={vt['errors']}/{vt['total']}, NLL={vt['nll']:.4f})")
    print(f"  Test        : {tt['acc']*100:.2f}% (err={tt['errors']}/{tt['total']}, NLL={tt['nll']:.4f})")
    print(f"  Saved       : {out_path}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
