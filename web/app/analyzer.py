#!/usr/bin/env python3
"""
Pure-stdlib CIFAR-10 Error Analyzer & Next-Experiment Recommender (Deterministic + Gemini API).

Designed so `web/` remains 100% self-contained for Cloud Run while `scripts/gemini_analyzer.py`
and `scripts/gcp_agent_daemon.py` share the exact same logic.
"""

from __future__ import annotations

import datetime
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

ALLOWED_ACTIONS = frozenset({
    'run_stage0',
    'run_stage1',
    'run_stage2',
    'run_stage3',
    'run_stage4',
    'run_stage5',
    'start_phase2',
    'optimize_ensemble',
    'retrain_models',
    'start_phase1',
    'wait',
    'done',
})

MODEL_KEY_MAP = {
    'DINOv3-L': 'dinov3',
    'dinov3_large': 'dinov3',
    'v5_dinov3': 'dinov3',
    'DINOv2-L': 'dinov2',
    'dinov2_large_336': 'dinov2',
    'v5_dinov2': 'dinov2',
    'EVA-02-L': 'eva02',
    'eva02_large_336': 'eva02',
    'v5_eva02': 'eva02',
    'SigLIP2-SO400M': 'siglip2',
    'siglip2_so400m_336': 'siglip2',
    'v5_siglip2': 'siglip2',
    'ConvNeXt-L': 'convnext',
    'convnext_large_336': 'convnext',
    'v5_convnext': 'convnext',
}


def _best_entry(summary_map: dict[str, Any] | None) -> tuple[str | None, dict[str, Any] | None]:
    if not isinstance(summary_map, dict) or not summary_map:
        return None, None
    best_k = None
    best_v = None
    best_score = (float('-inf'), -1.0)
    for k, v in summary_map.items():
        if not isinstance(v, dict) or 'acc' not in v:
            continue
        acc = float(v.get('acc') or 0.0)
        nll = float(v.get('nll') if v.get('nll') is not None else 999.0)
        # NLL-primary selection (Spec Section 2.6 & Section 5)
        score = (-nll, acc)
        if score > best_score:
            best_score = score
            best_k = k
            best_v = v
    return best_k, best_v


def _normalize_histories(raw_histories: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    if not isinstance(raw_histories, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    name_aliases = {
        'v5_dinov3': 'DINOv3-L',
        'dinov3_large': 'DINOv3-L',
        'dinov3': 'DINOv3-L',
        'v5_dinov2': 'DINOv2-L',
        'dinov2_large_336': 'DINOv2-L',
        'dinov2': 'DINOv2-L',
        'v5_eva02': 'EVA-02-L',
        'eva02_large_336': 'EVA-02-L',
        'eva02': 'EVA-02-L',
        'v5_siglip2': 'SigLIP2-SO400M',
        'siglip2_so400m_336': 'SigLIP2-SO400M',
        'siglip2': 'SigLIP2-SO400M',
        'v5_convnext': 'ConvNeXt-L',
        'convnext_large_336': 'ConvNeXt-L',
        'convnext': 'ConvNeXt-L',
    }
    for k, v in raw_histories.items():
        if not isinstance(v, dict):
            continue
        clean = k.replace('_val_history.json', '').replace('_val_history', '').replace('_history.json', '').replace('_history', '')
        label = name_aliases.get(clean, clean)
        if label not in out or k.startswith('v5_'):
            out[label] = v
    return out


def build_deterministic_analysis(metrics_bundle: dict[str, Any]) -> dict[str, Any]:
    """Generate deterministic structured analysis and Japanese Markdown report from GCS/local metrics."""
    now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
    live_status = metrics_bundle.get('live_status') or {}
    train_status = metrics_bundle.get('train_status') or (live_status.get('train_status') or {})
    final_summary = metrics_bundle.get('final_summary') or live_status.get('final_summary') or {}
    ensemble_opt = metrics_bundle.get('ensemble_opt_summary') or {}
    v5_frozen = metrics_bundle.get('v5_frozen_ensemble') or {}
    v5_stage5 = metrics_bundle.get('v5_stage5_report') or {}
    val_histories = _normalize_histories(metrics_bundle.get('val_histories'))
    log_tail = metrics_bundle.get('log_tail') or live_status.get('log_tail') or []

    val_ens = final_summary.get('val_ensemble') or {}
    test_ens = final_summary.get('test_ensemble') or {}
    single_test = final_summary.get('single_model_test') or v5_stage5.get('single_model_test') or {}
    per_class_errs = final_summary.get('per_class_val_errors') or {}

    best_val_key, best_val = _best_entry(val_ens)
    if best_val is None and isinstance(ensemble_opt.get('best_oof_val_result'), dict):
        best_val = ensemble_opt['best_oof_val_result']
        best_val_key = best_val.get('method', 'Nested-CV OOF')
    best_test_key, best_test = _best_entry(test_ens)
    if best_test is None and isinstance(v5_stage5.get('test_result'), dict):
        best_test = v5_stage5['test_result']
        best_test_key = best_test.get('method', 'Stage 5 Sealed Test')

    val_to_test_delta = None
    if best_val and best_test and best_val.get('acc') is not None and best_test.get('acc') is not None:
        val_to_test_delta = round((float(best_test['acc']) - float(best_val['acc'])) * 100.0, 4)

    # Single-model ranking (NLL-primary from OOF/Val or Test if Stage 5 finished)
    model_comparison: list[dict[str, Any]] = []
    all_model_names = list(dict.fromkeys(list(single_test.keys()) + list(val_histories.keys())))
    for mname in all_model_names:
        st_m = single_test.get(mname) or {}
        vh_m = val_histories.get(mname) or {}
        hist = vh_m.get('history') or {}
        best_val_acc = vh_m.get('best_valid_acc')
        best_val_loss = vh_m.get('best_valid_loss')
        best_ep = vh_m.get('best_epoch')
        v_losses = hist.get('valid_loss') or []
        v_accs = hist.get('valid_acc') or []
        last_val_acc = v_accs[-1] if v_accs else None
        last_val_loss = v_losses[-1] if v_losses else None
        entry = {
            'model': mname,
            'key': MODEL_KEY_MAP.get(mname, mname.lower()),
            'val_best_acc': best_val_acc,
            'val_best_loss': best_val_loss,
            'val_best_epoch': best_ep,
            'val_last_acc': last_val_acc,
            'val_last_loss': last_val_loss,
            'test_1v_acc': st_m.get('single_acc'),
            'test_1v_nll': st_m.get('single_nll'),
            'test_2v_acc': st_m.get('tta2_acc'),
            'test_2v_nll': st_m.get('tta2_nll'),
            'test_8v_acc': st_m.get('tta8_acc'),
            'test_8v_nll': st_m.get('tta8_nll'),
        }
        model_comparison.append(entry)

    model_comparison.sort(
        key=lambda x: (
            -float(x['test_2v_nll'] or x['test_8v_nll'] or x['val_best_loss'] or 999.0),
            float(x['test_2v_acc'] or x['test_8v_acc'] or x['val_best_acc'] or 0.0),
        ),
        reverse=True,
    )

    # Weak classes sorted by validation error count
    weak_classes: list[dict[str, Any]] = []
    total_val_errs = sum(int(v) for v in per_class_errs.values()) if per_class_errs else 0
    for cls_name, err_cnt in sorted(per_class_errs.items(), key=lambda kv: (-int(kv[1]), kv[0])):
        cnt = int(err_cnt)
        share_pct = round((cnt * 100.0 / total_val_errs), 2) if total_val_errs > 0 else 0.0
        weak_classes.append({
            'class_name': cls_name,
            'errors': cnt,
            'share_of_errors_pct': share_pct,
        })

    # Determine status & next action deterministically (Zero Test Leakage)
    is_running = bool(live_status.get('running'))
    t_state = train_status.get('state', 'unknown')
    ckpts = live_status.get('checkpoints') or []
    has_any_ckpt = any(
        isinstance(c, dict) and (c.get('phase1') not in (None, '未着手') or c.get('phase2') not in (None, '未着手'))
        for c in ckpts
    ) or bool(val_histories)

    recommended_action = 'done'
    recommended_params: dict[str, Any] = {}
    action_reason = ''
    next_experiments: list[dict[str, Any]] = []

    if is_running or t_state in ('running', 'initializing'):
        recommended_action = 'wait'
        cur_model = train_status.get('current_model') or '-'
        cur_ep = train_status.get('current_epoch') or 0
        tot_ep = train_status.get('total_epochs') or 10
        action_reason = (
            f'現在学習または検証が進行中です '
            f'(state={t_state}, phase={train_status.get("phase", "-")}, model={cur_model} {cur_ep}/{tot_ep})。'
        )
        next_experiments.append({
            'action': 'wait',
            'title': '現行ジョブ完了待機',
            'expected_gain': '実行中ステージの完了後に NLL/OOF ゲートを自動判定',
            'rationale': action_reason,
        })
    elif v5_frozen and not (best_test or v5_stage5):
        recommended_action = 'run_stage5'
        recommended_params = {'confirm_final_test': True}
        action_reason = (
            'Stage 4 で融合重み・温度（v5_frozen_ensemble.json）が凍結済みです。'
            'Stage 5（--confirm-final-test）を 1 回のみ実行して最終 Test 精度を確定できます。'
        )
        next_experiments.append({
            'action': 'run_stage5',
            'title': 'Stage 5 封印済み Test セット 1 回評価',
            'expected_gain': '目標 Test Accuracy > 99.80%（誤分類 ≤ 20 枚）の最終確認',
            'rationale': action_reason,
        })
    elif not final_summary and not ensemble_opt:
        if has_any_ckpt:
            recommended_action = 'optimize_ensemble'
            action_reason = '学習済みチェックポイント/履歴が存在します。まず Val/OOF ベースの Nested CV 重み最適化を実行してください。'
            next_experiments.append({
                'action': 'optimize_ensemble',
                'title': 'Val/OOF Nested CV アンサンブル最適化',
                'expected_gain': 'テストリーク 0 で NLL 最小化の温度・重みを決定',
                'rationale': action_reason,
            })
        else:
            recommended_action = 'run_stage1'
            action_reason = 'まだ v5 学習履歴がありません。まず Stage 0（解像度整合検証）または Stage 1（新レシピ検証）を起動してください。'
            next_experiments.append({
                'action': 'run_stage1',
                'title': 'Stage 1 新レシピ検証 (EVA-02-L / ConvNeXt-L)',
                'expected_gain': '32px 空間増強 + Clean-Tail + Warmup EMA の単体ベースライン更新',
                'rationale': action_reason,
            })
    elif final_summary.get('run_phase2_full_train') is False and not v5_frozen:
        recommended_action = 'start_phase2'
        action_reason = (
            'Phase 1（45,000 枚）のみ完了しています。5-Fold OOF / 50,000 枚全量学習へ進むことで精度向上が期待できます。'
        )
        next_experiments.append({
            'action': 'start_phase2',
            'title': 'Stage 4 50,000 枚 OOF/全量学習 & 凍結',
            'expected_gain': '全 50k データ活用 + Nested-CV 温度・重み確定',
            'rationale': action_reason,
        })
    elif not ensemble_opt:
        recommended_action = 'optimize_ensemble'
        action_reason = 'Nested 5-Fold CV による単体温度校正＆重み最適化が未実行です（テストリーク 0）。'
        next_experiments.append({
            'action': 'optimize_ensemble',
            'title': 'Val/OOF アンサンブル重み＆温度最適化（optimize_ensemble.py）',
            'expected_gain': 'OOF/Val NLL 改善 & 重み 0 自動除外',
            'rationale': action_reason,
        })
    else:
        recommended_action = 'done'
        action_reason = '評価・最適化・最終テスト工程が完了しています。'

    # Headline text
    if best_test:
        headline = (
            f"最高 Test 精度 {best_test['acc']*100:.2f}% "
            f"({best_test.get('correct')}/{best_test.get('total')}, 誤分類 {best_test.get('errors')} 枚, NLL={best_test['nll']:.4f}) "
            f"[{best_test_key}]"
        )
    elif ensemble_opt and isinstance(ensemble_opt.get('best_oof_val_result'), dict):
        ov = ensemble_opt['best_oof_val_result']
        headline = (
            f"Test 封印中 | OOF/Val NLL {ov.get('nll', 0):.4f} · Acc {ov.get('acc', 0)*100:.2f}% "
            f"(err={ov.get('errors')}/{ov.get('total')})"
        )
    elif model_comparison:
        top_m = model_comparison[0]
        va = top_m.get('val_best_acc')
        vn = top_m.get('val_best_loss')
        headline = (
            f"Val 暫定トップ: {top_m['model']} "
            f"(NLL {vn:.4f}, {va*100:.2f}% @ Ep {top_m.get('val_best_epoch')})"
            if va is not None and vn is not None else '学習データ収集中'
        )
    else:
        headline = f'ステータス: {t_state} (phase={train_status.get("phase", "-")})'

    metrics_overview = {
        'run_phase2_full_train': final_summary.get('run_phase2_full_train'),
        'best_val_method': best_val_key,
        'best_val': best_val,
        'best_test_method': best_test_key,
        'best_test': best_test,
        'val_to_test_delta_pct': val_to_test_delta,
        'total_val_errors': total_val_errs,
        'ensemble_opt_summary': ensemble_opt or None,
    }

    # Build Japanese Markdown report
    md_lines = [
        '# CIFAR-10 実験・誤差分析レポート（自動生成）',
        '',
        f'- **生成時刻 (UTC)**: `{now_iso}`',
        f'- **サマリー**: {headline}',
        f'- **推奨次アクション**: `{recommended_action}` — {action_reason}',
        '',
    ]

    if best_val or best_test:
        md_lines.extend(['## 1. アンサンブル精度サマリー', ''])
        if best_val:
            md_lines.append(
                f"- **Phase 1 Val 最良 ({best_val_key})**: "
                f"`{best_val['acc']*100:.2f}%` ({best_val.get('correct')}/{best_val.get('total')}, "
                f"誤分類 `{best_val.get('errors')}` 枚, NLL `{best_val['nll']:.4f}`)"
            )
        if best_test:
            md_lines.append(
                f"- **Final Test 最良 ({best_test_key})**: "
                f"`{best_test['acc']*100:.2f}%` ({best_test.get('correct')}/{best_test.get('total')}, "
                f"誤分類 `{best_test.get('errors')}` 枚, NLL `{best_test['nll']:.4f}`)"
            )
        if val_to_test_delta is not None:
            md_lines.append(f"- **Val → Test 差分**: `{val_to_test_delta:+.2f} pt`")
        md_lines.append('')

    if ensemble_opt:
        opt_test = ensemble_opt.get('best_test_result') or {}
        if opt_test:
            md_lines.extend([
                '### Val-Only 最適化アンサンブル結果',
                f"- 方式: `{opt_test.get('method', '-')}` | "
                f"Test Acc: `{opt_test.get('acc', 0)*100:.2f}%` "
                f"(誤分類 `{opt_test.get('errors', '-')}` 枚, NLL `{opt_test.get('nll', 0):.4f}`)",
                f"- 重み: `{json.dumps(ensemble_opt.get('weights', {}), ensure_ascii=False)}`",
                '',
            ])

    if model_comparison:
        md_lines.extend([
            '## 2. モデル別比較',
            '',
            '| モデル | Val Best Acc | Test 1-View | Test 2-View TTA | Test 8-View TTA | Test 8v NLL |',
            '| --- | ---: | ---: | ---: | ---: | ---: |',
        ])
        for m in model_comparison:
            vb = f"{m['val_best_acc']*100:.2f}%" if m['val_best_acc'] is not None else '-'
            t1 = f"{m['test_1v_acc']*100:.2f}%" if m['test_1v_acc'] is not None else '-'
            t2 = f"{m['test_2v_acc']*100:.2f}%" if m['test_2v_acc'] is not None else '-'
            t8 = f"{m['test_8v_acc']*100:.2f}%" if m['test_8v_acc'] is not None else '-'
            n8 = f"{m['test_8v_nll']:.4f}" if m['test_8v_nll'] is not None else '-'
            md_lines.append(f"| {m['model']} | {vb} | {t1} | {t2} | {t8} | {n8} |")
        md_lines.append('')

    if weak_classes:
        md_lines.extend([
            f'## 3. 検証データ（5,000 枚）クラス別誤分類分析（計 {total_val_errs} 枚）',
            '',
            '| クラス | 誤分類数 | 誤分類全体比 |',
            '| --- | ---: | ---: |',
        ])
        for wc in weak_classes:
            md_lines.append(f"| `{wc['class_name']}` | {wc['errors']} | {wc['share_of_errors_pct']:.1f}% |")
        top_pairs = ', '.join(f"`{w['class_name']}` ({w['errors']}枚)" for w in weak_classes[:3])
        md_lines.extend(['', f'- 上位誤分類クラス: {top_pairs}（`cat`/`dog` や `deer`/`horse`/`bird`、乗り物系の細粒度混同に注意）', ''])

    if next_experiments:
        md_lines.extend(['## 4. 次の実験・改善アクション提案', ''])
        for idx, exp in enumerate(next_experiments, 1):
            md_lines.append(f"{idx}. **{exp['title']}** (`{exp['action']}`)")
            md_lines.append(f"   - 期待効果: {exp['expected_gain']}")
            md_lines.append(f"   - 根拠: {exp['rationale']}")
        md_lines.append('')

    if log_tail:
        md_lines.extend(['## 5. 最新ログ抜粋（末尾）', '```text', *[str(x) for x in log_tail[-10:]], '```', ''])

    return {
        'generated_at': now_iso,
        'source': 'deterministic',
        'headline': headline,
        'metrics_overview': metrics_overview,
        'model_comparison': model_comparison,
        'weak_classes': weak_classes,
        'recommended_action': recommended_action,
        'recommended_params': recommended_params,
        'action_reason': action_reason,
        'next_experiments': next_experiments,
        'markdown': '\n'.join(md_lines),
    }


def run_gemini_analysis(
    metrics_bundle: dict[str, Any],
    api_key: str = '',
    model: str = '',
    timeout: int = 45,
) -> dict[str, Any]:
    """Build deterministic analysis, then enrich with Gemini API if api_key is configured."""
    base = build_deterministic_analysis(metrics_bundle)
    key = (api_key or os.environ.get('GEMINI_API_KEY', '')).strip()
    if not key:
        return base

    model_name = (model or os.environ.get('GEMINI_MODEL', 'gemini-2.5-flash')).strip()
    compact_context = {
        'headline': base['headline'],
        'metrics_overview': base['metrics_overview'],
        'model_comparison': base['model_comparison'],
        'weak_classes': base['weak_classes'],
        'deterministic_recommendation': {
            'recommended_action': base['recommended_action'],
            'action_reason': base['action_reason'],
        },
        'train_status': (metrics_bundle.get('train_status') or {}),
        'log_tail': (metrics_bundle.get('log_tail') or [])[-15:],
    }

    prompt = (
        "あなたは CIFAR-10 画像分類コンペティションの ML 実験リサーチリードです。\n"
        "以下の実測メトリクス JSON を分析し、テストデータへのリークなし（Val のみで判断）で、"
        "日本語で具体的・実践的な誤差分析と次の一手を作成してください。\n\n"
        "出力は必ず以下の JSON スキーマに厳密に従ってください:\n"
        "{\n"
        '  "summary": "全体の1〜2文要約",\n'
        '  "key_findings": ["箇条書き発見1", "発見2", "発見3"],\n'
        '  "weak_classes_analysis": "上位誤分類クラスの背景考察と対策",\n'
        '  "next_experiments": [{"action": "start_phase2|optimize_ensemble|retrain_models|start_phase1|wait|done", "title": "実験名", "expected_gain": "期待効果", "rationale": "理由"}],\n'
        '  "recommended_action": "start_phase2|optimize_ensemble|retrain_models|start_phase1|wait|done のいずれか1つ",\n'
        '  "recommended_params": {},\n'
        '  "markdown_report": "見出し付きの読みやすい日本語Markdownレポート"\n'
        "}\n\n"
        f"実験メトリクス:\n{json.dumps(compact_context, ensure_ascii=False, indent=2)}"
    )

    endpoint = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{urllib.parse.quote(model_name, safe='')}:generateContent?key={urllib.parse.quote(key, safe='')}"
    )
    payload = {
        'contents': [{'parts': [{'text': prompt}]}],
        'generationConfig': {
            'temperature': 0.2,
            'responseMimeType': 'application/json',
        },
    }

    try:
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode('utf-8'),
            headers={'Content-Type': 'application/json'},
            method='POST',
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = json.loads(resp.read().decode('utf-8'))

        candidates = raw.get('candidates') or []
        if not candidates:
            raise ValueError('Empty candidates in Gemini response')
        parts = (candidates[0].get('content') or {}).get('parts') or []
        text_out = ''.join(p.get('text', '') for p in parts).strip()
        if not text_out:
            raise ValueError('Empty text in Gemini response')
        parsed = json.loads(text_out)

        rec_action = parsed.get('recommended_action', base['recommended_action'])
        if rec_action not in ALLOWED_ACTIONS:
            rec_action = base['recommended_action']

        rec_params = parsed.get('recommended_params')
        if not isinstance(rec_params, dict):
            rec_params = base['recommended_params']

        next_exps = parsed.get('next_experiments')
        if isinstance(next_exps, list) and next_exps:
            sanitized_exps = []
            for item in next_exps:
                if isinstance(item, dict):
                    act = item.get('action', 'done')
                    if act not in ALLOWED_ACTIONS:
                        act = rec_action
                    sanitized_exps.append({
                        'action': act,
                        'title': str(item.get('title', act)),
                        'expected_gain': str(item.get('expected_gain', '')),
                        'rationale': str(item.get('rationale', '')),
                    })
            if sanitized_exps:
                base['next_experiments'] = sanitized_exps

        base['source'] = f'gemini:{model_name}'
        base['gemini_summary'] = parsed.get('summary') or base['headline']
        base['key_findings'] = parsed.get('key_findings') or []
        base['weak_classes_analysis'] = parsed.get('weak_classes_analysis') or ''
        base['recommended_action'] = rec_action
        base['recommended_params'] = rec_params
        if parsed.get('markdown_report'):
            base['markdown'] = str(parsed['markdown_report'])
        return base
    except Exception as e:
        base['gemini_error'] = f'{type(e).__name__}: {e}'
        return base
