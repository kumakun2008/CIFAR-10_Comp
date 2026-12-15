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
    'start_phase2',
    'optimize_ensemble',
    'retrain_models',
    'start_phase1',
    'wait',
    'done',
})

MODEL_KEY_MAP = {
    'DINOv2-L': 'dinov2',
    'dinov2_large_336': 'dinov2',
    'EVA-02-L': 'eva02',
    'eva02_large_336': 'eva02',
    'SigLIP2-SO400M': 'siglip2',
    'siglip2_so400m_336': 'siglip2',
    'ConvNeXt-L': 'convnext',
    'convnext_large_336': 'convnext',
}


def _best_entry(summary_map: dict[str, Any] | None) -> tuple[str | None, dict[str, Any] | None]:
    if not isinstance(summary_map, dict) or not summary_map:
        return None, None
    best_k = None
    best_v = None
    best_score = (-1.0, float('-inf'))
    for k, v in summary_map.items():
        if not isinstance(v, dict) or 'acc' not in v:
            continue
        acc = float(v.get('acc', 0.0))
        nll = float(v.get('nll', 999.0))
        score = (acc, -nll)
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
        'dinov2_large_336': 'DINOv2-L',
        'dinov2': 'DINOv2-L',
        'eva02_large_336': 'EVA-02-L',
        'eva02': 'EVA-02-L',
        'siglip2_so400m_336': 'SigLIP2-SO400M',
        'siglip2': 'SigLIP2-SO400M',
        'convnext_large_336': 'ConvNeXt-L',
        'convnext': 'ConvNeXt-L',
    }
    for k, v in raw_histories.items():
        if not isinstance(v, dict):
            continue
        clean = k.replace('_val_history.json', '').replace('_val_history', '')
        label = name_aliases.get(clean, clean)
        out[label] = v
    return out


def build_deterministic_analysis(metrics_bundle: dict[str, Any]) -> dict[str, Any]:
    """Generate deterministic structured analysis and Japanese Markdown report from GCS/local metrics."""
    now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
    live_status = metrics_bundle.get('live_status') or {}
    train_status = metrics_bundle.get('train_status') or (live_status.get('train_status') or {})
    final_summary = metrics_bundle.get('final_summary') or live_status.get('final_summary') or {}
    ensemble_opt = metrics_bundle.get('ensemble_opt_summary') or {}
    val_histories = _normalize_histories(metrics_bundle.get('val_histories'))
    log_tail = metrics_bundle.get('log_tail') or live_status.get('log_tail') or []

    val_ens = final_summary.get('val_ensemble') or {}
    test_ens = final_summary.get('test_ensemble') or {}
    single_test = final_summary.get('single_model_test') or {}
    per_class_errs = final_summary.get('per_class_val_errors') or {}

    best_val_key, best_val = _best_entry(val_ens)
    best_test_key, best_test = _best_entry(test_ens)

    val_to_test_delta = None
    if best_val and best_test:
        val_to_test_delta = round((float(best_test['acc']) - float(best_val['acc'])) * 100.0, 4)

    # Single-model ranking (from Test if available, else Val histories)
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
            float(x['test_8v_acc'] or x['val_best_acc'] or 0.0),
            -float(x['test_8v_nll'] or x['val_best_loss'] or 999.0),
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

    # Determine status & next action deterministically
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

    if not final_summary:
        if is_running or t_state in ('running', 'initializing') or has_any_ckpt:
            recommended_action = 'wait'
            cur_model = train_status.get('current_model') or '-'
            cur_ep = train_status.get('current_epoch') or 0
            tot_ep = train_status.get('total_epochs') or 7
            action_reason = (
                f'現在学習または検証が進行中（または再開可能チェックポイントあり）です '
                f'(state={t_state}, phase={train_status.get("phase", "-")}, model={cur_model} {cur_ep}/{tot_ep})。'
                f'完了後に自動で結果が確定します。'
            )
            next_experiments.append({
                'action': 'wait',
                'title': '現行ジョブ完了待機',
                'expected_gain': 'Phase 1 完了後に 4 モデルアンサンブル Val/Test 評価を取得',
                'rationale': action_reason,
            })
        else:
            recommended_action = 'start_phase1'
            action_reason = 'まだ完了済み学習結果（final_summary.json）および進行中チェックポイントがありません。まず Phase 1（45k/5k 検証）を起動してください。'
            next_experiments.append({
                'action': 'start_phase1',
                'title': 'Phase 1 (45k/5k) 学習開始',
                'expected_gain': 'リークなし 4 モデルベースライン（99.6〜99.8% 帯）を構築',
                'rationale': action_reason,
            })
    elif final_summary.get('run_phase2_full_train') is False:
        recommended_action = 'start_phase2'
        action_reason = (
            '現在は Phase 1（45,000 枚学習）モデルで最終評価されています。Phase 1 のチェックポイントと評価キャッシュは自動スキップされるため、'
            '全 50,000 枚を使う Phase 2 再学習を追加実行すると学習データ約 +11% 増により +0.05〜+0.15% の精度向上が期待できます。'
        )
        next_experiments.append({
            'action': 'start_phase2',
            'title': 'Phase 2 全量 50,000 枚ファインチューニング追加実行',
            'expected_gain': '+0.05% 〜 +0.15% Test Acc（全 50k データ活用）',
            'rationale': action_reason,
        })
        next_experiments.append({
            'action': 'optimize_ensemble',
            'title': 'Val-Only アンサンブル重み＆温度スケーリング最適化',
            'expected_gain': 'NLL 低減 + 誤分類 1〜4 枚削減（テストリーク 0）',
            'rationale': '4 モデルのキャリブレーション差と得意クラス差を 5,000 枚 Val のみで最適重み付けします。',
        })
    elif not ensemble_opt:
        recommended_action = 'optimize_ensemble'
        action_reason = (
            'Phase 2（50,000 枚）までの学習が完了していますが、検証データ（5,000 枚）に基づくリークなし重み・温度スケーリング最適化が未実行です。'
            '学習なし・数秒〜数十秒の推論キャッシュ計算のみで NLL 改善と誤分類削減を狙えます。'
        )
        next_experiments.append({
            'action': 'optimize_ensemble',
            'title': 'Val-Only アンサンブル重み＆温度最適化（optimize_ensemble.py）',
            'expected_gain': 'Test NLL 改善 & 誤分類数削減（再学習コスト 0）',
            'rationale': action_reason,
        })
    else:
        recommended_action = 'done'
        action_reason = 'Phase 1・Phase 2・Val-Only アンサンブル最適化まで全工程が完了しています。'
        # Check if any model significantly trails in test accuracy
        if len(model_comparison) >= 2:
            top_acc = float(model_comparison[0].get('test_8v_acc') or 0.0)
            weak_models = [
                m for m in model_comparison
                if m.get('test_8v_acc') is not None and (top_acc - float(m['test_8v_acc'])) >= 0.005
            ]
            if weak_models:
                next_experiments.append({
                    'action': 'retrain_models',
                    'title': f"下位モデル ({', '.join(m['model'] for m in weak_models)}) の個別確認・再学習",
                    'expected_gain': '弱点モデルの底上げによるアンサンブル多様性改善',
                    'rationale': 'トップモデルとの差が 0.5% 以上開いているモデルが存在します。',
                })

    # Headline text
    if best_test:
        headline = (
            f"最高 Test 精度 {best_test['acc']*100:.2f}% "
            f"({best_test.get('correct')}/{best_test.get('total')}, 誤分類 {best_test.get('errors')} 枚, NLL={best_test['nll']:.4f}) "
            f"[{best_test_key}]"
        )
    elif model_comparison:
        top_m = model_comparison[0]
        va = top_m.get('val_best_acc')
        headline = (
            f"学習進行中 / Val 暫定トップ: {top_m['model']} "
            f"({va*100:.2f}% @ Ep {top_m.get('val_best_epoch')})"
            if va is not None else '学習データ収集中'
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
