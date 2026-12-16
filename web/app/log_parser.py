#!/usr/bin/env python3
"""
Real-time Log Parser, Heartbeat Liveness Classifier, and Safe Webhook Notifier
for CIFAR-10 Cloud Lab.

Uses Python standard library only so it runs identically in Cloud Run (`web/`)
and on the GCP controller VM (`scripts/gcp_agent_daemon.py`).
"""

from __future__ import annotations

import datetime
import ipaddress
import json
import re
import socket
import urllib.parse
import urllib.request
from typing import Any

MODEL_CANONICAL_NAMES: dict[str, tuple[str, str]] = {
    'dinov3': ('dinov3', 'DINOv3-L'),
    'dinov2': ('dinov2', 'DINOv2-L'),
    'eva02': ('eva02', 'EVA-02-L'),
    'eva-02': ('eva02', 'EVA-02-L'),
    'siglip': ('siglip2', 'SigLIP2-SO400M'),
    'siglip2': ('siglip2', 'SigLIP2-SO400M'),
    'convnext': ('convnext', 'ConvNeXt-L'),
}

_INTRA_EPOCH_RE = re.compile(
    r'\[(?P<model>[^\]]+?)\s+Ep\s+(?P<ep>\d+)/(?P<total_ep>\d+)'
    r'(?:\s+(?P<stage>LP|FT|Clean-Tail))?\s*\((?P<res>\d+)px\)\]\s+'
    r'(?P<step>\d+)/(?P<total_steps>\d+)\s+\((?P<pct>\d+)%\)\s+\|\s+'
    r'loss=(?P<loss>[0-9.]+)\s+\|\s+acc=(?P<acc>[0-9.]+)%'
)

_DONE_EPOCH_RE = re.compile(
    r'^\[(?P<model>[^\]]+)\]\s+Epoch:?\s+(?P<ep>\d+)/(?P<total_ep>\d+)\s+'
    r'\[(?P<res>\d+)px[^\]]*\](?:\s+\[(?P<tag>[^\]]+)\])?'
    r'(?:.*?(?:Time:\s*|\()(?P<time>\d+m\s*\d+s))?'
    r'(?:.*?Peak VRAM:\s*(?P<vram>[0-9.]+)\s*GB)?'
)

_TRAIN_LINE_RE = re.compile(
    r'Train Loss:\s*(?P<tloss>[0-9.]+)\s*\|\s*Train Acc:\s*(?P<tacc>[0-9.]+)%'
)

_VAL_LINE_RE = re.compile(
    r'Val\.\s*NLL\s*:\s*(?P<vnll>[0-9.]+)\s*\|\s*'
    r'Val\.\s*Acc\s*\((?P<vkind>EMA|Raw)\):\s*(?P<vacc>[0-9.]+)%'
)

_READY_RE = re.compile(r'===\s*(?:Phase\s*(?P<pnum>[12]).*?Ready:|(?P<v5_run>v5_\S+)\s+Ready:)\s*(?P<ready_model>.+?)\s*(?:\(|$)')
_SKIP_RE = re.compile(r'\[(?:Phase\s*(?P<pnum>[12])\s*)?Skip\]\s*(?P<skip_model>.+?):')
_RESUME_LOAD_RE = re.compile(
    r'\[(?:Phase\s*(?P<pnum>[12])\s*)?Resume\]\s*Loading\s+(?P<ckpt>\S+)\s+\((?P<size>[0-9.]+\s*GB)'
)
_RESUME_STAGE_RE = re.compile(
    r'\[Phase (?P<pnum>[12]) Resume\]\s*(?P<res_model>[^:]+):\s*'
    r'Stage=(?P<stage>\w+),\s*Epoch\s*(?P<ep>\d+)/(?P<total_ep>\d+)'
)
_EVAL_HEADER_RE = re.compile(r'^\[(?P<label>(?:DINOv3|DINOv2|EVA-02|SigLIP|ConvNeXt|v5_)[^\]]*)\](?!\s*Epoch:?)')
_EVAL_LINE_RE = re.compile(
    r'^\s*(?P<view>Single-View|2-View TTA|8-View TTA)\s+(?P<split>Val|Test)\s+NLL\s*:\s*(?P<nll>[0-9.]+)\s*\|\s*'
    r'(?:Val|Test)\s+Acc:\s*(?P<acc>[0-9.]+)%'
    r'(?:\s*\((?P<correct>\d+)/(?P<total>\d+),\s*誤分類\s*(?P<errors>\d+)\s*枚\))?'
)
_ENSEMBLE_HEADER_RE = re.compile(
    r'^===\s*(?P<n>\d+)-Model\s+(?P<split>Validation|Test)\s+Ensemble\s+\[(?P<tta>[^\]]+)\]\s*==='
)
_ERROR_ABORT_RE = re.compile(r'^\[Error\]\s*(?P<msg>Training aborted.*)$')

_PHASE_LABELS = {
    'load_data': 'データ読み込み中',
    'phase1_train': 'Phase 1 学習中 (45k/5k)',
    'phase1_eval': 'Phase 1 Val / TTA 評価中',
    'phase2_train': 'Phase 2 全量学習中 (50k)',
    'test_eval': '最終 Test 評価中 (10,000枚)',
    'stage0_init': 'Stage 0 初期化中',
    'stage0_load_data': 'Stage 0 訓練データ読込中',
    'stage0_eval': 'Stage 0 解像度 & TTA 検証中 (Test封印)',
    'stage0_done': 'Stage 0 完了',
    'stage1_init': 'Stage 1 初期化中',
    'stage1_load_data': 'Stage 1 訓練データ読込中',
    'stage1_train': 'Stage 1 単体レシピ検証中 (45k/5k)',
    'stage1_done': 'Stage 1 完了',
    'stage2_init': 'Stage 2 初期化中',
    'stage2_load_data': 'Stage 2 訓練データ読込中',
    'stage2_train': 'Stage 2 DINOv3 導入検証中 (45k/5k)',
    'stage2_done': 'Stage 2 完了',
    'stage3_init': 'Stage 3 初期化中',
    'stage3_load_data': 'Stage 3 訓練データ読込中',
    'stage3_cv': 'Stage 3 EVA-02 5-Fold CV 学習中',
    'stage3_done': 'Stage 3 完了',
    'stage4_init': 'Stage 4 初期化中',
    'stage4_load_data': 'Stage 4 訓練データ読込中',
    'stage4_train': 'Stage 4 異種モデル学習中',
    'stage4_cv': 'Stage 4 5-Fold CV 学習中',
    'stage4_val45k': 'Stage 4 Val整合用モデル学習中',
    'stage4_full50k': 'Stage 4 50k全量学習中',
    'stage4_optimize': 'Stage 4 Nested-CV 融合重み凍結中',
    'stage4_done': 'Stage 4 完了 (融合凍結済)',
    'stage5_init': 'Stage 5 初期化中',
    'stage5_test_eval': 'Stage 5 公式Test 1回評価中',
    'done': '全工程完了',
}


def _canonical_model(raw: str | None) -> tuple[str | None, str]:
    if not raw:
        return None, '-'
    s = raw.strip()
    low = s.lower()
    for token, (key, short_name) in MODEL_CANONICAL_NAMES.items():
        if token in low:
            return key, short_name
    clean = re.sub(r'-50k$', '', s)
    return clean.lower(), clean


def parse_timestamp_utc(ts_str: str | None) -> datetime.datetime | None:
    if not ts_str or not isinstance(ts_str, str):
        return None
    s = ts_str.strip()
    if not s:
        return None
    try:
        dt = datetime.datetime.strptime(s, '%Y-%m-%d %H:%M:%S')
        return dt.replace(tzinfo=datetime.timezone.utc)
    except ValueError:
        pass
    try:
        iso = s[:-1] + '+00:00' if s.endswith('Z') else s
        dt = datetime.datetime.fromisoformat(iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        return dt.astimezone(datetime.timezone.utc)
    except ValueError:
        return None


def parse_gpu_string(gpu_raw: str | None) -> dict[str, Any]:
    out: dict[str, Any] = {
        'raw': gpu_raw or '',
        'name': None,
        'short_name': None,
        'util_pct': None,
        'vram_used_mb': None,
        'vram_total_mb': None,
        'vram_used_gb': None,
        'vram_total_gb': None,
        'vram_pct': None,
        'temp_c': None,
    }
    if not gpu_raw or not isinstance(gpu_raw, str):
        return out
    parts = [p.strip() for p in gpu_raw.split(',')]
    if parts:
        out['name'] = parts[0]
        out['short_name'] = parts[0].replace('NVIDIA GeForce ', '').strip()
    if len(parts) >= 2:
        m = re.search(r'([0-9]+(?:\.[0-9]+)?)', parts[1])
        if m:
            out['util_pct'] = float(m.group(1))
    if len(parts) >= 3:
        m = re.search(r'([0-9]+(?:\.[0-9]+)?)', parts[2])
        if m:
            used = float(m.group(1))
            out['vram_used_mb'] = used
            out['vram_used_gb'] = round(used / 1024.0, 1)
    if len(parts) >= 4:
        m = re.search(r'([0-9]+(?:\.[0-9]+)?)', parts[3])
        if m:
            tot = float(m.group(1))
            out['vram_total_mb'] = tot
            out['vram_total_gb'] = round(tot / 1024.0, 1)
            if out['vram_used_mb'] is not None and tot > 0:
                out['vram_pct'] = round(out['vram_used_mb'] * 100.0 / tot, 1)
    if len(parts) >= 5:
        m = re.search(r'([0-9]+(?:\.[0-9]+)?)', parts[4])
        if m:
            out['temp_c'] = float(m.group(1))
    return out


def parse_log_lines(log_lines: list[str] | str | None) -> dict[str, Any]:
    if isinstance(log_lines, str):
        lines = log_lines.splitlines()
    elif isinstance(log_lines, list):
        lines = [str(ln) for ln in log_lines]
    else:
        lines = []

    res: dict[str, Any] = {
        'model': None,
        'model_key': None,
        'phase_num': None,
        'epoch': None,
        'total_epochs': None,
        'resolution_px': None,
        'stage': None,
        'step': None,
        'total_steps': None,
        'step_pct': None,
        'live_loss': None,
        'live_acc_pct': None,
        'last_epoch_summary': None,
        'last_epoch_val_acc': None,
        'last_epoch_val_nll': None,
        'last_epoch_time': None,
        'peak_vram_gb': None,
        'resume_ckpt': None,
        'resume_size': None,
        'eval_results': {},
        'last_nonempty_line': '',
        'has_error': False,
        'error_line': None,
        'mode': 'unknown',
    }

    last_done_ctx: dict[str, Any] | None = None
    cur_eval_model: str | None = None

    for raw_line in lines:
        line = raw_line.rstrip()
        stripped = line.strip()
        if not stripped:
            continue
        res['last_nonempty_line'] = stripped

        if stripped.startswith('[Runner Launch]'):
            # Reset stale per-run transient error/resume flags if a new launch starts later in log
            res['has_error'] = False
            res['error_line'] = None
            res['resume_ckpt'] = None
            res['resume_size'] = None
            cur_eval_model = None
            continue

        m_err = _ERROR_ABORT_RE.match(stripped)
        if m_err:
            res['has_error'] = True
            res['error_line'] = m_err.group('msg')
            res['mode'] = 'error'
            continue

        m_skip = _SKIP_RE.match(stripped)
        if m_skip:
            mkey, mshort = _canonical_model(m_skip.group('skip_model'))
            if m_skip.group('pnum'):
                res['phase_num'] = int(m_skip.group('pnum'))
            res['model'] = mshort
            res['model_key'] = mkey
            res['mode'] = 'skipped'
            cur_eval_model = None
            continue

        m_ready = _READY_RE.match(stripped)
        if m_ready:
            mkey, mshort = _canonical_model(m_ready.group('v5_run') or m_ready.group('ready_model'))
            if m_ready.group('pnum'):
                res['phase_num'] = int(m_ready.group('pnum'))
            res['model'] = mshort
            res['model_key'] = mkey
            res['step'] = None
            res['total_steps'] = None
            res['step_pct'] = None
            res['live_loss'] = None
            res['live_acc_pct'] = None
            res['resume_ckpt'] = None
            res['mode'] = 'training'
            cur_eval_model = None
            continue

        m_rload = _RESUME_LOAD_RE.match(stripped)
        if m_rload:
            if m_rload.group('pnum'):
                res['phase_num'] = int(m_rload.group('pnum'))
            res['resume_ckpt'] = m_rload.group('ckpt')
            res['resume_size'] = m_rload.group('size')
            res['mode'] = 'loading_resume'
            continue

        m_rstage = _RESUME_STAGE_RE.match(stripped)
        if m_rstage:
            mkey, mshort = _canonical_model(m_rstage.group('res_model'))
            if m_rstage.group('pnum'):
                res['phase_num'] = int(m_rstage.group('pnum'))
            res['model'] = mshort
            res['model_key'] = mkey
            res['stage'] = m_rstage.group('stage').upper()
            res['epoch'] = int(m_rstage.group('ep'))
            res['total_epochs'] = int(m_rstage.group('total_ep'))
            res['step'] = None
            res['total_steps'] = None
            res['step_pct'] = None
            res['mode'] = 'training'
            continue

        m_intra = _INTRA_EPOCH_RE.search(stripped)
        if m_intra:
            raw_m = m_intra.group('model')
            mkey, mshort = _canonical_model(raw_m)
            res['model'] = mshort
            res['model_key'] = mkey
            if '-50k' in raw_m:
                res['phase_num'] = 2
            res['epoch'] = int(m_intra.group('ep'))
            res['total_epochs'] = int(m_intra.group('total_ep'))
            res['stage'] = m_intra.group('stage') or ('50k' if '-50k' in raw_m else 'FT')
            res['resolution_px'] = int(m_intra.group('res'))
            res['step'] = int(m_intra.group('step'))
            res['total_steps'] = int(m_intra.group('total_steps'))
            res['step_pct'] = int(m_intra.group('pct'))
            res['live_loss'] = float(m_intra.group('loss'))
            res['live_acc_pct'] = float(m_intra.group('acc'))
            res['resume_ckpt'] = None
            res['mode'] = 'training'
            cur_eval_model = None
            continue

        m_done = _DONE_EPOCH_RE.match(stripped)
        if m_done:
            raw_m = m_done.group('model')
            mkey, mshort = _canonical_model(raw_m)
            ep_i = int(m_done.group('ep'))
            tot_i = int(m_done.group('total_ep'))
            res_i = int(m_done.group('res'))
            res['model'] = mshort
            res['model_key'] = mkey
            res['epoch'] = ep_i
            res['total_epochs'] = tot_i
            res['resolution_px'] = res_i
            done_tag = m_done.group('tag')
            if done_tag:
                res['stage'] = done_tag
            elif not (res.get('model') == mshort and res.get('epoch') == ep_i and res.get('stage')):
                res['stage'] = '50k' if '-50k' in raw_m else 'FT'
            res['step'] = res['total_steps']
            res['step_pct'] = 100
            if m_done.group('time'):
                res['last_epoch_time'] = m_done.group('time')
            if m_done.group('vram'):
                res['peak_vram_gb'] = float(m_done.group('vram'))
            last_done_ctx = {
                'model': mshort,
                'epoch': ep_i,
                'total_epochs': tot_i,
                'res': res_i,
                'train_loss': None,
                'train_acc': None,
                'val_nll': None,
                'val_acc': None,
            }
            res['last_epoch_summary'] = (
                f"{mshort} Ep {ep_i}/{tot_i} ({res_i}px) 完了"
                + (f" ({res['last_epoch_time']})" if res['last_epoch_time'] else '')
            )
            res['mode'] = 'training'
            continue

        m_tr = _TRAIN_LINE_RE.search(stripped)
        if m_tr and last_done_ctx is not None:
            last_done_ctx['train_loss'] = float(m_tr.group('tloss'))
            last_done_ctx['train_acc'] = float(m_tr.group('tacc'))
            res['live_loss'] = last_done_ctx['train_loss']
            res['live_acc_pct'] = last_done_ctx['train_acc']
            continue

        m_va = _VAL_LINE_RE.search(stripped)
        if m_va and last_done_ctx is not None:
            last_done_ctx['val_nll'] = float(m_va.group('vnll'))
            last_done_ctx['val_acc'] = float(m_va.group('vacc'))
            res['last_epoch_val_nll'] = last_done_ctx['val_nll']
            res['last_epoch_val_acc'] = last_done_ctx['val_acc']
            res['last_epoch_summary'] = (
                f"{last_done_ctx['model']} Ep {last_done_ctx['epoch']}/{last_done_ctx['total_epochs']} "
                f"({last_done_ctx['res']}px): Val {last_done_ctx['val_acc']:.2f}% / NLL {last_done_ctx['val_nll']:.4f}"
            )
            continue

        m_eh = _EVAL_HEADER_RE.match(stripped)
        if m_eh:
            _, cur_eval_model = _canonical_model(m_eh.group('label'))
            res['model'] = cur_eval_model
            res['model_key'] = _canonical_model(m_eh.group('label'))[0]
            res['mode'] = 'eval'
            continue

        m_el = _EVAL_LINE_RE.match(line)
        if m_el and cur_eval_model:
            view_key = {
                'Single-View': 'single',
                '2-View TTA': 'tta2',
                '8-View TTA': 'tta8',
            }[m_el.group('view')]
            split_key = m_el.group('split').lower()
            model_bucket = res['eval_results'].setdefault(cur_eval_model, {})
            split_bucket = model_bucket.setdefault(split_key, {})
            entry: dict[str, Any] = {
                'nll': float(m_el.group('nll')),
                'acc_pct': float(m_el.group('acc')),
            }
            if m_el.group('errors') is not None:
                entry['errors'] = int(m_el.group('errors'))
                entry['correct'] = int(m_el.group('correct'))
                entry['total'] = int(m_el.group('total'))
            split_bucket[view_key] = entry
            res['mode'] = 'eval'
            continue

        m_ens = _ENSEMBLE_HEADER_RE.match(stripped)
        if m_ens:
            res['mode'] = 'eval'
            cur_eval_model = None
            continue

        if stripped.startswith('[Done]'):
            res['mode'] = 'done'

    return res


def _format_age(seconds: int | None) -> str:
    if seconds is None:
        return '-'
    if seconds < 60:
        return f'{seconds}秒前'
    if seconds < 3600:
        mins, secs = divmod(seconds, 60)
        return f'{mins}分{secs:02d}秒前'
    hours, rem = divmod(seconds, 3600)
    return f'{hours}時間{rem // 60:02d}分前'


def parse_live_telemetry(
    live_status: dict[str, Any] | None,
    train_status: dict[str, Any] | None,
    log_tail: list[str] | str | None,
    commands: list[dict[str, Any]] | None = None,
    stale_threshold_sec: int = 240,
    recovery_cooldown_sec: int = 180,
    now_utc: datetime.datetime | None = None,
) -> dict[str, Any]:
    live = live_status if isinstance(live_status, dict) else {}
    ts = train_status if isinstance(train_status, dict) else (live.get('train_status') or {})
    if not isinstance(ts, dict):
        ts = {}

    effective_log = log_tail if log_tail else (live.get('log_tail') or [])
    parsed_log = parse_log_lines(effective_log)
    gpu_info = parse_gpu_string(live.get('gpu'))

    if now_utc is None:
        now_utc = datetime.datetime.now(datetime.timezone.utc)
    elif now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=datetime.timezone.utc)

    hb_str = live.get('timestamp') or ts.get('updated_at')
    hb_dt = parse_timestamp_utc(hb_str)
    stale_sec: int | None = None
    if hb_dt is not None:
        stale_sec = max(0, int((now_utc - hb_dt).total_seconds()))

    ts_state = str(ts.get('state') or '').strip().lower()
    ts_phase = str(ts.get('phase') or '').strip()
    live_running = bool(live.get('running'))
    has_err = bool(ts.get('error')) or bool(parsed_log.get('has_error'))

    if ts_state == 'completed' and not live_running:
        health_state = 'COMPLETED'
        health_label = '完了'
    elif has_err:
        health_state = 'STOPPED_ERROR'
        health_label = 'エラー停止'
    elif hb_dt is not None and stale_sec is not None and stale_sec > int(stale_threshold_sec) and ts_state != 'completed':
        health_state = 'STALE_DISCONNECTED'
        health_label = '接続断・更新停止'
    elif live_running and (stale_sec is None or stale_sec <= int(stale_threshold_sec)):
        health_state = 'RUNNING'
        health_label = '稼働中 (LIVE)'
    else:
        health_state = 'IDLE'
        health_label = '待機中'

    # Current activity label combining train_status and parsed_log
    phase_jp = _PHASE_LABELS.get(ts_phase, ts_phase or '-')
    active_model = ts.get('current_model') or parsed_log.get('model')
    if health_state == 'COMPLETED':
        activity_label = '全工程完了 (集計・保存済み)'
    elif ts_phase in ('phase1_eval', 'test_eval'):
        split_txt = 'Val TTA' if ts_phase == 'phase1_eval' else 'Test TTA'
        activity_label = f'{split_txt} 評価中: {active_model or "集計中"}'
    elif parsed_log.get('mode') == 'loading_resume' and parsed_log.get('resume_ckpt'):
        activity_label = f"再開チェックポイント読込中: {parsed_log['resume_ckpt']} ({parsed_log.get('resume_size') or ''})"
    elif parsed_log.get('model') and parsed_log.get('epoch') and parsed_log.get('step_pct') is not None and parsed_log.get('step_pct') < 100:
        res_s = f"{parsed_log['resolution_px']}px" if parsed_log.get('resolution_px') else ''
        stg_s = f" {parsed_log['stage']}" if parsed_log.get('stage') else ''
        activity_label = (
            f"学習中: {parsed_log['model']} Ep {parsed_log['epoch']}/{parsed_log['total_epochs']}"
            f"{stg_s} ({res_s}) · {parsed_log['step_pct']}%"
        )
    elif active_model:
        ep_num = ts.get('current_epoch') or parsed_log.get('epoch')
        tot_ep = ts.get('total_epochs') or parsed_log.get('total_epochs') or 7
        activity_label = f'{phase_jp}: {active_model}' + (f' (Ep {ep_num}/{tot_ep})' if ep_num else '')
    else:
        activity_label = phase_jp

    # Command history inspection for recovery policy
    cmd_list = sorted(
        [c for c in (commands or []) if isinstance(c, dict)],
        key=lambda c: str(c.get('created_at', '')),
        reverse=True,
    )
    latest_cmd = cmd_list[0] if cmd_list else None
    has_active_cmd = any(str(c.get('status')) in ('pending', 'running') for c in cmd_list)
    recoverable_train_actions = ('start_phase1', 'start_phase2', 'retrain_models', 'run_stage0', 'run_stage1', 'run_stage2', 'run_stage3', 'run_stage4')
    all_train_actions = (*recoverable_train_actions, 'run_stage5')
    last_train_cmd = next(
        (c for c in cmd_list if c.get('action') in all_train_actions),
        None,
    )

    last_cmd_age_sec: int | None = None
    if latest_cmd is not None:
        cmd_dt = parse_timestamp_utc(latest_cmd.get('updated_at') or latest_cmd.get('created_at'))
        if cmd_dt is not None:
            last_cmd_age_sec = max(0, int((now_utc - cmd_dt).total_seconds()))

    stopped_by_user = bool(latest_cmd and latest_cmd.get('action') == 'stop')
    needs_recovery = False
    recovery_reason = ''

    if health_state == 'STALE_DISCONNECTED' and not stopped_by_user:
        needs_recovery = True
        recovery_reason = (
            f"最終ハートビートが {_format_age(stale_sec)}（{hb_str} UTC）で停止しており、"
            f"設定閾値（{stale_threshold_sec}秒）を超過しています。"
        )
    elif health_state == 'STOPPED_ERROR':
        needs_recovery = True
        err_txt = ts.get('error') or parsed_log.get('error_line') or 'training error'
        recovery_reason = f'学習プロセスがエラー停止しました ({err_txt})。'
    elif health_state == 'IDLE' and last_train_cmd is not None and ts_state != 'completed' and not stopped_by_user:
        needs_recovery = True
        recovery_reason = '直近の学習ジョブが未完了のまま GPU プロセスが停止しています。'

    recommended_command: dict[str, Any] | None = None
    is_stage5_last = bool(last_train_cmd and last_train_cmd.get('action') == 'run_stage5')
    if needs_recovery and not is_stage5_last:
        rec_action = (
            str(last_train_cmd.get('action'))
            if last_train_cmd and last_train_cmd.get('action') in recoverable_train_actions
            else 'run_stage1'
        )
        if rec_action == 'retrain_models':
            # Re-queued recovery must preserve checkpoints instead of forcing full retrain
            rec_action = 'start_phase2' if ts.get('run_phase2_full_train') else 'start_phase1'
        last_params = (last_train_cmd.get('params') or {}) if last_train_cmd else {}
        models = last_params.get('models')
        if not isinstance(models, list) or not models:
            models = ['eva02', 'dinov3', 'siglip2', 'convnext'] if ts.get('version') == 'v5' else ['dinov2', 'eva02', 'siglip2', 'convnext']
        rec_params: dict[str, Any] = {
            'models': models,
            'force_retrain': False,
        }
        for opt_k in ('folds', 'cv_models', 'unified_224', 'convnext_final_size', 'norm_mode', 'no_fold_perturb'):
            if opt_k in last_params and last_params[opt_k] is not None:
                rec_params[opt_k] = last_params[opt_k]
        rec_node = str(last_params.get('gpu_node') or '').strip()
        if rec_node and rec_node != 'auto':
            rec_params['gpu_node'] = rec_node
        recommended_command = {
            'action': rec_action,
            'params': rec_params,
        }
    elif needs_recovery and is_stage5_last:
        recovery_reason = f'{recovery_reason} (Stage 5 は自動再実行を禁止しています。手動確認してください。)'

    cooldown_ok = (last_cmd_age_sec is None) or (last_cmd_age_sec >= int(recovery_cooldown_sec))
    can_auto_recover = bool(needs_recovery and (not has_active_cmd) and cooldown_ok and recommended_command is not None)

    models_map = ts.get('models') if isinstance(ts.get('models'), dict) else {}
    best_model_acc = None
    best_model_name = None
    for mname, minfo in models_map.items():
        if isinstance(minfo, dict) and isinstance(minfo.get('best_val_acc'), (int, float)):
            acc_v = float(minfo['best_val_acc'])
            if best_model_acc is None or acc_v > best_model_acc:
                best_model_acc = acc_v
                best_model_name = mname

    rec_cmd_json = json.dumps(recommended_command or {'action': 'start_phase1', 'params': {'models': ['dinov2', 'eva02', 'siglip2', 'convnext'], 'force_retrain': False}}, ensure_ascii=False)
    muse_recovery_prompt = (
        f"[CIFAR-10 Cloud Lab 自動監視レポート]\n"
        f"状態: {health_label} ({health_state}) / {activity_label}\n"
        f"最終更新: {hb_str or '-'} UTC ({_format_age(stale_sec)})\n"
        f"理由: {recovery_reason or '正常稼働中です。必要時のみチェックしてください。'}\n"
        f"お願い: cifar10-cloud-lab MCP の `check_and_recover(auto_enqueue=true)` を呼んで、"
        f"必要であれば `force_retrain=false` で安全に再始動してください（推奨コマンド: {rec_cmd_json}）。"
    )

    return {
        'health_state': health_state,
        'health_label': health_label,
        'activity_label': activity_label,
        'last_heartbeat_utc': hb_str,
        'stale_sec': stale_sec,
        'stale_age_label': _format_age(stale_sec),
        'stale_threshold_sec': int(stale_threshold_sec),
        'gpu': gpu_info,
        'gpu_node': live.get('gpu_node') or None,
        'configured_gpu_node': live.get('configured_gpu_node') or None,
        'phase': ts_phase or None,
        'phase_label': phase_jp,
        'current_model': active_model,
        'best_single_model': best_model_name,
        'best_single_val_acc': best_model_acc,
        'parsed_log': parsed_log,
        'has_active_command': has_active_cmd,
        'last_command_age_sec': last_cmd_age_sec,
        'last_train_command': {
            'id': last_train_cmd.get('id'),
            'action': last_train_cmd.get('action'),
            'status': last_train_cmd.get('status'),
        } if last_train_cmd else None,
        'needs_recovery': needs_recovery,
        'can_auto_recover': can_auto_recover,
        'recovery_reason': recovery_reason,
        'recommended_command': recommended_command,
        'muse_recovery_prompt': muse_recovery_prompt,
    }


def is_safe_webhook_url(url: str) -> tuple[bool, str]:
    raw = (url or '').strip()
    if not raw:
        return False, 'Webhook URL is empty'
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme not in ('http', 'https') or not parsed.netloc:
        return False, 'Webhook URL must start with http:// or https://'

    host = (parsed.hostname or '').strip().lower()
    if not host:
        return False, 'Webhook URL missing hostname'
    if host in ('localhost', 'metadata.google.internal', 'metadata'):
        return False, f'Blocked unsafe webhook hostname: {host}'
    if host.endswith('.internal') or host.endswith('.local'):
        return False, f'Blocked internal webhook hostname: {host}'

    try:
        ip_obj = ipaddress.ip_address(host)
        if (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_reserved
            or ip_obj.is_multicast
        ):
            return False, f'Blocked non-public webhook IP: {host}'
        return True, ''
    except ValueError:
        pass

    try:
        infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
        for info in infos:
            addr = info[4][0]
            ip_obj = ipaddress.ip_address(addr)
            if (
                ip_obj.is_private
                or ip_obj.is_loopback
                or ip_obj.is_link_local
                or ip_obj.is_reserved
                or ip_obj.is_multicast
            ):
                return False, f'Webhook host resolves to non-public IP: {addr}'
    except socket.gaierror:
        # DNS may be unavailable in offline sandbox unit tests; reject obvious private literals only
        return True, ''
    return True, ''


def send_recovery_webhook(webhook_url: str, payload: dict[str, Any], timeout: int = 10) -> tuple[bool, str]:
    ok, reason = is_safe_webhook_url(webhook_url)
    if not ok:
        return False, reason

    body_dict = dict(payload)
    msg = str(body_dict.get('content') or body_dict.get('text') or 'CIFAR-10 Cloud Lab Alert')
    body_dict.setdefault('content', msg)
    body_dict.setdefault('text', msg)

    data = json.dumps(body_dict, ensure_ascii=False).encode('utf-8')
    req = urllib.request.Request(
        webhook_url.strip(),
        data=data,
        headers={
            'Content-Type': 'application/json',
            'User-Agent': 'CIFAR10-Cloud-Lab-Watchdog/1.0',
        },
        method='POST',
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return True, f'HTTP {resp.status}'
    except Exception as e:
        return False, f'{type(e).__name__}: {e}'
