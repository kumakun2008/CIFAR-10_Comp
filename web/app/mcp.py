#!/usr/bin/env python3
"""
Streamable HTTP MCP (JSON-RPC 2.0) Server for CIFAR-10 Cloud Lab.

Compatible with Meta Muse (Remote MCP), Muse Code, Claude, and Antigravity.
"""

from __future__ import annotations

import json
import os
from typing import Any

from .analyzer import run_gemini_analysis
from .log_parser import is_safe_webhook_url, parse_live_telemetry
from .store import ALLOWED_COMMAND_ACTIONS, ArtifactStore, normalize_gpu_node

SUPPORTED_PROTOCOL_VERSIONS = ('2025-03-26', '2024-11-05')

MCP_TOOLS: list[dict[str, Any]] = [
    {
        'name': 'get_training_status',
        'description': (
            'Get real-time CIFAR-10 training status, GPU utilization, VRAM usage, '
            'checkpoint states, auto-loop configuration, and recent train.log lines.'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {},
            'additionalProperties': False,
        },
    },
    {
        'name': 'get_metrics_summary',
        'description': (
            'Get CIFAR-10 validation and test accuracy/NLL summary, per-model histories, '
            'per-class validation errors, and Val-only ensemble optimization results.'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {},
            'additionalProperties': False,
        },
    },
    {
        'name': 'get_analysis_report',
        'description': 'Retrieve the latest saved CIFAR-10 error analysis & next-experiment report.',
        'inputSchema': {
            'type': 'object',
            'properties': {},
            'additionalProperties': False,
        },
    },
    {
        'name': 'run_gemini_analysis',
        'description': (
            'Run Gemini (with deterministic fallback) error analysis on the latest GCS '
            'CIFAR-10 metrics and save the updated report.'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {
                'model': {
                    'type': 'string',
                    'description': 'Optional Gemini model ID override (default: gemini-2.5-flash).',
                },
            },
            'additionalProperties': False,
        },
    },
    {
        'name': 'enqueue_training_command',
        'description': (
            'Queue a remote command for the GCP controller daemon to execute on gpu.aimpast.com. '
            'Supports run_stage0..run_stage5, start_phase1, start_phase2, retrain_models, '
            'optimize_ensemble, run_analysis, pull_artifacts, switch_node, self_update, and stop.'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {
                'action': {
                    'type': 'string',
                    'enum': sorted(ALLOWED_COMMAND_ACTIONS),
                    'description': 'Action to execute on the GPU training pipeline.',
                },
                'models': {
                    'type': 'array',
                    'items': {
                        'type': 'string',
                        'enum': ['eva02', 'dinov3', 'dinov2', 'siglip2', 'convnext'],
                    },
                    'description': 'Optional subset of models.',
                },
                'folds': {
                    'type': 'array',
                    'items': {'type': 'integer', 'minimum': 0, 'maximum': 4},
                    'description': 'Optional fold indices for 5-Fold CV stages (default [0..4]).',
                },
                'cv_models': {
                    'type': 'array',
                    'items': {'type': 'string', 'enum': ['eva02', 'dinov3', 'dinov2', 'siglip2', 'convnext']},
                    'description': 'Models trained via 5-Fold CV in Stage 4 (default eva02,dinov3).',
                },
                'unified_224': {
                    'type': 'boolean',
                    'description': 'Force 224px unified final/eval resolution (Stage 0 fallback).',
                },
                'convnext_final_size': {
                    'type': 'integer',
                    'enum': [224, 384],
                    'description': 'ConvNeXt-L final resolution (224 or 384).',
                },
                'norm_mode': {
                    'type': 'string',
                    'enum': ['pretrained', 'imagenet', 'cifar10'],
                    'description': 'Input normalization statistics mode.',
                },
                'no_fold_perturb': {
                    'type': 'boolean',
                    'description': 'Disable per-fold hyperparameter perturbations in 5-Fold CV.',
                },
                'confirm_final_test': {
                    'type': 'boolean',
                    'description': 'REQUIRED true to unlock one-shot Stage 5 sealed Test evaluation.',
                },
                'allow_rerun_stage5': {
                    'type': 'boolean',
                    'description': 'Allow overwriting an existing Stage 5 report.',
                },
                'force_retrain': {
                    'type': 'boolean',
                    'description': 'If true, ignore saved checkpoints for selected models.',
                },
                'gpu_node': {
                    'type': 'string',
                    'description': 'Target GPU node (auto, gpu01, gpu02, gpu03, gpu05).',
                },
                'source': {
                    'type': 'string',
                    'enum': ['auto', 'oof50k', 'val5k', 'legacy'],
                    'description': 'Logit cache source for optimize_ensemble (default auto).',
                },
                'min_weight': {
                    'type': 'number',
                    'description': 'Minimum per-model weight for optimize_ensemble (default 0.0).',
                },
                'max_weight': {
                    'type': 'number',
                    'description': 'Maximum per-model weight for optimize_ensemble (default 0.85).',
                },
                'min_temp': {
                    'type': 'number',
                    'description': 'Minimum temperature bound for optimize_ensemble (default 0.3).',
                },
                'max_temp': {
                    'type': 'number',
                    'description': 'Maximum temperature bound for optimize_ensemble (default 3.0).',
                },
                'reg_lambda': {
                    'type': 'number',
                    'description': 'Uniform weight L2 penalty for optimize_ensemble (default 1e-4).',
                },
                'restart': {
                    'type': 'boolean',
                    'description': 'If true, restart daemon in-place after self_update (default true).',
                },
                'force_restart': {
                    'type': 'boolean',
                    'description': 'If true, restart daemon during self_update even when already up-to-date.',
                },
            },
            'required': ['action'],
            'additionalProperties': False,
        },
    },
    {
        'name': 'get_command_history',
        'description': 'List recent commands queued for or executed by the GCP controller daemon.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'limit': {
                    'type': 'integer',
                    'minimum': 1,
                    'maximum': 100,
                    'description': 'Max commands to return (default: 20).',
                },
            },
            'additionalProperties': False,
        },
    },
    {
        'name': 'update_auto_loop_config',
        'description': (
            'Enable/disable the autonomous next-experiment loop on the GCP daemon and configure '
            'the maximum automatic steps.'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {
                'auto_loop_enabled': {'type': 'boolean'},
                'max_auto_steps': {'type': 'integer', 'minimum': 0, 'maximum': 20},
            },
            'additionalProperties': False,
        },
    },
    {
        'name': 'check_and_recover',
        'description': (
            'Inspect live GPU heartbeat, parsed train.log progress, and stall/disconnect state. '
            'When auto_enqueue=true and training dropped/errored (not stopped by user), '
            'safely enqueues a resume command with force_retrain=false from saved checkpoints.'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {
                'auto_enqueue': {
                    'type': 'boolean',
                    'description': 'If true and training needs recovery outside cooldown, enqueue resume command as source=muse.',
                },
            },
            'additionalProperties': False,
        },
    },
    {
        'name': 'update_watchdog_config',
        'description': (
            'Configure automatic stall detection and recovery Watchdog settings on the GCP daemon '
            '(auto_recover_enabled, max_auto_recoveries, stale_threshold_sec, recovery_cooldown_sec, recovery_webhook_url).'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {
                'auto_recover_enabled': {'type': 'boolean'},
                'max_auto_recoveries': {'type': 'integer', 'minimum': 0, 'maximum': 20},
                'auto_recoveries_executed': {'type': 'integer', 'minimum': 0},
                'stale_threshold_sec': {'type': 'integer', 'minimum': 60, 'maximum': 1800},
                'recovery_cooldown_sec': {'type': 'integer', 'minimum': 60, 'maximum': 1800},
                'recovery_webhook_url': {'type': 'string'},
                'gpu_node': {'type': 'string'},
            },
            'additionalProperties': False,
        },
    },
]


def _ok_result(data: Any) -> dict[str, Any]:
    return {
        'content': [
            {
                'type': 'text',
                'text': json.dumps(data, ensure_ascii=False, indent=2),
            }
        ],
        'structuredContent': data,
        'isError': False,
    }


def _err_result(message: str) -> dict[str, Any]:
    return {
        'content': [{'type': 'text', 'text': message}],
        'isError': True,
    }


def _execute_tool(name: str, args: dict[str, Any], store: ArtifactStore) -> dict[str, Any]:
    if name == 'get_training_status':
        bundle = store.get_all_metrics_bundle()
        cfg = store.get_config()
        commands = store.list_commands(limit=15)
        latest_alert = store.read_json('control/alerts/latest_alert.json')
        telemetry = parse_live_telemetry(
            bundle['live_status'],
            bundle['train_status'],
            bundle['log_tail'],
            commands=commands,
            stale_threshold_sec=int(cfg.get('stale_threshold_sec', 240)),
            recovery_cooldown_sec=int(cfg.get('recovery_cooldown_sec', 180)),
        )
        return _ok_result({
            'live_status': bundle['live_status'],
            'train_status': bundle['train_status'],
            'config': cfg,
            'telemetry': telemetry,
            'latest_alert': latest_alert,
            'log_tail': bundle['log_tail'][-20:],
        })

    if name == 'get_metrics_summary':
        bundle = store.get_all_metrics_bundle()
        return _ok_result({
            'final_summary': bundle['final_summary'],
            'val_histories': bundle['val_histories'],
            'ensemble_opt_summary': bundle['ensemble_opt_summary'],
            'v5_frozen_ensemble': bundle.get('v5_frozen_ensemble'),
            'v5_stage5_report': bundle.get('v5_stage5_report'),
            'stage_reports': bundle.get('stage_reports'),
            'plots': bundle['plots'],
        })

    if name == 'get_analysis_report':
        report = store.read_json('analysis/latest_report.json')
        if not report:
            bundle = store.get_all_metrics_bundle()
            report = run_gemini_analysis(bundle, api_key='', model='')
        return _ok_result(report)

    if name == 'run_gemini_analysis':
        bundle = store.get_all_metrics_bundle()
        report = run_gemini_analysis(
            bundle,
            api_key=os.environ.get('GEMINI_API_KEY', ''),
            model=str(args.get('model') or os.environ.get('GEMINI_MODEL', 'gemini-2.5-flash')),
        )
        store.write_json('analysis/latest_report.json', report)
        store.write_text('analysis/latest_report.md', report.get('markdown', '') + '\n')
        return _ok_result(report)

    if name == 'enqueue_training_command':
        action = str(args.get('action', '')).strip()
        if action not in ALLOWED_COMMAND_ACTIONS:
            return _err_result(f'Invalid action {action!r}. Must be one of {sorted(ALLOWED_COMMAND_ACTIONS)}')
        params: dict[str, Any] = {}
        if 'models' in args and args['models'] is not None:
            params['models'] = list(args['models'])
        if 'folds' in args and args['folds'] is not None:
            params['folds'] = [int(f) for f in args['folds']]
        if 'cv_models' in args and args['cv_models'] is not None:
            params['cv_models'] = list(args['cv_models'])
        for bkey in ('unified_224', 'no_fold_perturb', 'confirm_final_test', 'allow_rerun_stage5', 'force_retrain', 'restart', 'force_restart'):
            if bkey in args and args[bkey] is not None:
                params[bkey] = bool(args[bkey])
        if 'convnext_final_size' in args and args['convnext_final_size'] is not None:
            params['convnext_final_size'] = int(args['convnext_final_size'])
        for skey in ('norm_mode', 'source'):
            if skey in args and args[skey] is not None:
                params[skey] = str(args[skey])
        if 'gpu_node' in args and args['gpu_node'] is not None:
            try:
                params['gpu_node'] = normalize_gpu_node(args['gpu_node'])
            except ValueError as exc:
                return _err_result(str(exc))
        if 'min_weight' in args and args['min_weight'] is not None:
            try:
                min_w = float(args['min_weight'])
            except (TypeError, ValueError) as exc:
                return _err_result(f'Invalid min_weight: {exc}')
            if not (0.0 <= min_w <= 1.0):
                return _err_result('min_weight must be between 0.0 and 1.0')
            params['min_weight'] = min_w
        if 'max_weight' in args and args['max_weight'] is not None:
            try:
                max_w = float(args['max_weight'])
            except (TypeError, ValueError) as exc:
                return _err_result(f'Invalid max_weight: {exc}')
            if not (0.0 <= max_w <= 1.0):
                return _err_result('max_weight must be between 0.0 and 1.0')
            params['max_weight'] = max_w
        if 'min_weight' in params and 'max_weight' in params and params['min_weight'] > params['max_weight']:
            return _err_result('min_weight cannot exceed max_weight')
        for fkey in ('min_temp', 'max_temp', 'reg_lambda'):
            if fkey in args and args[fkey] is not None:
                try:
                    params[fkey] = float(args[fkey])
                except (TypeError, ValueError) as exc:
                    return _err_result(f'Invalid {fkey}: {exc}')
        try:
            cmd = store.enqueue_command(action=action, params=params, source='mcp')
        except ValueError as exc:
            return _err_result(str(exc))
        return _ok_result(cmd)

    if name == 'get_command_history':
        limit = int(args.get('limit', 20))
        return _ok_result({'commands': store.list_commands(limit=max(1, min(100, limit)))})

    if name == 'update_auto_loop_config':
        patch: dict[str, Any] = {}
        if 'auto_loop_enabled' in args:
            patch['auto_loop_enabled'] = bool(args['auto_loop_enabled'])
        if 'max_auto_steps' in args:
            patch['max_auto_steps'] = int(args['max_auto_steps'])
        updated = store.update_config(patch)
        return _ok_result(updated)

    if name == 'check_and_recover':
        bundle = store.get_all_metrics_bundle()
        cfg = store.get_config()
        commands = store.list_commands(limit=15)
        telemetry = parse_live_telemetry(
            bundle['live_status'],
            bundle['train_status'],
            bundle['log_tail'],
            commands=commands,
            stale_threshold_sec=int(cfg.get('stale_threshold_sec', 240)),
            recovery_cooldown_sec=int(cfg.get('recovery_cooldown_sec', 180)),
        )
        enqueued_command = None
        auto_enqueue = bool(args.get('auto_enqueue', False))
        if (
            auto_enqueue
            and telemetry['needs_recovery']
            and telemetry['can_auto_recover']
            and telemetry.get('recommended_command')
        ):
            rec = telemetry['recommended_command']
            enqueued_command = store.enqueue_command(
                action=rec['action'],
                params=rec['params'],
                source='muse',
            )
        return _ok_result({
            'telemetry': telemetry,
            'enqueued_command': enqueued_command,
        })

    if name == 'update_watchdog_config':
        patch = {}
        for key in ('auto_recover_enabled', 'max_auto_recoveries', 'auto_recoveries_executed', 'stale_threshold_sec', 'recovery_cooldown_sec', 'recovery_webhook_url'):
            if key in args and args[key] is not None:
                patch[key] = args[key]
        wh = str(patch.get('recovery_webhook_url', '') or '').strip()
        if wh:
            ok, reason = is_safe_webhook_url(wh)
            if not ok:
                return _err_result(f'Invalid recovery_webhook_url: {reason}')
        if 'gpu_node' in args and args['gpu_node'] is not None:
            try:
                patch['gpu_node'] = normalize_gpu_node(args['gpu_node'])
            except ValueError as exc:
                return _err_result(str(exc))
        updated = store.update_config(patch)
        return _ok_result(updated)

    return _err_result(f'Unknown tool: {name}')


def handle_mcp_request(payload: dict[str, Any], store: ArtifactStore) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 MCP request. Returns None for notifications without id."""
    req_id = payload.get('id')
    method = payload.get('method', '')
    params = payload.get('params') or {}

    # Notifications have no id and expect no JSON-RPC response body
    if req_id is None and method.startswith('notifications/'):
        return None

    if method == 'initialize':
        req_ver = str(params.get('protocolVersion', '')).strip()
        proto = req_ver if req_ver in SUPPORTED_PROTOCOL_VERSIONS else SUPPORTED_PROTOCOL_VERSIONS[0]
        return {
            'jsonrpc': '2.0',
            'id': req_id,
            'result': {
                'protocolVersion': proto,
                'capabilities': {'tools': {'listChanged': False}},
                'serverInfo': {'name': 'cifar10-cloud-lab', 'version': '1.0.0'},
                'instructions': (
                    'Control and inspect CIFAR-10 99.8% ensemble training on gpu.aimpast.com via GCS. '
                    'Read metrics/status first, run Gemini error analysis, or enqueue safe remote commands.'
                ),
            },
        }

    if method == 'ping':
        return {'jsonrpc': '2.0', 'id': req_id, 'result': {}}

    if method == 'tools/list':
        return {'jsonrpc': '2.0', 'id': req_id, 'result': {'tools': MCP_TOOLS}}

    if method == 'tools/call':
        tool_name = str(params.get('name', ''))
        tool_args = params.get('arguments') or {}
        if not isinstance(tool_args, dict):
            return {
                'jsonrpc': '2.0',
                'id': req_id,
                'error': {'code': -32602, 'message': 'Invalid params: arguments must be an object'},
            }
        result = _execute_tool(tool_name, tool_args, store)
        return {'jsonrpc': '2.0', 'id': req_id, 'result': result}

    if req_id is None:
        return None

    return {
        'jsonrpc': '2.0',
        'id': req_id,
        'error': {'code': -32601, 'message': f'Method not found: {method}'},
    }
