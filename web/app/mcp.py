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
from .store import ALLOWED_COMMAND_ACTIONS, ArtifactStore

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
            'Supports start_phase1, start_phase2, retrain_models, optimize_ensemble, '
            'run_analysis, pull_artifacts, and stop.'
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
                        'enum': ['dinov2', 'eva02', 'siglip2', 'convnext'],
                    },
                    'description': 'Optional subset of models (used by start_phase1/start_phase2/retrain_models).',
                },
                'force_retrain': {
                    'type': 'boolean',
                    'description': 'If true, ignore saved checkpoints for selected models.',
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
        return _ok_result({
            'live_status': bundle['live_status'],
            'train_status': bundle['train_status'],
            'config': store.get_config(),
            'log_tail': bundle['log_tail'][-20:],
        })

    if name == 'get_metrics_summary':
        bundle = store.get_all_metrics_bundle()
        return _ok_result({
            'final_summary': bundle['final_summary'],
            'val_histories': bundle['val_histories'],
            'ensemble_opt_summary': bundle['ensemble_opt_summary'],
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
        if 'force_retrain' in args and args['force_retrain'] is not None:
            params['force_retrain'] = bool(args['force_retrain'])
        cmd = store.enqueue_command(action=action, params=params, source='mcp')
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
