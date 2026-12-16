#!/usr/bin/env python3
"""
FastAPI Backend for CIFAR-10 Cloud Lab Dashboard, OpenAPI Custom Connector, and MCP Endpoint.
"""

from __future__ import annotations

import hmac
import os
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from .analyzer import run_gemini_analysis
from .log_parser import is_safe_webhook_url, parse_live_telemetry, send_recovery_webhook
from .mcp import handle_mcp_request
from .store import ALLOWED_COMMAND_ACTIONS, KNOWN_GPU_NODES, ArtifactStore, create_store_from_env, normalize_gpu_node

PUBLIC_DIR = Path(__file__).resolve().parent.parent / 'public'

bearer_scheme = HTTPBearer(auto_error=False)
api_key_scheme = APIKeyHeader(name='X-API-Key', auto_error=False)

app = FastAPI(
    title='CIFAR-10 Cloud Lab API',
    version='1.0.0',
    description=(
        'Control plane & analysis API for CIFAR-10 99.8% ensemble training on gpu.aimpast.com '
        'via GCS, Firebase/Cloud Run, Gemini Error Analyzer, and Meta Muse / MCP.'
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_credentials=False,
    allow_methods=['*'],
    allow_headers=['*'],
)


def get_store() -> ArtifactStore:
    if not hasattr(app.state, 'store'):
        app.state.store = create_store_from_env()
    return app.state.store


def _expected_api_key() -> str:
    return os.environ.get('DASHBOARD_API_KEY', '').strip()


def require_auth(
    creds: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    x_api_key: str | None = Depends(api_key_scheme),
    authorization: str | None = Header(default=None),
) -> None:
    expected = _expected_api_key()
    if not expected:
        return

    provided = ''
    if creds and creds.credentials:
        provided = creds.credentials.strip()
    elif authorization and authorization.lower().startswith('bearer '):
        provided = authorization[7:].strip()
    elif x_api_key:
        provided = x_api_key.strip()

    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail='Invalid or missing API key',
            headers={'WWW-Authenticate': 'Bearer'},
        )


class AnalysisRunRequest(BaseModel):
    model: str = Field(default='', description='Optional Gemini model ID override')


class CommandCreateRequest(BaseModel):
    action: str = Field(..., description=f'One of: {", ".join(sorted(ALLOWED_COMMAND_ACTIONS))}')
    params: dict[str, Any] = Field(default_factory=dict, description='Optional action parameters (e.g. models, force_retrain)')
    source: str = Field(default='web', description='Originating client label (web, muse, agent)')


class ConfigUpdateRequest(BaseModel):
    auto_loop_enabled: bool | None = None
    max_auto_steps: int | None = Field(default=None, ge=0, le=20)
    auto_steps_executed: int | None = Field(default=None, ge=0)
    poll_interval_sec: int | None = Field(default=None, ge=5, le=300)
    status_interval_sec: int | None = Field(default=None, ge=15, le=600)
    auto_recover_enabled: bool | None = None
    max_auto_recoveries: int | None = Field(default=None, ge=0, le=20)
    auto_recoveries_executed: int | None = Field(default=None, ge=0)
    stale_threshold_sec: int | None = Field(default=None, ge=60, le=1800)
    recovery_cooldown_sec: int | None = Field(default=None, ge=60, le=1800)
    recovery_webhook_url: str | None = None
    gpu_node: str | None = None


class WatchdogCheckRequest(BaseModel):
    auto_enqueue: bool = Field(default=False, description='Automatically queue safe resume command if stalled/stopped')
    source: str = Field(default='web', description='Originating client label (web, muse, watchdog)')


class WebhookTestRequest(BaseModel):
    webhook_url: str = Field(default='', description='Optional webhook URL override; falls back to saved config')


# ==============================================================================
# Health & Static Frontend Routes
# ==============================================================================

@app.get('/health', tags=['system'])
def health(store: ArtifactStore = Depends(get_store)) -> dict[str, Any]:
    return {
        'ok': True,
        'auth_required': bool(_expected_api_key()),
        'storage_mode': store.mode,
        'bucket': store.bucket_name or None,
        'gemini_configured': bool(os.environ.get('GEMINI_API_KEY', '').strip()),
    }


@app.get('/', include_in_schema=False)
def serve_index():
    return FileResponse(PUBLIC_DIR / 'index.html')


@app.get('/styles.css', include_in_schema=False)
def serve_css():
    return FileResponse(PUBLIC_DIR / 'styles.css', media_type='text/css')


@app.get('/app.js', include_in_schema=False)
def serve_js():
    return FileResponse(PUBLIC_DIR / 'app.js', media_type='application/javascript')


# ==============================================================================
# Authenticated REST Endpoints
# ==============================================================================

@app.get('/api/status', dependencies=[Depends(require_auth)], tags=['monitoring'])
def api_status(store: ArtifactStore = Depends(get_store)) -> dict[str, Any]:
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
    if not telemetry.get('configured_gpu_node'):
        telemetry['configured_gpu_node'] = cfg.get('gpu_node') or 'auto'
    return {
        'live_status': bundle['live_status'],
        'train_status': bundle['train_status'],
        'config': cfg,
        'log_tail': bundle['log_tail'],
        'telemetry': telemetry,
        'latest_alert': latest_alert,
        'known_gpu_nodes': list(KNOWN_GPU_NODES),
    }


@app.get('/api/metrics', dependencies=[Depends(require_auth)], tags=['metrics'])
def api_metrics(store: ArtifactStore = Depends(get_store)) -> dict[str, Any]:
    bundle = store.get_all_metrics_bundle()
    return {
        'final_summary': bundle['final_summary'],
        'val_histories': bundle['val_histories'],
        'ensemble_opt_summary': bundle['ensemble_opt_summary'],
        'v5_frozen_ensemble': bundle.get('v5_frozen_ensemble'),
        'v5_stage5_report': bundle.get('v5_stage5_report'),
        'stage_reports': bundle.get('stage_reports'),
        'plots': bundle['plots'],
    }


@app.get('/api/plots', dependencies=[Depends(require_auth)], tags=['metrics'])
def api_plots(store: ArtifactStore = Depends(get_store)) -> dict[str, Any]:
    plots = [
        os.path.basename(p)
        for p in store.list_prefix('plots')
        if p.lower().endswith('.png')
    ]
    return {'plots': plots}


@app.get('/api/plots/{plot_name}', dependencies=[Depends(require_auth)], tags=['metrics'])
def api_get_plot(plot_name: str, store: ArtifactStore = Depends(get_store)):
    if '/' in plot_name or '\\' in plot_name or '..' in plot_name or not plot_name.lower().endswith('.png'):
        raise HTTPException(status_code=400, detail='Invalid plot filename')
    raw = store.read_bytes(f'plots/{plot_name}')
    if raw is None:
        raise HTTPException(status_code=404, detail=f'Plot not found: {plot_name}')
    return Response(content=raw, media_type='image/png')


@app.get('/api/analysis', dependencies=[Depends(require_auth)], tags=['analysis'])
def api_get_analysis(store: ArtifactStore = Depends(get_store)) -> dict[str, Any]:
    report = store.read_json('analysis/latest_report.json')
    if report is None:
        bundle = store.get_all_metrics_bundle()
        report = run_gemini_analysis(bundle, api_key='', model='')
        report['cached'] = False
    else:
        report['cached'] = True
    return report


@app.post('/api/analysis/run', dependencies=[Depends(require_auth)], tags=['analysis'])
def api_run_analysis(
    body: AnalysisRunRequest | None = None,
    store: ArtifactStore = Depends(get_store),
) -> dict[str, Any]:
    bundle = store.get_all_metrics_bundle()
    model_override = body.model if body else ''
    report = run_gemini_analysis(
        bundle,
        api_key=os.environ.get('GEMINI_API_KEY', ''),
        model=model_override or os.environ.get('GEMINI_MODEL', 'gemini-2.5-flash'),
    )
    store.write_json('analysis/latest_report.json', report)
    store.write_text('analysis/latest_report.md', report.get('markdown', '') + '\n')
    return report


@app.get('/api/commands', dependencies=[Depends(require_auth)], tags=['control'])
def api_list_commands(
    limit: int = Query(default=30, ge=1, le=100),
    store: ArtifactStore = Depends(get_store),
) -> dict[str, Any]:
    return {'commands': store.list_commands(limit=limit)}


@app.post('/api/commands', dependencies=[Depends(require_auth)], tags=['control'])
def api_enqueue_command(
    body: CommandCreateRequest,
    store: ArtifactStore = Depends(get_store),
) -> dict[str, Any]:
    try:
        return store.enqueue_command(action=body.action, params=body.params, source=body.source)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get('/api/config', dependencies=[Depends(require_auth)], tags=['control'])
def api_get_config(store: ArtifactStore = Depends(get_store)) -> dict[str, Any]:
    return store.get_config()


@app.put('/api/config', dependencies=[Depends(require_auth)], tags=['control'])
def api_update_config(
    body: ConfigUpdateRequest,
    store: ArtifactStore = Depends(get_store),
) -> dict[str, Any]:
    patch = body.model_dump(exclude_none=True)
    if 'gpu_node' in patch:
        try:
            patch['gpu_node'] = normalize_gpu_node(patch['gpu_node'])
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    wh = str(patch.get('recovery_webhook_url', '') or '').strip()
    if wh:
        ok, reason = is_safe_webhook_url(wh)
        if not ok:
            raise HTTPException(status_code=400, detail=f'Invalid recovery_webhook_url: {reason}')
    return store.update_config(patch)


@app.post('/api/watchdog/check', dependencies=[Depends(require_auth)], tags=['control'])
def api_watchdog_check(
    body: WatchdogCheckRequest | None = None,
    store: ArtifactStore = Depends(get_store),
) -> dict[str, Any]:
    req = body or WatchdogCheckRequest()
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
    if (
        req.auto_enqueue
        and telemetry['needs_recovery']
        and telemetry['can_auto_recover']
        and telemetry.get('recommended_command')
    ):
        rec = telemetry['recommended_command']
        enqueued_command = store.enqueue_command(
            action=rec['action'],
            params=rec['params'],
            source=(req.source or 'watchdog').strip() or 'watchdog',
        )
    return {
        'telemetry': telemetry,
        'enqueued_command': enqueued_command,
    }


@app.post('/api/watchdog/test-webhook', dependencies=[Depends(require_auth)], tags=['control'])
def api_watchdog_test_webhook(
    body: WebhookTestRequest | None = None,
    store: ArtifactStore = Depends(get_store),
) -> dict[str, Any]:
    cfg = store.get_config()
    target_url = ((body.webhook_url if body else '') or cfg.get('recovery_webhook_url') or '').strip()
    if not target_url:
        raise HTTPException(status_code=400, detail='No recovery_webhook_url provided or configured')
    safe_ok, safe_reason = is_safe_webhook_url(target_url)
    if not safe_ok:
        raise HTTPException(status_code=400, detail=safe_reason)

    bundle = store.get_all_metrics_bundle()
    commands = store.list_commands(limit=10)
    telemetry = parse_live_telemetry(
        bundle['live_status'],
        bundle['train_status'],
        bundle['log_tail'],
        commands=commands,
        stale_threshold_sec=int(cfg.get('stale_threshold_sec', 240)),
        recovery_cooldown_sec=int(cfg.get('recovery_cooldown_sec', 180)),
    )
    msg = (
        f"[CIFAR-10 Cloud Hub] Webhook テスト送信\n"
        f"現在状態: {telemetry['health_label']} / {telemetry['activity_label']}\n"
        f"最終更新: {telemetry['last_heartbeat_utc'] or '-'} ({telemetry['stale_age_label']})"
    )
    sent_ok, detail = send_recovery_webhook(target_url, {
        'event': 'test_webhook',
        'content': msg,
        'text': msg,
        'telemetry': {
            'health_state': telemetry['health_state'],
            'activity_label': telemetry['activity_label'],
            'last_heartbeat_utc': telemetry['last_heartbeat_utc'],
        },
    })
    return {'ok': sent_ok, 'detail': detail}


# ==============================================================================
# Streamable HTTP MCP Endpoint (JSON-RPC 2.0)
# ==============================================================================

@app.post('/mcp', dependencies=[Depends(require_auth)], tags=['mcp'])
async def api_mcp(request: Request, store: ArtifactStore = Depends(get_store)):
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse(
            status_code=400,
            content={'jsonrpc': '2.0', 'id': None, 'error': {'code': -32700, 'message': 'Parse error'}},
        )

    if isinstance(payload, list):
        responses = []
        for item in payload:
            if isinstance(item, dict):
                res = handle_mcp_request(item, store)
                if res is not None:
                    responses.append(res)
        if not responses:
            return Response(status_code=202)
        return JSONResponse(content=responses)

    if not isinstance(payload, dict):
        return JSONResponse(
            status_code=400,
            content={'jsonrpc': '2.0', 'id': None, 'error': {'code': -32600, 'message': 'Invalid Request'}},
        )

    res = handle_mcp_request(payload, store)
    if res is None:
        return Response(status_code=202)
    return JSONResponse(content=res)
