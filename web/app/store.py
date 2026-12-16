#!/usr/bin/env python3
"""
Unified Artifact & Command Store supporting both Google Cloud Storage (GCS) and local directories.
"""

from __future__ import annotations

import datetime
import json
import os
import re
import uuid
from pathlib import Path
from typing import Any

KNOWN_GPU_NODES = ('auto', 'gpu01', 'gpu02', 'gpu03', 'gpu05')
_GPU_NODE_RE = re.compile(r'^(?:gpu)?0?([0-9]{1,2})$')


def normalize_gpu_node(raw: Any) -> str:
    if raw is None:
        return 'auto'
    s = str(raw).strip().lower()
    if not s or s == 'auto':
        return 'auto'
    m = _GPU_NODE_RE.fullmatch(s)
    if m:
        num = int(m.group(1))
        if 1 <= num <= 99:
            return f'gpu{num:02d}'
    raise ValueError(f'Invalid gpu_node {raw!r}; expected auto or gpu01..gpu99')


DEFAULT_CONFIG: dict[str, Any] = {
    'auto_loop_enabled': False,
    'max_auto_steps': 2,
    'auto_steps_executed': 0,
    'poll_interval_sec': 15,
    'status_interval_sec': 60,
    'auto_recover_enabled': False,
    'max_auto_recoveries': 5,
    'auto_recoveries_executed': 0,
    'stale_threshold_sec': 240,
    'recovery_cooldown_sec': 180,
    'recovery_webhook_url': '',
    'gpu_node': 'auto',
}

ALLOWED_COMMAND_ACTIONS = frozenset({
    'start_phase1',
    'start_phase2',
    'retrain_models',
    'run_stage0',
    'run_stage1',
    'run_stage2',
    'run_stage3',
    'run_stage4',
    'run_stage5',
    'optimize_ensemble',
    'run_analysis',
    'pull_artifacts',
    'switch_node',
    'self_update',
    'stop',
})


def _parse_gcs_uri(uri: str) -> tuple[str, str]:
    raw = uri.strip()
    if raw.startswith('gs://'):
        raw = raw[5:]
    bucket_name, _, prefix = raw.partition('/')
    return bucket_name.strip(), prefix.strip('/')


def _clean_rel_path(rel_path: str) -> str:
    norm = rel_path.replace('\\', '/').lstrip('/')
    parts = [p for p in norm.split('/') if p and p != '.']
    if any(p == '..' for p in parts):
        raise ValueError(f'Unsafe relative path: {rel_path!r}')
    return '/'.join(parts)


class ArtifactStore:
    """Reads/writes metrics, plots, analysis reports, config, and command queue from GCS or local dir."""

    def __init__(self, gcs_bucket: str = '', local_dir: str = '') -> None:
        self.gcs_bucket_uri = gcs_bucket.strip()
        self.local_dir = Path(local_dir).resolve() if local_dir else None

        if self.gcs_bucket_uri:
            self.mode = 'gcs'
            self.bucket_name, self.base_prefix = _parse_gcs_uri(self.gcs_bucket_uri)
            self._gcs_client = None
            self._gcs_bucket = None
        else:
            self.mode = 'local'
            if self.local_dir is None:
                self.local_dir = Path('./remote_outputs').resolve()
            self.local_dir.mkdir(parents=True, exist_ok=True)
            self.bucket_name = ''
            self.base_prefix = str(self.local_dir)

    def _get_bucket(self):
        if self._gcs_bucket is None:
            from google.cloud import storage  # lazy import so local dev/tests work without GCS SDK
            self._gcs_client = storage.Client()
            self._gcs_bucket = self._gcs_client.bucket(self.bucket_name)
        return self._gcs_bucket

    def _blob_name(self, rel_path: str) -> str:
        clean = _clean_rel_path(rel_path)
        return f'{self.base_prefix}/{clean}' if self.base_prefix else clean

    def _local_path(self, rel_path: str) -> Path:
        assert self.local_dir is not None
        clean = _clean_rel_path(rel_path)
        target = (self.local_dir / clean).resolve()
        if self.local_dir not in target.parents and target != self.local_dir:
            raise ValueError(f'Path escapes local store: {rel_path!r}')
        return target

    def read_bytes(self, rel_path: str) -> bytes | None:
        if self.mode == 'gcs':
            blob = self._get_bucket().blob(self._blob_name(rel_path))
            if not blob.exists():
                return None
            return blob.download_as_bytes()
        path = self._local_path(rel_path)
        if not path.is_file():
            return None
        return path.read_bytes()

    def write_bytes(self, rel_path: str, data: bytes, content_type: str = 'application/octet-stream') -> None:
        if self.mode == 'gcs':
            blob = self._get_bucket().blob(self._blob_name(rel_path))
            blob.upload_from_string(data, content_type=content_type)
            return
        path = self._local_path(rel_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + '.tmp')
        tmp.write_bytes(data)
        os.replace(tmp, path)

    def read_text(self, rel_path: str) -> str | None:
        raw = self.read_bytes(rel_path)
        if raw is None:
            return None
        return raw.decode('utf-8', errors='replace')

    def write_text(self, rel_path: str, text: str, content_type: str = 'text/plain; charset=utf-8') -> None:
        self.write_bytes(rel_path, text.encode('utf-8'), content_type=content_type)

    def read_json(self, rel_path: str) -> Any:
        txt = self.read_text(rel_path)
        if txt is None:
            return None
        try:
            return json.loads(txt)
        except json.JSONDecodeError:
            return None

    def write_json(self, rel_path: str, obj: Any) -> None:
        self.write_text(
            rel_path,
            json.dumps(obj, indent=2, ensure_ascii=False) + '\n',
            content_type='application/json; charset=utf-8',
        )

    def list_prefix(self, rel_prefix: str) -> list[str]:
        clean_prefix = _clean_rel_path(rel_prefix)
        if self.mode == 'gcs':
            full_prefix = self._blob_name(clean_prefix)
            if full_prefix and not full_prefix.endswith('/'):
                full_prefix += '/'
            blobs = self._get_bucket().list_blobs(prefix=full_prefix)
            strip_len = len(self.base_prefix) + 1 if self.base_prefix else 0
            out = []
            for b in blobs:
                if b.name.endswith('/'):
                    continue
                rel = b.name[strip_len:] if strip_len and b.name.startswith(self.base_prefix + '/') else b.name
                out.append(rel)
            return sorted(out)

        assert self.local_dir is not None
        target = self._local_path(clean_prefix)
        if not target.is_dir():
            return []
        out = []
        for p in sorted(target.rglob('*')):
            if p.is_file() and not p.name.endswith('.tmp'):
                out.append(p.relative_to(self.local_dir).as_posix())
        return sorted(out)

    def get_all_metrics_bundle(self) -> dict[str, Any]:
        live_status = self.read_json('live_status.json') or {}
        train_status = self.read_json('train_status.json') or (live_status.get('train_status') or {})
        final_summary = self.read_json('final_summary.json') or (live_status.get('final_summary') or {})
        ensemble_opt = self.read_json('ensemble_opt_summary.json') or {}
        v5_frozen = self.read_json('v5_frozen_ensemble.json') or {}
        v5_stage5_report = self.read_json('v5_stage5_test_report.json') or {}

        stage_reports: dict[str, Any] = {}
        for idx in ('0', '1', '2', '3'):
            rep = self.read_json(f'stage{idx}_report.json')
            if isinstance(rep, dict):
                stage_reports[f'stage{idx}'] = rep

        val_histories: dict[str, Any] = {}
        for rel in self.list_prefix('metrics'):
            if rel.endswith('_history.json'):
                data = self.read_json(rel)
                if isinstance(data, dict):
                    val_histories[os.path.basename(rel)] = data

        plots: list[str] = []
        for rel in self.list_prefix('plots'):
            if rel.lower().endswith('.png'):
                plots.append(os.path.basename(rel))

        log_tail: list[str] = live_status.get('log_tail') or []
        if not log_tail:
            log_txt = self.read_text('train.log')
            if log_txt:
                log_tail = log_txt.splitlines()[-40:]

        return {
            'live_status': live_status,
            'train_status': train_status,
            'final_summary': final_summary,
            'ensemble_opt_summary': ensemble_opt,
            'v5_frozen_ensemble': v5_frozen,
            'v5_stage5_report': v5_stage5_report,
            'stage_reports': stage_reports,
            'val_histories': val_histories,
            'plots': plots,
            'log_tail': log_tail,
        }

    def get_config(self) -> dict[str, Any]:
        cfg = dict(DEFAULT_CONFIG)
        saved = self.read_json('control/config.json')
        if isinstance(saved, dict):
            cfg.update(saved)
        return cfg

    def update_config(self, patch: dict[str, Any]) -> dict[str, Any]:
        cfg = self.get_config()
        if 'auto_loop_enabled' in patch:
            cfg['auto_loop_enabled'] = bool(patch['auto_loop_enabled'])
        if 'max_auto_steps' in patch:
            cfg['max_auto_steps'] = max(0, min(20, int(patch['max_auto_steps'])))
        if 'auto_steps_executed' in patch:
            cfg['auto_steps_executed'] = max(0, int(patch['auto_steps_executed']))
        if 'poll_interval_sec' in patch:
            cfg['poll_interval_sec'] = max(5, min(300, int(patch['poll_interval_sec'])))
        if 'status_interval_sec' in patch:
            cfg['status_interval_sec'] = max(15, min(600, int(patch['status_interval_sec'])))
        if 'auto_recover_enabled' in patch:
            cfg['auto_recover_enabled'] = bool(patch['auto_recover_enabled'])
        if 'max_auto_recoveries' in patch:
            cfg['max_auto_recoveries'] = max(0, min(20, int(patch['max_auto_recoveries'])))
        if 'auto_recoveries_executed' in patch:
            cfg['auto_recoveries_executed'] = max(0, int(patch['auto_recoveries_executed']))
        if 'stale_threshold_sec' in patch:
            cfg['stale_threshold_sec'] = max(60, min(1800, int(patch['stale_threshold_sec'])))
        if 'recovery_cooldown_sec' in patch:
            cfg['recovery_cooldown_sec'] = max(60, min(1800, int(patch['recovery_cooldown_sec'])))
        if 'recovery_webhook_url' in patch:
            cfg['recovery_webhook_url'] = str(patch['recovery_webhook_url'] or '').strip()
        if 'gpu_node' in patch:
            cfg['gpu_node'] = normalize_gpu_node(patch['gpu_node'])
        cfg['updated_at'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        self.write_json('control/config.json', cfg)
        return cfg

    def enqueue_command(
        self,
        action: str,
        params: dict[str, Any] | None = None,
        source: str = 'web',
    ) -> dict[str, Any]:
        if action not in ALLOWED_COMMAND_ACTIONS:
            raise ValueError(f'Unsupported action {action!r}; expected one of {sorted(ALLOWED_COMMAND_ACTIONS)}')
        clean_params = dict(params or {})
        if (action == 'run_stage5' or str(clean_params.get('stage', '')) == '5') and not bool(clean_params.get('confirm_final_test')):
            raise ValueError('Stage 5 Test evaluation requires params.confirm_final_test=True')
        if 'gpu_node' in clean_params:
            clean_params['gpu_node'] = normalize_gpu_node(clean_params['gpu_node'])
        now = datetime.datetime.now(datetime.timezone.utc)
        stamp = now.strftime('%Y%m%dT%H%M%SZ')
        short_id = uuid.uuid4().hex[:8]
        cmd_id = f'{stamp}_{short_id}'
        rel_path = f'control/commands/{cmd_id}.json'
        cmd = {
            'id': cmd_id,
            'rel_path': rel_path,
            'action': action,
            'params': clean_params,
            'source': source,
            'status': 'pending',
            'created_at': now.isoformat(),
            'updated_at': now.isoformat(),
            'result': None,
            'error': None,
        }
        self.write_json(rel_path, cmd)
        return cmd

    def list_commands(self, limit: int = 30) -> list[dict[str, Any]]:
        paths = self.list_prefix('control/commands')
        items: list[dict[str, Any]] = []
        for p in sorted(paths, reverse=True):
            if not p.endswith('.json'):
                continue
            obj = self.read_json(p)
            if isinstance(obj, dict):
                obj.setdefault('rel_path', p)
                items.append(obj)
            if len(items) >= limit:
                break
        items.sort(key=lambda x: str(x.get('created_at', '')), reverse=True)
        return items[:limit]

    def update_command(self, cmd: dict[str, Any]) -> dict[str, Any]:
        rel_path = cmd.get('rel_path') or f"control/commands/{cmd['id']}.json"
        cmd['updated_at'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        self.write_json(rel_path, cmd)
        return cmd


def create_store_from_env() -> ArtifactStore:
    gcs_bucket = os.environ.get('GCS_BUCKET', '').strip()
    local_dir = os.environ.get('LOCAL_DATA_DIR', '').strip()
    return ArtifactStore(gcs_bucket=gcs_bucket, local_dir=local_dir)
