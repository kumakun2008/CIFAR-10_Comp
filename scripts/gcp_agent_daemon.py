#!/usr/bin/env python3
"""
GCP VM Control-Plane Daemon for CIFAR-10 Cloud Lab

Bridges the private GCP VM (`cifar10-controller`), GCS (`ArtifactStore`),
the remote GPU server (`gpu.aimpast.com`), and the Gemini Error Analyzer:
  1. Reuses an already-live Jupyter tunnel in `.env` (such as a running tmux session)
     or optionally opens its own `GpuSshColabTunnel`.
  2. Polls `control/commands/*.json` in GCS for Web / MCP / Agent actions
     (`start_phase1`, `start_phase2`, `retrain_models`, `optimize_ensemble`,
      `run_analysis`, `pull_artifacts`, `stop`).
  3. Periodically syncs `live_status.json`, `*_val_history.json`, `final_summary.json`,
     `ensemble_opt_summary.json`, `train.log`, and `plots/*.png` to GCS.
  4. Automatically runs Gemini error analysis upon run completion and, when
     `auto_loop_enabled` is turned on, autonomously executes the recommended
     next step (`start_phase2` / `optimize_ensemble`) up to `max_auto_steps`.
"""

from __future__ import annotations

import argparse
import base64
import datetime
import hashlib
import json
import os
import shutil
import ssl
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import zlib
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / 'scripts'))
sys.path.insert(0, str(REPO_ROOT / 'web'))

import jupyter_remote_runner as jrr  # noqa: E402
import run_with_gpussh as rwg  # noqa: E402
from app.analyzer import run_gemini_analysis  # noqa: E402
from app.log_parser import parse_live_telemetry, send_recovery_webhook  # noqa: E402
from app.store import ArtifactStore, normalize_gpu_node  # noqa: E402

TRAIN_SCRIPT = REPO_ROOT / 'scripts' / 'train_cifar10_998.py'
OPT_SCRIPT = REPO_ROOT / 'scripts' / 'optimize_ensemble.py'


def _get_git_short_rev(repo_root: Path) -> str:
    try:
        proc = subprocess.run(
            ['git', 'rev-parse', '--short', 'HEAD'],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return 'unknown'


def _probe_jupyter_url(raw_url: str, insecure: bool = False, timeout: float = 10.0) -> bool:
    if not raw_url:
        return False
    try:
        base_url, token = jrr.parse_jupyter_url(raw_url)
        api_url = f'{base_url}/api'
        if token:
            api_url = f"{api_url}?token={urllib.parse.quote(token, safe='')}"
        headers = {'Authorization': f'token {token}'} if token else {}
        ctx = ssl.create_default_context()
        if insecure:
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
        req = urllib.request.Request(api_url, headers=headers, method='GET')
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            return resp.status == 200
    except Exception:
        return False


def _sync_local_dir_to_store(local_dir: Path, store: ArtifactStore) -> list[str]:
    synced: list[str] = []
    if not local_dir.is_dir():
        return synced

    single_files = [
        ('final_summary.json', 'application/json; charset=utf-8'),
        ('train_status.json', 'application/json; charset=utf-8'),
        ('ensemble_opt_summary.json', 'application/json; charset=utf-8'),
        ('v5_frozen_ensemble.json', 'application/json; charset=utf-8'),
        ('v5_stage5_test_report.json', 'application/json; charset=utf-8'),
        ('stage0_report.json', 'application/json; charset=utf-8'),
        ('stage1_report.json', 'application/json; charset=utf-8'),
        ('stage2_report.json', 'application/json; charset=utf-8'),
        ('stage3_report.json', 'application/json; charset=utf-8'),
        ('train.log', 'text/plain; charset=utf-8'),
    ]
    for fn, ctype in single_files:
        p = local_dir / fn
        if p.is_file():
            store.write_bytes(fn, p.read_bytes(), content_type=ctype)
            synced.append(fn)

    metrics_dir = local_dir / 'metrics'
    if metrics_dir.is_dir():
        for p in sorted(metrics_dir.glob('*_history.json')):
            rel = f'metrics/{p.name}'
            store.write_bytes(rel, p.read_bytes(), content_type='application/json; charset=utf-8')
            synced.append(rel)

    plots_dir = local_dir / 'plots'
    if plots_dir.is_dir():
        for p in sorted(plots_dir.glob('*.png')):
            rel = f'plots/{p.name}'
            store.write_bytes(rel, p.read_bytes(), content_type='image/png')
            synced.append(rel)

    return synced


def _run_remote_optimize_ensemble(
    client: jrr.JupyterRemoteClient,
    remote_work_dir: str,
    opt_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not OPT_SCRIPT.is_file():
        raise FileNotFoundError(f'Missing optimize_ensemble.py at {OPT_SCRIPT}')
    cli_flags: list[str] = []
    if isinstance(opt_params, dict):
        for key, flag, cast_fn in (
            ('source', '--source', str),
            ('models', '--models', str),
            ('min_weight', '--min-weight', float),
            ('max_weight', '--max-weight', float),
            ('min_temp', '--min-temp', float),
            ('max_temp', '--max-temp', float),
            ('reg_lambda', '--reg-lambda', float),
            ('cv_folds', '--cv-folds', int),
        ):
            if key in opt_params and opt_params[key] is not None and str(opt_params[key]).strip() != '':
                val = opt_params[key]
                if key == 'models' and isinstance(val, list):
                    val = ','.join(str(m) for m in val)
                cli_flags.extend([flag, str(cast_fn(val))])

    raw_bytes = OPT_SCRIPT.read_bytes()
    encoded = base64.b64encode(zlib.compress(raw_bytes, level=9)).decode('ascii')
    work_expr = jrr._remote_work_dir_expr(remote_work_dir)

    code = f"""
import base64, json, os, subprocess, sys, zlib
work_dir = {work_expr}
cloud_dir = os.path.join(work_dir, 'cifar10_cloud')
ckpt_dir = os.path.join(work_dir, 'checkpoints_v4_998')
os.makedirs(cloud_dir, exist_ok=True)
opt_path = os.path.join(cloud_dir, 'optimize_ensemble.py')
with open(opt_path + '.tmp', 'wb') as f:
    f.write(zlib.decompress(base64.b64decode({encoded!r})))
os.replace(opt_path + '.tmp', opt_path)

proc = subprocess.run(
    [sys.executable, '-u', opt_path, '--ckpt-dir', ckpt_dir] + {cli_flags!r},
    cwd=work_dir,
    capture_output=True,
    text=True,
    timeout=180,
)
summary = None
sum_path = os.path.join(ckpt_dir, 'ensemble_opt_summary.json')
if os.path.isfile(sum_path):
    with open(sum_path, 'r', encoding='utf-8') as f:
        summary = json.load(f)
frozen_cfg = None
frozen_path = os.path.join(ckpt_dir, 'v5_frozen_ensemble.json')
if os.path.isfile(frozen_path):
    with open(frozen_path, 'r', encoding='utf-8') as f:
        frozen_cfg = json.load(f)
print({jrr.REMOTE_EXEC_MARKER!r} + json.dumps({{
    'returncode': proc.returncode,
    'stdout': proc.stdout[-2000:],
    'stderr': proc.stderr[-2000:],
    'summary': summary,
    'frozen_config': frozen_cfg,
}}, ensure_ascii=False))
"""
    res = client.execute_json(code, exec_timeout=210)
    if res.get('returncode') != 0:
        raise RuntimeError(
            f"optimize_ensemble.py exited with {res.get('returncode')}:\n"
            f"{res.get('stdout', '')}\n{res.get('stderr', '')}"
        )
    return res


def _run_remote_pull_and_sync(
    client: jrr.JupyterRemoteClient,
    remote_work_dir: str,
    local_out_dir: Path,
    store: ArtifactStore,
) -> list[str]:
    jrr.pull_artifacts(
        client,
        remote_work_dir=remote_work_dir,
        local_out_dir=local_out_dir,
        include_weights=False,
        gcs_bucket='',
    )
    return _sync_local_dir_to_store(local_out_dir, store)


def _pull_extra_opt_summary(client: jrr.JupyterRemoteClient, remote_work_dir: str, local_out_dir: Path, store: ArtifactStore) -> None:
    work_expr = jrr._remote_work_dir_expr(remote_work_dir)
    code = f"""
import json, os
work_dir = {work_expr}
p = os.path.join(work_dir, 'checkpoints_v4_998', 'ensemble_opt_summary.json')
obj = None
if os.path.isfile(p):
    with open(p, 'r', encoding='utf-8') as f:
        obj = json.load(f)
print({jrr.REMOTE_EXEC_MARKER!r} + json.dumps({{'summary': obj}}, ensure_ascii=False))
"""
    res = client.execute_json(code, exec_timeout=60)
    summary = res.get('summary')
    if isinstance(summary, dict):
        local_out_dir.mkdir(parents=True, exist_ok=True)
        out_p = local_out_dir / 'ensemble_opt_summary.json'
        out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        store.write_json('ensemble_opt_summary.json', summary)


class GcpAgentDaemon:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.repo_root = REPO_ROOT
        self.daemon_commit = _get_git_short_rev(self.repo_root)
        self.env_path = Path(args.env_file)
        self.output_dir = Path(args.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.gpussh_path = Path(args.gpussh_path)
        self.store = ArtifactStore(gcs_bucket=args.gcs_bucket, local_dir=args.local_store)
        self.tunnel: rwg.GpuSshColabTunnel | None = None
        self.active_node: str = ''
        self._tunnel_probe_failures = 0
        self.last_status_sync = 0.0

    def _exec_restart(self) -> None:
        print('[Daemon] Restarting process in-place via os.execv...', flush=True)
        sys.stdout.flush()
        sys.stderr.flush()
        self.close()
        os.execv(sys.executable, [sys.executable, '-u', str(Path(__file__).resolve()), *sys.argv[1:]])

    def _run_self_update(self, params: dict[str, Any]) -> tuple[str, bool]:
        before_rev = _get_git_short_rev(self.repo_root)
        pull_env = dict(os.environ, GIT_TERMINAL_PROMPT='0')
        proc = subprocess.run(
            ['git', 'pull', '--ff-only', 'origin', 'main'],
            cwd=str(self.repo_root),
            env=pull_env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if proc.returncode != 0:
            err_msg = (proc.stderr or proc.stdout).strip()[:400]
            raise RuntimeError(f'git pull failed (rc={proc.returncode}): {err_msg}')

        after_rev = _get_git_short_rev(self.repo_root)
        check_files = [
            str(self.repo_root / rel)
            for rel in (
                'scripts/gcp_agent_daemon.py',
                'scripts/run_with_gpussh.py',
                'scripts/jupyter_remote_runner.py',
                'scripts/optimize_ensemble.py',
            )
            if (self.repo_root / rel).is_file()
        ]
        if check_files:
            cp = subprocess.run(
                [sys.executable, '-m', 'py_compile', *check_files],
                cwd=str(self.repo_root),
                capture_output=True,
                text=True,
                timeout=30,
            )
            if cp.returncode != 0:
                cp_msg = (cp.stderr or cp.stdout).strip()[:400]
                raise RuntimeError(f'Syntax check failed after pull (skipping restart): {cp_msg}')

        self.daemon_commit = after_rev
        allow_restart = bool(params.get('restart', True)) and (not self.args.once)
        force_restart = bool(params.get('force_restart', False))
        changed = (before_rev != after_rev)
        should_restart = allow_restart and (changed or force_restart)

        if should_restart and changed:
            msg = f'updated {before_rev} -> {after_rev}; restarting daemon'
        elif should_restart:
            msg = f'restarting daemon at {after_rev} (forced)'
        elif changed:
            msg = f'updated {before_rev} -> {after_rev} (no restart)'
        else:
            msg = f'already up-to-date ({after_rev})'
        return msg, should_restart

    def close(self) -> None:
        if self.tunnel is not None:
            self.tunnel.stop()
            self.tunnel = None
        self.active_node = ''
        self._tunnel_probe_failures = 0

    def resolve_target_node(self, requested_node: str | None = None) -> str:
        if requested_node is not None and str(requested_node).strip():
            return normalize_gpu_node(requested_node)
        try:
            cfg = self.store.get_config()
            cfg_node = cfg.get('gpu_node')
            if cfg_node:
                return normalize_gpu_node(cfg_node)
        except Exception:
            pass
        return normalize_gpu_node(getattr(self.args, 'node', 'auto'))

    def get_client(
        self,
        allow_launch_tunnel: bool = False,
        requested_node: str = '',
        force_relaunch: bool = False,
    ) -> jrr.JupyterRemoteClient | None:
        target_node = self.resolve_target_node(requested_node)
        needs_node_switch = (target_node != 'auto') and (self.active_node != target_node)

        if self.tunnel is not None and (force_relaunch or (allow_launch_tunnel and needs_node_switch)):
            print(
                f'[Daemon] Switching managed gpussh tunnel: {self.active_node or "unknown"} -> {target_node}',
                flush=True,
            )
            self.close()

        # 1. Reuse active tunnel from .env (e.g. existing tmux run)
        if not force_relaunch:
            live_url = rwg._get_live_env_url(self.env_path, insecure=self.args.insecure)
            env_node = rwg._get_env_active_node(self.env_path)
            if not live_url:
                env_url = os.environ.get('JUPYTER_RUNTIME_URL', '').strip()
                if _probe_jupyter_url(env_url, insecure=self.args.insecure):
                    live_url = env_url

            if live_url:
                if not (allow_launch_tunnel and target_node != 'auto' and env_node != target_node):
                    self._tunnel_probe_failures = 0
                    if env_node:
                        self.active_node = env_node
                    return jrr.JupyterRemoteClient(
                        raw_url=live_url,
                        token=os.environ.get('JUPYTER_TOKEN', ''),
                        timeout=30,
                        verify_ssl=(not self.args.insecure),
                        cookie=os.environ.get('JUPYTER_COOKIE', ''),
                    )

        # 2. Check our own managed tunnel if active
        if self.tunnel is not None:
            if self.tunnel.is_alive() and self.tunnel.detected_url:
                if _probe_jupyter_url(self.tunnel.detected_url, insecure=self.args.insecure, timeout=10.0):
                    self._tunnel_probe_failures = 0
                    if self.tunnel.assigned_node:
                        self.active_node = self.tunnel.assigned_node
                    return jrr.JupyterRemoteClient(
                        raw_url=self.tunnel.detected_url,
                        verify_ssl=(not self.args.insecure),
                    )
                self._tunnel_probe_failures += 1
                if self._tunnel_probe_failures < 3:
                    print(
                        f'[Daemon Warning] Managed tunnel probe timed out ({self._tunnel_probe_failures}/3); '
                        'keeping gpussh tunnel alive in case GPU container is busy with checkpoint I/O.',
                        flush=True,
                    )
                    return None
                print(
                    '[Daemon Warning] Managed tunnel unresponsive for 3 consecutive probes; resetting tunnel.',
                    flush=True,
                )
            self.close()

        # 3. Launch managed gpussh tunnel only when explicitly allowed and script exists
        if allow_launch_tunnel and self.args.manage_tunnel and self.gpussh_path.is_file():
            try:
                still_held_url = rwg._get_live_env_url(self.env_path, insecure=self.args.insecure)
                alt_port = 8889 if still_held_url else 0
                self.tunnel = rwg.GpuSshColabTunnel(
                    self.gpussh_path,
                    node=target_node,
                    local_port=alt_port,
                )
                url = self.tunnel.start_and_wait_url(timeout=self.args.url_timeout)
                resolved_node = self.tunnel.assigned_node or ('' if target_node == 'auto' else target_node)
                self.active_node = resolved_node
                rwg.update_env_jupyter_url(self.env_path, url, active_node=resolved_node)
                self._tunnel_probe_failures = 0
                return jrr.JupyterRemoteClient(raw_url=url, verify_ssl=(not self.args.insecure))
            except Exception as e:
                print(f'[Daemon Warning] Failed to open managed gpussh tunnel: {e}', flush=True)
                self.close()
        return None

    def run_analysis_and_save(self) -> dict[str, Any]:
        bundle = self.store.get_all_metrics_bundle()
        report = run_gemini_analysis(
            bundle,
            api_key=os.environ.get('GEMINI_API_KEY', ''),
            model=os.environ.get('GEMINI_MODEL', 'gemini-2.5-flash'),
        )
        self.store.write_json('analysis/latest_report.json', report)
        self.store.write_text('analysis/latest_report.md', report.get('markdown', '') + '\n')

        analysis_dir = self.output_dir / 'analysis'
        analysis_dir.mkdir(parents=True, exist_ok=True)
        (analysis_dir / 'latest_report.json').write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8'
        )
        (analysis_dir / 'latest_report.md').write_text(report.get('markdown', '') + '\n', encoding='utf-8')
        return report

    def sync_remote_status(self) -> dict[str, Any] | None:
        client = self.get_client(allow_launch_tunnel=False)
        if client is None:
            return None
        try:
            st = jrr.fetch_remote_status(client, self.args.remote_work_dir, log_lines=30)
            st['gpu_node'] = self.active_node or rwg._get_env_active_node(self.env_path) or None
            st['configured_gpu_node'] = self.resolve_target_node()
            st['daemon_commit'] = self.daemon_commit
            self.store.write_json('live_status.json', st)
            ts = st.get('train_status')
            if isinstance(ts, dict):
                self.store.write_json('train_status.json', ts)
            _run_remote_pull_and_sync(client, self.args.remote_work_dir, self.output_dir, self.store)
            _pull_extra_opt_summary(client, self.args.remote_work_dir, self.output_dir, self.store)
            return st
        except Exception as e:
            print(f'[Daemon Warning] Status sync error: {e}', flush=True)
            return None

    def execute_command(self, cmd: dict[str, Any]) -> None:
        action = cmd.get('action', '')
        params = cmd.get('params') or {}
        print(f"[Daemon] Executing command {cmd.get('id')} ({action}) params={params}", flush=True)

        cmd['status'] = 'running'
        self.store.update_command(cmd)

        try:
            if action == 'run_analysis':
                rep = self.run_analysis_and_save()
                cmd['status'] = 'completed'
                cmd['result'] = f"source={rep.get('source')} recommended={rep.get('recommended_action')}"
                self.store.update_command(cmd)
                return

            if action == 'set_auto_loop':
                cfg = self.store.update_config(params)
                cmd['status'] = 'completed'
                cmd['result'] = json.dumps(cfg, ensure_ascii=False)
                self.store.update_command(cmd)
                return

            if action == 'self_update':
                msg, should_restart = self._run_self_update(params)
                cmd['status'] = 'completed'
                cmd['result'] = msg
                self.store.update_command(cmd)
                if should_restart:
                    self._exec_restart()
                return

            if action == 'switch_node':
                target_node = normalize_gpu_node(params.get('gpu_node') or 'auto')
                self.store.update_config({'gpu_node': target_node})
                client = self.get_client(allow_launch_tunnel=True, requested_node=target_node, force_relaunch=True)
                if client is None:
                    raise RuntimeError(f'Failed to connect to GPU node={target_node}')
                self.sync_remote_status()
                cmd['status'] = 'completed'
                cmd['result'] = f'connected node={self.active_node or target_node}'
                self.store.update_command(cmd)
                return

            if action == 'stop':
                client = self.get_client(allow_launch_tunnel=False)
                if client is None:
                    raise RuntimeError('Active Jupyter tunnel unavailable on gpu.aimpast.com')
                ns = argparse.Namespace(remote_work_dir=self.args.remote_work_dir)
                jrr.cmd_stop(client, ns)
                cmd['status'] = 'completed'
                cmd['result'] = 'stop signal sent'
                self.store.update_command(cmd)
                return

            req_node = normalize_gpu_node(params.get('gpu_node')) if params.get('gpu_node') else ''
            if req_node:
                self.store.update_config({'gpu_node': req_node})

            stage_action_map = {
                'run_stage0': '0',
                'run_stage1': '1',
                'run_stage2': '2',
                'run_stage3': '3',
                'run_stage4': '4',
                'run_stage5': '5',
            }
            train_actions = ('start_phase1', 'start_phase2', 'retrain_models', *stage_action_map.keys())
            allow_launch = action in (*train_actions, 'optimize_ensemble', 'pull_artifacts')
            client = self.get_client(allow_launch_tunnel=allow_launch, requested_node=req_node)
            if client is None:
                raise RuntimeError('Active Jupyter tunnel unavailable on gpu.aimpast.com')

            if action == 'pull_artifacts':
                synced = _run_remote_pull_and_sync(client, self.args.remote_work_dir, self.output_dir, self.store)
                _pull_extra_opt_summary(client, self.args.remote_work_dir, self.output_dir, self.store)
                cmd['status'] = 'completed'
                cmd['result'] = f'synced {len(synced)} files'
                self.store.update_command(cmd)
                return

            if action == 'optimize_ensemble':
                res = _run_remote_optimize_ensemble(client, self.args.remote_work_dir, opt_params=params)
                summary = res.get('summary')
                if isinstance(summary, dict):
                    self.store.write_json('ensemble_opt_summary.json', summary)
                    (self.output_dir / 'ensemble_opt_summary.json').write_text(
                        json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8'
                    )
                frozen_cfg = res.get('frozen_config')
                if isinstance(frozen_cfg, dict):
                    self.store.write_json('v5_frozen_ensemble.json', frozen_cfg)
                    (self.output_dir / 'v5_frozen_ensemble.json').write_text(
                        json.dumps(frozen_cfg, indent=2, ensure_ascii=False) + '\n', encoding='utf-8'
                    )
                rep = self.run_analysis_and_save()
                cmd['status'] = 'completed'
                cmd['result'] = f"ensemble optimized; next={rep.get('recommended_action')}"
                self.store.update_command(cmd)
                return

            if action in train_actions:
                models = params.get('models')
                models_arg = ','.join(models) if isinstance(models, list) and models else (str(models) if models else 'all')
                phase1_only = (action == 'start_phase1') or bool(params.get('phase1_only', False))
                force_retrain = bool(params.get('force_retrain', False))
                if action == 'retrain_models' and 'force_retrain' not in params:
                    force_retrain = True

                default_stage = stage_action_map.get(action)
                if not default_stage:
                    default_stage = '1' if action == 'start_phase1' else '4'
                stage_val = str(params.get('stage') or default_stage).strip()
                confirm_final_test = bool(params.get('confirm_final_test', False))
                if stage_val == '5' and not confirm_final_test:
                    raise ValueError('run_stage5 / stage=5 requires confirm_final_test=True')

                folds_raw = params.get('folds')
                folds_arg = ','.join(str(f) for f in folds_raw) if isinstance(folds_raw, list) else str(folds_raw or '')
                cv_raw = params.get('cv_models')
                cv_arg = ','.join(str(m) for m in cv_raw) if isinstance(cv_raw, list) else str(cv_raw or '')

                run_args = argparse.Namespace(
                    script=str(TRAIN_SCRIPT),
                    no_deploy=False,
                    stage=stage_val,
                    phase1_only=phase1_only,
                    models=models_arg,
                    cv_models=cv_arg,
                    folds=folds_arg,
                    no_fold_perturb=bool(params.get('no_fold_perturb', False)),
                    unified_224=bool(params.get('unified_224', False)),
                    convnext_final_size=params.get('convnext_final_size'),
                    norm_mode=str(params.get('norm_mode', '')),
                    stage0_resolutions=str(params.get('stage0_resolutions', '')),
                    effective_batch_size=params.get('effective_batch_size'),
                    clean_tail_epochs=params.get('clean_tail_epochs'),
                    p_mix=params.get('p_mix'),
                    force_retrain=force_retrain,
                    confirm_final_test=confirm_final_test,
                    allow_rerun_stage5=bool(params.get('allow_rerun_stage5', False)),
                    data_dir=str(params.get('data_dir', '')),
                    dry_run=bool(params.get('dry_run', False)),
                    remote_gcs_bucket='',
                    gcs_sync_weights=False,
                    remote_work_dir=self.args.remote_work_dir,
                )
                res = jrr.start_remote_training(client, run_args)
                cmd['status'] = 'completed'
                cmd['result'] = f"stage={stage_val} status={res.get('status')} pid={res.get('pid')}"
                self.store.update_command(cmd)
                return

            raise ValueError(f'Unknown command action: {action}')
        except Exception as e:
            print(f"[Daemon Error] Command {cmd.get('id')} ({action}) failed: {e}", flush=True)
            cmd['status'] = 'failed'
            cmd['error'] = f'{type(e).__name__}: {e}'
            self.store.update_command(cmd)

    def process_pending_commands(self) -> int:
        cmds = self.store.list_commands(limit=50)
        pending = [c for c in cmds if c.get('status') == 'pending']
        pending.sort(key=lambda x: str(x.get('created_at', '')))
        for c in pending:
            self.execute_command(c)
        return len(pending)

    def maybe_run_completion_loop(self) -> None:
        final_summary = self.store.read_json('final_summary.json')
        if not isinstance(final_summary, dict) or not final_summary:
            return
        train_status = self.store.read_json('train_status.json') or {}
        if train_status.get('state') not in ('completed', None, ''):
            # Avoid running completion loop mid-retrain if train_status says running
            if train_status.get('state') == 'running':
                return

        summary_bytes = json.dumps(final_summary, sort_keys=True, ensure_ascii=False).encode('utf-8')
        summary_hash = hashlib.sha256(summary_bytes).hexdigest()

        daemon_state = self.store.read_json('control/daemon_state.json') or {}
        if daemon_state.get('last_analyzed_summary_hash') == summary_hash:
            return

        print('[Daemon] Detected new completed final_summary.json; running Gemini error analysis...', flush=True)
        report = self.run_analysis_and_save()
        daemon_state['last_analyzed_summary_hash'] = summary_hash
        daemon_state['last_analyzed_at'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        self.store.write_json('control/daemon_state.json', daemon_state)

        webhook_url = self.args.webhook_url or os.environ.get('WEBHOOK_URL', '')
        if webhook_url:
            jrr.send_webhook(
                webhook_url,
                f"[CIFAR-10 Lab] 自動解析完了: {report.get('headline')} | 推奨={report.get('recommended_action')}",
            )

        cfg = self.store.get_config()
        rec_action = report.get('recommended_action', 'done')
        steps_done = int(cfg.get('auto_steps_executed', 0))
        max_steps = int(cfg.get('max_auto_steps', 2))

        if cfg.get('auto_loop_enabled') and steps_done < max_steps and rec_action in ('start_phase2', 'optimize_ensemble'):
            print(
                f"[Auto-Loop] Enqueuing recommended action {rec_action!r} "
                f"({steps_done + 1}/{max_steps})",
                flush=True,
            )
            queued = self.store.enqueue_command(
                action=rec_action,
                params=report.get('recommended_params') or {},
                source='auto-loop',
            )
            self.store.update_config({'auto_steps_executed': steps_done + 1})
            history = self.store.read_json('analysis/auto_loop_history.json')
            if not isinstance(history, list):
                history = []
            history.append({
                'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                'step': steps_done + 1,
                'summary_hash': summary_hash,
                'recommended_action': rec_action,
                'command_id': queued['id'],
            })
            self.store.write_json('analysis/auto_loop_history.json', history)

    def maybe_run_watchdog(self) -> None:
        live_status = self.store.read_json('live_status.json') or {}
        train_status = self.store.read_json('train_status.json') or (live_status.get('train_status') or {})
        commands = self.store.list_commands(limit=15)
        cfg = self.store.get_config()
        daemon_state = self.store.read_json('control/daemon_state.json') or {}

        telemetry = parse_live_telemetry(
            live_status,
            train_status,
            live_status.get('log_tail') or [],
            commands=commands,
            stale_threshold_sec=int(cfg.get('stale_threshold_sec', 240)),
            recovery_cooldown_sec=int(cfg.get('recovery_cooldown_sec', 180)),
        )

        if telemetry['health_state'] == 'COMPLETED':
            if int(cfg.get('auto_recoveries_executed', 0)) > 0:
                self.store.update_config({'auto_recoveries_executed': 0})
            return

        if not telemetry['needs_recovery']:
            return

        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        incident_key = f"{telemetry['health_state']}|{telemetry['last_heartbeat_utc']}"
        webhook_url = (
            cfg.get('recovery_webhook_url')
            or self.args.webhook_url
            or os.environ.get('WEBHOOK_URL', '')
        ).strip()

        alert_obj = self.store.read_json('control/alerts/latest_alert.json')
        if not isinstance(alert_obj, dict):
            alert_obj = {}

        if incident_key != daemon_state.get('last_alert_key'):
            alert_obj = {
                'timestamp': now_iso,
                'incident_key': incident_key,
                'health_state': telemetry['health_state'],
                'health_label': telemetry['health_label'],
                'activity_label': telemetry['activity_label'],
                'reason': telemetry['recovery_reason'],
                'last_heartbeat_utc': telemetry['last_heartbeat_utc'],
                'recommended_command': telemetry['recommended_command'],
                'auto_recovered': False,
                'recovery_command_id': None,
            }
            self.store.write_json('control/alerts/latest_alert.json', alert_obj)
            daemon_state['last_alert_key'] = incident_key
            daemon_state['last_alert_at'] = now_iso
            self.store.write_json('control/daemon_state.json', daemon_state)
            print(f"[Watchdog] Alert recorded: {telemetry['health_state']} | {telemetry['recovery_reason']}", flush=True)

            if webhook_url:
                msg = (
                    f"[CIFAR-10 Watchdog] 学習停止を検知しました\n"
                    f"状態: {telemetry['health_label']} / {telemetry['activity_label']}\n"
                    f"理由: {telemetry['recovery_reason']}\n"
                    f"最終更新: {telemetry['last_heartbeat_utc'] or '-'} ({telemetry['stale_age_label']})"
                )
                ok_wh, detail_wh = send_recovery_webhook(webhook_url, {
                    'event': 'training_stalled',
                    'content': msg,
                    'text': msg,
                    'alert': alert_obj,
                })
                print(f'[Watchdog] Stall webhook result: ok={ok_wh} ({detail_wh})', flush=True)

        rec_count = int(cfg.get('auto_recoveries_executed', 0))
        max_rec = int(cfg.get('max_auto_recoveries', 5))
        if (
            cfg.get('auto_recover_enabled')
            and rec_count < max_rec
            and telemetry.get('can_auto_recover')
            and telemetry.get('recommended_command')
        ):
            rec_cmd = telemetry['recommended_command']
            rec_params = dict(rec_cmd.get('params') or {})
            cfg_node = normalize_gpu_node(cfg.get('gpu_node') or 'auto')
            if cfg_node != 'auto' and not rec_params.get('gpu_node'):
                rec_params['gpu_node'] = cfg_node
            print(
                f"[Watchdog] Auto-recovering via {rec_cmd['action']} ({rec_count + 1}/{max_rec})...",
                flush=True,
            )
            queued = self.store.enqueue_command(
                action=rec_cmd['action'],
                params=rec_params,
                source='watchdog',
            )
            self.store.update_config({'auto_recoveries_executed': rec_count + 1})
            alert_obj['auto_recovered'] = True
            alert_obj['recovery_command_id'] = queued['id']
            alert_obj['recovered_at'] = now_iso
            self.store.write_json('control/alerts/latest_alert.json', alert_obj)

            if webhook_url:
                msg = (
                    f"[CIFAR-10 Watchdog] 自動復旧コマンドを投入しました ({rec_count + 1}/{max_rec})\n"
                    f"アクション: {queued['action']} (force_retrain=False) | ID: {queued['id']}"
                )
                ok_wh, detail_wh = send_recovery_webhook(webhook_url, {
                    'event': 'watchdog_recovered',
                    'content': msg,
                    'text': msg,
                    'alert': alert_obj,
                    'command': queued,
                })
                print(f'[Watchdog] Recovery webhook result: ok={ok_wh} ({detail_wh})', flush=True)

    def run(self) -> int:
        print(
            f'[Daemon] Starting CIFAR-10 GCP Agent Daemon | store={self.store.mode} '
            f'({self.store.bucket_name or self.store.base_prefix}) | manage_tunnel={self.args.manage_tunnel} '
            f'| node={self.args.node} | commit={self.daemon_commit}',
            flush=True,
        )
        try:
            while True:
                cfg = self.store.get_config()
                poll_interval = int(self.args.poll_interval or cfg.get('poll_interval_sec', 15))
                status_interval = int(self.args.status_interval or cfg.get('status_interval_sec', 60))

                now = time.monotonic()
                if self.args.once or (now - self.last_status_sync >= status_interval):
                    self.sync_remote_status()
                    self.last_status_sync = time.monotonic()

                self.process_pending_commands()
                self.maybe_run_watchdog()
                self.maybe_run_completion_loop()
                # Execute any auto-loop command enqueued by maybe_run_completion_loop on the same pass in --once mode
                if self.args.once:
                    self.process_pending_commands()
                    break

                time.sleep(poll_interval)
        except KeyboardInterrupt:
            print('\n[Daemon] Interrupted; shutting down cleanly.', flush=True)
        finally:
            self.close()
        return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='GCP VM Control-Plane Daemon for CIFAR-10 Cloud Lab')
    p.add_argument('--env-file', default=str(REPO_ROOT / '.env'), help='Path to .env file')
    p.add_argument('--gcs-bucket', default='', help='GCS bucket URI (e.g. gs://bucket/runs/v4_998)')
    p.add_argument('--local-store', default='', help='Optional local directory store instead of GCS (for offline testing)')
    p.add_argument('--output-dir', default=str(REPO_ROOT / 'remote_outputs'), help='Local directory for pulled artifacts')
    p.add_argument('--remote-work-dir', default='', help='Optional remote work dir override')
    p.add_argument('--gpussh-path', default=str(rwg.DEFAULT_GPUSSH_PATH), help='Path to gpussh.py')
    p.add_argument('--node', default='auto', help='Preferred GPU node (auto, gpu01, gpu02, gpu03, gpu05)')
    p.add_argument('--poll-interval', type=int, default=0, help='Command poll interval seconds (0=use config, default 15)')
    p.add_argument('--status-interval', type=int, default=0, help='Status sync interval seconds (0=use config, default 60)')
    p.add_argument('--url-timeout', type=int, default=120, help='Tunnel startup timeout seconds')
    p.add_argument('--no-manage-tunnel', dest='manage_tunnel', action='store_false', help='Do not spawn gpussh.py colab if no live tunnel exists')
    p.set_defaults(manage_tunnel=True)
    p.add_argument('--insecure', action='store_true', help='Skip TLS verification for Jupyter URL')
    p.add_argument('--webhook-url', default='', help='Optional Discord/Slack webhook URL')
    p.add_argument('--once', action='store_true', help='Run one poll/sync cycle and exit')
    return p


def main() -> int:
    args = build_parser().parse_args()
    try:
        args.node = normalize_gpu_node(args.node)
    except ValueError as exc:
        raise SystemExit(f'[Error] {exc}') from exc
    jrr.load_dotenv_file(args.env_file)
    if not args.gcs_bucket and not args.local_store:
        args.gcs_bucket = os.environ.get('GCS_BUCKET', '').strip()
    if not args.remote_work_dir:
        args.remote_work_dir = os.environ.get('REMOTE_WORK_DIR', '').strip()
    if not args.gcs_bucket and not args.local_store:
        raise SystemExit('[Error] --gcs-bucket (or GCS_BUCKET in .env) or --local-store is required.')

    daemon = GcpAgentDaemon(args)
    return daemon.run()


if __name__ == '__main__':
    sys.exit(main())
