#!/usr/bin/env python3
"""
Automatic gpussh.py + Jupyter Remote Runner Launcher for GCP VM -> gpu.aimpast.com

Automates:
  1. Downloading https://gpu.aimpast.com/client/gpussh.py (if missing)
  2. Running `gpussh.py login` (first-time interactive authentication)
  3. Launching `gpussh.py colab` inside the GCP VM, auto-extracting the issued
     tokenized Jupyter URL (e.g. http://localhost:8888/?token=...),
     updating .env automatically, and running jupyter_remote_runner.py
     (`check`, `start`, `watch`, `status`, `pull`, `stop`, or full `run`).
"""

from __future__ import annotations

import argparse
import os
import re
import signal
import ssl
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GPUSSH_URL = 'https://gpu.aimpast.com/client/gpussh.py'
DEFAULT_GPUSSH_PATH = REPO_ROOT / '.gpussh' / 'gpussh.py'
RUNNER_SCRIPT = REPO_ROOT / 'scripts' / 'jupyter_remote_runner.py'

ANSI_ESCAPE_RE = re.compile(r'\x1b\[[0-9;]*[A-Za-z]')
URL_TOKEN_RE = re.compile(r'(https?://[^\s\'"<>]+?[?&]token=[A-Za-z0-9._~:/?#\[\]@!$&\'()*+,;=%-]+)')
ASSIGNED_NODE_RE = re.compile(r'(?:割り当て:\s*|@)(gpu\d{1,2})\b')
_GPU_NODE_RE = re.compile(r'^(?:gpu)?0?([0-9]{1,2})$')


def normalize_gpu_node(raw: str | None) -> str:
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
    raise ValueError(f'Invalid --node {raw!r}; expected auto or gpu01..gpu99')


def mask_url(url: str) -> str:
    return re.sub(r'([?&]token=)[^&\s]+', r'\1***', url)


def ensure_gpussh_script(script_path: Path, download_url: str) -> Path:
    if script_path.is_file() and script_path.stat().st_size > 0:
        return script_path
    script_path.parent.mkdir(parents=True, exist_ok=True)
    print(f'[gpussh] Downloading {download_url} -> {script_path} ...', flush=True)
    req = urllib.request.Request(download_url, headers={'User-Agent': 'cifar10-gcp-runner/1.0'})
    tmp_path = script_path.with_suffix('.py.part')
    with urllib.request.urlopen(req, timeout=30) as resp, open(tmp_path, 'wb') as out_f:
        out_f.write(resp.read())
    os.replace(tmp_path, script_path)
    os.chmod(script_path, 0o700)
    print(f'[gpussh] Saved {script_path} ({script_path.stat().st_size} bytes)', flush=True)
    return script_path


def update_env_jupyter_url(env_path: Path, jupyter_url: str, active_node: str | None = None) -> None:
    lines: list[str] = []
    replaced_url = False
    replaced_node = False
    if env_path.is_file():
        for raw in env_path.read_text(encoding='utf-8').splitlines():
            stripped = raw.lstrip()
            if stripped.startswith('JUPYTER_RUNTIME_URL='):
                lines.append(f'JUPYTER_RUNTIME_URL="{jupyter_url}"')
                replaced_url = True
            elif active_node is not None and stripped.startswith('GPUSSH_ACTIVE_NODE='):
                lines.append(f'GPUSSH_ACTIVE_NODE="{active_node}"')
                replaced_node = True
            else:
                lines.append(raw)
    if not replaced_url:
        lines.append(f'JUPYTER_RUNTIME_URL="{jupyter_url}"')
    if active_node is not None and not replaced_node:
        lines.append(f'GPUSSH_ACTIVE_NODE="{active_node}"')
    tmp = env_path.with_suffix(env_path.suffix + '.tmp')
    tmp.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    os.chmod(tmp, 0o600)
    os.replace(tmp, env_path)


def _get_env_active_node(env_path: Path) -> str:
    if not env_path.is_file():
        return ''
    for raw_line in env_path.read_text(encoding='utf-8').splitlines():
        line = raw_line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        k, v = line.split('=', 1)
        if k.strip() == 'GPUSSH_ACTIVE_NODE':
            val = v.strip().strip('"').strip("'")
            try:
                norm = normalize_gpu_node(val)
                return '' if norm == 'auto' else norm
            except ValueError:
                return ''
    return ''


def _get_live_env_url(env_path: Path, insecure: bool = False) -> str | None:
    """Return JUPYTER_RUNTIME_URL from .env if a live Jupyter server responds 200 on GET /api."""
    if not env_path.is_file():
        return None
    raw_url = ''
    for raw_line in env_path.read_text(encoding='utf-8').splitlines():
        line = raw_line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        k, v = line.split('=', 1)
        if k.strip() == 'JUPYTER_RUNTIME_URL':
            raw_url = v.strip().strip('"').strip("'")
            break
    if not raw_url:
        return None
    try:
        parsed = urllib.parse.urlsplit(raw_url)
        if parsed.scheme not in ('http', 'https') or not parsed.netloc:
            return None
        qs = urllib.parse.parse_qs(parsed.query)
        token = qs.get('token', [''])[0]
        path = parsed.path or ''
        for suffix in ('/lab', '/tree', '/notebooks', '/terminals', '/api', '/login'):
            idx = path.find(suffix)
            if idx != -1:
                path = path[:idx]
                break
        base_url = f"{parsed.scheme}://{parsed.netloc}{path.rstrip('/')}"
        api_url = f'{base_url}/api'
        if token:
            api_url = f"{api_url}?token={urllib.parse.quote(token, safe='')}"
        headers = {'Authorization': f'token {token}'} if token else {}
        ctx = ssl.create_default_context()
        if insecure:
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
        req = urllib.request.Request(api_url, headers=headers, method='GET')
        with urllib.request.urlopen(req, timeout=3, context=ctx) as resp:
            if resp.status == 200:
                return raw_url
    except Exception:
        return None
    return None


class GpuSshColabTunnel:
    """Manages `python3 gpussh.py colab` process and captures the issued Jupyter URL."""

    def __init__(
        self,
        gpussh_path: Path,
        colab_subcmd: str = 'colab',
        extra_args: list[str] | None = None,
        node: str = 'auto',
        local_port: int = 0,
    ):
        self.gpussh_path = gpussh_path
        self.colab_subcmd = colab_subcmd
        self.extra_args = extra_args or []
        self.requested_node = normalize_gpu_node(node)
        self.assigned_node: str = ''
        self.local_port = int(local_port)
        self.proc: subprocess.Popen[str] | None = None
        self.detected_url: str | None = None
        self._found_event = threading.Event()
        self._reader_thread: threading.Thread | None = None
        self._recent_lines: list[str] = []

    def start_and_wait_url(self, timeout: int = 120) -> str:
        cmd = [sys.executable, '-u', str(self.gpussh_path), self.colab_subcmd]
        if self.requested_node != 'auto':
            cmd.extend(['--node', self.requested_node])
        if self.local_port > 0:
            cmd.extend(['--local-port', str(self.local_port)])
        cmd.extend(self.extra_args)
        print(f'[gpussh] Launching: {" ".join(cmd)}', flush=True)
        env = dict(os.environ)
        env['PYTHONUNBUFFERED'] = '1'
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(self.gpussh_path.parent),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )

        def _reader() -> None:
            assert self.proc is not None and self.proc.stdout is not None
            for line in self.proc.stdout:
                clean = ANSI_ESCAPE_RE.sub('', line.rstrip('\r\n'))
                self._recent_lines.append(clean)
                if len(self._recent_lines) > 50:
                    self._recent_lines.pop(0)
                m_node = ASSIGNED_NODE_RE.search(clean)
                if m_node and not self.assigned_node:
                    self.assigned_node = m_node.group(1)
                masked = mask_url(clean)
                print(f'  [gpussh] {masked}', flush=True)
                if not self._found_event.is_set():
                    m = URL_TOKEN_RE.search(clean)
                    if m:
                        self.detected_url = m.group(1).rstrip('.,;)')
                        self._found_event.set()

        self._reader_thread = threading.Thread(target=_reader, daemon=True)
        self._reader_thread.start()

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._found_event.wait(timeout=0.5):
                assert self.detected_url is not None
                # Give Jupyter / SSH port forward a brief moment to accept connections
                time.sleep(2.0)
                node_msg = f' (node={self.assigned_node})' if self.assigned_node else ''
                print(f'[gpussh] Captured Jupyter URL{node_msg}: {mask_url(self.detected_url)}', flush=True)
                return self.detected_url
            if self.proc.poll() is not None:
                rc = self.proc.returncode
                tail = '\n'.join(self._recent_lines[-15:])
                raise RuntimeError(
                    f'`gpussh.py {self.colab_subcmd}` exited with code {rc} before issuing a Jupyter URL.\n'
                    f'初回ログインが未完了の場合は先に以下を実行してください:\n'
                    f'  python3 scripts/run_with_gpussh.py login\n'
                    f'--- Output ---\n{tail}'
                )

        self.stop()
        tail = '\n'.join(self._recent_lines[-15:])
        raise TimeoutError(
            f'Timed out ({timeout}s) waiting for tokenized Jupyter URL from `gpussh.py {self.colab_subcmd}`.\n'
            f'--- Output ---\n{tail}'
        )

    def is_alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self) -> None:
        if self.proc is None:
            return
        if self.proc.poll() is None:
            try:
                pgid = os.getpgid(self.proc.pid)
            except Exception:
                pgid = None

            # Send SIGINT first so `gpussh.py colab` cleanly releases the GPU slot
            try:
                if pgid is not None:
                    os.killpg(pgid, signal.SIGINT)
                else:
                    self.proc.send_signal(signal.SIGINT)
            except Exception:
                pass
            try:
                self.proc.wait(timeout=5)
                self.proc = None
                return
            except subprocess.TimeoutExpired:
                pass

            # Fallback to SIGTERM
            try:
                if pgid is not None:
                    os.killpg(pgid, signal.SIGTERM)
                else:
                    self.proc.terminate()
            except Exception:
                pass
            try:
                self.proc.wait(timeout=3)
                self.proc = None
                return
            except subprocess.TimeoutExpired:
                pass

            # Final fallback to SIGKILL
            try:
                if pgid is not None:
                    os.killpg(pgid, signal.SIGKILL)
                else:
                    self.proc.kill()
            except Exception:
                pass
            try:
                self.proc.wait(timeout=2)
            except Exception:
                pass
        self.proc = None


def run_runner(env_path: Path, url: str, subcmd: list[str], extra_global: list[str] | None = None) -> int:
    cmd = [
        sys.executable,
        '-u',
        str(RUNNER_SCRIPT),
        '--env-file',
        str(env_path),
        '--url',
        url,
    ] + (extra_global or []) + subcmd
    return subprocess.call(cmd)


def main() -> int:
    p = argparse.ArgumentParser(
        description='Run CIFAR-10 remote training via gpussh.py (gpu.aimpast.com) from a GCP VM'
    )
    p.add_argument(
        'action',
        choices=['login', 'nodes', 'check', 'start', 'run', 'status', 'pull', 'stop', 'ssh'],
        help=(
            'login=初回認証, nodes=ノード空き状況表示, check=疎通＆GPU確認, start=学習起動のみ, '
            'run=起動＋常駐監視＋自動回収(推奨), status/pull/stop=操作, ssh=対話SSH'
        ),
    )
    p.add_argument('--gpussh-path', default=str(DEFAULT_GPUSSH_PATH), help='Local path to gpussh.py')
    p.add_argument('--gpussh-url', default=DEFAULT_GPUSSH_URL, help='Download URL for gpussh.py')
    p.add_argument('--env-file', default=str(REPO_ROOT / '.env'), help='Path to .env file to auto-update')
    p.add_argument(
        '--node',
        default=os.environ.get('GPUSSH_NODE', 'auto'),
        help='Target gpu.aimpast.com node: auto, gpu01, gpu02, gpu03, gpu05',
    )
    p.add_argument('--url-timeout', type=int, default=120, help='Seconds to wait for gpussh.py colab URL')
    p.add_argument('--new-tunnel', action='store_true', help='Force launching a new gpussh.py colab tunnel instead of reusing an active .env tunnel')
    p.add_argument('--insecure', action='store_true', help='Pass --insecure to jupyter_remote_runner.py')
    p.add_argument('--remote-work-dir', default='', help='Optional remote work dir override')

    # Training / watch options
    p.add_argument('--phase1-only', action='store_true', help='Skip Phase 2 (50k full retrain)')
    p.add_argument('--models', default='all', help='Model subset: all or dinov2,eva02,siglip2,convnext')
    p.add_argument('--force-retrain', action='store_true', help='Ignore saved checkpoints')
    p.add_argument('--dry-run', action='store_true', help='Validate config without training')
    p.add_argument('--interval', type=int, default=60, help='Watch polling interval in seconds')
    p.add_argument('--output-dir', default=str(REPO_ROOT / 'remote_outputs'), help='Local dir for pulled outputs')
    p.add_argument('--include-weights', action='store_true', help='Also download .pt weights on pull/run')
    p.add_argument('--gcs-bucket', default='', help='Optional GCS bucket URI (gs://...)')
    p.add_argument('--webhook-url', default='', help='Optional Discord/Slack webhook URL')
    p.add_argument('--tunnel-retries', type=int, default=3, help='Auto-reconnect tunnel attempts during `run`')
    args = p.parse_args()

    try:
        args.node = normalize_gpu_node(args.node)
    except ValueError as e:
        p.error(str(e))

    gpussh_path = ensure_gpussh_script(Path(args.gpussh_path), args.gpussh_url)
    env_path = Path(args.env_file)

    if args.action in ('login', 'nodes'):
        return subprocess.call([sys.executable, str(gpussh_path), args.action], cwd=str(gpussh_path.parent))
    if args.action == 'ssh':
        ssh_cmd = [sys.executable, str(gpussh_path), 'ssh']
        if args.node != 'auto':
            ssh_cmd.extend(['--node', args.node])
        return subprocess.call(ssh_cmd, cwd=str(gpussh_path.parent))

    extra_global: list[str] = []
    if args.insecure:
        extra_global.append('--insecure')
    if args.remote_work_dir:
        extra_global.extend(['--remote-work-dir', args.remote_work_dir])

    train_flags: list[str] = []
    if args.phase1_only:
        train_flags.append('--phase1-only')
    if args.models and args.models != 'all':
        train_flags.extend(['--models', args.models])
    if args.force_retrain:
        train_flags.append('--force-retrain')
    if args.dry_run:
        train_flags.append('--dry-run')

    def _dispatch_action(url: str) -> int:
        if args.action == 'check':
            return run_runner(env_path, url, ['check'], extra_global)
        if args.action == 'status':
            return run_runner(env_path, url, ['status'], extra_global)
        if args.action == 'stop':
            return run_runner(env_path, url, ['stop'], extra_global)
        if args.action == 'pull':
            cmd = ['pull', '--output-dir', args.output_dir]
            if args.include_weights:
                cmd.append('--include-weights')
            if args.gcs_bucket:
                cmd.extend(['--gcs-bucket', args.gcs_bucket])
            return run_runner(env_path, url, cmd, extra_global)
        if args.action == 'start':
            print(
                '[Warning] `gpussh.py colab` はコマンド終了時に GPU 割り当てを解放するため、'
                '無人学習には `tmux` 内で `python3 scripts/run_with_gpussh.py run` を利用してください。',
                flush=True,
            )
            return run_runner(env_path, url, ['start'] + train_flags, extra_global)
        if args.action == 'run':
            rc = run_runner(env_path, url, ['check'], extra_global)
            if rc != 0:
                return rc
            rc = run_runner(env_path, url, ['start'] + train_flags, extra_global)
            if rc != 0 or args.dry_run:
                return rc
            watch_cmd = [
                'watch',
                '--interval', str(args.interval),
                '--max-conn-errors', '5',
                '--output-dir', args.output_dir,
            ] + train_flags
            if args.include_weights:
                watch_cmd.append('--include-weights')
            if args.gcs_bucket:
                watch_cmd.extend(['--gcs-bucket', args.gcs_bucket])
            if args.webhook_url:
                watch_cmd.extend(['--webhook-url', args.webhook_url])
            return run_runner(env_path, url, watch_cmd, extra_global)
        return 1

    env_node = _get_env_active_node(env_path)
    existing_live_url = _get_live_env_url(env_path, insecure=args.insecure)
    can_reuse = (not args.new_tunnel) and (args.node == 'auto' or env_node == args.node)
    if args.action in ('check', 'status', 'pull', 'stop') and can_reuse and existing_live_url:
        print(f'[gpussh] Reusing active tunnel from {env_path} (node={env_node or "unknown"}): {mask_url(existing_live_url)}', flush=True)
        return _dispatch_action(existing_live_url)

    def _run_with_tunnel_once() -> int:
        alt_port = 8889 if (existing_live_url and args.node != 'auto' and env_node != args.node) else 0
        tunnel = GpuSshColabTunnel(gpussh_path, node=args.node, local_port=alt_port)
        try:
            url = tunnel.start_and_wait_url(timeout=args.url_timeout)
            resolved_node = tunnel.assigned_node or ('' if args.node == 'auto' else args.node)
            update_env_jupyter_url(env_path, url, active_node=resolved_node)
            print(f'[gpussh] Updated JUPYTER_RUNTIME_URL in {env_path} (node={resolved_node or "auto"})', flush=True)
            return _dispatch_action(url)
        finally:
            tunnel.stop()

    if args.action == 'run':
        for attempt in range(1, max(1, args.tunnel_retries) + 1):
            try:
                rc = _run_with_tunnel_once()
                if rc == 0:
                    return 0
                print(f'[run_with_gpussh] Attempt {attempt}/{args.tunnel_retries} exited with code {rc}', flush=True)
            except Exception as e:
                print(f'[run_with_gpussh] Attempt {attempt}/{args.tunnel_retries} failed: {e}', flush=True)
            if attempt < args.tunnel_retries:
                print('[run_with_gpussh] Reconnecting gpussh tunnel in 15s...', flush=True)
                time.sleep(15)
        return 1

    return _run_with_tunnel_once()


if __name__ == '__main__':
    sys.exit(main())
