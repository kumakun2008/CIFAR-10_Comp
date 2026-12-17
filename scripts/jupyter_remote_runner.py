#!/usr/bin/env python3
"""
GCP <-> gpu.aimpast.com (Colab Local Runtime Jupyter URL) Remote Runner & Watcher

Controls CIFAR-10 training on a remote GPU server exposed via a Colab local runtime
Jupyter URL (e.g. https://gpu.aimpast.com/?token=...) directly from a GCP Compute Engine
VM (or any Linux host) without keeping a browser open.

Subcommands:
  check   - Verify Jupyter connectivity, GPU (nvidia-smi), disk space, and CIFAR-10 data
  deploy  - Upload scripts/train_cifar10_998.py to the remote GPU server with SHA256 check
  start   - Deploy (if needed) and launch detached background training on the GPU server
  status  - Show GPU utilization, process state, checkpoint status, and recent train.log
  watch   - Continuous cloud monitor with auto-resume on crash, auto-pull, GCS sync & webhook
  pull    - Download final_summary.json, logs, plots (and optionally weights) to local / GCS
  stop    - Safely terminate remote training process (without touching Jupyter server)
"""

from __future__ import annotations

import argparse
import base64
import datetime
import hashlib
import http.cookiejar
import json
import os
import re
import shutil
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zlib
from pathlib import Path
from typing import Any

try:
    import websocket
except ImportError:
    websocket = None


DEFAULT_SCRIPT_PATH = Path(__file__).resolve().parent / 'train_cifar10_998.py'
REMOTE_EXEC_MARKER = '__CIFAR10_REMOTE_JSON__:'


def load_dotenv_file(env_path: str | Path = '.env') -> None:
    p = Path(env_path)
    if not p.is_file():
        return
    for raw_line in p.read_text(encoding='utf-8').splitlines():
        line = raw_line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        k, v = line.split('=', 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def mask_url(url: str) -> str:
    if not url:
        return ''
    return re.sub(r'([?&]token=)[^&]+', r'\1***', url)


def parse_jupyter_url(raw_url: str, explicit_token: str = '') -> tuple[str, str]:
    """Normalize a Colab local runtime Jupyter URL into (base_url, token)."""
    if not raw_url:
        raise ValueError(
            'Jupyter URL が指定されていません。--url または環境変数 JUPYTER_RUNTIME_URL を設定してください。\n'
            '例: export JUPYTER_RUNTIME_URL="https://gpu.aimpast.com/?token=YOUR_TOKEN"'
        )
    parsed = urllib.parse.urlsplit(raw_url.strip())
    if parsed.scheme not in ('http', 'https'):
        raise ValueError(f'Unsupported URL scheme: {parsed.scheme!r} (expected http or https)')

    qs = urllib.parse.parse_qs(parsed.query)
    token = explicit_token or (qs.get('token', [''])[0])

    # Strip common UI suffixes (/lab, /tree, /notebooks/..., /terminals/..., /api/...)
    path = parsed.path or ''
    for suffix in ('/lab', '/tree', '/notebooks', '/terminals', '/api', '/login'):
        idx = path.find(suffix)
        if idx != -1:
            path = path[:idx]
            break
    path = path.rstrip('/')

    base_url = f'{parsed.scheme}://{parsed.netloc}{path}'
    return base_url, token


class JupyterRemoteClient:
    """Minimal, VRAM-neutral Jupyter Server REST + WebSocket execution client."""

    def __init__(
        self,
        raw_url: str,
        token: str = '',
        timeout: int = 30,
        verify_ssl: bool = True,
        cookie: str = '',
    ) -> None:
        self.base_url, self.token = parse_jupyter_url(raw_url, explicit_token=token)
        self.timeout = timeout
        self.verify_ssl = verify_ssl
        self.extra_cookie = cookie
        self.cookie_jar = http.cookiejar.CookieJar()
        self.headers: dict[str, str] = {}
        if self.token:
            self.headers['Authorization'] = f'token {self.token}'
        if cookie:
            self.headers['Cookie'] = cookie

        ssl_ctx = ssl.create_default_context()
        if not verify_ssl:
            ssl_ctx.check_hostname = False
            ssl_ctx.verify_mode = ssl.CERT_NONE
        self._opener = urllib.request.build_opener(
            urllib.request.HTTPCookieProcessor(self.cookie_jar),
            urllib.request.HTTPSHandler(context=ssl_ctx),
        )

    def _api_url(self, endpoint: str) -> str:
        url = f'{self.base_url}/{endpoint.lstrip("/")}'
        if self.token:
            sep = '&' if '?' in url else '?'
            url = f'{url}{sep}token={urllib.parse.quote(self.token, safe="")}'
        return url

    def _ws_url(self, kernel_id: str, session_id: str = '') -> str:
        parsed = urllib.parse.urlsplit(self.base_url)
        ws_scheme = 'wss' if parsed.scheme == 'https' else 'ws'
        base_path = parsed.path.rstrip('/')
        url = f'{ws_scheme}://{parsed.netloc}{base_path}/api/kernels/{kernel_id}/channels'
        params: dict[str, str] = {}
        if self.token:
            params['token'] = self.token
        if session_id:
            params['session_id'] = session_id
        if params:
            url = f'{url}?{urllib.parse.urlencode(params)}'
        return url

    def _http_request(self, method: str, endpoint: str, json_body: dict[str, Any] | None = None) -> tuple[int, str]:
        url = self._api_url(endpoint)
        data = None
        hdrs = dict(self.headers)
        if json_body is not None:
            data = json.dumps(json_body).encode('utf-8')
            hdrs['Content-Type'] = 'application/json'
        req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                return resp.status, resp.read().decode('utf-8', errors='replace')
        except urllib.error.HTTPError as e:
            body = e.read().decode('utf-8', errors='replace') if e.fp else ''
            raise RuntimeError(f'HTTP {e.code} {method} {mask_url(url)}: {body[:300]}') from e

    def _prime_xsrf(self) -> None:
        if 'X-XSRFToken' in self.headers:
            return
        try:
            self._http_request('GET', 'api/status')
        except Exception:
            pass
        for ck in self.cookie_jar:
            if ck.name == '_xsrf':
                self.headers['X-XSRFToken'] = ck.value
                break

    def get_server_info(self) -> dict[str, Any]:
        info: dict[str, Any] = {'base_url': self.base_url}
        _, body = self._http_request('GET', 'api')
        try:
            info['api'] = json.loads(body)
        except Exception:
            info['api'] = {'raw': body[:200]}

        try:
            _, st_body = self._http_request('GET', 'api/status')
            info['status'] = json.loads(st_body)
        except Exception:
            pass
        return info

    def start_kernel(self, kernel_name: str = 'python3') -> str:
        self._prime_xsrf()
        try:
            _, body = self._http_request('POST', 'api/kernels', json_body={'name': kernel_name})
        except RuntimeError as e:
            if 'HTTP 404' in str(e):
                _, body = self._http_request('POST', 'api/kernels', json_body={})
            else:
                raise
        return json.loads(body)['id']

    def delete_kernel(self, kernel_id: str) -> None:
        try:
            self._prime_xsrf()
            self._http_request('DELETE', f'api/kernels/{kernel_id}')
        except Exception:
            pass

    def execute_python(self, code: str, exec_timeout: int = 120) -> dict[str, Any]:
        """Spin up a temporary lightweight kernel, execute code, collect stdout/stderr/errors, then shut down."""
        if websocket is None:
            raise RuntimeError('websocket-client が未インストールです: pip install -r gcp/requirements.txt')

        kernel_id = self.start_kernel()
        session_id = uuid.uuid4().hex
        ws = None
        try:
            ws_url = self._ws_url(kernel_id, session_id=session_id)
            headers = []
            if self.token:
                headers.append(f'Authorization: token {self.token}')
            jar_cookies = '; '.join(f'{ck.name}={ck.value}' for ck in self.cookie_jar)
            cookie_hdr = '; '.join(c for c in (self.extra_cookie, jar_cookies) if c)
            if cookie_hdr:
                headers.append(f'Cookie: {cookie_hdr}')

            sslopt = {} if self.verify_ssl else {'cert_reqs': ssl.CERT_NONE}
            ws = websocket.create_connection(
                ws_url,
                header=headers,
                timeout=min(30, exec_timeout),
                sslopt=sslopt,
            )

            def _make_msg(msg_type: str, content: dict[str, Any], channel: str = 'shell') -> dict[str, Any]:
                return {
                    'header': {
                        'msg_id': uuid.uuid4().hex,
                        'username': 'gcp_runner',
                        'session': session_id,
                        'date': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                        'msg_type': msg_type,
                        'version': '5.3',
                    },
                    'parent_header': {},
                    'metadata': {},
                    'content': content,
                    'buffers': [],
                    'channel': channel,
                }

            # Kernel readiness handshake: wait for kernel_info_reply before sending execute_request
            kir_msg = _make_msg('kernel_info_request', {}, 'shell')
            kir_ids = {kir_msg['header']['msg_id']}
            ws.send(json.dumps(kir_msg))
            handshake_deadline = time.monotonic() + min(30.0, float(exec_timeout))
            last_kir_sent = time.monotonic()
            while time.monotonic() < handshake_deadline:
                poll_timeout = min(3.0, max(0.2, handshake_deadline - time.monotonic()))
                ws.settimeout(poll_timeout)
                try:
                    raw_hs = ws.recv()
                except websocket.WebSocketTimeoutException:
                    if time.monotonic() < handshake_deadline and (time.monotonic() - last_kir_sent) >= 2.8:
                        kir_msg = _make_msg('kernel_info_request', {}, 'shell')
                        kir_ids.add(kir_msg['header']['msg_id'])
                        ws.send(json.dumps(kir_msg))
                        last_kir_sent = time.monotonic()
                    continue
                if not raw_hs:
                    continue
                if isinstance(raw_hs, bytes):
                    raw_hs = raw_hs.decode('utf-8', errors='replace')
                msg_hs = json.loads(raw_hs)
                if (
                    msg_hs.get('msg_type') == 'kernel_info_reply'
                    and msg_hs.get('parent_header', {}).get('msg_id') in kir_ids
                ):
                    break
            else:
                print('[Warning] Kernel info handshake timed out after 30s; proceeding with execute_request', file=sys.stderr)

            req = _make_msg(
                'execute_request',
                {
                    'code': code,
                    'silent': False,
                    'store_history': False,
                    'user_expressions': {},
                    'allow_stdin': False,
                    'stop_on_error': True,
                },
                'shell',
            )
            msg_id = req['header']['msg_id']
            ws.send(json.dumps(req))

            stdout_parts: list[str] = []
            stderr_parts: list[str] = []
            error_info: dict[str, Any] | None = None
            seen_types: list[str] = []
            got_reply = False
            got_idle = False
            deadline = time.monotonic() + exec_timeout

            while time.monotonic() < deadline:
                ws.settimeout(min(2.0, max(0.2, deadline - time.monotonic())))
                try:
                    raw = ws.recv()
                except websocket.WebSocketTimeoutException:
                    if got_reply:
                        break
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            f'Remote kernel execution timed out after {exec_timeout}s '
                            f'(seen_types={seen_types[-20:]}, got_reply={got_reply}, got_idle={got_idle}, '
                            f'stdout={"".join(stdout_parts)[-300:]!r}, stderr={"".join(stderr_parts)[-300:]!r})'
                        )
                    continue

                if not raw:
                    continue
                if isinstance(raw, bytes):
                    raw = raw.decode('utf-8', errors='replace')
                msg = json.loads(raw)
                parent_id = msg.get('parent_header', {}).get('msg_id')
                if parent_id != msg_id:
                    continue

                mtype = msg.get('msg_type')
                if mtype:
                    seen_types.append(mtype)
                content = msg.get('content', {})
                if mtype == 'stream':
                    if content.get('name') == 'stderr':
                        stderr_parts.append(content.get('text', ''))
                    else:
                        stdout_parts.append(content.get('text', ''))
                elif mtype == 'error':
                    error_info = {
                        'ename': content.get('ename', 'Error'),
                        'evalue': content.get('evalue', ''),
                        'traceback': content.get('traceback', []),
                    }
                elif mtype == 'execute_reply':
                    got_reply = True
                    if content.get('status') == 'error' and error_info is None:
                        error_info = {
                            'ename': content.get('ename', 'Error'),
                            'evalue': content.get('evalue', ''),
                            'traceback': content.get('traceback', []),
                        }
                    # Cap wait for trailing iopub frames (e.g. status: idle) to 2.0s
                    deadline = min(deadline, time.monotonic() + 2.0)
                elif mtype == 'status' and content.get('execution_state') == 'idle':
                    got_idle = True

                if got_reply and got_idle:
                    break

            if not got_reply:
                raise TimeoutError(
                    f'Remote kernel execution timed out after {exec_timeout}s '
                    f'(seen_types={seen_types[-20:]}, got_reply={got_reply}, got_idle={got_idle}, '
                    f'stdout={"".join(stdout_parts)[-300:]!r}, stderr={"".join(stderr_parts)[-300:]!r})'
                )

            return {
                'stdout': ''.join(stdout_parts),
                'stderr': ''.join(stderr_parts),
                'error': error_info,
            }
        finally:
            if ws is not None:
                try:
                    ws.close()
                except Exception:
                    pass
            self.delete_kernel(kernel_id)

    def execute_json(self, code: str, exec_timeout: int = 120) -> dict[str, Any]:
        res = self.execute_python(code, exec_timeout=exec_timeout)
        if res['error']:
            tb_txt = '\n'.join(res['error'].get('traceback', []))
            raise RuntimeError(
                f"Remote Python error: {res['error']['ename']}: {res['error']['evalue']}\n{tb_txt}"
            )
        for line in reversed(res['stdout'].splitlines()):
            if line.startswith(REMOTE_EXEC_MARKER):
                return json.loads(line[len(REMOTE_EXEC_MARKER):])
        raise RuntimeError(
            f"Expected JSON marker from remote kernel.\nSTDOUT:\n{res['stdout']}\nSTDERR:\n{res['stderr']}"
        )


# ==============================================================================
# Remote Helper Operations
# ==============================================================================

def _remote_work_dir_expr(remote_work_dir: str) -> str:
    if remote_work_dir:
        return repr(remote_work_dir)
    return "('/content/persistent' if (os.path.isdir('/content/persistent') and os.access('/content/persistent', os.W_OK)) else os.getcwd())"


def cmd_check(client: JupyterRemoteClient, args: argparse.Namespace) -> int:
    print(f'[Check] Connecting to {mask_url(args.url)} ...')
    srv = client.get_server_info()
    print(f"[Check] Jupyter API OK: {json.dumps(srv.get('api', {}), ensure_ascii=False)}")

    code = f"""
import importlib.metadata, json, os, shutil, socket, subprocess, sys
work_dir = {_remote_work_dir_expr(args.remote_work_dir)}
gpu_out = ''
try:
    r = subprocess.run(
        ['nvidia-smi', '--query-gpu=name,memory.total,memory.used,utilization.gpu,temperature.gpu', '--format=csv,noheader'],
        capture_output=True, text=True, timeout=15
    )
    gpu_out = r.stdout.strip() or r.stderr.strip()
except Exception as e:
    gpu_out = f'nvidia-smi unavailable: {{e}}'

disk_info = {{}}
for p in [work_dir, '/content/persistent', '/content', '.']:
    if p and os.path.isdir(p) and p not in disk_info:
        try:
            du = shutil.disk_usage(p)
            disk_info[p] = {{
                'free_gb': round(du.free / (1024**3), 2),
                'total_gb': round(du.total / (1024**3), 2),
                'writable': os.access(p, os.W_OK),
            }}
        except OSError:
            pass

data_paths = [
    p for p in [
        '/content/data/cifar-10-batches-py',
        '/content/persistent/data/cifar-10-batches-py',
        '/content/persistent/cifar-10-python.tar.gz',
        '/content/cifar-10-python.tar.gz',
    ] if os.path.exists(p)
]

py_pkgs = {{}}
for mod, dist in (
    ('torch', 'torch'),
    ('torchvision', 'torchvision'),
    ('timm', 'timm'),
    ('scipy', 'scipy'),
    ('sklearn', 'scikit-learn'),
    ('matplotlib', 'matplotlib'),
):
    try:
        py_pkgs[mod] = importlib.metadata.version(dist)
    except Exception:
        py_pkgs[mod] = None

payload = {{
    'hostname': socket.gethostname(),
    'python': sys.version.split()[0],
    'cwd': os.getcwd(),
    'resolved_work_dir': work_dir,
    'gpu': gpu_out,
    'disks': disk_info,
    'detected_cifar10': data_paths,
    'packages': py_pkgs,
}}
print({REMOTE_EXEC_MARKER!r} + json.dumps(payload, ensure_ascii=False))
"""
    info = client.execute_json(code, exec_timeout=90)
    print(f"  Host       : {info['hostname']} (Python {info['python']})")
    print(f"  Work Dir   : {info['resolved_work_dir']} (CWD: {info['cwd']})")
    print(f"  GPU        : {info['gpu']}")
    print(f"  Packages   : {json.dumps(info['packages'], ensure_ascii=False)}")
    print(f"  CIFAR-10   : {info['detected_cifar10'] or 'Not pre-cached (will auto-download)'}")
    for path, d in info['disks'].items():
        print(f"  Disk       : {path} -> Free {d['free_gb']} GB / {d['total_gb']} GB (writable={d['writable']})")
    return 0


def deploy_script(client: JupyterRemoteClient, local_script: Path, remote_work_dir: str) -> dict[str, Any]:
    if not local_script.is_file():
        raise FileNotFoundError(f'Local training script not found: {local_script}')
    raw_bytes = local_script.read_bytes()
    sha256_local = hashlib.sha256(raw_bytes).hexdigest()
    encoded = base64.b64encode(zlib.compress(raw_bytes, level=9)).decode('ascii')

    code = f"""
import base64, hashlib, json, os, zlib
work_dir = {_remote_work_dir_expr(remote_work_dir)}
cloud_dir = os.path.join(work_dir, 'cifar10_cloud')
os.makedirs(cloud_dir, exist_ok=True)
target_path = os.path.join(cloud_dir, 'train_cifar10_998.py')
data = zlib.decompress(base64.b64decode({encoded!r}))
tmp_path = target_path + '.tmp'
with open(tmp_path, 'wb') as f:
    f.write(data)
os.replace(tmp_path, target_path)
os.chmod(target_path, 0o755)
sha = hashlib.sha256(data).hexdigest()
print({REMOTE_EXEC_MARKER!r} + json.dumps({{
    'remote_work_dir': work_dir,
    'remote_script': target_path,
    'size_bytes': len(data),
    'sha256': sha,
}}, ensure_ascii=False))
"""
    res = client.execute_json(code, exec_timeout=60)
    if res['sha256'] != sha256_local:
        raise RuntimeError(f"SHA256 mismatch after deploy: local={sha256_local} remote={res['sha256']}")
    return res


def cmd_deploy(client: JupyterRemoteClient, args: argparse.Namespace) -> int:
    res = deploy_script(client, Path(args.script), args.remote_work_dir)
    print(f"[Deploy OK] {res['remote_script']} ({res['size_bytes']} bytes, sha256={res['sha256'][:12]}...)")
    return 0


def start_remote_training(client: JupyterRemoteClient, args: argparse.Namespace) -> dict[str, Any]:
    if not getattr(args, 'no_deploy', False):
        dep = deploy_script(client, Path(args.script), args.remote_work_dir)
        print(f"[Deploy OK] {dep['remote_script']} ({dep['size_bytes']} bytes)")

    extra_cli: list[str] = ['--no-tqdm']
    if getattr(args, 'stage', ''):
        extra_cli.extend(['--stage', str(args.stage)])
    if getattr(args, 'phase1_only', False):
        extra_cli.append('--phase1-only')
    if getattr(args, 'models', '') and args.models != 'all':
        extra_cli.extend(['--models', str(args.models)])
    if getattr(args, 'cv_models', ''):
        extra_cli.extend(['--cv-models', str(args.cv_models)])
    if getattr(args, 'folds', ''):
        extra_cli.extend(['--folds', str(args.folds)])
    if getattr(args, 'no_fold_perturb', False):
        extra_cli.append('--no-fold-perturb')
    if getattr(args, 'unified_224', False):
        extra_cli.append('--unified-224')
    if getattr(args, 'convnext_final_size', None) is not None:
        extra_cli.extend(['--convnext-final-size', str(args.convnext_final_size)])
    if getattr(args, 'norm_mode', ''):
        extra_cli.extend(['--norm-mode', str(args.norm_mode)])
    if getattr(args, 'stage0_resolutions', ''):
        extra_cli.extend(['--stage0-resolutions', str(args.stage0_resolutions)])
    if getattr(args, 'effective_batch_size', None) is not None:
        extra_cli.extend(['--effective-batch-size', str(args.effective_batch_size)])
    if getattr(args, 'clean_tail_epochs', None) is not None and float(args.clean_tail_epochs) >= 0.0:
        extra_cli.extend(['--clean-tail-epochs', str(args.clean_tail_epochs)])
    if getattr(args, 'p_mix', None) is not None and float(args.p_mix) >= 0.0:
        extra_cli.extend(['--p-mix', str(args.p_mix)])
    if getattr(args, 'force_retrain', False):
        extra_cli.append('--force-retrain')
    if getattr(args, 'confirm_final_test', False):
        extra_cli.append('--confirm-final-test')
    if getattr(args, 'allow_rerun_stage5', False):
        extra_cli.append('--allow-rerun-stage5')
    if getattr(args, 'data_dir', ''):
        extra_cli.extend(['--data-dir', str(args.data_dir)])
    if getattr(args, 'dry_run', False):
        extra_cli.append('--dry-run')
    if getattr(args, 'remote_gcs_bucket', ''):
        extra_cli.extend(['--gcs-bucket', str(args.remote_gcs_bucket)])
        if getattr(args, 'gcs_sync_weights', False):
            extra_cli.append('--gcs-sync-weights')

    hf_token = (
        os.environ.get('HF_TOKEN')
        or os.environ.get('HUGGING_FACE_HUB_TOKEN')
        or ''
    ).strip()

    code = f"""
import json, os, subprocess, sys, time
work_dir = {_remote_work_dir_expr(args.remote_work_dir)}
cloud_dir = os.path.join(work_dir, 'cifar10_cloud')
script_path = os.path.join(cloud_dir, 'train_cifar10_998.py')
log_path = os.path.join(cloud_dir, 'train.log')
pid_path = os.path.join(cloud_dir, 'train.pid')
ckpt_dir = os.path.join(work_dir, 'checkpoints_v4_998')
status_path = os.path.join(ckpt_dir, 'train_status.json')

if not os.path.isfile(script_path):
    raise FileNotFoundError(f'Remote script missing: {{script_path}} (run deploy first)')

_ps = subprocess.run(['ps', '-eo', 'pid=,args='], capture_output=True, text=True)
_self_pids = {{str(os.getpid()), str(os.getppid())}}
running_lines = []
for _ln in _ps.stdout.splitlines():
    _parts = _ln.strip().split(None, 1)
    if len(_parts) != 2 or _parts[0] in _self_pids:
        continue
    _argv = _parts[1].split()
    if _argv and os.path.basename(_argv[0]).startswith('python') and 'py_compile' not in _argv and any(os.path.basename(t) == 'train_cifar10_998.py' for t in _argv[1:]):
        running_lines.append(_ln.strip())
if running_lines:
    print({REMOTE_EXEC_MARKER!r} + json.dumps({{
        'status': 'already_running',
        'processes': running_lines,
        'log_path': log_path,
        'ckpt_dir': ckpt_dir,
    }}, ensure_ascii=False))
else:
    os.makedirs(cloud_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    cmd = [
        sys.executable, '-u', script_path,
        '--work-dir', work_dir,
        '--ckpt-dir', ckpt_dir,
        '--status-file', status_path,
    ] + {extra_cli!r}

    env = dict(os.environ)
    env['PYTHONUNBUFFERED'] = '1'
    _hf_tok = {hf_token!r}
    if _hf_tok:
        env['HF_TOKEN'] = _hf_tok
        env['HUGGING_FACE_HUB_TOKEN'] = _hf_tok
    with open(log_path, 'a', encoding='utf-8') as log_f:
        log_f.write('\\n' + '=' * 72 + '\\n')
        log_f.write(f'[Runner Launch] {{time.strftime("%Y-%m-%d %H:%M:%S")}} CMD: ' + ' '.join(cmd) + '\\n')
        log_f.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=work_dir,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    with open(pid_path, 'w', encoding='utf-8') as pf:
        pf.write(str(proc.pid) + '\\n')

    time.sleep(3.0)
    alive = (proc.poll() is None)
    tail = ''
    if os.path.isfile(log_path):
        with open(log_path, 'r', encoding='utf-8', errors='replace') as lf:
            tail = ''.join(lf.readlines()[-20:])

    print({REMOTE_EXEC_MARKER!r} + json.dumps({{
        'status': 'started' if alive else 'exited_early',
        'pid': proc.pid,
        'returncode': proc.poll(),
        'log_path': log_path,
        'ckpt_dir': ckpt_dir,
        'status_path': status_path,
        'cmd': cmd,
        'log_tail': tail,
    }}, ensure_ascii=False))
"""
    return client.execute_json(code, exec_timeout=90)


def cmd_start(client: JupyterRemoteClient, args: argparse.Namespace) -> int:
    res = start_remote_training(client, args)
    if res['status'] == 'already_running':
        print('[Skip] すでに学習プロセスが稼働中です:')
        for ln in res['processes']:
            print('  ' + ln)
        return 0
    print(f"[{res['status'].upper()}] PID={res['pid']} | Log={res['log_path']} | CkptDir={res['ckpt_dir']}")
    if res.get('log_tail'):
        print('--- Initial train.log ---')
        print(res['log_tail'].rstrip())
    return 0 if res['status'] == 'started' or (args.dry_run and res.get('returncode') == 0) else 1


def fetch_remote_status(client: JupyterRemoteClient, remote_work_dir: str, log_lines: int = 20) -> dict[str, Any]:
    code = f"""
import datetime, json, os, shutil, subprocess, time
work_dir = {_remote_work_dir_expr(remote_work_dir)}
cloud_dir = os.path.join(work_dir, 'cifar10_cloud')
ckpt_dir = os.path.join(work_dir, 'checkpoints_v4_998')
log_path = os.path.join(cloud_dir, 'train.log')
status_path = os.path.join(ckpt_dir, 'train_status.json')
summary_path = os.path.join(ckpt_dir, 'final_summary.json')

_ps = subprocess.run(['ps', '-eo', 'pid=,args='], capture_output=True, text=True)
_self_pids = {{str(os.getpid()), str(os.getppid())}}
procs = []
for _ln in _ps.stdout.splitlines():
    _parts = _ln.strip().split(None, 1)
    if len(_parts) != 2 or _parts[0] in _self_pids:
        continue
    _argv = _parts[1].split()
    if _argv and os.path.basename(_argv[0]).startswith('python') and 'py_compile' not in _argv and any(os.path.basename(t) == 'train_cifar10_998.py' for t in _argv[1:]):
        procs.append(_ln.strip())

gpu_info = ''
try:
    r = subprocess.run(
        ['nvidia-smi', '--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu', '--format=csv,noheader'],
        capture_output=True, text=True, timeout=15
    )
    gpu_info = r.stdout.strip()
except Exception as e:
    gpu_info = f'unavailable ({{e}})'

disk = {{}}
try:
    du = shutil.disk_usage(work_dir)
    disk = {{'free_gb': round(du.free / (1024**3), 2), 'total_gb': round(du.total / (1024**3), 2)}}
except OSError:
    pass

train_status = None
if os.path.isfile(status_path):
    try:
        with open(status_path, 'r', encoding='utf-8') as f:
            train_status = json.load(f)
    except Exception:
        pass

final_summary = None
if os.path.isfile(summary_path):
    try:
        with open(summary_path, 'r', encoding='utf-8') as f:
            final_summary = json.load(f)
    except Exception:
        pass

models_spec = [
    ('EVA-02-L', 'eva02', 'eva02_large_336'),
    ('DINOv3-L', 'dinov3', 'dinov3_large'),
    ('DINOv2-L', 'dinov2', 'dinov2_large_336'),
    ('SigLIP2-SO400M', 'siglip2', 'siglip2_so400m_336'),
    ('ConvNeXt-L', 'convnext', 'convnext_large_336'),
]
ckpt_status = []
for name, v5_key, prefix in models_spec:
    p1 = '未着手'
    v5_hist = os.path.join(ckpt_dir, f'v5_{{v5_key}}_history.json')
    val_hist = os.path.join(ckpt_dir, f'{{prefix}}_val_history.json')
    v5_res = os.path.join(ckpt_dir, f'v5_{{v5_key}}_resume.pt')
    val_res = os.path.join(ckpt_dir, f'{{prefix}}_val_resume.pt')
    v5_val_lg = os.path.join(ckpt_dir, f'v5_{{v5_key}}_val_logits.pt')
    val_eval = os.path.join(ckpt_dir, f'{{prefix}}_val_eval.pt')
    if os.path.isfile(v5_hist):
        try:
            with open(v5_hist, 'r', encoding='utf-8') as f:
                m = json.load(f)
            nll_v = m.get('best_valid_loss')
            acc_v = m.get('best_valid_acc')
            p1 = f"v5完了 (Val {{acc_v*100:.2f}}%, NLL {{nll_v:.4f}} @ Ep {{m.get('best_epoch')}})" if acc_v is not None else 'v5完了'
        except Exception:
            p1 = 'v5完了'
    elif os.path.isfile(val_hist):
        try:
            with open(val_hist, 'r', encoding='utf-8') as f:
                m = json.load(f)
            p1 = f"完了 (Best Val: {{m['best_valid_acc']*100:.2f}}% @ Ep {{m['best_epoch']}})"
        except Exception:
            p1 = '完了'
    elif os.path.isfile(v5_res):
        st = os.stat(v5_res)
        p1 = f"v5学習中 ({{time.strftime('%H:%M:%S', time.localtime(st.st_mtime))}}, {{st.st_size/(1024**3):.1f}}GB)"
    elif os.path.isfile(val_res):
        st = os.stat(val_res)
        p1 = f"学習中 ({{time.strftime('%H:%M:%S', time.localtime(st.st_mtime))}}, {{st.st_size/(1024**3):.1f}}GB)"
    if os.path.isfile(v5_val_lg) or os.path.isfile(val_eval):
        p1 += ' + Val推論済'

    p2 = '未着手'
    v5_oof = os.path.join(ckpt_dir, f'v5_{{v5_key}}_oof_5fold_logits.pt')
    v5_folds_done = sum(1 for f_i in range(5) if os.path.isfile(os.path.join(ckpt_dir, f'v5_{{v5_key}}_fold{{f_i}}_best.pt')))
    v5_full = os.path.join(ckpt_dir, f'v5_{{v5_key}}_full50k.pt')
    v5_test_lg = os.path.join(ckpt_dir, f'v5_{{v5_key}}_test_logits.pt')
    full_pt = os.path.join(ckpt_dir, f'{{prefix}}_full.pt')
    full_res = os.path.join(ckpt_dir, f'{{prefix}}_resume.pt')
    test_eval = os.path.join(ckpt_dir, f'{{prefix}}_test_eval.pt')
    val_test_eval = os.path.join(ckpt_dir, f'valmodel_{{prefix}}_test_eval.pt')
    if os.path.isfile(v5_oof):
        p2 = '5-Fold OOF完了'
    elif v5_folds_done > 0:
        p2 = f'5-Fold ({{v5_folds_done}}/5完了)'
    elif os.path.isfile(v5_full):
        p2 = f"v5-50k完了 ({{os.path.getsize(v5_full)/(1024**2):.0f}}MB)"
    elif os.path.isfile(full_pt):
        p2 = f"完了 ({{os.path.getsize(full_pt)/(1024**2):.0f}}MB)"
    elif os.path.isfile(full_res):
        st = os.stat(full_res)
        p2 = f"学習中 ({{time.strftime('%H:%M:%S', time.localtime(st.st_mtime))}}, {{st.st_size/(1024**3):.1f}}GB)"
    if os.path.isfile(v5_test_lg) or os.path.isfile(test_eval) or os.path.isfile(val_test_eval):
        p2 += ' + Test推論済'
    ckpt_status.append({{'name': name, 'phase1': p1, 'phase2': p2}})

log_tail = []
if os.path.isfile(log_path):
    with open(log_path, 'r', encoding='utf-8', errors='replace') as f:
        log_tail = [ln.rstrip() for ln in f.readlines()[-{int(log_lines)}:]]

print({REMOTE_EXEC_MARKER!r} + json.dumps({{
    'timestamp': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    'work_dir': work_dir,
    'ckpt_dir': ckpt_dir,
    'running': bool(procs),
    'processes': procs,
    'gpu': gpu_info,
    'disk': disk,
    'train_status': train_status,
    'has_final_summary': final_summary is not None,
    'final_summary': final_summary,
    'checkpoints': ckpt_status,
    'log_tail': log_tail,
}}, ensure_ascii=False))
"""
    return client.execute_json(code, exec_timeout=60)


def print_status_report(st: dict[str, Any]) -> None:
    print(f"=== Remote GPU Status ({st['timestamp']}) ===")
    proc_state = 'RUNNING' if st['running'] else 'STOPPED'
    print(f"  Process : {proc_state}")
    for p in st['processes']:
        print(f"            {p}")
    print(f"  GPU     : {st['gpu']}")
    if st.get('disk'):
        print(f"  Disk    : {st['work_dir']} (Free {st['disk']['free_gb']} GB / {st['disk']['total_gb']} GB)")
    ts = st.get('train_status')
    if ts:
        print(
            f"  Tracker : state={ts.get('state')} | phase={ts.get('phase')} | "
            f"model={ts.get('current_model')} | epoch={ts.get('current_epoch')}/{ts.get('total_epochs')} | "
            f"updated={ts.get('updated_at')}"
        )
        if ts.get('error'):
            print(f"  Error   : {ts['error']}")

    print(f"\n[Checkpoints: {st['ckpt_dir']}]")
    for item in st['checkpoints']:
        print(f"  {item['name']:<15} | Phase 1: {item['phase1']:<38} | Phase 2: {item['phase2']}")

    if st.get('final_summary'):
        fs = st['final_summary']
        print('\n[Final Summary Scores]')
        val_s = fs.get('val_ensemble', {})
        for k, t in fs.get('test_ensemble', {}).items():
            v = val_s.get(k)
            v_txt = f"Val {v['acc']*100:.2f}% (err={v['errors']}) | " if v else ''
            print(f"  [{k}] {v_txt}Test {t['acc']*100:.2f}% ({t['correct']}/{t['total']}, err={t['errors']}, NLL={t['nll']:.4f})")

    if st.get('log_tail'):
        print(f"\n[train.log tail ({len(st['log_tail'])} lines)]")
        for ln in st['log_tail']:
            print('  ' + ln)


def cmd_status(client: JupyterRemoteClient, args: argparse.Namespace) -> int:
    st = fetch_remote_status(client, args.remote_work_dir, log_lines=args.log_lines)
    if args.json:
        print(json.dumps(st, indent=2, ensure_ascii=False))
    else:
        print_status_report(st)
    return 0


def _sync_local_file_to_gcs(local_path: Path, gcs_bucket: str, rel_path: str) -> bool:
    if not gcs_bucket or not local_path.is_file():
        return False
    dest = f"{gcs_bucket.rstrip('/')}/{rel_path.lstrip('/')}"
    for cmd in (
        ['gcloud', 'storage', 'cp', str(local_path), dest],
        ['gsutil', '-q', 'cp', str(local_path), dest],
    ):
        if shutil.which(cmd[0]):
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode == 0:
                print(f'[GCS Sync] {local_path} -> {dest}')
                return True
            print(f'[GCS Warning] {cmd[0]} failed: {r.stderr.strip()[:200]}')
    try:
        from google.cloud import storage  # type: ignore
        without_scheme = dest[5:] if dest.startswith('gs://') else dest
        bucket_name, _, blob_path = without_scheme.partition('/')
        client = storage.Client()
        client.bucket(bucket_name).blob(blob_path).upload_from_filename(str(local_path))
        print(f'[GCS Sync SDK] {local_path} -> {dest}')
        return True
    except Exception as e:
        print(f'[GCS Warning] Could not upload {local_path} to {dest}: {e}')
        return False


def pull_artifacts(
    client: JupyterRemoteClient,
    remote_work_dir: str,
    local_out_dir: Path,
    include_weights: bool = False,
    gcs_bucket: str = '',
) -> list[Path]:
    list_code = f"""
import json, os
work_dir = {_remote_work_dir_expr(remote_work_dir)}
cloud_dir = os.path.join(work_dir, 'cifar10_cloud')
ckpt_dir = os.path.join(work_dir, 'checkpoints_v4_998')
include_weights = {bool(include_weights)!r}

targets = []
def add_if_exists(abs_path, rel_path):
    if os.path.isfile(abs_path):
        targets.append({{'abs_path': abs_path, 'rel_path': rel_path, 'size': os.path.getsize(abs_path)}})

add_if_exists(os.path.join(cloud_dir, 'train.log'), 'train.log')
add_if_exists(os.path.join(ckpt_dir, 'train_status.json'), 'train_status.json')
add_if_exists(os.path.join(ckpt_dir, 'final_summary.json'), 'final_summary.json')
add_if_exists(os.path.join(ckpt_dir, 'ensemble_opt_summary.json'), 'ensemble_opt_summary.json')
add_if_exists(os.path.join(ckpt_dir, 'v5_frozen_ensemble.json'), 'v5_frozen_ensemble.json')
add_if_exists(os.path.join(ckpt_dir, 'v5_stage5_test_report.json'), 'v5_stage5_test_report.json')
for _st_fn in ('stage0_report.json', 'stage1_report.json', 'stage2_report.json', 'stage3_report.json'):
    add_if_exists(os.path.join(ckpt_dir, _st_fn), _st_fn)

if os.path.isdir(ckpt_dir):
    for fn in sorted(os.listdir(ckpt_dir)):
        full = os.path.join(ckpt_dir, fn)
        if fn.endswith('_val_history.json') or (fn.startswith('v5_') and fn.endswith('_history.json')):
            add_if_exists(full, f'metrics/{{fn}}')
        elif include_weights and fn.endswith('.pt') and ('resume' not in fn):
            add_if_exists(full, f'weights/{{fn}}')

plots_dir = os.path.join(ckpt_dir, 'plots')
if os.path.isdir(plots_dir):
    for fn in sorted(os.listdir(plots_dir)):
        if fn.endswith('.png'):
            add_if_exists(os.path.join(plots_dir, fn), f'plots/{{fn}}')

print({REMOTE_EXEC_MARKER!r} + json.dumps({{'files': targets}}, ensure_ascii=False))
"""
    listing = client.execute_json(list_code, exec_timeout=60)
    files = listing.get('files', [])
    if not files:
        print('[Pull] 回収対象ファイルがまだ存在しません。')
        return []

    local_out_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []
    chunk_size = 4 * 1024 * 1024  # 4 MB per chunk

    for item in files:
        abs_path = item['abs_path']
        rel_path = item['rel_path']
        size = int(item['size'])
        dest = local_out_dir / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_dest = dest.with_suffix(dest.suffix + '.part')

        offset = 0
        sha_local = hashlib.sha256()
        sha_remote = None
        with open(tmp_dest, 'wb') as out_f:
            while offset < size or (size == 0 and offset == 0):
                read_code = f"""
import base64, hashlib, json
path = {abs_path!r}
offset = {offset}
nbytes = {chunk_size}
with open(path, 'rb') as f:
    f.seek(offset)
    chunk = f.read(nbytes)
eof = (offset + len(chunk) >= {size})
full_sha = None
if eof:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(blk)
    full_sha = h.hexdigest()
print({REMOTE_EXEC_MARKER!r} + json.dumps({{
    'b64': base64.b64encode(chunk).decode('ascii'),
    'n': len(chunk),
    'sha256': full_sha,
}}))
"""
                resp = client.execute_json(read_code, exec_timeout=120)
                raw = base64.b64decode(resp['b64'])
                out_f.write(raw)
                sha_local.update(raw)
                offset += resp['n']
                if resp.get('sha256'):
                    sha_remote = resp['sha256']
                if size == 0 or resp['n'] == 0:
                    break

        if sha_remote and sha_local.hexdigest() != sha_remote:
            tmp_dest.unlink(missing_ok=True)
            raise RuntimeError(f'Checksum mismatch while pulling {rel_path}')
        os.replace(tmp_dest, dest)
        downloaded.append(dest)
        print(f'[Pull OK] {rel_path} ({size / 1024:.1f} KB) -> {dest}')
        if gcs_bucket:
            _sync_local_file_to_gcs(dest, gcs_bucket, rel_path)

    return downloaded


def cmd_pull(client: JupyterRemoteClient, args: argparse.Namespace) -> int:
    pull_artifacts(
        client,
        remote_work_dir=args.remote_work_dir,
        local_out_dir=Path(args.output_dir),
        include_weights=args.include_weights,
        gcs_bucket=args.gcs_bucket,
    )
    return 0


def send_webhook(webhook_url: str, message: str) -> None:
    if not webhook_url:
        return
    try:
        # Compatible with both Discord ('content') and Slack ('text') webhooks
        payload = json.dumps({'content': message, 'text': message}).encode('utf-8')
        req = urllib.request.Request(
            webhook_url,
            data=payload,
            headers={'Content-Type': 'application/json', 'User-Agent': 'cifar10-gcp-runner/1.0'},
            method='POST',
        )
        with urllib.request.urlopen(req, timeout=15):
            pass
    except Exception as e:
        print(f'[Webhook Warning] Notification failed: {e}')


def cmd_watch(client: JupyterRemoteClient, args: argparse.Namespace) -> int:
    retries = 0
    consecutive_conn_errors = 0
    print(
        f"[Watch] Monitoring {mask_url(args.url)} every {args.interval}s "
        f"(auto_resume={args.auto_resume}, max_retries={args.max_retries})"
    )

    while True:
        try:
            st = fetch_remote_status(client, args.remote_work_dir, log_lines=5)
            consecutive_conn_errors = 0
        except Exception as e:
            consecutive_conn_errors += 1
            max_conn = getattr(args, 'max_conn_errors', 0)
            if max_conn > 0 and consecutive_conn_errors >= max_conn:
                print(
                    f"[Watch Error] Reached {consecutive_conn_errors} consecutive connection errors: {e}",
                    flush=True,
                )
                return 2
            wait_sec = min(args.interval * consecutive_conn_errors, 300)
            print(f"[Watch Warning] Connection/API error ({consecutive_conn_errors}): {e} -> retry in {wait_sec}s", flush=True)
            time.sleep(wait_sec)
            continue

        ts = st.get('train_status') or {}
        state = ts.get('state', 'unknown')
        phase = ts.get('phase', '-')
        model = ts.get('current_model') or '-'
        ep = ts.get('current_epoch', 0)
        tot_ep = ts.get('total_epochs', 7)
        now = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        print(
            f"[{now}] running={st['running']} | state={state} | phase={phase} | "
            f"model={model} ({ep}/{tot_ep}) | GPU: {st['gpu']}",
            flush=True,
        )

        if state == 'completed' or (not st['running'] and st.get('has_final_summary') and state != 'failed'):
            print('[Watch] Training completed! Pulling artifacts...', flush=True)
            pull_artifacts(
                client,
                remote_work_dir=args.remote_work_dir,
                local_out_dir=Path(args.output_dir),
                include_weights=args.include_weights,
                gcs_bucket=args.gcs_bucket,
            )
            fs = st.get('final_summary') or {}
            lines = ['CIFAR-10 学習完了 (gpu.aimpast.com)']
            for k, t in fs.get('test_ensemble', {}).items():
                lines.append(f"- {k}: Test Acc {t['acc']*100:.2f}% (err={t['errors']}, NLL={t['nll']:.4f})")
            send_webhook(args.webhook_url, '\n'.join(lines))
            return 0

        if not st['running']:
            if args.auto_resume and retries < args.max_retries:
                retries += 1
                err_msg = ts.get('error') or 'Process exited unexpectedly'
                print(
                    f"[Watch] Remote trainer stopped (state={state}, error={err_msg}). "
                    f"Auto-resuming ({retries}/{args.max_retries})...",
                    flush=True,
                )
                send_webhook(
                    args.webhook_url,
                    f'[CIFAR-10 Watch] 学習プロセス停止を検知 (state={state})。自動再開します ({retries}/{args.max_retries})',
                )
                try:
                    start_remote_training(client, args)
                except Exception as e:
                    print(f'[Watch Error] Auto-resume failed: {e}', flush=True)
            else:
                msg = f"[Watch] Training stopped (state={state}, retries={retries}/{args.max_retries}). Exiting."
                print(msg, flush=True)
                send_webhook(args.webhook_url, msg)
                pull_artifacts(
                    client,
                    remote_work_dir=args.remote_work_dir,
                    local_out_dir=Path(args.output_dir),
                    include_weights=False,
                    gcs_bucket=args.gcs_bucket,
                )
                return 1

        time.sleep(args.interval)


def cmd_stop(client: JupyterRemoteClient, args: argparse.Namespace) -> int:
    code = f"""
import json, os, signal, subprocess, time
_ps_args = subprocess.run(['ps', '-eo', 'pid=,args='], capture_output=True, text=True)
roots = []
for _ln in _ps_args.stdout.splitlines():
    _parts = _ln.strip().split(None, 1)
    if len(_parts) != 2 or not _parts[0].isdigit():
        continue
    _argv = _parts[1].split()
    if _argv and os.path.basename(_argv[0]).startswith('python') and 'py_compile' not in _argv and any(os.path.basename(t) == 'train_cifar10_998.py' for t in _argv[1:]):
        roots.append(int(_parts[0]))
ps = subprocess.run(['ps', '-eo', 'pid=,ppid='], capture_output=True, text=True)
children_map, parent_map = {{}}, {{}}
for ln in ps.stdout.splitlines():
    parts = ln.split()
    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
        pid, ppid = int(parts[0]), int(parts[1])
        children_map.setdefault(ppid, []).append(pid)
        parent_map[pid] = ppid

protected = set()
cur = os.getpid()
while cur and cur not in protected:
    protected.add(cur)
    cur = parent_map.get(cur, 0)

targets = []
seen = set()
stack = list(roots)
while stack:
    p = stack.pop()
    if p in seen or p in protected:
        continue
    seen.add(p)
    targets.append(p)
    for ch in children_map.get(p, []):
        if ch not in protected:
            stack.append(ch)

for p in reversed(targets):
    try:
        os.kill(p, signal.SIGTERM)
    except ProcessLookupError:
        pass
if targets:
    time.sleep(2.0)
for p in reversed(targets):
    try:
        os.kill(p, 0)
        os.kill(p, signal.SIGKILL)
    except ProcessLookupError:
        pass

print({REMOTE_EXEC_MARKER!r} + json.dumps({{'stopped_pids': targets}}))
"""
    res = client.execute_json(code, exec_timeout=60)
    pids = res.get('stopped_pids', [])
    if pids:
        print(f'[Stopped] Terminated remote training PIDs: {pids}')
    else:
        print('[Info] 稼働中の train_cifar10_998.py プロセスは見つかりませんでした。')
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description='Remote CIFAR-10 training orchestrator from GCP VM to gpu.aimpast.com (Jupyter/Colab Local Runtime URL)'
    )
    p.add_argument('--env-file', default='.env', help='Optional .env file path (default: .env)')
    p.add_argument('--url', default='', help='Colab local runtime Jupyter URL (or env JUPYTER_RUNTIME_URL)')
    p.add_argument('--token', default='', help='Optional Jupyter token override (or env JUPYTER_TOKEN)')
    p.add_argument('--cookie', default='', help='Optional Cookie header (or env JUPYTER_COOKIE)')
    p.add_argument('--insecure', action='store_true', help='Skip TLS certificate verification (or env JUPYTER_INSECURE=1)')
    p.add_argument('--remote-work-dir', default='', help='Remote work dir override (default: auto /content/persistent)')
    p.add_argument('--timeout', type=int, default=30, help='HTTP request timeout in seconds')

    sub = p.add_subparsers(dest='command', required=True)

    sub.add_parser('check', help='Check connectivity, GPU, disk, and packages on gpu.aimpast.com')

    p_dep = sub.add_parser('deploy', help='Upload train_cifar10_998.py to gpu.aimpast.com')
    p_dep.add_argument('--script', default=str(DEFAULT_SCRIPT_PATH), help='Path to local train_cifar10_998.py')

    def add_train_flags(sp: argparse.ArgumentParser) -> None:
        sp.add_argument('--script', default=str(DEFAULT_SCRIPT_PATH), help='Path to local train_cifar10_998.py')
        sp.add_argument('--no-deploy', action='store_true', help='Skip uploading train_cifar10_998.py before start')
        sp.add_argument('--stage', default='', choices=['', '0', '1', '2', '3', '4', '5'], help='v5 pipeline stage (0..5)')
        sp.add_argument('--phase1-only', action='store_true', help='Legacy compat flag')
        sp.add_argument('--models', default='all', help='Model subset: all or comma-separated eva02,dinov3,dinov2,siglip2,convnext')
        sp.add_argument('--cv-models', default='', help='5-Fold CV models in Stage 4 (e.g. eva02,dinov3 or all or none)')
        sp.add_argument('--folds', default='', help='Comma-separated fold indices (e.g. 0,1,2,3,4)')
        sp.add_argument('--no-fold-perturb', action='store_true', help='Disable per-fold hyperparam perturbations')
        sp.add_argument('--unified-224', action='store_true', help='Force 224px unified final/eval resolution')
        sp.add_argument('--convnext-final-size', type=int, default=None, choices=[224, 384], help='ConvNeXt final resolution')
        sp.add_argument('--norm-mode', default='', choices=['', 'pretrained', 'imagenet', 'cifar10'], help='Input normalization mode')
        sp.add_argument('--stage0-resolutions', default='', help='Comma-separated Stage 0 resolutions (default 224,336)')
        sp.add_argument('--effective-batch-size', type=int, default=None, help='Effective batch size (default 64)')
        sp.add_argument('--clean-tail-epochs', type=float, default=None, help='Clean-Tail 224px epoch count override')
        sp.add_argument('--p-mix', type=float, default=None, help='Mixup/CutMix probability override')
        sp.add_argument('--force-retrain', action='store_true', help='Ignore saved checkpoints and train from scratch')
        sp.add_argument('--confirm-final-test', action='store_true', help='Confirm one-shot Stage 5 sealed Test evaluation')
        sp.add_argument('--allow-rerun-stage5', action='store_true', help='Allow rerunning Stage 5 Test evaluation')
        sp.add_argument('--data-dir', default='', help='Optional CIFAR-10 path on remote GPU server')
        sp.add_argument('--dry-run', action='store_true', help='Verify remote config without training')
        sp.add_argument('--remote-gcs-bucket', default='', help='Optional GCS URI synced directly from GPU server')
        sp.add_argument('--gcs-sync-weights', action='store_true', help='Also sync .pt model weights to remote GCS bucket')

    p_start = sub.add_parser('start', help='Deploy and start background training on gpu.aimpast.com')
    add_train_flags(p_start)

    p_st = sub.add_parser('status', help='Inspect remote GPU, progress, checkpoints, and train.log')
    p_st.add_argument('--log-lines', type=int, default=20, help='Number of trailing log lines to display')
    p_st.add_argument('--json', action='store_true', help='Output raw JSON')

    p_watch = sub.add_parser('watch', help='Monitor training continuously, auto-resume, pull results & sync to GCS')
    add_train_flags(p_watch)
    p_watch.add_argument('--interval', type=int, default=60, help='Polling interval in seconds (default: 60)')
    p_watch.add_argument('--no-auto-resume', dest='auto_resume', action='store_false', help='Disable auto-resume on crash')
    p_watch.set_defaults(auto_resume=True)
    p_watch.add_argument('--max-retries', type=int, default=3, help='Max auto-resume attempts (default: 3)')
    p_watch.add_argument('--max-conn-errors', type=int, default=0, help='Exit with code 2 after N consecutive connection errors (default: 0=unlimited)')
    p_watch.add_argument('--output-dir', default='./remote_outputs', help='Local directory for pulled results')
    p_watch.add_argument('--include-weights', action='store_true', help='Also download .pt weights on completion')
    p_watch.add_argument('--gcs-bucket', default='', help='Optional GCS URI (gs://bucket/prefix) uploaded from GCP VM on pull')
    p_watch.add_argument('--webhook-url', default='', help='Optional Discord/Slack Webhook URL for notifications')

    p_pull = sub.add_parser('pull', help='Download final_summary.json, logs, plots (and optionally weights)')
    p_pull.add_argument('--output-dir', default='./remote_outputs', help='Local directory to save files')
    p_pull.add_argument('--include-weights', action='store_true', help='Also download final .pt weights')
    p_pull.add_argument('--gcs-bucket', default='', help='Optional GCS URI (gs://bucket/prefix) to upload pulled files')

    sub.add_parser('stop', help='Safely stop remote training process')
    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    load_dotenv_file(args.env_file)

    args.url = args.url or os.environ.get('JUPYTER_RUNTIME_URL', '')
    args.token = args.token or os.environ.get('JUPYTER_TOKEN', '')
    args.cookie = args.cookie or os.environ.get('JUPYTER_COOKIE', '')
    args.remote_work_dir = args.remote_work_dir or os.environ.get('REMOTE_WORK_DIR', '')
    if not args.insecure and os.environ.get('JUPYTER_INSECURE', '').lower() in ('1', 'true', 'yes'):
        args.insecure = True
    if hasattr(args, 'gcs_bucket') and not args.gcs_bucket:
        args.gcs_bucket = os.environ.get('GCS_BUCKET', '')
    if hasattr(args, 'webhook_url') and not args.webhook_url:
        args.webhook_url = os.environ.get('WEBHOOK_URL', '')

    client = JupyterRemoteClient(
        raw_url=args.url,
        token=args.token,
        timeout=args.timeout,
        verify_ssl=(not args.insecure),
        cookie=args.cookie,
    )

    handlers = {
        'check': cmd_check,
        'deploy': cmd_deploy,
        'start': cmd_start,
        'status': cmd_status,
        'watch': cmd_watch,
        'pull': cmd_pull,
        'stop': cmd_stop,
    }
    return handlers[args.command](client, args)


if __name__ == '__main__':
    sys.exit(main())
