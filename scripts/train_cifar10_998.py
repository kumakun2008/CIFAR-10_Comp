#!/usr/bin/env python3
"""
CIFAR-10 99.8%+ Target 4-Model Ensemble Training Script (Cloud / Remote GPU Ready)

Based on kumakun2008_998.ipynb:
- 4 diverse models:
  1. DINOv2-Large/14-Reg4 ([CLS; PatchMean] 2048-dim head)
  2. EVA-02-Large/14
  3. SigLIP 2 SO400M/14
  4. ConvNeXt-Large (channels_last CNN)
- Unified 7-epoch schedule per model:
  Ep 1: LP-Warmup (@224px, backbone frozen in eval mode)
  Ep 2-5: Full FT (@224px, per-block LLRD, CutMix/Mixup, Jitter, Random Erasing)
  Ep 6: Cooldown 1 (@224px, clean images, label smoothing 0.01)
  Ep 7: High-Res Cooldown 2 (@336px, clean images, label smoothing 0.01)
- Phase 1 (45k/5k) + optional Phase 2 (50k full retrain)
- 2-View HFlip & 8-View Multi-Scale Bicubic TTA @336px
- Arithmetic Mean vs Log-Prob PoE ensemble evaluation
- Atomic per-epoch resume checkpoints (100% compatible with checkpoints_v4_998)
- Headless execution, structured train_status.json progress tracking, optional GCS sync
"""

import argparse
import copy
import datetime
import gc
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.request

# Ensure unbuffered-like logging for remote log streaming
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
if hasattr(sys.stderr, 'reconfigure'):
    try:
        sys.stderr.reconfigure(line_buffering=True)
    except Exception:
        pass

def _is_wsl2() -> bool:
    if os.environ.get('WSL_DISTRO_NAME'):
        return True
    try:
        with open('/proc/version', 'r', encoding='utf-8', errors='ignore') as f:
            ver = f.read().lower()
        return ('microsoft' in ver) or ('wsl' in ver)
    except OSError:
        return False


if _is_wsl2():
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'max_split_size_mb:128')
else:
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')


def _configure_cache_dirs(work_dir: str | None) -> None:
    candidates = []
    if work_dir:
        candidates.append(work_dir)
    candidates.append('/content/persistent')
    for base in candidates:
        if base and os.path.isdir(base) and os.access(base, os.W_OK):
            try:
                if shutil.disk_usage(base).free >= 10 * (1024 ** 3):
                    os.environ.setdefault('HF_HOME', os.path.join(base, '.cache', 'huggingface'))
                    os.environ.setdefault('TORCH_HOME', os.path.join(base, '.cache', 'torch'))
                    return
            except OSError:
                continue


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='CIFAR-10 99.8%+ 4-Model Ensemble Trainer (Headless / Remote GPU / GCP Sync)'
    )
    parser.add_argument(
        '--work-dir',
        type=str,
        default=os.environ.get('CIFAR10_WORK_DIR', ''),
        help='Base working directory (default: /content/persistent if writable, else current directory)',
    )
    parser.add_argument(
        '--ckpt-dir',
        type=str,
        default=os.environ.get('CIFAR10_CKPT_DIR', ''),
        help='Checkpoint directory (default: Drive -> <work-dir>/checkpoints_v4_998 -> ./checkpoints_v4_998)',
    )
    parser.add_argument(
        '--data-dir',
        type=str,
        default=os.environ.get('CIFAR10_DATA_DIR', ''),
        help='Optional pre-extracted CIFAR-10 directory or tar location',
    )
    parser.add_argument(
        '--phase1-only',
        action='store_true',
        help='Skip Phase 2 (50k full retrain) and evaluate Phase 1 (45k) models on test set (~5.5-6.5h on RTX 3090)',
    )
    parser.add_argument(
        '--models',
        type=str,
        default='all',
        help='Comma-separated subset of models to run: all or subset of dinov2,eva02,siglip2,convnext',
    )
    parser.add_argument(
        '--force-retrain',
        action='store_true',
        help='Ignore existing checkpoints and retrain from scratch',
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=1234,
        help='Base random seed (default: 1234)',
    )
    parser.add_argument(
        '--ft-epochs',
        type=int,
        default=6,
        help='Number of fine-tuning epochs after LP-Warmup (default: 6 -> total 7 epochs)',
    )
    parser.add_argument(
        '--cooldown-epochs',
        type=int,
        default=2,
        help='Number of final cooldown epochs within ft-epochs (default: 2)',
    )
    parser.add_argument(
        '--effective-batch-size',
        type=int,
        default=128,
        help='Effective batch size via gradient accumulation (default: 128)',
    )
    parser.add_argument(
        '--train-image-size',
        type=int,
        default=224,
        help='Main fine-tuning resolution (default: 224)',
    )
    parser.add_argument(
        '--final-image-size',
        type=int,
        default=224,
        help='Final cooldown and TTA evaluation resolution (default: 224; pass 336 for legacy high-res cooldown)',
    )
    parser.add_argument(
        '--use-pretrained-norm',
        action='store_true',
        default=False,
        help='Apply each backbone pretrained mean/std to all models (default: only SigLIP 2 uses 0.5/0.5 to preserve existing checkpoints)',
    )
    parser.add_argument(
        '--compile',
        action='store_true',
        default=False,
        help='Enable torch.compile during Full-FT training (opt-in, falls back safely on failure)',
    )
    parser.add_argument(
        '--compile-mode',
        type=str,
        default='default',
        help='torch.compile mode when --compile is enabled (default: default)',
    )
    parser.add_argument(
        '--no-plots',
        action='store_true',
        help='Disable saving matplotlib PNG figures',
    )
    parser.add_argument(
        '--no-tqdm',
        action='store_true',
        help='Disable tqdm progress bars (cleaner logs for non-interactive runs)',
    )
    parser.add_argument(
        '--status-file',
        type=str,
        default='',
        help='Path to write structured JSON status updates (default: <ckpt-dir>/train_status.json)',
    )
    parser.add_argument(
        '--gcs-bucket',
        type=str,
        default=os.environ.get('CIFAR10_GCS_BUCKET', ''),
        help='Optional GCS URI (e.g. gs://my-bucket/cifar10_v4) to sync summary/plots/status',
    )
    parser.add_argument(
        '--gcs-sync-weights',
        action='store_true',
        help='Also upload final model weight .pt files to --gcs-bucket',
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Validate environment, GPU profile, paths, and selected models without downloading or training',
    )
    return parser.parse_args()


# Parse args early so cache env vars are configured before importing torch/timm
ARGS = parse_args()
_configure_cache_dirs(ARGS.work_dir or None)

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import torch.optim as optim  # noqa: E402
import torchvision.datasets as datasets  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix  # noqa: E402

try:
    import timm  # noqa: E402
except ImportError:
    print('[Setup] timm not found; installing timm via pip...', flush=True)
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'timm'])
    import timm  # noqa: E402

try:
    from tqdm import tqdm, trange  # noqa: E402
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable

    def trange(*args, **kwargs):
        return range(*args)


# ==============================================================================
# Constants & Runtime Environment
# ==============================================================================

EXPECTED_TAR_SIZE = 170498071
OFFICIAL_URL = 'https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz'
MIRROR_URL = 'https://data.brainchip.com/dataset-mirror/cifar10/cifar-10-python.tar.gz'

SEED = ARGS.seed
TRAIN_IMAGE_SIZE = ARGS.train_image_size
FINAL_IMAGE_SIZE = ARGS.final_image_size
EFFECTIVE_BATCH_SIZE = ARGS.effective_batch_size
FORCE_RETRAIN = ARGS.force_retrain
RUN_PHASE2_FULL_TRAIN = not ARGS.phase1_only

OUTPUT_DIM = 10
DROP_PATH_RATE = 0.20
WEIGHT_DECAY = 1e-2
MIXUP_ALPHA = 0.2
CUTMIX_ALPHA = 1.0
LABEL_SMOOTHING = 0.05
EMA_DECAY = 0.992

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
use_amp = (device.type == 'cuda')
amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
use_scaler = (use_amp and amp_dtype == torch.float16)
gpu_name = torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) if device.type == 'cuda' else 0.0


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    try:
        if hasattr(timm, 'layers') and hasattr(timm.layers, 'set_fused_attn'):
            timm.layers.set_fused_attn(True)
    except Exception:
        pass
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if hasattr(torch, 'set_float32_matmul_precision'):
            torch.set_float32_matmul_precision('high')
        if hasattr(torch.backends.cuda, 'enable_flash_sdp'):
            torch.backends.cuda.enable_flash_sdp(True)
        if hasattr(torch.backends.cuda, 'enable_mem_efficient_sdp'):
            torch.backends.cuda.enable_mem_efficient_sdp(True)


# ==============================================================================
# GPU Profile & Memory Management
# ==============================================================================

_OOM_SAFE_MB_CACHE: dict[tuple[str, int], int] = {}
_OOM_SAFE_GC_CACHE: dict[tuple[str, int], bool] = {}
_OOM_SAFE_EVAL_BS_CACHE: dict[int, int] = {}


class _RecoverableOOMError(RuntimeError):
    pass


def _is_cuda_oom(exc: BaseException) -> bool:
    oom_cls = getattr(torch.cuda, 'OutOfMemoryError', None)
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in ('out of memory', 'cuda_error_out_of_memory', 'cumemsetaccess'))


def _resolve_model_profile(is_heavy_400m: bool = False, model_profile: str | None = None) -> str:
    if model_profile is not None:
        return model_profile
    return 'vit_400m' if is_heavy_400m else 'vit_300m'


def should_use_grad_ckpt(image_size: int = TRAIN_IMAGE_SIZE, is_heavy_400m: bool = False, model_profile: str | None = None) -> bool:
    profile = _resolve_model_profile(is_heavy_400m=is_heavy_400m, model_profile=model_profile)
    if _OOM_SAFE_GC_CACHE.get((str(profile), int(image_size))):
        return True
    if vram_gb >= 70:  # H100 (80 GB) / G4 (96 GB)
        return bool(image_size >= 336 and profile == 'vit_400m')
    if vram_gb >= 35:  # A100 (40 GB)
        return bool(image_size >= 336 and profile != 'cnn')
    if vram_gb >= 23.0:  # RTX 3090 / 4090 (24 GB, ~21-22 GB usable on WSL2)
        if profile == 'cnn':
            return False
        if image_size < 336:
            return False
        return True
    if vram_gb >= 20.0:  # Colab L4 (22.0 GB)
        return not (profile == 'cnn' and image_size < 336)
    return True  # T4 (14.7 GB) etc.


def get_micro_batch_size(image_size: int = TRAIN_IMAGE_SIZE, is_heavy_400m: bool = False, model_profile: str | None = None) -> int:
    profile = _resolve_model_profile(is_heavy_400m=is_heavy_400m, model_profile=model_profile)
    if vram_gb >= 70:
        return 32 if image_size >= 336 else (128 if profile == 'cnn' else 64)
    elif vram_gb >= 35:
        if image_size >= 336:
            return 16 if profile == 'vit_400m' else 32
        return 32 if profile in ('vit_400m', 'vit_300m_swiglu') else 64
    elif vram_gb >= 23.0:  # RTX 3090 / 4090 (24 GB, safe for WSL2 + lazy AdamW states)
        if image_size >= 336:
            if profile in ('cnn', 'vit_400m'):
                return 16
            return 32
        if profile == 'cnn':
            return 64
        if profile == 'vit_400m':
            return 16
        if profile in ('vit_300m', 'vit_300m_swiglu'):
            return 32
        return 32
    elif vram_gb >= 20.0:
        return 16 if image_size >= 336 else 32
    elif vram_gb >= 12.0:
        return 8 if image_size >= 336 else 16
    else:
        return 8


def get_lp_batch_size(image_size: int = TRAIN_IMAGE_SIZE, is_heavy_400m: bool = False, model_profile: str | None = None) -> int:
    profile = _resolve_model_profile(is_heavy_400m=is_heavy_400m, model_profile=model_profile)
    if vram_gb >= 35:
        return 128
    if vram_gb >= 23.0:
        return 64 if image_size >= 336 else 128
    if vram_gb >= 20.0:
        return 64
    return get_micro_batch_size(image_size, is_heavy_400m=is_heavy_400m, model_profile=profile)


def get_eval_batch_size(image_size: int = FINAL_IMAGE_SIZE) -> int:
    if vram_gb >= 35:
        return 250 if image_size >= 336 else 500
    if vram_gb >= 23.0:
        return 128 if image_size >= 336 else 256
    if vram_gb >= 20.0:
        return 50 if image_size >= 336 else 100
    return 25 if image_size >= 336 else 50


def clear_cuda_memory() -> None:
    for _attr in ('last_traceback', 'last_value', 'last_type', 'last_exc'):
        if hasattr(sys, _attr):
            try:
                setattr(sys, _attr, None)
            except Exception:
                pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ==============================================================================
# Storage, Checkpoints, Status Tracker & Optional GCS Sync
# ==============================================================================

def resolve_storage_dirs(args: argparse.Namespace) -> tuple[str, str, str, str]:
    work_dir = args.work_dir
    if not work_dir:
        if os.path.isdir('/content/persistent') and os.access('/content/persistent', os.W_OK):
            work_dir = '/content/persistent'
        else:
            work_dir = os.getcwd()

    drive_ckpt_dir = '/content/drive/MyDrive/Colab_Data/CIFAR10/checkpoints_v4_998'
    persistent_ckpt_dir = os.path.join(work_dir, 'checkpoints_v4_998')
    local_ckpt_dir = os.path.abspath('./checkpoints_v4_998')

    if args.ckpt_dir:
        ckpt_dir = os.path.abspath(args.ckpt_dir)
        storage_label = 'Custom'
    elif os.path.isdir('/content/drive/MyDrive') and os.access('/content/drive/MyDrive', os.W_OK):
        ckpt_dir = drive_ckpt_dir
        storage_label = 'Google Drive'
    elif os.path.isdir(work_dir) and os.access(work_dir, os.W_OK):
        ckpt_dir = os.path.abspath(persistent_ckpt_dir)
        storage_label = work_dir
    else:
        ckpt_dir = local_ckpt_dir
        storage_label = 'Local'

    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(local_ckpt_dir, exist_ok=True)
    return work_dir, ckpt_dir, local_ckpt_dir, storage_label


WORK_DIR, CKPT_DIR, LOCAL_CKPT_DIR, CKPT_STORAGE_LABEL = resolve_storage_dirs(ARGS)
PERSISTENT_CKPT_DIR = '/content/persistent/checkpoints_v4_998'
PLOTS_DIR = os.path.join(CKPT_DIR, 'plots')
STATUS_FILE = ARGS.status_file or os.path.join(CKPT_DIR, 'train_status.json')


def save_json_atomic(data: dict, path: str) -> bool:
    tmp_dest = path + '.tmp'
    try:
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(tmp_dest, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp_dest, path)
        return True
    except OSError as e:
        print(f'[Warning] Failed to save JSON to {path}: {e}', flush=True)
        if os.path.exists(tmp_dest):
            try:
                os.remove(tmp_dest)
            except OSError:
                pass
        return False


def sync_file_to_gcs(local_path: str, gcs_bucket_uri: str, rel_name: str | None = None) -> bool:
    if not gcs_bucket_uri or not os.path.isfile(local_path):
        return False
    base = gcs_bucket_uri.rstrip('/')
    target_name = rel_name or os.path.basename(local_path)
    dest = f'{base}/{target_name}'

    for cmd in (
        ['gcloud', 'storage', 'cp', local_path, dest],
        ['gsutil', '-q', 'cp', local_path, dest],
    ):
        if shutil.which(cmd[0]):
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode == 0:
                print(f'[GCS] Uploaded {local_path} -> {dest}', flush=True)
                return True
            print(f'[GCS Warning] {" ".join(cmd[:2])} failed: {res.stderr.strip()[:200]}', flush=True)

    try:
        from google.cloud import storage  # type: ignore
        without_scheme = dest[5:] if dest.startswith('gs://') else dest
        bucket_name, _, blob_path = without_scheme.partition('/')
        client = storage.Client()
        bucket = client.bucket(bucket_name)
        blob = bucket.blob(blob_path)
        blob.upload_from_filename(local_path)
        print(f'[GCS] Uploaded via Python SDK: {local_path} -> {dest}', flush=True)
        return True
    except Exception as e:
        print(f'[GCS Warning] Upload skipped for {local_path} ({e})', flush=True)
        return False


class StatusTracker:
    def __init__(self, path: str, gcs_bucket: str = ''):
        self.path = path
        self.gcs_bucket = gcs_bucket
        self.data = {
            'state': 'initializing',
            'pid': os.getpid(),
            'gpu': gpu_name,
            'vram_gb': round(vram_gb, 2),
            'ckpt_dir': CKPT_DIR,
            'run_phase2_full_train': RUN_PHASE2_FULL_TRAIN,
            'phase': 'init',
            'current_model': None,
            'current_epoch': 0,
            'total_epochs': 1 + ARGS.ft_epochs,
            'started_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'updated_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'models': {},
            'error': None,
        }
        self._flush(sync_gcs=False)

    def update(self, sync_gcs: bool = False, **kwargs) -> None:
        self.data.update(kwargs)
        self.data['updated_at'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        self._flush(sync_gcs=sync_gcs)

    def update_model(self, short_name: str, info: dict, sync_gcs: bool = False) -> None:
        entry = self.data['models'].setdefault(short_name, {})
        entry.update(info)
        self.data['updated_at'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        self._flush(sync_gcs=sync_gcs)

    def _flush(self, sync_gcs: bool = False) -> None:
        save_json_atomic(self.data, self.path)
        if sync_gcs and self.gcs_bucket:
            sync_file_to_gcs(self.path, self.gcs_bucket, 'train_status.json')


def pack_state_dict_fp16(state_dict: dict) -> dict:
    packed = {}
    for k, v in state_dict.items():
        t = v.detach().cpu()
        if t.is_floating_point() and t.ndim >= 2:
            t = t.half()
        packed[k] = t
    return packed


def save_checkpoint_atomic(obj, path: str) -> bool:
    tmp_local = None
    tmp_dest = path + '.tmp'
    is_gdrive = os.path.abspath(path).startswith('/content/drive')
    try:
        if is_gdrive:
            fd, tmp_local = tempfile.mkstemp(prefix='ckpt_', suffix='.pt')
            os.close(fd)
            torch.save(obj, tmp_local)
            shutil.copy2(tmp_local, tmp_dest)
            os.replace(tmp_dest, path)
        else:
            torch.save(obj, tmp_dest)
            os.replace(tmp_dest, path)
        return True
    except OSError as e:
        print(f'[Warning] Failed to save checkpoint to {path}: {e}', flush=True)
        if os.path.exists(tmp_dest):
            try:
                os.remove(tmp_dest)
            except OSError:
                pass
        return False
    finally:
        if tmp_local and os.path.exists(tmp_local):
            try:
                os.remove(tmp_local)
            except OSError:
                pass


def save_resume_checkpoint_safe(obj, filename: str, min_drive_free_gb: float = 8.0) -> bool:
    target_dir = CKPT_DIR
    if CKPT_DIR != LOCAL_CKPT_DIR:
        try:
            free_gb = shutil.disk_usage(CKPT_DIR).free / (1024 ** 3)
            if free_gb < min_drive_free_gb:
                print(
                    f'[Warning] {CKPT_STORAGE_LABEL} 空き容量が {free_gb:.1f} GB (< {min_drive_free_gb:.1f} GB) のため、'
                    f'レジュームをローカル ({LOCAL_CKPT_DIR}) に保存します。',
                    flush=True,
                )
                target_dir = LOCAL_CKPT_DIR
        except OSError:
            pass
    path = os.path.join(target_dir, filename)
    ok = save_checkpoint_atomic(obj, path)
    if (not ok) and (target_dir != LOCAL_CKPT_DIR):
        fallback_path = os.path.join(LOCAL_CKPT_DIR, filename)
        print(f'[Warning] {CKPT_STORAGE_LABEL} 保存失敗のため {fallback_path} にフォールバック保存します。', flush=True)
        ok = save_checkpoint_atomic(obj, fallback_path)
    return ok


def find_resume_checkpoint(filename: str) -> str | None:
    candidates = []
    for d in dict.fromkeys([CKPT_DIR, PERSISTENT_CKPT_DIR, LOCAL_CKPT_DIR]):
        if not os.path.isdir(d):
            continue
        p = os.path.join(d, filename)
        if os.path.exists(p):
            try:
                candidates.append((os.path.getmtime(p), p))
            except OSError:
                candidates.append((0.0, p))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def remove_resume_checkpoint(filename: str) -> None:
    for d in dict.fromkeys([CKPT_DIR, PERSISTENT_CKPT_DIR, LOCAL_CKPT_DIR]):
        if not os.path.isdir(d):
            continue
        p = os.path.join(d, filename)
        if os.path.exists(p):
            try:
                os.remove(p)
            except OSError:
                pass


def load_checkpoint_safe(path: str, map_location, weights_only: bool = True, mmap: bool = False):
    kwargs = {'map_location': map_location}
    if mmap and (map_location == 'cpu' or map_location == torch.device('cpu')):
        kwargs['mmap'] = True
    try:
        return torch.load(path, weights_only=weights_only, **kwargs)
    except (TypeError, RuntimeError):
        kwargs.pop('mmap', None)
        try:
            return torch.load(path, weights_only=weights_only, **kwargs)
        except TypeError:
            return torch.load(path, **kwargs)


def _load_optimizer_state_low_ram(optimizer, opt_state, target_device: torch.device) -> None:
    """Move non-scalar optimizer moment tensors (exp_avg/exp_avg_sq) to GPU before
    optimizer.load_state_dict() so PyTorch's internal deepcopy uses GPU VRAM instead of
    spiking container CPU RAM."""
    if target_device.type == 'cuda' and isinstance(opt_state, dict) and isinstance(opt_state.get('state'), dict):
        state_dict = opt_state['state']
        for pid in list(state_dict.keys()):
            entry = state_dict[pid]
            if isinstance(entry, dict):
                for k in list(entry.keys()):
                    v = entry[k]
                    if torch.is_tensor(v) and v.device.type == 'cpu' and v.ndim > 0:
                        entry[k] = v.to(target_device, non_blocking=False)
    optimizer.load_state_dict(opt_state)
    if isinstance(opt_state, dict):
        opt_state.clear()
    gc.collect()
    if target_device.type == 'cuda':
        torch.cuda.empty_cache()


# ==============================================================================
# Dataset Loading
# ==============================================================================

def _has_extracted_cifar10(root_dir: str) -> bool:
    if not root_dir:
        return False
    batch_dir = os.path.join(root_dir, 'cifar-10-batches-py')
    if not os.path.isdir(batch_dir):
        return False
    required_files = (
        'batches.meta',
        'data_batch_1',
        'data_batch_2',
        'data_batch_3',
        'data_batch_4',
        'data_batch_5',
        'test_batch',
    )
    return all(os.path.isfile(os.path.join(batch_dir, fn)) for fn in required_files)


def _find_local_cifar10_tar(expected_size: int, dest_tar_path: str, extra_roots: list[str] | None = None) -> str | None:
    target_abs = os.path.abspath(dest_tar_path)
    direct_candidates = [
        os.path.join(ARGS.data_dir, 'cifar-10-python.tar.gz') if ARGS.data_dir else '',
        ARGS.data_dir if (ARGS.data_dir and ARGS.data_dir.endswith('.tar.gz')) else '',
        os.path.join(WORK_DIR, 'cifar-10-python.tar.gz'),
        os.path.join(WORK_DIR, 'data', 'cifar-10-python.tar.gz'),
        '/content/cifar-10-python.tar.gz',
        os.path.abspath('cifar-10-python.tar.gz'),
        '/content/persistent/cifar-10-python.tar.gz',
        '/content/persistent/Colab_Data/CIFAR10/cifar-10-python.tar.gz',
        '/content/persistent/data/cifar-10-python.tar.gz',
        '/content/data/cifar-10-python.tar.gz',
        '/content/drive/MyDrive/Colab_Data/CIFAR10/cifar-10-python.tar.gz',
        '/content/drive/MyDrive/cifar-10-python.tar.gz',
    ]
    seen = set()
    for p in direct_candidates:
        if not p:
            continue
        ap = os.path.abspath(p)
        if ap == target_abs or ap in seen:
            continue
        seen.add(ap)
        if os.path.isfile(ap):
            try:
                sz = os.path.getsize(ap)
            except OSError:
                continue
            if sz == expected_size:
                return ap
            print(f'[Warning] サイズ不一致のためスキップ ({ap}: {sz} bytes != {expected_size})', flush=True)

    search_roots = list(extra_roots) if extra_roots is not None else [
        ARGS.data_dir, WORK_DIR, '/content', '/content/data', '/content/persistent', os.getcwd()
    ]
    exclude_dirs = {'.data', 'drive', 'sample_data', '.cache', '.git'}
    seen_roots = set()
    for base in search_roots:
        if not base:
            continue
        base_abs = os.path.abspath(base)
        if base_abs in seen_roots or not os.path.isdir(base_abs):
            continue
        seen_roots.add(base_abs)
        for cur_root, dirs, files in os.walk(base_abs):
            rel = os.path.relpath(cur_root, base_abs)
            rel_depth = 0 if rel == '.' else len(rel.split(os.sep))
            if rel_depth >= 2:
                dirs[:] = []
            else:
                dirs[:] = sorted(
                    d for d in dirs
                    if d not in exclude_dirs and not d.startswith('checkpoints')
                )
            for fn in sorted(files):
                if fn.startswith('cifar-10-python') and fn.endswith('.tar.gz'):
                    ap = os.path.abspath(os.path.join(cur_root, fn))
                    if ap == target_abs or ap in seen:
                        continue
                    seen.add(ap)
                    try:
                        sz = os.path.getsize(ap)
                    except OSError:
                        continue
                    if sz == expected_size:
                        return ap
    return None


def _download_with_progress(url: str, dest_path: str, expected_size: int = EXPECTED_TAR_SIZE, timeout: int = 30) -> None:
    tmp_path = dest_path + '.part'
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    downloaded = 0
    next_pct = 10
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp_path, 'wb') as out_f:
            total_hdr = resp.headers.get('Content-Length')
            total_size = int(total_hdr) if (total_hdr and total_hdr.isdigit()) else expected_size
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out_f.write(chunk)
                downloaded += len(chunk)
                if total_size > 0:
                    pct = int(downloaded * 100 / total_size)
                    while pct >= next_pct and next_pct <= 100:
                        print(f'  ... {next_pct}% ({downloaded / (1024 ** 2):.1f} / {total_size / (1024 ** 2):.1f} MB)', flush=True)
                        next_pct += 10
        actual_size = os.path.getsize(tmp_path)
        if actual_size != expected_size:
            raise ValueError(f'Downloaded size mismatch: {actual_size} != {expected_size}')
        os.replace(tmp_path, dest_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def load_cifar10_tensors():
    persistent_dir = '/content/persistent' if (os.path.isdir('/content/persistent') and os.access('/content/persistent', os.W_OK)) else None
    pre_extracted_roots = (
        ARGS.data_dir,
        os.path.join(WORK_DIR, 'data'),
        os.path.join(WORK_DIR, '.data'),
        WORK_DIR,
        '/content/data',
        '/content/persistent/data',
        '/content/persistent/.data',
        '/content/persistent',
        '.data',
    )
    root = next((cand for cand in pre_extracted_roots if _has_extracted_cifar10(cand)), None)

    if root is not None:
        print(f'Using pre-extracted CIFAR-10 directly from: {os.path.join(root, "cifar-10-batches-py")}', flush=True)
        train_raw = datasets.CIFAR10(root=root, train=True, download=False)
        test_raw = datasets.CIFAR10(root=root, train=False, download=False)
    else:
        root = os.path.join(WORK_DIR, '.data') if os.access(WORK_DIR, os.W_OK) else '.data'
        os.makedirs(root, exist_ok=True)
        tar_path = os.path.join(root, 'cifar-10-python.tar.gz')

        if not os.path.exists(tar_path) or os.path.getsize(tar_path) != EXPECTED_TAR_SIZE:
            found_local = _find_local_cifar10_tar(expected_size=EXPECTED_TAR_SIZE, dest_tar_path=tar_path)
            if found_local is not None:
                print(f'Copying CIFAR-10 from local/persistent path: {found_local}', flush=True)
                shutil.copy2(found_local, tar_path)

            if not os.path.exists(tar_path) or os.path.getsize(tar_path) != EXPECTED_TAR_SIZE:
                last_err = None
                for url in (OFFICIAL_URL, MIRROR_URL):
                    try:
                        print(f'Downloading CIFAR-10 from: {url}', flush=True)
                        _download_with_progress(url, tar_path, expected_size=EXPECTED_TAR_SIZE, timeout=30)
                        last_err = None
                        break
                    except Exception as e:
                        last_err = e
                        print(f'[Warning] Download failed from {url}: {e}', flush=True)
                if last_err is not None and (not os.path.exists(tar_path) or os.path.getsize(tar_path) != EXPECTED_TAR_SIZE):
                    raise RuntimeError(f'CIFAR-10 download failed from all sources: {last_err}')

        if persistent_dir and os.path.isfile(tar_path) and os.path.getsize(tar_path) == EXPECTED_TAR_SIZE:
            persistent_tar = os.path.join(persistent_dir, 'cifar-10-python.tar.gz')
            try:
                if os.path.abspath(tar_path) != os.path.abspath(persistent_tar):
                    if not os.path.isfile(persistent_tar) or os.path.getsize(persistent_tar) != EXPECTED_TAR_SIZE:
                        tmp_ptar = persistent_tar + '.tmp'
                        shutil.copy2(tar_path, tmp_ptar)
                        os.replace(tmp_ptar, persistent_tar)
                        print(f'Cached CIFAR-10 archive to {persistent_tar}', flush=True)
            except OSError as e:
                print(f'[Warning] Failed to cache CIFAR-10 to {persistent_dir}: {e}', flush=True)

        train_raw = datasets.CIFAR10(root=root, train=True, download=True)
        test_raw = datasets.CIFAR10(root=root, train=False, download=True)

    # Compute normalization statistics from training set only (competition rule)
    means = train_raw.data.mean(axis=(0, 1, 2)) / 255
    stds = train_raw.data.std(axis=(0, 1, 2)) / 255
    print(f'Calculated means: {means}', flush=True)
    print(f'Calculated stds: {stds}', flush=True)

    mean_t = torch.tensor(means, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(stds, dtype=torch.float32).view(1, 3, 1, 1)

    X_all_cpu = torch.from_numpy(train_raw.data).permute(0, 3, 1, 2).float().div_(255.0)
    X_all_cpu = (X_all_cpu - mean_t) / std_t
    Y_all_cpu = torch.tensor(train_raw.targets, dtype=torch.long)

    X_test_cpu = torch.from_numpy(test_raw.data).permute(0, 3, 1, 2).float().div_(255.0)
    X_test_cpu = (X_test_cpu - mean_t) / std_t
    Y_test_cpu = torch.tensor(test_raw.targets, dtype=torch.long)

    valid_ratio = 0.9
    n_train_examples = int(len(X_all_cpu) * valid_ratio)
    split_generator = torch.Generator().manual_seed(SEED)
    perm_idx = torch.randperm(len(X_all_cpu), generator=split_generator)
    train_idx = perm_idx[:n_train_examples]
    valid_idx = perm_idx[n_train_examples:]

    X_full = X_all_cpu.to(device)
    Y_full = Y_all_cpu.to(device)
    X_train = X_full[train_idx]
    Y_train = Y_full[train_idx]
    X_valid = X_full[valid_idx]
    Y_valid = Y_full[valid_idx]
    X_test = X_test_cpu.to(device)
    Y_test = Y_test_cpu.to(device)

    return {
        'X_full': X_full,
        'Y_full': Y_full,
        'X_train': X_train,
        'Y_train': Y_train,
        'X_valid': X_valid,
        'Y_valid': Y_valid,
        'X_test': X_test,
        'Y_test': Y_test,
        'Y_test_cpu': Y_test_cpu,
        'classes': test_raw.classes,
        'cifar_means': [float(v) for v in means],
        'cifar_stds': [float(v) for v in stds],
    }


# ==============================================================================
# Model Definitions, LLRD & EMA
# ==============================================================================

class DINOv2ConcatClassifier(nn.Module):
    def __init__(self, num_classes: int = 10, drop_path_rate: float = DROP_PATH_RATE, img_size: int = FINAL_IMAGE_SIZE):
        super().__init__()
        self.backbone = timm.create_model(
            'vit_large_patch14_reg4_dinov2.lvd142m',
            pretrained=True,
            num_classes=0,
            drop_path_rate=drop_path_rate,
            img_size=img_size,
            dynamic_img_size=True,
        )
        embed_dim = self.backbone.num_features
        self.num_prefix_tokens = getattr(self.backbone, 'num_prefix_tokens', 1)
        self.head = nn.Linear(embed_dim * 2, num_classes)
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    @property
    def grad_checkpointing(self) -> bool:
        return getattr(self.backbone, 'grad_checkpointing', False)

    def set_grad_checkpointing(self, enable: bool = True) -> None:
        if hasattr(self.backbone, 'set_grad_checkpointing'):
            self.backbone.set_grad_checkpointing(enable)

    def forward(self, x):
        feats = self.backbone.forward_features(x)
        cls_tok = feats[:, 0]
        patch_mean = feats[:, self.num_prefix_tokens:].mean(dim=1)
        emb = torch.cat([cls_tok, patch_mean], dim=1)
        return self.head(emb)


def build_dinov2_large_336(num_classes=10, drop_path_rate=DROP_PATH_RATE, grad_checkpointing=False, img_size=FINAL_IMAGE_SIZE):
    model = DINOv2ConcatClassifier(num_classes=num_classes, drop_path_rate=drop_path_rate, img_size=img_size)
    model.set_grad_checkpointing(bool(grad_checkpointing))
    return model


def build_eva02_large_336(num_classes=10, drop_path_rate=DROP_PATH_RATE, grad_checkpointing=False, img_size=FINAL_IMAGE_SIZE):
    model = timm.create_model(
        'eva02_large_patch14_448.mim_m38m_ft_in22k_in1k',
        pretrained=True,
        num_classes=num_classes,
        drop_path_rate=drop_path_rate,
        img_size=img_size,
        dynamic_img_size=True,
    )
    if hasattr(model, 'set_grad_checkpointing'):
        model.set_grad_checkpointing(bool(grad_checkpointing))
    return model


def build_siglip2_so400m_336(num_classes=10, drop_path_rate=DROP_PATH_RATE, grad_checkpointing=False, img_size=FINAL_IMAGE_SIZE):
    model = timm.create_model(
        'vit_so400m_patch14_siglip_378.v2_webli',
        pretrained=True,
        num_classes=num_classes,
        drop_path_rate=drop_path_rate,
        img_size=img_size,
        dynamic_img_size=True,
    )
    if hasattr(model, 'set_grad_checkpointing'):
        model.set_grad_checkpointing(bool(grad_checkpointing))
    return model


def build_convnext_large_336(num_classes=10, drop_path_rate=DROP_PATH_RATE, grad_checkpointing=False, img_size=FINAL_IMAGE_SIZE):
    _ = img_size  # ConvNeXt is resolution-agnostic; accept arg for unified builder signature
    model = timm.create_model(
        'convnext_large.fb_in22k',
        pretrained=True,
        num_classes=num_classes,
        drop_path_rate=drop_path_rate,
    )
    if hasattr(model, 'set_grad_checkpointing'):
        model.set_grad_checkpointing(bool(grad_checkpointing))
    return model


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _is_head_param(name: str) -> bool:
    clean = name[9:] if name.startswith('backbone.') else name
    return clean.startswith(('head.', 'fc.', 'classifier.'))


def _set_lp_train_mode(model: nn.Module) -> None:
    model.eval()
    if hasattr(model, 'head'):
        model.head.train()
    if hasattr(model, 'head_drop'):
        model.head_drop.train()


def _get_num_blocks(model: nn.Module):
    target = model.backbone if hasattr(model, 'backbone') else model
    if hasattr(target, 'blocks'):
        return ('vit', len(target.blocks))
    if hasattr(target, 'stages'):
        return ('convnext', len(target.stages))
    return None


def _get_layer_depth_info(name: str, block_info, layer_decay: float = 0.90, head_lr_mult: float = 2.5):
    clean = name[9:] if name.startswith('backbone.') else name
    if clean.startswith(('head.', 'fc.', 'classifier.')):
        return 'head', head_lr_mult
    if block_info is not None:
        arch_kind, num_blocks = block_info
        if clean.startswith(('attn_pool.', 'fc_norm.', 'norm.', 'head_norm.')):
            return num_blocks + 1, 1.0
        if clean.startswith(('stem.', 'patch_embed.', 'pos_embed', 'cls_token', 'reg_token', 'rope', 'norm_pre.')):
            return 0, layer_decay ** (num_blocks + 1)
        if arch_kind == 'vit' and clean.startswith('blocks.'):
            idx = int(clean.split('.')[1])
            return idx + 1, layer_decay ** (num_blocks - idx)
        if arch_kind == 'convnext' and clean.startswith('stages.'):
            idx = int(clean.split('.')[1])
            return idx + 1, layer_decay ** (num_blocks - idx)
        return num_blocks, layer_decay
    return 1, 1.0


NO_DECAY_KEYWORDS = (
    'bias', 'pos_embed', 'cls_token', 'reg_token', 'gamma',
    'rel_pos', 'rope', 'relative_position', 'logit_scale', 'latent',
)


def build_lp_param_groups(model: nn.Module, lr: float = 1e-3, weight_decay: float = 1e-2):
    decay_params, no_decay_params = [], []
    for name, p in model.named_parameters():
        is_head = _is_head_param(name)
        p.requires_grad_(is_head)
        if not is_head:
            continue
        is_no_decay = (p.ndim <= 1) or any(kw in name for kw in NO_DECAY_KEYWORDS)
        (no_decay_params if is_no_decay else decay_params).append(p)
    groups = []
    if decay_params:
        groups.append({'params': decay_params, 'lr': lr, 'weight_decay': weight_decay})
    if no_decay_params:
        groups.append({'params': no_decay_params, 'lr': lr, 'weight_decay': 0.0})
    return groups


def build_llrd_param_groups(model: nn.Module, base_lr: float, weight_decay: float = 1e-2, layer_decay: float = 0.90, head_lr_mult: float = 2.5):
    num_blocks = _get_num_blocks(model)
    groups = {}
    for name, p in model.named_parameters():
        p.requires_grad_(True)
        depth_id, lr_scale = _get_layer_depth_info(
            name, num_blocks, layer_decay=layer_decay, head_lr_mult=head_lr_mult
        )
        is_no_decay = (p.ndim <= 1) or any(kw in name for kw in NO_DECAY_KEYWORDS)
        wd = 0.0 if is_no_decay else weight_decay
        key = (depth_id, wd)
        if key not in groups:
            groups[key] = {'params': [], 'lr': base_lr * lr_scale, 'weight_decay': wd}
        groups[key]['params'].append(p)
    return list(groups.values())


def create_adamw(param_groups):
    if device.type == 'cuda':
        try:
            return optim.AdamW(param_groups, fused=True)
        except (TypeError, RuntimeError):
            pass
    return optim.AdamW(param_groups)


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.992):
        self.ema = copy.deepcopy(model).eval()
        if hasattr(self.ema, 'set_grad_checkpointing'):
            self.ema.set_grad_checkpointing(False)
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.num_updates = 0
        self._ema_float = []
        self._model_float = []
        self._ema_other = []
        self._model_other = []

        ema_tensors = dict(self.ema.named_parameters())
        ema_tensors.update(dict(self.ema.named_buffers()))
        model_tensors = dict(model.named_parameters())
        model_tensors.update(dict(model.named_buffers()))

        for k, ev in ema_tensors.items():
            if k.endswith('_renorm_scale') or k.endswith('_renorm_bias'):
                continue
            mv = model_tensors[k].detach()
            if ev.dtype.is_floating_point:
                self._ema_float.append(ev)
                self._model_float.append(mv)
            else:
                self._ema_other.append(ev)
                self._model_other.append(mv)

    @torch.no_grad()
    def update(self, model=None):
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        alpha = 1.0 - d
        if self._ema_float:
            try:
                torch._foreach_lerp_(self._ema_float, self._model_float, alpha)
            except RuntimeError:
                for ev, mv in zip(self._ema_float, self._model_float):
                    ev.mul_(d).add_(mv, alpha=alpha)
        for ev, mv in zip(self._ema_other, self._model_other):
            ev.copy_(mv)


def _normalize_norm_spec(norm) -> list[list[float]] | None:
    if norm is None:
        return None
    mean, std = norm
    return [
        [round(float(v), 6) for v in mean],
        [round(float(v), 6) for v in std],
    ]


def _resolve_spec_input_norm(spec: dict) -> list[list[float]] | None:
    use_pretrained = bool(getattr(ARGS, 'use_pretrained_norm', False))
    raw = spec.get('pretrained_norm') if use_pretrained else spec.get('input_norm')
    return _normalize_norm_spec(raw)


def _compute_renorm_affine(cifar_means, cifar_stds, target_norm) -> tuple[list[float], list[float]]:
    t_mean, t_std = target_norm
    scale = [float(c_s) / float(t_s) for c_s, t_s in zip(cifar_stds, t_std)]
    bias = [(float(c_m) - float(t_m)) / float(t_s) for c_m, t_m, t_s in zip(cifar_means, t_mean, t_std)]
    return scale, bias


def _attach_input_renorm(model: nn.Module, cifar_means, cifar_stds, target_norm) -> nn.Module:
    norm_spec = _normalize_norm_spec(target_norm)
    if norm_spec is None:
        model._has_input_renorm = False
        return model
    scale, bias = _compute_renorm_affine(cifar_means, cifar_stds, norm_spec)
    try:
        param_dev = next(model.parameters()).device
    except StopIteration:
        param_dev = device
    scale_t = torch.tensor(scale, dtype=torch.float32, device=param_dev).view(1, 3, 1, 1)
    bias_t = torch.tensor(bias, dtype=torch.float32, device=param_dev).view(1, 3, 1, 1)
    model.register_buffer('_renorm_scale', scale_t, persistent=False)
    model.register_buffer('_renorm_bias', bias_t, persistent=False)
    model._has_input_renorm = True
    return model


def _infer_checkpoint_init_img_size(state_dict: dict, spec: dict, default_img_size: int) -> int:
    patch_size = spec.get('patch_size')
    if not patch_size or not isinstance(state_dict, dict):
        return int(default_img_size)
    t = state_dict.get('pos_embed')
    if t is None:
        t = state_dict.get('backbone.pos_embed')
    if t is not None and hasattr(t, 'shape') and len(t.shape) == 3:
        n_tok = int(t.shape[1])
        for prefix in (0, 1, 5):
            rem = n_tok - prefix
            if rem > 0:
                g = math.isqrt(rem)
                if g * g == rem:
                    return int(g * patch_size)
    return int(default_img_size)


def build_configured_model(spec: dict, data: dict, init_img_size: int | None = None, grad_checkpointing: bool = False) -> nn.Module:
    size = FINAL_IMAGE_SIZE if init_img_size is None else int(init_img_size)
    model = spec['builder'](img_size=size).to(device)
    model = _maybe_convert_channels_last(model, spec.get('channels_last', False))
    model = _attach_input_renorm(
        model,
        data['cifar_means'],
        data['cifar_stds'],
        _resolve_spec_input_norm(spec),
    )
    if hasattr(model, 'set_grad_checkpointing'):
        model.set_grad_checkpointing(bool(grad_checkpointing))
    return model


def _maybe_compile_model(model: nn.Module):
    if not getattr(ARGS, 'compile', False) or device.type != 'cuda' or not hasattr(torch, 'compile'):
        return model
    mode = getattr(ARGS, 'compile_mode', 'default')
    try:
        print(f'[Compile] Compiling model with torch.compile(mode={mode!r})...', flush=True)
        return torch.compile(model, mode=mode)
    except Exception as exc:
        print(f'[Compile Warning] torch.compile failed ({exc}); falling back to eager mode.', flush=True)
        return model


def _maybe_convert_channels_last(model: nn.Module, enable: bool = False) -> nn.Module:
    if enable and device.type == 'cuda':
        model = model.to(memory_format=torch.channels_last)
        model._use_channels_last = True
    else:
        model._use_channels_last = False
    return model


def _sync_optimizer_channels_last(optimizer, model: nn.Module) -> None:
    if not getattr(model, '_use_channels_last', False):
        return
    for state in optimizer.state.values():
        for k, v in state.items():
            if torch.is_tensor(v) and v.ndim == 4:
                state[k] = v.to(memory_format=torch.channels_last)


def _format_input_for_model(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if getattr(model, '_has_input_renorm', False):
        scale = model._renorm_scale
        bias = model._renorm_bias
        if scale.device != x.device or scale.dtype != x.dtype:
            scale = scale.to(device=x.device, dtype=x.dtype)
            bias = bias.to(device=x.device, dtype=x.dtype)
        # Non-destructive out-of-place op so cached TTA inputs (e.g. x_full) stay untouched
        x = x.mul(scale).add(bias)
    if getattr(model, '_use_channels_last', False) and x.ndim == 4:
        return x.contiguous(memory_format=torch.channels_last)
    return x


_RES_TAG = f'{TRAIN_IMAGE_SIZE}px' if TRAIN_IMAGE_SIZE == FINAL_IMAGE_SIZE else f'{TRAIN_IMAGE_SIZE}->{FINAL_IMAGE_SIZE}px'

ALL_MODEL_SPECS = [
    {
        'key': 'dinov2',
        'name': f'DINOv2-Large/14-Reg4 [2048ヘッド] (SSL LVD-142M, {_RES_TAG})',
        'short_name': 'DINOv2-L',
        'builder': lambda img_size=FINAL_IMAGE_SIZE: build_dinov2_large_336(
            OUTPUT_DIM, grad_checkpointing=False, img_size=img_size
        ),
        'val_save_name': 'dinov2_large_336_val_best.pt',
        'val_resume_name': 'dinov2_large_336_val_resume.pt',
        'val_history_name': 'dinov2_large_336_val_history.json',
        'val_eval_cache': 'dinov2_large_336_val_eval.pt',
        'save_name': 'dinov2_large_336_full.pt',
        'resume_name': 'dinov2_large_336_resume.pt',
        'eval_cache': 'dinov2_large_336_test_eval.pt',
        'is_heavy_400m': False,
        'model_profile': 'vit_300m',
        'channels_last': False,
        'patch_size': 14,
        'input_norm': None,
        'pretrained_norm': ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        'lr': 3.5e-5,
        'layer_decay': 0.90,
        'head_lr_mult': 2.5,
        'seed': SEED,
    },
    {
        'key': 'eva02',
        'name': f'EVA-02-Large/14 (MIM M38M+IN22K/1K, {_RES_TAG})',
        'short_name': 'EVA-02-L',
        'builder': lambda img_size=FINAL_IMAGE_SIZE: build_eva02_large_336(
            OUTPUT_DIM, grad_checkpointing=False, img_size=img_size
        ),
        'val_save_name': 'eva02_large_336_val_best.pt',
        'val_resume_name': 'eva02_large_336_val_resume.pt',
        'val_history_name': 'eva02_large_336_val_history.json',
        'val_eval_cache': 'eva02_large_336_val_eval.pt',
        'save_name': 'eva02_large_336_full.pt',
        'resume_name': 'eva02_large_336_resume.pt',
        'eval_cache': 'eva02_large_336_test_eval.pt',
        'is_heavy_400m': False,
        'model_profile': 'vit_300m_swiglu',
        'channels_last': False,
        'patch_size': 14,
        'input_norm': None,
        'pretrained_norm': ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
        'lr': 3.5e-5,
        'layer_decay': 0.90,
        'head_lr_mult': 2.5,
        'seed': SEED + 1,
    },
    {
        'key': 'siglip2',
        'name': f'SigLIP 2 SO400M/14 (WebLI-10B, {_RES_TAG})',
        'short_name': 'SigLIP2-SO400M',
        'builder': lambda img_size=FINAL_IMAGE_SIZE: build_siglip2_so400m_336(
            OUTPUT_DIM, grad_checkpointing=False, img_size=img_size
        ),
        'val_save_name': 'siglip2_so400m_336_val_best.pt',
        'val_resume_name': 'siglip2_so400m_336_val_resume.pt',
        'val_history_name': 'siglip2_so400m_336_val_history.json',
        'val_eval_cache': 'siglip2_so400m_336_val_eval.pt',
        'save_name': 'siglip2_so400m_336_full.pt',
        'resume_name': 'siglip2_so400m_336_resume.pt',
        'eval_cache': 'siglip2_so400m_336_test_eval.pt',
        'is_heavy_400m': True,
        'model_profile': 'vit_400m',
        'channels_last': False,
        'patch_size': 14,
        'input_norm': ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        'pretrained_norm': ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        'lr': 3.0e-5,
        'layer_decay': 0.92,
        'head_lr_mult': 2.5,
        'seed': SEED + 2,
    },
    {
        'key': 'convnext',
        'name': f'ConvNeXt-Large (CNN IN-22K, {_RES_TAG})',
        'short_name': 'ConvNeXt-L',
        'builder': lambda img_size=FINAL_IMAGE_SIZE: build_convnext_large_336(
            OUTPUT_DIM, grad_checkpointing=False, img_size=img_size
        ),
        'val_save_name': 'convnext_large_336_val_best.pt',
        'val_resume_name': 'convnext_large_336_val_resume.pt',
        'val_history_name': 'convnext_large_336_val_history.json',
        'val_eval_cache': 'convnext_large_336_val_eval.pt',
        'save_name': 'convnext_large_336_full.pt',
        'resume_name': 'convnext_large_336_resume.pt',
        'eval_cache': 'convnext_large_336_test_eval.pt',
        'is_heavy_400m': False,
        'model_profile': 'cnn',
        'channels_last': True,
        'patch_size': None,
        'input_norm': None,
        'pretrained_norm': ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        'lr': 8.0e-5,
        'layer_decay': 0.80,
        'head_lr_mult': 3.0,
        'seed': SEED + 3,
    },
]


def select_model_specs(models_arg: str) -> list[dict]:
    if not models_arg or models_arg.strip().lower() == 'all':
        return list(ALL_MODEL_SPECS)
    wanted = [m.strip().lower() for m in models_arg.split(',') if m.strip()]
    by_key = {s['key']: s for s in ALL_MODEL_SPECS}
    invalid = [w for w in wanted if w not in by_key]
    if invalid:
        raise ValueError(f'Unknown model keys: {invalid}. Choose from: {list(by_key.keys())}')
    return [by_key[w] for w in wanted]


# ==============================================================================
# Augmentation, Training, Evaluation & TTA
# ==============================================================================

def calculate_accuracy(y_pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    top_pred = y_pred.argmax(1, keepdim=True)
    correct = top_pred.eq(y.view_as(top_pred)).sum()
    return correct.float() / y.shape[0]


_GRID_32_CACHE = {}
_AUG_IDX_CACHE = {}


def _get_32_grid(dev):
    key = str(dev)
    if key not in _GRID_32_CACHE:
        yy = torch.arange(32, device=dev).view(1, 1, 32, 1)
        xx = torch.arange(32, device=dev).view(1, 1, 1, 32)
        _GRID_32_CACHE[key] = (yy, xx)
    return _GRID_32_CACHE[key]


def _get_aug_indices(dev, B, C, H, W):
    key = (str(dev), B, C, H, W)
    if key not in _AUG_IDX_CACHE:
        b_idx = torch.arange(B, device=dev).view(B, 1, 1, 1)
        c_idx = torch.arange(C, device=dev).view(1, C, 1, 1)
        rows_base = torch.arange(H, device=dev).view(1, 1, H, 1)
        cols_base = torch.arange(W, device=dev).view(1, 1, 1, W)
        _AUG_IDX_CACHE[key] = (b_idx, c_idx, rows_base, cols_base)
    return _AUG_IDX_CACHE[key]


def augment_and_resize_batch(x, image_size=224, pad=4, jitter_prob=0.5, erase_prob=0.25):
    B, C, H, W = x.shape
    x_pad = F.pad(x, (pad, pad, pad, pad), mode='reflect')
    top = torch.randint(0, 2 * pad + 1, (B, 1, 1, 1), device=x.device)
    left = torch.randint(0, 2 * pad + 1, (B, 1, 1, 1), device=x.device)
    b_idx, c_idx, rows_base, cols_base = _get_aug_indices(x.device, B, C, H, W)
    out = x_pad[b_idx, c_idx, top + rows_base, left + cols_base]

    flip_mask = (torch.rand(B, 1, 1, 1, device=x.device) < 0.5)
    out = torch.where(flip_mask, torch.flip(out, dims=[3]), out)

    if jitter_prob > 0:
        apply_jitter = (torch.rand(B, 1, 1, 1, device=x.device) < jitter_prob)
        scale = torch.empty(B, 1, 1, 1, device=x.device).uniform_(0.85, 1.15)
        shift = torch.empty(B, 1, 1, 1, device=x.device).uniform_(-0.15, 0.15)
        out = torch.where(apply_jitter, out * scale + shift, out)

    if erase_prob > 0:
        cy = torch.randint(0, H, (B, 1, 1, 1), device=x.device)
        cx = torch.randint(0, W, (B, 1, 1, 1), device=x.device)
        min_half = max(2, int(H * 0.07))
        max_half = max(4, int(H * 0.21)) + 1
        half_h = torch.randint(min_half, max_half, (B, 1, 1, 1), device=x.device)
        half_w = torch.randint(min_half, max_half, (B, 1, 1, 1), device=x.device)
        apply_cut = (torch.rand(B, 1, 1, 1, device=x.device) < erase_prob)
        if H == 32 and W == 32:
            yy, xx = _get_32_grid(x.device)
        else:
            yy = torch.arange(H, device=x.device).view(1, 1, H, 1)
            xx = torch.arange(W, device=x.device).view(1, 1, 1, W)
        erase_mask = (
            apply_cut
            & (yy >= cy - half_h) & (yy < cy + half_h)
            & (xx >= cx - half_w) & (xx < cx + half_w)
        )
        out = out.masked_fill(erase_mask, 0.0)

    return F.interpolate(out, size=(image_size, image_size), mode='bicubic', align_corners=False)


def mixup_data(x, y, alpha=0.2):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)
    mixed_x = lam * x + (1.0 - lam) * x[index, :]
    return mixed_x, y, y[index], lam


def cutmix_data(x, y, alpha=1.0):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    batch_size, _, H, W = x.size()
    index = torch.randperm(batch_size, device=x.device)
    cut_rat = math.sqrt(max(0.0, 1.0 - lam))
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)
    cx = random.randrange(W)
    cy = random.randrange(H)
    x1 = max(0, cx - cut_w // 2)
    y1 = max(0, cy - cut_h // 2)
    x2 = min(W, cx + cut_w // 2)
    y2 = min(H, cy + cut_h // 2)
    mixed_x = x.clone()
    if x2 > x1 and y2 > y1:
        mixed_x[:, :, y1:y2, x1:x2] = x[index, :, y1:y2, x1:x2]
        lam = 1.0 - float((x2 - x1) * (y2 - y1)) / float(W * H)
    else:
        lam = 1.0
    return mixed_x, y, y[index], lam


def mixup_cutmix_data(x, y, mixup_alpha=0.2, cutmix_alpha=1.0, switch_prob=0.5):
    if cutmix_alpha > 0 and (mixup_alpha <= 0 or random.random() < switch_prob):
        return cutmix_data(x, y, alpha=cutmix_alpha)
    if mixup_alpha > 0:
        return mixup_data(x, y, alpha=mixup_alpha)
    return x, y, y, 1.0


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1.0 - lam) * criterion(pred, y_b)


def count_total_opt_steps(n_samples: int, epochs: int, micro_batch_size: int) -> int:
    mb = max(1, int(micro_batch_size))
    grad_accum = max(1, EFFECTIVE_BATCH_SIZE // mb)
    eff_bs = max(1, mb * grad_accum)
    steps_per_epoch = math.ceil(n_samples / eff_bs)
    return steps_per_epoch * epochs


def create_warmup_cosine_step_scheduler(optimizer, total_steps: int, warmup_steps: int, min_lr_ratio: float = 0.01):
    total_steps = max(1, int(total_steps))
    warmup_steps = max(1, min(int(warmup_steps), total_steps))

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        denom = max(1, total_steps - warmup_steps)
        progress = min(1.0, float(step - warmup_steps) / float(denom))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_epoch_gpu(model, X_data, Y_data, batch_size, image_size, optimizer, criterion, scaler,
                    scheduler=None, grad_accum=1, ema=None, mixup_alpha=0.2, cutmix_alpha=1.0,
                    switch_prob=0.5, jitter_prob=0.5, erase_prob=0.25,
                    use_amp=True, amp_dtype=torch.bfloat16, max_grad_norm=1.0,
                    keep_eval_backbone=False, desc='Train', forward_fn=None,
                    cache_key=None, initial_grad_ckpt: bool = False, return_stats: bool = False):
    if keep_eval_backbone:
        _set_lp_train_mode(model)
    else:
        model.train()
    call_model = model if forward_fn is None else forward_fn
    n = int(X_data.size(0))
    cur_mb = max(1, int(batch_size))
    eff_bs = max(1, cur_mb * max(1, int(grad_accum)))
    gc_enabled = bool(initial_grad_ckpt)

    if n <= 0:
        if return_stats:
            return 0.0, 0.0, cur_mb, max(1, math.ceil(eff_bs / cur_mb)), gc_enabled
        return 0.0, 0.0

    perm = torch.randperm(n, device=X_data.device)
    num_groups = math.ceil(n / eff_bs)
    total_loss = torch.zeros((), device=X_data.device, dtype=torch.float32)
    total_acc = torch.zeros((), device=X_data.device, dtype=torch.float32)
    total_samples = 0

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    scaler_enabled = scaler.is_enabled()
    optimizer.zero_grad(set_to_none=True)

    group_starts = range(0, n, eff_bs)
    use_bar = (not ARGS.no_tqdm) and sys.stdout.isatty()
    iterator = tqdm(group_starts, total=num_groups, desc=desc, leave=False, mininterval=5.0) if use_bar else group_starts
    log_interval = max(1, num_groups // 8)

    def _run_group_microbatches(group_idx_tensor, mb: int):
        group_len = int(group_idx_tensor.size(0))
        g_loss = torch.zeros((), device=X_data.device, dtype=torch.float32)
        g_acc = torch.zeros((), device=X_data.device, dtype=torch.float32)
        for sub_start in range(0, group_len, mb):
            idx = group_idx_tensor[sub_start:sub_start + mb]
            sub_len = int(idx.size(0))
            x = x_mixed = x_in = y_pred = loss = acc = scaled_loss = None
            try:
                x = augment_and_resize_batch(
                    X_data[idx], image_size=image_size, jitter_prob=jitter_prob, erase_prob=erase_prob
                )
                y = Y_data[idx]

                if mixup_alpha > 0 or cutmix_alpha > 0:
                    x_mixed, y_a, y_b, lam = mixup_cutmix_data(
                        x, y, mixup_alpha=mixup_alpha, cutmix_alpha=cutmix_alpha, switch_prob=switch_prob
                    )
                    x_in = _format_input_for_model(model, x_mixed)
                    with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
                        y_pred = call_model(x_in)
                        loss = mixup_criterion(criterion, y_pred, y_a, y_b, lam)
                    acc = lam * calculate_accuracy(y_pred, y_a) + (1.0 - lam) * calculate_accuracy(y_pred, y_b)
                else:
                    x_in = _format_input_for_model(model, x)
                    with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
                        y_pred = call_model(x_in)
                        loss = criterion(y_pred, y)
                    acc = calculate_accuracy(y_pred, y)

                scaled_loss = loss * (float(sub_len) / float(group_len))
                if scaler_enabled:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                g_loss = g_loss + loss.detach().float() * sub_len
                g_acc = g_acc + acc.detach().float() * sub_len
            finally:
                del x, x_mixed, x_in, y_pred, loss, acc, scaled_loss
        return g_loss, g_acc, group_len

    for group_idx, group_start in enumerate(iterator):
        group_indices = perm[group_start:group_start + eff_bs]
        while True:
            optimizer.zero_grad(set_to_none=True)
            try:
                g_loss, g_acc, g_count = _run_group_microbatches(group_indices, cur_mb)
                break
            except Exception as exc:
                if not _is_cuda_oom(exc):
                    raise
                err_msg = str(exc)
                exc.__traceback__ = None
                optimizer.zero_grad(set_to_none=True)
                clear_cuda_memory()
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats(device)
                if cur_mb > 8:
                    next_mb = max(8, cur_mb // 2)
                    if cache_key is not None:
                        _OOM_SAFE_MB_CACHE[cache_key] = next_mb
                    print(
                        f'[Auto-Backoff] CUDA OOM at {desc} group {group_idx + 1}/{num_groups} '
                        f'(mb={cur_mb} -> {next_mb}); retrying group...',
                        flush=True,
                    )
                    cur_mb = next_mb
                    continue
                if (not gc_enabled) and (not keep_eval_backbone) and hasattr(model, 'set_grad_checkpointing'):
                    model.set_grad_checkpointing(True)
                    gc_enabled = True
                    call_model = model
                    if cache_key is not None:
                        _OOM_SAFE_GC_CACHE[cache_key] = True
                    print(
                        f'[Auto-Backoff] CUDA OOM at {desc} group {group_idx + 1}/{num_groups} '
                        f'(mb={cur_mb}); enabling gradient checkpointing and retrying group...',
                        flush=True,
                    )
                    continue
                raise RuntimeError(f'CUDA OOM even at minimum mb={cur_mb}, grad_ckpt={gc_enabled}: {err_msg}') from None

        if scaler_enabled:
            scaler.unscale_(optimizer)
            if max_grad_norm is not None and trainable_params:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            step_applied = (scaler.get_scale() >= scale_before)
        else:
            if max_grad_norm is not None and trainable_params:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step_applied = True
        if step_applied:
            if scheduler is not None:
                scheduler.step()
            if ema is not None:
                ema.update(model)

        total_loss = total_loss + g_loss
        total_acc = total_acc + g_acc
        total_samples += g_count
        if use_bar and hasattr(iterator, 'set_postfix') and ((group_idx + 1) % 20 == 0 or (group_idx + 1) == num_groups):
            avg_l = (total_loss / max(1, total_samples)).item()
            avg_a = (total_acc / max(1, total_samples)).item() * 100.0
            iterator.set_postfix(loss=f'{avg_l:.3f}', acc=f'{avg_a:.2f}%')
        elif (not use_bar) and ((group_idx + 1) % log_interval == 0 or (group_idx + 1) == num_groups):
            avg_l = (total_loss / max(1, total_samples)).item()
            avg_a = (total_acc / max(1, total_samples)).item() * 100.0
            pct = (group_idx + 1) * 100.0 / num_groups
            print(f'  [{desc}] {group_idx + 1}/{num_groups} ({pct:.0f}%) | loss={avg_l:.3f} | acc={avg_a:.2f}%', flush=True)

    avg_loss = (total_loss / max(1, total_samples)).item()
    avg_acc = (total_acc / max(1, total_samples)).item()
    if return_stats:
        return avg_loss, avg_acc, cur_mb, max(1, math.ceil(eff_bs / cur_mb)), gc_enabled
    return avg_loss, avg_acc


def run_train_epoch_oom_safe(
    model, X_data, Y_data, batch_size, image_size, optimizer, criterion, scaler,
    model_profile: str, **kwargs
):
    cache_key = (str(model_profile), int(image_size))
    cur_mb = min(int(batch_size), int(_OOM_SAFE_MB_CACHE.get(cache_key, batch_size)))
    cur_ga = max(1, EFFECTIVE_BATCH_SIZE // cur_mb)
    init_gc = bool(kwargs.pop('initial_grad_ckpt', False))
    keep_eval_backbone = bool(kwargs.get('keep_eval_backbone', False))
    if _OOM_SAFE_GC_CACHE.get(cache_key) and (not keep_eval_backbone) and hasattr(model, 'set_grad_checkpointing'):
        model.set_grad_checkpointing(True)
        init_gc = True

    loop_kwargs = dict(kwargs)
    loop_kwargs['grad_accum'] = cur_ga
    loop_kwargs['cache_key'] = cache_key
    loop_kwargs['initial_grad_ckpt'] = init_gc
    loop_kwargs['return_stats'] = True
    return train_epoch_gpu(
        model, X_data, Y_data, cur_mb, image_size, optimizer, criterion, scaler,
        **loop_kwargs
    )


def _run_eval_oom_safe(fn, initial_bs: int, image_size: int):
    bs = min(int(initial_bs), int(_OOM_SAFE_EVAL_BS_CACHE.get(int(image_size), initial_bs)))
    while True:
        try:
            return fn(bs)
        except Exception as exc:
            if (not _is_cuda_oom(exc)) or bs <= 16:
                raise
            next_bs = max(16, bs // 2)
            _OOM_SAFE_EVAL_BS_CACHE[int(image_size)] = next_bs
            print(
                f'[Auto-Backoff] Eval CUDA OOM at {image_size}px, eval_bs={bs}; retrying with eval_bs={next_bs}',
                flush=True,
            )
            clear_cuda_memory()
            bs = next_bs


def evaluate_gpu(model, X_data, Y_data, batch_size, image_size, criterion,
                 use_amp=True, amp_dtype=torch.bfloat16):
    model.eval()
    n = X_data.size(0)

    def _run(bs: int):
        total_loss = torch.zeros((), device=X_data.device, dtype=torch.float32)
        total_acc = torch.zeros((), device=X_data.device, dtype=torch.float32)
        num_batches = 0
        logits_list = []

        with torch.inference_mode():
            for start in range(0, n, bs):
                x = F.interpolate(
                    X_data[start:start + bs], size=(image_size, image_size),
                    mode='bicubic', align_corners=False
                )
                x = _format_input_for_model(model, x)
                y = Y_data[start:start + bs]
                with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
                    y_pred = model(x)
                y_pred_f = y_pred.float()
                loss = criterion(y_pred_f, y)
                acc = calculate_accuracy(y_pred_f, y)
                total_loss += loss.detach()
                total_acc += acc.detach()
                logits_list.append(y_pred_f.detach())
                num_batches += 1

        all_logits = torch.cat(logits_list, dim=0)
        logit_std = all_logits.std().item()
        return (total_loss / num_batches).item(), (total_acc / num_batches).item(), logit_std

    return _run_eval_oom_safe(_run, batch_size, image_size)


def epoch_time(start_time: float, end_time: float) -> tuple[int, int]:
    elapsed_time = end_time - start_time
    elapsed_mins = int(elapsed_time / 60)
    elapsed_secs = int(elapsed_time - (elapsed_mins * 60))
    return elapsed_mins, elapsed_secs


def _iter_tta_views(x_32, image_size=FINAL_IMAGE_SIZE):
    x_full = F.interpolate(x_32, size=(image_size, image_size), mode='bicubic', align_corners=False)
    yield x_full
    yield torch.flip(x_full, dims=[3])
    del x_full

    x_zoom_30 = F.interpolate(x_32[:, :, 1:31, 1:31], size=(image_size, image_size), mode='bicubic', align_corners=False)
    yield x_zoom_30
    yield torch.flip(x_zoom_30, dims=[3])
    del x_zoom_30

    x_zoom_28 = F.interpolate(x_32[:, :, 2:30, 2:30], size=(image_size, image_size), mode='bicubic', align_corners=False)
    yield x_zoom_28
    yield torch.flip(x_zoom_28, dims=[3])
    del x_zoom_28

    x_pad36 = F.pad(x_32, (2, 2, 2, 2), mode='reflect')
    x_zoom_out = F.interpolate(x_pad36, size=(image_size, image_size), mode='bicubic', align_corners=False)
    del x_pad36
    yield x_zoom_out
    yield torch.flip(x_zoom_out, dims=[3])


def predict_2view_tta_single(model, x_32, image_size=FINAL_IMAGE_SIZE, use_amp=True, amp_dtype=torch.bfloat16):
    x_full = F.interpolate(x_32, size=(image_size, image_size), mode='bicubic', align_corners=False)
    probs_sum = 0.0
    with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
        for v in (x_full, torch.flip(x_full, dims=[3])):
            probs_sum = probs_sum + F.softmax(model(_format_input_for_model(model, v)).float(), dim=-1)
    return probs_sum / 2.0


def predict_1_2_8view_tta_single(model, x_32, image_size=FINAL_IMAGE_SIZE, use_amp=True, amp_dtype=torch.bfloat16):
    logits_1v = None
    probs_2v_sum = 0.0
    probs_8v_sum = 0.0
    n_views = 0
    with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
        for i, v in enumerate(_iter_tta_views(x_32, image_size=image_size)):
            logits = model(_format_input_for_model(model, v)).float()
            probs = F.softmax(logits, dim=-1)
            if i == 0:
                logits_1v = logits
            if i < 2:
                probs_2v_sum = probs_2v_sum + probs
            probs_8v_sum = probs_8v_sum + probs
            n_views += 1
    return logits_1v, probs_2v_sum / 2.0, probs_8v_sum / n_views


def get_predictions_1_2_8view_gpu(model, X_data, Y_data, batch_size, image_size=FINAL_IMAGE_SIZE,
                                  use_amp=True, amp_dtype=torch.bfloat16):
    model.eval()

    def _run(bs: int):
        logits_1v_list, probs_2v_list, probs_8v_list = [], [], []
        with torch.inference_mode():
            for start in range(0, X_data.size(0), bs):
                x_32 = X_data[start:start + bs]
                logits_1v, probs_2v, probs_8v = predict_1_2_8view_tta_single(
                    model, x_32, image_size=image_size, use_amp=use_amp, amp_dtype=amp_dtype
                )
                logits_1v_list.append(logits_1v)
                probs_2v_list.append(probs_2v)
                probs_8v_list.append(probs_8v)
        return (
            X_data.cpu(),
            Y_data.cpu(),
            torch.cat(logits_1v_list, dim=0).cpu(),
            torch.cat(probs_2v_list, dim=0).cpu(),
            torch.cat(probs_8v_list, dim=0).cpu(),
        )

    return _run_eval_oom_safe(_run, batch_size, image_size)


def get_predictions_2view_gpu(model, X_data, Y_data, batch_size, image_size=FINAL_IMAGE_SIZE,
                              use_amp=True, amp_dtype=torch.bfloat16):
    model.eval()

    def _run(bs: int):
        probs = []
        with torch.inference_mode():
            for start in range(0, X_data.size(0), bs):
                x_32 = X_data[start:start + bs]
                y_prob = predict_2view_tta_single(model, x_32, image_size=image_size, use_amp=use_amp, amp_dtype=amp_dtype)
                probs.append(y_prob)
        return torch.cat(probs, dim=0).cpu()

    return _run_eval_oom_safe(_run, batch_size, image_size)


def eval_arithmetic_ensemble(probs_list, targets, weights=None):
    if weights is None:
        weights = [1.0] * len(probs_list)
    w = torch.tensor(weights, dtype=torch.float32).view(-1, 1, 1)
    w = w / w.sum()
    avg_probs = (torch.stack(probs_list, dim=0) * w).sum(dim=0)
    nll = F.nll_loss(torch.log(avg_probs.clamp(min=1e-12)), targets).item()
    acc = calculate_accuracy(avg_probs, targets).item()
    return nll, acc, avg_probs


def eval_logprob_ensemble(probs_list, targets, weights=None):
    if weights is None:
        weights = [1.0] * len(probs_list)
    w = torch.tensor(weights, dtype=torch.float32).view(-1, 1, 1)
    w = w / w.sum()
    log_probs = torch.log(torch.stack(probs_list, dim=0).clamp(min=1e-12))
    log_ens = F.log_softmax((log_probs * w).sum(dim=0), dim=-1)
    ens_probs = log_ens.exp()
    nll = F.nll_loss(log_ens, targets).item()
    acc = calculate_accuracy(ens_probs, targets).item()
    return nll, acc, ens_probs


# ==============================================================================
# Headless Plotting Helpers
# ==============================================================================

def normalize_image(image):
    image = image.clone()
    image_min = image.min()
    image_max = image.max()
    image.clamp_(min=image_min, max=image_max)
    image.add_(-image_min).div_(image_max - image_min + 1e-5)
    return image


def save_val_curves_plot(model_specs, val_results, out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for spec in model_specs:
        sname = spec['short_name']
        hist = val_results[sname]['history']
        epochs_x = range(1, len(hist['valid_loss']) + 1)
        axes[0].plot(epochs_x, hist['valid_loss'], marker='o', label=sname)
        axes[1].plot(epochs_x, [a * 100 for a in hist['valid_acc']], marker='o', label=sname)
    axes[0].set_title('Valid NLL (Phase 1)')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('NLL Loss')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    axes[1].set_title('Valid Acc % (Phase 1)')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_confusion_matrix_plot(labels, pred_labels, classes, out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(1, 1, 1)
    cm = confusion_matrix(labels, pred_labels)
    disp = ConfusionMatrixDisplay(cm, display_labels=classes)
    disp.plot(values_format='d', cmap='Blues', ax=ax)
    plt.xticks(rotation=20)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_most_incorrect_plot(incorrect, classes, n_images: int, out_path: str) -> None:
    if not incorrect:
        return
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    rows = int(np.sqrt(n_images))
    cols = int(np.sqrt(n_images))
    fig = plt.figure(figsize=(20, 16))
    for i in range(min(rows * cols, len(incorrect))):
        ax = fig.add_subplot(rows, cols, i + 1)
        image, true_label, probs = incorrect[i]
        image = normalize_image(image.permute(1, 2, 0))
        true_prob = probs[true_label]
        incorrect_prob, incorrect_label = torch.max(probs, dim=0)
        ax.imshow(image.cpu().numpy())
        ax.set_title(f'true: {classes[true_label]} ({true_prob:.3f})\npred: {classes[incorrect_label]} ({incorrect_prob:.3f})')
        ax.axis('off')
    fig.subplots_adjust(hspace=0.4)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ==============================================================================
# Phase 1 & Phase 2 Training Loops
# ==============================================================================

def train_val_model(spec, data, tracker: StatusTracker, ft_epochs: int, cooldown_epochs: int):
    X_train, Y_train = data['X_train'], data['Y_train']
    X_valid, Y_valid = data['X_valid'], data['Y_valid']
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING).to(device)
    clean_criterion = nn.CrossEntropyLoss(label_smoothing=0.01).to(device)
    eval_criterion = nn.CrossEntropyLoss().to(device)

    val_best_path = os.path.join(CKPT_DIR, spec['val_save_name'])
    val_resume_name = spec['val_resume_name']
    val_history_path = os.path.join(CKPT_DIR, spec['val_history_name'])
    total_ep_display = 1 + ft_epochs
    target_norm = _resolve_spec_input_norm(spec)

    if (not FORCE_RETRAIN) and os.path.exists(val_best_path) and os.path.exists(val_history_path):
        with open(val_history_path, 'r', encoding='utf-8') as f:
            saved_meta = json.load(f)
        saved_norm = _normalize_norm_spec(saved_meta.get('input_norm'))
        if saved_norm != target_norm:
            print(
                f"[Phase 1 Retrain] {spec['name']}: input_norm changed ({saved_norm} -> {target_norm}); retraining.",
                flush=True,
            )
        else:
            history = saved_meta['history']
            best_valid_acc = saved_meta['best_valid_acc']
            best_valid_loss = saved_meta.get('best_valid_loss')
            if best_valid_loss is None:
                v_losses = history.get('valid_loss', [])
                best_valid_loss = min(v_losses) if v_losses else float('inf')
            best_epoch = saved_meta['best_epoch']
            best_img_size = saved_meta.get('best_img_size')
            if best_img_size is None:
                best_img_size = TRAIN_IMAGE_SIZE if best_epoch < total_ep_display else 336
            best_img_size = int(best_img_size)
            print(
                f"[Phase 1 Skip] {spec['name']}: 保存済み結果を使用 "
                f"(Best Val. Acc = {best_valid_acc*100:.2f}% @ Epoch {best_epoch}, {best_img_size}px)\n",
                flush=True,
            )
            tracker.update_model(spec['short_name'], {
                'phase1': 'completed',
                'best_val_acc': round(best_valid_acc, 6),
                'best_epoch': best_epoch,
                'best_img_size': best_img_size,
            })
            clear_cuda_memory()
            return {
                'history': history,
                'best_valid_acc': best_valid_acc,
                'best_valid_loss': best_valid_loss,
                'best_epoch': best_epoch,
                'best_img_size': best_img_size,
                'input_norm': saved_norm,
            }

    clear_cuda_memory()
    model = forward_model = val_ema = optimizer = scheduler = scaler = None
    lp_optimizer = lp_scheduler = lp_scaler = None
    try:
        set_seed(spec['seed'])
        model_profile = spec.get('model_profile') or _resolve_model_profile(is_heavy_400m=spec.get('is_heavy_400m', False))

        best_valid_acc = 0.0
        best_valid_loss = float('inf')
        best_epoch = 0
        best_img_size = int(TRAIN_IMAGE_SIZE)
        history = {'train_loss': [], 'train_acc': [], 'valid_loss': [], 'valid_acc': []}
        resume_stage = 'lp'
        start_ft_epoch = 0
        resume_ckpt = None

        resume_path = None if FORCE_RETRAIN else find_resume_checkpoint(val_resume_name)
        if resume_path is not None:
            sz_gb = os.path.getsize(resume_path) / (1024 ** 3)
            print(f"[Phase 1 Resume] Loading {os.path.basename(resume_path)} ({sz_gb:.2f} GB, mmap=True)...", flush=True)
            cand_ckpt = load_checkpoint_safe(resume_path, map_location='cpu', weights_only=False, mmap=True)
            ckpt_norm = _normalize_norm_spec(cand_ckpt.get('input_norm'))
            if ckpt_norm != target_norm:
                print(
                    f"[Phase 1 Resume Ignore] {os.path.basename(resume_path)}: "
                    f"input_norm changed ({ckpt_norm} -> {target_norm}); starting fresh.",
                    flush=True,
                )
                cand_ckpt.clear()
                del cand_ckpt
                gc.collect()
            else:
                resume_ckpt = cand_ckpt

        if resume_ckpt is not None:
            sd = resume_ckpt.pop('model')
            init_img_size = _infer_checkpoint_init_img_size(sd, spec, FINAL_IMAGE_SIZE)
            model = build_configured_model(spec, data, init_img_size=init_img_size, grad_checkpointing=False)
            model.load_state_dict(sd, strict=True)
            del sd
            gc.collect()
            history = resume_ckpt['history']
            best_valid_acc = resume_ckpt['best_valid_acc']
            best_valid_loss = resume_ckpt.get('best_valid_loss', float('inf'))
            best_epoch = resume_ckpt['best_epoch']
            best_img_size = int(resume_ckpt.get('best_img_size', TRAIN_IMAGE_SIZE))
            resume_stage = resume_ckpt.get('stage', 'ft')
            start_ft_epoch = resume_ckpt['ft_epoch'] + 1
            print(
                f"[Phase 1 Resume] {spec['short_name']}: Stage={resume_stage}, "
                f"Epoch {start_ft_epoch+2}/{total_ep_display} から再開します "
                f"(Best Val. Acc: {best_valid_acc*100:.2f}%, init={init_img_size}px)",
                flush=True,
            )
        else:
            model = build_configured_model(spec, data, init_img_size=FINAL_IMAGE_SIZE, grad_checkpointing=False)

        print(
            f"=== Phase 1 (45k/5k) Ready: {spec['name']} "
            f"({count_parameters(model):,} params, lr={spec['lr']:.1e}, ld={spec['layer_decay']}, "
            f"input_norm={target_norm or 'cifar10'}) ===",
            flush=True,
        )

        # Stage A: Epoch 1 (LP-Warmup @ 224px)
        if resume_stage == 'lp':
            tracker.update(phase='phase1_train', current_model=spec['short_name'], current_epoch=1)
            tracker.update_model(spec['short_name'], {'phase1': 'epoch_1_lp'})
            lp_start = time.monotonic()
            if device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(device)
            if hasattr(model, 'set_grad_checkpointing'):
                model.set_grad_checkpointing(False)

            lp_groups = build_lp_param_groups(model, lr=1e-3, weight_decay=WEIGHT_DECAY)
            lp_mb = get_lp_batch_size(TRAIN_IMAGE_SIZE, is_heavy_400m=spec['is_heavy_400m'], model_profile=model_profile)
            lp_optimizer = create_adamw(lp_groups)
            lp_steps = count_total_opt_steps(len(X_train), 1, lp_mb)
            lp_scheduler = create_warmup_cosine_step_scheduler(
                lp_optimizer, total_steps=lp_steps, warmup_steps=max(1, int(lp_steps * 0.1)), min_lr_ratio=0.1
            )
            lp_scaler = torch.amp.GradScaler('cuda', enabled=use_scaler)

            train_loss, train_acc, lp_mb, lp_ga, _ = run_train_epoch_oom_safe(
                model, X_train, Y_train, lp_mb, TRAIN_IMAGE_SIZE, lp_optimizer,
                criterion, lp_scaler, model_profile=f'{model_profile}_lp',
                scheduler=lp_scheduler, ema=None,
                mixup_alpha=0.0, cutmix_alpha=0.0, jitter_prob=0.3, erase_prob=0.0,
                use_amp=use_amp, amp_dtype=amp_dtype, keep_eval_backbone=True,
                initial_grad_ckpt=False,
                desc=f"{spec['short_name']} Ep 1/{total_ep_display} LP ({TRAIN_IMAGE_SIZE}px)"
            )
            valid_loss, valid_acc, logit_std = evaluate_gpu(
                model, X_valid, Y_valid, get_eval_batch_size(TRAIN_IMAGE_SIZE),
                TRAIN_IMAGE_SIZE, eval_criterion, use_amp=use_amp, amp_dtype=amp_dtype
            )

            history['train_loss'].append(train_loss)
            history['train_acc'].append(train_acc)
            history['valid_loss'].append(valid_loss)
            history['valid_acc'].append(valid_acc)

            if (valid_acc > best_valid_acc) or (valid_acc == best_valid_acc and valid_loss < best_valid_loss):
                best_valid_acc = valid_acc
                best_valid_loss = valid_loss
                best_epoch = 1
                best_img_size = int(TRAIN_IMAGE_SIZE)
                save_checkpoint_atomic(pack_state_dict_fp16(model.state_dict()), val_best_path)

            save_resume_checkpoint_safe({
                'stage': 'ft',
                'ft_epoch': -1,
                'model': model.state_dict(),
                'history': history,
                'best_valid_acc': best_valid_acc,
                'best_valid_loss': best_valid_loss,
                'best_epoch': best_epoch,
                'best_img_size': best_img_size,
                'input_norm': target_norm,
            }, val_resume_name)

            lp_mins, lp_secs = epoch_time(lp_start, time.monotonic())
            vram_msg = f' | Peak VRAM: {torch.cuda.max_memory_allocated(device)/(1024**3):.1f} GB' if device.type == 'cuda' else ''
            print(
                f"[{spec['short_name']}] Epoch: 01/{total_ep_display} [{TRAIN_IMAGE_SIZE}px, mb={lp_mb}x{lp_ga}] [LP-Warmup] "
                f"| Time: {lp_mins}m {lp_secs}s (ckpt saved){vram_msg}",
                flush=True,
            )
            print(f'\tTrain Loss: {train_loss:.3f} | Train Acc: {train_acc*100:.2f}%', flush=True)
            print(f'\t Val. NLL : {valid_loss:.4f} |  Val. Acc (Raw): {valid_acc*100:.2f}% | logit_std: {logit_std:.3f}', flush=True)

            del lp_optimizer, lp_scheduler, lp_scaler
            lp_optimizer = lp_scheduler = lp_scaler = None
            clear_cuda_memory()
            start_ft_epoch = 0

        # Stage B: Epochs 2..7
        val_param_groups = build_llrd_param_groups(
            model, base_lr=spec['lr'], weight_decay=WEIGHT_DECAY,
            layer_decay=spec['layer_decay'], head_lr_mult=spec['head_lr_mult']
        )
        val_ema = ModelEMA(model, decay=EMA_DECAY)
        optimizer = create_adamw(val_param_groups)
        base_mb_224 = get_micro_batch_size(TRAIN_IMAGE_SIZE, is_heavy_400m=spec['is_heavy_400m'], model_profile=model_profile)
        total_ft_steps = count_total_opt_steps(len(X_train), ft_epochs, base_mb_224)
        scheduler = create_warmup_cosine_step_scheduler(
            optimizer, total_steps=total_ft_steps, warmup_steps=max(1, int(total_ft_steps * 0.08)), min_lr_ratio=0.01
        )
        scaler = torch.amp.GradScaler('cuda', enabled=use_scaler)

        if resume_ckpt is not None and resume_ckpt.get('ft_epoch', -1) >= 0:
            val_ema.ema.load_state_dict(resume_ckpt.pop('ema'))
            val_ema.num_updates = resume_ckpt.get('ema_num_updates', 0)
            gc.collect()
            opt_state = resume_ckpt.pop('optimizer')
            _load_optimizer_state_low_ram(optimizer, opt_state, device)
            del opt_state
            _sync_optimizer_channels_last(optimizer, model)
            scheduler.load_state_dict(resume_ckpt.pop('scheduler'))
            if use_scaler and resume_ckpt.get('scaler') is not None:
                scaler.load_state_dict(resume_ckpt.pop('scaler'))
        if resume_ckpt is not None:
            resume_ckpt.clear()
            del resume_ckpt
            resume_ckpt = None
            gc.collect()

        if start_ft_epoch < ft_epochs:
            forward_model = _maybe_compile_model(model)
            for ft_ep in range(start_ft_epoch, ft_epochs):
                ep_start = time.monotonic()
                if device.type == 'cuda':
                    torch.cuda.reset_peak_memory_stats(device)

                ep_num = ft_ep + 2
                tracker.update(phase='phase1_train', current_model=spec['short_name'], current_epoch=ep_num)
                tracker.update_model(spec['short_name'], {'phase1': f'epoch_{ep_num}'})

                in_cooldown = (ft_ep >= ft_epochs - cooldown_epochs)
                ep_img_size = FINAL_IMAGE_SIZE if (ft_ep == ft_epochs - 1) else TRAIN_IMAGE_SIZE
                ep_gc = should_use_grad_ckpt(ep_img_size, is_heavy_400m=spec['is_heavy_400m'], model_profile=model_profile)
                if hasattr(model, 'set_grad_checkpointing'):
                    model.set_grad_checkpointing(ep_gc)
                ep_mb = get_micro_batch_size(ep_img_size, is_heavy_400m=spec['is_heavy_400m'], model_profile=model_profile)

                train_loss, train_acc, actual_mb, actual_ga, actual_gc = run_train_epoch_oom_safe(
                    model, X_train, Y_train, ep_mb, ep_img_size, optimizer,
                    clean_criterion if in_cooldown else criterion, scaler,
                    model_profile=model_profile,
                    scheduler=scheduler, ema=val_ema,
                    mixup_alpha=0.0 if in_cooldown else MIXUP_ALPHA,
                    cutmix_alpha=0.0 if in_cooldown else CUTMIX_ALPHA,
                    jitter_prob=0.0 if in_cooldown else 0.5,
                    erase_prob=0.0 if in_cooldown else 0.25,
                    use_amp=use_amp, amp_dtype=amp_dtype, keep_eval_backbone=False,
                    initial_grad_ckpt=ep_gc,
                    desc=f"{spec['short_name']} Ep {ep_num}/{total_ep_display} ({ep_img_size}px)",
                    forward_fn=forward_model,
                )
                valid_loss, valid_acc, logit_std = evaluate_gpu(
                    val_ema.ema, X_valid, Y_valid, get_eval_batch_size(ep_img_size),
                    ep_img_size, eval_criterion, use_amp=use_amp, amp_dtype=amp_dtype
                )

                history['train_loss'].append(train_loss)
                history['train_acc'].append(train_acc)
                history['valid_loss'].append(valid_loss)
                history['valid_acc'].append(valid_acc)

                if (valid_acc > best_valid_acc) or (valid_acc == best_valid_acc and valid_loss < best_valid_loss):
                    best_valid_acc = valid_acc
                    best_valid_loss = valid_loss
                    best_epoch = ep_num
                    best_img_size = int(ep_img_size)
                    save_checkpoint_atomic(pack_state_dict_fp16(val_ema.ema.state_dict()), val_best_path)

                if ft_ep < ft_epochs - 1:
                    save_resume_checkpoint_safe({
                        'stage': 'ft',
                        'ft_epoch': ft_ep,
                        'model': model.state_dict(),
                        'ema': val_ema.ema.state_dict(),
                        'ema_num_updates': val_ema.num_updates,
                        'optimizer': optimizer.state_dict(),
                        'scheduler': scheduler.state_dict(),
                        'scaler': scaler.state_dict() if use_scaler else None,
                        'history': history,
                        'best_valid_acc': best_valid_acc,
                        'best_valid_loss': best_valid_loss,
                        'best_epoch': best_epoch,
                        'best_img_size': best_img_size,
                        'input_norm': target_norm,
                    }, val_resume_name)
                    ckpt_note = 'ckpt saved'
                else:
                    ckpt_note = 'final ep'
                gc.collect()

                ep_mins, ep_secs = epoch_time(ep_start, time.monotonic())
                tag = f' [Cooldown{" HiRes" if ep_img_size >= 336 else ""}]' if in_cooldown else ''
                vram_msg = f' | Peak VRAM: {torch.cuda.max_memory_allocated(device)/(1024**3):.1f} GB' if device.type == 'cuda' else ''
                print(
                    f"[{spec['short_name']}] Epoch: {ep_num:02}/{total_ep_display} [{ep_img_size}px, mb={actual_mb}x{actual_ga}, gc={actual_gc}]{tag} "
                    f"| Time: {ep_mins}m {ep_secs}s ({ckpt_note}){vram_msg}",
                    flush=True,
                )
                print(f'\tTrain Loss: {train_loss:.3f} | Train Acc: {train_acc*100:.2f}%', flush=True)
                print(f'\t Val. NLL : {valid_loss:.4f} |  Val. Acc (EMA): {valid_acc*100:.2f}% | logit_std: {logit_std:.3f}', flush=True)

        save_json_atomic({
            'history': history,
            'best_valid_acc': best_valid_acc,
            'best_valid_loss': best_valid_loss,
            'best_epoch': best_epoch,
            'best_img_size': best_img_size,
            'input_norm': target_norm,
        }, val_history_path)
        remove_resume_checkpoint(val_resume_name)

        if ARGS.gcs_bucket:
            sync_file_to_gcs(val_history_path, ARGS.gcs_bucket)
            if ARGS.gcs_sync_weights:
                sync_file_to_gcs(val_best_path, ARGS.gcs_bucket)

        tracker.update_model(spec['short_name'], {
            'phase1': 'completed',
            'best_val_acc': round(best_valid_acc, 6),
            'best_val_loss': round(best_valid_loss, 6),
            'best_epoch': best_epoch,
            'best_img_size': best_img_size,
        }, sync_gcs=True)

        print(
            f"\n[{spec['short_name']}] Best Val. Acc: {best_valid_acc*100:.2f}% "
            f"(Val NLL: {best_valid_loss:.4f} at Epoch {best_epoch}, {best_img_size}px)\n",
            flush=True,
        )
        return {
            'history': history,
            'best_valid_acc': best_valid_acc,
            'best_valid_loss': best_valid_loss,
            'best_epoch': best_epoch,
            'best_img_size': best_img_size,
            'input_norm': target_norm,
        }
    finally:
        del forward_model, model, val_ema, optimizer, scheduler, scaler, lp_optimizer, lp_scheduler, lp_scaler
        clear_cuda_memory()


def train_full_dataset(spec, data, tracker: StatusTracker, ft_epochs: int, cooldown_epochs: int):
    X_full, Y_full = data['X_full'], data['Y_full']
    save_path = os.path.join(CKPT_DIR, spec['save_name'])
    full_meta_path = os.path.join(CKPT_DIR, f"{spec['key']}_full_meta.json")
    resume_name = spec['resume_name']
    model_name = spec['name']
    target_norm = _resolve_spec_input_norm(spec)

    if (not FORCE_RETRAIN) and os.path.exists(save_path):
        meta_norm = None
        if os.path.exists(full_meta_path):
            try:
                with open(full_meta_path, 'r', encoding='utf-8') as f:
                    meta_norm = _normalize_norm_spec(json.load(f).get('input_norm'))
            except Exception:
                meta_norm = None
        if meta_norm != target_norm:
            print(
                f'[Phase 2 Retrain] {model_name}: input_norm changed ({meta_norm} -> {target_norm}); retraining.',
                flush=True,
            )
        else:
            print(f'[Phase 2 Skip] {model_name}: 保存済み重み ({save_path}) が見つかったためスキップします。\n', flush=True)
            tracker.update_model(spec['short_name'], {'phase2': 'completed'})
            clear_cuda_memory()
            return

    total_ep_display = 1 + ft_epochs
    clear_cuda_memory()

    model = forward_model = ema = optimizer = scheduler = scaler = None
    lp_optimizer = lp_scheduler = lp_scaler = None
    try:
        set_seed(spec['seed'])
        model_profile = spec.get('model_profile') or _resolve_model_profile(is_heavy_400m=spec.get('is_heavy_400m', False))

        criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING).to(device)
        clean_criterion = nn.CrossEntropyLoss(label_smoothing=0.01).to(device)

        resume_stage = 'lp'
        start_ft_epoch = 0
        resume_ckpt = None

        resume_path = None if FORCE_RETRAIN else find_resume_checkpoint(resume_name)
        if resume_path is not None:
            sz_gb = os.path.getsize(resume_path) / (1024 ** 3)
            print(f"[Phase 2 Resume] Loading {os.path.basename(resume_path)} ({sz_gb:.2f} GB, mmap=True)...", flush=True)
            cand_ckpt = load_checkpoint_safe(resume_path, map_location='cpu', weights_only=False, mmap=True)
            ckpt_norm = _normalize_norm_spec(cand_ckpt.get('input_norm'))
            if ckpt_norm != target_norm:
                print(
                    f"[Phase 2 Resume Ignore] {os.path.basename(resume_path)}: "
                    f"input_norm changed ({ckpt_norm} -> {target_norm}); starting fresh.",
                    flush=True,
                )
                cand_ckpt.clear()
                del cand_ckpt
                gc.collect()
            else:
                resume_ckpt = cand_ckpt

        if resume_ckpt is not None:
            sd = resume_ckpt.pop('model')
            init_img_size = _infer_checkpoint_init_img_size(sd, spec, FINAL_IMAGE_SIZE)
            model = build_configured_model(spec, data, init_img_size=init_img_size, grad_checkpointing=False)
            model.load_state_dict(sd, strict=True)
            del sd
            gc.collect()
            resume_stage = resume_ckpt.get('stage', 'ft')
            start_ft_epoch = resume_ckpt['ft_epoch'] + 1
            print(
                f"[Phase 2 Resume] {spec['short_name']}: Stage={resume_stage}, "
                f"Epoch {start_ft_epoch+2}/{total_ep_display} から再開します (init={init_img_size}px)",
                flush=True,
            )
        else:
            model = build_configured_model(spec, data, init_img_size=FINAL_IMAGE_SIZE, grad_checkpointing=False)

        print(
            f"=== Phase 2 Full Fine-tuning Ready: {model_name} "
            f"({count_parameters(model):,} params, lr={spec['lr']:.1e}, ld={spec['layer_decay']}, "
            f"input_norm={target_norm or 'cifar10'}) ===",
            flush=True,
        )

        # Stage A: Epoch 1 (LP-Warmup @ 224px)
        if resume_stage == 'lp':
            tracker.update(phase='phase2_train', current_model=spec['short_name'], current_epoch=1)
            tracker.update_model(spec['short_name'], {'phase2': 'epoch_1_lp'})
            lp_start = time.monotonic()
            if device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(device)
            if hasattr(model, 'set_grad_checkpointing'):
                model.set_grad_checkpointing(False)

            lp_groups = build_lp_param_groups(model, lr=1e-3, weight_decay=WEIGHT_DECAY)
            lp_mb = get_lp_batch_size(TRAIN_IMAGE_SIZE, is_heavy_400m=spec['is_heavy_400m'], model_profile=model_profile)
            lp_optimizer = create_adamw(lp_groups)
            lp_steps = count_total_opt_steps(len(X_full), 1, lp_mb)
            lp_scheduler = create_warmup_cosine_step_scheduler(
                lp_optimizer, total_steps=lp_steps, warmup_steps=max(1, int(lp_steps * 0.1)), min_lr_ratio=0.1
            )
            lp_scaler = torch.amp.GradScaler('cuda', enabled=use_scaler)

            train_loss, train_acc, lp_mb, lp_ga, _ = run_train_epoch_oom_safe(
                model, X_full, Y_full, lp_mb, TRAIN_IMAGE_SIZE, lp_optimizer,
                criterion, lp_scaler, model_profile=f'{model_profile}_lp',
                scheduler=lp_scheduler, ema=None,
                mixup_alpha=0.0, cutmix_alpha=0.0, jitter_prob=0.3, erase_prob=0.0,
                use_amp=use_amp, amp_dtype=amp_dtype, keep_eval_backbone=True,
                initial_grad_ckpt=False,
                desc=f"{spec['short_name']}-50k Ep 1/{total_ep_display} LP ({TRAIN_IMAGE_SIZE}px)"
            )

            save_resume_checkpoint_safe({
                'stage': 'ft',
                'ft_epoch': -1,
                'model': model.state_dict(),
                'input_norm': target_norm,
            }, resume_name)

            lp_mins, lp_secs = epoch_time(lp_start, time.monotonic())
            vram_msg = f' | Peak VRAM: {torch.cuda.max_memory_allocated(device)/(1024**3):.1f} GB' if device.type == 'cuda' else ''
            print(
                f"[{spec['short_name']}-50k] Epoch 01/{total_ep_display} [{TRAIN_IMAGE_SIZE}px, mb={lp_mb}x{lp_ga}] [LP-Warmup] "
                f"({lp_mins}m {lp_secs}s, ckpt saved) | Train Loss: {train_loss:.3f} | Train Acc: {train_acc*100:.2f}%{vram_msg}",
                flush=True,
            )

            del lp_optimizer, lp_scheduler, lp_scaler
            lp_optimizer = lp_scheduler = lp_scaler = None
            clear_cuda_memory()
            start_ft_epoch = 0

        # Stage B: Epochs 2..7
        param_groups = build_llrd_param_groups(
            model, base_lr=spec['lr'], weight_decay=WEIGHT_DECAY,
            layer_decay=spec['layer_decay'], head_lr_mult=spec['head_lr_mult']
        )
        ema = ModelEMA(model, decay=EMA_DECAY)
        optimizer = create_adamw(param_groups)
        base_mb_224 = get_micro_batch_size(TRAIN_IMAGE_SIZE, is_heavy_400m=spec['is_heavy_400m'], model_profile=model_profile)
        total_ft_steps = count_total_opt_steps(len(X_full), ft_epochs, base_mb_224)
        scheduler = create_warmup_cosine_step_scheduler(
            optimizer, total_steps=total_ft_steps, warmup_steps=max(1, int(total_ft_steps * 0.08)), min_lr_ratio=0.01
        )
        scaler = torch.amp.GradScaler('cuda', enabled=use_scaler)

        if resume_ckpt is not None and resume_ckpt.get('ft_epoch', -1) >= 0:
            ema.ema.load_state_dict(resume_ckpt.pop('ema'))
            ema.num_updates = resume_ckpt.get('ema_num_updates', 0)
            gc.collect()
            opt_state = resume_ckpt.pop('optimizer')
            _load_optimizer_state_low_ram(optimizer, opt_state, device)
            del opt_state
            _sync_optimizer_channels_last(optimizer, model)
            scheduler.load_state_dict(resume_ckpt.pop('scheduler'))
            if use_scaler and resume_ckpt.get('scaler') is not None:
                scaler.load_state_dict(resume_ckpt.pop('scaler'))
        if resume_ckpt is not None:
            resume_ckpt.clear()
            del resume_ckpt
            resume_ckpt = None
            gc.collect()

        if start_ft_epoch < ft_epochs:
            forward_model = _maybe_compile_model(model)
            for ft_ep in range(start_ft_epoch, ft_epochs):
                ep_start = time.monotonic()
                if device.type == 'cuda':
                    torch.cuda.reset_peak_memory_stats(device)

                ep_num = ft_ep + 2
                tracker.update(phase='phase2_train', current_model=spec['short_name'], current_epoch=ep_num)
                tracker.update_model(spec['short_name'], {'phase2': f'epoch_{ep_num}'})

                in_cooldown = (ft_ep >= ft_epochs - cooldown_epochs)
                ep_img_size = FINAL_IMAGE_SIZE if (ft_ep == ft_epochs - 1) else TRAIN_IMAGE_SIZE
                ep_gc = should_use_grad_ckpt(ep_img_size, is_heavy_400m=spec['is_heavy_400m'], model_profile=model_profile)
                if hasattr(model, 'set_grad_checkpointing'):
                    model.set_grad_checkpointing(ep_gc)
                ep_mb = get_micro_batch_size(ep_img_size, is_heavy_400m=spec['is_heavy_400m'], model_profile=model_profile)

                train_loss, train_acc, actual_mb, actual_ga, actual_gc = run_train_epoch_oom_safe(
                    model, X_full, Y_full, ep_mb, ep_img_size, optimizer,
                    clean_criterion if in_cooldown else criterion, scaler,
                    model_profile=model_profile,
                    scheduler=scheduler, ema=ema,
                    mixup_alpha=0.0 if in_cooldown else MIXUP_ALPHA,
                    cutmix_alpha=0.0 if in_cooldown else CUTMIX_ALPHA,
                    jitter_prob=0.0 if in_cooldown else 0.5,
                    erase_prob=0.0 if in_cooldown else 0.25,
                    use_amp=use_amp, amp_dtype=amp_dtype, keep_eval_backbone=False,
                    initial_grad_ckpt=ep_gc,
                    desc=f"{spec['short_name']}-50k Ep {ep_num}/{total_ep_display} ({ep_img_size}px)",
                    forward_fn=forward_model,
                )

                if ft_ep < ft_epochs - 1:
                    save_resume_checkpoint_safe({
                        'stage': 'ft',
                        'ft_epoch': ft_ep,
                        'model': model.state_dict(),
                        'ema': ema.ema.state_dict(),
                        'ema_num_updates': ema.num_updates,
                        'optimizer': optimizer.state_dict(),
                        'scheduler': scheduler.state_dict(),
                        'scaler': scaler.state_dict() if use_scaler else None,
                        'input_norm': target_norm,
                    }, resume_name)
                    ckpt_note = 'ckpt saved'
                else:
                    ckpt_note = 'final ep'
                gc.collect()

                ep_mins, ep_secs = epoch_time(ep_start, time.monotonic())
                tag = f' [Cooldown{" HiRes" if ep_img_size >= 336 else ""}]' if in_cooldown else ''
                vram_msg = f' | Peak VRAM: {torch.cuda.max_memory_allocated(device)/(1024**3):.1f} GB' if device.type == 'cuda' else ''
                print(
                    f"[{spec['short_name']}-50k] Epoch {ep_num:02}/{total_ep_display} [{ep_img_size}px, mb={actual_mb}x{actual_ga}, gc={actual_gc}]{tag} "
                    f"({ep_mins}m {ep_secs}s, {ckpt_note}) | Train Loss: {train_loss:.3f} | Train Acc: {train_acc*100:.2f}%{vram_msg}",
                    flush=True,
                )

        save_checkpoint_atomic(pack_state_dict_fp16(ema.ema.state_dict()), save_path)
        save_json_atomic({
            'input_norm': target_norm,
            'train_image_size': TRAIN_IMAGE_SIZE,
            'final_image_size': FINAL_IMAGE_SIZE,
        }, full_meta_path)
        remove_resume_checkpoint(resume_name)
        if ARGS.gcs_bucket and ARGS.gcs_sync_weights:
            sync_file_to_gcs(save_path, ARGS.gcs_bucket)
        tracker.update_model(spec['short_name'], {'phase2': 'completed'}, sync_gcs=True)
        print(f'Saved {model_name} compact EMA weights to {save_path}\n', flush=True)
    finally:
        del forward_model, model, ema, optimizer, scheduler, scaler, lp_optimizer, lp_scheduler, lp_scaler
        clear_cuda_memory()


# ==============================================================================
# Main Pipeline
# ==============================================================================

def _is_eval_cache_valid(cached, eval_img_size: int, target_norm, weight_mtime: float | None) -> bool:
    if not isinstance(cached, dict):
        return False
    if 'tta2_probs' not in cached or 'tta_probs' not in cached:
        return False
    if cached.get('eval_image_size') != int(eval_img_size):
        return False
    if _normalize_norm_spec(cached.get('input_norm')) != _normalize_norm_spec(target_norm):
        return False
    if weight_mtime is not None and cached.get('weight_mtime') != weight_mtime:
        return False
    return True


def main() -> None:
    set_seed(SEED)
    model_specs = select_model_specs(ARGS.models)
    ensemble_weights = [1.0] * len(model_specs)

    print(f"PyTorch: {torch.__version__} | timm: {timm.__version__} | HF_HOME: {os.environ.get('HF_HOME', 'default')}", flush=True)
    print(
        f'GPU: {gpu_name} (VRAM: {vram_gb:.1f} GB) | AMP: {use_amp} ({amp_dtype}) | WSL2: {_is_wsl2()} | '
        f"AllocConf: {os.environ.get('PYTORCH_CUDA_ALLOC_CONF', '')} | "
        f"GradCkpt(224/336-ViT/336-CNN): {should_use_grad_ckpt(224, model_profile='vit_300m')}/"
        f"{should_use_grad_ckpt(336, model_profile='vit_300m')}/"
        f"{should_use_grad_ckpt(336, model_profile='cnn')}",
        flush=True,
    )
    print(
        f'Progressive: {TRAIN_IMAGE_SIZE}px -> {FINAL_IMAGE_SIZE}px | Effective Batch: {EFFECTIVE_BATCH_SIZE} | '
        f"mb@{TRAIN_IMAGE_SIZE}(CNN/DINO/EVA+SigLIP)="
        f"{get_micro_batch_size(TRAIN_IMAGE_SIZE, model_profile='cnn')}/"
        f"{get_micro_batch_size(TRAIN_IMAGE_SIZE, model_profile='vit_300m')}/"
        f"{get_micro_batch_size(TRAIN_IMAGE_SIZE, model_profile='vit_400m')} | "
        f"LP_mb(300M/400M)={get_lp_batch_size(TRAIN_IMAGE_SIZE, model_profile='vit_300m')}/"
        f"{get_lp_batch_size(TRAIN_IMAGE_SIZE, model_profile='vit_400m')} | "
        f'EVAL_BATCH@{TRAIN_IMAGE_SIZE}/{FINAL_IMAGE_SIZE}: '
        f'{get_eval_batch_size(TRAIN_IMAGE_SIZE)}/{get_eval_batch_size(FINAL_IMAGE_SIZE)}',
        flush=True,
    )
    print(
        f'Norm Mode: use_pretrained_norm={ARGS.use_pretrained_norm} (siglip2=0.5/0.5) | '
        f'Compile: {ARGS.compile} ({ARGS.compile_mode})',
        flush=True,
    )
    try:
        ckpt_free_gb = shutil.disk_usage(CKPT_DIR).free / (1024 ** 3)
        ckpt_free_msg = f' (Free: {ckpt_free_gb:.1f} GB)'
    except OSError:
        ckpt_free_msg = ''
    print(
        f'Checkpoint Dir: {CKPT_DIR} [{CKPT_STORAGE_LABEL}]{ckpt_free_msg} | '
        f'Models: {[s["key"] for s in model_specs]} | Phase2: {RUN_PHASE2_FULL_TRAIN} | FORCE_RETRAIN: {FORCE_RETRAIN}',
        flush=True,
    )
    if ARGS.gcs_bucket:
        print(f'GCS Sync Target: {ARGS.gcs_bucket} (sync_weights={ARGS.gcs_sync_weights})', flush=True)

    if ARGS.dry_run:
        print('[Dry-Run] Configuration verified successfully. Exiting without training.', flush=True)
        return

    tracker = StatusTracker(STATUS_FILE, gcs_bucket=ARGS.gcs_bucket)
    try:
        tracker.update(state='running', phase='load_data')
        data = load_cifar10_tensors()
        print(
            f"Train: {len(data['X_train'])} | Valid: {len(data['X_valid'])} | "
            f"Full: {len(data['X_full'])} | Test: {len(data['X_test'])}",
            flush=True,
        )

        # ---- Phase 1: Train 45k/5k ----
        val_results = {}
        for spec in model_specs:
            val_results[spec['short_name']] = train_val_model(
                spec, data, tracker, ft_epochs=ARGS.ft_epochs, cooldown_epochs=ARGS.cooldown_epochs
            )

        if not ARGS.no_plots:
            val_curves_png = os.path.join(PLOTS_DIR, 'phase1_val_curves.png')
            save_val_curves_plot(model_specs, val_results, val_curves_png)
            if ARGS.gcs_bucket:
                sync_file_to_gcs(val_curves_png, ARGS.gcs_bucket, 'plots/phase1_val_curves.png')

        # ---- Phase 1: Validation Ensemble Evaluation (5,000 images @ best_img_size) ----
        tracker.update(phase='phase1_eval', current_model=None, current_epoch=0)
        clear_cuda_memory()
        all_val_tta2_probs = []
        all_val_tta8_probs = []
        Y_valid_cpu = data['Y_valid'].cpu()
        n_valid = len(Y_valid_cpu)

        for spec in model_specs:
            tracker.update(current_model=spec['short_name'])
            target_norm = _resolve_spec_input_norm(spec)
            eval_img_size = int(val_results[spec['short_name']].get('best_img_size', FINAL_IMAGE_SIZE))
            weight_path = os.path.join(CKPT_DIR, spec['val_save_name'])
            weight_mtime = round(os.path.getmtime(weight_path), 2) if os.path.exists(weight_path) else None
            val_eval_cache_path = os.path.join(CKPT_DIR, spec['val_eval_cache'])
            cached = None
            if (not FORCE_RETRAIN) and os.path.exists(val_eval_cache_path):
                cached = load_checkpoint_safe(val_eval_cache_path, map_location='cpu', weights_only=False)

            if _is_eval_cache_valid(cached, eval_img_size, target_norm, weight_mtime):
                single_loss = cached['single_loss']
                single_acc = cached['single_acc']
                logit_std = cached.get('logit_std', float('nan'))
                tta2_probs = cached['tta2_probs']
                tta8_probs = cached['tta_probs']
                print(f"[{spec['name']}] (Val キャッシュから読み込み @ {eval_img_size}px)", flush=True)
            else:
                clear_cuda_memory()
                model = None
                try:
                    sd = load_checkpoint_safe(weight_path, map_location='cpu', weights_only=True)
                    init_img_size = _infer_checkpoint_init_img_size(sd, spec, eval_img_size)
                    model = build_configured_model(spec, data, init_img_size=init_img_size, grad_checkpointing=False)
                    model.load_state_dict(sd, strict=True)
                    del sd
                    model.eval()

                    val_eval_bs = get_eval_batch_size(eval_img_size)
                    _, _, logits_1v, tta2_probs, tta8_probs = get_predictions_1_2_8view_gpu(
                        model, data['X_valid'], data['Y_valid'], val_eval_bs, image_size=eval_img_size,
                        use_amp=use_amp, amp_dtype=amp_dtype
                    )
                    single_loss = F.cross_entropy(logits_1v, Y_valid_cpu).item()
                    single_acc = calculate_accuracy(logits_1v, Y_valid_cpu).item()
                    logit_std = logits_1v.std().item()

                    save_checkpoint_atomic({
                        'single_loss': float(single_loss),
                        'single_acc': float(single_acc),
                        'logit_std': float(logit_std),
                        'eval_image_size': eval_img_size,
                        'input_norm': target_norm,
                        'weight_mtime': weight_mtime,
                        'tta2_probs': tta2_probs,
                        'tta_probs': tta8_probs,
                    }, val_eval_cache_path)
                    print(f"[{spec['name']}] (@ {eval_img_size}px)", flush=True)
                finally:
                    del model
                    clear_cuda_memory()

            tta2_acc = calculate_accuracy(tta2_probs, Y_valid_cpu).item()
            tta2_nll = F.nll_loss(torch.log(tta2_probs.clamp(min=1e-12)), Y_valid_cpu).item()
            tta8_acc = calculate_accuracy(tta8_probs, Y_valid_cpu).item()
            tta8_nll = F.nll_loss(torch.log(tta8_probs.clamp(min=1e-12)), Y_valid_cpu).item()

            all_val_tta2_probs.append(tta2_probs)
            all_val_tta8_probs.append(tta8_probs)

            err_1v = int(round((1.0 - single_acc) * n_valid))
            err_2v = int(round((1.0 - tta2_acc) * n_valid))
            err_8v = int(round((1.0 - tta8_acc) * n_valid))
            print(f"  Single-View Val NLL : {single_loss:.4f} | Val Acc: {single_acc*100:.2f}% ({n_valid-err_1v}/{n_valid}, 誤分類 {err_1v} 枚) | logit_std: {logit_std:.3f}", flush=True)
            print(f"  2-View TTA  Val NLL : {tta2_nll:.4f} | Val Acc: {tta2_acc*100:.2f}% ({n_valid-err_2v}/{n_valid}, 誤分類 {err_2v} 枚)", flush=True)
            print(f"  8-View TTA  Val NLL : {tta8_nll:.4f} | Val Acc: {tta8_acc*100:.2f}% ({n_valid-err_8v}/{n_valid}, 誤分類 {err_8v} 枚)", flush=True)

        val_ensemble_summary = {}
        best_val_key = None
        best_val_score = (-1.0, float('-inf'))
        best_val_probs = None

        for tta_label, probs_list in [('2-View HFlip TTA', all_val_tta2_probs), ('8-View Multi-Scale TTA', all_val_tta8_probs)]:
            arith_nll, arith_acc, arith_probs = eval_arithmetic_ensemble(probs_list, Y_valid_cpu, ensemble_weights)
            poe_nll, poe_acc, poe_probs = eval_logprob_ensemble(probs_list, Y_valid_cpu, ensemble_weights)

            arith_correct = int((arith_probs.argmax(dim=1) == Y_valid_cpu).sum().item())
            poe_correct = int((poe_probs.argmax(dim=1) == Y_valid_cpu).sum().item())
            arith_errs = n_valid - arith_correct
            poe_errs = n_valid - poe_correct

            k_arith = f'{tta_label} | 確率平均'
            k_poe = f'{tta_label} | 対数確率融合'
            val_ensemble_summary[k_arith] = {
                'nll': arith_nll, 'acc': arith_acc, 'correct': arith_correct, 'errors': arith_errs, 'total': n_valid
            }
            val_ensemble_summary[k_poe] = {
                'nll': poe_nll, 'acc': poe_acc, 'correct': poe_correct, 'errors': poe_errs, 'total': n_valid
            }

            for k, nll_v, acc_v, p_v in [(k_arith, arith_nll, arith_acc, arith_probs), (k_poe, poe_nll, poe_acc, poe_probs)]:
                score = (acc_v, -nll_v)
                if score > best_val_score:
                    best_val_score = score
                    best_val_key = k
                    best_val_probs = p_v

            print(f'=== {len(probs_list)}-Model Validation Ensemble [{tta_label}] ===', flush=True)
            print(f'  確率平均 (Arithmetic Mean) | Val NLL: {arith_nll:.4f} | Val Acc: {arith_acc*100:.2f}% ({arith_correct}/{n_valid}, 誤分類 {arith_errs} 枚)', flush=True)
            print(f'  対数確率融合 (Log-Prob PoE)| Val NLL: {poe_nll:.4f} | Val Acc: {poe_acc*100:.2f}% ({poe_correct}/{n_valid}, 誤分類 {poe_errs} 枚)', flush=True)

        val_preds = torch.argmax(best_val_probs, dim=1)
        per_class_errs = {
            cls_name: int(((Y_valid_cpu == cls_idx) & (val_preds != Y_valid_cpu)).sum().item())
            for cls_idx, cls_name in enumerate(data['classes'])
        }
        print(f'\n[誤差分析対象] {best_val_key} (Val Acc: {val_ensemble_summary[best_val_key]["acc"]*100:.2f}%, 誤分類 {val_ensemble_summary[best_val_key]["errors"]} 枚)', flush=True)
        print('Per-class validation errors (out of 5,000):', json.dumps(per_class_errs, ensure_ascii=False), flush=True)

        if not ARGS.no_plots:
            cm_png = os.path.join(PLOTS_DIR, 'val_confusion_matrix.png')
            save_confusion_matrix_plot(Y_valid_cpu, val_preds, data['classes'], cm_png)
            val_images = data['X_valid'].cpu()
            corrects = torch.eq(Y_valid_cpu, val_preds)
            incorrect_examples = [
                (img, lbl, prob)
                for img, lbl, prob, ok in zip(val_images, Y_valid_cpu, best_val_probs, corrects)
                if not ok
            ]
            incorrect_examples.sort(reverse=True, key=lambda x: torch.max(x[2], dim=0).values)
            inc_png = os.path.join(PLOTS_DIR, 'val_most_incorrect.png')
            save_most_incorrect_plot(incorrect_examples, data['classes'], 25, inc_png)
            if ARGS.gcs_bucket:
                sync_file_to_gcs(cm_png, ARGS.gcs_bucket, 'plots/val_confusion_matrix.png')
                if os.path.isfile(inc_png):
                    sync_file_to_gcs(inc_png, ARGS.gcs_bucket, 'plots/val_most_incorrect.png')

        del all_val_tta2_probs, all_val_tta8_probs, best_val_probs
        clear_cuda_memory()

        # ---- Phase 2: Full 50k Retrain ----
        if RUN_PHASE2_FULL_TRAIN:
            for spec in model_specs:
                train_full_dataset(
                    spec, data, tracker, ft_epochs=ARGS.ft_epochs, cooldown_epochs=ARGS.cooldown_epochs
                )
        else:
            print('[Phase 2 Skip] --phase1-only が指定されているため、Phase 1（45,000枚学習）モデルをそのままテスト評価に使用します。', flush=True)

        # ---- Final Test Evaluation (10,000 images @ target resolution) ----
        tracker.update(phase='test_eval', current_model=None, current_epoch=0)
        all_model_tta2_probs = []
        all_model_tta8_probs = []
        Y_test_cpu = data['Y_test_cpu']
        n_test = len(Y_test_cpu)
        eval_source_label = 'Phase 2 全量50k学習モデル' if RUN_PHASE2_FULL_TRAIN else 'Phase 1 (45k)学習モデル'
        test_sizes = [
            int(FINAL_IMAGE_SIZE if RUN_PHASE2_FULL_TRAIN else val_results[s['short_name']].get('best_img_size', FINAL_IMAGE_SIZE))
            for s in model_specs
        ]
        res_summary_tag = f'{test_sizes[0]}px' if len(set(test_sizes)) == 1 else 'per-model best px'
        print(f'=== 最終テスト評価対象: {eval_source_label} (Test {n_test:,} 枚 @ {res_summary_tag}) ===', flush=True)

        single_model_test_metrics = {}
        eval_image_sizes = {}
        input_norms = {}
        for spec in model_specs:
            tracker.update(current_model=spec['short_name'])
            target_norm = _resolve_spec_input_norm(spec)
            eval_img_size = int(
                FINAL_IMAGE_SIZE if RUN_PHASE2_FULL_TRAIN else val_results[spec['short_name']].get('best_img_size', FINAL_IMAGE_SIZE)
            )
            eval_image_sizes[spec['short_name']] = eval_img_size
            input_norms[spec['short_name']] = target_norm

            weight_name = spec['save_name'] if RUN_PHASE2_FULL_TRAIN else spec['val_save_name']
            weight_path = os.path.join(CKPT_DIR, weight_name)
            weight_mtime = round(os.path.getmtime(weight_path), 2) if os.path.exists(weight_path) else None
            cache_name = spec['eval_cache'] if RUN_PHASE2_FULL_TRAIN else f"valmodel_{spec['eval_cache']}"
            eval_cache_path = os.path.join(CKPT_DIR, cache_name)
            cached = None
            if (not FORCE_RETRAIN) and os.path.exists(eval_cache_path):
                cached = load_checkpoint_safe(eval_cache_path, map_location='cpu', weights_only=False)

            if _is_eval_cache_valid(cached, eval_img_size, target_norm, weight_mtime):
                single_loss = cached['single_loss']
                single_acc = cached['single_acc']
                logit_std = cached.get('logit_std', float('nan'))
                tta2_probs = cached['tta2_probs']
                tta8_probs = cached['tta_probs']
                print(f"[{spec['name']}] (キャッシュから読み込み @ {eval_img_size}px)", flush=True)
            else:
                clear_cuda_memory()
                model = None
                try:
                    sd = load_checkpoint_safe(weight_path, map_location='cpu', weights_only=True)
                    init_img_size = _infer_checkpoint_init_img_size(sd, spec, eval_img_size)
                    model = build_configured_model(spec, data, init_img_size=init_img_size, grad_checkpointing=False)
                    model.load_state_dict(sd, strict=True)
                    del sd
                    model.eval()

                    eval_bs_test = get_eval_batch_size(eval_img_size)
                    _, _, logits_1v, tta2_probs, tta8_probs = get_predictions_1_2_8view_gpu(
                        model, data['X_test'], data['Y_test'], eval_bs_test, image_size=eval_img_size,
                        use_amp=use_amp, amp_dtype=amp_dtype
                    )
                    single_loss = F.cross_entropy(logits_1v, Y_test_cpu).item()
                    single_acc = calculate_accuracy(logits_1v, Y_test_cpu).item()
                    logit_std = logits_1v.std().item()

                    save_checkpoint_atomic({
                        'single_loss': float(single_loss),
                        'single_acc': float(single_acc),
                        'logit_std': float(logit_std),
                        'eval_image_size': eval_img_size,
                        'input_norm': target_norm,
                        'weight_mtime': weight_mtime,
                        'tta2_probs': tta2_probs,
                        'tta_probs': tta8_probs,
                    }, eval_cache_path)
                    print(f"[{spec['name']}] (@ {eval_img_size}px)", flush=True)
                finally:
                    del model
                    clear_cuda_memory()

            tta2_acc = calculate_accuracy(tta2_probs, Y_test_cpu).item()
            tta2_nll = F.nll_loss(torch.log(tta2_probs.clamp(min=1e-12)), Y_test_cpu).item()
            tta8_acc = calculate_accuracy(tta8_probs, Y_test_cpu).item()
            tta8_nll = F.nll_loss(torch.log(tta8_probs.clamp(min=1e-12)), Y_test_cpu).item()

            all_model_tta2_probs.append(tta2_probs)
            all_model_tta8_probs.append(tta8_probs)
            single_model_test_metrics[spec['short_name']] = {
                'single_nll': single_loss, 'single_acc': single_acc,
                'tta2_nll': tta2_nll, 'tta2_acc': tta2_acc,
                'tta8_nll': tta8_nll, 'tta8_acc': tta8_acc,
            }

            err_1v = int(round((1.0 - single_acc) * n_test))
            err_2v = int(round((1.0 - tta2_acc) * n_test))
            err_8v = int(round((1.0 - tta8_acc) * n_test))
            print(f"  Single-View Test NLL : {single_loss:.4f} | Test Acc: {single_acc*100:.2f}% ({n_test-err_1v}/{n_test}, 誤分類 {err_1v} 枚) | logit_std: {logit_std:.3f}", flush=True)
            print(f"  2-View TTA  Test NLL : {tta2_nll:.4f} | Test Acc: {tta2_acc*100:.2f}% ({n_test-err_2v}/{n_test}, 誤分類 {err_2v} 枚)", flush=True)
            print(f"  8-View TTA  Test NLL : {tta8_nll:.4f} | Test Acc: {tta8_acc*100:.2f}% ({n_test-err_8v}/{n_test}, 誤分類 {err_8v} 枚)", flush=True)

        test_ensemble_summary = {}
        for tta_label, probs_list in [('2-View HFlip TTA', all_model_tta2_probs), ('8-View Multi-Scale TTA', all_model_tta8_probs)]:
            arith_nll, arith_acc, arith_probs = eval_arithmetic_ensemble(probs_list, Y_test_cpu, ensemble_weights)
            poe_nll, poe_acc, poe_probs = eval_logprob_ensemble(probs_list, Y_test_cpu, ensemble_weights)

            arith_correct = int((arith_probs.argmax(dim=1) == Y_test_cpu).sum().item())
            poe_correct = int((poe_probs.argmax(dim=1) == Y_test_cpu).sum().item())
            arith_errs = n_test - arith_correct
            poe_errs = n_test - poe_correct

            test_ensemble_summary[f'{tta_label} | 確率平均'] = {
                'nll': arith_nll, 'acc': arith_acc, 'correct': arith_correct, 'errors': arith_errs, 'total': n_test
            }
            test_ensemble_summary[f'{tta_label} | 対数確率融合'] = {
                'nll': poe_nll, 'acc': poe_acc, 'correct': poe_correct, 'errors': poe_errs, 'total': n_test
            }

            print(f'=== {len(probs_list)}-Model Test Ensemble [{tta_label}] ===', flush=True)
            print(f'  確率平均 (Arithmetic Mean) | Test Loss: {arith_nll:.4f} | Test Acc: {arith_acc*100:.2f}% ({arith_correct}/{n_test}, 誤分類 {arith_errs} 枚)', flush=True)
            print(f'  対数確率融合 (Log-Prob PoE)| Test Loss: {poe_nll:.4f} | Test Acc: {poe_acc*100:.2f}% ({poe_correct}/{n_test}, 誤分類 {poe_errs} 枚)', flush=True)

        print('\n=== Phase 1 Val Ensemble (5,000枚) vs Final Test Ensemble (10,000枚) 比較 ===', flush=True)
        for key in test_ensemble_summary:
            v = val_ensemble_summary.get(key)
            t = test_ensemble_summary[key]
            if v is not None:
                print(
                    f"  [{key}] "
                    f"Val: {v['acc']*100:.2f}% ({v['correct']}/{v['total']}, err={v['errors']}, NLL={v['nll']:.4f}) | "
                    f"Test: {t['acc']*100:.2f}% ({t['correct']}/{t['total']}, err={t['errors']}, NLL={t['nll']:.4f})",
                    flush=True,
                )

        summary_path = os.path.join(CKPT_DIR, 'final_summary.json')
        save_json_atomic({
            'run_phase2_full_train': bool(RUN_PHASE2_FULL_TRAIN),
            'models': [s['short_name'] for s in model_specs],
            'ensemble_weights': ensemble_weights,
            'eval_image_sizes': eval_image_sizes,
            'input_norms': input_norms,
            'per_class_val_errors': per_class_errs,
            'single_model_test': single_model_test_metrics,
            'val_ensemble': val_ensemble_summary,
            'test_ensemble': test_ensemble_summary,
        }, summary_path)

        if ARGS.gcs_bucket:
            sync_file_to_gcs(summary_path, ARGS.gcs_bucket, 'final_summary.json')

        tracker.update(state='completed', phase='done', current_model=None, sync_gcs=True)
        print(f'\n[Done] All training and evaluation finished. Summary saved to: {summary_path}', flush=True)

    except Exception as exc:
        err_tb = traceback.format_exc()
        print(f'[Error] Training aborted with exception:\n{err_tb}', file=sys.stderr, flush=True)
        tracker.update(state='failed', error=f'{type(exc).__name__}: {exc}', sync_gcs=True)
        raise


if __name__ == '__main__':
    main()
