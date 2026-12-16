#!/usr/bin/env python3
"""
CIFAR-10 Test Accuracy > 99.80% Staged Training & Evaluation Pipeline (v5 Spec)

Implements Cifar10_998_Antigravity_Spec.md:
- Strict Zero Test Leakage: Test set (10,000 images) is NEVER loaded or evaluated
  in Stages 0-4, and is evaluated ONCE in Stage 5 with frozen weights/temps.
- 32x32 native augmentation space (RandomCrop reflect + RandAugment(2,7) + weak
  RandomErasing, NO ColorJitter) with per-model in-forward bicubic resize.
- Clean-Tail late training (1.5-2.0 Ep, padding=2 + HFlip, LS 0.10 -> 0.05).
- ForeachWarmupEMA(max_decay=0.999) matching short fine-tuning step counts.
- Heterogeneous backbones:
  - eva02    : EVA-02-Large/14 (5-Fold Stratified CV, 224 -> 336px)
  - dinov3   : DINOv3 ViT-L/16 (CLS+PatchMean excluding 4 register + 1 CLS tokens, 224 -> 384px)
  - dinov2   : DINOv2-Large/14-Reg4 (CLS+PatchMean 2048-d, 224 -> 336px)
  - siglip2  : SigLIP 2 SO400M/14 (224 -> 336px, WebLI 0.5/0.5 norm)
  - convnext : ConvNeXt-Large (no LLRD, no Mixup/CutMix, 11.5 Ep, 224 -> 384/224px)
- Stage 0: Legacy v4 resolution alignment & TTA ablation (no training)
- Stage 1: Single-model v5 recipe validation (45k/5k)
- Stage 2: DINOv3 ViT-L/16 introduction & Jaccard overlap gate (45k/5k)
- Stage 3: EVA-02-L 5-Fold Stratified CV (50,000 OOF raw logits)
- Stage 4: Heterogeneous OOF/full-50k training + Nested 5-Fold CV fusion freeze
- Stage 5: One-shot sealed Test evaluation (--confirm-final-test required)
"""

from __future__ import annotations

import argparse
import copy
import datetime
import gc
import importlib.metadata
import json
import math
import os
import pickle
import random
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.request
from pathlib import Path
from typing import Any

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
        description='CIFAR-10 >99.8% Staged Training & Evaluation Pipeline (v5 Spec)'
    )
    parser.add_argument(
        '--stage',
        type=str,
        default='1',
        choices=['0', '1', '2', '3', '4', '5'],
        help='Execution stage (0=legacy res/TTA eval, 1=v5 recipe val, 2=DINOv3 val, 3=EVA 5-fold, 4=OOF+freeze, 5=one-shot Test)',
    )
    parser.add_argument(
        '--work-dir',
        type=str,
        default=os.environ.get('CIFAR10_WORK_DIR', ''),
        help='Base working directory (default: /content/persistent if writable, else cwd)',
    )
    parser.add_argument(
        '--ckpt-dir',
        type=str,
        default=os.environ.get('CIFAR10_CKPT_DIR', ''),
        help='Checkpoint directory (default: Drive -> <work-dir>/checkpoints_v4_998 -> ./checkpoints_v4_998)',
    )
    parser.add_argument(
        '--legacy-ckpt-dir',
        type=str,
        default='',
        help='Directory with legacy v4 checkpoints for Stage 0/Stage 2 comparison (default: --ckpt-dir)',
    )
    parser.add_argument(
        '--data-dir',
        type=str,
        default=os.environ.get('CIFAR10_DATA_DIR', ''),
        help='Optional pre-extracted CIFAR-10 directory or tar location',
    )
    parser.add_argument(
        '--models',
        type=str,
        default='all',
        help='Comma-separated model keys (eva02,dinov3,dinov2,siglip2,convnext) or "all" for stage default',
    )
    parser.add_argument(
        '--cv-models',
        type=str,
        default='eva02,dinov3',
        help='Models trained via 5-Fold Stratified CV in Stage 4 ("all", "none", or comma list; default: eva02,dinov3)',
    )
    parser.add_argument(
        '--folds',
        type=str,
        default='0,1,2,3,4',
        help='Comma-separated fold indices for 5-Fold CV stages (default: 0,1,2,3,4)',
    )
    parser.add_argument(
        '--no-fold-perturb',
        action='store_true',
        default=False,
        help='Use standard model hyperparams across all 5 folds instead of per-fold perturbations',
    )
    parser.add_argument(
        '--unified-224',
        action='store_true',
        default=False,
        help='Stage 0 fallback: keep final training and evaluation resolution at 224px for all models',
    )
    parser.add_argument(
        '--convnext-final-size',
        type=int,
        default=384,
        choices=[224, 384],
        help='Final Clean-Tail & eval resolution for ConvNeXt-L unless --unified-224 is set (default: 384)',
    )
    parser.add_argument(
        '--convnext-variant',
        type=str,
        default='in22k',
        choices=['in22k', 'in1k_384'],
        help='ConvNeXt-Large timm backbone variant (default: in22k)',
    )
    parser.add_argument(
        '--norm-mode',
        type=str,
        default='pretrained',
        choices=['pretrained', 'imagenet', 'cifar10'],
        help='Input normalization stats: pretrained (per-backbone), imagenet, or train-split cifar10 (default: pretrained)',
    )
    parser.add_argument(
        '--stage0-resolutions',
        type=str,
        default='224,336',
        help='Comma-separated resolutions for Stage 0 legacy evaluation (default: 224,336)',
    )
    parser.add_argument(
        '--effective-batch-size',
        type=int,
        default=64,
        help='Effective batch size via gradient accumulation (default: 64 per Spec Section 4.4)',
    )
    parser.add_argument(
        '--clean-tail-epochs',
        type=float,
        default=-1.0,
        help='Optional ablation override for 224px Clean-Tail epoch count (<0 = spec default)',
    )
    parser.add_argument(
        '--p-mix',
        type=float,
        default=-1.0,
        help='Optional ablation override for Mixup/CutMix probability (<0 = spec default)',
    )
    parser.add_argument(
        '--num-workers',
        type=int,
        default=-1,
        help='DataLoader CPU worker count (-1 = auto safe for /dev/shm)',
    )
    parser.add_argument(
        '--force-retrain',
        action='store_true',
        help='Ignore existing checkpoints for selected stage/models and retrain from scratch',
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=1234,
        help='Base random seed for 45k/5k split and legacy compatibility (default: 1234)',
    )
    # Legacy flags kept for backward compatibility with older scripts/callers
    parser.add_argument('--phase1-only', action='store_true', help='Legacy compat flag (ignored for test sealing)')
    parser.add_argument('--ft-epochs', type=int, default=9, help='Legacy compat total FT epoch tracker hint')
    parser.add_argument('--cooldown-epochs', type=int, default=2, help='Legacy compat cooldown epoch hint')
    parser.add_argument('--train-image-size', type=int, default=224, help='Main fine-tuning resolution (default: 224)')
    parser.add_argument('--final-image-size', type=int, default=336, help='Legacy compat final resolution hint')
    parser.add_argument('--use-pretrained-norm', action='store_true', default=False, help='Legacy alias for --norm-mode pretrained')

    parser.add_argument('--compile', action='store_true', default=False, help='Enable torch.compile during Full-FT')
    parser.add_argument('--compile-mode', type=str, default='default', help='torch.compile mode (default: default)')
    parser.add_argument('--no-plots', action='store_true', help='Disable saving matplotlib PNG figures')
    parser.add_argument('--no-tqdm', action='store_true', help='Disable tqdm progress bars')
    parser.add_argument('--status-file', type=str, default='', help='JSON status path (default: <ckpt-dir>/train_status.json)')
    parser.add_argument('--gcs-bucket', type=str, default=os.environ.get('CIFAR10_GCS_BUCKET', ''), help='Optional GCS URI to sync artifacts')
    parser.add_argument('--gcs-sync-weights', action='store_true', help='Also upload model weights to --gcs-bucket')
    parser.add_argument('--frozen-config', type=str, default='', help='Frozen ensemble config JSON for Stage 5 (default: <ckpt-dir>/v5_frozen_ensemble.json)')
    parser.add_argument(
        '--confirm-final-test',
        action='store_true',
        default=False,
        help='REQUIRED safety lock for --stage 5 to evaluate the sealed official CIFAR-10 Test set once',
    )
    parser.add_argument(
        '--allow-rerun-stage5',
        action='store_true',
        default=False,
        help='Allow overwriting an existing v5_stage5_test_report.json when running --stage 5',
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Validate environment, GPU profile, paths, and selected models without downloading or training',
    )
    return parser.parse_args()


# Parse args early so `--help` works without GPU/ML dependencies and cache dirs are set before torch/timm import
ARGS = parse_args()
_configure_cache_dirs(ARGS.work_dir or None)


def _parse_ver_tuple(ver_str: str) -> tuple[int, ...]:
    parts: list[int] = []
    for tok in ver_str.split('.'):
        digits = ''.join(ch for ch in tok if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def _ensure_timm_version(min_ver: tuple[int, ...] = (1, 0, 25)) -> None:
    installed_ver: str | None = None
    try:
        installed_ver = importlib.metadata.version('timm')
    except importlib.metadata.PackageNotFoundError:
        installed_ver = None

    needs_install = (installed_ver is None) or (_parse_ver_tuple(installed_ver) < min_ver)
    if needs_install and not ARGS.dry_run:
        print(f'[Setup] timm={installed_ver} (< 1.0.25 required for DINOv3); upgrading timm...', flush=True)
        try:
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'timm==1.0.31'])
        except subprocess.CalledProcessError:
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'timm>=1.0.25'])


_ensure_timm_version((1, 0, 25))

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import torch.optim as optim  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402
import torchvision.datasets as datasets  # noqa: E402
from torchvision import transforms  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
import timm  # noqa: E402

try:
    from scipy.optimize import minimize as scipy_minimize  # noqa: E402
    from scipy.special import log_softmax as scipy_log_softmax  # noqa: E402
except ImportError:
    scipy_minimize = None  # type: ignore
    scipy_log_softmax = None  # type: ignore

try:
    from tqdm import tqdm  # noqa: E402
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable


# ==============================================================================
# Constants & Runtime Environment
# ==============================================================================

EXPECTED_TAR_SIZE = 170498071
OFFICIAL_URL = 'https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz'
MIRROR_URL = 'https://data.brainchip.com/dataset-mirror/cifar10/cifar-10-python.tar.gz'

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
OPENAI_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
OPENAI_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
SIGLIP_MEAN = (0.5, 0.5, 0.5)
SIGLIP_STD = (0.5, 0.5, 0.5)

SEED = ARGS.seed
CV_SEED = 42
TRAIN_IMAGE_SIZE = ARGS.train_image_size
EFFECTIVE_BATCH_SIZE = max(1, int(ARGS.effective_batch_size))
FORCE_RETRAIN = bool(ARGS.force_retrain)
OUTPUT_DIM = 10
WEIGHT_DECAY = 1e-2
EMA_MAX_DECAY = 0.999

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
# GPU Profile & Memory Management (RTX 3090 24GB + OOM Backoff)
# ==============================================================================

_OOM_SAFE_MB_CACHE: dict[tuple[str, int], int] = {}
_OOM_SAFE_GC_CACHE: dict[tuple[str, int], bool] = {}
_OOM_SAFE_EVAL_BS_CACHE: dict[int, int] = {}


def _is_cuda_oom(exc: BaseException) -> bool:
    oom_cls = getattr(torch.cuda, 'OutOfMemoryError', None)
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in ('out of memory', 'cuda_error_out_of_memory', 'cumemsetaccess'))


def should_use_grad_ckpt(image_size: int = TRAIN_IMAGE_SIZE, model_profile: str = 'vit_300m') -> bool:
    if _OOM_SAFE_GC_CACHE.get((str(model_profile), int(image_size))):
        return True
    if vram_gb >= 70:  # H100 / G4
        return bool(image_size >= 384 and model_profile == 'vit_400m')
    if vram_gb >= 35:  # A100 40GB
        return bool(image_size >= 336 and model_profile != 'cnn')
    if vram_gb >= 23.0:  # RTX 3090 / 4090 (24GB; ~21-22GB usable on WSL2)
        if image_size >= 336:
            return True
        return False
    if vram_gb >= 20.0:  # Colab L4
        return bool(image_size >= 336 or model_profile == 'vit_400m')
    return True


def get_micro_batch_size(image_size: int = TRAIN_IMAGE_SIZE, model_profile: str = 'vit_300m') -> int:
    if vram_gb >= 70:
        return 32 if image_size >= 336 else 64
    if vram_gb >= 35:
        if image_size >= 336:
            return 16 if model_profile == 'vit_400m' else 32
        return 32 if model_profile in ('vit_400m', 'vit_300m_swiglu') else 64
    if vram_gb >= 23.0:  # RTX 3090 / 4090
        if image_size >= 384:
            return 8 if model_profile == 'vit_400m' else 16
        if image_size >= 336:
            return 8 if model_profile == 'vit_400m' else 16
        if model_profile == 'vit_400m':
            return 16
        return 32
    if vram_gb >= 20.0:
        return 16 if image_size >= 336 else 32
    if vram_gb >= 12.0:
        return 8 if image_size >= 336 else 16
    return 8


def get_lp_batch_size(image_size: int = TRAIN_IMAGE_SIZE, model_profile: str = 'vit_300m') -> int:
    if vram_gb >= 35:
        return 64
    if vram_gb >= 23.0:
        return 32 if image_size >= 336 else 64
    if vram_gb >= 20.0:
        return 32
    return min(EFFECTIVE_BATCH_SIZE, get_micro_batch_size(image_size, model_profile=model_profile))


def get_eval_batch_size(image_size: int = 224) -> int:
    if vram_gb >= 35:
        return 128 if image_size >= 384 else (200 if image_size >= 336 else 400)
    if vram_gb >= 23.0:
        if image_size >= 384:
            return 64
        if image_size >= 336:
            return 128
        return 256
    if vram_gb >= 20.0:
        return 48 if image_size >= 336 else 100
    return 24 if image_size >= 336 else 50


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


def resolve_num_workers() -> int:
    if ARGS.num_workers >= 0:
        return int(ARGS.num_workers)
    if os.name != 'posix':
        return 0
    try:
        if os.path.isdir('/dev/shm'):
            shm_free_mb = shutil.disk_usage('/dev/shm').free / (1024 ** 2)
            if shm_free_mb < 256:
                return 0
    except OSError:
        return 0
    cpus = os.cpu_count() or 2
    return min(4, max(2, cpus // 2)) if cpus >= 4 else 2


# ==============================================================================
# Storage, Checkpoints, Status Tracker & GCS Sync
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
LEGACY_CKPT_DIR = os.path.abspath(ARGS.legacy_ckpt_dir) if ARGS.legacy_ckpt_dir else CKPT_DIR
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
            'version': 'v5',
            'stage': ARGS.stage,
            'state': 'initializing',
            'pid': os.getpid(),
            'gpu': gpu_name,
            'vram_gb': round(vram_gb, 2),
            'ckpt_dir': CKPT_DIR,
            'phase': f'stage{ARGS.stage}_init',
            'current_model': None,
            'current_epoch': 0,
            'total_epochs': 10,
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
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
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
# Dataset Discovery, Splits, & 32x32 Augmentation Pipeline (Section 4.1)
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


def _resolve_cifar10_root() -> tuple[str, bool]:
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
        return root, False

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

    return root, True


def load_cifar10_train_data() -> dict[str, Any]:
    """Load ONLY the 50,000 CIFAR-10 training samples (Zero Test Leakage for Stages 0-4)."""
    root, need_download = _resolve_cifar10_root()
    train_raw = datasets.CIFAR10(root=root, train=True, download=need_download)
    images = train_raw.data  # np.ndarray (50000, 32, 32, 3), uint8
    targets = [int(t) for t in train_raw.targets]
    classes = list(train_raw.classes)
    full_means = [float(v) for v in (images.mean(axis=(0, 1, 2)) / 255.0)]
    full_stds = [float(v) for v in (images.std(axis=(0, 1, 2)) / 255.0)]
    return {
        'root': root,
        'images': images,
        'targets': targets,
        'classes': classes,
        'cifar50k_means': full_means,
        'cifar50k_stds': full_stds,
    }


def load_cifar10_test_data(root: str | None = None) -> dict[str, Any]:
    """Load the 10,000 official CIFAR-10 Test images. ONLY permitted in Stage 5."""
    if ARGS.stage != '5':
        raise RuntimeError('SECURITY VIOLATION: load_cifar10_test_data() called outside --stage 5')
    if not ARGS.confirm_final_test:
        raise RuntimeError('SECURITY LOCK: --confirm-final-test is required to load Test data in Stage 5')
    if root is None:
        root, need_download = _resolve_cifar10_root()
    else:
        need_download = False
    test_raw = datasets.CIFAR10(root=root, train=False, download=need_download)
    return {
        'images': test_raw.data,
        'targets': [int(t) for t in test_raw.targets],
        'classes': list(test_raw.classes),
    }


def get_phase1_split_indices(n_samples: int = 50000, valid_ratio: float = 0.9, seed: int = SEED) -> tuple[list[int], list[int]]:
    n_train = int(n_samples * valid_ratio)
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n_samples, generator=gen).tolist()
    return perm[:n_train], perm[n_train:]


def get_stratified_5fold_splits(targets: list[int], n_splits: int = 5, seed: int = CV_SEED) -> list[tuple[list[int], list[int]]]:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    y_arr = np.asarray(targets, dtype=np.int64)
    return [(tr.tolist(), va.tolist()) for tr, va in skf.split(np.zeros(len(targets)), y_arr)]


def compute_split_cifar10_stats(images_uint8: np.ndarray, train_indices: list[int]) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    sub = images_uint8[np.asarray(train_indices, dtype=np.int64)]
    means = sub.mean(axis=(0, 1, 2)) / 255.0
    stds = sub.std(axis=(0, 1, 2)) / 255.0
    return (
        (round(float(means[0]), 6), round(float(means[1]), 6), round(float(means[2]), 6)),
        (round(float(stds[0]), 6), round(float(stds[1]), 6), round(float(stds[2]), 6)),
    )


def build_transforms(phase: str, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    """
    Spec Section 4.1 32x32 native augmentation pipeline (NO ColorJitter).
    phase:
      - 'lp'         : Ep1 LP-Warmup (light augmentation)
      - 'ft_main'    : Full FT body (32x32 RandomCrop + HFlip + RandAugment(2,7) + RandomErasing(0.10))
      - 'clean_tail' : Late 1.5~2.0 Ep Clean-Tail (padding=2 reflect + HFlip)
      - 'eval'       : Validation / Test evaluation (deterministic ToTensor + Normalize)
    """
    if phase == 'lp':
        return transforms.Compose([
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomCrop(32, padding=4, padding_mode='reflect'),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    if phase == 'ft_main':
        return transforms.Compose([
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomCrop(32, padding=4, padding_mode='reflect'),
            transforms.RandAugment(num_ops=2, magnitude=7),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
            transforms.RandomErasing(p=0.10, scale=(0.02, 0.15)),
        ])
    if phase == 'clean_tail':
        return transforms.Compose([
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomCrop(32, padding=2, padding_mode='reflect'),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    if phase == 'eval':
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    raise ValueError(f'Unknown phase: {phase}')


class InMemoryCIFAR10Dataset(Dataset):
    def __init__(self, images_uint8: np.ndarray, targets: list[int], indices: list[int] | None = None, transform=None):
        self.images = images_uint8
        self.targets = targets
        self.indices = list(range(len(targets))) if indices is None else list(indices)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        real_idx = self.indices[idx]
        img = Image.fromarray(self.images[real_idx])
        if self.transform is not None:
            img = self.transform(img)
        return img, self.targets[real_idx]


def make_cifar_dataloader(
    images_uint8: np.ndarray,
    targets: list[int],
    indices: list[int],
    transform,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
) -> DataLoader:
    ds = InMemoryCIFAR10Dataset(images_uint8, targets, indices=indices, transform=transform)
    return DataLoader(
        ds,
        batch_size=max(1, int(batch_size)),
        shuffle=shuffle,
        num_workers=max(0, int(num_workers)),
        pin_memory=(device.type == 'cuda'),
        drop_last=False,
    )


# ==============================================================================
# Model Definitions (Section 3 & Section 4.2) & Compat Loaders
# ==============================================================================

def _create_timm_backbone(model_name: str, **kwargs) -> nn.Module:
    try:
        return timm.create_model(model_name, **kwargs)
    except TypeError as exc:
        if 'dynamic_img_size' in str(exc) and 'dynamic_img_size' in kwargs:
            k2 = dict(kwargs)
            k2.pop('dynamic_img_size', None)
            return timm.create_model(model_name, **k2)
        raise


class DINOv3Classifier(nn.Module):
    """Spec Section 4.2: DINOv3 ViT-L/16 excluding 1 CLS + 4 Register prefix tokens."""

    def __init__(
        self,
        model_name: str = 'vit_large_patch16_dinov3.lvd1689m',
        num_classes: int = 10,
        drop_path_rate: float = 0.20,
        img_size: int = 224,
        grad_checkpointing: bool = False,
        antialias: bool = True,
    ):
        super().__init__()
        self.img_size = int(img_size)
        self.antialias = bool(antialias)
        self.backbone = _create_timm_backbone(
            model_name,
            pretrained=True,
            num_classes=0,
            drop_path_rate=drop_path_rate,
            dynamic_img_size=True,
        )
        if grad_checkpointing and hasattr(self.backbone, 'set_grad_checkpointing'):
            self.backbone.set_grad_checkpointing(True)
        # Exclude 1 (CLS) + 4 (Register) = 5 prefix tokens reliably
        self.num_prefix_tokens = int(getattr(self.backbone, 'num_prefix_tokens', 5))
        dim = int(self.backbone.num_features)
        self.head_norm = nn.LayerNorm(dim * 2)
        self.head = nn.Linear(dim * 2, num_classes)

    def set_img_size(self, img_size: int) -> None:
        self.img_size = int(img_size)

    @property
    def grad_checkpointing(self) -> bool:
        return getattr(self.backbone, 'grad_checkpointing', False)

    def set_grad_checkpointing(self, enable: bool = True) -> None:
        if hasattr(self.backbone, 'set_grad_checkpointing'):
            self.backbone.set_grad_checkpointing(bool(enable))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.img_size or x.shape[-2] != self.img_size:
            x_f = F.interpolate(
                x.float(),
                size=(self.img_size, self.img_size),
                mode='bicubic',
                align_corners=False,
                antialias=self.antialias,
            )
            x = x_f.to(dtype=x.dtype)
        tokens = self.backbone.forward_features(x)  # [B, 5 + N_patch, 1024]
        cls_tok = tokens[:, 0]
        patch_mean = tokens[:, self.num_prefix_tokens:].mean(dim=1)
        feat = self.head_norm(torch.cat([cls_tok, patch_mean], dim=-1))
        return self.head(feat)


class DINOv2ConcatClassifier(nn.Module):
    """DINOv2-L/14-Reg4 [CLS; PatchMean] 2048-d classifier (state_dict compatible with legacy v4)."""

    def __init__(
        self,
        num_classes: int = 10,
        drop_path_rate: float = 0.20,
        img_size: int = 224,
        grad_checkpointing: bool = False,
        antialias: bool = True,
    ):
        super().__init__()
        self.img_size = int(img_size)
        self.antialias = bool(antialias)
        self.backbone = _create_timm_backbone(
            'vit_large_patch14_reg4_dinov2.lvd142m',
            pretrained=True,
            num_classes=0,
            drop_path_rate=drop_path_rate,
            img_size=self.img_size,
            dynamic_img_size=True,
        )
        if grad_checkpointing and hasattr(self.backbone, 'set_grad_checkpointing'):
            self.backbone.set_grad_checkpointing(True)
        embed_dim = int(self.backbone.num_features)
        self.num_prefix_tokens = int(getattr(self.backbone, 'num_prefix_tokens', 5))
        self.head = nn.Linear(embed_dim * 2, num_classes)
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def set_img_size(self, img_size: int) -> None:
        self.img_size = int(img_size)

    @property
    def grad_checkpointing(self) -> bool:
        return getattr(self.backbone, 'grad_checkpointing', False)

    def set_grad_checkpointing(self, enable: bool = True) -> None:
        if hasattr(self.backbone, 'set_grad_checkpointing'):
            self.backbone.set_grad_checkpointing(bool(enable))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.img_size or x.shape[-2] != self.img_size:
            x_f = F.interpolate(
                x.float(),
                size=(self.img_size, self.img_size),
                mode='bicubic',
                align_corners=False,
                antialias=self.antialias,
            )
            x = x_f.to(dtype=x.dtype)
        feats = self.backbone.forward_features(x)
        cls_tok = feats[:, 0]
        patch_mean = feats[:, self.num_prefix_tokens:].mean(dim=1)
        emb = torch.cat([cls_tok, patch_mean], dim=1)
        return self.head(emb)


class DynamicResClassifier(nn.Module):
    """Wrapper adding in-forward bicubic interpolation & dynamic set_img_size for EVA-02 / SigLIP2 / ConvNeXt."""

    def __init__(
        self,
        timm_name: str,
        num_classes: int = 10,
        drop_path_rate: float = 0.20,
        img_size: int = 224,
        dynamic_img_size: bool = True,
        grad_checkpointing: bool = False,
        antialias: bool = True,
        is_cnn: bool = False,
    ):
        super().__init__()
        self.img_size = int(img_size)
        self.antialias = bool(antialias)
        self.is_cnn = bool(is_cnn)
        create_kwargs: dict[str, Any] = {
            'pretrained': True,
            'num_classes': num_classes,
            'drop_path_rate': drop_path_rate,
        }
        if not is_cnn:
            create_kwargs['img_size'] = self.img_size
            if dynamic_img_size:
                create_kwargs['dynamic_img_size'] = True
        self.backbone = _create_timm_backbone(timm_name, **create_kwargs)
        if grad_checkpointing and hasattr(self.backbone, 'set_grad_checkpointing'):
            self.backbone.set_grad_checkpointing(True)

    def set_img_size(self, img_size: int) -> None:
        self.img_size = int(img_size)

    @property
    def grad_checkpointing(self) -> bool:
        return getattr(self.backbone, 'grad_checkpointing', False)

    def set_grad_checkpointing(self, enable: bool = True) -> None:
        if hasattr(self.backbone, 'set_grad_checkpointing'):
            self.backbone.set_grad_checkpointing(bool(enable))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.img_size or x.shape[-2] != self.img_size:
            x_f = F.interpolate(
                x.float(),
                size=(self.img_size, self.img_size),
                mode='bicubic',
                align_corners=False,
                antialias=self.antialias,
            )
            x = x_f.to(dtype=x.dtype)
        return self.backbone(x)


def _infer_checkpoint_init_img_size(state_dict: dict, patch_size: int | None, default_img_size: int) -> int:
    if not patch_size or not isinstance(state_dict, dict):
        return int(default_img_size)
    for key in ('pos_embed', 'backbone.pos_embed'):
        t = state_dict.get(key)
        if t is not None and hasattr(t, 'shape') and len(t.shape) == 3:
            n_tok = int(t.shape[1])
            for prefix in (0, 1, 5):
                rem = n_tok - prefix
                if rem > 0:
                    g = math.isqrt(rem)
                    if g * g == rem:
                        return int(g * patch_size)
    return int(default_img_size)


def load_state_dict_compat(model: nn.Module, state_dict: dict) -> None:
    """Load either wrapped (`backbone.*`) or legacy bare timm state_dicts strictly."""
    clean_sd = {
        k: v for k, v in state_dict.items()
        if not (k.endswith('_renorm_scale') or k.endswith('_renorm_bias'))
    }
    model_keys = set(model.state_dict().keys())
    sd_keys = set(clean_sd.keys())

    if sd_keys == model_keys:
        model.load_state_dict(clean_sd, strict=True)
        return

    # Map bare timm keys -> backbone.*
    if hasattr(model, 'backbone') and any(k.startswith('backbone.') for k in model_keys):
        remapped = {}
        for k, v in clean_sd.items():
            if k in model_keys:
                remapped[k] = v
            elif f'backbone.{k}' in model_keys:
                remapped[f'backbone.{k}'] = v
            elif k.startswith('backbone.') and k[9:] in model_keys:
                remapped[k[9:]] = v
            else:
                remapped[k] = v
        model.load_state_dict(remapped, strict=True)
        return

    model.load_state_dict(clean_sd, strict=True)


# ==============================================================================
# Model Specs (Section 3, 4.4, 4.5)
# ==============================================================================

def _build_convnext_timm_name() -> str:
    return 'convnext_large.fb_in22k_ft_in1k_384' if ARGS.convnext_variant == 'in1k_384' else 'convnext_large.fb_in22k'


V5_MODEL_SPECS: list[dict[str, Any]] = [
    {
        'key': 'eva02',
        'short_name': 'EVA-02-L',
        'name': 'EVA-02-Large/14 (MIM M38M+IN22K/1K)',
        'timm_name': 'eva02_large_patch14_448.mim_m38m_ft_in22k_in1k',
        'patch_size': 14,
        'is_vit': True,
        'model_profile': 'vit_300m_swiglu',
        'channels_last': False,
        'lp_epochs': 1,
        'lp_lr': 1e-3,
        'ft_epochs': 7,
        'tail_224_epochs': 1.0,
        'tail_hires_epochs': 1.0,
        'hires_size': 336,
        'lr': 5.0e-5,
        'head_lr': 5.0e-4,
        'tail_lr': None,
        'tail_head_lr': None,
        'layer_decay': 0.75,
        'drop_path': 0.20,
        'p_mix': 0.50,
        'mixup_alpha': 0.2,
        'cutmix_alpha': 1.0,
        'ls_main': 0.10,
        'ls_tail': 0.05,
        'pretrained_norm': (OPENAI_CLIP_MEAN, OPENAI_CLIP_STD),
        'legacy_val_save': 'eva02_large_336_val_best.pt',
        'legacy_val_hist': 'eva02_large_336_val_history.json',
        'legacy_val_eval': 'eva02_large_336_val_eval.pt',
        'seed': 101,
    },
    {
        'key': 'dinov3',
        'short_name': 'DINOv3-L',
        'name': 'DINOv3 ViT-L/16 (LVD-1689M, CLS+PatchMean excl. Reg4)',
        'timm_name': 'vit_large_patch16_dinov3.lvd1689m',
        'patch_size': 16,
        'is_vit': True,
        'model_profile': 'vit_300m_dinov3',
        'channels_last': False,
        'lp_epochs': 1,
        'lp_lr': 1e-3,
        'ft_epochs': 7,
        'tail_224_epochs': 1.0,
        'tail_hires_epochs': 1.0,
        'hires_size': 384,
        'lr': 4.0e-5,
        'head_lr': 3.0e-4,
        'tail_lr': None,
        'tail_head_lr': None,
        'layer_decay': 0.80,
        'drop_path': 0.20,
        'p_mix': 0.50,
        'mixup_alpha': 0.2,
        'cutmix_alpha': 1.0,
        'ls_main': 0.10,
        'ls_tail': 0.05,
        'pretrained_norm': (IMAGENET_MEAN, IMAGENET_STD),
        'legacy_val_save': None,
        'legacy_val_hist': None,
        'legacy_val_eval': None,
        'seed': 201,
    },
    {
        'key': 'dinov2',
        'short_name': 'DINOv2-L',
        'name': 'DINOv2-Large/14-Reg4 (SSL LVD-142M, CLS+PatchMean 2048d)',
        'timm_name': 'vit_large_patch14_reg4_dinov2.lvd142m',
        'patch_size': 14,
        'is_vit': True,
        'model_profile': 'vit_300m',
        'channels_last': False,
        'lp_epochs': 1,
        'lp_lr': 1e-3,
        'ft_epochs': 7,
        'tail_224_epochs': 1.0,
        'tail_hires_epochs': 1.0,
        'hires_size': 336,
        'lr': 4.0e-5,
        'head_lr': 3.0e-4,
        'tail_lr': None,
        'tail_head_lr': None,
        'layer_decay': 0.80,
        'drop_path': 0.20,
        'p_mix': 0.50,
        'mixup_alpha': 0.2,
        'cutmix_alpha': 1.0,
        'ls_main': 0.10,
        'ls_tail': 0.05,
        'pretrained_norm': (IMAGENET_MEAN, IMAGENET_STD),
        'legacy_val_save': 'dinov2_large_336_val_best.pt',
        'legacy_val_hist': 'dinov2_large_336_val_history.json',
        'legacy_val_eval': 'dinov2_large_336_val_eval.pt',
        'seed': 301,
    },
    {
        'key': 'siglip2',
        'short_name': 'SigLIP2-SO400M',
        'name': 'SigLIP 2 SO400M/14 (WebLI-10B)',
        'timm_name': 'vit_so400m_patch14_siglip_378.v2_webli',
        'patch_size': 14,
        'is_vit': True,
        'model_profile': 'vit_400m',
        'channels_last': False,
        'lp_epochs': 1,
        'lp_lr': 1e-3,
        'ft_epochs': 7,
        'tail_224_epochs': 1.0,
        'tail_hires_epochs': 1.0,
        'hires_size': 336,
        'lr': 3.0e-5,
        'head_lr': 3.0e-4,
        'tail_lr': None,
        'tail_head_lr': None,
        'layer_decay': 0.80,
        'drop_path': 0.20,
        'p_mix': 0.50,
        'mixup_alpha': 0.2,
        'cutmix_alpha': 1.0,
        'ls_main': 0.10,
        'ls_tail': 0.05,
        'pretrained_norm': (SIGLIP_MEAN, SIGLIP_STD),
        'legacy_val_save': 'siglip2_so400m_336_val_best.pt',
        'legacy_val_hist': 'siglip2_so400m_336_val_history.json',
        'legacy_val_eval': 'siglip2_so400m_336_val_eval.pt',
        'seed': 401,
    },
    {
        'key': 'convnext',
        'short_name': 'ConvNeXt-L',
        'name': 'ConvNeXt-Large (CNN, No LLRD, No Mixup, 11.5 Ep Clean-Tail)',
        'timm_name': _build_convnext_timm_name(),
        'patch_size': None,
        'is_vit': False,
        'model_profile': 'cnn',
        'channels_last': True,
        'lp_epochs': 0,
        'lp_lr': 1e-3,
        'ft_epochs': 9,
        'tail_224_epochs': 1.5,
        'tail_hires_epochs': 1.0,
        'hires_size': int(ARGS.convnext_final_size),
        'lr': 1.0e-4,
        'head_lr': 5.0e-4,
        'tail_lr': 2.0e-5,
        'tail_head_lr': 1.0e-4,
        'layer_decay': 1.0,   # No LLRD per Section 4.4
        'drop_path': 0.30,
        'p_mix': 0.0,         # No Mixup/CutMix per Section 4.4
        'mixup_alpha': 0.0,
        'cutmix_alpha': 0.0,
        'ls_main': 0.10,
        'ls_tail': 0.05,
        'pretrained_norm': (IMAGENET_MEAN, IMAGENET_STD),
        'legacy_val_save': 'convnext_large_336_val_best.pt',
        'legacy_val_hist': 'convnext_large_336_val_history.json',
        'legacy_val_eval': 'convnext_large_336_val_eval.pt',
        'seed': 501,
    },
]

SPEC_BY_KEY = {s['key']: s for s in V5_MODEL_SPECS}

DEFAULT_STAGE_MODELS: dict[str, list[str]] = {
    '0': ['eva02', 'dinov2', 'siglip2', 'convnext'],
    '1': ['eva02', 'convnext'],
    '2': ['dinov3'],
    '3': ['eva02'],
    '4': ['eva02', 'dinov3', 'siglip2', 'convnext'],
    '5': [],
}

# Spec Section 4.5 exact 5-Fold configurations for EVA-02-L
EVA_5FOLD_CONFIGS: list[dict[str, Any]] = [
    {'fold': 0, 'seed': 101, 'lr': 5.0e-5, 'llrd': 0.75, 'drop_path': 0.20, 'p_mix': 0.50},
    {'fold': 1, 'seed': 202, 'lr': 4.2e-5, 'llrd': 0.80, 'drop_path': 0.25, 'p_mix': 0.60},
    {'fold': 2, 'seed': 303, 'lr': 5.8e-5, 'llrd': 0.72, 'drop_path': 0.20, 'p_mix': 0.40},
    {'fold': 3, 'seed': 404, 'lr': 4.8e-5, 'llrd': 0.78, 'drop_path': 0.28, 'p_mix': 0.50},
    {'fold': 4, 'seed': 505, 'lr': 5.2e-5, 'llrd': 0.75, 'drop_path': 0.22, 'p_mix': 0.55},
]

DINOV3_5FOLD_CONFIGS: list[dict[str, Any]] = [
    {'fold': 0, 'seed': 101, 'lr': 4.0e-5, 'llrd': 0.80, 'drop_path': 0.20, 'p_mix': 0.50},
    {'fold': 1, 'seed': 202, 'lr': 3.5e-5, 'llrd': 0.82, 'drop_path': 0.24, 'p_mix': 0.55},
    {'fold': 2, 'seed': 303, 'lr': 4.5e-5, 'llrd': 0.78, 'drop_path': 0.18, 'p_mix': 0.45},
    {'fold': 3, 'seed': 404, 'lr': 3.8e-5, 'llrd': 0.80, 'drop_path': 0.25, 'p_mix': 0.50},
    {'fold': 4, 'seed': 505, 'lr': 4.2e-5, 'llrd': 0.79, 'drop_path': 0.22, 'p_mix': 0.55},
]


def select_stage_models(models_arg: str, stage: str) -> list[dict[str, Any]]:
    raw = (models_arg or 'all').strip().lower()
    if raw == 'all':
        keys = DEFAULT_STAGE_MODELS.get(stage, list(SPEC_BY_KEY.keys()))
    else:
        keys = [m.strip() for m in raw.split(',') if m.strip()]
    invalid = [k for k in keys if k not in SPEC_BY_KEY]
    if invalid:
        raise ValueError(f'Unknown model keys: {invalid}. Valid: {list(SPEC_BY_KEY.keys())}')
    return [SPEC_BY_KEY[k] for k in keys]


def parse_fold_list(folds_arg: str) -> list[int]:
    folds = [int(x.strip()) for x in folds_arg.split(',') if x.strip()]
    for f in folds:
        if f < 0 or f > 4:
            raise ValueError(f'Fold index must be in 0..4 (got {f})')
    return sorted(set(folds))


def get_fold_override_config(spec: dict[str, Any], fold: int) -> dict[str, Any]:
    if ARGS.no_fold_perturb:
        return {
            'fold': fold,
            'seed': spec['seed'] + fold * 101,
            'lr': spec['lr'],
            'llrd': spec['layer_decay'],
            'drop_path': spec['drop_path'],
            'p_mix': spec['p_mix'],
        }
    if spec['key'] == 'eva02':
        return dict(EVA_5FOLD_CONFIGS[fold])
    if spec['key'] == 'dinov3':
        return dict(DINOV3_5FOLD_CONFIGS[fold])
    return {
        'fold': fold,
        'seed': 101 * (fold + 1),
        'lr': spec['lr'],
        'llrd': spec['layer_decay'],
        'drop_path': spec['drop_path'],
        'p_mix': spec['p_mix'],
    }


def resolve_norm_for_spec(
    spec: dict[str, Any],
    train_images_uint8: np.ndarray | None = None,
    train_indices: list[int] | None = None,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    if ARGS.norm_mode == 'imagenet':
        if spec.get('key') == 'siglip2':
            return SIGLIP_MEAN, SIGLIP_STD
        return IMAGENET_MEAN, IMAGENET_STD
    if ARGS.norm_mode == 'cifar10':
        if train_images_uint8 is None or train_indices is None:
            raise ValueError('train_images_uint8 and train_indices are required for norm_mode=cifar10')
        return compute_split_cifar10_stats(train_images_uint8, train_indices)
    mean, std = spec['pretrained_norm']
    return tuple(float(v) for v in mean), tuple(float(v) for v in std)


def normalize_norm_list(norm) -> list[list[float]] | None:
    if norm is None:
        return None
    mean, std = norm
    return [
        [round(float(v), 6) for v in mean],
        [round(float(v), 6) for v in std],
    ]


def build_model_from_spec(
    spec: dict[str, Any],
    init_img_size: int = 224,
    drop_path_rate: float | None = None,
    grad_checkpointing: bool = False,
    antialias: bool = True,
) -> nn.Module:
    dp = spec['drop_path'] if drop_path_rate is None else float(drop_path_rate)
    key = spec['key']
    if key == 'dinov3':
        model: nn.Module = DINOv3Classifier(
            model_name=spec['timm_name'],
            num_classes=OUTPUT_DIM,
            drop_path_rate=dp,
            img_size=init_img_size,
            grad_checkpointing=grad_checkpointing,
            antialias=antialias,
        )
    elif key == 'dinov2':
        model = DINOv2ConcatClassifier(
            num_classes=OUTPUT_DIM,
            drop_path_rate=dp,
            img_size=init_img_size,
            grad_checkpointing=grad_checkpointing,
            antialias=antialias,
        )
    else:
        model = DynamicResClassifier(
            timm_name=spec['timm_name'],
            num_classes=OUTPUT_DIM,
            drop_path_rate=dp,
            img_size=init_img_size,
            dynamic_img_size=True,
            grad_checkpointing=grad_checkpointing,
            antialias=antialias,
            is_cnn=(not spec['is_vit']),
        )
    model = model.to(device)
    if spec.get('channels_last') and device.type == 'cuda':
        model = model.to(memory_format=torch.channels_last)
        model._use_channels_last = True
    else:
        model._use_channels_last = False
    return model


# ==============================================================================
# Parameter Groups, LLRD, Optimizer & ForeachWarmupEMA (Section 4.3 & 4.4)
# ==============================================================================

NO_DECAY_KEYWORDS = (
    'bias', 'pos_embed', 'cls_token', 'reg_token', 'storage_tokens', 'gamma',
    'rel_pos', 'rope', 'relative_position', 'logit_scale', 'latent',
)


def _is_head_param(name: str) -> bool:
    clean = name[9:] if name.startswith('backbone.') else name
    return clean.startswith(('head.', 'head_norm.', 'fc.', 'classifier.'))


def _set_lp_train_mode(model: nn.Module) -> None:
    model.eval()
    for attr in ('head', 'head_norm', 'head_drop'):
        if hasattr(model, attr):
            getattr(model, attr).train()
    if hasattr(model, 'backbone'):
        for attr in ('head', 'head_drop', 'fc', 'classifier'):
            if hasattr(model.backbone, attr) and isinstance(getattr(model.backbone, attr), nn.Module):
                getattr(model.backbone, attr).train()


def _get_num_blocks(model: nn.Module):
    target = model.backbone if hasattr(model, 'backbone') else model
    if hasattr(target, 'blocks'):
        return ('vit', len(target.blocks))
    if hasattr(target, 'stages'):
        return ('convnext', len(target.stages))
    return None


def _get_layer_depth_info(name: str, block_info, layer_decay: float = 0.80, head_lr_mult: float = 10.0):
    if _is_head_param(name):
        return 'head', head_lr_mult
    if layer_decay >= 1.0 - 1e-9:
        return 'backbone', 1.0
    clean = name[9:] if name.startswith('backbone.') else name
    if block_info is not None:
        arch_kind, num_blocks = block_info
        if clean.startswith(('attn_pool.', 'fc_norm.', 'norm.', 'head_norm.')):
            return num_blocks + 1, 1.0
        if clean.startswith(('stem.', 'patch_embed.', 'pos_embed', 'cls_token', 'reg_token', 'storage_tokens', 'rope', 'norm_pre.')):
            return 0, layer_decay ** (num_blocks + 1)
        if arch_kind == 'vit' and clean.startswith('blocks.'):
            idx = int(clean.split('.')[1])
            return idx + 1, layer_decay ** (num_blocks - idx)
        if arch_kind == 'convnext' and clean.startswith('stages.'):
            idx = int(clean.split('.')[1])
            return idx + 1, layer_decay ** (num_blocks - idx)
        return num_blocks, layer_decay
    return 1, 1.0


def build_lp_param_groups(model: nn.Module, lr: float = 1e-3, weight_decay: float = WEIGHT_DECAY):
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
        groups.append({'params': decay_params, 'lr': lr, 'weight_decay': weight_decay, 'is_head': True})
    if no_decay_params:
        groups.append({'params': no_decay_params, 'lr': lr, 'weight_decay': 0.0, 'is_head': True})
    return groups


def build_llrd_param_groups(
    model: nn.Module,
    base_lr: float,
    head_lr: float | None = None,
    weight_decay: float = WEIGHT_DECAY,
    layer_decay: float = 0.80,
    head_lr_mult: float = 10.0,
):
    eff_head_mult = (float(head_lr) / max(1e-12, float(base_lr))) if head_lr is not None else float(head_lr_mult)
    num_blocks = _get_num_blocks(model)
    groups: dict[tuple[Any, float], dict[str, Any]] = {}
    for name, p in model.named_parameters():
        p.requires_grad_(True)
        depth_id, lr_scale = _get_layer_depth_info(
            name, num_blocks, layer_decay=layer_decay, head_lr_mult=eff_head_mult
        )
        is_no_decay = (p.ndim <= 1) or any(kw in name for kw in NO_DECAY_KEYWORDS)
        wd = 0.0 if is_no_decay else weight_decay
        key = (depth_id, wd)
        if key not in groups:
            groups[key] = {
                'params': [],
                'lr': base_lr * lr_scale,
                'weight_decay': wd,
                'is_head': (depth_id == 'head'),
            }
        groups[key]['params'].append(p)
    return list(groups.values())


def create_adamw(param_groups):
    if device.type == 'cuda':
        try:
            return optim.AdamW(param_groups, fused=True)
        except (TypeError, RuntimeError):
            pass
    return optim.AdamW(param_groups)


def _sync_optimizer_channels_last(optimizer, model: nn.Module) -> None:
    if not getattr(model, '_use_channels_last', False):
        return
    for state in optimizer.state.values():
        for k, v in state.items():
            if torch.is_tensor(v) and v.ndim == 4:
                state[k] = v.to(memory_format=torch.channels_last)


class ForeachWarmupEMA:
    """Spec Section 4.3: Warmup-enabled EMA avoiding initial-weight stagnation on short FT."""

    def __init__(self, model: nn.Module, max_decay: float = EMA_MAX_DECAY):
        self.ema = copy.deepcopy(model).eval()
        if hasattr(self.ema, 'set_grad_checkpointing'):
            self.ema.set_grad_checkpointing(False)
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.max_decay = float(max_decay)
        self.steps = 0

    def set_img_size(self, img_size: int) -> None:
        if hasattr(self.ema, 'set_img_size'):
            self.ema.set_img_size(int(img_size))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.steps += 1
        decay = min(self.max_decay, (1.0 + self.steps) / (10.0 + self.steps))
        ema_params = [p for p in self.ema.parameters() if p.dtype.is_floating_point]
        src_params = [p for p in model.parameters() if p.dtype.is_floating_point]
        if ema_params:
            try:
                torch._foreach_lerp_(ema_params, src_params, 1.0 - decay)
            except RuntimeError:
                for ep, sp in zip(ema_params, src_params):
                    ep.mul_(decay).add_(sp.detach(), alpha=1.0 - decay)
        for eb, sb in zip(self.ema.buffers(), model.buffers()):
            if eb.shape == sb.shape and eb.dtype == sb.dtype:
                eb.copy_(sb)


# ==============================================================================
# Mixup / CutMix, Schedule, Training Loop & Raw Logit TTA Extraction
# ==============================================================================

def calculate_accuracy(y_pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    top_pred = y_pred.argmax(1, keepdim=True)
    correct = top_pred.eq(y.view_as(top_pred)).sum()
    return correct.float() / y.shape[0]


def mixup_data(x: torch.Tensor, y: torch.Tensor, alpha: float = 0.2):
    lam = float(np.random.beta(alpha, alpha)) if alpha > 0 else 1.0
    index = torch.randperm(x.size(0), device=x.device)
    mixed_x = lam * x + (1.0 - lam) * x[index, :]
    return mixed_x, y, y[index], lam


def cutmix_data(x: torch.Tensor, y: torch.Tensor, alpha: float = 1.0):
    lam = float(np.random.beta(alpha, alpha)) if alpha > 0 else 1.0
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


def mixup_cutmix_data(x: torch.Tensor, y: torch.Tensor, mixup_alpha: float = 0.2, cutmix_alpha: float = 1.0, switch_prob: float = 0.5):
    if cutmix_alpha > 0 and (mixup_alpha <= 0 or random.random() < switch_prob):
        return cutmix_data(x, y, alpha=cutmix_alpha)
    if mixup_alpha > 0:
        return mixup_data(x, y, alpha=mixup_alpha)
    return x, y, y, 1.0


def mixup_criterion(criterion, pred, y_a, y_b, lam: float):
    return lam * criterion(pred, y_a) + (1.0 - lam) * criterion(pred, y_b)


def create_warmup_cosine_step_scheduler(optimizer, total_steps: int, warmup_steps: int, min_lr_ratio: float = 0.01):
    total_steps = max(1, int(total_steps))
    warmup_steps = max(0, min(int(warmup_steps), total_steps))

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        denom = max(1, total_steps - warmup_steps)
        progress = min(1.0, float(step - warmup_steps) / float(denom))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def build_schedule_entries(
    spec: dict[str, Any],
    unified_224: bool = False,
    clean_tail_override: float = -1.0,
    p_mix_override: float = -1.0,
) -> list[dict[str, Any]]:
    """Build ordered epoch schedule entries supporting fractional Clean-Tail (e.g. ConvNeXt 1.5 Ep)."""
    entries: list[dict[str, Any]] = []
    main_res = TRAIN_IMAGE_SIZE
    hires_res = TRAIN_IMAGE_SIZE if unified_224 else int(spec['hires_size'])
    p_mix = float(spec['p_mix']) if p_mix_override < 0.0 else float(p_mix_override)
    tail_224 = float(spec['tail_224_epochs']) if clean_tail_override < 0.0 else float(clean_tail_override)
    tail_hires = float(spec['tail_hires_epochs'])

    ep_counter = 0
    for _ in range(int(spec['lp_epochs'])):
        ep_counter += 1
        entries.append({
            'ep_idx': ep_counter,
            'stage': 'lp',
            'transform_phase': 'lp',
            'img_size': main_res,
            'fraction': 1.0,
            'p_mix': 0.0,
            'mixup_alpha': 0.0,
            'cutmix_alpha': 0.0,
            'label_smoothing': float(spec['ls_main']),
            'keep_eval_backbone': True,
            'is_tail': False,
        })

    for _ in range(int(spec['ft_epochs'])):
        ep_counter += 1
        entries.append({
            'ep_idx': ep_counter,
            'stage': 'ft_main',
            'transform_phase': 'ft_main',
            'img_size': main_res,
            'fraction': 1.0,
            'p_mix': p_mix,
            'mixup_alpha': float(spec['mixup_alpha']),
            'cutmix_alpha': float(spec['cutmix_alpha']),
            'label_smoothing': float(spec['ls_main']),
            'keep_eval_backbone': False,
            'is_tail': False,
        })

    def _add_tail_epochs(dur: float, res: int, save_tag: str | None = None):
        nonlocal ep_counter
        rem = float(dur)
        while rem > 1e-6:
            frac = min(1.0, rem)
            ep_counter += 1
            is_last_of_block = (rem - frac <= 1e-6)
            entries.append({
                'ep_idx': ep_counter,
                'stage': 'clean_tail',
                'transform_phase': 'clean_tail',
                'img_size': int(res),
                'fraction': round(frac, 4),
                'p_mix': 0.0,
                'mixup_alpha': 0.0,
                'cutmix_alpha': 0.0,
                'label_smoothing': float(spec['ls_tail']),
                'keep_eval_backbone': False,
                'is_tail': True,
                'save_tag': save_tag if is_last_of_block else None,
            })
            rem -= frac

    _add_tail_epochs(tail_224, main_res, save_tag='pre_hires')
    _add_tail_epochs(tail_hires, hires_res, save_tag='final')
    return entries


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


def _format_input_for_model(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if getattr(model, '_use_channels_last', False) and x.ndim == 4:
        return x.contiguous(memory_format=torch.channels_last)
    return x


def train_epoch_loader(
    model: nn.Module,
    loader: DataLoader,
    batch_size: int,
    image_size: int,
    optimizer,
    criterion,
    scaler,
    model_profile: str,
    scheduler=None,
    ema: ForeachWarmupEMA | None = None,
    p_mix: float = 0.0,
    mixup_alpha: float = 0.2,
    cutmix_alpha: float = 1.0,
    max_grad_norm: float = 1.0,
    keep_eval_backbone: bool = False,
    desc: str = 'Train',
    forward_fn=None,
    initial_grad_ckpt: bool = False,
) -> tuple[float, float, int, int, bool]:
    if keep_eval_backbone:
        _set_lp_train_mode(model)
    else:
        model.train()

    if hasattr(model, 'set_img_size'):
        model.set_img_size(image_size)
    call_model = model if forward_fn is None else forward_fn

    cache_key = (f'{model_profile}_lp' if keep_eval_backbone else str(model_profile), int(image_size))
    cur_mb = min(int(batch_size), int(_OOM_SAFE_MB_CACHE.get(cache_key, batch_size)))
    gc_enabled = bool(initial_grad_ckpt)
    if _OOM_SAFE_GC_CACHE.get(cache_key) and (not keep_eval_backbone) and hasattr(model, 'set_grad_checkpointing'):
        model.set_grad_checkpointing(True)
        gc_enabled = True

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    scaler_enabled = scaler.is_enabled()
    optimizer.zero_grad(set_to_none=True)

    num_groups = max(1, len(loader))
    use_bar = (not ARGS.no_tqdm) and sys.stdout.isatty()
    iterator = tqdm(loader, total=num_groups, desc=desc, leave=False, mininterval=5.0) if use_bar else loader
    log_interval = max(1, num_groups // 8)

    total_loss = 0.0
    total_correct = 0.0
    total_samples = 0

    def _run_group_microbatches(x_cpu: torch.Tensor, y_cpu: torch.Tensor, mb: int):
        group_len = int(x_cpu.size(0))
        g_loss = 0.0
        g_correct = 0.0
        for sub_start in range(0, group_len, mb):
            x_sub = x_cpu[sub_start:sub_start + mb].to(device, non_blocking=True)
            y_sub = y_cpu[sub_start:sub_start + mb].to(device, non_blocking=True)
            sub_len = int(x_sub.size(0))
            x_mixed = x_in = y_pred = loss = acc = scaled_loss = None
            try:
                use_mix = (p_mix > 0.0) and (sub_len >= 2) and (mixup_alpha > 0.0 or cutmix_alpha > 0.0) and (random.random() < p_mix)
                if use_mix:
                    x_mixed, y_a, y_b, lam = mixup_cutmix_data(
                        x_sub, y_sub, mixup_alpha=mixup_alpha, cutmix_alpha=cutmix_alpha, switch_prob=0.5
                    )
                    x_in = _format_input_for_model(model, x_mixed)
                    with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
                        y_pred = call_model(x_in)
                        loss = mixup_criterion(criterion, y_pred, y_a, y_b, lam)
                    acc = lam * calculate_accuracy(y_pred, y_a) + (1.0 - lam) * calculate_accuracy(y_pred, y_b)
                else:
                    x_in = _format_input_for_model(model, x_sub)
                    with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
                        y_pred = call_model(x_in)
                        loss = criterion(y_pred, y_sub)
                    acc = calculate_accuracy(y_pred, y_sub)

                scaled_loss = loss * (float(sub_len) / float(group_len))
                if scaler_enabled:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                g_loss += float(loss.detach().float().item()) * sub_len
                g_correct += float(acc.detach().float().item()) * sub_len
            finally:
                del x_sub, y_sub, x_mixed, x_in, y_pred, loss, acc, scaled_loss
        return g_loss, g_correct, group_len

    for group_idx, (x_cpu, y_cpu) in enumerate(iterator):
        while True:
            optimizer.zero_grad(set_to_none=True)
            try:
                g_loss, g_correct, g_count = _run_group_microbatches(x_cpu, y_cpu, cur_mb)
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
                if cur_mb > 4:
                    next_mb = max(4, cur_mb // 2)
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

        total_loss += g_loss
        total_correct += g_correct
        total_samples += g_count

        if use_bar and hasattr(iterator, 'set_postfix') and ((group_idx + 1) % 20 == 0 or (group_idx + 1) == num_groups):
            avg_l = total_loss / max(1, total_samples)
            avg_a = (total_correct / max(1, total_samples)) * 100.0
            iterator.set_postfix(loss=f'{avg_l:.3f}', acc=f'{avg_a:.2f}%')
        elif (not use_bar) and ((group_idx + 1) % log_interval == 0 or (group_idx + 1) == num_groups):
            avg_l = total_loss / max(1, total_samples)
            avg_a = (total_correct / max(1, total_samples)) * 100.0
            pct = (group_idx + 1) * 100.0 / num_groups
            print(f'  [{desc}] {group_idx + 1}/{num_groups} ({pct:.0f}%) | loss={avg_l:.3f} | acc={avg_a:.2f}%', flush=True)

    avg_loss = total_loss / max(1, total_samples)
    avg_acc = total_correct / max(1, total_samples)
    eff_ga = max(1, math.ceil(EFFECTIVE_BATCH_SIZE / max(1, cur_mb)))
    return avg_loss, avg_acc, cur_mb, eff_ga, gc_enabled


def _run_eval_oom_safe(fn, initial_bs: int, image_size: int):
    bs = min(int(initial_bs), int(_OOM_SAFE_EVAL_BS_CACHE.get(int(image_size), initial_bs)))
    while True:
        try:
            return fn(bs)
        except Exception as exc:
            if (not _is_cuda_oom(exc)) or bs <= 8:
                raise
            next_bs = max(8, bs // 2)
            _OOM_SAFE_EVAL_BS_CACHE[int(image_size)] = next_bs
            print(
                f'[Auto-Backoff] Eval CUDA OOM at {image_size}px, eval_bs={bs}; retrying with eval_bs={next_bs}',
                flush=True,
            )
            clear_cuda_memory()
            bs = next_bs


def evaluate_model_loader(
    model: nn.Module,
    images_uint8: np.ndarray,
    targets: list[int],
    indices: list[int],
    norm: tuple[tuple[float, float, float], tuple[float, float, float]],
    image_size: int,
    batch_size: int,
    num_workers: int,
) -> tuple[float, float, float, int]:
    model.eval()
    if hasattr(model, 'set_img_size'):
        model.set_img_size(int(image_size))
    eval_tf = build_transforms('eval', mean=norm[0], std=norm[1])

    def _run(bs: int):
        loader = make_cifar_dataloader(images_uint8, targets, indices, eval_tf, batch_size=bs, shuffle=False, num_workers=num_workers)
        logits_parts = []
        y_parts = []
        with torch.inference_mode():
            for x_cpu, y_cpu in loader:
                x = _format_input_for_model(model, x_cpu.to(device, non_blocking=True))
                with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
                    logits = model(x)
                logits_parts.append(logits.float().cpu())
                y_parts.append(y_cpu)
        all_logits = torch.cat(logits_parts, dim=0)
        all_y = torch.cat(y_parts, dim=0).long()
        nll = float(F.cross_entropy(all_logits, all_y).item())
        preds = all_logits.argmax(dim=-1)
        correct = int((preds == all_y).sum().item())
        acc = float(correct / max(1, len(all_y)))
        errs = int(len(all_y) - correct)
        return nll, acc, float(all_logits.std().item()), errs

    return _run_eval_oom_safe(_run, batch_size, image_size)


def _compute_scale_sizes(base_size: int, patch_size: int | None) -> tuple[int, int]:
    if base_size == 336 and patch_size == 14:
        return 308, 364
    if base_size == 384 and patch_size == 16:
        return 352, 416
    if base_size == 224 and patch_size == 14:
        return 196, 252
    if base_size == 224 and patch_size == 16:
        return 192, 256
    step = patch_size if patch_size else 32
    down = max(step * 4, int(round((base_size * 0.91) / step)) * step)
    up = int(round((base_size * 1.09) / step)) * step
    return down, up


def extract_raw_logits_views(
    model: nn.Module,
    images_uint8: np.ndarray,
    targets: list[int],
    indices: list[int],
    norm: tuple[tuple[float, float, float], tuple[float, float, float]],
    image_size: int,
    views: tuple[str, ...] = ('orig', 'hflip'),
    patch_size: int | None = None,
    batch_size: int | None = None,
    num_workers: int = 0,
) -> dict[str, torch.Tensor]:
    """
    Extract raw CPU float32 logits for requested TTA views at `image_size`.
    Supported views: 'orig', 'hflip', 'scale_down', 'scale_down_hflip', 'scale_up', 'scale_up_hflip'.
    """
    model.eval()
    eval_tf = build_transforms('eval', mean=norm[0], std=norm[1])
    init_bs = batch_size or get_eval_batch_size(image_size)
    down_sz, up_sz = _compute_scale_sizes(image_size, patch_size)

    def _run(bs: int) -> dict[str, torch.Tensor]:
        loader = make_cifar_dataloader(images_uint8, targets, indices, eval_tf, batch_size=bs, shuffle=False, num_workers=num_workers)
        buckets: dict[str, list[torch.Tensor]] = {v: [] for v in views}
        with torch.inference_mode():
            for x_cpu, _ in loader:
                x_base = x_cpu.to(device, non_blocking=True)
                for v in views:
                    if v == 'orig':
                        if hasattr(model, 'set_img_size'):
                            model.set_img_size(image_size)
                        x_v = x_base
                    elif v == 'hflip':
                        if hasattr(model, 'set_img_size'):
                            model.set_img_size(image_size)
                        x_v = torch.flip(x_base, dims=[3])
                    elif v == 'scale_down':
                        if hasattr(model, 'set_img_size'):
                            model.set_img_size(down_sz)
                        x_v = x_base
                    elif v == 'scale_down_hflip':
                        if hasattr(model, 'set_img_size'):
                            model.set_img_size(down_sz)
                        x_v = torch.flip(x_base, dims=[3])
                    elif v == 'scale_up':
                        if hasattr(model, 'set_img_size'):
                            model.set_img_size(up_sz)
                        x_v = x_base
                    elif v == 'scale_up_hflip':
                        if hasattr(model, 'set_img_size'):
                            model.set_img_size(up_sz)
                        x_v = torch.flip(x_base, dims=[3])
                    else:
                        raise ValueError(f'Unknown TTA view: {v}')

                    x_in = _format_input_for_model(model, x_v)
                    with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
                        lg = model(x_in)
                    buckets[v].append(lg.float().cpu())

        if hasattr(model, 'set_img_size'):
            model.set_img_size(image_size)

        out: dict[str, torch.Tensor] = {v: torch.cat(parts, dim=0) for v, parts in buckets.items()}
        if 'orig' in out:
            out['logits_1v'] = out['orig']
        if 'orig' in out and 'hflip' in out:
            out['logits_2v'] = 0.5 * (out['orig'] + out['hflip'])
        if all(k in out for k in ('orig', 'hflip', 'scale_down', 'scale_down_hflip', 'scale_up', 'scale_up_hflip')):
            out['logits_6v'] = (
                out['orig'] + out['hflip'] + out['scale_down'] + out['scale_down_hflip']
                + out['scale_up'] + out['scale_up_hflip']
            ) / 6.0
        return out

    return _run_eval_oom_safe(_run, init_bs, image_size)


def epoch_time(start_time: float, end_time: float) -> tuple[int, int]:
    elapsed = end_time - start_time
    mins = int(elapsed / 60)
    secs = int(elapsed - mins * 60)
    return mins, secs


# ==============================================================================
# Embedded Spec Section 4.6 Nested CV Helpers (Zero External File Dependency)
# ==============================================================================

def _fit_temperature_np(logits: np.ndarray, y: np.ndarray, bounds=(0.3, 3.0)) -> float:
    logits_f = logits.astype(np.float64)
    y_i = y.astype(np.int64)
    row_idx = np.arange(len(y_i))
    lo, hi = float(bounds[0]), float(bounds[1])

    def _lsm(arr: np.ndarray) -> np.ndarray:
        if scipy_log_softmax is not None:
            return scipy_log_softmax(arr, axis=-1)
        m = np.max(arr, axis=-1, keepdims=True)
        shifted = arr - m
        return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))

    def nll(t_val: float) -> float:
        lp = _lsm(logits_f / t_val)
        return -float(np.mean(lp[row_idx, y_i]))

    if scipy_minimize is not None:
        res = scipy_minimize(lambda t: nll(float(t[0])), x0=[min(max(1.0, lo), hi)], bounds=[(lo, hi)], method='L-BFGS-B')
        return float(np.clip(res.x[0], lo, hi))

    grid = np.linspace(lo, hi, 41)
    best_t = float(min(grid, key=lambda t: nll(float(t))))
    a = max(lo, best_t - 0.15)
    b = min(hi, best_t + 0.15)
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc, fd = nll(c), nll(d)
    for _ in range(36):
        if abs(b - a) < 1e-6:
            break
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = nll(c)
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = nll(d)
    return float(min((a, b, 0.5 * (a + b), lo, hi, best_t), key=nll))


def _log_softmax_np(arr: np.ndarray) -> np.ndarray:
    if scipy_log_softmax is not None:
        return scipy_log_softmax(arr, axis=-1)
    m = np.max(arr, axis=-1, keepdims=True)
    shifted = arr - m
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def evaluate_ensemble_nested_cv_local(
    model_logits: dict[str, np.ndarray],
    y: np.ndarray,
    fusion: str = 'log_prob',
    n_splits: int = 5,
    seed: int = CV_SEED,
    temp_bounds: tuple[float, float] = (0.3, 3.0),
    weight_bounds: tuple[float, float] = (0.0, 0.85),
    reg_lambda: float = 1e-4,
    return_oof_preds: bool = False,
) -> dict[str, Any]:
    names = list(model_logits.keys())
    m_count = len(names)
    y_np = np.asarray(y, dtype=np.int64)
    n_samples = len(y_np)
    n_classes = int(model_logits[names[0]].shape[1])

    u = 1.0 / max(1, m_count)
    eff_min = max(0.0, min(float(weight_bounds[0]), u))
    eff_max = min(1.0, max(float(weight_bounds[1]), u))
    if eff_min > eff_max:
        eff_min, eff_max = u, u

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_ens_lp = np.zeros((n_samples, n_classes), dtype=np.float64)
    fold_weights, fold_temps = [], []

    for tr_idx, va_idx in skf.split(np.zeros(n_samples), y_np):
        y_tr = y_np[tr_idx]
        tr_rows = np.arange(len(tr_idx))
        temps = [_fit_temperature_np(model_logits[n][tr_idx], y_tr, bounds=temp_bounds) for n in names]
        tr_lps = [_log_softmax_np(model_logits[n][tr_idx].astype(np.float64) / t) for n, t in zip(names, temps)]
        va_lps = [_log_softmax_np(model_logits[n][va_idx].astype(np.float64) / t) for n, t in zip(names, temps)]

        if m_count == 1:
            w_opt = np.array([1.0], dtype=np.float64)
        elif scipy_minimize is not None:
            tr_probs = [np.exp(lp) for lp in tr_lps] if fusion == 'prob' else None

            def obj(w):
                wn = w / np.sum(w)
                if fusion == 'log_prob':
                    comb = sum(wi * lp for wi, lp in zip(wn, tr_lps))
                    comb_lp = _log_softmax_np(comb)
                else:
                    assert tr_probs is not None
                    comb_p = sum(wi * p for wi, p in zip(wn, tr_probs))
                    comb_lp = np.log(np.clip(comb_p, 1e-12, 1.0))
                nll = -float(np.mean(comb_lp[tr_rows, y_tr]))
                reg = float(reg_lambda) * float(np.sum((wn - 1.0 / m_count) ** 2))
                return nll + reg

            res = scipy_minimize(
                obj,
                x0=np.ones(m_count, dtype=np.float64) / m_count,
                bounds=[(eff_min, eff_max)] * m_count,
                constraints={'type': 'eq', 'fun': lambda w: float(np.sum(w)) - 1.0},
                method='SLSQP',
                options={'maxiter': 200, 'ftol': 1e-9},
            )
            w_opt = np.clip(np.asarray(res.x, dtype=np.float64), eff_min, eff_max)
            w_opt = w_opt / np.sum(w_opt) if np.sum(w_opt) > 0 else np.ones(m_count, dtype=np.float64) / m_count
        else:
            # Pure-numpy pairwise coordinate descent fallback
            w_opt = np.ones(m_count, dtype=np.float64) / m_count
            tr_probs = [np.exp(lp) for lp in tr_lps] if fusion == 'prob' else None

            def _obj_np(w_vec: np.ndarray) -> float:
                if fusion == 'log_prob':
                    comb = sum(wi * lp for wi, lp in zip(w_vec, tr_lps))
                    clp = _log_softmax_np(comb)
                else:
                    assert tr_probs is not None
                    comb_p = sum(wi * p for wi, p in zip(w_vec, tr_probs))
                    clp = np.log(np.clip(comb_p, 1e-12, 1.0))
                return -float(np.mean(clp[tr_rows, y_tr])) + float(reg_lambda) * float(np.sum((w_vec - 1.0 / m_count) ** 2))

            best_val = _obj_np(w_opt)
            for step in (0.25, 0.10, 0.05, 0.02, 0.01, 0.002):
                improved = True
                while improved:
                    improved = False
                    for i in range(m_count):
                        for j in range(m_count):
                            if i == j:
                                continue
                            md = min(eff_max - w_opt[i], w_opt[j] - eff_min)
                            if md <= 1e-9:
                                continue
                            delta = min(step, md)
                            cand = w_opt.copy()
                            cand[i] += delta
                            cand[j] -= delta
                            cand = cand / np.sum(cand)
                            val = _obj_np(cand)
                            if val < best_val - 1e-9:
                                w_opt = cand
                                best_val = val
                                improved = True

        fold_weights.append(w_opt.tolist())
        fold_temps.append([float(t) for t in temps])

        if fusion == 'log_prob':
            comb_va = sum(wi * lp for wi, lp in zip(w_opt, va_lps))
            oof_ens_lp[va_idx] = _log_softmax_np(comb_va)
        else:
            comb_va_p = sum(wi * np.exp(lp) for wi, lp in zip(w_opt, va_lps))
            oof_ens_lp[va_idx] = np.log(np.clip(comb_va_p, 1e-12, 1.0))

    preds = oof_ens_lp.argmax(axis=-1)
    oof_nll = float(-np.mean(oof_ens_lp[np.arange(n_samples), y_np]))
    oof_acc = float(np.mean(preds == y_np))
    oof_err = int(np.sum(preds != y_np))
    mean_w = np.mean(np.asarray(fold_weights, dtype=np.float64), axis=0)
    mean_w = mean_w / np.sum(mean_w)
    mean_t = np.mean(np.asarray(fold_temps, dtype=np.float64), axis=0)

    out = {
        'fusion': fusion,
        'nll': oof_nll,
        'acc': oof_acc,
        'errors': oof_err,
        'total': n_samples,
        'mean_weights': {n: round(float(w), 6) for n, w in zip(names, mean_w.tolist())},
        'mean_temps': {n: round(float(t), 4) for n, t in zip(names, mean_t.tolist())},
    }
    if return_oof_preds:
        out['oof_preds'] = preds
    return out


def compute_error_jaccard_local(preds_a: np.ndarray, preds_b: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    pa = np.asarray(preds_a, dtype=np.int64)
    pb = np.asarray(preds_b, dtype=np.int64)
    yt = np.asarray(y, dtype=np.int64)
    ea = (pa != yt)
    eb = (pb != yt)
    inter = int(np.sum(ea & eb))
    union = int(np.sum(ea | eb))
    jacc = float(inter / union) if union > 0 else 0.0
    return {
        'err_a': int(np.sum(ea)),
        'err_b': int(np.sum(eb)),
        'intersection': inter,
        'union': union,
        'jaccard': round(jacc, 6),
    }


def compute_mcnemar_exact_local(preds_a: np.ndarray, preds_b: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    pa = np.asarray(preds_a, dtype=np.int64)
    pb = np.asarray(preds_b, dtype=np.int64)
    yt = np.asarray(y, dtype=np.int64)
    ca = (pa == yt)
    cb = (pb == yt)
    n01 = int(np.sum(ca & (~cb)))
    n10 = int(np.sum((~ca) & cb))
    n_disc = n01 + n10
    if n_disc == 0:
        p_val = 1.0
    else:
        k_min = min(n01, n10)
        tail = sum(math.comb(n_disc, k) for k in range(k_min + 1)) * (0.5 ** n_disc)
        p_val = min(1.0, 2.0 * tail)
    return {
        'n01': n01,
        'n10': n10,
        'discordant': n_disc,
        'p_value': float(p_val),
    }


# ==============================================================================
# Plotting Helpers
# ==============================================================================

def normalize_image(image: torch.Tensor) -> torch.Tensor:
    image = image.clone()
    image_min = image.min()
    image_max = image.max()
    image.clamp_(min=image_min, max=image_max)
    image.add_(-image_min).div_(image_max - image_min + 1e-5)
    return image


def save_val_curves_plot(histories: dict[str, dict[str, Any]], out_path: str) -> None:
    if not histories:
        return
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for label, hist_obj in histories.items():
        hist = hist_obj.get('history', hist_obj)
        vloss = hist.get('valid_loss', [])
        vacc = hist.get('valid_acc', [])
        if not vloss:
            continue
        epochs_x = range(1, len(vloss) + 1)
        axes[0].plot(epochs_x, vloss, marker='o', label=label)
        axes[1].plot(epochs_x, [a * 100.0 for a in vacc], marker='o', label=label)
    axes[0].set_title('Valid NLL')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('NLL Loss')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    axes[1].set_title('Valid Acc %')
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
# Core Unified Schedule-Driven Trainer (Single Split or Full 50k)
# ==============================================================================

def train_v5_run(
    spec: dict[str, Any],
    train_data: dict[str, Any],
    train_indices: list[int],
    val_indices: list[int] | None,
    run_id: str,
    tracker: StatusTracker,
    status_phase: str,
    lr_override: float | None = None,
    llrd_override: float | None = None,
    drop_path_override: float | None = None,
    p_mix_override: float | None = None,
    seed_override: int | None = None,
) -> dict[str, Any]:
    """
    Unified schedule-driven v5 trainer supporting:
    - LP-Warmup + FT-main + Clean-Tail (including fractional epochs & dedicated tail LR)
    - Validation checkpoint selection primarily by lowest Val NLL
    - Full-50k training when val_indices is None
    - Atomic per-epoch resume with mmap + low-RAM optimizer restore
    """
    images_uint8 = train_data['images']
    targets = train_data['targets']
    key = spec['key']
    short_name = spec['short_name']

    eff_lr = float(spec['lr'] if lr_override is None else lr_override)
    eff_head_lr = float(spec['head_lr'])
    eff_llrd = float(spec['layer_decay'] if llrd_override is None else llrd_override)
    eff_dp = float(spec['drop_path'] if drop_path_override is None else drop_path_override)
    eff_p_mix = float(spec['p_mix'] if p_mix_override is None else p_mix_override)
    eff_seed = int(spec['seed'] if seed_override is None else seed_override)

    schedule = build_schedule_entries(
        spec,
        unified_224=ARGS.unified_224,
        clean_tail_override=ARGS.clean_tail_epochs,
        p_mix_override=eff_p_mix if ARGS.p_mix < 0.0 else ARGS.p_mix,
    )
    total_ep = len(schedule)
    final_res = int(schedule[-1]['img_size'])
    norm = resolve_norm_for_spec(spec, images_uint8, train_indices)
    norm_list = normalize_norm_list(norm)

    best_path = os.path.join(CKPT_DIR, f'{run_id}_best.pt')
    pre_hires_path = os.path.join(CKPT_DIR, f'{run_id}_pre_hires.pt')
    final_path = os.path.join(CKPT_DIR, f'{run_id}_final.pt')
    hist_path = os.path.join(CKPT_DIR, f'{run_id}_history.json')
    resume_name = f'{run_id}_resume.pt'

    cfg_sig = {
        'timm_name': spec['timm_name'],
        'norm': norm_list,
        'lr': eff_lr,
        'head_lr': eff_head_lr,
        'llrd': eff_llrd,
        'drop_path': eff_dp,
        'p_mix': schedule[min(1, len(schedule) - 1)]['p_mix'],
        'final_res': final_res,
        'total_ep': total_ep,
        'n_train': len(train_indices),
        'n_val': len(val_indices) if val_indices is not None else 0,
    }

    target_done_ckpt = final_path if val_indices is None else best_path
    if (not FORCE_RETRAIN) and os.path.isfile(target_done_ckpt) and os.path.isfile(hist_path):
        try:
            with open(hist_path, 'r', encoding='utf-8') as f:
                saved_meta = json.load(f)
            if saved_meta.get('config_sig') == cfg_sig:
                print(
                    f'[Skip] {run_id}: saved weights & matching history found '
                    f'(Best Val NLL={saved_meta.get("best_valid_loss")}, Acc={saved_meta.get("best_valid_acc")})',
                    flush=True,
                )
                return saved_meta
            print(f'[Retrain] {run_id}: config changed; retraining from scratch.', flush=True)
        except Exception:
            pass

    clear_cuda_memory()
    num_workers = resolve_num_workers()
    tracker.update(phase=status_phase, current_model=short_name, current_epoch=0, total_epochs=total_ep)

    model = forward_model = ema = optimizer = scheduler = scaler = None
    lp_optimizer = lp_scheduler = lp_scaler = None

    try:
        set_seed(eff_seed)
        model_profile = spec['model_profile']
        history: dict[str, list[Any]] = {
            'train_loss': [],
            'train_acc': [],
            'valid_loss': [],
            'valid_acc': [],
            'epoch_res': [],
            'epoch_stage': [],
        }
        best_valid_loss = float('inf')
        best_valid_acc = 0.0
        best_epoch = 0
        best_img_size = int(final_res)
        start_idx = 0
        in_tail_phase = False
        resume_ckpt = None

        resume_path = None if FORCE_RETRAIN else find_resume_checkpoint(resume_name)
        if resume_path is not None:
            sz_gb = os.path.getsize(resume_path) / (1024 ** 3)
            print(f'[Resume] Loading {os.path.basename(resume_path)} ({sz_gb:.2f} GB, mmap=True)...', flush=True)
            cand = load_checkpoint_safe(resume_path, map_location='cpu', weights_only=False, mmap=True)
            if cand.get('config_sig') == cfg_sig:
                resume_ckpt = cand
            else:
                print(f'[Resume Ignore] {os.path.basename(resume_path)}: config mismatch; starting fresh.', flush=True)
                cand.clear()
                del cand
                gc.collect()

        if resume_ckpt is not None:
            sd = resume_ckpt.pop('model')
            init_img_size = _infer_checkpoint_init_img_size(sd, spec['patch_size'], TRAIN_IMAGE_SIZE)
            model = build_model_from_spec(spec, init_img_size=init_img_size, drop_path_rate=eff_dp, grad_checkpointing=False)
            load_state_dict_compat(model, sd)
            del sd
            gc.collect()
            history = resume_ckpt['history']
            best_valid_loss = float(resume_ckpt.get('best_valid_loss', float('inf')))
            best_valid_acc = float(resume_ckpt.get('best_valid_acc', 0.0))
            best_epoch = int(resume_ckpt.get('best_epoch', 0))
            best_img_size = int(resume_ckpt.get('best_img_size', final_res))
            start_idx = int(resume_ckpt.get('next_schedule_idx', 0))
            in_tail_phase = bool(resume_ckpt.get('in_tail_phase', False))
            print(
                f'[Resume] {run_id}: resuming at Epoch {start_idx + 1}/{total_ep} '
                f'(Best NLL={best_valid_loss:.4f}, Acc={best_valid_acc*100:.2f}%)',
                flush=True,
            )
        else:
            model = build_model_from_spec(spec, init_img_size=TRAIN_IMAGE_SIZE, drop_path_rate=eff_dp, grad_checkpointing=False)

        n_params = sum(p.numel() for p in model.parameters())
        print(
            f'=== {run_id} Ready: {spec["name"]} | params={n_params:,} | lr={eff_lr:.1e}/head={eff_head_lr:.1e} '
            f'| llrd={eff_llrd} | dp={eff_dp} | p_mix={eff_p_mix} | res={TRAIN_IMAGE_SIZE}->{final_res}px '
            f'| train={len(train_indices)} | val={len(val_indices) if val_indices is not None else 0} | workers={num_workers} ===',
            flush=True,
        )

        # Count main-FT + tail steps for scheduler planning
        n_lp_entries = sum(1 for e in schedule if e['stage'] == 'lp')
        has_separate_tail_lr = (spec.get('tail_lr') is not None)
        ft_entries = [
            e for e in schedule
            if e['stage'] != 'lp' and not (has_separate_tail_lr and e['is_tail'])
        ]
        tail_entries = [
            e for e in schedule
            if has_separate_tail_lr and e['is_tail']
        ]

        def _count_steps(entries_list: list[dict[str, Any]]) -> int:
            tot = 0
            for e in entries_list:
                n_s = max(1, int(round(len(train_indices) * float(e['fraction']))))
                tot += math.ceil(n_s / EFFECTIVE_BATCH_SIZE)
            return max(1, tot)

        # Run LP entries first if not yet past LP
        lp_idx = 0
        while start_idx < total_ep and schedule[start_idx]['stage'] == 'lp':
            entry = schedule[start_idx]
            ep_num = entry['ep_idx']
            tracker.update(current_epoch=ep_num, total_epochs=total_ep)
            ep_start = time.monotonic()
            if device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(device)
            if hasattr(model, 'set_grad_checkpointing'):
                model.set_grad_checkpointing(False)

            if lp_optimizer is None:
                lp_groups = build_lp_param_groups(model, lr=float(spec['lp_lr']), weight_decay=WEIGHT_DECAY)
                lp_optimizer = create_adamw(lp_groups)
                lp_steps = _count_steps([e for e in schedule if e['stage'] == 'lp'])
                lp_scheduler = create_warmup_cosine_step_scheduler(
                    lp_optimizer, total_steps=lp_steps, warmup_steps=max(1, int(lp_steps * 0.1)), min_lr_ratio=0.1
                )
                lp_scaler = torch.amp.GradScaler('cuda', enabled=use_scaler)

            lp_mb = get_lp_batch_size(entry['img_size'], model_profile=model_profile)
            ep_tf = build_transforms(entry['transform_phase'], mean=norm[0], std=norm[1])
            ep_indices = list(train_indices)
            ep_loader = make_cifar_dataloader(
                images_uint8, targets, ep_indices, ep_tf,
                batch_size=EFFECTIVE_BATCH_SIZE, shuffle=True, num_workers=num_workers,
            )
            crit = nn.CrossEntropyLoss(label_smoothing=entry['label_smoothing']).to(device)

            tr_loss, tr_acc, actual_mb, actual_ga, _ = train_epoch_loader(
                model, ep_loader, lp_mb, entry['img_size'], lp_optimizer, crit, lp_scaler,
                model_profile=model_profile, scheduler=lp_scheduler, ema=None,
                p_mix=0.0, keep_eval_backbone=True,
                desc=f'{run_id} Ep {ep_num}/{total_ep} LP ({entry["img_size"]}px)',
                initial_grad_ckpt=False,
            )

            history['train_loss'].append(tr_loss)
            history['train_acc'].append(tr_acc)
            history['epoch_res'].append(entry['img_size'])
            history['epoch_stage'].append('LP')

            if val_indices is not None:
                va_nll, va_acc, logit_std, va_err = evaluate_model_loader(
                    model, images_uint8, targets, val_indices, norm, entry['img_size'],
                    batch_size=get_eval_batch_size(entry['img_size']), num_workers=num_workers,
                )
                history['valid_loss'].append(va_nll)
                history['valid_acc'].append(va_acc)
                if (va_nll < best_valid_loss) or (va_nll == best_valid_loss and va_acc > best_valid_acc):
                    best_valid_loss = va_nll
                    best_valid_acc = va_acc
                    best_epoch = ep_num
                    best_img_size = int(entry['img_size'])
                    save_checkpoint_atomic(pack_state_dict_fp16(model.state_dict()), best_path)

            start_idx += 1
            lp_idx += 1
            save_resume_checkpoint_safe({
                'config_sig': cfg_sig,
                'next_schedule_idx': start_idx,
                'in_tail_phase': False,
                'model': model.state_dict(),
                'history': history,
                'best_valid_loss': best_valid_loss,
                'best_valid_acc': best_valid_acc,
                'best_epoch': best_epoch,
                'best_img_size': best_img_size,
            }, resume_name)

            mins, secs = epoch_time(ep_start, time.monotonic())
            vram_msg = f' | Peak VRAM: {torch.cuda.max_memory_allocated(device)/(1024**3):.1f} GB' if device.type == 'cuda' else ''
            print(
                f'[{run_id}] Epoch: {ep_num:02}/{total_ep} [{entry["img_size"]}px, mb={actual_mb}x{actual_ga}] [LP-Warmup] '
                f'| Time: {mins}m {secs}s (ckpt saved){vram_msg}',
                flush=True,
            )
            print(f'\tTrain Loss: {tr_loss:.3f} | Train Acc: {tr_acc*100:.2f}%', flush=True)
            if val_indices is not None:
                print(
                    f'\t Val. NLL : {va_nll:.4f} |  Val. Acc (Raw): {va_acc*100:.2f}% '
                    f'(err={va_err}/{len(val_indices)}) | logit_std: {logit_std:.3f}',
                    flush=True,
                )

            if start_idx >= n_lp_entries:
                del lp_optimizer, lp_scheduler, lp_scaler
                lp_optimizer = lp_scheduler = lp_scaler = None
                clear_cuda_memory()

        # Setup Full-FT + EMA + Optimizer + Scheduler
        if start_idx < total_ep:
            param_groups = build_llrd_param_groups(
                model,
                base_lr=eff_lr,
                head_lr=eff_head_lr,
                weight_decay=WEIGHT_DECAY,
                layer_decay=eff_llrd,
            )
            ema = ForeachWarmupEMA(model, max_decay=EMA_MAX_DECAY)
            optimizer = create_adamw(param_groups)
            scaler = torch.amp.GradScaler('cuda', enabled=use_scaler)

            if has_separate_tail_lr and in_tail_phase:
                for pg in optimizer.param_groups:
                    target_lr = float(spec['tail_head_lr'] if pg.get('is_head') else spec['tail_lr'])
                    pg['lr'] = target_lr
                    pg['initial_lr'] = target_lr
                tail_steps = _count_steps(tail_entries)
                scheduler = create_warmup_cosine_step_scheduler(
                    optimizer, total_steps=tail_steps, warmup_steps=0, min_lr_ratio=0.05
                )
            else:
                ft_steps = _count_steps(ft_entries)
                scheduler = create_warmup_cosine_step_scheduler(
                    optimizer,
                    total_steps=ft_steps,
                    warmup_steps=max(1, int(ft_steps * 0.08)),
                    min_lr_ratio=0.05 if has_separate_tail_lr else 0.01,
                )

            if resume_ckpt is not None and 'ema' in resume_ckpt:
                load_state_dict_compat(ema.ema, resume_ckpt.pop('ema'))
                ema.steps = int(resume_ckpt.pop('ema_steps', 0))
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

        if start_idx < total_ep:
            forward_model = _maybe_compile_model(model)
            while start_idx < total_ep:
                entry = schedule[start_idx]
                ep_num = entry['ep_idx']
                ep_img_size = int(entry['img_size'])
                ep_start = time.monotonic()
                if device.type == 'cuda':
                    torch.cuda.reset_peak_memory_stats(device)

                tracker.update(current_epoch=ep_num, total_epochs=total_ep)

                # Transition to dedicated Clean-Tail LR if configured (ConvNeXt-L: 2e-5)
                if has_separate_tail_lr and entry['is_tail'] and (not in_tail_phase):
                    in_tail_phase = True
                    for pg in optimizer.param_groups:
                        target_lr = float(spec['tail_head_lr'] if pg.get('is_head') else spec['tail_lr'])
                        pg['lr'] = target_lr
                        pg['initial_lr'] = target_lr
                    tail_steps = _count_steps(tail_entries)
                    scheduler = create_warmup_cosine_step_scheduler(
                        optimizer, total_steps=tail_steps, warmup_steps=0, min_lr_ratio=0.05
                    )
                    print(
                        f'[{run_id}] Transitioning to Clean-Tail LR: backbone={spec["tail_lr"]:.1e}, '
                        f'head={spec["tail_head_lr"]:.1e} ({tail_steps} steps)',
                        flush=True,
                    )

                ep_gc = should_use_grad_ckpt(ep_img_size, model_profile=model_profile)
                if hasattr(model, 'set_grad_checkpointing'):
                    model.set_grad_checkpointing(ep_gc)
                ep_mb = get_micro_batch_size(ep_img_size, model_profile=model_profile)

                ep_indices = list(train_indices)
                if entry['fraction'] < 1.0 - 1e-6:
                    rng = random.Random(eff_seed + ep_num * 97)
                    rng.shuffle(ep_indices)
                    ep_indices = ep_indices[:max(1, int(round(len(ep_indices) * float(entry['fraction']))))]

                ep_tf = build_transforms(entry['transform_phase'], mean=norm[0], std=norm[1])
                ep_loader = make_cifar_dataloader(
                    images_uint8, targets, ep_indices, ep_tf,
                    batch_size=EFFECTIVE_BATCH_SIZE, shuffle=True, num_workers=num_workers,
                )
                crit = nn.CrossEntropyLoss(label_smoothing=float(entry['label_smoothing'])).to(device)
                tag_str = 'Clean-Tail' if entry['is_tail'] else 'FT'

                tr_loss, tr_acc, actual_mb, actual_ga, actual_gc = train_epoch_loader(
                    model, ep_loader, ep_mb, ep_img_size, optimizer, crit, scaler,
                    model_profile=model_profile, scheduler=scheduler, ema=ema,
                    p_mix=float(entry['p_mix']),
                    mixup_alpha=float(entry['mixup_alpha']),
                    cutmix_alpha=float(entry['cutmix_alpha']),
                    keep_eval_backbone=False,
                    desc=f'{run_id} Ep {ep_num}/{total_ep} {tag_str} ({ep_img_size}px)',
                    forward_fn=forward_model,
                    initial_grad_ckpt=ep_gc,
                )

                ema.set_img_size(ep_img_size)
                history['train_loss'].append(tr_loss)
                history['train_acc'].append(tr_acc)
                history['epoch_res'].append(ep_img_size)
                history['epoch_stage'].append(tag_str)

                if val_indices is not None:
                    va_nll, va_acc, logit_std, va_err = evaluate_model_loader(
                        ema.ema, images_uint8, targets, val_indices, norm, ep_img_size,
                        batch_size=get_eval_batch_size(ep_img_size), num_workers=num_workers,
                    )
                    history['valid_loss'].append(va_nll)
                    history['valid_acc'].append(va_acc)

                    # Primary selection metric: Val NLL (secondary: Val Acc)
                    if (va_nll < best_valid_loss) or (va_nll == best_valid_loss and va_acc > best_valid_acc):
                        best_valid_loss = va_nll
                        best_valid_acc = va_acc
                        best_epoch = ep_num
                        best_img_size = int(ep_img_size)
                        save_checkpoint_atomic(pack_state_dict_fp16(ema.ema.state_dict()), best_path)

                if entry.get('save_tag') == 'pre_hires':
                    save_checkpoint_atomic(pack_state_dict_fp16(ema.ema.state_dict()), pre_hires_path)
                elif entry.get('save_tag') == 'final':
                    save_checkpoint_atomic(pack_state_dict_fp16(ema.ema.state_dict()), final_path)

                start_idx += 1
                if start_idx < total_ep:
                    save_resume_checkpoint_safe({
                        'config_sig': cfg_sig,
                        'next_schedule_idx': start_idx,
                        'in_tail_phase': in_tail_phase,
                        'model': model.state_dict(),
                        'ema': ema.ema.state_dict(),
                        'ema_steps': ema.steps,
                        'optimizer': optimizer.state_dict(),
                        'scheduler': scheduler.state_dict(),
                        'scaler': scaler.state_dict() if use_scaler else None,
                        'history': history,
                        'best_valid_loss': best_valid_loss,
                        'best_valid_acc': best_valid_acc,
                        'best_epoch': best_epoch,
                        'best_img_size': best_img_size,
                    }, resume_name)
                    ckpt_note = 'ckpt saved'
                else:
                    ckpt_note = 'final ep'
                gc.collect()

                mins, secs = epoch_time(ep_start, time.monotonic())
                hi_tag = f' [Clean-Tail{" HiRes" if ep_img_size >= 336 else ""}]' if entry['is_tail'] else ''
                vram_msg = f' | Peak VRAM: {torch.cuda.max_memory_allocated(device)/(1024**3):.1f} GB' if device.type == 'cuda' else ''
                print(
                    f'[{run_id}] Epoch: {ep_num:02}/{total_ep} [{ep_img_size}px, mb={actual_mb}x{actual_ga}, gc={actual_gc}]{hi_tag} '
                    f'| Time: {mins}m {secs}s ({ckpt_note}){vram_msg}',
                    flush=True,
                )
                print(f'\tTrain Loss: {tr_loss:.3f} | Train Acc: {tr_acc*100:.2f}%', flush=True)
                if val_indices is not None:
                    print(
                        f'\t Val. NLL : {va_nll:.4f} |  Val. Acc (EMA): {va_acc*100:.2f}% '
                        f'(err={va_err}/{len(val_indices)}) | logit_std: {logit_std:.3f}',
                        flush=True,
                    )

        # Ensure final checkpoint is saved even if schedule ended before 'final' tag
        if ema is not None and not os.path.isfile(final_path):
            save_checkpoint_atomic(pack_state_dict_fp16(ema.ema.state_dict()), final_path)

        meta_out = {
            'run_id': run_id,
            'key': key,
            'short_name': short_name,
            'config_sig': cfg_sig,
            'input_norm': norm_list,
            'final_res': final_res,
            'best_valid_loss': None if val_indices is None else float(best_valid_loss),
            'best_valid_acc': None if val_indices is None else float(best_valid_acc),
            'best_epoch': best_epoch,
            'best_img_size': best_img_size,
            'history': history,
        }
        save_json_atomic(meta_out, hist_path)
        remove_resume_checkpoint(resume_name)

        if ARGS.gcs_bucket:
            sync_file_to_gcs(hist_path, ARGS.gcs_bucket, f'metrics/{os.path.basename(hist_path)}')
            if ARGS.gcs_sync_weights and os.path.isfile(target_done_ckpt):
                sync_file_to_gcs(target_done_ckpt, ARGS.gcs_bucket, f'weights/{os.path.basename(target_done_ckpt)}')

        return meta_out
    finally:
        del forward_model, model, ema, optimizer, scheduler, scaler, lp_optimizer, lp_scheduler, lp_scaler
        clear_cuda_memory()


def cache_val_logits_for_checkpoint(
    spec: dict[str, Any],
    ckpt_path: str,
    cache_path: str,
    train_data: dict[str, Any],
    val_indices: list[int],
    norm: tuple[tuple[float, float, float], tuple[float, float, float]],
    eval_img_size: int,
    antialias: bool = True,
    views: tuple[str, ...] = ('orig', 'hflip'),
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    norm_list = normalize_norm_list(norm)
    w_mtime = round(os.path.getmtime(ckpt_path), 2) if os.path.isfile(ckpt_path) else None

    if (not FORCE_RETRAIN) and os.path.isfile(cache_path):
        try:
            cached = load_checkpoint_safe(cache_path, map_location='cpu', weights_only=False)
            if (
                isinstance(cached, dict)
                and cached.get('eval_image_size') == int(eval_img_size)
                and cached.get('input_norm') == norm_list
                and (w_mtime is None or cached.get('weight_mtime') == w_mtime)
                and 'logits_2v' in cached
            ):
                return cached
        except Exception:
            pass

    clear_cuda_memory()
    model = None
    try:
        sd = load_checkpoint_safe(ckpt_path, map_location='cpu', weights_only=True)
        init_sz = _infer_checkpoint_init_img_size(sd, spec['patch_size'], eval_img_size)
        model = build_model_from_spec(
            spec, init_img_size=init_sz, drop_path_rate=spec['drop_path'], grad_checkpointing=False, antialias=antialias
        )
        load_state_dict_compat(model, sd)
        del sd
        model.eval()

        extracted = extract_raw_logits_views(
            model,
            train_data['images'],
            train_data['targets'],
            val_indices,
            norm=norm,
            image_size=eval_img_size,
            views=views,
            patch_size=spec['patch_size'],
            batch_size=get_eval_batch_size(eval_img_size),
            num_workers=resolve_num_workers(),
        )
        payload: dict[str, Any] = {
            'key': spec['key'],
            'short_name': spec['short_name'],
            'eval_image_size': int(eval_img_size),
            'input_norm': norm_list,
            'weight_mtime': w_mtime,
            'variant': ARGS.convnext_variant if spec['key'] == 'convnext' else spec['timm_name'],
            **extracted,
        }
        if extra_meta:
            payload.update(extra_meta)
        save_checkpoint_atomic(payload, cache_path)
        return payload
    finally:
        del model
        clear_cuda_memory()


# ==============================================================================
# Stage 0: Legacy v4 Resolution & TTA Ablation (No Training, Sealed Test)
# ==============================================================================

def run_stage0(model_specs: list[dict[str, Any]], train_data: dict[str, Any], tracker: StatusTracker) -> dict[str, Any]:
    print('\n=== Stage 0: Legacy v4 Resolution & TTA Ablation (Zero Training, Zero Test Leakage) ===', flush=True)
    tracker.update(state='running', phase='stage0_eval')
    _, val_idx = get_phase1_split_indices(len(train_data['targets']), valid_ratio=0.9, seed=SEED)
    y_val = np.asarray([train_data['targets'][i] for i in val_idx], dtype=np.int64)
    resolutions = [int(r.strip()) for r in ARGS.stage0_resolutions.split(',') if r.strip()]
    views_6 = ('orig', 'hflip', 'scale_down', 'scale_down_hflip', 'scale_up', 'scale_up_hflip')

    logits_by_res: dict[str, dict[str, dict[str, np.ndarray]]] = {str(r): {} for r in resolutions}
    logits_by_res['native'] = {}
    per_model_summary: dict[str, Any] = {}

    for spec in model_specs:
        leg_ckpt_name = spec.get('legacy_val_save')
        leg_hist_name = spec.get('legacy_val_hist')
        if not leg_ckpt_name:
            continue
        ckpt_path = os.path.join(LEGACY_CKPT_DIR, leg_ckpt_name)
        if not os.path.isfile(ckpt_path):
            print(f'[Stage 0 Skip] Missing legacy checkpoint: {ckpt_path}', flush=True)
            continue

        saved_norm = None
        native_res = 224
        hist_path = os.path.join(LEGACY_CKPT_DIR, leg_hist_name) if leg_hist_name else ''
        if hist_path and os.path.isfile(hist_path):
            with open(hist_path, 'r', encoding='utf-8') as f:
                hm = json.load(f)
            saved_norm = hm.get('input_norm')
            native_res = int(hm.get('best_img_size') or 224)

        if saved_norm is not None:
            norm = (tuple(float(v) for v in saved_norm[0]), tuple(float(v) for v in saved_norm[1]))
        else:
            norm = (tuple(train_data['cifar50k_means']), tuple(train_data['cifar50k_stds']))

        tracker.update(current_model=spec['short_name'])
        per_model_summary[spec['short_name']] = {'native_res': native_res, 'by_res': {}}

        for res in sorted(set(resolutions + [native_res])):
            cache_p = os.path.join(CKPT_DIR, f"stage0_{spec['key']}_val_best_{res}px_val_logits.pt")
            cached = cache_val_logits_for_checkpoint(
                spec,
                ckpt_path=ckpt_path,
                cache_path=cache_p,
                train_data=train_data,
                val_indices=val_idx,
                norm=norm,
                eval_img_size=res,
                antialias=False,  # Match legacy v4 F.interpolate without antialias
                views=views_6,
            )
            l1 = cached['logits_1v'].numpy()
            l2 = cached['logits_2v'].numpy()
            l6 = cached['logits_6v'].numpy()

            res_metrics = {}
            for vname, arr in (('1v', l1), ('2v', l2), ('6v', l6)):
                lp = _log_softmax_np(arr.astype(np.float64))
                nll = -float(np.mean(lp[np.arange(len(y_val)), y_val]))
                errs = int(np.sum(lp.argmax(axis=-1) != y_val))
                res_metrics[vname] = {'nll': round(nll, 5), 'acc': round(1.0 - errs / len(y_val), 6), 'errors': errs}
            per_model_summary[spec['short_name']]['by_res'][f'{res}px'] = res_metrics
            print(
                f"[Stage 0] {spec['short_name']} @ {res}px: "
                f"1v NLL={res_metrics['1v']['nll']:.4f} (err={res_metrics['1v']['errors']}) | "
                f"2v NLL={res_metrics['2v']['nll']:.4f} (err={res_metrics['2v']['errors']}) | "
                f"6v NLL={res_metrics['6v']['nll']:.4f} (err={res_metrics['6v']['errors']})",
                flush=True,
            )
            if str(res) in logits_by_res:
                logits_by_res[str(res)][spec['short_name']] = {'1v': l1, '2v': l2, '6v': l6}
            if res == native_res:
                logits_by_res['native'][spec['short_name']] = {'1v': l1, '2v': l2, '6v': l6}

    ensemble_comparisons: dict[str, Any] = {}
    for res_tag, models_map in logits_by_res.items():
        if len(models_map) < 2:
            continue
        ensemble_comparisons[res_tag] = {}
        for view_tag in ('1v', '2v', '6v'):
            inp = {m: vmap[view_tag] for m, vmap in models_map.items()}
            for fusion in ('log_prob', 'prob'):
                res_cv = evaluate_ensemble_nested_cv_local(inp, y_val, fusion=fusion, n_splits=5, seed=CV_SEED)
                ensemble_comparisons[res_tag][f'{view_tag}_{fusion}'] = res_cv

    # Gate verdict: check whether 336px beats 224px on 2v_log_prob Nested-CV NLL
    nll_224 = ((ensemble_comparisons.get('224') or {}).get('2v_log_prob') or {}).get('nll')
    nll_336 = ((ensemble_comparisons.get('336') or {}).get('2v_log_prob') or {}).get('nll')
    recommend_unified_224 = bool(nll_224 is not None and nll_336 is not None and nll_336 > nll_224)

    report = {
        'stage': '0',
        'generated_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'per_model': per_model_summary,
        'ensemble_nested_cv': ensemble_comparisons,
        'nll_224_2v_poe': nll_224,
        'nll_336_2v_poe': nll_336,
        'recommend_unified_224': recommend_unified_224,
    }
    report_path = os.path.join(CKPT_DIR, 'stage0_report.json')
    save_json_atomic(report, report_path)
    if ARGS.gcs_bucket:
        sync_file_to_gcs(report_path, ARGS.gcs_bucket, 'stage0_report.json')
    print(
        f'\n[Stage 0 Done] 224px 2v PoE NLL={nll_224} vs 336px 2v PoE NLL={nll_336} '
        f'-> recommend_unified_224={recommend_unified_224}. Saved: {report_path}',
        flush=True,
    )
    tracker.update(state='completed', phase='stage0_done', current_model=None, sync_gcs=True)
    return report


# ==============================================================================
# Stage 1 & Stage 2: Single-Model v5 Validation & DINOv3 Introduction (45k/5k)
# ==============================================================================

def _run_45k_5k_stage(
    stage_num: str,
    model_specs: list[dict[str, Any]],
    train_data: dict[str, Any],
    tracker: StatusTracker,
) -> tuple[dict[str, Any], dict[str, Any], list[int], np.ndarray]:
    train_idx, val_idx = get_phase1_split_indices(len(train_data['targets']), valid_ratio=0.9, seed=SEED)
    y_val = np.asarray([train_data['targets'][i] for i in val_idx], dtype=np.int64)
    val_histories: dict[str, dict[str, Any]] = {}
    val_caches: dict[str, dict[str, Any]] = {}

    for spec in model_specs:
        run_id = f"v5_{spec['key']}"
        meta = train_v5_run(
            spec,
            train_data,
            train_indices=train_idx,
            val_indices=val_idx,
            run_id=run_id,
            tracker=tracker,
            status_phase=f'stage{stage_num}_train',
        )
        val_histories[spec['short_name']] = meta

        norm = resolve_norm_for_spec(spec, train_data['images'], train_idx)
        best_ckpt = os.path.join(CKPT_DIR, f'{run_id}_best.pt')
        eval_res = int(meta.get('best_img_size') or (TRAIN_IMAGE_SIZE if ARGS.unified_224 else spec['hires_size']))
        cache_p = os.path.join(CKPT_DIR, f"v5_{spec['key']}_val_logits.pt")
        cached = cache_val_logits_for_checkpoint(
            spec,
            ckpt_path=best_ckpt,
            cache_path=cache_p,
            train_data=train_data,
            val_indices=val_idx,
            norm=norm,
            eval_img_size=eval_res,
            antialias=True,
            views=('orig', 'hflip'),
        )
        val_caches[spec['short_name']] = cached

        # Evaluate 1v and 2v raw logits
        for v_key in ('logits_1v', 'logits_2v'):
            arr = cached[v_key].numpy().astype(np.float64)
            lp = _log_softmax_np(arr)
            nll = -float(np.mean(lp[np.arange(len(y_val)), y_val]))
            errs = int(np.sum(lp.argmax(axis=-1) != y_val))
            acc = 1.0 - errs / len(y_val)
            print(
                f"[Stage {stage_num}] {spec['short_name']} ({eval_res}px) {v_key}: "
                f"Val NLL={nll:.5f} | Acc={acc*100:.2f}% | Err={errs}/{len(y_val)}",
                flush=True,
            )

        tracker.update_model(spec['short_name'], {
            'phase1': 'completed',
            'best_val_loss': meta.get('best_valid_loss'),
            'best_val_acc': meta.get('best_valid_acc'),
            'best_epoch': meta.get('best_epoch'),
            'best_img_size': eval_res,
        }, sync_gcs=True)

    if not ARGS.no_plots and val_histories:
        png = os.path.join(PLOTS_DIR, f'stage{stage_num}_val_curves.png')
        save_val_curves_plot(val_histories, png)
        if ARGS.gcs_bucket:
            sync_file_to_gcs(png, ARGS.gcs_bucket, f'plots/stage{stage_num}_val_curves.png')

    return val_histories, val_caches, val_idx, y_val


def run_stage1(model_specs: list[dict[str, Any]], train_data: dict[str, Any], tracker: StatusTracker) -> dict[str, Any]:
    print('\n=== Stage 1: v5 Recipe Validation (45k/5k, Zero Test Leakage) ===', flush=True)
    tracker.update(state='running', phase='stage1_train')
    val_histories, val_caches, val_idx, y_val = _run_45k_5k_stage('1', model_specs, train_data, tracker)

    gates: dict[str, Any] = {}
    for sname, cached in val_caches.items():
        l2 = cached['logits_2v'].numpy().astype(np.float64)
        lp2 = _log_softmax_np(l2)
        nll2 = -float(np.mean(lp2[np.arange(len(y_val)), y_val]))
        err2 = int(np.sum(lp2.argmax(axis=-1) != y_val))
        acc2 = 1.0 - err2 / len(y_val)
        if sname == 'EVA-02-L':
            passed = (nll2 < 0.0153) and (err2 <= 6)
            target = 'Val NLL < 0.0153 and errors <= 6'
        elif sname == 'ConvNeXt-L':
            passed = (acc2 >= 0.9970) and (err2 <= 15)
            target = 'Val Acc >= 99.70% and errors <= 15'
        else:
            passed = True
            target = 'Measured'
        gates[sname] = {
            'val_2v_nll': round(nll2, 6),
            'val_2v_acc': round(acc2, 6),
            'val_2v_errors': err2,
            'target': target,
            'passed': passed,
        }

    report = {
        'stage': '1',
        'generated_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'gates': gates,
    }
    report_path = os.path.join(CKPT_DIR, 'stage1_report.json')
    save_json_atomic(report, report_path)
    if ARGS.gcs_bucket:
        sync_file_to_gcs(report_path, ARGS.gcs_bucket, 'stage1_report.json')
    print(f'\n[Stage 1 Done] Gates: {json.dumps(gates, ensure_ascii=False)}', flush=True)
    tracker.update(state='completed', phase='stage1_done', current_model=None, sync_gcs=True)
    return report


def run_stage2(model_specs: list[dict[str, Any]], train_data: dict[str, Any], tracker: StatusTracker) -> dict[str, Any]:
    print('\n=== Stage 2: DINOv3 ViT-L/16 Verification & Jaccard Diversity Gate (45k/5k) ===', flush=True)
    tracker.update(state='running', phase='stage2_train')
    _, val_caches, val_idx, y_val = _run_45k_5k_stage('2', model_specs, train_data, tracker)

    # Load any existing Stage 1 / DINOv2 Val caches for comparison
    compare_logits: dict[str, np.ndarray] = {}
    for spec in V5_MODEL_SPECS:
        sname = spec['short_name']
        if sname in val_caches:
            compare_logits[sname] = val_caches[sname]['logits_2v'].numpy()
            continue
        v5_cache = os.path.join(CKPT_DIR, f"v5_{spec['key']}_val_logits.pt")
        if os.path.isfile(v5_cache):
            obj = load_checkpoint_safe(v5_cache, map_location='cpu', weights_only=False)
            if 'logits_2v' in obj:
                compare_logits[sname] = obj['logits_2v'].numpy()
                continue
        if spec['key'] == 'dinov2' and spec.get('legacy_val_eval'):
            leg_eval = os.path.join(LEGACY_CKPT_DIR, spec['legacy_val_eval'])
            if os.path.isfile(leg_eval):
                obj = load_checkpoint_safe(leg_eval, map_location='cpu', weights_only=False)
                if 'tta2_probs' in obj:
                    compare_logits[sname] = obj['tta2_probs'].float().clamp(min=1e-12).log().numpy()

    jaccard_d3_d2 = None
    if 'DINOv3-L' in compare_logits and 'DINOv2-L' in compare_logits:
        p3 = compare_logits['DINOv3-L'].argmax(axis=-1)
        p2 = compare_logits['DINOv2-L'].argmax(axis=-1)
        jaccard_d3_d2 = compute_error_jaccard_local(p3, p2, y_val)

    ens_without_d3 = None
    ens_with_d3 = None
    base_models = {k: v for k, v in compare_logits.items() if k != 'DINOv3-L'}
    if len(base_models) >= 2:
        ens_without_d3 = evaluate_ensemble_nested_cv_local(base_models, y_val, fusion='log_prob', n_splits=5, seed=CV_SEED)
    if 'DINOv3-L' in compare_logits and len(compare_logits) >= 2:
        ens_with_d3 = evaluate_ensemble_nested_cv_local(compare_logits, y_val, fusion='log_prob', n_splits=5, seed=CV_SEED)

    report = {
        'stage': '2',
        'generated_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'compared_models': list(compare_logits.keys()),
        'dinov3_vs_dinov2_jaccard': jaccard_d3_d2,
        'nested_cv_without_dinov3': ens_without_d3,
        'nested_cv_with_dinov3': ens_with_d3,
    }
    report_path = os.path.join(CKPT_DIR, 'stage2_report.json')
    save_json_atomic(report, report_path)
    if ARGS.gcs_bucket:
        sync_file_to_gcs(report_path, ARGS.gcs_bucket, 'stage2_report.json')
    print(f'\n[Stage 2 Done] Report saved: {report_path}', flush=True)
    tracker.update(state='completed', phase='stage2_done', current_model=None, sync_gcs=True)
    return report


# ==============================================================================
# Stage 3: 5-Fold Stratified CV & OOF Stitching (Zero Test Leakage)
# ==============================================================================

def run_5fold_for_model(
    spec: dict[str, Any],
    train_data: dict[str, Any],
    folds_to_run: list[int],
    tracker: StatusTracker,
    status_phase: str,
) -> dict[str, Any] | None:
    splits = get_stratified_5fold_splits(train_data['targets'], n_splits=5, seed=CV_SEED)
    n_total = len(train_data['targets'])
    key = spec['key']
    short_name = spec['short_name']

    for fold in folds_to_run:
        tr_idx, va_idx = splits[fold]
        fcfg = get_fold_override_config(spec, fold)
        run_id = f'v5_{key}_fold{fold}'
        meta = train_v5_run(
            spec,
            train_data,
            train_indices=tr_idx,
            val_indices=va_idx,
            run_id=run_id,
            tracker=tracker,
            status_phase=status_phase,
            lr_override=fcfg['lr'],
            llrd_override=fcfg['llrd'],
            drop_path_override=fcfg['drop_path'],
            p_mix_override=fcfg['p_mix'],
            seed_override=fcfg['seed'],
        )
        norm = resolve_norm_for_spec(spec, train_data['images'], tr_idx)
        best_ckpt = os.path.join(CKPT_DIR, f'{run_id}_best.pt')
        eval_res = int(meta.get('best_img_size') or (TRAIN_IMAGE_SIZE if ARGS.unified_224 else spec['hires_size']))
        fold_cache = os.path.join(CKPT_DIR, f'{run_id}_val_logits.pt')
        cache_val_logits_for_checkpoint(
            spec,
            ckpt_path=best_ckpt,
            cache_path=fold_cache,
            train_data=train_data,
            val_indices=va_idx,
            norm=norm,
            eval_img_size=eval_res,
            antialias=True,
            views=('orig', 'hflip'),
            extra_meta={'fold': fold, 'val_indices': va_idx},
        )
        tracker.update_model(short_name, {f'fold{fold}': 'completed'}, sync_gcs=True)

    # Check if all 5 fold caches exist; if so, stitch 50,000 OOF raw logits
    fold_caches = [os.path.join(CKPT_DIR, f'v5_{key}_fold{f}_val_logits.pt') for f in range(5)]
    if not all(os.path.isfile(p) for p in fold_caches):
        missing = [f for f, p in enumerate(fold_caches) if not os.path.isfile(p)]
        print(f'[5-Fold Info] {short_name}: folds {missing} not yet complete; skipping OOF stitch.', flush=True)
        return None

    oof_1v = torch.zeros((n_total, OUTPUT_DIM), dtype=torch.float32)
    oof_2v = torch.zeros((n_total, OUTPUT_DIM), dtype=torch.float32)
    eval_res_list = []
    norm_ref = None
    seen_mask = torch.zeros(n_total, dtype=torch.bool)

    for f, cp in enumerate(fold_caches):
        _, va_idx = splits[f]
        obj = load_checkpoint_safe(cp, map_location='cpu', weights_only=False)
        idx_t = torch.tensor(obj.get('val_indices', va_idx), dtype=torch.long)
        oof_1v[idx_t] = obj['logits_1v'].float()
        oof_2v[idx_t] = obj['logits_2v'].float()
        seen_mask[idx_t] = True
        eval_res_list.append(int(obj.get('eval_image_size', spec['hires_size'])))
        if norm_ref is None:
            norm_ref = obj.get('input_norm')

    if not bool(seen_mask.all().item()):
        raise RuntimeError(f'Incomplete OOF coverage for {short_name}: {int((~seen_mask).sum().item())} samples missing')

    final_eval_res = eval_res_list[-1]
    oof_cache_path = os.path.join(CKPT_DIR, f'v5_{key}_oof_5fold_logits.pt')
    save_checkpoint_atomic({
        'key': key,
        'short_name': short_name,
        'eval_image_size': final_eval_res,
        'eval_image_sizes_per_fold': eval_res_list,
        'input_norm': norm_ref,
        'variant': ARGS.convnext_variant if key == 'convnext' else spec['timm_name'],
        'logits_1v': oof_1v,
        'logits_2v': oof_2v,
    }, oof_cache_path)

    y_all = np.asarray(train_data['targets'], dtype=np.int64)
    l2_np = oof_2v.numpy().astype(np.float64)
    lp2 = _log_softmax_np(l2_np)
    oof_nll = -float(np.mean(lp2[np.arange(n_total), y_all]))
    oof_err = int(np.sum(lp2.argmax(axis=-1) != y_all))
    oof_acc = 1.0 - oof_err / n_total

    l1_np = oof_1v.numpy().astype(np.float64)
    lp1 = _log_softmax_np(l1_np)
    oof_1v_nll = -float(np.mean(lp1[np.arange(n_total), y_all]))
    oof_1v_err = int(np.sum(lp1.argmax(axis=-1) != y_all))

    print(
        f'[5-Fold OOF Stitched] {short_name} ({n_total:,} samples): '
        f'1v NLL={oof_1v_nll:.5f} (err={oof_1v_err}) | '
        f'2v NLL={oof_nll:.5f} (Acc={oof_acc*100:.3f}%, err={oof_err}/{n_total})',
        flush=True,
    )
    tracker.update_model(short_name, {
        'oof_5fold_nll': round(oof_nll, 6),
        'oof_5fold_acc': round(oof_acc, 6),
        'oof_5fold_errors': oof_err,
    }, sync_gcs=True)

    return {
        'key': key,
        'short_name': short_name,
        'oof_1v_nll': round(oof_1v_nll, 6),
        'oof_1v_errors': oof_1v_err,
        'oof_2v_nll': round(oof_nll, 6),
        'oof_2v_acc': round(oof_acc, 6),
        'oof_2v_errors': oof_err,
        'oof_cache_path': oof_cache_path,
        'gate_passed_le_90_err': bool(oof_err <= 90),
    }


def run_stage3(model_specs: list[dict[str, Any]], train_data: dict[str, Any], tracker: StatusTracker) -> dict[str, Any]:
    print('\n=== Stage 3: 5-Fold Stratified CV & 50k OOF Logits (Zero Test Leakage) ===', flush=True)
    tracker.update(state='running', phase='stage3_cv')
    folds = parse_fold_list(ARGS.folds)
    summaries = {}
    for spec in model_specs:
        res = run_5fold_for_model(spec, train_data, folds, tracker, status_phase='stage3_cv')
        if res is not None:
            summaries[spec['short_name']] = res

    report = {
        'stage': '3',
        'generated_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'folds_requested': folds,
        'models': summaries,
    }
    report_path = os.path.join(CKPT_DIR, 'stage3_report.json')
    save_json_atomic(report, report_path)
    if ARGS.gcs_bucket:
        sync_file_to_gcs(report_path, ARGS.gcs_bucket, 'stage3_report.json')
    print(f'\n[Stage 3 Done] Report saved: {report_path}', flush=True)
    tracker.update(state='completed', phase='stage3_done', current_model=None, sync_gcs=True)
    return report


# ==============================================================================
# Stage 4: Heterogeneous Full Training + Nested CV Freeze (Zero Test Leakage)
# ==============================================================================

def _parse_cv_models_arg(raw_arg: str) -> set[str]:
    low = (raw_arg or '').strip().lower()
    if low == 'none' or not low:
        return set()
    if low == 'all':
        return set(SPEC_BY_KEY.keys())
    return {m.strip() for m in low.split(',') if m.strip()}


def run_stage4(model_specs: list[dict[str, Any]], train_data: dict[str, Any], tracker: StatusTracker) -> dict[str, Any]:
    print('\n=== Stage 4: Heterogeneous OOF/50k Training & Final Ensemble Freeze (Zero Test Leakage) ===', flush=True)
    tracker.update(state='running', phase='stage4_train')
    cv_keys = _parse_cv_models_arg(ARGS.cv_models)
    folds = parse_fold_list(ARGS.folds)
    all_50k_idx = list(range(len(train_data['targets'])))
    p1_tr_idx, p1_va_idx = get_phase1_split_indices(len(train_data['targets']), valid_ratio=0.9, seed=SEED)

    for spec in model_specs:
        key = spec['key']
        short_name = spec['short_name']
        if key in cv_keys:
            run_5fold_for_model(spec, train_data, folds, tracker, status_phase='stage4_cv')
        else:
            # Ensure 45k/5k Val logits exist for leak-free calibration alignment
            val_cache_p = os.path.join(CKPT_DIR, f'v5_{key}_val_logits.pt')
            if FORCE_RETRAIN or not os.path.isfile(val_cache_p):
                meta_val = train_v5_run(
                    spec, train_data, train_indices=p1_tr_idx, val_indices=p1_va_idx,
                    run_id=f'v5_{key}', tracker=tracker, status_phase='stage4_val45k',
                )
                norm_val = resolve_norm_for_spec(spec, train_data['images'], p1_tr_idx)
                eval_res = int(meta_val.get('best_img_size') or (TRAIN_IMAGE_SIZE if ARGS.unified_224 else spec['hires_size']))
                cache_val_logits_for_checkpoint(
                    spec,
                    ckpt_path=os.path.join(CKPT_DIR, f'v5_{key}_best.pt'),
                    cache_path=val_cache_p,
                    train_data=train_data,
                    val_indices=p1_va_idx,
                    norm=norm_val,
                    eval_img_size=eval_res,
                    antialias=True,
                    views=('orig', 'hflip'),
                )
            # Train final 50,000-image model with finalized schedule
            train_v5_run(
                spec, train_data, train_indices=all_50k_idx, val_indices=None,
                run_id=f'v5_{key}_full50k', tracker=tracker, status_phase='stage4_full50k',
            )
            # Normalize final checkpoint filename to v5_<key>_full50k.pt
            src_final = os.path.join(CKPT_DIR, f'v5_{key}_full50k_final.pt')
            dst_full = os.path.join(CKPT_DIR, f'v5_{key}_full50k.pt')
            if os.path.isfile(src_final):
                shutil.copy2(src_final, dst_full)
            tracker.update_model(short_name, {'phase2': 'completed'}, sync_gcs=True)

    # Run optimize_ensemble.py (with --eval-test DISABLED!) so summary + v5_frozen_ensemble.json are generated identically
    tracker.update(phase='stage4_optimize', current_model=None)
    opt_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'optimize_ensemble.py')
    frozen_out = ARGS.frozen_config or os.path.join(CKPT_DIR, 'v5_frozen_ensemble.json')
    opt_out = os.path.join(CKPT_DIR, 'ensemble_opt_summary.json')

    if os.path.isfile(opt_script):
        cmd = [
            sys.executable, '-u', opt_script,
            '--ckpt-dir', CKPT_DIR,
            '--data-dir', train_data['root'],
            '--models', ','.join(s['key'] for s in model_specs),
            '--out', opt_out,
            '--frozen-out', frozen_out,
        ]
        print(f'[Stage 4] Running leak-free ensemble optimization: {" ".join(cmd)}', flush=True)
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f'optimize_ensemble.py failed with exit code {proc.returncode}')
        with open(opt_out, 'r', encoding='utf-8') as f:
            summary = json.load(f)
    else:
        # Standalone inline fallback when only train_cifar10_998.py was deployed
        summary = _inline_stage4_freeze(model_specs, train_data, frozen_out, opt_out)

    if ARGS.gcs_bucket:
        for fn in ('ensemble_opt_summary.json', 'v5_frozen_ensemble.json'):
            p = os.path.join(CKPT_DIR, fn)
            if os.path.isfile(p):
                sync_file_to_gcs(p, ARGS.gcs_bucket, fn)

    print(f'\n[Stage 4 Done] Frozen ensemble config written to: {frozen_out}', flush=True)
    tracker.update(state='completed', phase='stage4_done', current_model=None, sync_gcs=True)
    return summary


def _inline_stage4_freeze(
    model_specs: list[dict[str, Any]],
    train_data: dict[str, Any],
    frozen_out: str,
    opt_out: str,
) -> dict[str, Any]:
    """Standalone Nested-CV fusion & freeze fallback when optimize_ensemble.py is not co-located."""
    _, p1_va_idx = get_phase1_split_indices(len(train_data['targets']), valid_ratio=0.9, seed=SEED)
    y_all = np.asarray(train_data['targets'], dtype=np.int64)
    y_val = y_all[p1_va_idx]

    oof_map: dict[str, dict[str, Any]] = {}
    val_map: dict[str, dict[str, Any]] = {}
    for spec in model_specs:
        key, sname = spec['key'], spec['short_name']
        oof_p = os.path.join(CKPT_DIR, f'v5_{key}_oof_5fold_logits.pt')
        val_p = os.path.join(CKPT_DIR, f'v5_{key}_val_logits.pt')
        if os.path.isfile(oof_p):
            obj = load_checkpoint_safe(oof_p, map_location='cpu', weights_only=False)
            oof_map[sname] = {'spec': spec, 'obj': obj, '1v': obj['logits_1v'].numpy(), '2v': obj['logits_2v'].numpy()}
        elif os.path.isfile(val_p):
            obj = load_checkpoint_safe(val_p, map_location='cpu', weights_only=False)
            full_exists = os.path.isfile(os.path.join(CKPT_DIR, f'v5_{key}_full50k.pt'))
            val_map[sname] = {
                'spec': spec, 'obj': obj, '1v': obj['logits_1v'].numpy(), '2v': obj['logits_2v'].numpy(),
                'mode': 'full50k' if full_exists else 'val45k',
            }

    all_have_oof = bool(oof_map) and (not val_map)
    if all_have_oof:
        y_opt = y_all
        bundle_name = 'oof50k'
        inp_by_view = {
            '2v': {m: info['2v'] for m, info in oof_map.items()},
            'vit_2v_cnn_1v': {m: (info['2v'] if info['spec']['is_vit'] else info['1v']) for m, info in oof_map.items()},
        }
        meta_map = {m: {'spec': info['spec'], 'obj': info['obj'], 'mode': '5fold'} for m, info in oof_map.items()}
    else:
        y_opt = y_val
        bundle_name = 'val5k_aligned'
        meta_map = {}
        inp_2v, inp_mix = {}, {}
        for spec in model_specs:
            sname = spec['short_name']
            if sname in oof_map:
                arr_1v = oof_map[sname]['1v'][p1_va_idx]
                arr_2v = oof_map[sname]['2v'][p1_va_idx]
                inp_2v[sname] = arr_2v
                inp_mix[sname] = arr_2v if spec['is_vit'] else arr_1v
                meta_map[sname] = {'spec': spec, 'obj': oof_map[sname]['obj'], 'mode': '5fold'}
            elif sname in val_map:
                inp_2v[sname] = val_map[sname]['2v']
                inp_mix[sname] = val_map[sname]['2v'] if spec['is_vit'] else val_map[sname]['1v']
                meta_map[sname] = {'spec': spec, 'obj': val_map[sname]['obj'], 'mode': val_map[sname]['mode']}
        inp_by_view = {'2v': inp_2v, 'vit_2v_cnn_1v': inp_mix}

    candidates = []
    for vtag, inp in inp_by_view.items():
        if not inp:
            continue
        for fusion in ('log_prob', 'prob'):
            r = evaluate_ensemble_nested_cv_local(inp, y_opt, fusion=fusion, n_splits=5, seed=CV_SEED)
            r['tta_tag'] = vtag
            candidates.append(r)

    best = min(candidates, key=lambda c: (round(c['nll'], 8), c['errors']))
    pruned_w = {k: (v if v >= 1e-4 else 0.0) for k, v in best['mean_weights'].items()}
    wtot = sum(pruned_w.values()) or 1.0
    pruned_w = {k: round(v / wtot, 6) for k, v in pruned_w.items()}

    frozen_models = []
    for sname, minfo in meta_map.items():
        spec = minfo['spec']
        key = spec['key']
        obj = minfo['obj']
        mode = minfo['mode']
        w = pruned_w[sname]
        t = float(best['mean_temps'][sname])
        tta_v = '2v' if (best['tta_tag'] == '2v' or spec['is_vit']) else '1v'
        ckpts = (
            [os.path.join(CKPT_DIR, f'v5_{key}_fold{f}_best.pt') for f in range(5)]
            if mode == '5fold'
            else [os.path.join(CKPT_DIR, f'v5_{key}_full50k.pt' if mode == 'full50k' else f'v5_{key}_best.pt')]
        )
        frozen_models.append({
            'key': key,
            'short_name': sname,
            'mode': mode,
            'checkpoints': ckpts,
            'eval_image_size': int(obj.get('eval_image_size', spec['hires_size'])),
            'eval_image_sizes_per_fold': obj.get('eval_image_sizes_per_fold'),
            'input_norm': obj.get('input_norm'),
            'variant': obj.get('variant'),
            'tta_view': tta_v,
            'temperature': round(t, 4),
            'weight': w,
            'active': bool(w > 0.0),
        })

    frozen_cfg = {
        'version': 'v5',
        'generated_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'source_bundle': bundle_name,
        'best_method': f"{best['tta_tag']} | {best['fusion']}",
        'fusion': best['fusion'],
        'oof_nll': best['nll'],
        'oof_acc': best['acc'],
        'oof_errors': best['errors'],
        'oof_total': best['total'],
        'models': frozen_models,
    }
    save_json_atomic(frozen_cfg, frozen_out)
    summary = {
        'version': 'v5',
        'generated_at': frozen_cfg['generated_at'],
        'source_bundle': bundle_name,
        'test_sealed': True,
        'models': list(meta_map.keys()),
        'best_val_method': frozen_cfg['best_method'],
        'fusion': best['fusion'],
        'weights': pruned_w,
        'temperatures': best['mean_temps'],
        'best_oof_val_result': {'method': frozen_cfg['best_method'], 'nll': best['nll'], 'acc': best['acc'], 'errors': best['errors'], 'total': best['total']},
        'best_val_result': {'method': frozen_cfg['best_method'], 'nll': best['nll'], 'acc': best['acc'], 'errors': best['errors'], 'total': best['total']},
        'best_test_result': None,
        'frozen_config_path': frozen_out,
    }
    save_json_atomic(summary, opt_out)
    return summary


# ==============================================================================
# Stage 5: One-Shot Sealed Official Test Evaluation (--confirm-final-test)
# ==============================================================================

def run_stage5(tracker: StatusTracker) -> dict[str, Any]:
    if not ARGS.confirm_final_test:
        raise RuntimeError(
            'Refusing to run Stage 5 without --confirm-final-test. '
            'Stage 5 evaluates the sealed CIFAR-10 Test set ONCE using frozen weights/temperatures.'
        )

    frozen_path = ARGS.frozen_config or os.path.join(CKPT_DIR, 'v5_frozen_ensemble.json')
    if not os.path.isfile(frozen_path):
        raise FileNotFoundError(
            f'Missing frozen ensemble config: {frozen_path}. Complete Stage 4 before running Stage 5.'
        )

    stage5_report_path = os.path.join(CKPT_DIR, 'v5_stage5_test_report.json')
    if os.path.isfile(stage5_report_path) and not ARGS.allow_rerun_stage5:
        raise RuntimeError(
            f'Stage 5 Test evaluation has already been executed ({stage5_report_path}). '
            'Pass --allow-rerun-stage5 only if explicitly intended.'
        )

    with open(frozen_path, 'r', encoding='utf-8') as f:
        frozen = json.load(f)

    print('\n=== Stage 5: One-Shot Sealed Official Test Evaluation (10,000 images) ===', flush=True)
    tracker.update(state='running', phase='stage5_test_eval', current_model=None)
    test_data = load_cifar10_test_data()
    y_test = np.asarray(test_data['targets'], dtype=np.int64)
    y_test_t = torch.tensor(y_test, dtype=torch.long)
    n_test = len(y_test)
    test_indices = list(range(n_test))
    num_workers = resolve_num_workers()

    active_models = [m for m in frozen.get('models', []) if m.get('active') and float(m.get('weight', 0.0)) > 0.0]
    if not active_models:
        raise RuntimeError('No active models (weight > 0) in frozen ensemble config!')

    single_test_metrics: dict[str, Any] = {}
    calibrated_lps: list[np.ndarray] = []
    weights: list[float] = []
    eval_sizes: dict[str, int] = {}
    input_norms: dict[str, Any] = {}

    for m in active_models:
        key = m['key']
        spec = SPEC_BY_KEY[key]
        sname = spec['short_name']
        eval_res = int(m['eval_image_size'])
        per_fold_res = m.get('eval_image_sizes_per_fold') or []
        tta_view = str(m.get('tta_view', '2v'))
        temp = float(m['temperature'])
        w = float(m['weight'])
        raw_norm = m.get('input_norm') or normalize_norm_list(spec['pretrained_norm'])
        norm = (tuple(float(v) for v in raw_norm[0]), tuple(float(v) for v in raw_norm[1]))
        eval_sizes[sname] = eval_res
        input_norms[sname] = raw_norm

        tracker.update(current_model=sname)
        views_needed = ('orig', 'hflip') if tta_view == '2v' else ('orig',)
        fold_logits_1v = []
        fold_logits_2v = []

        for fold_idx, ckpt_p in enumerate(m['checkpoints']):
            if not os.path.isfile(ckpt_p):
                raise FileNotFoundError(f'Missing frozen checkpoint for {sname}: {ckpt_p}')
            fold_eval_res = int(per_fold_res[fold_idx]) if fold_idx < len(per_fold_res) else eval_res
            clear_cuda_memory()
            model = None
            try:
                sd = load_checkpoint_safe(ckpt_p, map_location='cpu', weights_only=True)
                init_sz = _infer_checkpoint_init_img_size(sd, spec['patch_size'], fold_eval_res)
                model = build_model_from_spec(
                    spec, init_img_size=init_sz, drop_path_rate=spec['drop_path'], grad_checkpointing=False, antialias=True
                )
                load_state_dict_compat(model, sd)
                del sd
                model.eval()

                extracted = extract_raw_logits_views(
                    model,
                    test_data['images'],
                    test_data['targets'],
                    test_indices,
                    norm=norm,
                    image_size=fold_eval_res,
                    views=views_needed,
                    patch_size=spec['patch_size'],
                    batch_size=get_eval_batch_size(fold_eval_res),
                    num_workers=num_workers,
                )
                fold_logits_1v.append(extracted['logits_1v'])
                if 'logits_2v' in extracted:
                    fold_logits_2v.append(extracted['logits_2v'])
            finally:
                del model
                clear_cuda_memory()

        mean_1v = torch.stack(fold_logits_1v, dim=0).mean(dim=0)
        mean_2v = torch.stack(fold_logits_2v, dim=0).mean(dim=0) if fold_logits_2v else mean_1v
        chosen_logits = mean_2v if tta_view == '2v' else mean_1v

        test_cache_p = os.path.join(CKPT_DIR, f'v5_{key}_test_logits.pt')
        save_checkpoint_atomic({
            'key': key,
            'short_name': sname,
            'eval_image_size': eval_res,
            'input_norm': raw_norm,
            'logits_1v': mean_1v,
            'logits_2v': mean_2v,
        }, test_cache_p)

        np_1v = mean_1v.numpy().astype(np.float64)
        np_chosen = chosen_logits.numpy().astype(np.float64)
        lp_1v = _log_softmax_np(np_1v)
        lp_cal = _log_softmax_np(np_chosen / temp)

        nll_1v = -float(np.mean(lp_1v[np.arange(n_test), y_test]))
        err_1v = int(np.sum(lp_1v.argmax(axis=-1) != y_test))
        lp_raw_chosen = _log_softmax_np(np_chosen)
        nll_chosen = -float(np.mean(lp_raw_chosen[np.arange(n_test), y_test]))
        err_chosen = int(np.sum(lp_raw_chosen.argmax(axis=-1) != y_test))

        single_test_metrics[sname] = {
            'mode': m['mode'],
            'eval_image_size': eval_res,
            'tta_view': tta_view,
            'temperature': temp,
            'weight': w,
            'single_nll': round(nll_1v, 6),
            'single_acc': round(1.0 - err_1v / n_test, 6),
            'single_errors': err_1v,
            'tta2_nll': round(nll_chosen, 6),
            'tta2_acc': round(1.0 - err_chosen / n_test, 6),
            'tta2_errors': err_chosen,
        }
        calibrated_lps.append(lp_cal)
        weights.append(w)

        print(
            f"[Stage 5] {sname} ({m['mode']}, {eval_res}px, {tta_view}, T={temp:.3f}, w={w:.3f}): "
            f"Test Acc={(1.0 - err_chosen / n_test)*100:.2f}% ({n_test - err_chosen}/{n_test}, err={err_chosen}) | NLL={nll_chosen:.5f}",
            flush=True,
        )

    w_arr = np.asarray(weights, dtype=np.float64)
    w_arr = w_arr / np.sum(w_arr)
    fusion = str(frozen.get('fusion', 'log_prob'))
    if fusion == 'prob':
        comb_p = sum(wi * np.exp(lp) for wi, lp in zip(w_arr, calibrated_lps))
        ens_lp = np.log(np.clip(comb_p, 1e-12, 1.0))
    else:
        comb = sum(wi * lp for wi, lp in zip(w_arr, calibrated_lps))
        ens_lp = _log_softmax_np(comb)

    ens_probs = np.exp(ens_lp)
    test_preds = ens_lp.argmax(axis=-1)
    test_nll = -float(np.mean(ens_lp[np.arange(n_test), y_test]))
    test_correct = int(np.sum(test_preds == y_test))
    test_errors = int(n_test - test_correct)
    test_acc = float(test_correct / n_test)

    print(
        f"\n[Stage 5 FINAL SEALED TEST RESULT]\n"
        f"  Method  : {frozen.get('best_method')} (fusion={fusion})\n"
        f"  Test Acc: {test_acc*100:.2f}% ({test_correct}/{n_test}, 誤分類 {test_errors} 枚)\n"
        f"  Test NLL: {test_nll:.5f}\n"
        f"  Target (>99.80% / <=20 errors): {'ACHIEVED' if test_errors <= 20 else 'NOT MET'}",
        flush=True,
    )

    if not ARGS.no_plots:
        cm_png = os.path.join(PLOTS_DIR, 'stage5_test_confusion_matrix.png')
        save_confusion_matrix_plot(y_test, test_preds, test_data['classes'], cm_png)
        eval_tf = build_transforms('eval', mean=IMAGENET_MEAN, std=IMAGENET_STD)
        incorrect_examples = []
        for idx in range(n_test):
            if int(test_preds[idx]) != int(y_test[idx]):
                img_t = eval_tf(Image.fromarray(test_data['images'][idx]))
                prob_t = torch.tensor(ens_probs[idx], dtype=torch.float32)
                incorrect_examples.append((img_t, int(y_test[idx]), prob_t))
        incorrect_examples.sort(reverse=True, key=lambda x: float(torch.max(x[2]).item()))
        inc_png = os.path.join(PLOTS_DIR, 'stage5_test_most_incorrect.png')
        save_most_incorrect_plot(incorrect_examples, test_data['classes'], 25, inc_png)
        if ARGS.gcs_bucket:
            sync_file_to_gcs(cm_png, ARGS.gcs_bucket, 'plots/stage5_test_confusion_matrix.png')
            if os.path.isfile(inc_png):
                sync_file_to_gcs(inc_png, ARGS.gcs_bucket, 'plots/stage5_test_most_incorrect.png')

    report = {
        'version': 'v5',
        'stage': '5',
        'generated_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'frozen_config': frozen_path,
        'fusion': fusion,
        'models': [m['short_name'] for m in active_models],
        'weights': {m['short_name']: m['weight'] for m in active_models},
        'temperatures': {m['short_name']: m['temperature'] for m in active_models},
        'single_model_test': single_test_metrics,
        'test_result': {
            'method': frozen.get('best_method'),
            'acc': round(test_acc, 6),
            'correct': test_correct,
            'errors': test_errors,
            'total': n_test,
            'nll': round(test_nll, 6),
            'target_achieved': bool(test_errors <= 20),
        },
        'oof_reference': {
            'nll': frozen.get('oof_nll'),
            'acc': frozen.get('oof_acc'),
            'errors': frozen.get('oof_errors'),
            'total': frozen.get('oof_total'),
        },
    }
    save_json_atomic(report, stage5_report_path)

    # Also update final_summary.json & ensemble_opt_summary.json for Cloud Hub compatibility
    final_summary = {
        'version': 'v5',
        'run_phase2_full_train': True,
        'models': [m['short_name'] for m in active_models],
        'ensemble_weights': [m['weight'] for m in active_models],
        'eval_image_sizes': eval_sizes,
        'input_norms': input_norms,
        'single_model_test': single_test_metrics,
        'val_ensemble': {
            str(frozen.get('best_method')): {
                'nll': frozen.get('oof_nll'),
                'acc': frozen.get('oof_acc'),
                'errors': frozen.get('oof_errors'),
                'total': frozen.get('oof_total'),
            }
        },
        'test_ensemble': {
            str(frozen.get('best_method')): {
                'nll': round(test_nll, 6),
                'acc': round(test_acc, 6),
                'correct': test_correct,
                'errors': test_errors,
                'total': n_test,
            }
        },
    }
    final_summary_path = os.path.join(CKPT_DIR, 'final_summary.json')
    save_json_atomic(final_summary, final_summary_path)

    if ARGS.gcs_bucket:
        sync_file_to_gcs(stage5_report_path, ARGS.gcs_bucket, 'v5_stage5_test_report.json')
        sync_file_to_gcs(final_summary_path, ARGS.gcs_bucket, 'final_summary.json')

    tracker.update(state='completed', phase='done', current_model=None, sync_gcs=True)
    print(f'[Done] Stage 5 complete. Report saved to: {stage5_report_path}', flush=True)
    return report


# ==============================================================================
# Entrypoint
# ==============================================================================

def main() -> None:
    set_seed(SEED)
    model_specs = select_stage_models(ARGS.models, ARGS.stage)

    print(
        f"PyTorch: {torch.__version__} | timm: {timm.__version__} | Stage: {ARGS.stage} | "
        f"HF_HOME: {os.environ.get('HF_HOME', 'default')}",
        flush=True,
    )
    print(
        f'GPU: {gpu_name} (VRAM: {vram_gb:.1f} GB) | AMP: {use_amp} ({amp_dtype}) | WSL2: {_is_wsl2()} | '
        f"EffectiveBatch: {EFFECTIVE_BATCH_SIZE} | Unified224: {ARGS.unified_224} | NormMode: {ARGS.norm_mode} | "
        f"NumWorkers: {resolve_num_workers()}",
        flush=True,
    )
    try:
        ckpt_free_gb = shutil.disk_usage(CKPT_DIR).free / (1024 ** 3)
        ckpt_free_msg = f' (Free: {ckpt_free_gb:.1f} GB)'
    except OSError:
        ckpt_free_msg = ''
    print(
        f'Checkpoint Dir: {CKPT_DIR} [{CKPT_STORAGE_LABEL}]{ckpt_free_msg} | '
        f'Legacy Dir: {LEGACY_CKPT_DIR} | Models: {[s["key"] for s in model_specs]} | FORCE_RETRAIN: {FORCE_RETRAIN}',
        flush=True,
    )
    if ARGS.gcs_bucket:
        print(f'GCS Sync Target: {ARGS.gcs_bucket} (sync_weights={ARGS.gcs_sync_weights})', flush=True)

    if ARGS.dry_run:
        print('[Dry-Run] v5 Configuration verified successfully. Exiting without training or downloading.', flush=True)
        return

    tracker = StatusTracker(STATUS_FILE, gcs_bucket=ARGS.gcs_bucket)
    try:
        if ARGS.stage == '5':
            run_stage5(tracker)
            return

        tracker.update(state='running', phase=f'stage{ARGS.stage}_load_data')
        train_data = load_cifar10_train_data()
        print(f"Loaded CIFAR-10 Train Only: {len(train_data['targets']):,} images (Test Set SEALED)", flush=True)

        if ARGS.stage == '0':
            run_stage0(model_specs, train_data, tracker)
        elif ARGS.stage == '1':
            run_stage1(model_specs, train_data, tracker)
        elif ARGS.stage == '2':
            run_stage2(model_specs, train_data, tracker)
        elif ARGS.stage == '3':
            run_stage3(model_specs, train_data, tracker)
        elif ARGS.stage == '4':
            run_stage4(model_specs, train_data, tracker)
        else:
            raise ValueError(f'Unknown stage: {ARGS.stage}')

    except Exception as exc:
        err_tb = traceback.format_exc()
        print(f'[Error] Training aborted with exception:\n{err_tb}', file=sys.stderr, flush=True)
        tracker.update(state='failed', error=f'{type(exc).__name__}: {exc}', sync_gcs=True)
        raise


if __name__ == '__main__':
    main()
