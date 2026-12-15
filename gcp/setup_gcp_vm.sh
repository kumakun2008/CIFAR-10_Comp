#!/usr/bin/env bash
# ==============================================================================
# Initial setup script to run inside the GCP Compute Engine VM (Ubuntu/Debian)
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

echo "=== Setting up CIFAR-10 Cloud Controller in ${REPO_ROOT} ==="

if command -v apt-get >/dev/null 2>&1; then
  MISSING_PKGS=()
  command -v python3 >/dev/null 2>&1 || MISSING_PKGS+=(python3)
  python3 -c "import ensurepip" >/dev/null 2>&1 || MISSING_PKGS+=(python3-venv)
  command -v tmux >/dev/null 2>&1 || MISSING_PKGS+=(tmux)
  if [[ ${#MISSING_PKGS[@]} -gt 0 ]]; then
    echo "[1/4] Installing OS packages: ${MISSING_PKGS[*]}"
    sudo apt-get update -y
    sudo apt-get install -y "${MISSING_PKGS[@]}"
  fi
fi

echo "[2/4] Creating Python virtualenv (.venv)..."
rm -rf .venv
python3 -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
pip install --upgrade pip -q
pip install -r gcp/requirements.txt -q

echo "[3/4] Preparing .env and output directory..."
if [[ ! -f .env ]]; then
  cp gcp/.env.example .env
  chmod 600 .env
  echo "  Created .env from gcp/.env.example (permissions 600)."
else
  echo "  .env already exists; keeping existing file."
fi
mkdir -p remote_outputs

echo "[4/4] Verifying CLI..."
python3 scripts/jupyter_remote_runner.py --help >/dev/null

echo ""
echo "=== Setup Complete ==="
echo "次の手順:"
echo "  1. .env を編集して JUPYTER_RUNTIME_URL (学校の gpu.aimpast.com URL) を設定:"
echo "       nano .env"
echo "  2. 疎通＆GPU確認:"
echo "       source .venv/bin/activate"
echo "       python3 scripts/jupyter_remote_runner.py check"
echo "  3. 学習起動 & 常駐監視:"
echo "       python3 scripts/jupyter_remote_runner.py start"
echo "       tmux new -s cifar10 'source .venv/bin/activate && python3 scripts/jupyter_remote_runner.py watch'"
