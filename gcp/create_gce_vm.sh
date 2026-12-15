#!/usr/bin/env bash
# ==============================================================================
# Create a lightweight GCP Compute Engine VM (Controller / Watcher) & optional GCS bucket
# Run this from Google Cloud Shell or a local machine with `gcloud` authenticated.
# ==============================================================================
set -euo pipefail

PROJECT_ID="${GCP_PROJECT_ID:-$(gcloud config get-value project 2>/dev/null || true)}"
ZONE="${GCP_ZONE:-us-central1-a}"          # us-central1 / us-west1 / us-east1 e2-micro is GCP Free Tier eligible
REGION="${ZONE%-*}"
VM_NAME="${GCP_VM_NAME:-cifar10-controller}"
MACHINE_TYPE="${GCP_MACHINE_TYPE:-e2-micro}"
DISK_SIZE="${GCP_DISK_SIZE:-20GB}"
GCS_BUCKET_NAME="${GCP_GCS_BUCKET_NAME:-}"  # Optional: e.g. "my-cifar10-comp-artifacts"

if [[ -z "${PROJECT_ID}" ]]; then
  echo "[Error] GCP_PROJECT_ID が未設定です。先に以下を実行してください:"
  echo "  gcloud config set project YOUR_PROJECT_ID"
  exit 1
fi

echo "=== GCP Controller VM Creation ==="
echo "  Project      : ${PROJECT_ID}"
echo "  Zone         : ${ZONE}"
echo "  VM Name      : ${VM_NAME}"
echo "  Machine Type : ${MACHINE_TYPE}"
echo "  Disk Size    : ${DISK_SIZE}"
echo "  GCS Bucket   : ${GCS_BUCKET_NAME:-'(none)'}"
echo ""

if [[ -n "${GCS_BUCKET_NAME}" ]]; then
  BUCKET_URI="gs://${GCS_BUCKET_NAME#gs://}"
  if ! gcloud storage buckets describe "${BUCKET_URI}" --project="${PROJECT_ID}" >/dev/null 2>&1; then
    echo "[1/2] Creating GCS bucket: ${BUCKET_URI} (location=${REGION})..."
    gcloud storage buckets create "${BUCKET_URI}" \
      --project="${PROJECT_ID}" \
      --location="${REGION}" \
      --uniform-bucket-level-access
  else
    echo "[1/2] GCS bucket already exists: ${BUCKET_URI}"
  fi
fi

echo "[2/2] Creating Compute Engine VM: ${VM_NAME}..."
gcloud compute instances create "${VM_NAME}" \
  --project="${PROJECT_ID}" \
  --zone="${ZONE}" \
  --machine-type="${MACHINE_TYPE}" \
  --image-family="ubuntu-2404-lts-amd64" \
  --image-project="ubuntu-os-cloud" \
  --boot-disk-size="${DISK_SIZE}" \
  --boot-disk-type="pd-standard" \
  --scopes="https://www.googleapis.com/auth/devstorage.read_write"

echo ""
echo "=== Done ==="
echo "次のコマンドで VM に SSH 接続し、セットアップを実行してください:"
echo "  gcloud compute ssh ${VM_NAME} --zone=${ZONE}"
echo "  git clone https://github.com/kumakun2008/CIFAR-10_Comp.git && cd CIFAR-10_Comp && bash gcp/setup_gcp_vm.sh"
