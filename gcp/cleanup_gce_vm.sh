#!/usr/bin/env bash
# ==============================================================================
# Clean up the GCP Controller VM (and Cloud NAT / Cloud Router if created)
# Does NOT delete your GCS bucket so saved training results remain safe.
# ==============================================================================
set -euo pipefail

PROJECT_ID="${GCP_PROJECT_ID:-$(gcloud config get-value project 2>/dev/null || true)}"
ZONE="${GCP_ZONE:-us-central1-a}"
REGION="${ZONE%-*}"
VM_NAME="${GCP_VM_NAME:-cifar10-controller}"
ROUTER_NAME="${GCP_ROUTER_NAME:-cifar10-nat-router}"
NAT_NAME="${GCP_NAT_NAME:-cifar10-nat-gw}"

if [[ -z "${PROJECT_ID}" ]]; then
  echo "[Error] GCP_PROJECT_ID が未設定です。"
  exit 1
fi

echo "=== Cleaning up GCP Controller Resources (${PROJECT_ID} / ${ZONE}) ==="

if gcloud compute instances describe "${VM_NAME}" --project="${PROJECT_ID}" --zone="${ZONE}" >/dev/null 2>&1; then
  echo "[1/3] Deleting VM: ${VM_NAME}..."
  gcloud compute instances delete "${VM_NAME}" --project="${PROJECT_ID}" --zone="${ZONE}" --quiet
else
  echo "[1/3] VM not found: ${VM_NAME} (skip)"
fi

if gcloud compute routers nats describe "${NAT_NAME}" --project="${PROJECT_ID}" --router="${ROUTER_NAME}" --region="${REGION}" >/dev/null 2>&1; then
  echo "[2/3] Deleting Cloud NAT: ${NAT_NAME}..."
  gcloud compute routers nats delete "${NAT_NAME}" --project="${PROJECT_ID}" --router="${ROUTER_NAME}" --region="${REGION}" --quiet
else
  echo "[2/3] Cloud NAT not found: ${NAT_NAME} (skip)"
fi

if gcloud compute routers describe "${ROUTER_NAME}" --project="${PROJECT_ID}" --region="${REGION}" >/dev/null 2>&1; then
  echo "[3/3] Deleting Cloud Router: ${ROUTER_NAME}..."
  gcloud compute routers delete "${ROUTER_NAME}" --project="${PROJECT_ID}" --region="${REGION}" --quiet
else
  echo "[3/3] Cloud Router not found: ${ROUTER_NAME} (skip)"
fi

echo "=== Cleanup Complete (GCS buckets were preserved) ==="
