#!/usr/bin/env bash
# ==============================================================================
# Create a lightweight GCP Compute Engine VM (Controller / Watcher) & optional GCS bucket
# Supports both standard VM and private VM (no external IP + Cloud NAT + IAP SSH)
# for organizations enforcing `constraints/compute.vmExternalIpAccess`.
#
# Run from Google Cloud Shell or a local machine with `gcloud` authenticated.
# ==============================================================================
set -euo pipefail

PROJECT_ID="${GCP_PROJECT_ID:-$(gcloud config get-value project 2>/dev/null || true)}"
ZONE="${GCP_ZONE:-us-central1-a}"          # us-central1 / us-west1 / us-east1 e2-micro is GCP Free Tier eligible
REGION="${ZONE%-*}"
VM_NAME="${GCP_VM_NAME:-cifar10-controller}"
MACHINE_TYPE="${GCP_MACHINE_TYPE:-e2-micro}"
DISK_SIZE="${GCP_DISK_SIZE:-20GB}"
GCS_BUCKET_NAME="${GCP_GCS_BUCKET_NAME:-}"  # Optional: e.g. "my-cifar10-comp-artifacts"
NO_EXTERNAL_IP="${GCP_NO_EXTERNAL_IP:-0}"   # Set 1 when org policy blocks external IPs (vmExternalIpAccess)
NETWORK="${GCP_NETWORK:-default}"
ROUTER_NAME="${GCP_ROUTER_NAME:-cifar10-nat-router}"
NAT_NAME="${GCP_NAT_NAME:-cifar10-nat-gw}"
IAP_FW_NAME="${GCP_IAP_FW_NAME:-allow-ssh-ingress-from-iap}"

if [[ -z "${PROJECT_ID}" ]]; then
  echo "[Error] GCP_PROJECT_ID が未設定です。先に以下を実行してください:"
  echo "  gcloud config set project YOUR_PROJECT_ID"
  exit 1
fi

echo "=== GCP Controller VM Creation ==="
echo "  Project        : ${PROJECT_ID}"
echo "  Zone           : ${ZONE}"
echo "  VM Name        : ${VM_NAME}"
echo "  Machine Type   : ${MACHINE_TYPE}"
echo "  Disk Size      : ${DISK_SIZE}"
echo "  No External IP : ${NO_EXTERNAL_IP}"
echo "  GCS Bucket     : ${GCS_BUCKET_NAME:-'(none)'}"
echo ""

if [[ -n "${GCS_BUCKET_NAME}" ]]; then
  BUCKET_URI="gs://${GCS_BUCKET_NAME#gs://}"
  if ! gcloud storage buckets describe "${BUCKET_URI}" --project="${PROJECT_ID}" >/dev/null 2>&1; then
    echo "[GCS] Creating bucket: ${BUCKET_URI} (location=${REGION})..."
    gcloud storage buckets create "${BUCKET_URI}" \
      --project="${PROJECT_ID}" \
      --location="${REGION}" \
      --uniform-bucket-level-access
  else
    echo "[GCS] Bucket already exists: ${BUCKET_URI}"
  fi
fi

CREATE_ARGS=(
  compute instances create "${VM_NAME}"
  --project="${PROJECT_ID}"
  --zone="${ZONE}"
  --machine-type="${MACHINE_TYPE}"
  --image-family="ubuntu-2404-lts-amd64"
  --image-project="ubuntu-os-cloud"
  --boot-disk-size="${DISK_SIZE}"
  --boot-disk-type="pd-standard"
  --network="${NETWORK}"
  --scopes="https://www.googleapis.com/auth/devstorage.read_write"
)

if [[ "${NO_EXTERNAL_IP}" == "1" || "${NO_EXTERNAL_IP}" == "true" ]]; then
  CREATE_ARGS+=(--no-address)
fi

if gcloud compute instances describe "${VM_NAME}" --project="${PROJECT_ID}" --zone="${ZONE}" >/dev/null 2>&1; then
  echo "[VM] Instance already exists: ${VM_NAME}"
else
  echo "[VM] Creating Compute Engine VM: ${VM_NAME}..."
  gcloud "${CREATE_ARGS[@]}"
fi

SSH_EXTRA=""
if [[ "${NO_EXTERNAL_IP}" == "1" || "${NO_EXTERNAL_IP}" == "true" ]]; then
  SSH_EXTRA=" --tunnel-through-iap"

  echo "[Network] Ensuring IAP SSH firewall rule (${IAP_FW_NAME})..."
  if ! gcloud compute firewall-rules describe "${IAP_FW_NAME}" --project="${PROJECT_ID}" >/dev/null 2>&1; then
    gcloud compute firewall-rules create "${IAP_FW_NAME}" \
      --project="${PROJECT_ID}" \
      --network="${NETWORK}" \
      --direction=INGRESS \
      --action=allow \
      --rules=tcp:22 \
      --source-ranges=35.235.240.0/20
  else
    echo "  Firewall rule already exists: ${IAP_FW_NAME}"
  fi

  echo "[Network] Ensuring Cloud Router (${ROUTER_NAME}) & Cloud NAT (${NAT_NAME}) for outbound internet..."
  if ! gcloud compute routers describe "${ROUTER_NAME}" --project="${PROJECT_ID}" --region="${REGION}" >/dev/null 2>&1; then
    gcloud compute routers create "${ROUTER_NAME}" \
      --project="${PROJECT_ID}" \
      --network="${NETWORK}" \
      --region="${REGION}"
  else
    echo "  Cloud Router already exists: ${ROUTER_NAME}"
  fi

  if ! gcloud compute routers nats describe "${NAT_NAME}" --project="${PROJECT_ID}" --router="${ROUTER_NAME}" --region="${REGION}" >/dev/null 2>&1; then
    gcloud compute routers nats create "${NAT_NAME}" \
      --project="${PROJECT_ID}" \
      --router="${ROUTER_NAME}" \
      --region="${REGION}" \
      --auto-allocate-nat-external-ips \
      --nat-all-subnet-ip-ranges
  else
    echo "  Cloud NAT already exists: ${NAT_NAME}"
  fi
fi

echo ""
echo "=== Done ==="
echo "次のコマンドで VM に SSH 接続し、セットアップを実行してください:"
echo "  gcloud compute ssh ${VM_NAME} --zone=${ZONE}${SSH_EXTRA}"
echo "  git clone https://github.com/kumakun2008/CIFAR-10_Comp.git && cd CIFAR-10_Comp && bash gcp/setup_gcp_vm.sh"
echo ""
if [[ "${NO_EXTERNAL_IP}" == "1" || "${NO_EXTERNAL_IP}" == "true" ]]; then
  echo "※ Cloud NAT にはわずかな時間課金が発生します。学習完了後は以下で VM & NAT を削除できます:"
  echo "  bash gcp/cleanup_gce_vm.sh"
fi
