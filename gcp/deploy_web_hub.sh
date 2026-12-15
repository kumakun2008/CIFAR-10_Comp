#!/usr/bin/env bash
# ==============================================================================
# One-command deployment of CIFAR-10 Cloud Lab (Dashboard + REST + OpenAPI + MCP)
# onto Google Cloud Run (and optional Firebase Hosting instructions).
#
# Run from Google Cloud Shell or any authenticated gcloud environment.
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_ID="${GCP_PROJECT_ID:-$(gcloud config get-value project 2>/dev/null || true)}"
REGION="${GCP_REGION:-us-central1}"
SERVICE_NAME="${CLOUD_RUN_SERVICE:-cifar10-hub}"
GCS_BUCKET="${GCS_BUCKET:-gs://your-unique-cifar10-bucket/runs/v4_998}"
GEMINI_API_KEY="${GEMINI_API_KEY:-}"
GEMINI_MODEL="${GEMINI_MODEL:-gemini-2.5-flash}"
DASHBOARD_API_KEY="${DASHBOARD_API_KEY:-}"

if [[ -z "${PROJECT_ID}" ]]; then
  echo "[Error] GCP_PROJECT_ID が未設定です: gcloud config set project YOUR_PROJECT_ID"
  exit 1
fi

if [[ -z "${DASHBOARD_API_KEY}" ]]; then
  DASHBOARD_API_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')"
  GENERATED_KEY=1
else
  GENERATED_KEY=0
fi

echo "=== Deploying CIFAR-10 Cloud Lab to Cloud Run ==="
echo "  Project       : ${PROJECT_ID}"
echo "  Region        : ${REGION}"
echo "  Service       : ${SERVICE_NAME}"
echo "  GCS_BUCKET    : ${GCS_BUCKET}"
echo "  GEMINI_MODEL  : ${GEMINI_MODEL}"
echo "  GEMINI_API_KEY: $(if [[ -n "${GEMINI_API_KEY}" ]]; then echo 'configured'; else echo 'not set (deterministic analyzer mode)'; fi)"
echo ""

echo "[1/3] Enabling Cloud Run & Cloud Build APIs (if needed)..."
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com --project="${PROJECT_ID}"

ENV_VARS="GCS_BUCKET=${GCS_BUCKET},DASHBOARD_API_KEY=${DASHBOARD_API_KEY},GEMINI_MODEL=${GEMINI_MODEL}"
if [[ -n "${GEMINI_API_KEY}" ]]; then
  ENV_VARS="${ENV_VARS},GEMINI_API_KEY=${GEMINI_API_KEY}"
fi

echo "[2/3] Building & deploying Cloud Run service (${SERVICE_NAME})..."
gcloud run deploy "${SERVICE_NAME}" \
  --project="${PROJECT_ID}" \
  --source="${REPO_ROOT}/web" \
  --region="${REGION}" \
  --platform="managed" \
  --allow-unauthenticated \
  --memory="512Mi" \
  --cpu="1" \
  --min-instances="0" \
  --max-instances="2" \
  --set-env-vars="${ENV_VARS}"

echo "[3/3] Granting Cloud Run service account access to ${GCS_BUCKET}..."
BUCKET_ROOT="gs://$(echo "${GCS_BUCKET#gs://}" | cut -d'/' -f1)"
SA_EMAIL="$(gcloud run services describe "${SERVICE_NAME}" --project="${PROJECT_ID}" --region="${REGION}" --format='value(spec.template.spec.serviceAccountName)' 2>/dev/null || true)"
if [[ -z "${SA_EMAIL}" ]]; then
  PROJECT_NUM="$(gcloud projects describe "${PROJECT_ID}" --format='value(projectNumber)')"
  SA_EMAIL="${PROJECT_NUM}-compute@developer.gserviceaccount.com"
fi
gcloud storage buckets add-iam-policy-binding "${BUCKET_ROOT}" \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/storage.objectAdmin" >/dev/null

SERVICE_URL="$(gcloud run services describe "${SERVICE_NAME}" --project="${PROJECT_ID}" --region="${REGION}" --format='value(status.url)')"

echo ""
echo "========================================================================"
echo " Deploy Complete!"
echo "========================================================================"
echo "  Dashboard URL  : ${SERVICE_URL}"
echo "  OpenAPI Schema : ${SERVICE_URL}/openapi.json"
echo "  MCP Endpoint   : ${SERVICE_URL}/mcp"
if [[ "${GENERATED_KEY}" == "1" ]]; then
  echo "  API Key (NEW)  : ${DASHBOARD_API_KEY}"
  echo "  ※ 画面を開いたら上部の API Key 入力欄に上記キーを貼り付けてください。"
else
  echo "  API Key        : (指定された DASHBOARD_API_KEY を使用)"
fi
echo ""
echo "  (任意) Firebase Hosting ドメイン (*.web.app) を被せる場合:"
echo "    cd ${REPO_ROOT}/web && firebase init hosting && firebase deploy --only hosting"
echo "========================================================================"
