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
GCS_BUCKET="${GCS_BUCKET:-}"
GEMINI_API_KEY="${GEMINI_API_KEY:-}"
GEMINI_MODEL="${GEMINI_MODEL:-}"
DASHBOARD_API_KEY="${DASHBOARD_API_KEY:-}"

if [[ -z "${PROJECT_ID}" ]]; then
  echo "[Error] GCP_PROJECT_ID が未設定です: gcloud config set project YOUR_PROJECT_ID"
  exit 1
fi

EXISTING_SERVICE_JSON="$(
  gcloud run services describe "${SERVICE_NAME}" \
    --project="${PROJECT_ID}" \
    --region="${REGION}" \
    --format='json' 2>/dev/null || true
)"

get_existing_env() {
  local var_name="$1"
  if [[ -z "${EXISTING_SERVICE_JSON}" ]]; then
    return 0
  fi
  python3 -c 'import sys, json
target = sys.argv[1]
s = sys.stdin.read().strip()
d = json.loads(s) if s else {}
c = (d.get("spec", {}).get("template", {}).get("spec", {}).get("containers") or d.get("template", {}).get("containers") or [{}])[0]
envs = c.get("env") or []
print(next((e.get("value", "") for e in envs if e.get("name") == target and e.get("value")), ""))' "$var_name" <<<"${EXISTING_SERVICE_JSON}" 2>/dev/null || true
}

if [[ -z "${GCS_BUCKET}" ]]; then
  GCS_BUCKET="$(get_existing_env "GCS_BUCKET")"
  GCS_BUCKET="${GCS_BUCKET:-gs://your-unique-cifar10-bucket/runs/v4_998}"
fi
if [[ -z "${GEMINI_API_KEY}" ]]; then
  GEMINI_API_KEY="$(get_existing_env "GEMINI_API_KEY")"
fi
if [[ -z "${GEMINI_MODEL}" ]]; then
  GEMINI_MODEL="$(get_existing_env "GEMINI_MODEL")"
  GEMINI_MODEL="${GEMINI_MODEL:-gemini-2.5-flash}"
fi

PRESERVED_KEY=0
if [[ -z "${DASHBOARD_API_KEY}" ]]; then
  EXISTING_KEY="$(get_existing_env "DASHBOARD_API_KEY")"
  if [[ -n "${EXISTING_KEY}" ]]; then
    DASHBOARD_API_KEY="${EXISTING_KEY}"
    GENERATED_KEY=0
    PRESERVED_KEY=1
  else
    DASHBOARD_API_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')"
    GENERATED_KEY=1
  fi
else
  GENERATED_KEY=0
fi

echo "=== Deploying CIFAR-10 Cloud Lab to Cloud Run ==="
echo "  Project       : ${PROJECT_ID}"
echo "  Region        : ${REGION}"
echo "  Service       : ${SERVICE_NAME}"
echo "  GCS_BUCKET    : ${GCS_BUCKET}"
echo "  API_KEY_MODE  : $(if [[ "${PRESERVED_KEY}" == "1" ]]; then echo 'preserved from existing service'; elif [[ "${GENERATED_KEY}" == "1" ]]; then echo 'newly generated'; else echo 'provided via env'; fi)"
echo "  GEMINI_MODEL  : ${GEMINI_MODEL}"
echo "  GEMINI_API_KEY: $(if [[ -n "${GEMINI_API_KEY}" ]]; then echo 'configured'; else echo 'not set'; fi)"
echo ""

echo "[1/4] Enabling Cloud Run & Cloud Build APIs (if needed)..."
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com --project="${PROJECT_ID}"

PROJECT_NUM="$(gcloud projects describe "${PROJECT_ID}" --format='value(projectNumber)')"
COMPUTE_SA="${PROJECT_NUM}-compute@developer.gserviceaccount.com"

echo "[2/4] Ensuring IAM permissions for Cloud Build & Storage (${COMPUTE_SA})..."
EXISTING_POLICY_PAIRS="$(
  gcloud projects get-iam-policy "${PROJECT_ID}" \
    --flatten="bindings[].members" \
    --filter="bindings.members:serviceAccount:${COMPUTE_SA}" \
    --format="value(bindings.role)" 2>/dev/null || true
)"
IAM_CHANGED=0
for ROLE in \
  "roles/cloudbuild.builds.builder" \
  "roles/storage.objectAdmin" \
  "roles/artifactregistry.writer" \
  "roles/logging.logWriter"
do
  if ! grep -Fxq "${ROLE}" <<<"${EXISTING_POLICY_PAIRS}"; then
    echo "  Granting ${ROLE} to ${COMPUTE_SA}..."
    gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
      --member="serviceAccount:${COMPUTE_SA}" \
      --role="${ROLE}" \
      --condition=None \
      --quiet >/dev/null
    IAM_CHANGED=1
  fi
done
if [[ "${IAM_CHANGED}" == "1" ]]; then
  echo "  Waiting 10s for IAM propagation before starting Cloud Build..."
  sleep 10
fi

ENV_VARS="GCS_BUCKET=${GCS_BUCKET},DASHBOARD_API_KEY=${DASHBOARD_API_KEY},GEMINI_MODEL=${GEMINI_MODEL}"
if [[ -n "${GEMINI_API_KEY}" ]]; then
  ENV_VARS="${ENV_VARS},GEMINI_API_KEY=${GEMINI_API_KEY}"
fi

echo "[3/4] Building & deploying Cloud Run service (${SERVICE_NAME})..."
gcloud run deploy "${SERVICE_NAME}" \
  --project="${PROJECT_ID}" \
  --source="${REPO_ROOT}/web" \
  --region="${REGION}" \
  --platform="managed" \
  --no-allow-unauthenticated \
  --memory="512Mi" \
  --cpu="1" \
  --min-instances="0" \
  --max-instances="2" \
  --set-env-vars="${ENV_VARS}" \
  --quiet

echo "[4/4] Configuring GCS bucket access & Cloud Run invoker policy..."
BUCKET_ROOT="gs://$(echo "${GCS_BUCKET#gs://}" | cut -d'/' -f1)"
SA_EMAIL="$(gcloud run services describe "${SERVICE_NAME}" --project="${PROJECT_ID}" --region="${REGION}" --format='value(spec.template.spec.serviceAccountName)' 2>/dev/null || true)"
if [[ -z "${SA_EMAIL}" ]]; then
  SA_EMAIL="${COMPUTE_SA}"
fi
gcloud storage buckets add-iam-policy-binding "${BUCKET_ROOT}" \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/storage.objectAdmin" >/dev/null

PUBLIC_ACCESS=0
if gcloud run services add-iam-policy-binding "${SERVICE_NAME}" \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --member="allUsers" \
  --role="roles/run.invoker" \
  --quiet >/dev/null 2>&1; then
  PUBLIC_ACCESS=1
elif gcloud run services update "${SERVICE_NAME}" \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --no-invoker-iam-check \
  --quiet >/dev/null 2>&1; then
  PUBLIC_ACCESS=2
fi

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
elif [[ "${PRESERVED_KEY}" == "1" ]]; then
  echo "  API Key        : (既存の DASHBOARD_API_KEY を維持しました · Muse設定変更不要)"
else
  echo "  API Key        : (指定された DASHBOARD_API_KEY を使用)"
fi
echo ""
if [[ "${PUBLIC_ACCESS}" == "1" ]]; then
  echo "  Access Mode    : Public HTTPS (protected by DASHBOARD_API_KEY)"
elif [[ "${PUBLIC_ACCESS}" == "2" ]]; then
  echo "  Access Mode    : Public HTTPS via --no-invoker-iam-check (protected by DASHBOARD_API_KEY)"
else
  echo "  [Note] 組織ポリシー (iam.allowedPolicyMemberDomains) により allUsers 公開が制限されています。"
  echo "  次のいずれかで安全にアクセスできます:"
  echo "    1. Cloud Shell / ローカルからプロキシ経由で開く:"
  echo "       gcloud run services proxy ${SERVICE_NAME} --project=${PROJECT_ID} --region=${REGION} --port=8080"
  echo "    2. Firebase Hosting を被せる:"
  echo "       cd ${REPO_ROOT}/web && firebase init hosting && firebase deploy --only hosting"
fi
echo "========================================================================"
