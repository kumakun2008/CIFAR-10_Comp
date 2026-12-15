# CIFAR-10 Cloud Lab — Web ダッシュボード & Gemini / Meta Muse 自律運用ガイド

現在 `gpu.aimpast.com` で進行中の学習を止めずに、**Cloud Run / Firebase Hosting ダッシュボード**・**Gemini 誤差分析エージェント**・**Meta Muse / MCP 連携** を追加・運用するための手順です。

## アーキテクチャ

```mermaid
flowchart LR
    MUSE["Meta Muse / Browser<br/>(Web / OpenAPI / MCP)"]
    HUB["Cloud Run + Firebase Hosting<br/>(cifar10-hub)<br/>Web UI · REST · OpenAPI · /mcp"]
    GCS["GCS バケット<br/>(results · plots · analysis · control/commands)"]
    VM["GCP VM (cifar10-controller)<br/>gcp_agent_daemon.py"]
    GPU["gpu.aimpast.com<br/>(RTX 3090)"]

    MUSE -- "HTTPS (Bearer API Key)" --> HUB
    HUB -- "読み書き / コマンド投入" --> GCS
    VM -- "Outbound ポーリング & 同期" --> GCS
    VM -- "稼働中 .env トンネル再利用 / 起動" --> GPU
```

---

## Step 1: Web ダッシュボード & MCP Hub を Cloud Run にデプロイ

**Google Cloud Shell** から 1 コマンドでデプロイできます（`GEMINI_API_KEY` を設定すると Gemini 2.5 Flash による自動誤差分析が有効になります。未設定でもルールベースの誤差分析が動作します）。

```bash
cd ~/CIFAR-10_Comp
git pull

# 対象バケットを指定（必須）
export GCS_BUCKET="gs://your-unique-cifar10-bucket/runs/v4_998"

# 任意: Google AI Studio で取得した Gemini API キー
# export GEMINI_API_KEY="AIza..."

bash gcp/deploy_web_hub.sh
```

完了すると以下が表示されます：
- **Dashboard URL**: `https://cifar10-hub-xxxx.a.run.app`
- **API Key**: 自動生成された Bearer キー（画面上部の入力欄に貼り付けるとロック解除）
- **OpenAPI Schema**: `https://.../openapi.json`
- **MCP Endpoint**: `https://.../mcp`

### （任意）Firebase Hosting (`*.web.app`) を被せる場合
Firebase コンソールでプロジェクトを有効化済みなら、`web/` で `firebase deploy` するだけで独自ドメイン／`web.app` URL から Cloud Run へプロキシできます：
```bash
cd ~/CIFAR-10_Comp/web
firebase init hosting   # public="public", single-page=No, 上書きしない
firebase deploy --only hosting
```

---

## Step 2: GCP VM (`cifar10-controller`) で制御デーモンを起動

現在 `tmux`（`cifar10` セッション）内で学習監視が動いている場合は **絶対に止めなくて大丈夫** です。別画面からデーモンを起動すると、`.env` の `JUPYTER_RUNTIME_URL` を自動検知して同じトンネルを安全に再利用します（2 台目の GPU スロットを消費しません）。

```bash
cd ~/CIFAR-10_Comp
git pull
source .venv/bin/activate

# .env に GCS_BUCKET と（任意で）GEMINI_API_KEY を追記
grep -q '^GCS_BUCKET=' .env || echo 'GCS_BUCKET="gs://your-unique-cifar10-bucket/runs/v4_998"' >> .env
# 任意: echo 'GEMINI_API_KEY="AIza..."' >> .env

# tmux の別セッション（agent）で常駐起動
tmux new -s agent 'source .venv/bin/activate && python3 scripts/gcp_agent_daemon.py'
```

- デタッチ：`Ctrl + b` → `d`
- 1 回だけ同期・コマンド処理を試したい場合：`python3 scripts/gcp_agent_daemon.py --once`

---

## Step 3: Meta Muse / 外部エージェントから叩く方法

画面下部の「Meta Muse / OpenAPI / MCP 連携情報」パネルに、現在の URL に対応した設定が自動生成されます。

1. **Meta Muse（Web ブラウザ / Secure VM 経由）**
   - Muse に Dashboard URL と API Key を伝え、「進捗を確認して」「`解析を実行` ボタンを押して」「必要なら Phase 2 を開始して」と指示するだけで操作できます（全ボタンに `id` と `aria-label` を付与済み、WebMCP 対応ブラウザではツール直接呼び出しも可）。
2. **Meta Muse Custom Connector / GPT Actions（OpenAPI 3.1）**
   - OpenAPI URL に `https://<YOUR_HUB_URL>/openapi.json`、認証に Bearer Token（`DASHBOARD_API_KEY`）を設定します。
3. **Remote MCP クライアント（Muse Code / Claude / Antigravity 等）**
   - エンドポイント `https://<YOUR_HUB_URL>/mcp`（Streamable HTTP JSON-RPC 2.0）と `Authorization: Bearer <API_KEY>` を設定すると、以下の 7 ツールが利用できます：
     - `get_training_status`
     - `get_metrics_summary`
     - `get_analysis_report`
     - `run_gemini_analysis`
     - `enqueue_training_command`
     - `get_command_history`
     - `update_auto_loop_config`

---

## Step 4: 自律実験ループの動作

Web ダッシュボードの「完了後に Gemini 推奨アクションを自動実行」を ON にして「設定保存」すると、学習完了を検知したときに：
1. GCS から結果を自動収集して `gemini_analyzer` が誤差分析・次の一手を生成
2. 推奨が `start_phase2`（Phase 1 → 全 50k Phase 2 拡張）または `optimize_ensemble`（Val-Only 重み＆温度最適化）であれば、上限回数（`max_auto_steps`）の範囲内で自動実行し、結果を再び解析して GCS に保存します。
