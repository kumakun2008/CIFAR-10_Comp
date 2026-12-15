# Google Cloud (GCP) × `gpu.aimpast.com` クラウド学習運用ガイド

手元の PC やブラウザを閉じた状態でも、**Google Cloud (GCP Compute Engine)** を司令塔／監視・バックアップサーバーとして使い、学校の GPU サーバー（`gpu.aimpast.com` の Colab ローカルランタイム用 Jupyter URL）上で CIFAR-10（99.8%+ 狙い 4 モデルアンサンブル）の学習〜評価〜結果回収までを自動完結させる手順です。

## 全体構成

```mermaid
flowchart LR
    GCP["Google Cloud VM<br/>(Compute Engine e2-micro 等)<br/>jupyter_remote_runner.py"]
    GPU["学校の GPU サーバー<br/>gpu.aimpast.com<br/>(Jupyter / Colab Local Runtime)<br/>train_cifar10_998.py"]
    GCS["Google Cloud Storage<br/>(任意: 結果・ログ・重み保管)"]
    NOTIFY["Discord / Slack Webhook<br/>(任意: 完了・異常通知)"]

    GCP -- "1. Jupyter REST/WS API で<br/>スクリプト転送 & 裏実行起動" --> GPU
    GPU -- "2. 毎エポック自動保存<br/>(/content/persistent/checkpoints_v4_998)" --> GPU
    GCP -- "3. 定期監視 & 異常時自動レジューム" --> GPU
    GPU -- "4. 完了後に final_summary.json /<br/>グラフPNG / ログを自動回収" --> GCP
    GCP -- "5. IAM権限で安全に同期" --> GCS
    GCP -- "6. 最終スコア通知" --> NOTIFY
```

### この構成のメリット
- **ブラウザ・Colab UI 不要**：PC を閉じても GCP VM が 24 時間監視し、GPU サーバー側も独立プロセス（`start_new_session=True`）で学習を継続します。
- **GPU サーバーの VRAM を無駄にしない**：監視・制御には軽量カーネルを一瞬だけ使って即削除するため、学習用の VRAM 24GB（RTX 3090 等）をフル活用できます。
- **ノートブックとチェックポイント完全互換**：保存先（`checkpoints_v4_998`）とファイル名は `kumakun2008_998.ipynb` と完全互換のため、途中で切り替えても自動再開できます。
- **セキュアな GCS バックアップ**：GPU サーバーに GCP の認証キーを置かず、GCP VM 側で回収した成果物を VM の IAM サービスアカウント権限だけで GCS へ自動保存できます。

---

## Step 1: Google Cloud (GCP) 側に司令塔 VM を作成

**Google Cloud Shell**（GCP コンソール右上の `>_` ボタン）またはローカルの `gcloud` CLI から実行します。  
※ `us-central1-a` の `e2-micro` は GCP 常時無料枠の対象です。日本から低遅延で使いたい場合は `GCP_ZONE=asia-northeast1-b` 等を指定できます。

```bash
# 対象 GCP プロジェクトを設定
gcloud config set project YOUR_PROJECT_ID

# (任意) 結果バックアップ用 GCS バケットも同時に作る場合
export GCP_GCS_BUCKET_NAME="your-unique-cifar10-bucket"

# リポジトリを取得して VM 作成スクリプトを実行
git clone https://github.com/kumakun2008/CIFAR-10_Comp.git
cd CIFAR-10_Comp
bash gcp/create_gce_vm.sh

# ※ 組織ポリシー `constraints/compute.vmExternalIpAccess` で外部 IP が禁止されている場合:
#    外部 IP なし VM + Cloud NAT + IAP SSH 構成で自動作成できます
GCP_NO_EXTERNAL_IP=1 bash gcp/create_gce_vm.sh
```

> **プライベート VM (`GCP_NO_EXTERNAL_IP=1`) を使った場合**:
> - SSH 接続は `--tunnel-through-iap` を付けて実行します：`gcloud compute ssh cifar10-controller --zone=us-central1-a --tunnel-through-iap`
> - 学習完了後は `bash gcp/cleanup_gce_vm.sh` で VM・Cloud NAT・Cloud Router をまとめて削除できます（GCS バケット内の成果物は残ります）。

---

## Step 2: GCP VM に SSH して環境をセットアップ

```bash
# VM に SSH 接続（ゾーンを変えた場合は --zone を合わせる）
gcloud compute ssh cifar10-controller --zone=us-central1-a

# VM 内でリポジトリをクローン & ワンコマンドセットアップ
git clone https://github.com/kumakun2008/CIFAR-10_Comp.git
cd CIFAR-10_Comp
bash gcp/setup_gcp_vm.sh
```

次に `.env` を編集して、学校の `gpu.aimpast.com` の **Colab ローカルランタイム接続用 Jupyter URL（トークン付き）** を設定します。

```bash
nano .env
```

`.env` の設定例：
```env
JUPYTER_RUNTIME_URL="https://gpu.aimpast.com/?token=YOUR_ACTUAL_TOKEN"
# 任意: GCS へ自動バックアップする場合
GCS_BUCKET="gs://your-unique-cifar10-bucket/runs/v4_998"
# 任意: Discord / Slack 通知を受け取る場合
WEBHOOK_URL="https://discord.com/api/webhooks/..."
```

> **注意**: `.env` は `.gitignore` に登録済みです。トークンが含まれるため Git にコミットしないでください。

---

## Step 3: `gpu.aimpast.com` への接続・疎通確認（`gpussh.py` 自動連携）

学校の `gpussh.py` を使って都度トークン付き Jupyter URL を発行する構成では、[run_with_gpussh.py](scripts/run_with_gpussh.py) を使うと `gpussh.py` のダウンロード〜トークン URL 自動取得〜`.env` 更新〜学習監視まで全自動化できます。

```bash
source .venv/bin/activate

# 1. 初回のみ: gpussh.py を自動取得してログイン（SSH ホスト鍵認証）
python3 scripts/run_with_gpussh.py login

# 2. 疎通・GPU・ディスク確認（裏で gpussh.py colab を叩いて URL を自動取得します）
python3 scripts/run_with_gpussh.py check

# 3. 学習起動 + 常駐監視 + 完了後自動回収（tmux 内で実行すれば PC を閉じても継続）
tmux new -s cifar10 'source .venv/bin/activate && python3 scripts/run_with_gpussh.py run'
```

- Phase 1 のみ短縮実行（約 5.5〜6.5 時間）する場合：`python3 scripts/run_with_gpussh.py run --phase1-only`
- 任意タイミングで進捗確認 / 回収 / 停止：
  ```bash
  python3 scripts/run_with_gpussh.py status
  python3 scripts/run_with_gpussh.py pull
  python3 scripts/run_with_gpussh.py stop
  ```

（※ 固定の Jupyter URL をすでに持っている場合は、`.env` の `JUPYTER_RUNTIME_URL` に設定して直接 `python3 scripts/jupyter_remote_runner.py check` を実行することもできます。）

---

## Step 4: 学習の起動とクラウド常駐監視

### 1. 学習をバックグラウンド起動

- **フル構成（Phase 1: 45k/5k + Phase 2: 50k 全量再学習、RTX 3090 で約 10〜12 時間）**：
  ```bash
  python3 scripts/jupyter_remote_runner.py start
  ```
- **短縮構成（Phase 1 のみ、約 5.5〜6.5 時間）**：
  ```bash
  python3 scripts/jupyter_remote_runner.py start --phase1-only
  ```
- **モデル単位で分割実行したい場合**（例：まず DINOv2 と ConvNeXt だけ回す）：
  ```bash
  python3 scripts/jupyter_remote_runner.py start --models dinov2,convnext
  ```

### 2. GCP VM 上で常駐監視（`tmux` または `systemd`）

#### 方法 A: `tmux` で手軽に常駐（おすすめ）
```bash
tmux new -s cifar10 'source .venv/bin/activate && python3 scripts/jupyter_remote_runner.py watch --interval 60'
```
- デタッチ（PC を閉じてOK）：`Ctrl + b` のあと `d`
- 再アタッチ：`tmux attach -t cifar10`

#### 方法 B: `systemd` サービスとして常駐（VM 再起動後も自動復帰）
```bash
sudo cp gcp/cifar10-watcher.service.template /etc/systemd/system/cifar10-watcher.service
sudo sed -i "s|<USER>|$(whoami)|g; s|<REPO_DIR>|$(pwd)|g" /etc/systemd/system/cifar10-watcher.service
sudo systemctl daemon-reload
sudo systemctl enable --now cifar10-watcher
journalctl -u cifar10-watcher -f
```

`watch` は以下を自動で行います：
1. 60 秒ごとに `gpu.aimpast.com` の稼働・GPU 使用率・現在モデル／エポックを記録
2. 途中で異常終了した場合はチェックポイントから自動レジューム（デフォルト最大 3 回）
3. 全モデル完了を検知すると `final_summary.json`・`train.log`・学習曲線／混同行列 PNG を `./remote_outputs/` へ自動回収し、`GCS_BUCKET` 指定時は GCS へアップロード、`WEBHOOK_URL` 指定時は結果を通知

---

## Step 5: 随時のステータス確認・結果回収・安全停止

```bash
# 現在の進捗・GPU使用率・チェックポイント・train.log 末尾を表示
python3 scripts/jupyter_remote_runner.py status

# 手動でログ・サマリー・グラフ PNG を回収（--include-weights を付けると .pt 重みも回収）
python3 scripts/jupyter_remote_runner.py pull --output-dir ./remote_outputs

# 学習を安全に停止（Jupyter サーバー本体は止めません）
python3 scripts/jupyter_remote_runner.py stop
```

---

## トラブルシューティング

- **学内ネットワーク制限で GCP から `gpu.aimpast.com` に直接届かない場合**
  - `check` でタイムアウトや接続拒否になる場合、`gpu.aimpast.com` が学内 IP 限定になっている可能性があります。
  - その場合は、学内ネットワーク上の PC や踏み台から GCP VM へのリバース SSH トンネル（例：`ssh -N -R 18888:gpu.aimpast.com:443 <gcp-vm>`）または VPN 経由で接続し、`.env` の URL をトンネル先（`https://127.0.0.1:18888/?token=...` + `JUPYTER_INSECURE=1`）に向ければ、そのまま同じコマンドが動作します。
- **自己署名証明書エラー (`SSLCertVerificationError`) が出る場合**
  - `.env` に `JUPYTER_INSECURE=1` を追記するか、`--insecure` フラグを付けて実行してください。
- **トークンが更新・再発行された場合**
  - `.env` の `JUPYTER_RUNTIME_URL` を新しい URL に書き換えて `status` または `watch` を再実行するだけで、進行中の学習をそのまま継続監視できます。
