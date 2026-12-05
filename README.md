# colab-heavy-llm

Google AI Pro（毎月 200 CU）などで使える **Google Colab A100（80GB High-RAM / 40GB）** を活かし、**「遅くてもいいから、単一 Colab 環境で動かせる最高性能クラスのオープンウェイト LLM」** を安全・手軽に動かすためのオープンソースプロジェクトです。

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TSN42/Colab_Heavy_LLM/blob/main/notebooks/Colab_Heavy_LLM.ipynb)
[![CPU Pre-Download Helper](https://img.shields.io/badge/Colab-Prepare__CPU.ipynb-orange?logo=googlecolab)](https://colab.research.google.com/github/TSN42/Colab_Heavy_LLM/blob/main/notebooks/Prepare_CPU.ipynb)

---

## デフォルトモデル：`unsloth/Qwen3.8-Flash-Next-GGUF`

本プロジェクトは、A100 80GB High-RAM 環境との相性が極めて高い **`unsloth/Qwen3.8-Flash-Next-GGUF`**（Qwen4 世代先行の `qwen4exp` ハイブリッド MoE：総パラメータ約 180B = Main MoE 125B + RAM オフロード可能な N-gram Embedding 51B + MTP 約 4B、活性約 6B / token）をデフォルト設定しています。

- **`★Recommended`（例：`UD-Q4_K_XL` / 約 92–95 GB）**: 125B メイン MoE の大半を A100 80GB VRAM（実測 ~862 GB/s）に載せ、51B N-gram テーブルを System RAM（~164 GiB）に配置する最強バランス構成。
- **`★Max Quality`（例：`Q8_0` / 約 188 GB）**: 実測 235.6 GiB のローカルディスクと合計 ~243 GiB の VRAM+RAM をフル活用するほぼ無劣化の極限精度構成。

もちろん UI の検索欄から Hugging Face 上のあらゆる GGUF モデルを検索・切替可能です。

---

## 設計思想と特徴

1. **Colab 無料枠でも BAN されない 100% ノートブック内完結 UI**
   - `ngrok` / `cloudflared` / `gradio share=True` 等の外部トンネルや、非推奨となった別タブポートプロキシ（`serve_kernel_port_as_window`）を**一切使用しません**。
   - `llama-server` は `127.0.0.1` のローカルループバックのみで稼働し、Jupyter 標準の `ipywidgets` UI から Python 経由で直接ストリーミング通信します。
2. **VRAM を超える超大型 MoE モデルの限界活用（4 段階自動適合判定）**
   - 実行時に GPU（A100 80GB / A100 40GB / L4 / T4 等）・VRAM・System RAM・実効空きディスクを自動計測します。
   - Hugging Face の GGUF リポジトリから分割シャード（`*-00001-of-00005.gguf` 等）を自動グルーピングし、各量子化候補に以下の判定と最適パラメータ（`--fit on` / `--cpu-moe` / `--n-cpu-moe` / KV 量子化）を自動算出します。
     - **🟢 VRAM Full**: GPU VRAM に完全収容（最速）
     - **🟡 VRAM + RAM Hybrid**: Attention / KV キャッシュを A100 VRAM、MoE エキスパート等を System RAM に配置（**本命・A100 80GB High-RAM ならディスク上限の ~180 GB 級まで実用稼働**）
     - **🟠 SSD mmap (Extreme)**: VRAM + RAM を超えるモデルを OS mmap 経由で実行する限界突破モード（明示オプトイン制・超低速だが単発の深い推論に対応）
     - **🔴 Disk Exceeded**: 実効空きディスク（~190 GB）を超えるモデルを DL 前にブロックして CU 浪費を防止
3. **公式 `ggml-org/llama.cpp` CUDA バイナリの自動導入**
   - サードパーティ製バイナリに依存せず、公式 GitHub Releases から Colab の CUDA バージョンに整合する Ubuntu x64 CUDA アセットを自動選定・導入します（失敗時は公式ソースから自動ビルドへフォールバック）。
4. **API キー不要の Web 検索統合（Tool Calling ＋ 自動フォールバック）**
   - `ddgs`（DuckDuckGo 等）と `httpx` + `BeautifulSoup` による Web 検索・本文抽出を内蔵。
   - `--jinja` 経由のネイティブ Tool Calling をサポートし、テンプレートが Tool Calling に未対応の GGUF モデルでも自動的に **Pre-search（検索結果コンテキスト注入）** へフォールバックします。
5. **CU 節約に特化した高速ダウンロード＆キャッシュ・Auto-Stop 機構**
   - **高速 DL**: `huggingface_hub[hf_xet]`（Xet Storage）＋ `hf_transfer`＋並列 `max_workers=8` で Hugging Face から最速取得し、実測 MB/s を表示。
   - **CPU 事前準備 × Drive キャッシュ**: 無料/極小 CU の CPU ランタイム用ノートブック [Prepare_CPU.ipynb](notebooks/Prepare_CPU.ipynb) で巨大 GGUF を Google Drive へ事前保存し、A100 起動時は分割シャードを **並列チャンクコピー** で高速復元できます。`llama.cpp` バイナリも `cu130_sm80` 等のアーキテクチャ別キーで Drive に自動キャッシュされます。
   - **Auto-Stop & CU 計器**: チャット UI に無操作タイマー（15/30/60 分でサーバー停止＋`runtime.unassign()`）、バッチ実行に完了後自動切断オプション、経過時間＆推定消費 CU 表示（Drive への `cu_ledger.csv` 記録）、および **Prefill / Decode 分離メトリクス**を備えます。
6. **長時間推論の成果を失わない自動保存**
   - 毎ターン完了時に **Markdown（`<details>` による思考過程折りたたみ・出典リンク・Prefill/Decode 速度ログ付き）** と **JSON** をアトミック保存。
   - Google Drive をマウントしていれば `/content/drive/MyDrive/colab_heavy_llm_outputs` へ即座に自動ミラーリングされます。

---

## ハードウェア別の目安（実測ベース）

| Colab ランタイム | VRAM | System RAM | CPU (物理/論理) | 実効ディスク空き | 目安 CU/時 | 狙えるモデル規模の目安 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **A100 80GB (High-RAM)** | 79.3 GiB | ~164 GiB | 6C / 12T (AVX-512 VNNI) | **~235.6 GiB** | ~7.5 CU | **`Qwen3.8-Flash-Next` 4-bit (~95GB)〜8-bit (~188GB)** や 300B–671B 級 MoE を VRAM+RAM ハイブリッドで稼働 |
| **A100 40GB** | 40 GB | ~83.5 GB | 6C / 12T | ~235 GiB | ~5.4 CU | **~110 GB までの大型 MoE / 70B Dense**（ハイブリッド）、SSD mmap でさらに上位も可 |
| **L4 / T4** | 16–24 GB | 12–52 GB | 2–12T | ~110–235 GiB | ~1.2–1.9 CU | 14B–35B 級 MoE / Dense（無料枠でも安全に動作確認可能） |

---

## クイックスタート（Google Colab）

1. [notebooks/Colab_Heavy_LLM.ipynb](notebooks/Colab_Heavy_LLM.ipynb) を Google Colab で開きます。
2. ランタイムを **A100（可能ならハイメモリ）** に変更します。
3. **Step 1** の `REPO_URL` にこのリポジトリ URL を設定して実行（リポジトリ取得＋依存インストール）。
4. **Step 2** で必要に応じて Google Drive をマウント（自動保存ミラーリング用）。
5. **Step 3** でハードウェア自動診断＆公式 `llama.cpp` セットアップ。
6. **Step 4** の UI でプリセット選択または Hugging Face 検索 → 量子化を選んで **Download & Launch Server**。
7. **Step 5** のチャット UI で対話（Web 検索・思考折りたたみ・自動保存が有効）。

---

## リポジトリ構成

```text
colab-heavy-llm/
├── notebooks/
│   └── Colab_Heavy_LLM.ipynb     # ダウンロードセル＋全機能ランチャー
├── src/colab_heavy_llm/
│   ├── hardware.py               # GPU/VRAM/RAM/ディスク/CUDA自動診断
│   ├── hf_models.py              # HF GGUF検索・分割シャードグルーピング・対象ファイル限定DL
│   ├── planner.py                # 4段階適合判定・llama-server最適引数生成
│   ├── installer.py              # ggml-org/llama.cpp公式CUDAバイナリ自動導入＋ソースビルド予備
│   ├── server.py                 # 127.0.0.1専用llama-serverプロセス管理・ヘルスチェック
│   ├── web_search.py             # APIキー不要ddgs検索＋安全フィルタ付き本文取得
│   ├── storage.py                # Markdown/JSONアトミック保存＋Google Driveミラーリング
│   ├── chat_engine.py            # ストリーミング推論・Tool Calling/Pre-search・<think>分離
│   └── ui.py                     # 100% ipywidgets完結の検索＆チャットUI
├── tests/                        # ユニットテスト一式
└── pyproject.toml
```

---

## ローカルでのテスト実行

```bash
pip install -e ".[dev]"
pytest
```

## License

MIT License
