# Centaur: Autonomous Metadata-Only LLM Hyperparameter Tuning & Edge Deployment

**Centaur** is a Colab-native agentic LoRA fine-tuning pipeline for `Qwen/Qwen2.5-1.5B-Instruct`. It pairs **Optuna (`TPESampler`)** with **Gemini 3.1 Pro Preview** (`google.colab.ai`) to optimize 9 coupled LoRA/training hyperparameters using **metadata-only feedback**—and exports a standalone merged model bundle (`centaur_qwen25_mac.zip`) for offline inference on **16 GB Apple Silicon Macs** via **4-bit MLX** or **PyTorch MPS**.

---

## Key Features
- **Zero-Config Kaggle Ingestion:** Upload any raw `.csv`, `.json`, `.jsonl`, or `.zip` dataset (`kaggle_ingestor.py`); Gemini auto-selects the prompt/completion columns, instruction prefix, trial count (`3–8`), step budget (`200–1200`), and sequence length (`512`/`1024`), then trains on 100% of valid rows (`90%` train / `10%` val, capped at 1,000 val rows).
- **Metadata-Only Centaur Loop:** Trial 0 establishes a seeded Optuna baseline; Trials 1+ query Gemini 3.1 Pro Preview using only dataset counts, hyperparameter configs, `eval_curve`, `generalization_gap`, `sec_per_step`, `overfit_rebound`, `plateau_detected`, and failure diagnostics (no raw dataset text leaves the runtime during tuning).
- **Autonomous OOM & Overfitting Safeguards:** Recovers from CUDA Out-of-Memory errors by adjusting `batch_size` and `num_layers`, uses cosine LR scheduling, Attention + MLP LoRA (`q/k/v/o_proj` + `gate/up/down_proj`), `EarlyStoppingCallback(patience=1)`, and `load_best_model_at_end=True`.
- **Colab-Native & Zero Extra Infra:** Runs directly in a single Google Colab Pro notebook (L4 / A100 / T4) with local SSD weight caching (`/content/hf_cache`), Google Drive persistence (`trials.db`), and zero external API keys or web UI servers.
- **One-Click Apple Silicon Mac Export:** Merges the winning LoRA adapter (`merge_and_unload()`) into `fp16` weights (~3.1 GB) and packages `run_on_mac.py` (supporting **4-bit MLX ~1.0 GB** and **PyTorch MPS**) into `centaur_qwen25_mac.zip`.

---

## Project Structure

```text
mac_client/
├── app.py                     # Colab-native autonomous runner: run_in_colab() & run_autonomous_pipeline()
├── kaggle_ingestor.py         # Universal CSV/JSON/JSONL/ZIP ingestion & schema profiling
├── prepare_data.py            # Prompt/completion formatting & 90/10 JSONL splitting
├── agent.py                   # CentaurTuningAgent (Optuna Trial 0 + Gemini Trials 1+, fail-loudly)
├── gemini_reasoner.py         # Metadata-only Gemini 3.1 Pro advisor & auto-planner
├── colab_runner.py            # ColabLocalClient (GPU verification, local /content/hf_cache, Drive persistence)
├── train_serverless.py        # Attention+MLP LoRA trainer, -100 prompt masking, early stopping
├── apple_silicon_export.py    # LoRA merge & downloadable Mac bundle (.zip) with run_on_mac.py
├── logger.py                  # SQLite TrialLogger (trials.db)
├── config.py                  # Search space (SEARCH_SPACE), TuningConfig, strict validation
├── colab_tuning.ipynb         # Colab Pro notebook entrypoint
├── tests/                     # 24 unit & mocked integration tests
├── EXPERIMENT_RUNS.md         # Detailed log of all 13 Colab Pro runs
├── EXPERIMENT_RUNS_SIMPLE.md  # Plain-English run-by-run summary
└── PROJECT_ARCHITECTURE_AND_BENCHMARK.md
```

---

## Quick Start (Google Colab Pro)

1. Upload `mac_client/` to Google Drive at `MyDrive/BE_project/mac_client/`.
2. Open [`mac_client/colab_tuning.ipynb`](mac_client/colab_tuning.ipynb) in Google Colab and select **Runtime → Change runtime type → L4 GPU** (or **A100**).
3. Run Cells 1–2 to mount Drive and install dependencies (`optuna`, `transformers`, `peft`, `accelerate`, `datasets`).
4. Run the autonomous Kaggle-to-Mac pipeline in a Colab cell:
   ```python
   %cd /content/drive/MyDrive/BE_project
   from mac_client.app import run_in_colab
   run_in_colab()
   ```
   Upload any Kaggle `.csv`/`.json`/`.jsonl`/`.zip` when prompted—`centaur_qwen25_mac.zip` will download automatically when finished.

---

## Running on 16 GB Apple Silicon Mac

Unzip `centaur_qwen25_mac.zip` and run offline inference via **MLX** (recommended, converts to ~1.0 GB 4-bit on first run):

```bash
cd ~/Downloads/centaur_qwen25_mac
pip install mlx-lm
python3 run_on_mac.py --backend mlx --quantize-4bit
```

Or run with **PyTorch MPS**:
```bash
python3 run_on_mac.py --backend mps
```

---

## Verified Benchmark Results

### 1. Controlled A/B Benchmark (NVIDIA L4, 4,000 Train / 400 Val Alpaca, 400 Steps, 5 Trials)
| Metric | Non-Centaur (Optuna-Only) | Centaur (Optuna + Gemini 3.1 Pro) |
| :--- | :--- | :--- |
| **Best `val_loss`** | `1.2452` (Trial 3) | **`1.2443`** (Trial 1) |
| **Time to Best** | ~23m 48s (`1428 s`) | **~6m 46s (`406 s`, 3.5× faster)** |
| **Total Runtime** | `1700.8 s` (28m 21s) | **`1166.4 s` (19m 26s, 31.4% faster)** |

### 2. Full-Dataset Autonomous Case Studies
- **Medical Q&A (A100, `15,407` train / `1,000` val, `1,000` steps):** `val_loss` improved from `1.2041` (Trial 0) → **`1.0306`** (Trial 3) with zero overfitting; verified offline on a 16 GB MacBook Air (`max |W_tuned - W_base| = 0.008270` on last layer `q_proj`).
- **Global Employment Law & OOM Self-Recovery (L4, `21,002` train / `1,000` val, `1,200` steps, `1024` seq):** Recovered from two CUDA OOM failures (Trial 0 `bs=8` and Trial 2 `layers=24`) to reach **`1.5774`** (Trial 4) with zero overfitting.

---

## Running Unit Tests

```bash
python3 -m unittest discover -s mac_client/tests -v
```
All **24** unit and mocked integration tests pass locally on macOS.
