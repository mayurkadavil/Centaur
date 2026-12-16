# Centaur LoRA Tuning Experiment Runs

Recorded Colab Pro tuning runs for `Qwen/Qwen2.5-1.5B-Instruct` (`n_trials=3`, `max_steps=200`, `max_seq_length=512`).

## Plain-English Overview
Across these runs, we tested an AI-assisted hyperparameter tuner (**Centaur**, which pairs Optuna with **Gemini 3.1 Pro Preview**) against Optuna alone:
- **Run 1** crashed before training because the model file saved on Google Drive got corrupted. Moving the model cache to Colab's local disk fixed this.
- **Run 2** ran on a slower T4 GPU without Gemini working, so Optuna guessed on its own—it took ~39 minutes for a single trial and couldn't beat the first baseline (`1.4547`).
- **Run 3** ran on an L4 GPU with Gemini 3.1 Pro active. Gemini immediately found a much better setting on Trial 1 (`1.2881`), though Trial 2 pushed too hard and memorized the training data (overfitting).
- **Run 4** ran on an A100 GPU after we gave Gemini speed and overfitting metrics. Gemini found a nearly identical best score (`1.2966`) in just **26 seconds** using half the layers and rank, with no overfitting.
- **Run 5** ran on an L4 GPU with mid-trial learning curves (`eval_curve`), cosine LR, and best-checkpoint restoration. Gemini spotted underfitting on Trial 0, pushed capacity on Trial 1 (`1.3265`), then read Trial 1's step-100 minimum + late rebound and regularized on Trial 2 (`1.3228`).
- **Run 6 (A/B Benchmark, A100, 5 trials each):** Centaur was **2× faster** (`199.4s` vs `404.6s`) and beat Optuna in Trials 1–2, but **Optuna-Only** achieved a lower `val_loss` (`1.2504` vs `1.3238`) in Trials 3–4 by exploring `num_layers=24`, `batch_size=4`, and higher `lora_alpha` (`32`/`128`), while Gemini plateaued around `num_layers=16, bs=8, alpha=2×rank`.
- **Run 7 (A/B Benchmark, L4, 5 trials each, after plateau fix):** Centaur matched Optuna's best quality (`1.2506` vs `1.2499`, a `0.0007` difference) **on Trial 1** (two trials earlier than Optuna's Trial 3), and finished all 5 trials **35% faster** (`393.3s` vs `602.2s`), with early stopping cutting off an overfitting Trial 3 at step 150.
- **Run 9 (L4, 4,000 train / 400 val real-world Alpaca dataset, 400 steps, 5 trials):** Zero overfitting across all 5 trials—every trial's `val_loss` decreased smoothly through step 400. Centaur improved steadily (`1.3738 → 1.2538 → 1.2493 → 1.2479`), achieving our lowest `val_loss` yet (**`1.2479`**).
- **Run 10 (L4, 4,000 train / 400 val, Attention + MLP LoRA, 400 steps, 5 trials):** Adding MLP projections (`gate_proj, up_proj, down_proj`) pushed the all-time best `val_loss` even lower to **`1.2427`** (Trial 3), with zero overfitting across all 5 trials.
- **Run 11 (Final A/B Benchmark, L4, 4,000 train / 400 val, 400 steps, 5 trials each):** **Centaur beat Non-Centaur (Optuna-Only) on both quality and speed**—achieving a lower `val_loss` (`1.2443` vs `1.2452`), finding it **3.5× faster** (Trial 1 at ~6m46s vs Trial 3 at ~23m48s), and finishing all 5 trials **31.4% faster** (`1166.4s` vs `1700.8s`).
- **Run 12 (A100, Autonomous Kaggle Medical Q&A `archive (3).zip`, 15,407 train / 1,000 val, 1,000 steps, 5 trials):** Gemini auto-configured columns (`question -> answer`), `n_trials=5`, `max_steps=1000`, and drove `val_loss` from `1.2041` down to **`1.0306`** (Trial 3) with zero overfitting, then merged and packaged `centaur_qwen25_mac.zip` for Apple Silicon.
- **Run 13 (L4, Autonomous Kaggle Global Employment Law `V3_global_workplace_law_qa`, 21,002 train / 1,000 val, 1,200 steps, `max_seq_length=1024`):** Trial 0 (`bs=8`) and Trial 2 (`layers=24`) hit 22 GB L4 OOM at 1024 context; Gemini automatically diagnosed both OOMs, locked `bs=4, layers=16` for memory safety, and improved `val_loss` from `1.6259` → `1.6121` → **`1.5774`** (Trial 4) before merging and exporting `centaur_qwen25_mac.zip`.

---

## Summary Comparison

| Run | Date (UTC) | GPU | Advisor | Best Trial | Best `val_loss` | Results Dir |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Run 1** | 2026-12-15 09:42 | Tesla T4 (14.56 GB) | — | Failed (`SafetensorError`) | — | `/content/drive/MyDrive/lora_tuning/results/run_20261215_094249_5536ba` |
| **Run 2** | 2026-12-15 10:15 | Tesla T4 (14.56 GB) | Optuna TPE fallback | Trial 0 (`optuna_tpe`) | `1.4547` | *(partial log)* |
| **Run 3** | 2026-12-15 11:11 | NVIDIA L4 (22.03 GB) | Gemini 3.1 Pro Preview | Trial 1 (`centaur_llm`) | **`1.2881`** | `/content/drive/MyDrive/lora_tuning/results/run_20261215_111141_12d38f` |
| **Run 4** | 2026-12-15 12:09 | NVIDIA A100-SXM4-40GB (39.49 GB) | Gemini 3.1 Pro Preview (efficiency-aware) | Trial 2 (`centaur_llm`) | **`1.2966`** | `/content/drive/MyDrive/lora_tuning/results/run_20261215_120956_51b030` |
| **Run 5** | 2026-12-15 12:46 | NVIDIA L4 (22.03 GB) | Gemini 3.1 Pro Preview (`eval_curve` + cosine + best-ckpt) | Trial 2 (`centaur_llm`) | **`1.3228`** | `/content/drive/MyDrive/lora_tuning/results/run_20261215_124623_c4fb5f` |
| **Run 6A** | 2026-12-15 13:12 | NVIDIA A100-SXM4-40GB (39.49 GB) | Optuna-Only (`use_advisor=False`, 5 trials) | Trial 3 (`optuna_tpe`) | **`1.2504`** | `/content/drive/MyDrive/lora_tuning/results/run_20261215_131210_f738d9` |
| **Run 6B** | 2026-12-15 13:18 | NVIDIA A100-SXM4-40GB (39.49 GB) | Centaur (`use_advisor=True`, 5 trials) | Trial 2 (`centaur_llm`) | `1.3238` | `/content/drive/MyDrive/lora_tuning/results/run_20261215_131850_fe144d` |
| **Run 7A** | 2026-12-15 13:49 | NVIDIA L4 (22.03 GB) | Optuna-Only (`use_advisor=False`, 5 trials) | Trial 3 (`optuna_tpe`) | **`1.2499`** | `/content/drive/MyDrive/lora_tuning/results/run_20261215_134935_699b6c` |
| **Run 7B** | 2026-12-15 13:59 | NVIDIA L4 (22.03 GB) | Centaur (`use_advisor=True`, 5 trials, plateau-escape) | Trial 1 (`centaur_llm`) | **`1.2506`** | `/content/drive/MyDrive/lora_tuning/results/run_20261215_135934_922345` |
| **Run 9** | 2026-12-15 15:07 | NVIDIA L4 (22.03 GB) | Centaur (`4,000` train / `400` val, `400` steps) | Trial 3 (`centaur_llm`) | **`1.2479`** | `/content/drive/MyDrive/lora_tuning/results/run_20261215_150736_63baac` |
| **Run 10** | 2026-12-15 15:48 | NVIDIA L4 (22.03 GB) | Centaur (`4,000` train / `400` val, Attn+MLP LoRA, `400` steps) | Trial 3 (`centaur_llm`) | **`1.2427`** | `/content/drive/MyDrive/lora_tuning/results/run_20261215_154814_357dd3` |
| **Run 11A** | 2026-12-15 16:29 | NVIDIA L4 (22.03 GB) | Non-Centaur / Optuna-Only (`4,000` train / `400` val, `400` steps) | Trial 3 (`optuna_tpe`) | `1.2452` | `/content/drive/MyDrive/lora_tuning/results/run_20261215_162919_a1100a` |
| **Run 11B** | 2026-12-15 16:57 | NVIDIA L4 (22.03 GB) | Centaur (`4,000` train / `400` val, `400` steps) | Trial 1 (`centaur_llm`) | **`1.2443`** | `/content/drive/MyDrive/lora_tuning/results/run_20261215_165735_f5d401` |
| **Run 12** | 2026-12-16 03:34 | NVIDIA A100-SXM4-40GB (39.49 GB) | Autonomous Centaur (`15,407` train / `1,000` val Medical Q&A, `1,000` steps) | Trial 3 (`centaur_llm`) | **`1.0306`** | *(merged & exported to `centaur_qwen25_mac.zip`)* |
| **Run 13** | 2026-12-16 07:03 | NVIDIA L4 (22.03 GB) | Autonomous Centaur (`21,002` train / `1,000` val Legal Q&A, `1,200` steps, `1024` seq) | Trial 4 (`centaur_llm`) | **`1.5774`** | *(merged & exported to `centaur_qwen25_mac.zip`)* |

---

## Run 1 — Tesla T4 (Failed Cache)
- **Failure:** `SafetensorError: Error while deserializing header: header too large` on Trials 0–2 caused by a corrupted `.safetensors` file in Google Drive FUSE `hf_cache`.
- **Fix applied:** Moved `HF_HOME` / `TRANSFORMERS_CACHE` to local Colab SSD (`/content/hf_cache`).

---

## Run 2 — Tesla T4 (Optuna TPE Baseline)
- **Trial 0 (`optuna_tpe`, Best):** `lr=3.57e-5`, `r=4`, `alpha=16`, `dropout=0.0`, `bs=8`, `ga=1`, `layers=8`, `warmup=50`, `wd=0.1`
  - `train_loss=1.3879`, `val_loss=1.4547`
- **Trial 1 (`optuna_tpe` fallback):** `lr=1.79e-5`, `r=16`, `alpha=16`, `dropout=0.1`, `bs=8`, `ga=4`, `layers=16`, `warmup=0`, `wd=0.05`
  - `train_loss=1.5193`, `val_loss=1.5077` (`38m55s`, Epoch 28/29)
- **Note:** `google/gemini-2.5-flash` was not in Colab Pro's model list and fell back to Optuna TPE. Switched default to `google/gemini-3.1-pro-preview` and removed silent fallback.

---

## Run 3 — NVIDIA L4 (Centaur with Gemini 3.1 Pro Preview)
- **Results dir:** `/content/drive/MyDrive/lora_tuning/results/run_20261215_111141_12d38f`
- **Trial 0 (`optuna_tpe`):** `lr=3.57e-5`, `r=4`, `alpha=16`, `dropout=0.0`, `bs=8`, `ga=1`, `layers=8`, `warmup=50`, `wd=0.1`
  - `train_loss=1.3716`, `val_loss=1.4427` (`38s`, Epoch 8/8)
- **Trial 1 (`centaur_llm`, Best):** `lr=1e-4`, `r=16`, `alpha=32`, `dropout=0.1`, `bs=4`, `ga=2`, `layers=16`, `warmup=50`, `wd=0.05`
  - `train_loss=1.0529` (final) / `1.3257` (avg), `val_loss=1.2881` (`55s` train / `60.12s` total, Epoch 8/8)
  - *Rationale:* Increased LoRA rank to 16, layers to 16, LR to 1e-4, and added dropout 0.1.
- **Trial 2 (`centaur_llm`):** `lr=2e-4`, `r=32`, `alpha=64`, `dropout=0.1`, `bs=4`, `ga=4`, `layers=24`, `warmup=100`, `wd=0.01`
  - `train_loss=0.0944`, `val_loss=2.9376` (`2m16s`, Epoch 15/16 — overfit)

---

## Run 4 — NVIDIA A100-SXM4-40GB (Centaur + Efficiency Signals & Early Stopping)
- **Results dir:** `/content/drive/MyDrive/lora_tuning/results/run_20261215_120956_51b030`
- **Trial 0 (`optuna_tpe`):** `lr=3.57e-5`, `r=4`, `alpha=16`, `dropout=0.0`, `bs=8`, `ga=1`, `layers=8`, `warmup=50`, `wd=0.1`
  - `train_loss=1.3879`, `val_loss=1.4528` (`21s`, Epoch 8/8)
  - Eval curve: `50→1.7478`, `100→1.6458`, `150→1.5023`, `200→1.4528`
- **Trial 1 (`centaur_llm`):** `lr=2.5e-5`, `r=4`, `alpha=16`, `dropout=0.1`, `bs=4`, `ga=1`, `layers=8`, `warmup=50`, `wd=0.1`
  - `train_loss=1.7840`, `val_loss=1.6946` (`23s`, Epoch 4/4)
  - Eval curve: `50→1.8203`, `100→1.7743`, `150→1.7199`, `200→1.6946`
  - *Rationale:* Reduced `effective_batch_size` to 4 and LR to 2.5e-5 while keeping 8 layers for minimal duration.
- **Trial 2 (`centaur_llm`, Best):** `lr=1e-4`, `r=8`, `alpha=16`, `dropout=0.0`, `bs=4`, `ga=1`, `layers=8`, `warmup=50`, `wd=0.05`
  - `train_loss=1.4015` (final) / `1.5006` (avg), `val_loss=1.2966` (`22s` train / `25.96s` total, Epoch 4/4)
  - Eval curve: `50→1.7337`, `100→1.3218`, `150→1.3004`, `200→1.2966`
  - *Rationale:* Kept fast `bs=4`, `layers=8` setup while raising `lora_rank` to 8 and `lr` to 1e-4.

---

## Run 5 — NVIDIA L4 (Centaur + `eval_curve`, Cosine LR & Best-Checkpoint Restoration)
- **Results dir:** `/content/drive/MyDrive/lora_tuning/results/run_20261215_124623_c4fb5f`
- **Trial 0 (`optuna_tpe`):** `lr=3.57e-5`, `r=4`, `alpha=16`, `dropout=0.0`, `bs=8`, `ga=1`, `layers=8`, `warmup=50`, `wd=0.1`
  - `train_loss=1.3746`, `val_loss=1.4472` (`45s`, Epoch 8/8)
  - Eval curve: `50→1.7472`, `100→1.6257`, `150→1.4719`, `200→1.4472`
- **Trial 1 (`centaur_llm`):** `lr=1.5e-4`, `r=16`, `alpha=32`, `dropout=0.0`, `bs=8`, `ga=1`, `layers=16`, `warmup=50`, `wd=0.01`
  - `train_loss=0.9206` (final), `val_loss=1.3265` (best checkpoint at step 100; `54s`, Epoch 8/8)
  - Eval curve: `50→1.3471`, `100→1.3265`, `150→1.3931`, `200→1.4134`
  - *Rationale:* Saw decreasing validation curve and underfitting on Trial 0; increased LR to 1.5e-4, rank to 16, and layers to 16.
- **Trial 2 (`centaur_llm`, Best):** `lr=1e-4`, `r=16`, `alpha=32`, `dropout=0.1`, `bs=8`, `ga=1`, `layers=16`, `warmup=50`, `wd=0.05`
  - `train_loss=1.0531` (final) / `1.3218` (avg), `val_loss=1.3228` (best checkpoint at step 100; `56s` train / `63.21s` total, Epoch 8/8)
  - Eval curve: `50→1.3723`, `100→1.3228`, `150→1.3346`, `200→1.3411`
  - *Rationale:* Spotted Trial 1's step-100 minimum followed by overfitting; regularized with `lr=1e-4`, `lora_dropout=0.1`, and `weight_decay=0.05`.

---

## Run 6 — A/B Benchmark on NVIDIA A100-SXM4-40GB (5 Trials Each)

### Run 6A — Optuna-Only (`use_advisor=False`, `404.6s` total)
- **Results dir:** `/content/drive/MyDrive/lora_tuning/results/run_20261215_131210_f738d9`
- **Trial 0:** `val_loss=1.4531` (`20s`, `r=4, alpha=16, lr=3.57e-5, bs=8×1, layers=8`)
- **Trial 1:** `val_loss=1.5121` (`1m32s`, `r=16, alpha=16, lr=1.79e-5, bs=8×4, layers=16`)
- **Trial 2:** `val_loss=1.3483` (`35s`, `r=64, alpha=16, lr=1.68e-4, bs=8×2, layers=8`)
- **Trial 3 (Best):** `val_loss=1.2504` (`2m05s`, `r=4, alpha=32, lr=6.75e-5, bs=4×4, layers=24, dropout=0.0, wd=0.01`)
- **Trial 4:** `val_loss=1.2596` (`1m12s`, `r=16, alpha=128, lr=2.17e-5, bs=4×2, layers=24, dropout=0.2, wd=0.1`)

### Run 6B — Centaur / Gemini 3.1 Pro Preview (`use_advisor=True`, `199.4s` total)
- **Results dir:** `/content/drive/MyDrive/lora_tuning/results/run_20261215_131850_fe144d`
- **Trial 0 (`optuna_tpe`):** `val_loss=1.4490` (`20s`, `r=4, alpha=16, lr=3.57e-5, bs=8×1, layers=8`)
- **Trial 1 (`centaur_llm`):** `val_loss=1.3257` (`28s`, `r=16, alpha=32, lr=1.5e-4, bs=8×1, layers=16`)
- **Trial 2 (`centaur_llm`, Best):** `val_loss=1.3238` (`29s`, `r=8, alpha=16, lr=1e-4, bs=8×1, layers=16, dropout=0.1, wd=0.05`)
- **Trial 3 (`centaur_llm`):** `val_loss=1.3244` (`29s`, `r=16, alpha=32, lr=1e-4, bs=8×1, layers=16, dropout=0.1, wd=0.05`)
- **Trial 4 (`centaur_llm`):** `val_loss=1.3259` (`29s`, `r=16, alpha=32, lr=8e-5, bs=8×1, layers=16, dropout=0.1, wd=0.05`)

---

## Run 7 — A/B Benchmark on NVIDIA L4 (5 Trials Each, After Plateau-Escape Fix)

### Run 7A — Optuna-Only (`use_advisor=False`, `602.2s` total)
- **Results dir:** `/content/drive/MyDrive/lora_tuning/results/run_20261215_134935_699b6c`
- **Trial 0:** `val_loss=1.4668` (`45s`, `r=4, alpha=16, lr=3.57e-5, bs=8×1, layers=8`)
- **Trial 1:** `val_loss=1.5125` (`2m57s`, `r=16, alpha=16, lr=1.79e-5, bs=8×4, layers=16`)
- **Trial 2:** `val_loss=1.3480` (`1m22s`, `r=64, alpha=16, lr=1.68e-4, bs=8×2, layers=8`)
- **Trial 3 (Best):** `val_loss=1.2499` (`2m15s`, `r=4, alpha=32, lr=6.75e-5, bs=4×4, layers=24`)
- **Trial 4:** `val_loss=1.2594` (`1m19s`, `r=16, alpha=128, lr=2.17e-5, bs=4×2, layers=24, dropout=0.2, wd=0.1`)

### Run 7B — Centaur / Gemini 3.1 Pro Preview (`use_advisor=True`, `393.3s` total)
- **Results dir:** `/content/drive/MyDrive/lora_tuning/results/run_20261215_135934_922345`
- **Trial 0 (`optuna_tpe`):** `val_loss=1.4495` (`46s`, `r=4, alpha=16, lr=3.57e-5, bs=8×1, layers=8`)
- **Trial 1 (`centaur_llm`, Best):** `val_loss=1.2506` (`1m15s`, `r=8, alpha=32, lr=1e-4, bs=4×2, layers=24`)
- **Trial 2 (`centaur_llm`):** `val_loss=1.2569` (`1m18s`, `r=16, alpha=64, lr=8e-5, bs=4×2, layers=24, dropout=0.1, wd=0.05`)
- **Trial 3 (`centaur_llm`):** `val_loss=1.2655` (`1m05s`, early-stopped at step 150/200; `r=16, alpha=128, lr=1.5e-4, bs=4×2, layers=28`)
- **Trial 4 (`centaur_llm`):** `val_loss=1.2877` (`59s`, `r=16, alpha=64, lr=1.2e-4, bs=4×2, layers=16`)

---

## Run 9 — NVIDIA L4 on Real-World Dataset (`4,000` Train / `400` Val, `400` Steps, `5` Trials)
- **Results dir:** `/content/drive/MyDrive/lora_tuning/results/run_20261215_150736_63baac`
- **Dataset:** `ds_49b82ecef14a` (`4000` train, `400` val from `tatsu-lab/alpaca`, `max_seq_length=512`)
- **Trial 0 (`optuna_tpe`):** `val_loss=1.3738` (`2m01s`, `r=4, alpha=16, lr=3.57e-5, bs=8×1, layers=8`)
  - Eval curve: `80→1.7588`, `160→1.4073`, `240→1.3805`, `320→1.3746`, `400→1.3738`
- **Trial 1 (`centaur_llm`):** `val_loss=1.2538` (`2m59s`, `r=8, alpha=64, lr=1.2e-4, bs=4×2, layers=24`)
  - Eval curve: `80→1.2852`, `160→1.2636`, `240→1.2585`, `320→1.2545`, `400→1.2538`
- **Trial 2 (`centaur_llm`):** `val_loss=1.2493` (`3m16s`, `r=16, alpha=128, lr=1.5e-4, bs=4×2, layers=28`)
  - Eval curve: `80→1.2731`, `160→1.2619`, `240→1.2555`, `320→1.2505`, `400→1.2493`
- **Trial 3 (`centaur_llm`, Best):** `val_loss=1.2479` (`3m00s` train / `193.87s` total, `r=32, alpha=128, lr=2e-4, bs=4×2, layers=24`)
  - Eval curve: `80→1.2777`, `160→1.2629`, `240→1.2557`, `320→1.2497`, `400→1.2479`
- **Trial 4 (`centaur_llm`):** `val_loss=1.2572` (`2m27s`, `r=32, alpha=128, lr=2.5e-4, bs=4×2, layers=16`)
  - Eval curve: `80→1.2834`, `160→1.2734`, `240→1.2649`, `320→1.2586`, `400→1.2572`

---

## Run 10 — NVIDIA L4 (`4,000` Train / `400` Val, Attention + MLP LoRA, `400` Steps, `5` Trials)
- **Results dir:** `/content/drive/MyDrive/lora_tuning/results/run_20261215_154814_357dd3`
- **Dataset:** `ds_49b82ecef14a` (`4000` train, `400` val from `tatsu-lab/alpaca`, `max_seq_length=512`)
- **Trial 0 (`optuna_tpe`):** `val_loss=1.3490` (`2m08s`, `r=4, alpha=16, lr=3.57e-5, bs=8×1, layers=8`)
  - Eval curve: `80→1.5107`, `160→1.3646`, `240→1.3531`, `320→1.3497`, `400→1.3490`
- **Trial 1 (`centaur_llm`):** `val_loss=1.2441` (`4m07s`, `r=8, alpha=64, lr=1.2e-4, bs=4×2, layers=24, dropout=0.1, wd=0.05`)
  - Eval curve: `80→1.2707`, `160→1.2562`, `240→1.2499`, `320→1.2452`, `400→1.2441`
- **Trial 2 (`centaur_llm`):** `val_loss=1.2464` (`4m38s`, `r=16, alpha=128, lr=1.5e-4, bs=4×2, layers=28, dropout=0.1, wd=0.01`)
  - Eval curve: `80→1.2744`, `160→1.2702`, `240→1.2552`, `320→1.2482`, `400→1.2464`
- **Trial 3 (`centaur_llm`, Best):** `val_loss=1.2427` (`3m55s` train / `251.09s` total, `r=16, alpha=64, lr=1.3e-4, bs=4×2, layers=24, dropout=0.0, wd=0.0`)
  - Eval curve: `80→1.2711`, `160→1.2560`, `240→1.2495`, `320→1.2435`, `400→1.2427`
- **Trial 4 (`centaur_llm`):** `val_loss=1.2508` (`3m03s`, `r=16, alpha=64, lr=1.3e-4, bs=4×2, layers=16, dropout=0.0, wd=0.0`)
  - Eval curve: `80→1.2834`, `160→1.2643`, `240→1.2565`, `320→1.2516`, `400→1.2508`

---

## Run 11 — Final A/B Benchmark on Real-World Dataset (L4, `4,000` Train / `400` Val, `400` Steps)

### Run 11A — Non-Centaur / Optuna-Only (`use_advisor=False`, `1700.8s` total)
- **Results dir:** `/content/drive/MyDrive/lora_tuning/results/run_20261215_162919_a1100a`
- **Trials:** `[1.3490, 1.3128, 1.3195, 1.2452, 1.2522]`
- **Best:** Trial 3 (`val_loss=1.2452`, `r=4, alpha=32, lr=6.75e-5, bs=4×4, layers=24`)

### Run 11B — Centaur / Optuna + Gemini 3.1 Pro (`use_advisor=True`, `1166.4s` total)
- **Results dir:** `/content/drive/MyDrive/lora_tuning/results/run_20261215_165735_f5d401`
- **Trials:** `[1.3486, 1.2443, 1.2455, 1.2532, 1.2472]`
- **Best:** Trial 1 (`val_loss=1.2443`, `r=8, alpha=64, lr=1e-4, bs=4×2, layers=24, wd=0.05`)

---

## Run 12 — Autonomous Kaggle Medical Q&A (`15,407` Train / `1,000` Val, `1,000` Steps, A100)
- **Dataset:** `ds_190c635cfd14` from `archive (3).zip` (`15,407` train, `1,000` val, `max_seq_length=512`)
- **Gemini Auto-Plan:** `'question' -> 'answer'`, `n_trials=5`, `max_steps=1000`, `max_seq_length=512`
- **Trial 0 (`optuna_tpe`):** `val_loss=1.2041` (`4m19s`, `r=4, alpha=16, lr=3.57e-5, bs=8×1, layers=8`)
  - Eval curve: `200→1.2963`, `400→1.2323`, `600→1.2121`, `800→1.2053`, `1000→1.2041`
- **Trial 1 (`centaur_llm`):** `val_loss=1.0593` (`9m05s`, `r=8, alpha=64, lr=1.2e-4, bs=4×2, layers=24, wd=0.05`)
  - Eval curve: `200→1.1330`, `400→1.0949`, `600→1.0734`, `800→1.0623`, `1000→1.0593`
- **Trial 2 (`centaur_llm`):** `val_loss=1.0367` (`10m17s`, `r=16, alpha=128, lr=1.5e-4, bs=4×2, layers=28, wd=0.05`)
  - Eval curve: `200→1.1277`, `400→1.0859`, `600→1.0573`, `800→1.0411`, `1000→1.0367`
- **Trial 3 (`centaur_llm`, Best):** `val_loss=1.0306` (`10m20s`, `r=32, alpha=128, lr=2e-4, bs=4×2, layers=28, wd=0.05`)
  - Eval curve: `200→1.1279`, `400→1.0887`, `600→1.0554`, `800→1.0359`, `1000→1.0306`
- **Trial 4 (`centaur_llm`):** `val_loss=1.0308` (`9m09s`, `r=32, alpha=128, lr=2.2e-4, bs=4×2, layers=24, wd=0.05`)
  - Eval curve: `200→1.1303`, `400→1.0916`, `600→1.0557`, `800→1.0366`, `1000→1.0308`
- **Export:** Merged Trial 3 LoRA adapter into `Qwen/Qwen2.5-1.5B-Instruct` and packaged `centaur_qwen25_mac.zip` for Apple Silicon.

---

## Run 13 — Autonomous Kaggle Global Employment Law (`21,002` Train / `1,000` Val, `1,200` Steps, `1024` Seq, L4)
- **Dataset:** `ds_84f58c18fb4c` from `archive (5).zip` (`21,002` train, `1,000` val, `max_seq_length=1024`)
- **Gemini Auto-Plan:** `'instruction' -> 'response'`, `n_trials=5`, `max_steps=1200`, `max_seq_length=1024`
- **Trial 0 (`optuna_tpe`):** Failed (`CUDA OutOfMemoryError` with `batch_size=8` at `seq_len=1024`).
- **Trial 1 (`centaur_llm`):** `val_loss=1.6259` (`29m20s`, `r=16, alpha=64, lr=1.5e-4, bs=4×2, layers=16, dropout=0.1, wd=0.05`)
  - *Gemini adapted to OOM by cutting `batch_size` to `4`.*
- **Trial 2 (`centaur_llm`):** Failed (`CUDA OutOfMemoryError` with `num_layers=24` at `seq_len=1024`).
- **Trial 3 (`centaur_llm`):** `val_loss=1.6121` (`27m54s`, `r=32, alpha=128, lr=1.8e-4, bs=4×2, layers=16`)
  - *Gemini diagnosed `layers=24` OOM, locked `layers=16`, and doubled `lora_rank` to `32`.*
- **Trial 4 (`centaur_llm`, Best):** `val_loss=1.5774` (`49m52s`, `r=64, alpha=128, lr=2.5e-4, bs=4×4, layers=16`)
  - Eval curve: `240→1.6603`, `480→1.6306`, `720→1.5975`, `960→1.5809`, `1200→1.5774`
- **Export:** Merged Trial 4 LoRA adapter into `Qwen/Qwen2.5-1.5B-Instruct` and packaged `centaur_qwen25_mac.zip`.
