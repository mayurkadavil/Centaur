# Centaur Tuning Story: Run-by-Run in Simple English

This document explains every test run we did on Google Colab Pro in plain, everyday English—showing what went wrong, what we fixed, and how **Centaur (Optuna + Gemini AI)** improved over **Optuna alone**.

---

## Quick Glossary
- **Validation Loss (`val_loss`):** How much the AI is still "guessing" on unseen test questions. **Lower is better.**
- **Overfitting:** When the AI memorizes the practice questions instead of actually learning—its practice score looks great, but its test score gets worse.
- **Optuna-Only (Non-Centaur):** A traditional math-based tuner that guesses settings without understanding what they mean.
- **Centaur (Optuna + Gemini):** Pairs Optuna's starting guess with **Gemini 3.1 Pro**, which reads the training results like a human engineer and picks smarter settings next.

---

## Run 1 — The Broken Model File (T4 GPU)
- **What happened:** All 3 trials crashed immediately before training even started (`SafetensorError`).
- **Why:** The 3 GB base AI model was being saved onto Google Drive, and Google Drive corrupted the large file during download.
- **How we fixed it:** Moved the model download cache onto Colab's fast local disk (`/content/hf_cache`), while keeping your final results and saved adapters on Google Drive.

---

## Run 2 — Optuna Alone on a Slow GPU (T4 GPU)
- **Best score:** `1.4547`
- **What happened:** Gemini didn't respond because Colab had retired the older `gemini-2.5-flash` name, so the system quietly fell back to Optuna alone.
- **Why it mattered:** On its second try, Optuna guessed a slow setting that took **39 minutes** for one trial and actually got a **worse** score (`1.5077`).
- **How we fixed it:** Switched to **`google/gemini-3.1-pro-preview`** (the strongest model available in Colab Pro) and made the program crash loudly if Gemini ever fails instead of silently falling back.

---

## Run 3 — First Working Centaur Run (L4 GPU)
- **Best score:** `1.2881` (Trial 1)
- **What happened:** Gemini jumped straight in on Trial 1 and dropped the score from `1.4427` down to **`1.2881`**. On Trial 2, Gemini pushed the settings too hard (`2.9376`) and the model memorized the small 200-example dataset.
- **What we learned:** Gemini was already much smarter than Optuna on Trial 1, but it needed speed and overfitting warning signals so it wouldn't push too hard.

---

## Run 4 — Teaching Gemini About Speed & Overfitting (A100 GPU)
- **Best score:** `1.2966` (Trial 2, in just **26 seconds**)
- **What happened:** We added speed (`sec_per_step`) and overfitting (`generalization_gap`) metrics to Gemini's report. On an A100 GPU, Gemini found a great setting (`1.2966`) in **26 seconds** with zero overfitting.
- **What we learned:** Gemini learned to stay fast and avoid overfitting, though it was slightly too cautious on Trial 1 (`1.6946`).

---

## Run 5 — Giving Gemini the Full Learning Curve (L4 GPU)
- **Best score:** `1.3228` (Trial 2)
- **What happened:** We let Gemini see how the score changed *during* training (every 50 steps) and added automatic checkpoint saving so the best halfway model is kept.
- **What we saw:** Gemini read the curve like a human: on Trial 1 it saw the model peak at step 100 (`1.3265`) and start memorizing afterward, so on Trial 2 it added restraint and got **`1.3228`**.

---

## Run 6 — First Head-to-Head Test: Optuna vs. Centaur (A100 GPU, 5 Trials Each)
- **Optuna-Only:** Best score **`1.2504`** in **404.6 seconds** (`6m 45s`)
- **Centaur:** Best score `1.3238` in **199.4 seconds** (`3m 19s`)
- **What happened:** Centaur was **2× faster** and beat Optuna on Trials 1 and 2, but Optuna got lucky in Trials 3–4 by trying 24 layers and smaller batches—while Gemini got stuck making tiny tweaks around 16 layers.
- **How we fixed it:** Added **plateau detection** so whenever Gemini gets stuck in a flat spot, it is forced to jump out and test untried layer counts and scaling values.

---

## Run 7 — Head-to-Head After Fixing the Stuck Loop (L4 GPU, 5 Trials Each)
- **Optuna-Only:** Best score **`1.2499`** (found on **Trial 3**) in **602.2 seconds** (`10m 02s`)
- **Centaur:** Best score **`1.2506`** (found on **Trial 1**) in **393.3 seconds** (`6m 33s`)
- **What happened:** With the plateau fix, Gemini jumped straight to 24 layers on **Trial 1** and matched Optuna's best score **two trials earlier** and **35% faster** overall. On Trial 3, our early-stopping safety net also caught overfitting at step 150 and stopped early to save GPU time.

---

## Run 8 — Confirming Consistency (L4 GPU, 5 Trials Each)
- **Optuna-Only:** Best score `1.2499` in **598.1 seconds**
- **Centaur:** Best score `1.2541` in **436.7 seconds** (**27% faster**)
- **What happened:** Confirmed the same pattern—Centaur improved steadily (`1.4494 → 1.2775 → 1.2606 → 1.2541`) in much less time. However, because we were still using only **200 practice examples**, trials with high capacity still started memorizing near the end.

---

## Run 9 — Scaling Up to a Real-World Dataset (L4 GPU, 4,000 Examples)
- **Best score:** **`1.2479`** (Trial 3)
- **What happened:** We increased the dataset 20× (from `200` to **`4,000` training examples** and `400` validation questions) and trained for `400` steps.
- **Why it was a breakthrough:** **Overfitting vanished completely.** Every single trial improved smoothly from start to finish without rebounding, proving the model was genuinely learning rather than memorizing.

---

## Run 10 — Upgrading What LoRA Trains: Attention + MLP (L4 GPU, 4,000 Examples)
- **Best score:** **`1.2427`** *(lowest score overall!)* (Trial 3)
- **What happened:** Previously, LoRA only updated the AI's **Attention** layers ("reading/connecting"). We updated it to also train the **MLP** layers ("thinking/knowledge").
- **Result:** Every trial improved, pushing our best validation loss to an all-time low of **`1.2427`**, again with zero overfitting.

---

## Run 11 — Final Head-to-Head Benchmark (L4 GPU, 4,000 Examples, 400 Steps)
- **Optuna-Only:** Best score `1.2452` (found on **Trial 3**, ~23m 48s in) | Total time: **28m 21s** (`1700.8s`)
- **Centaur (Optuna + Gemini):** Best score **`1.2443`** (found on **Trial 1**, ~6m 46s in) | Total time: **19m 26s** (`1166.4s`)
- **Final Verdict:** On a real-world 4,000-example dataset, **Centaur beat Optuna-Only in both accuracy (`1.2443` vs `1.2452`) and speed (`31.4%` faster overall, and `3.5×` faster to find the best model)**—with zero overfitting across all 10 trials.

---

## Run 12 — Full-Dataset Autonomous Medical Q&A App Run (A100 GPU, 16,407 Examples)
- **Best score:** **`1.0306`** *(lowest validation loss of the entire project!)* (Trial 3)
- **What happened:** We uploaded a raw Kaggle Medical Q&A zip file (`archive (3).zip`) with **16,407 examples** (`15,407` train / `1,000` validation) and gave **zero manual settings**.
- **What Gemini did:** Automatically picked `'question' -> 'answer'`, chose `5` trials × `1,000` steps, and steadily improved the score (`1.2041 → 1.0593 → 1.0367 → 1.0306`) with zero overfitting.
- **Outcome:** Merged the winning model and packaged it into `centaur_qwen25_mac.zip` ready to run offline on a 16 GB Apple Silicon Mac.

---

## Run 13 — Full-Dataset Autonomous Legal Q&A & Automatic OOM Recovery (L4 GPU, 22,002 Examples)
- **Best score:** **`1.5774`** (Trial 4)
- **What happened:** We uploaded a 33.9k-row Global Employment Law dataset (`archive (5).zip`). Gemini picked `1,200` steps and a longer `1024`-token context length so legal citations wouldn't get cut off.
- **How Gemini handled crashes:** Trial 0 (Optuna's `batch_size=8`) and Trial 2 (`24` layers) ran out of L4 GPU memory at `1024` tokens. Gemini noticed the crashes automatically, locked in memory-safe settings (`batch_size=4`, `16` layers), and pushed rank/LR up to steadily improve the score (`1.6259 → 1.6121 → 1.5774`) before exporting `centaur_qwen25_mac.zip`.
