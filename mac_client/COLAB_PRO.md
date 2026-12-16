# Running on Google Colab Pro (Zero RunPod / Zero DeepInfra)

This guide runs the **completely agentic Centaur LoRA tuning** pipeline on **Google Colab Pro** using:
- **Colab Pro GPU**: **L4 (24 GB)** recommended (supports `bfloat16`, fast, low compute-unit burn), or **T4 (16 GB)** / **A100**.
- **Google Drive**: Replaces the RunPod Network Volume at `/content/drive/MyDrive/lora_tuning` to persist `Qwen/Qwen2.5-1.5B-Instruct` weights, tokenized caches, LoRA adapters, and `trials.db`.
- **Gemini (`google.colab.ai`)**: Uses Colab's built-in Gemini access with **zero API keys**, with automatic fallback to `GEMINI_API_KEY` (from environment or Colab Secrets) if needed.

## Quick Start
1. Upload the lightweight `mac_client/` folder (just Python files, ~100 KB total) to Google Drive at `MyDrive/BE_project/mac_client/`.
2. Open [colab_tuning.ipynb](colab_tuning.ipynb) in Google Colab.
3. Select **Runtime -> Change runtime type -> L4 GPU** (or T4 / A100).
4. Run all cells.
   - Cell 1 mounts Google Drive and checks the GPU.
   - Cell 2 installs `optuna`, `transformers`, `peft`, `accelerate`, and `datasets` on Colab's fast network.
   - Cell 3 prepares a small `train.jsonl` and `val.jsonl` slice (or use your own JSONL files).
   - Cell 4 runs `run_colab_tuning(...)` autonomously—no human-in-the-loop prompt.

## Colab Pro Tips
- **Background execution:** Colab Pro keeps running if you close your browser tab.
- **Save compute units:** Uncomment `runtime.unassign()` in Cell 5 when running unattended so the L4/A100 GPU disconnects automatically once tuning finishes.
- **Metadata-only privacy:** `GeminiReasoner` sends only hyperparameter configs, dataset counts, and aggregate `val_loss`/`train_loss` metrics—never raw prompts or completions.
