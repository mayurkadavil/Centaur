"""Merge winning LoRA adapter and package for 16 GB Apple Silicon Mac inference."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

from .config import BASE_MODEL_NAME

_RUN_ON_MAC_SCRIPT = '''"""Local inference & interactive chat on Apple Silicon (16 GB Unified Memory)."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent / "model"


def run_with_mlx(prompt: str, max_tokens: int, quantize_4bit: bool) -> None:
    try:
        from mlx_lm import generate, load  # type: ignore[import-not-found]
        from mlx_lm.sample_utils import make_logits_processors, make_sampler  # type: ignore[import-not-found]
    except ImportError:
        print("mlx-lm not installed. Install for fastest Apple Silicon speed: pip install mlx-lm")
        sys.exit(1)

    target_dir = MODEL_DIR
    if quantize_4bit:
        q_dir = MODEL_DIR.parent / "model_mlx_4bit"
        if not q_dir.exists():
            print("Converting merged model to 4-bit MLX (~1.0 GB)...")
            subprocess.run(
                [sys.executable, "-m", "mlx_lm.convert", "--hf-path", str(MODEL_DIR), "--mlx-path", str(q_dir), "-q"],
                check=True,
            )
        target_dir = q_dir

    model, tokenizer = load(str(target_dir))
    sampler = make_sampler(temp=0.7)
    logits_processors = make_logits_processors(repetition_penalty=1.15)

    if prompt:
        print(
            generate(
                model,
                tokenizer,
                prompt=f"### Instruction:\\n{prompt}\\n\\n### Response:\\n",
                max_tokens=max_tokens,
                sampler=sampler,
                logits_processors=logits_processors,
            )
        )
        return

    print("Interactive Mac chat ready (type 'exit' to quit):")
    while True:
        user_in = input("\\nYou: ").strip()
        if user_in.lower() in {"exit", "quit"}:
            break
        formatted = f"### Instruction:\\n{user_in}\\n\\n### Response:\\n"
        reply = generate(
            model,
            tokenizer,
            prompt=formatted,
            max_tokens=max_tokens,
            sampler=sampler,
            logits_processors=logits_processors,
        )
        print(f"Model: {reply}")


def run_with_mps(prompt: str, max_tokens: int) -> None:
    import torch  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if device == "mps" else torch.float32
    print(f"Loading model on {device} ({dtype})...")
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), torch_dtype=dtype).to(device)
    model.eval()

    def _ask(text: str) -> str:
        formatted = f"### Instruction:\\n{text}\\n\\n### Response:\\n"
        inputs = tokenizer(formatted, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=True,
                temperature=0.7,
                repetition_penalty=1.15,
            )
        decoded = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return decoded.strip()

    if prompt:
        print(_ask(prompt))
        return

    print("Interactive Mac chat ready (type 'exit' to quit):")
    while True:
        user_in = input("\\nYou: ").strip()
        if user_in.lower() in {"exit", "quit"}:
            break
        print(f"Model: {_ask(user_in)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run your Centaur-tuned LLM on Apple Silicon Mac.")
    parser.add_argument("--prompt", default="", help="Single prompt to run (omit for interactive chat)")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--backend", choices=("mps", "mlx"), default="mps")
    parser.add_argument("--quantize-4bit", action="store_true", help="Convert to 4-bit MLX (~1 GB) on first run")
    args = parser.parse_args()

    if args.backend == "mlx":
        run_with_mlx(args.prompt, args.max_tokens, args.quantize_4bit)
    else:
        run_with_mps(args.prompt, args.max_tokens)


if __name__ == "__main__":
    main()
'''

_README_MAC = """# Running Your Centaur-Tuned Model on 16 GB Apple Silicon Mac

This bundle contains your merged `Qwen/Qwen2.5-1.5B-Instruct` LoRA fine-tuned model (~3.1 GB in `fp16`), ready for offline on-device inference on an M1/M2/M3/M4 Mac with 16 GB unified memory.

## Option 1: Fastest on Apple Silicon (MLX + optional 4-bit ~1.0 GB)
```bash
pip install mlx-lm
python3 run_on_mac.py --backend mlx --quantize-4bit
```

## Option 2: Standard PyTorch MPS (GPU-accelerated on Mac)
```bash
pip install torch transformers accelerate
python3 run_on_mac.py --backend mps
```

## Single-Prompt Test
```bash
python3 run_on_mac.py --backend mlx --prompt "Summarize the key insight from..."
```
"""


def merge_and_save_hf_model(
    adapter_dir: str | Path,
    output_dir: str | Path,
    base_model_name: str = BASE_MODEL_NAME,
    cache_dir: str | Path | None = None,
) -> Path:
    """Merge a PEFT LoRA adapter into the base model and save standalone fp16 weights + tokenizer."""
    import torch  # type: ignore[import-not-found]
    from peft import PeftModel  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

    adapter_p = Path(adapter_dir)
    if not adapter_p.is_dir():
        raise FileNotFoundError(f"LoRA adapter directory not found: {adapter_p}")

    out_p = Path(output_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    hf_cache = str(cache_dir) if cache_dir is not None else os.environ.get("HF_HOME")

    tokenizer = AutoTokenizer.from_pretrained(base_model_name, cache_dir=hf_cache, use_fast=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        cache_dir=hf_cache,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    peft_model = PeftModel.from_pretrained(base_model, str(adapter_p))
    merged = peft_model.merge_and_unload()
    merged.save_pretrained(str(out_p), safe_serialization=True)
    tokenizer.save_pretrained(str(out_p))
    return out_p


def create_apple_silicon_bundle(
    merged_model_dir: str | Path,
    export_dir: str | Path,
    bundle_name: str = "centaur_qwen25_mac",
) -> dict[str, Any]:
    """Package a merged model + Apple Silicon inference script into a downloadable .zip archive."""
    model_src = Path(merged_model_dir)
    if not model_src.is_dir():
        raise FileNotFoundError(f"Merged model directory not found: {model_src}")

    export_root = Path(export_dir)
    bundle_dir = export_root / bundle_name
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    target_model_dir = bundle_dir / "model"
    shutil.copytree(model_src, target_model_dir)
    (bundle_dir / "run_on_mac.py").write_text(_RUN_ON_MAC_SCRIPT, encoding="utf-8")
    (bundle_dir / "README_MAC.md").write_text(_README_MAC, encoding="utf-8")

    archive_base = export_root / bundle_name
    zip_path = Path(shutil.make_archive(str(archive_base), "zip", root_dir=str(export_root), base_dir=bundle_name))
    size_mb = round(zip_path.stat().st_size / (1024 * 1024), 2)

    return {
        "bundle_dir": str(bundle_dir),
        "zip_path": str(zip_path),
        "size_mb": size_mb,
    }
