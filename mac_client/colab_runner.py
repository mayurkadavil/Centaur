"""Autonomous Google Colab Pro runner using Colab GPU + Google Drive + Gemini (no RunPod/DeepInfra)."""

from __future__ import annotations

import argparse
import json
import os
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .agent import CentaurTuningAgent
from .config import HARD_MAX_STEPS, HARD_MAX_TRIALS, TuningConfig
from .gemini_reasoner import GeminiConfig, GeminiReasoner
from .logger import TrialLogger
from .train_serverless import persist_dataset_to_volume, run_lora_training


class ColabGpuError(RuntimeError):
    """Raised when Colab runtime has no CUDA GPU attached."""


def detect_colab_gpu() -> dict[str, Any]:
    """Verify CUDA GPU availability on Colab and report device capabilities."""
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ColabGpuError("PyTorch is not installed in this environment.") from exc

    if not torch.cuda.is_available():
        raise ColabGpuError(
            "No CUDA GPU detected. In Colab, go to Runtime -> Change runtime type -> "
            "select L4 (recommended for Colab Pro), T4, or A100."
        )

    props = torch.cuda.get_device_properties(0)
    vram_gb = round(props.total_memory / (1024**3), 2)
    bf16_supported = bool(torch.cuda.is_bf16_supported())
    return {
        "device_name": str(torch.cuda.get_device_name(0)),
        "vram_gb": vram_gb,
        "bf16_supported": bf16_supported,
        "dtype": "bfloat16" if bf16_supported else "float16",
    }


@dataclass(frozen=True)
class ColabJobResult:
    job_id: str
    status: str
    output: dict[str, Any]
    execution_sec: float
    cost_usd: float = 0.0


class ColabLocalClient:
    """In-process execution backend for Google Colab Pro (replaces RunPodClient)."""

    def __init__(
        self,
        volume_path: str | Path = "/content/drive/MyDrive/lora_tuning",
        hf_cache_dir: str | Path | None = None,
        train_fn: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        self.volume_path = Path(volume_path)
        self.volume_path.mkdir(parents=True, exist_ok=True)
        for sub in ("datasets", "tokenized_cache", "adapters"):
            (self.volume_path / sub).mkdir(parents=True, exist_ok=True)

        # Cache multi-GB Hugging Face weights on Colab's local SSD (/content/hf_cache)
        # when available to avoid Google Drive FUSE corruption and slow reads.
        if hf_cache_dir is not None:
            self.hf_cache_path = Path(hf_cache_dir)
        elif Path("/content").is_dir():
            self.hf_cache_path = Path("/content/hf_cache")
        else:
            self.hf_cache_path = self.volume_path / "hf_cache"
        self.hf_cache_path.mkdir(parents=True, exist_ok=True)

        hf_cache = str(self.hf_cache_path)
        os.environ["HF_HOME"] = hf_cache
        os.environ["TRANSFORMERS_CACHE"] = hf_cache
        os.environ["HF_DATASETS_CACHE"] = str(self.hf_cache_path / "datasets")
        self._train_fn = train_fn or run_lora_training

    def upload_dataset(
        self,
        dataset_id: str,
        train_jsonl: str,
        val_jsonl: str,
        **_kwargs: Any,
    ) -> ColabJobResult:
        t0 = time.monotonic()
        out = persist_dataset_to_volume(
            dataset_id=dataset_id,
            train_jsonl=train_jsonl,
            val_jsonl=val_jsonl,
            volume_path=self.volume_path,
        )
        return ColabJobResult(
            job_id=f"colab_upload_{dataset_id}",
            status="COMPLETED",
            output=out,
            execution_sec=time.monotonic() - t0,
        )

    def run_training_trial(
        self,
        dataset_id: str,
        params: dict[str, Any],
        max_steps: int,
        max_seq_length: int,
        trial_id: str,
        **_kwargs: Any,
    ) -> ColabJobResult:
        t0 = time.monotonic()
        out = self._train_fn(
            dataset_id=dataset_id,
            trial_id=trial_id,
            params=params,
            max_steps=max_steps,
            max_seq_length=max_seq_length,
            volume_path=self.volume_path,
        )
        return ColabJobResult(
            job_id=f"colab_train_{trial_id}",
            status="COMPLETED",
            output=out,
            execution_sec=time.monotonic() - t0,
        )


def run_colab_tuning(
    train_path: str | Path,
    val_path: str | Path,
    volume_dir: str | Path = "/content/drive/MyDrive/lora_tuning",
    n_trials: int = 3,
    max_steps: int = 200,
    max_seq_length: int = 512,
    gemini_api_key: str | None = None,
    colab_model: str | None = None,
    use_advisor: bool = True,
    verify_gpu: bool = True,
    hf_cache_dir: str | Path | None = None,
    train_fn: Callable[..., dict[str, Any]] | None = None,
    reasoner_override: Any | None = None,
    optuna_module: Any | None = None,
) -> dict[str, Any]:
    """Run completely agentic Centaur LoRA tuning on Google Colab Pro with Gemini."""
    if n_trials < 1 or n_trials > HARD_MAX_TRIALS:
        raise ValueError(f"n_trials must be between 1 and {HARD_MAX_TRIALS}, got {n_trials}")
    if max_steps < 1 or max_steps > HARD_MAX_STEPS:
        raise ValueError(f"max_steps must be between 1 and {HARD_MAX_STEPS}, got {max_steps}")

    gpu_info = detect_colab_gpu() if verify_gpu else {"device_name": "mocked", "dtype": "bfloat16"}
    if verify_gpu:
        print(
            f"[Colab Pro] Using GPU: {gpu_info['device_name']} "
            f"({gpu_info['vram_gb']} GB VRAM, {gpu_info['dtype']})"
        )

    vol = Path(volume_dir)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    results_dir = vol / "results" / f"run_{stamp}_{uuid.uuid4().hex[:6]}"
    results_dir.mkdir(parents=True, exist_ok=True)

    config = TuningConfig(
        n_trials=n_trials,
        max_steps=max_steps,
        max_seq_length=max_seq_length,
    )
    cloud_client = ColabLocalClient(
        volume_path=vol,
        hf_cache_dir=hf_cache_dir,
        train_fn=train_fn,
    )
    trial_logger = TrialLogger(results_dir / "trials.db")
    gemini_cfg = GeminiConfig(colab_model=colab_model) if colab_model else GeminiConfig()
    reasoner = (
        reasoner_override
        if reasoner_override is not None
        else (GeminiReasoner(api_key=gemini_api_key, config=gemini_cfg) if use_advisor else None)
    )

    agent = CentaurTuningAgent(
        config=config,
        cloud_client=cloud_client,  # type: ignore[arg-type]
        trial_logger=trial_logger,
        reasoner=reasoner,
        optuna_module=optuna_module,
    )
    summary = agent.run(train_path=train_path, val_path=val_path)
    summary["gpu_info"] = gpu_info
    summary["results_dir"] = str(results_dir)
    (results_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run autonomous Centaur LoRA tuning on Google Colab Pro.")
    parser.add_argument("--train", required=True, help="Path to train.jsonl")
    parser.add_argument("--val", required=True, help="Path to val.jsonl")
    parser.add_argument(
        "--volume-dir",
        default="/content/drive/MyDrive/lora_tuning",
        help="Persistent directory on Google Drive",
    )
    parser.add_argument("--trials", type=int, default=3, help="Number of Optuna/Centaur trials (max 20)")
    parser.add_argument("--steps", type=int, default=200, help="Training steps per trial (max 1500)")
    parser.add_argument("--max-seq-length", type=int, default=512, help="Max sequence length")
    parser.add_argument("--no-advisor", action="store_true", help="Run pure Optuna TPE without Gemini")
    args = parser.parse_args()

    summary = run_colab_tuning(
        train_path=args.train,
        val_path=args.val,
        volume_dir=args.volume_dir,
        n_trials=args.trials,
        max_steps=args.steps,
        max_seq_length=args.max_seq_length,
        use_advisor=not args.no_advisor,
    )
    print(f"\nResults saved to: {summary['results_dir']}")
    print(json.dumps({"best_trial": summary["best_trial"]}, indent=2))


if __name__ == "__main__":
    main()
