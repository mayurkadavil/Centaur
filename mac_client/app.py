"""Colab-native autonomous pipeline: upload any Kaggle dataset -> Centaur LoRA tune -> download Apple Silicon bundle."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from .apple_silicon_export import create_apple_silicon_bundle, merge_and_save_hf_model
from .colab_runner import run_colab_tuning
from .gemini_reasoner import GeminiReasoner
from .kaggle_ingestor import (
    convert_kaggle_dataset_to_jsonl,
    inspect_dataset_profile,
    prepare_full_dataset_to_jsonl,
)


def run_autonomous_pipeline(
    dataset_file: str | Path,
    work_dir: str | Path = "/content/centaur_app_run",
    volume_dir: str | Path = "/content/drive/MyDrive/lora_tuning",
    gemini_api_key: str | None = None,
    verify_gpu: bool = True,
    train_fn: Callable[..., dict[str, Any]] | None = None,
    merge_fn: Callable[..., Path] | None = None,
    reasoner_override: Any | None = None,
    optuna_module: Any | None = None,
) -> dict[str, Any]:
    """Fully autonomous pipeline: inspect dataset -> Gemini picks plan -> full-dataset Centaur -> Mac .zip."""
    work_root = Path(work_dir)
    data_dir = work_root / "data"
    merged_dir = work_root / "merged_model"
    export_dir = work_root / "export"

    profile = inspect_dataset_profile(dataset_file)
    reasoner = reasoner_override if reasoner_override is not None else GeminiReasoner(api_key=gemini_api_key)
    plan = reasoner.recommend_training_plan(profile)

    print(
        f"[AutoPlan] Columns: '{plan['prompt_col']}' -> '{plan['completion_col']}' | "
        f"n_trials={plan['n_trials']}, max_steps={plan['max_steps']}, max_seq_length={plan['max_seq_length']}\n"
        f"[AutoPlan] Rationale: {plan['rationale']}",
        flush=True,
    )

    ds_info = prepare_full_dataset_to_jsonl(
        file_path=dataset_file,
        output_dir=data_dir,
        prompt_col=plan["prompt_col"],
        completion_col=plan["completion_col"],
        system_instruction=plan["system_instruction"],
    )

    summary = run_colab_tuning(
        train_path=ds_info["train_path"],
        val_path=ds_info["val_path"],
        volume_dir=volume_dir,
        n_trials=plan["n_trials"],
        max_steps=plan["max_steps"],
        max_seq_length=plan["max_seq_length"],
        gemini_api_key=gemini_api_key,
        use_advisor=True,
        verify_gpu=verify_gpu,
        train_fn=train_fn,
        reasoner_override=reasoner,
        optuna_module=optuna_module,
    )

    best_trial = summary.get("best_trial")
    if not isinstance(best_trial, dict):
        raise RuntimeError("Tuning did not produce a completed best_trial.")

    best_idx = int(best_trial["trial_number"])
    best_adapter_dir = Path(volume_dir) / "adapters" / f"qwen25_lora_centaur_t{best_idx}"
    merger = merge_fn or merge_and_save_hf_model
    merged_path = merger(adapter_dir=best_adapter_dir, output_dir=merged_dir)

    bundle = create_apple_silicon_bundle(
        merged_model_dir=merged_path,
        export_dir=export_dir,
        bundle_name="centaur_qwen25_mac",
    )

    return {
        "plan": plan,
        "dataset": ds_info,
        "summary": summary,
        "merged_model_dir": str(merged_path),
        "bundle": bundle,
    }


def run_pipeline_and_export(
    dataset_file: str | Path,
    prompt_col: str,
    completion_col: str,
    system_instruction: str = "",
    work_dir: str | Path = "/content/centaur_app_run",
    volume_dir: str | Path = "/content/drive/MyDrive/lora_tuning",
    max_train: int = 4000,
    max_val: int = 400,
    n_trials: int = 5,
    max_steps: int = 400,
    max_seq_length: int = 512,
    gemini_api_key: str | None = None,
    use_advisor: bool = True,
    verify_gpu: bool = True,
    train_fn: Callable[..., dict[str, Any]] | None = None,
    merge_fn: Callable[..., Path] | None = None,
    reasoner_override: Any | None = None,
    optuna_module: Any | None = None,
) -> dict[str, Any]:
    """Explicit-config pipeline kept for programmatic/test callers."""
    work_root = Path(work_dir)
    data_dir = work_root / "data"
    merged_dir = work_root / "merged_model"
    export_dir = work_root / "export"

    ds_info = convert_kaggle_dataset_to_jsonl(
        file_path=dataset_file,
        output_dir=data_dir,
        prompt_col=prompt_col,
        completion_col=completion_col,
        system_instruction=system_instruction,
        max_train=max_train,
        max_val=max_val,
    )

    summary = run_colab_tuning(
        train_path=ds_info["train_path"],
        val_path=ds_info["val_path"],
        volume_dir=volume_dir,
        n_trials=n_trials,
        max_steps=max_steps,
        max_seq_length=max_seq_length,
        gemini_api_key=gemini_api_key,
        use_advisor=use_advisor,
        verify_gpu=verify_gpu,
        train_fn=train_fn,
        reasoner_override=reasoner_override,
        optuna_module=optuna_module,
    )

    best_trial = summary.get("best_trial")
    if not isinstance(best_trial, dict):
        raise RuntimeError("Tuning did not produce a completed best_trial.")

    best_idx = int(best_trial["trial_number"])
    best_adapter_dir = Path(volume_dir) / "adapters" / f"qwen25_lora_centaur_t{best_idx}"
    merger = merge_fn or merge_and_save_hf_model
    merged_path = merger(adapter_dir=best_adapter_dir, output_dir=merged_dir)

    bundle = create_apple_silicon_bundle(
        merged_model_dir=merged_path,
        export_dir=export_dir,
        bundle_name="centaur_qwen25_mac",
    )

    return {
        "dataset": ds_info,
        "summary": summary,
        "merged_model_dir": str(merged_path),
        "bundle": bundle,
    }


def run_in_colab(
    work_dir: str = "/content/centaur_app_run",
    volume_dir: str = "/content/drive/MyDrive/lora_tuning",
) -> dict[str, Any]:
    """Interactive Colab-only flow: upload Kaggle file -> autonomous Centaur -> download Mac .zip."""
    from google.colab import files  # type: ignore[import-not-found]

    uploaded = files.upload()
    if not uploaded:
        raise RuntimeError("No dataset file was uploaded.")
    dataset_file = next(iter(uploaded.keys()))
    print(f"Uploaded: {dataset_file}", flush=True)

    result = run_autonomous_pipeline(
        dataset_file=dataset_file,
        work_dir=work_dir,
        volume_dir=volume_dir,
    )
    print("\n=== COMPLETE ===", flush=True)
    print("Best Trial:", result["summary"]["best_trial"], flush=True)
    print("Mac Bundle:", result["bundle"]["zip_path"], f"({result['bundle']['size_mb']} MB)", flush=True)
    files.download(result["bundle"]["zip_path"])
    return result
