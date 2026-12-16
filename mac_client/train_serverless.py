"""LoRA training worker: dataset validation, versioned tokenization cache, and PEFT training."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .config import (
    BASE_MODEL_NAME,
    DEFAULT_MAX_SEQ_LENGTH,
    DEFAULT_NETWORK_VOLUME_PATH,
    HARD_MAX_STEPS,
    validate_hyperparameters,
)

TOKENIZATION_CACHE_VERSION = "v1"


class DatasetValidationError(ValueError):
    """Raised when input JSONL dataset rows are malformed."""


class TokenizerLike(Protocol):
    eos_token_id: int | None
    pad_token_id: int | None

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ...


@dataclass(frozen=True)
class DatasetExample:
    prompt: str
    completion: str


def parse_and_validate_jsonl(jsonl_text: str) -> list[DatasetExample]:
    """Validate JSONL text requiring non-empty string 'prompt' and 'completion' fields."""
    if not isinstance(jsonl_text, str) or not jsonl_text.strip():
        raise DatasetValidationError("Dataset JSONL content must be a non-empty string.")

    examples: list[DatasetExample] = []
    for line_no, raw_line in enumerate(jsonl_text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            row = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise DatasetValidationError(f"Line {line_no}: invalid JSON ({exc})") from exc

        if not isinstance(row, dict):
            raise DatasetValidationError(f"Line {line_no}: expected JSON object, got {type(row).__name__}")

        prompt = row.get("prompt")
        completion = row.get("completion")
        if not isinstance(prompt, str) or not prompt.strip():
            raise DatasetValidationError(f"Line {line_no}: 'prompt' must be a non-empty string.")
        if not isinstance(completion, str) or not completion.strip():
            raise DatasetValidationError(f"Line {line_no}: 'completion' must be a non-empty string.")

        examples.append(DatasetExample(prompt=prompt, completion=completion))

    if not examples:
        raise DatasetValidationError("Dataset contains no valid examples.")
    return examples


def tokenize_example(
    example: DatasetExample,
    tokenizer: TokenizerLike,
    max_seq_length: int = DEFAULT_MAX_SEQ_LENGTH,
) -> dict[str, list[int]]:
    """Tokenize prompt + completion, masking prompt tokens (-100) and preserving both on truncation."""
    if max_seq_length < 4:
        raise ValueError(f"max_seq_length must be >= 4, got {max_seq_length}")

    prompt_ids = list(tokenizer.encode(example.prompt, add_special_tokens=False))
    completion_ids = list(tokenizer.encode(example.completion, add_special_tokens=False))

    if tokenizer.eos_token_id is not None:
        completion_ids.append(int(tokenizer.eos_token_id))

    if not prompt_ids:
        raise DatasetValidationError("Prompt tokenized to 0 tokens.")
    if not completion_ids:
        raise DatasetValidationError("Completion tokenized to 0 tokens.")

    total_len = len(prompt_ids) + len(completion_ids)
    if total_len > max_seq_length:
        # Preserve at least 1/3 of max_seq_length (or all if shorter) for trainable completion tokens,
        # while keeping prompt context in the remaining budget.
        min_completion_budget = min(len(completion_ids), max(1, max_seq_length // 3))
        max_prompt_budget = max_seq_length - min_completion_budget
        if len(prompt_ids) > max_prompt_budget:
            prompt_ids = prompt_ids[:max_prompt_budget]
        remaining_for_completion = max_seq_length - len(prompt_ids)
        completion_ids = completion_ids[:remaining_for_completion]

    input_ids = prompt_ids + completion_ids
    labels = ([-100] * len(prompt_ids)) + completion_ids
    attention_mask = [1] * len(input_ids)

    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
    }


def compute_tokenization_fingerprint(
    dataset_id: str,
    train_jsonl: str,
    val_jsonl: str,
    max_seq_length: int,
    base_model: str = BASE_MODEL_NAME,
    cache_version: str = TOKENIZATION_CACHE_VERSION,
) -> str:
    """Compute a versioned SHA-256 fingerprint so algorithm or data changes invalidate old caches."""
    h = hashlib.sha256()
    h.update(f"version={cache_version}\n".encode("utf-8"))
    h.update(f"model={base_model}\n".encode("utf-8"))
    h.update(f"dataset_id={dataset_id}\n".encode("utf-8"))
    h.update(f"max_seq_length={max_seq_length}\n".encode("utf-8"))
    h.update(hashlib.sha256(train_jsonl.encode("utf-8")).digest())
    h.update(hashlib.sha256(val_jsonl.encode("utf-8")).digest())
    return h.hexdigest()[:24]


def get_or_build_tokenized_cache(
    dataset_id: str,
    train_jsonl: str,
    val_jsonl: str,
    tokenizer: TokenizerLike,
    cache_dir: str | Path,
    max_seq_length: int = DEFAULT_MAX_SEQ_LENGTH,
    base_model: str = BASE_MODEL_NAME,
    cache_version: str = TOKENIZATION_CACHE_VERSION,
) -> tuple[dict[str, Any], bool]:
    """Load tokenized dataset from versioned cache or build and persist it.

    Returns (cache_payload, cache_hit).
    """
    fingerprint = compute_tokenization_fingerprint(
        dataset_id=dataset_id,
        train_jsonl=train_jsonl,
        val_jsonl=val_jsonl,
        max_seq_length=max_seq_length,
        base_model=base_model,
        cache_version=cache_version,
    )
    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    cache_file = cache_root / f"{dataset_id}_{fingerprint}.json"

    if cache_file.is_file():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        if cached.get("version") == cache_version and cached.get("fingerprint") == fingerprint:
            return cached, True

    train_examples = parse_and_validate_jsonl(train_jsonl)
    val_examples = parse_and_validate_jsonl(val_jsonl)

    tokenized_train = [tokenize_example(ex, tokenizer, max_seq_length=max_seq_length) for ex in train_examples]
    tokenized_val = [tokenize_example(ex, tokenizer, max_seq_length=max_seq_length) for ex in val_examples]

    payload = {
        "version": cache_version,
        "fingerprint": fingerprint,
        "base_model": base_model,
        "max_seq_length": max_seq_length,
        "train": tokenized_train,
        "val": tokenized_val,
    }
    cache_file.write_text(json.dumps(payload), encoding="utf-8")
    return payload, False


def persist_dataset_to_volume(
    dataset_id: str,
    train_jsonl: str,
    val_jsonl: str,
    volume_path: str | Path = DEFAULT_NETWORK_VOLUME_PATH,
) -> dict[str, Any]:
    """Validate and persist train/val JSONL files on the RunPod Network Volume."""
    safe_id = "".join(ch for ch in dataset_id if ch.isalnum() or ch in ("-", "_"))
    if not safe_id:
        raise DatasetValidationError("dataset_id must contain alphanumeric characters.")

    train_examples = parse_and_validate_jsonl(train_jsonl)
    val_examples = parse_and_validate_jsonl(val_jsonl)

    ds_dir = Path(volume_path) / "datasets" / safe_id
    ds_dir.mkdir(parents=True, exist_ok=True)
    train_path = ds_dir / "train.jsonl"
    val_path = ds_dir / "val.jsonl"

    train_path.write_text(train_jsonl, encoding="utf-8")
    val_path.write_text(val_jsonl, encoding="utf-8")

    return {
        "status": "uploaded",
        "dataset_id": safe_id,
        "num_train_examples": len(train_examples),
        "num_val_examples": len(val_examples),
        "train_path": str(train_path),
        "val_path": str(val_path),
    }


def run_lora_training(
    dataset_id: str,
    trial_id: str,
    params: dict[str, Any],
    max_steps: int,
    max_seq_length: int = DEFAULT_MAX_SEQ_LENGTH,
    volume_path: str | Path = DEFAULT_NETWORK_VOLUME_PATH,
) -> dict[str, Any]:
    """Run LoRA fine-tuning on GPU and return finite held-out validation metrics."""
    validated_params = validate_hyperparameters(params)
    if max_steps < 1 or max_steps > HARD_MAX_STEPS:
        raise ValueError(f"max_steps must be between 1 and {HARD_MAX_STEPS}, got {max_steps}")

    import torch  # type: ignore[import-not-found]

    if not torch.cuda.is_available():
        raise RuntimeError("CPU-only training is refused; a CUDA-enabled GPU is required.")

    from peft import LoraConfig, TaskType, get_peft_model  # type: ignore[import-not-found]
    from torch.utils.data import Dataset  # type: ignore[import-not-found]
    from transformers import (  # type: ignore[import-not-found]
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        EarlyStoppingCallback,
        Trainer,
        TrainingArguments,
    )

    vol = Path(volume_path)
    ds_dir = vol / "datasets" / dataset_id
    train_path = ds_dir / "train.jsonl"
    val_path = ds_dir / "val.jsonl"
    if not train_path.is_file() or not val_path.is_file():
        raise FileNotFoundError(f"Dataset '{dataset_id}' not found on Network Volume at {ds_dir}")

    train_jsonl = train_path.read_text(encoding="utf-8")
    val_jsonl = val_path.read_text(encoding="utf-8")

    hf_cache = os.environ.get("HF_HOME") or str(vol / "hf_cache")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME, cache_dir=hf_cache, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    cached, cache_hit = get_or_build_tokenized_cache(
        dataset_id=dataset_id,
        train_jsonl=train_jsonl,
        val_jsonl=val_jsonl,
        tokenizer=tokenizer,
        cache_dir=vol / "tokenized_cache",
        max_seq_length=max_seq_length,
        base_model=BASE_MODEL_NAME,
    )

    class _ListDataset(Dataset):
        def __init__(self, rows: list[dict[str, list[int]]]) -> None:
            self.rows = rows

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, idx: int) -> dict[str, list[int]]:
            return self.rows[idx]

    train_ds = _ListDataset(cached["train"])
    val_ds = _ListDataset(cached["val"])
    if len(val_ds) == 0:
        raise DatasetValidationError("Validation dataset is empty; cannot compute val_loss.")

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_NAME,
        cache_dir=hf_cache,
        torch_dtype=dtype,
        device_map="auto",
    )

    total_layers = int(getattr(model.config, "num_hidden_layers", 28))
    num_layers = int(validated_params["num_layers"])
    start_layer = max(0, total_layers - num_layers)
    layers_to_transform = list(range(start_layer, total_layers))

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(validated_params["lora_rank"]),
        lora_alpha=int(validated_params["lora_alpha"]),
        lora_dropout=float(validated_params["lora_dropout"]),
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        layers_to_transform=layers_to_transform,
    )
    model = get_peft_model(model, lora_cfg)

    adapter_dir = vol / "adapters" / trial_id
    adapter_dir.mkdir(parents=True, exist_ok=True)
    # Keep intermediate checkpoints on local disk instead of Drive FUSE for speed, then clean up.
    ckpt_dir = Path(tempfile.mkdtemp(prefix=f"ckpt_{trial_id}_"))
    use_early_stopping = int(max_steps) >= 20
    eval_steps = max(10, int(max_steps) // 5) if use_early_stopping else None

    try:
        training_args = TrainingArguments(
            output_dir=str(ckpt_dir),
            max_steps=int(max_steps),
            per_device_train_batch_size=int(validated_params["batch_size"]),
            per_device_eval_batch_size=int(validated_params["batch_size"]),
            gradient_accumulation_steps=int(validated_params["gradient_accumulation_steps"]),
            learning_rate=float(validated_params["learning_rate"]),
            warmup_steps=int(validated_params["warmup_steps"]),
            weight_decay=float(validated_params["weight_decay"]),
            logging_steps=max(1, max_steps // 10),
            eval_strategy="steps" if use_early_stopping else "no",
            eval_steps=eval_steps,
            save_strategy="steps" if use_early_stopping else "no",
            save_steps=eval_steps if use_early_stopping else None,
            save_total_limit=1 if use_early_stopping else None,
            load_best_model_at_end=use_early_stopping,
            metric_for_best_model="eval_loss" if use_early_stopping else None,
            greater_is_better=False if use_early_stopping else None,
            bf16=(dtype == torch.bfloat16),
            fp16=(dtype == torch.float16),
            lr_scheduler_type="cosine",
            report_to=[],
            remove_unused_columns=False,
        )

        collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True, label_pad_token_id=-100)
        callbacks = [EarlyStoppingCallback(early_stopping_patience=1)] if use_early_stopping else None
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            data_collator=collator,
            callbacks=callbacks,
        )

        train_result = trainer.train()
        eval_metrics = trainer.evaluate()

        val_loss = eval_metrics.get("eval_loss")
        if not isinstance(val_loss, (int, float)) or not math.isfinite(float(val_loss)):
            raise RuntimeError(
                f"Validation did not produce a finite eval_loss (got {val_loss!r}). "
                "Refusing to substitute training loss."
            )

        eval_curve: list[dict[str, float | int]] = []
        for log_entry in getattr(trainer.state, "log_history", []) or []:
            if isinstance(log_entry, dict) and "eval_loss" in log_entry and "step" in log_entry:
                ev = log_entry["eval_loss"]
                st = log_entry["step"]
                if isinstance(ev, (int, float)) and math.isfinite(float(ev)) and isinstance(st, int):
                    eval_curve.append({"step": st, "val_loss": round(float(ev), 4)})

        train_loss = getattr(train_result, "training_loss", None)
        model.save_pretrained(str(adapter_dir))
    finally:
        shutil.rmtree(ckpt_dir, ignore_errors=True)

    return {
        "status": "completed",
        "trial_id": trial_id,
        "val_loss": float(val_loss),
        "train_loss": float(train_loss) if isinstance(train_loss, (int, float)) and math.isfinite(float(train_loss)) else None,
        "steps_completed": int(getattr(train_result, "global_step", max_steps)),
        "eval_curve": eval_curve,
        "cache_hit": cache_hit,
        "adapter_path": str(adapter_dir),
    }
