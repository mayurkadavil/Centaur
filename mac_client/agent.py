"""Centaur hyperparameter optimization agent coordinating Optuna TPE, Gemini, and Colab GPU."""

from __future__ import annotations

import hashlib
import math
import time
from pathlib import Path
from typing import Any, Callable

from .config import (
    SEARCH_SPACE,
    TuningConfig,
    canonical_params_key,
    validate_hyperparameters,
)
from .logger import TrialLogger
from .train_serverless import parse_and_validate_jsonl

ApprovalCallback = Callable[[int, dict[str, int | float], str], bool]


def auto_approve_suggestion(
    trial_number: int,
    params: dict[str, int | float],
    rationale: str,
) -> bool:
    """Autonomous approval for validated, non-duplicate Centaur LLM suggestions."""
    print(f"\n[Centaur Trial {trial_number}] Auto-approved LLM advisor suggestion:")
    for k in sorted(params.keys()):
        print(f"  {k}: {params[k]}")
    print(f"  Rationale: {rationale}")
    return True


def default_approval_prompt(
    trial_number: int,
    params: dict[str, int | float],
    rationale: str,
) -> bool:
    """Interactive CLI approval prompt for Centaur LLM-suggested hyperparameters."""
    print(f"\n[Centaur Trial {trial_number}] LLM advisor suggests:")
    for k in sorted(params.keys()):
        print(f"  {k}: {params[k]}")
    print(f"  Rationale: {rationale}")
    answer = input("Approve this LLM suggestion? [y/N]: ").strip().lower()
    return answer in {"y", "yes"}


def load_and_validate_datasets(
    train_path: str | Path,
    val_path: str | Path,
) -> tuple[str, str, dict[str, int], str]:
    """Read and validate train/val JSONL files locally (no raw text leaves to the LLM advisor)."""
    train_p = Path(train_path)
    val_p = Path(val_path)
    if not train_p.is_file():
        raise FileNotFoundError(f"Training dataset not found: {train_p}")
    if not val_p.is_file():
        raise FileNotFoundError(f"Validation dataset not found: {val_p}")

    train_jsonl = train_p.read_text(encoding="utf-8")
    val_jsonl = val_p.read_text(encoding="utf-8")

    train_examples = parse_and_validate_jsonl(train_jsonl)
    val_examples = parse_and_validate_jsonl(val_jsonl)

    digest = hashlib.sha256((train_jsonl + "\n" + val_jsonl).encode("utf-8")).hexdigest()[:12]
    dataset_id = f"ds_{digest}"
    stats = {
        "num_train_examples": len(train_examples),
        "num_val_examples": len(val_examples),
    }
    return train_jsonl, val_jsonl, stats, dataset_id


def sample_params_from_optuna_trial(trial: Any) -> dict[str, int | float]:
    """Sample a single hyperparameter configuration from an Optuna trial."""
    lr_spec = SEARCH_SPACE["learning_rate"]
    raw = {
        "learning_rate": trial.suggest_float(
            "learning_rate", float(lr_spec["min"]), float(lr_spec["max"]), log=True
        ),
        "lora_rank": trial.suggest_categorical("lora_rank", list(SEARCH_SPACE["lora_rank"])),
        "lora_alpha": trial.suggest_categorical("lora_alpha", list(SEARCH_SPACE["lora_alpha"])),
        "lora_dropout": trial.suggest_categorical("lora_dropout", list(SEARCH_SPACE["lora_dropout"])),
        "batch_size": trial.suggest_categorical("batch_size", list(SEARCH_SPACE["batch_size"])),
        "gradient_accumulation_steps": trial.suggest_categorical(
            "gradient_accumulation_steps", list(SEARCH_SPACE["gradient_accumulation_steps"])
        ),
        "num_layers": trial.suggest_categorical("num_layers", list(SEARCH_SPACE["num_layers"])),
        "warmup_steps": trial.suggest_categorical("warmup_steps", list(SEARCH_SPACE["warmup_steps"])),
        "weight_decay": trial.suggest_categorical("weight_decay", list(SEARCH_SPACE["weight_decay"])),
    }
    return validate_hyperparameters(raw)


class CentaurTuningAgent:
    """Coordinates dataset persistence, Centaur LLM suggestions, Optuna TPE, and GPU training."""

    def __init__(
        self,
        config: TuningConfig,
        cloud_client: Any,
        trial_logger: TrialLogger,
        reasoner: Any | None = None,
        approval_callback: ApprovalCallback | None = None,
        optuna_module: Any | None = None,
    ) -> None:
        self.config = config
        self.cloud_client = cloud_client
        self.trial_logger = trial_logger
        self.reasoner = reasoner
        self.approval_callback = approval_callback or auto_approve_suggestion
        self._optuna = optuna_module

    def _get_optuna(self) -> Any:
        if self._optuna is not None:
            return self._optuna
        try:
            import optuna  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "The 'optuna' package is required to run tuning. Install via `pip install -r requirements.txt`."
            ) from exc
        return optuna

    def run(
        self,
        train_path: str | Path,
        val_path: str | Path,
        study_name: str = "qwen25_lora_centaur",
    ) -> dict[str, Any]:
        """Upload dataset, run n_trials Optuna/Centaur trials, and return summary + best trial."""
        optuna = self._get_optuna()
        train_jsonl, val_jsonl, ds_stats, dataset_id = load_and_validate_datasets(train_path, val_path)
        ds_stats["max_seq_length"] = self.config.max_seq_length
        print(
            f"[Dataset] {dataset_id}: {ds_stats['num_train_examples']} train examples, "
            f"{ds_stats['num_val_examples']} val examples (max_seq_length={self.config.max_seq_length})"
        )

        # Persist dataset to volume.
        self.cloud_client.upload_dataset(
            dataset_id=dataset_id,
            train_jsonl=train_jsonl,
            val_jsonl=val_jsonl,
        )

        sampler = optuna.samplers.TPESampler(seed=self.config.seed)
        study = optuna.create_study(study_name=study_name, direction="minimize", sampler=sampler)

        seen_configs: set[tuple[tuple[str, int | float], ...]] = set()
        eval_curves: dict[int, list[dict[str, float | int]]] = {}

        for trial_idx in range(self.config.n_trials):
            source = "optuna_tpe"
            advisor_cost_usd = 0.0

            # Centaur step: after at least 1 completed trial, ask the LLM advisor for a
            # metadata-only suggestion; fail loudly if the advisor is unavailable or errors.
            history = self.trial_logger.get_history()
            for entry in history:
                t_num = entry.get("trial_number")
                if isinstance(t_num, int) and t_num in eval_curves:
                    entry["eval_curve"] = eval_curves[t_num]
            if self.reasoner is not None and len(history) >= 1:
                suggestion = self.reasoner.suggest_hyperparameters(
                    trial_history=history,
                    dataset_stats=ds_stats,
                    max_steps=self.config.max_steps,
                    seen_configs=seen_configs,
                )
                advisor_cost_usd = suggestion.actual_cost_usd
                if self.approval_callback(trial_idx, suggestion.params, suggestion.rationale):
                    study.enqueue_trial(suggestion.params)
                    source = "centaur_llm"

            def _objective(trial: Any) -> float:
                params = sample_params_from_optuna_trial(trial)
                seen_configs.add(canonical_params_key(params))
                trial_id = f"{study_name}_t{trial_idx}"

                t0 = time.monotonic()
                try:
                    job_res = self.cloud_client.run_training_trial(
                        dataset_id=dataset_id,
                        params=params,
                        max_steps=self.config.max_steps,
                        max_seq_length=self.config.max_seq_length,
                        trial_id=trial_id,
                    )
                except Exception as exc:
                    duration = time.monotonic() - t0
                    self.trial_logger.log_trial(
                        trial_number=trial_idx,
                        source=source,
                        params=params,
                        status="failed",
                        duration_sec=duration,
                        advisor_cost_usd=advisor_cost_usd,
                        error=str(exc),
                    )
                    raise

                duration = time.monotonic() - t0
                output = job_res.output
                val_loss = output.get("val_loss")
                if not isinstance(val_loss, (int, float)) or isinstance(val_loss, bool) or not math.isfinite(float(val_loss)):
                    self.trial_logger.log_trial(
                        trial_number=trial_idx,
                        source=source,
                        params=params,
                        status="failed",
                        duration_sec=duration,
                        runpod_cost_usd=job_res.cost_usd,
                        advisor_cost_usd=advisor_cost_usd,
                        error=f"Worker returned missing or non-finite val_loss: {val_loss!r}",
                    )
                    raise RuntimeError(f"Worker returned invalid val_loss: {val_loss!r}")

                val_loss_f = float(val_loss)
                train_loss = output.get("train_loss")
                steps_completed = output.get("steps_completed")
                raw_curve = output.get("eval_curve")
                if isinstance(raw_curve, list) and raw_curve:
                    eval_curves[trial_idx] = raw_curve

                self.trial_logger.log_trial(
                    trial_number=trial_idx,
                    source=source,
                    params=params,
                    status="completed",
                    val_loss=val_loss_f,
                    train_loss=float(train_loss) if isinstance(train_loss, (int, float)) else None,
                    steps_completed=int(steps_completed) if isinstance(steps_completed, int) else None,
                    duration_sec=duration,
                    runpod_cost_usd=job_res.cost_usd,
                    advisor_cost_usd=advisor_cost_usd,
                )
                return val_loss_f

            study.optimize(_objective, n_trials=1, catch=(Exception,))

        best_trial = self.trial_logger.get_best_trial()
        ledger = getattr(self.cloud_client, "ledger", None)
        runpod_committed = ledger.total_committed_usd() if ledger is not None else 0.0
        return {
            "dataset_id": dataset_id,
            "n_trials_requested": self.config.n_trials,
            "best_trial": best_trial,
            "history": self.trial_logger.get_history(),
            "runpod_committed_usd": runpod_committed,
            "deepinfra_spent_usd": self.reasoner.spent_usd if self.reasoner else 0.0,
        }
