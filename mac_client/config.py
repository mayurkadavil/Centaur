"""Configuration and search space validation for Centaur LoRA tuning."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any

BASE_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

# Hard safety limits (cannot be exceeded even via environment variables).
HARD_MAX_TRIALS = 20
HARD_MAX_STEPS = 1500

DEFAULT_TRIALS = 3
DEFAULT_STEPS = 200
DEFAULT_MAX_SEQ_LENGTH = 512
DEFAULT_VOLUME_PATH = "/content/drive/MyDrive/lora_tuning"
DEFAULT_NETWORK_VOLUME_PATH = DEFAULT_VOLUME_PATH

# Search space definition.
SEARCH_SPACE: dict[str, Any] = {
    "learning_rate": {"type": "log_uniform", "min": 1e-5, "max": 3e-4},
    "lora_rank": (4, 8, 16, 32, 64),
    "lora_alpha": (8, 16, 32, 64, 128),
    "lora_dropout": (0.0, 0.1, 0.2, 0.3),
    "batch_size": (4, 8),
    "gradient_accumulation_steps": (1, 2, 4),
    "num_layers": (8, 16, 24, 28),
    "warmup_steps": (0, 50, 100),
    "weight_decay": (0.0, 0.01, 0.05, 0.1),
}

INTEGER_PARAM_KEYS = frozenset({
    "lora_rank",
    "lora_alpha",
    "batch_size",
    "gradient_accumulation_steps",
    "num_layers",
    "warmup_steps",
})
FLOAT_CHOICE_PARAM_KEYS = frozenset({"lora_dropout", "weight_decay"})
ALL_PARAM_KEYS = frozenset(SEARCH_SPACE.keys())


def _env_int(name: str, default: int, minimum: int = 1, maximum: int | None = None) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        val = default
    else:
        try:
            val = int(raw.strip())
        except ValueError as exc:
            raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from exc
    if val < minimum:
        raise ValueError(f"Environment variable {name} must be >= {minimum}, got {val}")
    if maximum is not None and val > maximum:
        raise ValueError(f"Environment variable {name} must be <= {maximum}, got {val}")
    return val


@dataclass(frozen=True)
class TuningConfig:
    base_model: str = BASE_MODEL_NAME
    n_trials: int = DEFAULT_TRIALS
    max_steps: int = DEFAULT_STEPS
    max_seq_length: int = DEFAULT_MAX_SEQ_LENGTH
    seed: int = 42

    @classmethod
    def from_env(cls) -> TuningConfig:
        n_trials = _env_int("TUNING_MAX_TRIALS", DEFAULT_TRIALS, minimum=1, maximum=HARD_MAX_TRIALS)
        max_steps = _env_int("TUNING_MAX_STEPS", DEFAULT_STEPS, minimum=1, maximum=HARD_MAX_STEPS)
        max_seq_length = _env_int("TUNING_MAX_SEQ_LENGTH", DEFAULT_MAX_SEQ_LENGTH, minimum=64, maximum=4096)
        return cls(
            n_trials=n_trials,
            max_steps=max_steps,
            max_seq_length=max_seq_length,
            seed=_env_int("TUNING_SEED", 42, minimum=0),
        )


def validate_hyperparameters(params: Any) -> dict[str, int | float]:
    """Validate and normalize a hyperparameter dict against SEARCH_SPACE.

    Rejects incomplete, extra, out-of-range, non-finite, or incorrectly typed values.
    """
    if not isinstance(params, dict):
        raise ValueError(f"Hyperparameters must be a dict, got {type(params).__name__}")

    missing = ALL_PARAM_KEYS - set(params.keys())
    if missing:
        raise ValueError(f"Missing hyperparameter(s): {sorted(missing)}")

    extra = set(params.keys()) - ALL_PARAM_KEYS
    if extra:
        raise ValueError(f"Unexpected hyperparameter(s): {sorted(extra)}")

    normalized: dict[str, int | float] = {}

    lr = params["learning_rate"]
    if isinstance(lr, bool) or not isinstance(lr, (int, float)):
        raise ValueError(f"learning_rate must be a float, got {type(lr).__name__}")
    lr_f = float(lr)
    if not math.isfinite(lr_f):
        raise ValueError(f"learning_rate must be finite, got {lr!r}")
    lr_bounds = SEARCH_SPACE["learning_rate"]
    if lr_f < lr_bounds["min"] or lr_f > lr_bounds["max"]:
        raise ValueError(
            f"learning_rate={lr_f} out of range [{lr_bounds['min']}, {lr_bounds['max']}]"
        )
    normalized["learning_rate"] = lr_f

    for key in sorted(INTEGER_PARAM_KEYS):
        val = params[key]
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValueError(f"{key} must be an int, got {type(val).__name__}")
        allowed = SEARCH_SPACE[key]
        if val not in allowed:
            raise ValueError(f"{key}={val} not in allowed values {allowed}")
        normalized[key] = val

    for key in sorted(FLOAT_CHOICE_PARAM_KEYS):
        val = params[key]
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"{key} must be a float, got {type(val).__name__}")
        val_f = float(val)
        if not math.isfinite(val_f):
            raise ValueError(f"{key} must be finite, got {val!r}")
        allowed = SEARCH_SPACE[key]
        if val_f not in allowed:
            raise ValueError(f"{key}={val_f} not in allowed values {allowed}")
        normalized[key] = val_f

    return normalized


def canonical_params_key(params: dict[str, int | float]) -> tuple[tuple[str, int | float], ...]:
    """Return a hashable, deterministic key for duplicate hyperparameter detection."""
    validated = validate_hyperparameters(params)
    items: list[tuple[str, int | float]] = []
    for k in sorted(validated.keys()):
        v = validated[k]
        if k == "learning_rate":
            items.append((k, round(float(v), 10)))
        else:
            items.append((k, v))
    return tuple(items)
