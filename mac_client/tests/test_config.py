"""Tests for config.py: search space validation and hard safety limits."""

from __future__ import annotations

import math
import os
import unittest
from unittest.mock import patch

from mac_client.config import (
    HARD_MAX_STEPS,
    HARD_MAX_TRIALS,
    TuningConfig,
    validate_hyperparameters,
)


def valid_sample_params() -> dict[str, int | float]:
    return {
        "learning_rate": 1e-4,
        "lora_rank": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.1,
        "batch_size": 4,
        "gradient_accumulation_steps": 2,
        "num_layers": 16,
        "warmup_steps": 50,
        "weight_decay": 0.01,
    }


class TestConfigAndValidation(unittest.TestCase):
    def test_valid_hyperparameters_pass(self) -> None:
        params = valid_sample_params()
        out = validate_hyperparameters(params)
        self.assertEqual(out["lora_rank"], 16)
        self.assertAlmostEqual(out["learning_rate"], 1e-4)

    def test_rejects_incomplete_or_extra(self) -> None:
        p = valid_sample_params()
        del p["lora_rank"]
        with self.assertRaises(ValueError):
            validate_hyperparameters(p)

        p2 = valid_sample_params()
        p2["extra_key"] = 1
        with self.assertRaises(ValueError):
            validate_hyperparameters(p2)

    def test_rejects_out_of_range_non_finite_and_bad_types(self) -> None:
        for bad_lr in (1e-6, 1e-3, float("nan"), float("inf"), True, "1e-4"):
            p = valid_sample_params()
            p["learning_rate"] = bad_lr  # type: ignore[assignment]
            with self.assertRaises(ValueError):
                validate_hyperparameters(p)

        for bad_rank in (12, 16.0, True, "16"):
            p = valid_sample_params()
            p["lora_rank"] = bad_rank  # type: ignore[assignment]
            with self.assertRaises(ValueError):
                validate_hyperparameters(p)

        p_drop = valid_sample_params()
        p_drop["lora_dropout"] = math.nan
        with self.assertRaises(ValueError):
            validate_hyperparameters(p_drop)

    def test_hard_limits_enforced(self) -> None:
        with patch.dict(os.environ, {"TUNING_MAX_TRIALS": str(HARD_MAX_TRIALS + 1)}, clear=False):
            with self.assertRaises(ValueError):
                TuningConfig.from_env()

        with patch.dict(os.environ, {"TUNING_MAX_STEPS": str(HARD_MAX_STEPS + 1)}, clear=False):
            with self.assertRaises(ValueError):
                TuningConfig.from_env()


if __name__ == "__main__":
    unittest.main()
