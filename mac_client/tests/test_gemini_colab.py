"""Tests for gemini_reasoner.py and colab_runner.py (zero-API-key Colab AI + REST fallback)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from mac_client.agent import CentaurTuningAgent
from mac_client.colab_runner import ColabGpuError, ColabLocalClient, detect_colab_gpu, run_colab_tuning
from mac_client.config import TuningConfig
from mac_client.gemini_reasoner import GeminiAdvisorError, GeminiReasoner
from mac_client.logger import TrialLogger
from mac_client.tests.test_agent_logger_prep import _FakeOptuna
from mac_client.tests.test_config import valid_sample_params


class TestGeminiAndColab(unittest.TestCase):
    def test_colab_ai_zero_key_and_metadata_only(self) -> None:
        captured_prompts: list[str] = []
        suggested = valid_sample_params()
        suggested["lora_rank"] = 32

        def fake_colab_ai(prompt: str, _model: str | None) -> str:
            captured_prompts.append(prompt)
            return json.dumps({"params": suggested, "rationale": "Try rank 32."})

        reasoner = GeminiReasoner(api_key="", colab_ai_fn=fake_colab_ai)
        history = [
            {
                "trial_number": 0,
                "status": "completed",
                "params": valid_sample_params(),
                "val_loss": 1.40,
                "prompt": "SENSITIVE_PROMPT_TEXT",
                "completion": "SENSITIVE_COMPLETION_TEXT",
            }
        ]
        res = reasoner.suggest_hyperparameters(
            trial_history=history,
            dataset_stats={"num_train_examples": 100, "num_val_examples": 20, "max_seq_length": 512},
            max_steps=200,
        )
        self.assertEqual(res.params["lora_rank"], 32)
        self.assertEqual(reasoner.last_backend, "google.colab.ai")
        self.assertEqual(res.actual_cost_usd, 0.0)
        self.assertNotIn("SENSITIVE_PROMPT_TEXT", captured_prompts[0])
        self.assertNotIn("SENSITIVE_COMPLETION_TEXT", captured_prompts[0])

    def test_fallback_to_gemini_rest_api(self) -> None:
        suggested = valid_sample_params()
        suggested["batch_size"] = 8

        def failing_colab_ai(_prompt: str, _model: str | None) -> str:
            raise ImportError("No module named 'google.colab'")

        def fake_http(
            url: str, headers: dict[str, str], _payload: dict[str, Any], _timeout: int
        ) -> tuple[int, dict[str, Any]]:
            self.assertIn("generativelanguage.googleapis.com", url)
            self.assertEqual(headers["x-goog-api-key"], "gem_test_key")
            return 200, {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": json.dumps({"params": suggested, "rationale": "Larger batch."})}
                            ]
                        }
                    }
                ]
            }

        reasoner = GeminiReasoner(
            api_key="gem_test_key",
            colab_ai_fn=failing_colab_ai,
            http_transport=fake_http,
        )
        res = reasoner.suggest_hyperparameters(
            trial_history=[],
            dataset_stats={"num_train_examples": 50, "num_val_examples": 10},
            max_steps=200,
        )
        self.assertEqual(res.params["batch_size"], 8)
        self.assertEqual(reasoner.last_backend, "gemini_rest_api")

    def test_duplicate_or_missing_backend_raises(self) -> None:
        dup = valid_sample_params()
        r1 = GeminiReasoner(
            api_key="",
            colab_ai_fn=lambda *_: json.dumps({"params": dup}),
        )
        with self.assertRaises(GeminiAdvisorError):
            r1.suggest_hyperparameters(
                trial_history=[{"trial_number": 0, "status": "completed", "params": dup, "val_loss": 1.2}],
                dataset_stats={"num_train_examples": 10, "num_val_examples": 5},
                max_steps=200,
            )

        r2 = GeminiReasoner(
            api_key="",
            colab_ai_fn=lambda *_: (_ for _ in ()).throw(RuntimeError("no colab")),
        )
        with self.assertRaises(GeminiAdvisorError):
            r2.suggest_hyperparameters([], {"num_train_examples": 10, "num_val_examples": 5}, 200)

    def test_colab_local_client_autonomous_centaur_flow(self) -> None:
        suggested = valid_sample_params()
        suggested["lora_rank"] = 64

        def fake_train(
            dataset_id: str,
            trial_id: str,
            params: dict[str, Any],
            max_steps: int,
            max_seq_length: int,
            volume_path: Path,
        ) -> dict[str, Any]:
            self.assertTrue((volume_path / "datasets" / dataset_id / "train.jsonl").is_file())
            return {
                "status": "completed",
                "trial_id": trial_id,
                "val_loss": 0.98 if params["lora_rank"] == 64 else 1.25,
                "train_loss": 0.90,
                "steps_completed": max_steps,
            }

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            train_f = tmp_p / "train.jsonl"
            val_f = tmp_p / "val.jsonl"
            train_f.write_text('{"prompt":"p1","completion":"c1"}\n', encoding="utf-8")
            val_f.write_text('{"prompt":"p2","completion":"c2"}\n', encoding="utf-8")

            client = ColabLocalClient(volume_path=tmp_p / "vol", train_fn=fake_train)
            reasoner = GeminiReasoner(
                api_key="",
                colab_ai_fn=lambda *_: json.dumps({"params": suggested, "rationale": "Rank 64."}),
            )
            logger = TrialLogger(tmp_p / "trials.db")
            agent = CentaurTuningAgent(
                config=TuningConfig(n_trials=2, max_steps=200),
                cloud_client=client,  # type: ignore[arg-type]
                trial_logger=logger,
                reasoner=reasoner,  # type: ignore[arg-type]
                optuna_module=_FakeOptuna,
            )
            summary = agent.run(train_f, val_f)
            self.assertEqual(len(summary["history"]), 2)
            self.assertEqual(summary["history"][0]["source"], "optuna_tpe")
            self.assertEqual(summary["history"][1]["source"], "centaur_llm")
            self.assertAlmostEqual(summary["best_trial"]["val_loss"], 0.98)

    def test_detect_colab_gpu_and_run_colab_tuning(self) -> None:
        fake_torch_cpu = types.ModuleType("torch")
        fake_torch_cpu.cuda = types.SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
        with patch.dict(sys.modules, {"torch": fake_torch_cpu}):
            with self.assertRaises(ColabGpuError):
                detect_colab_gpu()

        fake_torch_l4 = types.ModuleType("torch")
        fake_torch_l4.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
            is_available=lambda: True,
            get_device_properties=lambda _idx: types.SimpleNamespace(total_memory=24 * 1024**3),
            get_device_name=lambda _idx: "NVIDIA L4",
            is_bf16_supported=lambda: True,
        )
        with patch.dict(sys.modules, {"torch": fake_torch_l4}):
            info = detect_colab_gpu()
            self.assertEqual(info["device_name"], "NVIDIA L4")
            self.assertEqual(info["dtype"], "bfloat16")

        suggested = valid_sample_params()
        suggested["lora_rank"] = 32
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            train_f = tmp_p / "train.jsonl"
            val_f = tmp_p / "val.jsonl"
            train_f.write_text('{"prompt":"p1","completion":"c1"}\n', encoding="utf-8")
            val_f.write_text('{"prompt":"p2","completion":"c2"}\n', encoding="utf-8")

            reasoner = GeminiReasoner(
                api_key="",
                colab_ai_fn=lambda *_: json.dumps({"params": suggested, "rationale": "Try rank 32."}),
            )
            summary = run_colab_tuning(
                train_path=train_f,
                val_path=val_f,
                volume_dir=tmp_p / "drive_vol",
                n_trials=2,
                max_steps=200,
                verify_gpu=False,
                train_fn=lambda **_kw: {"status": "completed", "val_loss": 0.92, "train_loss": 0.85, "steps_completed": 200},
                reasoner_override=reasoner,
                optuna_module=_FakeOptuna,
            )
            self.assertTrue(Path(summary["results_dir"], "summary.json").is_file())
            self.assertAlmostEqual(summary["best_trial"]["val_loss"], 0.92)

    def test_colab_local_client_uses_separate_hf_cache_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=False):
            tmp_p = Path(tmp)
            vol = tmp_p / "drive_vol"
            local_cache = tmp_p / "local_hf_cache"
            client = ColabLocalClient(volume_path=vol, hf_cache_dir=local_cache)
            self.assertEqual(client.hf_cache_path, local_cache)
            self.assertTrue(local_cache.is_dir())
            self.assertFalse((vol / "hf_cache").exists())
            self.assertTrue((vol / "datasets").is_dir())
            self.assertTrue((vol / "adapters").is_dir())
            self.assertEqual(os.environ["HF_HOME"], str(local_cache))
            self.assertEqual(os.environ["TRANSFORMERS_CACHE"], str(local_cache))

    def test_advisor_failure_crashes_without_optuna_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            train_f = tmp_p / "train.jsonl"
            val_f = tmp_p / "val.jsonl"
            train_f.write_text('{"prompt":"p1","completion":"c1"}\n', encoding="utf-8")
            val_f.write_text('{"prompt":"p2","completion":"c2"}\n', encoding="utf-8")

            def broken_colab_ai(*_args: Any) -> str:
                raise RuntimeError("Colab AI unavailable")

            reasoner = GeminiReasoner(api_key="", colab_ai_fn=broken_colab_ai)
            with self.assertRaises(GeminiAdvisorError):
                run_colab_tuning(
                    train_path=train_f,
                    val_path=val_f,
                    volume_dir=tmp_p / "drive_vol",
                    hf_cache_dir=tmp_p / "hf_cache",
                    n_trials=2,
                    max_steps=200,
                    verify_gpu=False,
                    train_fn=lambda **_kw: {"status": "completed", "val_loss": 1.0, "train_loss": 0.9, "steps_completed": 200},
                    reasoner_override=reasoner,
                    optuna_module=_FakeOptuna,
                )

    def test_metadata_prompt_includes_efficiency_and_overfitting_signals(self) -> None:
        p0 = valid_sample_params()
        p0["batch_size"] = 4
        p0["gradient_accumulation_steps"] = 2
        prompt = GeminiReasoner.build_metadata_prompt(
            trial_history=[
                {
                    "trial_number": 0,
                    "status": "completed",
                    "params": p0,
                    "val_loss": 1.28,
                    "train_loss": 1.05,
                    "steps_completed": 150,
                    "duration_sec": 60.0,
                    "eval_curve": [{"step": 50, "val_loss": 1.65}, {"step": 100, "val_loss": 1.35}, {"step": 150, "val_loss": 1.28}],
                }
            ],
            dataset_stats={"num_train_examples": 200, "num_val_examples": 50, "max_seq_length": 512},
            max_steps=200,
        )
        self.assertIn("generalization_gap", prompt)
        self.assertIn("effective_batch_size", prompt)
        self.assertIn("estimated_epochs", prompt)
        self.assertIn("sec_per_step", prompt)
        self.assertIn("best_trial_so_far", prompt)
        self.assertIn("eval_curve", prompt)
        self.assertIn("lora_alpha_to_rank_ratio", prompt)
        self.assertIn("plateau_detected", prompt)
        self.assertIn("unexplored_dimensions", prompt)


if __name__ == "__main__":
    unittest.main()
