"""Tests for logger.py, prepare_data.py, and agent.py (Optuna trial flow + Centaur approval)."""

from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path
from typing import Any, Callable

from mac_client.agent import CentaurTuningAgent
from mac_client.colab_runner import ColabLocalClient
from mac_client.config import TuningConfig
from mac_client.gemini_reasoner import GeminiReasoner
from mac_client.logger import TrialLogger
from mac_client.prepare_data import format_instruction_row, split_and_write_jsonl
from mac_client.tests.test_config import valid_sample_params


class _FakeTrial:
    def __init__(self, enqueued: dict[str, Any] | None, rng: random.Random) -> None:
        self._enqueued = enqueued or {}
        self._rng = rng

    def suggest_float(self, name: str, low: float, high: float, log: bool = False) -> float:
        if name in self._enqueued:
            return float(self._enqueued[name])
        return round(self._rng.uniform(low, high), 7)

    def suggest_categorical(self, name: str, choices: list[Any]) -> Any:
        if name in self._enqueued:
            return self._enqueued[name]
        return self._rng.choice(choices)


class _FakeStudy:
    def __init__(self, seed: int) -> None:
        self._queue: list[dict[str, Any]] = []
        self._rng = random.Random(seed)

    def enqueue_trial(self, params: dict[str, Any]) -> None:
        self._queue.append(dict(params))

    def optimize(self, func: Callable[[Any], float], n_trials: int = 1, catch: tuple[type[BaseException], ...] = ()) -> None:
        for _ in range(n_trials):
            enq = self._queue.pop(0) if self._queue else None
            trial = _FakeTrial(enq, self._rng)
            try:
                func(trial)
            except catch:
                pass


class _FakeOptuna:
    class samplers:
        @staticmethod
        def TPESampler(seed: int = 42) -> int:
            return seed

    @staticmethod
    def create_study(study_name: str, direction: str, sampler: Any) -> _FakeStudy:
        return _FakeStudy(seed=int(sampler) if isinstance(sampler, int) else 42)


class TestAgentLoggerAndPrep(unittest.TestCase):
    def test_trial_logger_persists_and_picks_best(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            logger = TrialLogger(Path(tmp) / "trials.db")
            p0 = valid_sample_params()
            p1 = valid_sample_params()
            p1["lora_rank"] = 32
            logger.log_trial(0, "optuna_tpe", p0, "completed", val_loss=1.50, train_loss=1.20)
            logger.log_trial(1, "centaur_llm", p1, "completed", val_loss=1.10, train_loss=1.00)
            logger.log_trial(2, "optuna_tpe", p0, "failed", val_loss=None, error="OOM")

            history = logger.get_history()
            self.assertEqual(len(history), 3)
            best = logger.get_best_trial()
            self.assertIsNotNone(best)
            assert best is not None
            self.assertEqual(best["trial_number"], 1)
            self.assertAlmostEqual(best["val_loss"], 1.10)

    def test_prepare_data_formats_and_splits(self) -> None:
        rows = [
            {"instruction": f"Task {i}", "input": "", "output": f"Answer {i}"}
            for i in range(10)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            summary = split_and_write_jsonl(rows, tmp, max_train=8, max_val=2, seed=42)
            self.assertEqual(summary["num_train"], 8)
            self.assertEqual(summary["num_val"], 2)
            self.assertIsNone(format_instruction_row({"instruction": "", "output": "x"}))

    def test_centaur_optuna_flow_and_approval(self) -> None:
        llm_params = valid_sample_params()
        llm_params["lora_rank"] = 64

        def fake_runpod(
            _method: str, url: str, _headers: dict[str, str], payload: dict[str, Any] | None, _t: int
        ) -> tuple[int, dict[str, Any]]:
            if url.endswith("/run"):
                action = (payload or {}).get("input", {}).get("action", "train")
                return 200, {"id": f"job_{action}"}
            if "/status/" in url:
                if "upload_dataset" in url:
                    return 200, {"status": "COMPLETED", "executionTime": 1000, "output": {"status": "uploaded"}}
                return 200, {
                    "status": "COMPLETED",
                    "executionTime": 2000,
                    "output": {"val_loss": 1.05, "train_loss": 0.95, "steps_completed": 200},
                }
            return 404, {}

        def fake_train(**_kw: Any) -> dict[str, Any]:
            return {"status": "completed", "val_loss": 1.02, "train_loss": 0.90, "steps_completed": 200}

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            train_f = tmp_p / "train.jsonl"
            val_f = tmp_p / "val.jsonl"
            train_f.write_text('{"prompt":"p1","completion":"c1"}\n', encoding="utf-8")
            val_f.write_text('{"prompt":"p2","completion":"c2"}\n', encoding="utf-8")

            cfg = TuningConfig(n_trials=2, max_steps=200)
            cloud = ColabLocalClient(volume_path=tmp_p / "vol", hf_cache_dir=tmp_p / "hf", train_fn=fake_train)
            reasoner = GeminiReasoner(
                api_key="",
                colab_ai_fn=lambda *_: json.dumps({"params": llm_params, "rationale": "Higher rank helps instruction tuning."}),
            )
            logger = TrialLogger(tmp_p / "trials.db")

            agent = CentaurTuningAgent(
                config=cfg,
                cloud_client=cloud,
                trial_logger=logger,
                reasoner=reasoner,
                optuna_module=_FakeOptuna,
            )
            summary = agent.run(train_f, val_f)
            self.assertEqual(len(summary["history"]), 2)
            self.assertEqual(summary["history"][0]["source"], "optuna_tpe")
            self.assertEqual(summary["history"][1]["source"], "centaur_llm")
            self.assertEqual(summary["history"][1]["params"]["lora_rank"], 64)
            self.assertIsNotNone(summary["best_trial"])


if __name__ == "__main__":
    unittest.main()
