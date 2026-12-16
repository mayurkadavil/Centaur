"""Tests for kaggle_ingestor.py, apple_silicon_export.py, and app.py."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from typing import Any

from mac_client.app import run_autonomous_pipeline, run_pipeline_and_export
from mac_client.apple_silicon_export import create_apple_silicon_bundle
from mac_client.gemini_reasoner import GeminiReasoner
from mac_client.kaggle_ingestor import (
    auto_detect_columns,
    convert_kaggle_dataset_to_jsonl,
    inspect_dataset_columns,
    inspect_dataset_profile,
    prepare_full_dataset_to_jsonl,
)
from mac_client.tests.test_agent_logger_prep import _FakeOptuna
from mac_client.tests.test_config import valid_sample_params
from mac_client.train_serverless import parse_and_validate_jsonl


class TestKaggleExportAndApp(unittest.TestCase):
    def test_inspect_and_convert_csv_and_zip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            csv_path = tmp_p / "kaggle_qa.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["id", "question", "answer"])
                writer.writeheader()
                for i in range(10):
                    writer.writerow({"id": i, "question": f"What is {i}?", "answer": f"It is {i}."})

            info = inspect_dataset_columns(csv_path, preview_limit=3)
            self.assertEqual(info["suggested_prompt_col"], "question")
            self.assertEqual(info["suggested_completion_col"], "answer")
            self.assertEqual(len(info["preview_rows"]), 3)

            zip_path = tmp_p / "kaggle_qa.zip"
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.write(csv_path, arcname="kaggle_qa.csv")

            ds = convert_kaggle_dataset_to_jsonl(
                file_path=zip_path,
                output_dir=tmp_p / "out_data",
                prompt_col="question",
                completion_col="answer",
                system_instruction="Answer concisely.",
                max_train=8,
                max_val=2,
            )
            self.assertEqual(ds["num_train"], 8)
            self.assertEqual(ds["num_val"], 2)

            train_rows = parse_and_validate_jsonl(Path(ds["train_path"]).read_text(encoding="utf-8"))
            self.assertEqual(len(train_rows), 8)
            self.assertIn("Answer concisely.", train_rows[0].prompt)

    def test_auto_detect_columns_json_dict(self) -> None:
        p, c = auto_detect_columns(["url", "article", "summary"])
        self.assertEqual(p, "article")
        self.assertEqual(c, "summary")

    def test_create_apple_silicon_bundle_creates_zip_and_runner(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            merged = tmp_p / "merged"
            merged.mkdir()
            (merged / "config.json").write_text('{"model_type": "qwen2"}', encoding="utf-8")
            (merged / "model.safetensors").write_bytes(b"fakeweights")

            bundle = create_apple_silicon_bundle(merged, tmp_p / "export", bundle_name="my_mac_llm")
            zip_file = Path(bundle["zip_path"])
            self.assertTrue(zip_file.is_file())

            with zipfile.ZipFile(zip_file, "r") as zf:
                names = set(zf.namelist())
                self.assertIn("my_mac_llm/run_on_mac.py", names)
                self.assertIn("my_mac_llm/README_MAC.md", names)
                self.assertIn("my_mac_llm/model/config.json", names)
                self.assertIn("my_mac_llm/model/model.safetensors", names)

    def test_end_to_end_pipeline_and_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            json_path = tmp_p / "kaggle_train.json"
            rows = [{"instruction": f"Task {i}", "response": f"Done {i}"} for i in range(12)]
            json_path.write_text(json.dumps(rows), encoding="utf-8")

            suggested = valid_sample_params()
            suggested["lora_rank"] = 16
            reasoner = GeminiReasoner(
                api_key="",
                colab_ai_fn=lambda *_: json.dumps({"params": suggested, "rationale": "Rank 16."}),
            )

            def fake_train(**kw: Any) -> dict[str, Any]:
                return {
                    "status": "completed",
                    "val_loss": 1.24 if kw["params"]["lora_rank"] == 16 else 1.35,
                    "train_loss": 1.30,
                    "steps_completed": 200,
                }

            def fake_merge(adapter_dir: str | Path, output_dir: str | Path) -> Path:
                out = Path(output_dir)
                out.mkdir(parents=True, exist_ok=True)
                (out / "config.json").write_text('{"merged": true}', encoding="utf-8")
                return out

            res = run_pipeline_and_export(
                dataset_file=json_path,
                prompt_col="instruction",
                completion_col="response",
                work_dir=tmp_p / "work",
                volume_dir=tmp_p / "vol",
                max_train=10,
                max_val=2,
                n_trials=2,
                max_steps=200,
                verify_gpu=False,
                train_fn=fake_train,
                merge_fn=fake_merge,
                reasoner_override=reasoner,
                optuna_module=_FakeOptuna,
            )
            self.assertAlmostEqual(res["summary"]["best_trial"]["val_loss"], 1.24)
            self.assertTrue(Path(res["bundle"]["zip_path"]).is_file())

    def test_autonomous_pipeline_uses_full_dataset_and_llm_plan(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            csv_path = tmp_p / "full_kaggle.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["prompt_text", "target_text"])
                writer.writeheader()
                for i in range(30):
                    writer.writerow({"prompt_text": f"Q{i}", "target_text": f"A{i}"})

            profile = inspect_dataset_profile(csv_path)
            self.assertEqual(profile["total_rows"], 30)

            suggested = valid_sample_params()
            suggested["lora_rank"] = 16

            call_idx = {"n": 0}

            def fake_colab_ai(prompt: str, _model: str | None) -> str:
                if "fine-tuning architect" in prompt:
                    return json.dumps({
                        "prompt_col": "prompt_text",
                        "completion_col": "target_text",
                        "system_instruction": "",
                        "n_trials": 3,
                        "max_steps": 250,
                        "max_seq_length": 512,
                        "rationale": "3 trials x 250 steps fits 30 rows cleanly.",
                    })
                call_idx["n"] += 1
                cfg = dict(suggested)
                cfg["lora_rank"] = 16 if call_idx["n"] == 1 else 32
                return json.dumps({"params": cfg, "rationale": f"Rank {cfg['lora_rank']}."})

            reasoner = GeminiReasoner(api_key="", colab_ai_fn=fake_colab_ai)

            def fake_train(**kw: Any) -> dict[str, Any]:
                return {
                    "status": "completed",
                    "val_loss": 1.21 if kw["params"]["lora_rank"] == 16 else 1.38,
                    "train_loss": 1.25,
                    "steps_completed": kw["max_steps"],
                }

            def fake_merge(adapter_dir: str | Path, output_dir: str | Path) -> Path:
                out = Path(output_dir)
                out.mkdir(parents=True, exist_ok=True)
                (out / "config.json").write_text('{"merged": true}', encoding="utf-8")
                return out

            res = run_autonomous_pipeline(
                dataset_file=csv_path,
                work_dir=tmp_p / "work",
                volume_dir=tmp_p / "vol",
                verify_gpu=False,
                train_fn=fake_train,
                merge_fn=fake_merge,
                reasoner_override=reasoner,
                optuna_module=_FakeOptuna,
            )
            # 30 rows -> 3 val (10%), 27 train (90%) -> entire dataset used
            self.assertEqual(res["dataset"]["num_train"] + res["dataset"]["num_val"], 30)
            self.assertEqual(res["plan"]["n_trials"], 3)
            self.assertEqual(res["plan"]["max_steps"], 250)
            self.assertEqual(res["summary"]["history"][1]["source"], "centaur_llm")
            self.assertAlmostEqual(res["summary"]["best_trial"]["val_loss"], 1.21)
            self.assertTrue(Path(res["bundle"]["zip_path"]).is_file())


if __name__ == "__main__":
    unittest.main()
