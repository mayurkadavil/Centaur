"""Tests for train_serverless.py: dataset validation, tokenization/truncation, cache, and CPU refusal."""

from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from mac_client.tests.test_config import valid_sample_params
from mac_client.train_serverless import (
    DatasetExample,
    DatasetValidationError,
    get_or_build_tokenized_cache,
    parse_and_validate_jsonl,
    run_lora_training,
    tokenize_example,
)


class _DummyTokenizer:
    eos_token_id = 2
    pad_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        # 1 token per whitespace-separated word (deterministic).
        return [10 + i for i, _ in enumerate(text.split())]


class TestTrainServerless(unittest.TestCase):
    def test_jsonl_validation_rejects_malformed_rows(self) -> None:
        valid = '{"prompt": "Hi", "completion": "Hello"}\n{"prompt": "Q", "completion": "A"}\n'
        rows = parse_and_validate_jsonl(valid)
        self.assertEqual(len(rows), 2)

        for bad in (
            "",
            "not json\n",
            '["a list"]\n',
            '{"prompt": "", "completion": "ok"}\n',
            '{"prompt": "ok"}\n',
            '{"prompt": 123, "completion": "ok"}\n',
        ):
            with self.assertRaises(DatasetValidationError):
                parse_and_validate_jsonl(bad)

    def test_tokenization_masks_prompt_and_preserves_completion_on_truncation(self) -> None:
        tok = _DummyTokenizer()
        ex = DatasetExample(
            prompt=" ".join(f"p{i}" for i in range(40)),
            completion=" ".join(f"c{i}" for i in range(10)),
        )
        out = tokenize_example(ex, tok, max_seq_length=24)
        self.assertEqual(len(out["input_ids"]), 24)
        self.assertEqual(len(out["labels"]), 24)
        # Prompt tokens masked with -100, and trainable completion tokens preserved.
        self.assertTrue(any(lbl == -100 for lbl in out["labels"]))
        trainable = [lbl for lbl in out["labels"] if lbl != -100]
        self.assertGreaterEqual(len(trainable), 8)

    def test_versioned_tokenization_cache(self) -> None:
        tok = _DummyTokenizer()
        train_j = '{"prompt": "p1", "completion": "c1"}\n'
        val_j = '{"prompt": "p2", "completion": "c2"}\n'
        with tempfile.TemporaryDirectory() as tmp:
            _, hit1 = get_or_build_tokenized_cache("ds1", train_j, val_j, tok, tmp, max_seq_length=32, cache_version="v1")
            _, hit2 = get_or_build_tokenized_cache("ds1", train_j, val_j, tok, tmp, max_seq_length=32, cache_version="v1")
            _, hit3 = get_or_build_tokenized_cache("ds1", train_j, val_j, tok, tmp, max_seq_length=32, cache_version="v2")
            self.assertFalse(hit1)
            self.assertTrue(hit2)
            self.assertFalse(hit3)

    def test_refuses_cpu_only_training(self) -> None:
        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
        with patch.dict(sys.modules, {"torch": fake_torch}):
            with self.assertRaises(RuntimeError) as ctx:
                run_lora_training("ds1", "t0", valid_sample_params(), max_steps=10)
            self.assertIn("CPU-only", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
