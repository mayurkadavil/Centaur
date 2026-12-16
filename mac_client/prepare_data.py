"""Prepare train/validation JSONL datasets from a public instruction dataset."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Iterable

DEFAULT_PUBLIC_DATASET = "tatsu-lab/alpaca"


def format_instruction_row(row: dict[str, Any]) -> dict[str, str] | None:
    """Convert an Alpaca-style or Dolly-style row into {'prompt': ..., 'completion': ...}."""
    if not isinstance(row, dict):
        return None

    # Already formatted
    if isinstance(row.get("prompt"), str) and isinstance(row.get("completion"), str):
        p = row["prompt"].strip()
        c = row["completion"].strip()
        if p and c:
            return {"prompt": p, "completion": c}
        return None

    instruction = str(row.get("instruction", "")).strip()
    inp = str(row.get("input", row.get("context", ""))).strip()
    output = str(row.get("output", row.get("response", ""))).strip()

    if not instruction or not output:
        return None

    if inp:
        prompt = f"### Instruction:\n{instruction}\n\n### Input:\n{inp}\n\n### Response:\n"
    else:
        prompt = f"### Instruction:\n{instruction}\n\n### Response:\n"

    return {"prompt": prompt, "completion": output}


def split_and_write_jsonl(
    rows: Iterable[dict[str, Any]],
    output_dir: str | Path,
    max_train: int = 4000,
    max_val: int = 400,
    seed: int = 42,
) -> dict[str, Any]:
    """Format, shuffle, split, and write train.jsonl and val.jsonl."""
    formatted: list[dict[str, str]] = []
    for row in rows:
        item = format_instruction_row(row)
        if item is not None:
            formatted.append(item)

    if len(formatted) < 2:
        raise ValueError("Need at least 2 valid instruction examples to create train/val splits.")

    rng = random.Random(seed)
    rng.shuffle(formatted)

    val_count = min(max_val, max(1, len(formatted) // 5))
    if len(formatted) - val_count < 1:
        val_count = 1
    train_count = min(max_train, len(formatted) - val_count)

    val_rows = formatted[:val_count]
    train_rows = formatted[val_count : val_count + train_count]

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    train_file = out_path / "train.jsonl"
    val_file = out_path / "val.jsonl"

    train_file.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n",
        encoding="utf-8",
    )
    val_file.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n",
        encoding="utf-8",
    )

    return {
        "train_path": str(train_file),
        "val_path": str(val_file),
        "num_train": len(train_rows),
        "num_val": len(val_rows),
    }


def prepare_from_huggingface(
    dataset_name: str = DEFAULT_PUBLIC_DATASET,
    split: str = "train",
    output_dir: str | Path = "data",
    max_train: int = 4000,
    max_val: int = 400,
    seed: int = 42,
) -> dict[str, Any]:
    """Download a slice of a public instruction dataset and write train/val JSONL."""
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "The 'datasets' package is required to download Hugging Face datasets locally. "
            "Install it with `pip install datasets` or pass a local JSON/JSONL file."
        ) from exc

    ds = load_dataset(dataset_name, split=split)
    return split_and_write_jsonl(ds, output_dir=output_dir, max_train=max_train, max_val=max_val, seed=seed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare train/val JSONL from an instruction dataset.")
    parser.add_argument("--dataset", default=DEFAULT_PUBLIC_DATASET, help="Hugging Face dataset name")
    parser.add_argument("--split", default="train", help="Dataset split")
    parser.add_argument("--output-dir", default="data", help="Output directory for train.jsonl and val.jsonl")
    parser.add_argument("--max-train", type=int, default=4000, help="Max training examples")
    parser.add_argument("--max-val", type=int, default=400, help="Max validation examples")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    summary = prepare_from_huggingface(
        dataset_name=args.dataset,
        split=args.split,
        output_dir=args.output_dir,
        max_train=args.max_train,
        max_val=args.max_val,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
