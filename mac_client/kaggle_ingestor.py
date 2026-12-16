"""Universal Kaggle dataset ingestor: inspects CSV/JSON/JSONL/ZIP files and formats them for LoRA tuning."""

from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path
from typing import Any

from .prepare_data import split_and_write_jsonl

_PROMPT_CANDIDATES = (
    "instruction",
    "prompt",
    "question",
    "query",
    "input",
    "context",
    "title",
    "text",
    "article",
    "review",
    "problem",
)

_COMPLETION_CANDIDATES = (
    "output",
    "completion",
    "response",
    "answer",
    "target",
    "label",
    "summary",
    "solution",
    "code",
    "sentiment",
    "category",
)


def _extract_if_zip(file_path: Path, extract_dir: Path | None = None) -> Path:
    """If file_path is a .zip archive, extract the first CSV/JSON/JSONL file and return its path."""
    if file_path.suffix.lower() != ".zip":
        return file_path

    target_dir = extract_dir or (file_path.parent / f"{file_path.stem}_extracted")
    target_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(file_path, "r") as zf:
        candidates = [
            name
            for name in zf.namelist()
            if not name.endswith("/")
            and not Path(name).name.startswith(".")
            and Path(name).suffix.lower() in {".csv", ".json", ".jsonl"}
        ]
        if not candidates:
            raise ValueError("ZIP archive does not contain any .csv, .json, or .jsonl files.")
        chosen = candidates[0]
        extracted = Path(zf.extract(chosen, path=target_dir))
        return extracted


def _load_raw_rows(file_path: str | Path, max_rows: int | None = None) -> list[dict[str, Any]]:
    """Load rows as list[dict] from CSV, JSON, JSONL, or ZIP."""
    path = _extract_if_zip(Path(file_path))
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    suffix = path.suffix.lower()
    rows: list[dict[str, Any]] = []

    if suffix == ".csv":
        with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(dict(row))
                if max_rows is not None and len(rows) >= max_rows:
                    break
    elif suffix == ".jsonl":
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                obj = json.loads(stripped)
                if isinstance(obj, dict):
                    rows.append(obj)
                    if max_rows is not None and len(rows) >= max_rows:
                        break
    elif suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        if isinstance(data, dict):
            # Support common wrapper keys like {"data": [...]} or {"rows": [...]}
            for key in ("data", "rows", "records", "examples"):
                if isinstance(data.get(key), list):
                    data = data[key]
                    break
        if not isinstance(data, list):
            raise ValueError("JSON dataset must be a list of objects (or contain a 'data'/'rows' list).")
        for item in data:
            if isinstance(item, dict):
                rows.append(item)
                if max_rows is not None and len(rows) >= max_rows:
                    break
    else:
        raise ValueError(f"Unsupported dataset format '{suffix}'. Use .csv, .json, .jsonl, or .zip.")

    if not rows:
        raise ValueError("Dataset file contains no valid object rows.")
    return rows


def auto_detect_columns(columns: list[str]) -> tuple[str, str]:
    """Heuristically pick (prompt_col, completion_col) from column names."""
    if not columns:
        raise ValueError("Dataset has no columns.")
    lower_map = {col.lower().strip(): col for col in columns}

    prompt_col = next((lower_map[c] for c in _PROMPT_CANDIDATES if c in lower_map), columns[0])
    completion_col = next(
        (lower_map[c] for c in _COMPLETION_CANDIDATES if c in lower_map and lower_map[c] != prompt_col),
        "",
    )
    if not completion_col:
        remaining = [c for c in columns if c != prompt_col]
        completion_col = remaining[0] if remaining else prompt_col
    return prompt_col, completion_col


def inspect_dataset_columns(
    file_path: str | Path,
    preview_limit: int = 5,
) -> dict[str, Any]:
    """Return column names, auto-detected prompt/completion columns, and sample rows."""
    rows = _load_raw_rows(file_path, max_rows=max(preview_limit, 1))
    columns = list(rows[0].keys())
    prompt_col, completion_col = auto_detect_columns(columns)
    return {
        "columns": columns,
        "suggested_prompt_col": prompt_col,
        "suggested_completion_col": completion_col,
        "preview_rows": rows[:preview_limit],
    }


def inspect_dataset_profile(
    file_path: str | Path,
    preview_limit: int = 3,
) -> dict[str, Any]:
    """Inspect the full dataset's row count, columns, and sample preview for LLM planning."""
    rows = _load_raw_rows(file_path)
    columns = list(rows[0].keys())
    prompt_col, completion_col = auto_detect_columns(columns)

    sample_rows: list[dict[str, str]] = []
    for row in rows[:preview_limit]:
        sample_rows.append({k: str(row.get(k, ""))[:200] for k in columns})

    return {
        "total_rows": len(rows),
        "columns": columns,
        "suggested_prompt_col": prompt_col,
        "suggested_completion_col": completion_col,
        "sample_rows": sample_rows,
    }


def prepare_full_dataset_to_jsonl(
    file_path: str | Path,
    output_dir: str | Path,
    prompt_col: str,
    completion_col: str,
    system_instruction: str = "",
    seed: int = 42,
) -> dict[str, Any]:
    """Convert the ENTIRE Kaggle dataset (90% train / 10% val, max 1000 val) into JSONL."""
    raw_rows = _load_raw_rows(file_path)
    total = len(raw_rows)
    val_count = min(1000, max(1, total // 10))
    train_count = max(1, total - val_count)
    return convert_kaggle_dataset_to_jsonl(
        file_path=file_path,
        output_dir=output_dir,
        prompt_col=prompt_col,
        completion_col=completion_col,
        system_instruction=system_instruction,
        max_train=train_count,
        max_val=val_count,
        seed=seed,
    )


def convert_kaggle_dataset_to_jsonl(
    file_path: str | Path,
    output_dir: str | Path,
    prompt_col: str,
    completion_col: str,
    system_instruction: str = "",
    max_train: int = 4000,
    max_val: int = 400,
    seed: int = 42,
) -> dict[str, Any]:
    """Convert any CSV/JSON/JSONL/ZIP Kaggle dataset into train.jsonl and val.jsonl."""
    raw_rows = _load_raw_rows(file_path)
    prefix = system_instruction.strip()

    formatted_rows: list[dict[str, str]] = []
    for row in raw_rows:
        p_raw = row.get(prompt_col)
        c_raw = row.get(completion_col)
        if p_raw is None or c_raw is None:
            continue
        p_text = str(p_raw).strip()
        c_text = str(c_raw).strip()
        if not p_text or not c_text:
            continue

        if prefix:
            prompt = f"### Instruction:\n{prefix}\n\n### Input:\n{p_text}\n\n### Response:\n"
        else:
            prompt = f"### Instruction:\n{p_text}\n\n### Response:\n"
        formatted_rows.append({"prompt": prompt, "completion": c_text})

    if len(formatted_rows) < 2:
        raise ValueError(
            f"Need at least 2 non-empty rows for columns '{prompt_col}' -> '{completion_col}'."
        )

    return split_and_write_jsonl(
        formatted_rows,
        output_dir=output_dir,
        max_train=max_train,
        max_val=max_val,
        seed=seed,
    )
