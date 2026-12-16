"""Gemini Centaur advisor: uses Colab-native google.colab.ai (zero API keys) with GEMINI_API_KEY fallback."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable

from .config import SEARCH_SPACE, canonical_params_key, validate_hyperparameters

DEFAULT_COLAB_AI_MODEL = "google/gemini-3.1-pro-preview"
DEFAULT_GEMINI_API_MODEL = "gemini-3.1-pro-preview"
DEFAULT_GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

# Signature: (prompt_text, model_name_or_None) -> response_text
ColabAiGenerator = Callable[[str, str | None], str]
# Signature: (url, headers, payload_dict, timeout_sec) -> (status_code, response_dict)
GeminiHttpTransport = Callable[[str, dict[str, str], dict[str, Any], int], tuple[int, dict[str, Any]]]


class GeminiAdvisorError(RuntimeError):
    """Raised when Gemini advisor fails."""


@dataclass(frozen=True)
class AdvisorSuggestion:
    params: dict[str, int | float]
    rationale: str
    estimated_cost_usd: float = 0.0
    actual_cost_usd: float = 0.0


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract and parse a JSON object from an LLM response string."""
    if not isinstance(text, str) or not text.strip():
        raise GeminiAdvisorError("Empty response from Gemini advisor.")

    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise GeminiAdvisorError(f"Advisor response is not valid JSON: {exc}") from exc

    if not isinstance(parsed, dict):
        raise GeminiAdvisorError(f"Advisor JSON must be an object, got {type(parsed).__name__}")
    return parsed


def _default_colab_ai_generate(prompt: str, model_name: str | None) -> str:
    """Call Colab's built-in google.colab.ai.generate_text without any API key."""
    try:
        from google.colab import ai  # type: ignore[import-not-found]
    except ImportError as exc:
        raise GeminiAdvisorError("google.colab.ai is not available in this environment.") from exc

    result: Any = None
    if model_name:
        try:
            result = ai.generate_text(prompt, model_name=model_name)
        except Exception:
            # Model IDs in google.colab.ai can vary by Colab tier/version; retry with Colab's default model.
            result = ai.generate_text(prompt)
    else:
        result = ai.generate_text(prompt)

    if result is None or not str(result).strip():
        raise GeminiAdvisorError("google.colab.ai returned an empty response.")
    return str(result)


def _default_gemini_http_post(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_sec: int,
) -> tuple[int, dict[str, Any]]:
    try:
        import requests  # type: ignore[import-not-found]

        resp = requests.post(url, headers=headers, json=payload, timeout=timeout_sec)
        data = resp.json()
        if not isinstance(data, dict):
            raise GeminiAdvisorError(f"Gemini API returned unexpected JSON type: {type(data).__name__}")
        return int(resp.status_code), data
    except ImportError:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                return int(resp.status), json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            try:
                err_json = json.loads(raw)
            except ValueError:
                err_json = {"error": {"message": raw}}
            return int(exc.code), err_json
        except urllib.error.URLError as exc:
            raise GeminiAdvisorError(f"Gemini API network error: {exc.reason}") from exc


def resolve_gemini_api_key(explicit_key: str | None = None) -> str:
    """Resolve GEMINI_API_KEY from argument, environment, or Colab userdata (never prints key)."""
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        secret = userdata.get("GEMINI_API_KEY")
        if isinstance(secret, str) and secret.strip():
            return secret.strip()
    except Exception:
        pass
    return ""


@dataclass(frozen=True)
class GeminiConfig:
    colab_model: str = DEFAULT_COLAB_AI_MODEL
    api_model: str = DEFAULT_GEMINI_API_MODEL
    api_base_url: str = DEFAULT_GEMINI_API_BASE
    timeout_sec: int = 60


class GeminiReasoner:
    """Metadata-only Centaur advisor using google.colab.ai first, with GEMINI_API_KEY fallback."""

    def __init__(
        self,
        api_key: str | None = None,
        config: GeminiConfig | None = None,
        colab_ai_fn: ColabAiGenerator | None = None,
        http_transport: GeminiHttpTransport | None = None,
    ) -> None:
        self._api_key = resolve_gemini_api_key(api_key)
        self.config = config or GeminiConfig()
        self._colab_ai_fn = colab_ai_fn or _default_colab_ai_generate
        self._transport = http_transport or _default_gemini_http_post
        self.spent_usd: float = 0.0
        self.last_backend: str = ""

    @staticmethod
    def build_metadata_prompt(
        trial_history: list[dict[str, Any]],
        dataset_stats: dict[str, int],
        max_steps: int,
    ) -> str:
        """Build a strictly metadata-only prompt (no raw prompts, completions, or dataset text)."""
        num_train = dataset_stats.get("num_train_examples")
        sanitized_history: list[dict[str, Any]] = []
        best_entry: dict[str, Any] | None = None

        for entry in trial_history:
            raw_params = entry.get("params") or {}
            safe_params = {k: raw_params[k] for k in sorted(SEARCH_SPACE.keys()) if k in raw_params}
            safe_entry: dict[str, Any] = {
                "trial_number": int(entry.get("trial_number", len(sanitized_history))),
                "status": str(entry.get("status", "unknown")),
                "params": safe_params,
            }
            for metric_key in ("val_loss", "train_loss", "steps_completed", "duration_sec"):
                val = entry.get(metric_key)
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    safe_entry[metric_key] = val

            val_loss = safe_entry.get("val_loss")
            train_loss = safe_entry.get("train_loss")
            if isinstance(val_loss, (int, float)) and isinstance(train_loss, (int, float)):
                safe_entry["generalization_gap"] = round(float(val_loss) - float(train_loss), 4)

            bs = safe_params.get("batch_size")
            ga = safe_params.get("gradient_accumulation_steps")
            if isinstance(bs, int) and isinstance(ga, int):
                eff_bs = bs * ga
                safe_entry["effective_batch_size"] = eff_bs
                steps_used = safe_entry.get("steps_completed", max_steps)
                if isinstance(num_train, int) and num_train > 0 and isinstance(steps_used, int) and steps_used > 0:
                    safe_entry["estimated_epochs"] = round((eff_bs * steps_used) / num_train, 2)

            dur = safe_entry.get("duration_sec")
            steps_done = safe_entry.get("steps_completed")
            if isinstance(dur, (int, float)) and isinstance(steps_done, int) and steps_done > 0:
                safe_entry["sec_per_step"] = round(float(dur) / steps_done, 4)

            rank = safe_params.get("lora_rank")
            alpha = safe_params.get("lora_alpha")
            if isinstance(rank, int) and rank > 0 and isinstance(alpha, int):
                safe_entry["lora_alpha_to_rank_ratio"] = round(alpha / rank, 2)

            raw_curve = entry.get("eval_curve")
            if isinstance(raw_curve, list) and raw_curve:
                parsed_curve = [
                    {"step": int(pt["step"]), "val_loss": round(float(pt["val_loss"]), 4)}
                    for pt in raw_curve
                    if isinstance(pt, dict)
                    and isinstance(pt.get("step"), int)
                    and isinstance(pt.get("val_loss"), (int, float))
                ]
                if parsed_curve:
                    safe_entry["eval_curve"] = parsed_curve
                    min_loss = min(pt["val_loss"] for pt in parsed_curve)
                    if parsed_curve[-1]["val_loss"] > min_loss + 0.01:
                        safe_entry["overfit_rebound"] = True

            if safe_entry["status"] == "completed" and isinstance(val_loss, (int, float)):
                if best_entry is None or float(val_loss) < float(best_entry["val_loss"]):
                    best_entry = safe_entry

            sanitized_history.append(safe_entry)

        safe_stats = {
            k: int(dataset_stats[k])
            for k in ("num_train_examples", "num_val_examples", "max_seq_length")
            if k in dataset_stats and isinstance(dataset_stats[k], int)
        }

        completed_losses = [
            float(e["val_loss"])
            for e in sanitized_history
            if e["status"] == "completed" and isinstance(e.get("val_loss"), (int, float))
        ]
        plateau_detected = (
            len(completed_losses) >= 2
            and (max(completed_losses[-2:]) - min(completed_losses[-2:])) < 0.002
        )
        tried_layers = {e["params"].get("num_layers") for e in sanitized_history if isinstance(e.get("params"), dict)}
        tried_bs = {e["params"].get("batch_size") for e in sanitized_history if isinstance(e.get("params"), dict)}
        tried_alphas = {e["params"].get("lora_alpha") for e in sanitized_history if isinstance(e.get("params"), dict)}
        unexplored_dimensions = {
            "num_layers": [v for v in SEARCH_SPACE["num_layers"] if v not in tried_layers],
            "batch_size": [v for v in SEARCH_SPACE["batch_size"] if v not in tried_bs],
            "lora_alpha": [v for v in SEARCH_SPACE["lora_alpha"] if v not in tried_alphas],
        }

        payload = {
            "objective": "minimize val_loss and training duration_sec for Qwen2.5-1.5B-Instruct LoRA fine-tuning",
            "max_steps_per_trial": int(max_steps),
            "dataset_stats": safe_stats,
            "search_space": SEARCH_SPACE,
            "best_trial_so_far": best_entry,
            "plateau_detected": plateau_detected,
            "unexplored_dimensions": unexplored_dimensions,
            "completed_trials": sanitized_history,
            "optimization_guidelines": [
                "Inspect eval_curve + generalization_gap across completed_trials to diagnose underfitting vs overfitting.",
                "If plateau_detected is true (last 2 trials within 0.002 val_loss), DO NOT make another tiny tweak on the same num_layers and batch_size. Make a decisive structural move using unexplored_dimensions (e.g., try num_layers=24 or 28, batch_size=4, or higher lora_alpha=64/128).",
                "Higher LoRA scaling (lora_alpha_to_rank_ratio of 4.0 to 8.0, e.g. lora_alpha=32/64/128) paired with num_layers=24 and batch_size=4 often unlocks lower val_loss than num_layers=16.",
                "If eval_curve is still decreasing at the final step and generalization_gap <= 0.25, push capacity or learning_rate (5e-5 to 1.5e-4); whenever overfit_rebound is true or generalization_gap > 0.25, regularize with lora_dropout >= 0.1, weight_decay >= 0.05, and lower learning_rate (<= 8e-5) or gradient_accumulation_steps=1.",
            ],
            "output_format": {
                "params": "dict containing all 9 hyperparameters strictly within search_space",
                "rationale": "1-2 short sentences explaining the choice",
            },
        }
        return (
            "You are an autonomous ML hyperparameter optimization advisor.\n"
            "Return ONLY a valid JSON object with keys 'params' and 'rationale', and no extra prose.\n"
            "Suggest a configuration strictly within search_space that has NOT been tried in completed_trials.\n\n"
            + json.dumps(payload, sort_keys=True)
        )

    def _query_gemini_rest_api(self, prompt: str) -> str:
        if not self._api_key:
            raise GeminiAdvisorError(
                "Neither google.colab.ai nor GEMINI_API_KEY is available."
            )
        url = f"{self.config.api_base_url}/{self.config.api_model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }
        body = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.2,
                "responseMimeType": "application/json",
            },
        }
        status_code, data = self._transport(url, headers, body, self.config.timeout_sec)
        if status_code >= 400:
            err = data.get("error", {})
            msg = err.get("message", str(data)) if isinstance(err, dict) else str(data)
            raise GeminiAdvisorError(f"Gemini API error (HTTP {status_code}): {msg}")

        candidates = data.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise GeminiAdvisorError("Gemini API response missing 'candidates'.")
        content = candidates[0].get("content", {}) if isinstance(candidates[0], dict) else {}
        parts = content.get("parts") if isinstance(content, dict) else None
        if not isinstance(parts, list) or not parts or not isinstance(parts[0], dict):
            raise GeminiAdvisorError("Gemini API response missing text parts.")
        text = parts[0].get("text")
        if not isinstance(text, str) or not text.strip():
            raise GeminiAdvisorError("Gemini API returned empty text.")
        return text

    def _generate_raw_response(self, prompt: str) -> str:
        try:
            text = self._colab_ai_fn(prompt, self.config.colab_model)
            if text and text.strip():
                self.last_backend = "google.colab.ai"
                return text
            if not self._api_key:
                raise GeminiAdvisorError("google.colab.ai returned empty text and GEMINI_API_KEY is not set.")
        except Exception as colab_exc:
            if not self._api_key:
                raise GeminiAdvisorError(
                    f"google.colab.ai failed ({colab_exc}) and GEMINI_API_KEY is not set."
                ) from colab_exc

        text = self._query_gemini_rest_api(prompt)
        self.last_backend = "gemini_rest_api"
        return text

    def suggest_hyperparameters(
        self,
        trial_history: list[dict[str, Any]],
        dataset_stats: dict[str, int],
        max_steps: int,
        seen_configs: set[tuple[tuple[str, int | float], ...]] | None = None,
    ) -> AdvisorSuggestion:
        """Request a validated, non-duplicate hyperparameter suggestion from Gemini."""
        prompt = self.build_metadata_prompt(
            trial_history=trial_history,
            dataset_stats=dataset_stats,
            max_steps=max_steps,
        )
        raw_text = self._generate_raw_response(prompt)
        parsed = extract_json_object(raw_text)
        raw_params = parsed.get("params", parsed)
        validated_params = validate_hyperparameters(raw_params)

        existing_keys: set[tuple[tuple[str, int | float], ...]] = set(seen_configs or set())
        for entry in trial_history:
            p = entry.get("params")
            if isinstance(p, dict):
                try:
                    existing_keys.add(canonical_params_key(p))
                except ValueError:
                    continue

        if canonical_params_key(validated_params) in existing_keys:
            raise GeminiAdvisorError("Gemini suggested a duplicate hyperparameter configuration.")

        rationale = str(parsed.get("rationale", "")).strip() or "No rationale provided."
        return AdvisorSuggestion(
            params=validated_params,
            rationale=rationale,
            estimated_cost_usd=0.0,
            actual_cost_usd=0.0,
        )

    def recommend_training_plan(self, dataset_profile: dict[str, Any]) -> dict[str, Any]:
        """Ask Gemini to choose columns, instruction prefix, n_trials, max_steps, and max_seq_length."""
        columns = list(dataset_profile.get("columns") or [])
        if not columns:
            raise GeminiAdvisorError("Dataset profile has no columns.")

        prompt = (
            "You are an autonomous LLM fine-tuning architect for Qwen/Qwen2.5-1.5B-Instruct LoRA.\n"
            "Inspect the dataset profile below and return ONLY a valid JSON object with keys:\n"
            "- 'prompt_col': exact column name from 'columns' for the input/question\n"
            "- 'completion_col': exact column name from 'columns' for the target/answer\n"
            "- 'system_instruction': short task instruction prefix (or '' if prompt_col is already self-contained)\n"
            "- 'n_trials': integer between 3 and 8 (optimal number of Centaur tuning trials for this dataset)\n"
            "- 'max_steps': integer between 200 and 1200 (optimal steps per trial for ~1-1.5 epochs without overfitting)\n"
            "- 'max_seq_length': either 512 or 1024\n"
            "- 'rationale': 1-2 short sentences explaining your choices\n\n"
            + json.dumps(dataset_profile, sort_keys=True)
        )
        raw_text = self._generate_raw_response(prompt)
        parsed = extract_json_object(raw_text)

        prompt_col = str(parsed.get("prompt_col", "")).strip()
        if prompt_col not in columns:
            prompt_col = str(dataset_profile.get("suggested_prompt_col") or columns[0])

        completion_col = str(parsed.get("completion_col", "")).strip()
        if completion_col not in columns or (len(columns) > 1 and completion_col == prompt_col):
            fallback_comp = str(dataset_profile.get("suggested_completion_col") or "")
            completion_col = fallback_comp if fallback_comp in columns else columns[-1]

        sys_inst = str(parsed.get("system_instruction", "")).strip()

        try:
            n_trials = int(parsed.get("n_trials", 5))
        except (TypeError, ValueError):
            n_trials = 5
        n_trials = max(3, min(8, n_trials))

        try:
            max_steps = int(parsed.get("max_steps", 400))
        except (TypeError, ValueError):
            max_steps = 400
        max_steps = max(200, min(1200, max_steps))

        raw_seq = parsed.get("max_seq_length", 512)
        max_seq_length = 1024 if raw_seq == 1024 else 512
        rationale = str(parsed.get("rationale", "")).strip() or "Auto-configured by Gemini."

        return {
            "prompt_col": prompt_col,
            "completion_col": completion_col,
            "system_instruction": sys_inst,
            "n_trials": n_trials,
            "max_steps": max_steps,
            "max_seq_length": max_seq_length,
            "rationale": rationale,
        }
