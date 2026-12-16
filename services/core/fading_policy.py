"""Versioned per-profile experimental fading configuration."""
import json
from dataclasses import replace
from pathlib import Path
from services.core.fading_formula import FormulaConfig
from services.core.fading_metrics import calculate_metrics
from datetime import datetime, timezone

_POLICY_PATH = Path(__file__).resolve().parents[2] / "config" / "fading_policy.json"
VERSION = "formula-v1-experimental"
FIRST_ITERATION_MAX_DAYS = 7.0


def load_new_policy() -> dict:
    policy = json.loads(_POLICY_PATH.read_text(encoding="utf-8"))
    config = validate_policy(policy)
    if config.maximum_days > FIRST_ITERATION_MAX_DAYS:
        raise ValueError("New policies cannot exceed the first-iteration lifetime")
    return policy


def effective_config(policy: dict) -> FormulaConfig:
    """Apply the temporary lifetime cap without rewriting a saved consent snapshot."""
    config = validate_policy(policy)
    if config.maximum_days <= FIRST_ITERATION_MAX_DAYS:
        return config
    scale = FIRST_ITERATION_MAX_DAYS / config.maximum_days
    return replace(config, fade_start_days=config.fade_start_days * scale,
                   maximum_days=FIRST_ITERATION_MAX_DAYS)


def validate_policy(policy: dict) -> FormulaConfig:
    if not isinstance(policy, dict) or policy.get("version") != VERSION:
        raise ValueError("Unsupported fading policy version")
    keys = ("fade_start_days", "maximum_days", "beta", "active_threshold",
            "farewell_threshold", "delay_min_seconds", "delay_max_seconds", "delay_exponent")
    config = FormulaConfig(**{key: float(policy[key]) for key in keys})
    if config.maximum_days > 98 or config.beta <= 0 or float(policy["metrics"]["osc_min"]) <= 0:
        raise ValueError("Fading policy must have a positive beta and oscillation floor and a maximum of 98 days")
    # Validate settings even when there are not yet any messages.
    calculate_metrics([], datetime.now(timezone.utc), policy["metrics"])
    return config
