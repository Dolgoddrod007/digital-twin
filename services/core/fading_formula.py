"""Deterministic prototype of the experimental fading formula in specification §6.

W and Osc are supplied by an experimental upstream policy; these are not
validated clinical measures.
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class FormulaConfig:
    fade_start_days: float
    maximum_days: float
    beta: float
    active_threshold: float
    farewell_threshold: float
    delay_min_seconds: float
    delay_max_seconds: float
    delay_exponent: float

    def __post_init__(self) -> None:
        values = (self.fade_start_days, self.maximum_days, self.beta,
                  self.active_threshold, self.farewell_threshold,
                  self.delay_min_seconds, self.delay_max_seconds, self.delay_exponent)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Formula settings must be finite")
        if not 0 <= self.fade_start_days < self.maximum_days:
            raise ValueError("fade_start_days must precede maximum_days")
        if not 0 <= self.beta <= 1:
            raise ValueError("beta must be between 0 and 1")
        if not 0 < self.farewell_threshold < self.active_threshold <= 1:
            raise ValueError("Phase thresholds must be ordered in (0, 1]")
        if not 0 <= self.delay_min_seconds <= self.delay_max_seconds <= 86400:
            raise ValueError("Delays must be ordered and no longer than 24 hours")
        if self.delay_exponent <= 0:
            raise ValueError("Delay exponent must be positive")


def availability(elapsed_days: float, wellbeing: float, oscillation: float, config: FormulaConfig) -> float:
    """Evaluate A = min(1-s, 1-beta*s-(1-beta)*clamp(W))*Osc.

    This is the literal equation in the supplied spec, including its effect
    before fade_start_days. Wellbeing and oscillation are explicit inputs.
    """
    if not all(math.isfinite(value) for value in (elapsed_days, wellbeing, oscillation)):
        raise ValueError("Formula inputs must be finite")
    if not 0 <= oscillation <= 1:
        raise ValueError("Oscillation must be between 0 and 1")
    if elapsed_days >= config.maximum_days:
        return 0.0
    t = max(0.0, elapsed_days)
    x = max(0.0, min(1.0, (t - config.fade_start_days) /
                     (config.maximum_days - config.fade_start_days)))
    s = x * x * (3.0 - 2.0 * x)
    w = max(0.0, min(1.0, wellbeing))
    time_cap = 1.0 - s
    adjusted = 1.0 - config.beta * s - (1.0 - config.beta) * w
    return max(0.0, min(1.0, min(time_cap, adjusted) * oscillation))


def phase_for(available: float, elapsed_days: float, previous: str, config: FormulaConfig) -> str:
    if not math.isfinite(available) or not 0 <= available <= 1 or not math.isfinite(elapsed_days):
        raise ValueError("Invalid phase inputs")
    if previous not in {"ACTIVE", "FADING", "FAREWELL", "LOCKED"}:
        raise ValueError("Unknown prior phase")
    if previous == "LOCKED" or available == 0 or elapsed_days >= config.maximum_days:
        return "LOCKED"
    if previous == "FAREWELL" or available < config.farewell_threshold:
        return "FAREWELL"
    if previous == "FADING" or available < config.active_threshold or elapsed_days >= config.fade_start_days:
        return "FADING"
    return "ACTIVE"


def response_delay(available: float, config: FormulaConfig) -> float:
    if not math.isfinite(available) or not 0 <= available <= 1:
        raise ValueError("Availability must be between 0 and 1")
    return config.delay_min_seconds + (config.delay_max_seconds - config.delay_min_seconds) * (
        1.0 - available
    ) ** config.delay_exponent
