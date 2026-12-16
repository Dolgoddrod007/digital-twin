"""Experimental text heuristics, not a medical or wellbeing assessment."""
from dataclasses import dataclass
from datetime import datetime, timedelta
import math
import re


_FEATURES = {
    "daily": re.compile(r"\b(?:работ\w*|учеб\w*|магазин\w*|готов\w*|быт\w*|прогул\w*)", re.I),
    "future": re.compile(r"\b(?:завтра|планир\w*|собираюсь|будущ\w*|на следующей неделе)", re.I),
    "insight": re.compile(r"\b(?:я понима\w*|я осозна\w*|я заметил\w*|потому что)", re.I),
    "positive": re.compile(r"\b(?:рад\w*|интересно|получилось|спокойн\w*|приятно)", re.I),
    "negative": re.compile(r"\b(?:тревож\w*|страшно|плохо|безнад[её]ж\w*|не справляюсь)", re.I),
    "loss": re.compile(r"\b(?:скучаю|утрат\w*|потерял\w*|горю\w*|умер\w*)", re.I),
}


@dataclass(frozen=True)
class FadingMetrics:
    w: float
    osc: float
    mode: str
    sample_count: int
    sufficient: bool


@dataclass(frozen=True)
class OrientationStats:
    lo_share: float | None
    transitions: int
    comparable_pairs: int


def orientation_stats(messages) -> OrientationStats:
    """Descriptive signals only; unknown/mixed turns break adjacent pairs."""
    labels = [row[2] for row in sorted(messages, key=lambda row: row[0])]
    classified = [label for label in labels if label in {"LO", "RO"}]
    pairs = [(left, right) for left, right in zip(labels, labels[1:])
             if left in {"LO", "RO"} and right in {"LO", "RO"}]
    return OrientationStats(
        lo_share=(classified.count("LO") / len(classified)) if classified else None,
        transitions=sum(left != right for left, right in pairs),
        comparable_pairs=len(pairs),
    )


def calculate_metrics(messages, now: datetime, settings: dict) -> FadingMetrics:
    """Use ordered (timestamp, content, orientation) rows within a configured window.

    Text is only processed in memory. Scores and directional labels are rough
    research proxies, not diagnoses or verified indicators of grief recovery.
    """
    alpha = float(settings["ema_alpha"])
    neutral = float(settings["neutral_w"])
    osc_min = float(settings["osc_min"])
    if not all(math.isfinite(x) and 0 <= x <= 1 for x in (alpha, neutral, osc_min)) or alpha == 0:
        raise ValueError("Invalid metric settings")
    window = float(settings["window_days"])
    max_messages = int(settings["max_messages"])
    minimum = int(settings["minimum_messages"])
    lo_days = float(settings["lo_min_days"])
    avoid_days = float(settings["avoid_days"])
    lo_threshold = float(settings["lo_share_threshold"])
    ro_threshold = float(settings["ro_share_threshold"])
    if (window <= 0 or max_messages < 1 or minimum < 1 or lo_days < 0 or avoid_days < 0
            or not 0 <= lo_threshold <= 1 or not 0 <= ro_threshold <= 1
            or not all(math.isfinite(x) for x in (window, lo_days, avoid_days, lo_threshold, ro_threshold))):
        raise ValueError("Invalid metric window or thresholds")
    weights = {key: float(settings[key + "_weight"]) for key in _FEATURES}
    if any(not math.isfinite(value) or value < 0 or value > 1 for value in weights.values()):
        raise ValueError("Invalid metric weights")
    rows = sorted((row for row in messages if now - timedelta(days=window) <= row[0] <= now), key=lambda row: row[0])[-max_messages:]
    if len(rows) < minimum:
        return FadingMetrics(neutral, 1.0, "insufficient", len(rows), False)
    w = neutral
    for _, text, _ in rows:
        found = {name: bool(pattern.search(text or "")) for name, pattern in _FEATURES.items()}
        value = neutral + sum(weights[key] for key in ("daily", "future", "insight", "positive") if found[key])
        value -= sum(weights[key] for key in ("negative", "loss") if found[key])
        w = alpha * max(0.0, min(1.0, value)) + (1.0 - alpha) * w
    oriented = [(ts, orient) for ts, _, orient in rows if orient in {"LO", "RO"}]
    if len(oriented) < minimum:
        return FadingMetrics(w, 1.0, "insufficient_orientation", len(rows), False)
    count = len(oriented)
    p_lo = sum(orientation == "LO" for _, orientation in oriented) / count
    p_ro = sum(orientation == "RO" for _, orientation in oriented) / count
    last_lo = next((ts for ts, orientation in reversed(oriented) if orientation == "LO"), None)
    trailing_lo = []
    for ts, orientation in reversed(oriented):
        if orientation != "LO":
            break
        trailing_lo.append(ts)
    if (p_lo > lo_threshold and len(trailing_lo) >= minimum
            and (now - trailing_lo[-1]).total_seconds() >= lo_days * 86400):
        return FadingMetrics(w, osc_min, "steer_to_ro", len(rows), True)
    if p_ro > ro_threshold and (last_lo is None or now - last_lo >= timedelta(days=avoid_days)) and now - oriented[0][0] >= timedelta(days=avoid_days):
        return FadingMetrics(w, 1.0, "steer_to_lo_check", len(rows), True)
    return FadingMetrics(w, 1.0, "free", len(rows), True)
