from datetime import datetime, timedelta, timezone
import json
from sqlalchemy import select
from sqlalchemy.orm import Session
from db.connection import SessionLocal
from db.models import TwinProfile, ChatMessage
from services.core.fading_formula import availability as formula_availability, phase_for, response_delay as formula_delay
from services.core.fading_metrics import calculate_metrics
from services.core.fading_policy import effective_config

TEST_LOCK_AFTER = timedelta(days=7)
AVAILABILITY_WINDOW = timedelta(days=3)
ALPHA = 0.3
BETA = 0.2
ACTIVE_AVAILABILITY_THRESHOLD = 0.7
ACTIVE_RECOVERY_THRESHOLD = 0.75
FAREWELL_AVAILABILITY_THRESHOLD = 0.35


def _formula_inputs(session: Session, twin: TwinProfile, now: datetime):
    policy = json.loads(twin.fading_policy_json)
    config = effective_config(policy)
    window_start = max(twin.activated_at, now - timedelta(days=float(policy["metrics"]["window_days"])))
    rows = session.execute(
        select(ChatMessage.created_at, ChatMessage.content, ChatMessage.grief_orientation)
        .where(ChatMessage.twin_id == twin.id, ChatMessage.role == "user",
               ChatMessage.created_at >= window_start, ChatMessage.created_at <= now)
        .order_by(ChatMessage.created_at.desc(), ChatMessage.id.desc())
        .limit(int(policy["metrics"]["max_messages"]))
    ).all()
    metrics = calculate_metrics(rows, now, policy["metrics"])
    return policy, config, metrics


def delivery_delay(twin: TwinProfile | None, now: datetime | None = None) -> float:
    if twin is None:
        return 0.0
    available = min(1.0, max(0.0, twin.availability_effective if twin.availability_effective is not None else 1.0))
    if not twin.fading_policy_json:
        return 3.0 * (1.0 - available)
    config = effective_config(json.loads(twin.fading_policy_json))
    elapsed_days = ((now or datetime.now(timezone.utc)) - twin.activated_at).total_seconds() / 86400
    # The explicitly described active phase remains immediate until fade start.
    if elapsed_days < config.fade_start_days and twin.current_state == "ACTIVE":
        return 0.0
    return formula_delay(available, config)


def fading_steering(twin_id: int) -> str | None:
    with SessionLocal() as session:
        twin = session.get(TwinProfile, twin_id)
        if not twin or not twin.fading_policy_json or not twin.activated_at:
            return None
        _, _, metrics = _formula_inputs(session, twin, datetime.now(timezone.utc))
        return metrics.mode if metrics.sufficient else None


def _update_effective_availability(
    session: Session,
    twin: TwinProfile,
    now: datetime,
    activated_at: datetime,
    active_duration: timedelta,
) -> float:
    schedule_days = TEST_LOCK_AFTER.total_seconds() / 86400
    elapsed_position = min(
        max(active_duration.total_seconds() / 86400, 0.0),
        schedule_days,
    )
    previous_position = twin.schedule_position or 0.0
    schedule_position = min(schedule_days, max(previous_position, elapsed_position))
    scheduled_availability = max(0.0, 1.0 - schedule_position / schedule_days)
    window_start = max(now - AVAILABILITY_WINDOW, activated_at)
    orientations = session.execute(
        select(ChatMessage.grief_orientation)
        .where(
            ChatMessage.twin_id == twin.id,
            ChatMessage.role == "user",
            ChatMessage.created_at >= window_start,
            ChatMessage.grief_orientation.in_(("LO", "RO")),
        )
        .order_by(ChatMessage.created_at.asc(), ChatMessage.id.asc())
    ).scalars().all()

    lo_weight = (
        orientations.count("LO") / len(orientations)
        if len(orientations) >= 3
        else 0.5
    )
    transitions = sum(
        previous != current
        for previous, current in zip(orientations, orientations[1:])
    )
    oscillation = transitions / (len(orientations) - 1) if len(orientations) > 1 else 0.0
    current_availability = (
        scheduled_availability
        * (1.0 - ALPHA * lo_weight)
        * (1.0 - BETA * oscillation)
    )
    effective_availability = max(0.0, min(1.0, current_availability))
    twin.schedule_position = schedule_position
    twin.availability_effective = effective_availability
    return effective_availability


def _state_for_availability(availability: float, previous_state: str | None) -> str:
    if previous_state == "LOCKED":
        return "LOCKED"
    if previous_state == "FAREWELL":
        return "FAREWELL"
    if availability < FAREWELL_AVAILABILITY_THRESHOLD:
        return "FAREWELL"
    if previous_state == "FADING":
        return (
            "ACTIVE"
            if availability > ACTIVE_RECOVERY_THRESHOLD
            else "FADING"
        )
    if availability <= ACTIVE_AVAILABILITY_THRESHOLD:
        return "FADING"
    return "ACTIVE"


def compute_state(twin_id: int) -> str:
    """Recalculate availability and state, respecting farewell and lifetime locks."""
    with SessionLocal() as s:
        twin = s.execute(
            select(TwinProfile)
            .where(TwinProfile.id == twin_id)
            .with_for_update()
        ).scalar_one_or_none()
        if not twin:
            return "UNKNOWN"
        if twin.current_state == "LOCKED":
            twin.availability_effective = 0.0
            s.commit()
            return "LOCKED"
        if twin.current_state == "SETUP":
            return twin.current_state
        if twin.current_state not in {"ACTIVE", "FADING", "FAREWELL"}:
            raise ValueError(f"Unsupported fading state: {twin.current_state!r}")

        now = datetime.now(timezone.utc)

        activated_at = twin.activated_at
        if not activated_at:
            return "SETUP"
        active_duration = now - activated_at
        if twin.fading_policy_json:
            _, config, metrics = _formula_inputs(s, twin, now)
            elapsed = max(twin.schedule_position or 0.0, active_duration.total_seconds() / 86400, 0.0)
            elapsed = min(elapsed, config.maximum_days)
            available = formula_availability(elapsed, metrics.w, metrics.osc, config)
            previous = twin.current_state
            if elapsed < config.fade_start_days and previous == "ACTIVE" and available > 0:
                state = "ACTIVE"
            else:
                state = phase_for(available, elapsed, previous, config)
            twin.schedule_position = elapsed
            twin.availability_effective = 0.0 if state == "LOCKED" else available
            twin.current_state = state
            s.commit()
            return state
        availability = _update_effective_availability(
            s,
            twin,
            now,
            activated_at,
            active_duration,
        )

        if active_duration >= TEST_LOCK_AFTER:
            state = "LOCKED"
            twin.availability_effective = 0.0
        else:
            state = _state_for_availability(availability, twin.current_state)
        twin.current_state = state
        s.commit()
        return state
