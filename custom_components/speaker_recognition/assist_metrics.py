"""Observed Assist outcomes for labelled examples, separate from policy simulation."""

from __future__ import annotations

from collections import Counter, defaultdict
from math import ceil, isfinite, sqrt
from statistics import median

from .calibration import _actual_user_for_engine_trial, _has_ground_truth, contradictory_feedback
from .correlation import RECOGNITION_REASONS


def rate(events: int, total: int) -> dict:
    """Counts plus the 95% Wilson score interval. Keep empty groups explicit."""
    result = {"events": events, "total": total, "lower": None, "upper": None}
    if not total:
        return result
    z = 1.959963984540054
    fraction = events / total
    scale = 1 + z**2 / total
    center = (fraction + z**2 / (2 * total)) / scale
    radius = z * sqrt((fraction * (1 - fraction) + z**2 / (4 * total)) / total) / scale
    result.update(lower=max(0.0, center - radius), upper=min(1.0, center + radius))
    return result


def _latency(source: str, values: list[float]) -> dict:
    values.sort()
    return {
        "source": source, "count": len(values),
        "p50_ms": round(1000 * median(values), 1),
        "p95_ms": round(1000 * values[ceil(0.95 * len(values)) - 1], 1),
    }


def _outcomes(counts: Counter) -> dict:
    return {
        "guest_accepts": rate(counts["guest_accepts"], counts["guests"]),
        "wrong_residents": rate(counts["wrong_residents"], counts["residents"]),
        "resident_misses": rate(counts["resident_misses"], counts["residents"]),
    }


def _labelled(row: dict) -> bool:
    return bool(
        row.get("recognition_status", "evaluated") == "evaluated"
        and row.get("candidate_user_id")
        and row.get("feedback") in ("correct", "wrong_speaker", "missed_speaker")
        and _has_ground_truth(row) and not contradictory_feedback(row)
    )


def _count(row: dict, actual: str | None, recognition: Counter, applied: Counter) -> None:
    for group, field in ((recognition, "accepted"), (applied, "identity_applied")):
        # A signed-in context or no Conversation callback has no application outcome.
        if type(row.get(field)) is not bool:
            continue
        decision = row.get("user_id") if row[field] else None
        if actual is None:
            group["guests"] += 1
            group["guest_accepts"] += int(bool(decision))
        else:
            group["residents"] += 1
            if not decision:
                group["resident_misses"] += 1
            elif actual != decision:
                group["wrong_residents"] += 1
            else:
                group["correct"] += 1


def summarize_speakers(records: list[dict], active_users: set[str]) -> dict:
    """Admin-only breakdown by known actual speaker on a comparable profile set."""
    groups: dict[str, tuple[Counter, Counter]] = {}
    for row in records:
        if not _labelled(row):
            continue
        actual = _actual_user_for_engine_trial(row)
        if actual is None or actual not in active_users:
            continue
        _count(row, actual, *groups.setdefault(actual, (Counter(), Counter())))

    def resident_rates(counts: Counter) -> dict:
        return {key: rate(counts[key], counts["residents"])
                for key in ("correct", "wrong_residents", "resident_misses")}

    return {
        user: {"recognition": resident_rates(recognized), "application": resident_rates(applied)}
        for user, (recognized, applied) in groups.items()
    }


def _wait_hints(records):
    """Estimate a trial budget per proxy, excluding unavailable and silent turns."""
    samples = defaultdict(list)
    timeouts = Counter()
    for row in records:
        source = row.get("stt_entity_id")
        if not isinstance(source, str) or not source:
            continue
        status = row.get("recognition_status")
        if status == "timeout":
            timeouts[source] += 1
        elif status == "evaluated":
            delay = row.get("added_latency_seconds")
            if type(delay) in (float, int) and 0 <= delay < 86400 and isfinite(delay):
                samples[source].append(delay)
    hints = []
    for source, values in sorted(samples.items()):
        if len(values) < 20:
            continue
        p95 = _latency(source, values)["p95_ms"]
        # Timeouts are censored observations. Avoid recommending a smaller
        # budget from only the successful turns when any were cut short.
        hints.append({
            "source": source, "count": len(values), "timeouts": timeouts[source],
            "trial_ms": None if timeouts[source] else min(2000, 50 * (ceil(p95 / 50) + 1)),
        })
    return hints


def summarize_assist(records: list[dict]) -> dict:
    """Measure retained real turns, including unavailable results in coverage."""
    statuses: Counter = Counter()
    reasons: Counter = Counter()
    recognition: Counter = Counter()
    applied: Counter = Counter()
    latencies: dict[str, list[float]] = defaultdict(list)
    paired = 0
    for row in records:
        status = row.get("recognition_status", "evaluated")
        statuses[status if isinstance(status, str) else "unavailable"] += 1
        reason = row.get("recognition_reason")
        if isinstance(reason, str) and reason in RECOGNITION_REASONS:
            reasons[reason] += 1
        elif status == "timeout":
            reasons["post_stt_deadline"] += 1
        elif status == "insufficient_speech":
            reasons["insufficient_speech"] += 1
        delay = row.get("added_latency_seconds")
        if type(delay) in (float, int) and 0 <= delay < 86400 and isfinite(delay):
            source = row.get("satellite_id") or row.get("stt_entity_id")
            latencies[source if isinstance(source, str) else "Other Assist"].append(delay)
        if status != "evaluated" or not row.get("candidate_user_id"):
            continue
        scores, shadow = row.get("all_scores"), row.get("shadow_all_scores")
        if (isinstance(scores, dict) and scores and isinstance(shadow, dict)
                and scores.keys() == shadow.keys() and row.get("shadow_engine_id")):
            paired += 1
        if _labelled(row):
            _count(row, _actual_user_for_engine_trial(row), recognition, applied)
    count = len(records)
    return {
        "turns": count,
        "reasons": dict(reasons),
        "wait_hints": _wait_hints(records),
        "timeouts": rate(statuses["timeout"], count),
        "insufficient_speech": rate(statuses["insufficient_speech"], count),
        "unavailable": rate(statuses["unavailable"], count),
        "shadow_coverage": rate(paired, count),
        "recognition": _outcomes(recognition),
        "application": _outcomes(applied),
        "latency": [_latency(source, values) for source, values in sorted(latencies.items())],
    }
