"""Observed Assist outcomes for labelled examples, separate from policy simulation."""

from __future__ import annotations

from collections import Counter, defaultdict
from math import ceil, isfinite, sqrt
from statistics import median

from .calibration import _actual_user_for_engine_trial, _has_ground_truth, contradictory_feedback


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
    recognition: Counter = Counter()
    applied: Counter = Counter()
    latencies: dict[str, list[float]] = defaultdict(list)
    paired = 0
    for row in records:
        status = row.get("recognition_status", "evaluated")
        statuses[status if isinstance(status, str) else "unavailable"] += 1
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
        if (row.get("feedback") not in ("correct", "wrong_speaker", "missed_speaker")
                or not _has_ground_truth(row) or contradictory_feedback(row)):
            continue
        actual = _actual_user_for_engine_trial(row)
        for group, field in ((recognition, "accepted"), (applied, "identity_applied")):
            # Unknown or already authenticated contexts are outside the
            # denominator for anonymous identity application.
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
    count = len(records)
    return {
        "turns": count,
        "wait_hints": _wait_hints(records),
        "timeouts": rate(statuses["timeout"], count),
        "insufficient_speech": rate(statuses["insufficient_speech"], count),
        "unavailable": rate(statuses["unavailable"], count),
        "shadow_coverage": rate(paired, count),
        "recognition": _outcomes(recognition),
        "application": _outcomes(applied),
        "latency": [_latency(source, values) for source, values in sorted(latencies.items())],
    }
