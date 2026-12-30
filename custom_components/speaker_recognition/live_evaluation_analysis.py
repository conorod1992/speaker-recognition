"""Analysis helpers for explicitly labelled live engine A/B trials."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from math import isclose
from statistics import median
from typing import Any

FALSE_IDENTIFICATION_WEIGHT = 5
FALSE_UNKNOWN_WEIGHT = 1
_SIMILARITIES = tuple(step / 100 for step in range(101))
_MARGINS = tuple(step / 100 for step in range(51))
_PREFIX_KEYS = ("1.0", "1.5", "2.0")


@dataclass(frozen=True)
class EvaluationScope:
    """The two engines and the exact enrolled roster at one profile revision."""

    engine_id: str
    shadow_engine_id: str
    profile_signature: str
    users: frozenset[str]


@dataclass(frozen=True)
class _Trial:
    actual_user_id: str | None
    scores: dict[str, float]
    backend_seconds: float
    call_seconds: float
    effective_added_seconds: float
    effective_is_upper_bound: bool


def _number(value: Any) -> float | None:
    return float(value) if type(value) in (int, float) and 0 <= value < 86400 else None


def _trial_from_engine(
    record: dict[str, Any], engine: Any, signature: str
) -> tuple[str, _Trial] | None:
    if not isinstance(engine, dict) or engine.get("profile_signature") != signature:
        return None
    engine_id = engine.get("engine_id")
    scores = engine.get("all_scores")
    if not isinstance(engine_id, str) or not engine_id or not isinstance(scores, dict):
        return None
    if not scores or not all(
        isinstance(user, str) and user and type(score) in (float, int) and -1 <= score <= 1
        for user, score in scores.items()
    ):
        return None
    candidate, similarity = engine.get("candidate_user_id"), engine.get("similarity")
    if (not isinstance(candidate, str) or scores.get(candidate) != max(scores.values())
            or type(similarity) not in (float, int) or not -1 <= similarity <= 1
            or not isclose(scores[candidate], similarity, abs_tol=1e-6)):
        return None
    if "actual_user_id" not in record:
        return None
    actual = record["actual_user_id"]
    if actual is not None and (not isinstance(actual, str) or actual not in scores):
        return None
    backend = _number(engine.get("backend_processing_seconds"))
    call = _number(engine.get("call_seconds"))
    delay = _number(engine.get("effective_added_latency_seconds"))
    if backend is None or call is None or delay is None:
        return None
    return engine_id, _Trial(
        actual_user_id=actual,
        scores=scores,
        backend_seconds=backend,
        call_seconds=call,
        effective_added_seconds=delay,
        effective_is_upper_bound=bool(engine.get("effective_added_latency_upper_bound")),
    )


def _pair(record: dict) -> tuple[EvaluationScope, _Trial, _Trial] | None:
    first, second = record.get("authoritative"), record.get("shadow")
    signature = first.get("profile_signature") if isinstance(first, dict) else None
    if not isinstance(signature, str) or not signature:
        return None
    active = _trial_from_engine(record, first, signature)
    shadow = _trial_from_engine(record, second, signature)
    if (not active or not shadow or active[0] == shadow[0]
            or active[1].scores.keys() != shadow[1].scores.keys()):
        return None
    scope = EvaluationScope(active[0], shadow[0], signature, frozenset(active[1].scores))
    return scope, active[1], shadow[1]


def matches_scope(record: dict, scope: EvaluationScope) -> bool:
    """Check an unlabelled pending pair before allowing the admin to save it."""
    pair = _pair({**record, "actual_user_id": None})
    return pair is not None and pair[0] == scope


def _decision(
    scores: dict[str, float], similarity_threshold: float, margin_threshold: float
) -> str | None:
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    if not ranked:
        return None
    candidate, similarity = ranked[0]
    margin = similarity - ranked[1][1] if len(ranked) > 1 else None
    if similarity < similarity_threshold:
        return None
    if margin is not None and (margin <= 0 or margin < margin_threshold):
        return None
    return candidate


def _evaluate(
    engine_id: str,
    trials: list[_Trial],
    similarity_threshold: float,
    margin_threshold: float,
) -> dict[str, Any]:
    correct_identity = 0
    correct_rejection = 0
    false_unknowns = 0
    wrong_speaker = 0
    false_accepts = 0

    for trial in trials:
        predicted = _decision(trial.scores, similarity_threshold, margin_threshold)
        if trial.actual_user_id is None:
            if predicted is None:
                correct_rejection += 1
            else:
                false_accepts += 1
        elif predicted == trial.actual_user_id:
            correct_identity += 1
        elif predicted is None:
            false_unknowns += 1
        else:
            wrong_speaker += 1

    false_identifications = wrong_speaker + false_accepts
    score = (
        FALSE_IDENTIFICATION_WEIGHT * false_identifications
        + FALSE_UNKNOWN_WEIGHT * false_unknowns
    )
    known_trials = sum(x.actual_user_id is not None for x in trials)
    unknown_trials = len(trials) - known_trials
    return {
        "engine_id": engine_id,
        "trials": len(trials),
        "known_trials": known_trials,
        "unknown_trials": unknown_trials,
        "correct_identity": correct_identity,
        "correct_rejection": correct_rejection,
        "correct": correct_identity + correct_rejection,
        "false_unknowns": false_unknowns,
        "wrong_speaker": wrong_speaker,
        "false_accepts": false_accepts,
        "false_identifications": false_identifications,
        "score": score,
        "similarity_threshold": round(similarity_threshold, 2),
        "margin_threshold": round(margin_threshold, 2),
        "median_backend_seconds": median(x.backend_seconds for x in trials),
        "median_call_seconds": median(x.call_seconds for x in trials),
        "median_effective_added_latency_seconds": median(x.effective_added_seconds for x in trials),
        "effective_latency_contains_upper_bounds": any(
            x.effective_is_upper_bound for x in trials
        ),
    }


def _best(engine_id: str, trials: list[_Trial], *, measured: bool = False) -> dict[str, Any]:
    """Scan the same grid, sorting scores once and calculating medians only once."""
    margin_relevant = any(len(trial.scores) > 1 for trial in trials)
    margins = _MARGINS if margin_relevant else (0.0,)
    # Begin with every trial rejected. At a fixed similarity cutoff, lowering
    # the margin accepts each candidate once, changing the loss and hit count.
    baseline_correct = sum(trial.actual_user_id is None for trial in trials)
    baseline_loss = FALSE_UNKNOWN_WEIGHT * (len(trials) - baseline_correct)
    changes = []
    for trial in trials:
        ranked = sorted(trial.scores.items(), key=lambda item: item[1], reverse=True)
        candidate, similarity = ranked[0]
        gap = similarity - ranked[1][1] if len(ranked) > 1 else 2.0
        if gap <= 0 or similarity < 0:
            continue
        resident = trial.actual_user_id is not None
        hit = candidate == trial.actual_user_id
        delta_loss = (0 if hit else FALSE_IDENTIFICATION_WEIGHT) - (FALSE_UNKNOWN_WEIGHT if resident else 0)
        changes.append((similarity, bisect_right(margins, gap) - 1, delta_loss, int(hit) - int(not resident)))

    optimum = None
    for similarity in _SIMILARITIES:
        costs = [0] * len(margins)
        hits = [0] * len(margins)
        for score, index, cost, delta in changes:
            if score >= similarity:
                costs[index] += cost
                hits[index] += delta
        loss, correct = baseline_loss, baseline_correct
        for index in reversed(range(len(margins))):
            loss += costs[index]
            correct += hits[index]
            candidate_key = (loss, -correct, -similarity, -margins[index])
            if optimum is None or candidate_key < optimum:
                optimum = candidate_key
    assert optimum is not None
    best = _evaluate(engine_id, trials, -optimum[2], -optimum[3])
    best["margin_relevant"] = margin_relevant
    best["latency_kind"] = "measured" if measured else "projected"
    return best


def analyze_live_evaluation(
    records: list[dict[str, Any]], scope: EvaluationScope | None = None,
) -> dict[str, Any]:
    """Compare the active profile set, or the latest comparable set in an offline snapshot."""
    pairs: list[tuple[dict, _Trial, _Trial]] = []
    seen: set[str] = set()
    for record in reversed(records):
        key = record.get("trial_id")
        if not isinstance(key, str) or not key or key in seen:
            continue
        pair = _pair(record)
        if not pair:
            continue
        if scope is None:
            scope = pair[0]
        if pair[0] == scope:
            pairs.append((record, pair[1], pair[2]))
            seen.add(key)

    result: dict[str, Any] = {
        "trial_count": len(pairs),
        "saved_trial_count": len(records),
        "excluded_trial_count": len(records) - len(pairs),
        "in_sample": True,
        "false_identification_weight": FALSE_IDENTIFICATION_WEIGHT,
        "false_unknown_weight": FALSE_UNKNOWN_WEIGHT,
        "authoritative": None,
        "shadow": None,
        "shadow_prefixes": dict.fromkeys(_PREFIX_KEYS),
    }
    if not pairs or scope is None:
        return result

    comparisons: dict[tuple[int, ...], tuple[dict, dict]] = {}

    def compare(indices: tuple[int, ...]) -> tuple[dict, dict]:
        if indices not in comparisons:
            comparisons[indices] = (
                _best(scope.engine_id, [pairs[i][1] for i in indices], measured=True),
                _best(scope.shadow_engine_id, [pairs[i][2] for i in indices]),
            )
        return comparisons[indices]

    active, full = compare(tuple(range(len(pairs))))
    result.update(authoritative=active, shadow=full,
                  known_trials=active["known_trials"], unknown_trials=active["unknown_trials"])
    for key in _PREFIX_KEYS:
        subset: dict[int, _Trial] = {}
        for index, (record, _, _) in enumerate(pairs):
            prefixes = record.get("shadow_prefixes")
            if not isinstance(prefixes, dict) or (_number(record.get("audio_seconds")) or 0) < float(key):
                continue
            prefix = _trial_from_engine(record, prefixes.get(key), scope.profile_signature)
            if prefix and prefix[0] == scope.shadow_engine_id and prefix[1].scores.keys() == scope.users:
                subset[index] = prefix[1]
        if subset:
            baseline, reference = compare(tuple(subset))
            result["shadow_prefixes"][key] = {
                **_best(scope.shadow_engine_id, list(subset.values())),
                "prefix_seconds": float(key), "projected_early_start": True,
                "paired_authoritative": baseline, "paired_full": reference,
            }
    return result
