"""Analyze labelled recognition history and recommend conservative settings."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from math import ceil, isfinite
from statistics import median
from typing import Any, Iterable

MIN_LABELLED_DECISIONS = 15
MIN_VALIDATION_PER_CLASS = 3
FALSE_ACCEPT_WEIGHT = 5
MISSED_SPEAKER_WEIGHT = 1
_THRESHOLD_STEP = 0.01
_ENGINE_MARGIN_MAX = 0.50


@dataclass(frozen=True)
class ThresholdMetrics:
    """Simulated outcomes for one Home Assistant confidence threshold."""

    threshold: float
    correct_identity: int
    correct_rejection: int
    false_accepts: int
    guest_false_accepts: int
    wrong_speaker: int
    missed_speakers: int
    score: int


@dataclass(frozen=True)
class _EngineTrial:
    """One paired labelled raw-score trial for engine comparison."""

    actual_user_id: str | None
    candidate_user_id: str
    similarity: float
    margin: float | None
    latency_seconds: float | None


@dataclass(frozen=True)
class EngineMetrics:
    """Open-set outcomes at one engine-specific operating point."""

    engine_id: str
    similarity_threshold: float
    margin_threshold: float
    trials: int
    correct_identity: int
    correct_rejection: int
    false_unknowns: int
    wrong_speaker: int
    false_accepts: int
    score: int
    median_latency_seconds: float | None

    @property
    def correct(self) -> int:
        return self.correct_identity + self.correct_rejection

    @property
    def false_identifications(self) -> int:
        return self.wrong_speaker + self.false_accepts


def _would_apply_identity(record: dict[str, Any], threshold: float) -> bool:
    """Return whether HA would apply the backend candidate at this threshold."""
    if "replayed_user" in record:
        return bool(record["replayed_user"] and record["similarity"] >= threshold)
    return bool(
        record.get("accepted")
        and record.get("user_id")
        and float(record.get("confidence", 0.0)) >= threshold
    )


def contradictory_feedback(record: dict[str, Any]) -> bool:
    """Return whether a wrong-person label names the identified speaker."""
    return (
        record.get("feedback") == "wrong_speaker"
        and bool(record.get("actual_user_id"))
        and record["actual_user_id"] == record.get("user_id")
    )


def _classify(record: dict[str, Any], threshold: float) -> tuple[str, int]:
    """Classify one labelled historical decision under a simulated threshold."""
    # Ground truth uses the original decision. Simulation uses the current
    # backend winner, even if the historical engine rejected that speaker.
    actual = _actual_user_for_engine_trial(record)
    candidate = record.get("replayed_user", record.get("user_id"))
    if not _would_apply_identity(record, threshold):
        if actual is None:
            return "correct_rejection", 0
        return "missed_speaker", MISSED_SPEAKER_WEIGHT
    if actual is None:
        return "false_accept", FALSE_ACCEPT_WEIGHT
    if candidate == actual:
        return "correct_identity", 0
    return "wrong_speaker", FALSE_ACCEPT_WEIGHT


def _accepts(similarity: float, margin: float | None, minimum: float, gap: float) -> bool:
    return similarity >= minimum and (margin is None or (margin > 0 and margin >= gap))


def _raw_trial(record: dict[str, Any]) -> _EngineTrial | None:
    """Only evaluated, labelled raw scores can be replayed under a new policy."""
    if (contradictory_feedback(record)
            or record.get("feedback") not in ("correct", "wrong_speaker", "missed_speaker")
            or record.get("recognition_status", "evaluated") != "evaluated"
            or not _has_ground_truth(record)):
        return None
    candidate = record.get("candidate_user_id")
    actual = _actual_user_for_engine_trial(record)
    scores = record.get("all_scores")
    if scores is not None and (
        not isinstance(scores, dict) or not isinstance(candidate, str)
        or candidate not in scores or (actual is not None and actual not in scores)
    ):
        # A resident missing from the scored roster could never have been
        # identified by changing either threshold.
        return None
    similarity = record.get("similarity")
    margin = record.get("margin")
    if (not isinstance(candidate, str) or not candidate
            or type(similarity) not in (int, float) or not -1 <= similarity <= 1
            or "margin" not in record
            or (margin is not None and (type(margin) not in (int, float) or not 0 <= margin <= 2))
            or (margin is None and isinstance(record.get("all_scores"), dict)
                and len(record["all_scores"]) > 1)):
        return None
    return _EngineTrial(
        actual_user_id=actual,
        candidate_user_id=candidate, similarity=float(similarity),
        margin=float(margin) if margin is not None else None, latency_seconds=None,
    )


def simulate_threshold(
    records: Iterable[dict[str, Any]], threshold: float
) -> ThresholdMetrics:
    """Simulate labelled decisions at one HA confidence threshold."""
    counts = {
        "correct_identity": 0,
        "correct_rejection": 0,
        "false_accept": 0,
        "wrong_speaker": 0,
        "missed_speaker": 0,
    }
    score = 0
    for record in records:
        if (contradictory_feedback(record) or not _has_ground_truth(record)
                or record.get("feedback") not in ("correct", "wrong_speaker", "missed_speaker")):
            continue
        outcome, penalty = _classify(record, threshold)
        counts[outcome] += 1
        score += penalty

    return ThresholdMetrics(
        threshold=threshold,
        correct_identity=counts["correct_identity"],
        correct_rejection=counts["correct_rejection"],
        false_accepts=counts["false_accept"] + counts["wrong_speaker"],
        guest_false_accepts=counts["false_accept"],
        wrong_speaker=counts["wrong_speaker"],
        missed_speakers=counts["missed_speaker"],
        score=score,
    )


def _calibration_evidence(records: list[dict[str, Any]]) -> tuple[list, list, dict]:
    """Hold out the newest third of capture days before looking at outcomes."""
    by_day: dict[date, list[dict[str, Any]]] = {}
    for record in records:
        try:
            captured = datetime.fromisoformat(record["created_at"])
        except (KeyError, ValueError, TypeError):
            continue
        day = captured.astimezone(timezone.utc).date() if captured.tzinfo else captured.date()
        by_day.setdefault(day, []).append(record)

    days = sorted(by_day)
    holdout_days = ceil(len(days) / 3) if len(days) > 1 else 0
    split = len(days) - holdout_days
    tuning = [record for day in days[:split] for record in by_day[day]]
    validation = [record for day in days[split:] for record in by_day[day]]
    tuning_known = sum(_actual_user_for_engine_trial(record) is not None for record in tuning)
    validation_known = sum(_actual_user_for_engine_trial(record) is not None for record in validation)
    validation_unenrolled = len(validation) - validation_known
    if len(tuning) + len(validation) < MIN_LABELLED_DECISIONS:
        status = "need_reviews"
    elif not validation or tuning_known < MIN_VALIDATION_PER_CLASS:
        status = "need_recording_days"
    elif validation_known < MIN_VALIDATION_PER_CLASS:
        status = "need_validation_resident_trials"
    else:
        status = "ready"
    return tuning, validation, {
        "status": status,
        "tuning_count": len(tuning),
        "validation_count": len(validation),
        "validation_known": validation_known,
        "validation_unenrolled": validation_unenrolled,
        "minimum_validation_per_class": MIN_VALIDATION_PER_CLASS,
        "unenrolled_count": sum(_actual_user_for_engine_trial(record) is None for record in records),
    }


def analyze_thresholds(
    records: Iterable[dict[str, Any]], current_threshold: float,
    backend_policy: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Return conservative HA-threshold guidance from explicitly labelled decisions."""
    labelled = []
    for record in records:
        # A signed-in turn is useful acoustic evidence, but changing an
        # identity threshold cannot replace its existing HA context.
        if "identity_applied" in record and type(record["identity_applied"]) is not bool:
            continue
        if backend_policy is not None:
            trial = _raw_trial(record)
            if trial is None:
                continue
            accepted = _accepts(
                trial.similarity, trial.margin,
                backend_policy["min_similarity"], backend_policy["min_margin"],
            )
            labelled.append({**record, "replayed_user": trial.candidate_user_id if accepted else None})
        elif (record.get("feedback") in ("correct", "wrong_speaker", "missed_speaker")
              and not contradictory_feedback(record)
              and isinstance(record.get("candidate_user_id"), str)
              and record["candidate_user_id"]
              and record.get("recognition_status", "evaluated") == "evaluated"
              and type(record.get("confidence")) in (int, float)
              and isfinite(record["confidence"]) and _has_ground_truth(record)):
            # Historical-only simulation for callers without a current policy.
            labelled.append(dict(record))

    backend_rejected_misses = sum(
        1
        for record in labelled
        if record.get("feedback") == "missed_speaker" and not record.get("replayed_user", record.get("accepted"))
    )
    actionable_misses = sum(
        1
        for record in labelled
        if record.get("feedback") == "missed_speaker"
        and record.get("replayed_user", record.get("accepted"))
        and record.get("replayed_user", record.get("user_id") or record.get("candidate_user_id"))
        == record.get("actual_user_id")
    )

    current = simulate_threshold(labelled, current_threshold)
    tuning, validation, evidence = _calibration_evidence(labelled)
    result: dict[str, Any] = {
        "labelled_count": len(labelled),
        "minimum_labelled": MIN_LABELLED_DECISIONS,
        "ready": False,
        "current_threshold": float(current_threshold),
        "backend_policy": backend_policy,
        "current_metrics": asdict(current),
        "backend_rejected_misses": backend_rejected_misses,
        "threshold_actionable_misses": actionable_misses,
        "false_accept_weight": FALSE_ACCEPT_WEIGHT,
        "missed_speaker_weight": MISSED_SPEAKER_WEIGHT,
        "recommended_threshold": None,
        "recommended_metrics": None,
        "validation_current_metrics": None,
        "evidence": evidence,
        "potential_recoveries": simulate_threshold(labelled, 0.0).correct_identity - current.correct_identity,
    }
    if evidence["status"] != "ready":
        return result

    simulations = [
        simulate_threshold(tuning, threshold)
        for threshold in sorted({step / 100 for step in range(101)} | {current_threshold})
    ]
    best = min(
        simulations,
        key=lambda item: (item.score, item.false_accepts, abs(item.threshold - current_threshold), -item.threshold),
    )
    if best.threshold < current_threshold and evidence["validation_unenrolled"] < MIN_VALIDATION_PER_CLASS:
        evidence["status"] = "need_validation_voices"
        return result
    baseline = simulate_threshold(validation, current_threshold)
    evaluated = simulate_threshold(validation, best.threshold)
    result["validation_current_metrics"] = asdict(baseline)
    if best.threshold != current_threshold and (
        evaluated.score >= baseline.score
        or evaluated.guest_false_accepts > baseline.guest_false_accepts
        or evaluated.wrong_speaker > baseline.wrong_speaker
    ):
        evidence["status"] = "validation_failed"
        return result
    result["ready"] = True
    result["recommended_threshold"] = best.threshold
    result["recommended_metrics"] = asdict(evaluated)
    return result


def _has_ground_truth(record: dict[str, Any]) -> bool:
    """Exclude older incomplete corrections from calibration evidence."""
    feedback = record.get("feedback")
    actual = record.get("actual_user_id")
    known = isinstance(actual, str) and bool(actual)
    # Older review cards described accepted STT-only turns as unknown.
    # Require explicit confirmation before counting them as residents or guests.
    if (feedback == "correct" and record.get("accepted") and record.get("user_id")
            and not record.get("identity_eligible")):
        return known and actual == record["user_id"]
    if feedback == "missed_speaker":
        return known
    if feedback == "wrong_speaker":
        return known or ("actual_user_id" in record and actual is None)
    return True


def _actual_user_for_engine_trial(record: dict[str, Any]) -> str | None:
    """Translate existing feedback semantics into open-set ground truth."""
    feedback = record.get("feedback")
    if feedback == "correct":
        if (record.get("identity_eligible") or (
            record.get("accepted") and record.get("actual_user_id") == record.get("user_id")
        )) and isinstance(record.get("user_id"), str):
            return str(record["user_id"])
        return None
    if feedback in ("wrong_speaker", "missed_speaker"):
        actual = record.get("actual_user_id")
        return actual if isinstance(actual, str) and actual else None
    raise ValueError("Decision is not labelled")


def comparable_engine_scores(record: dict[str, Any]) -> bool:
    """Check that the background model scored the same roster before counting it.

    A profile can be retrained after Assist returns but before shadow inference.
    Missing version evidence in older history cannot establish a valid pair.
    """
    signature = record.get("profile_signature")
    engine = record.get("engine_id", "resemblyzer")
    shadow = record.get("shadow_engine_id")
    if (record.get("recognition_status", "evaluated") != "evaluated"
            or not isinstance(signature, str) or not signature
            or record.get("shadow_profile_signature") != signature
            or not isinstance(engine, str) or not engine
            or not isinstance(shadow, str) or not shadow or shadow == engine):
        return False
    for prefix in ("", "shadow_"):
        scores = record.get(prefix + "all_scores")
        candidate = record.get(prefix + "candidate_user_id")
        if (not isinstance(scores, dict) or not isinstance(candidate, str)
                or candidate not in scores or not all(
                    isinstance(user, str) and user and type(value) in (float, int) and -1 <= value <= 1
                    for user, value in scores.items()
                ) or scores[candidate] != max(scores.values())):
            return False
    return record["all_scores"].keys() == record["shadow_all_scores"].keys()


def _trial_from_scores(
    record: dict[str, Any],
    *,
    scores_key: str,
    latency_key: str,
) -> _EngineTrial:
    normalized = record[scores_key]
    ranked = sorted(normalized.items(), key=lambda item: item[1], reverse=True)
    candidate, similarity = ranked[0]
    margin = similarity - ranked[1][1] if len(ranked) > 1 else None
    latency = record.get(latency_key)
    return _EngineTrial(
        actual_user_id=_actual_user_for_engine_trial(record),
        candidate_user_id=candidate,
        similarity=float(similarity),
        margin=float(margin) if margin is not None else None,
        latency_seconds=(float(latency) if type(latency) in (int, float) and 0 <= latency < 86400 else None),
    )


def _evaluate_engine(
    engine_id: str,
    trials: list[_EngineTrial],
    similarity_threshold: float,
    margin_threshold: float,
) -> EngineMetrics:
    correct_identity = 0
    correct_rejection = 0
    false_unknowns = 0
    wrong_speaker = 0
    false_accepts = 0
    latencies: list[float] = []

    for trial in trials:
        accepted = _accepts(trial.similarity, trial.margin, similarity_threshold, margin_threshold)
        predicted = trial.candidate_user_id if accepted else None
        if trial.latency_seconds is not None and trial.latency_seconds >= 0:
            latencies.append(trial.latency_seconds)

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

    score = FALSE_ACCEPT_WEIGHT * (wrong_speaker + false_accepts) + (
        MISSED_SPEAKER_WEIGHT * false_unknowns
    )
    return EngineMetrics(
        engine_id=engine_id,
        similarity_threshold=similarity_threshold,
        margin_threshold=margin_threshold,
        trials=len(trials),
        correct_identity=correct_identity,
        correct_rejection=correct_rejection,
        false_unknowns=false_unknowns,
        wrong_speaker=wrong_speaker,
        false_accepts=false_accepts,
        score=score,
        median_latency_seconds=median(latencies) if latencies else None,
    )


def _best_engine_operating_point(
    engine_id: str, trials: list[_EngineTrial]
) -> EngineMetrics:
    """Optimize similarity and margin independently for one engine's score scale."""
    best: EngineMetrics | None = None
    for similarity_step in range(0, 101):
        similarity_threshold = similarity_step * _THRESHOLD_STEP
        for margin_step in range(0, int(_ENGINE_MARGIN_MAX / _THRESHOLD_STEP) + 1):
            margin_threshold = margin_step * _THRESHOLD_STEP
            metrics = _evaluate_engine(
                engine_id,
                trials,
                similarity_threshold,
                margin_threshold,
            )
            if best is None or (
                metrics.score,
                -metrics.correct,
                -metrics.similarity_threshold,
                -metrics.margin_threshold,
            ) < (
                best.score,
                -best.correct,
                -best.similarity_threshold,
                -best.margin_threshold,
            ):
                best = metrics
    assert best is not None
    return best


def _paired_trials(records: Iterable[dict[str, Any]]) -> tuple[
    int, list[tuple[_EngineTrial, _EngineTrial, dict[str, Any]]]
]:
    """Keep the live panel and optional threshold search on the same evidence."""
    labelled = [
        dict(record)
        for record in records
        if record.get("feedback") in ("correct", "wrong_speaker", "missed_speaker")
        and not contradictory_feedback(record) and _has_ground_truth(record)
    ]
    paired: list[tuple[_EngineTrial, _EngineTrial, dict[str, Any]]] = []
    for record in labelled:
        # Keep unavailable and unpaired turns in coverage, never score
        # them as correct unknown-speaker decisions.
        if not comparable_engine_scores(record):
            continue
        actual = _actual_user_for_engine_trial(record)
        if actual is not None and actual not in record["all_scores"]:
            continue
        authoritative = _trial_from_scores(
            record,
            scores_key="all_scores",
            latency_key="backend_processing_seconds",
        )
        shadow = _trial_from_scores(
            record,
            scores_key="shadow_all_scores",
            latency_key="shadow_processing_seconds",
        )
        paired.append((authoritative, shadow, record))
    return len(labelled), paired


def compare_saved_policies(
    records: Iterable[dict[str, Any]],
    primary: tuple[float, float],
    campplus: tuple[float, float],
    users: frozenset[str],
) -> dict[str, Any]:
    """Replay two fixed policies without fitting either one to these labels."""
    _, pairs = _paired_trials(
        row for row in records
        if row.get("engine_id", "resemblyzer") == "resemblyzer"
        and row.get("shadow_engine_id") == "campplus"
        and isinstance(row.get("all_scores"), dict) and row["all_scores"].keys() == users
    )
    return {
        "residents": sum(active.actual_user_id is not None for active, _, _ in pairs),
        "guests": sum(active.actual_user_id is None for active, _, _ in pairs),
        "primary": asdict(_evaluate_engine("resemblyzer", [p[0] for p in pairs], *primary)),
        "shadow": asdict(_evaluate_engine("campplus", [p[1] for p in pairs], *campplus)),
    }


def analyze_engine_comparison(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Compare authoritative and shadow engines on identical labelled turns."""
    labelled_count, paired = _paired_trials(records)

    shadow_ids = {
        str(record.get("shadow_engine_id"))
        for _, _, record in paired
        if isinstance(record.get("shadow_engine_id"), str)
    }
    authoritative_ids = {
        str(record.get("engine_id", "resemblyzer"))
        for _, _, record in paired
        if isinstance(record.get("engine_id", "resemblyzer"), str)
    }
    result: dict[str, Any] = {
        "labelled_count": labelled_count,
        "paired_count": len(paired),
        "in_sample": True,
        "unpaired_count": labelled_count - len(paired),
        "minimum_labelled": MIN_LABELLED_DECISIONS,
        "ready": len(paired) >= MIN_LABELLED_DECISIONS,
        "coverage": (len(paired) / labelled_count if labelled_count else 0.0),
        "false_identification_weight": FALSE_ACCEPT_WEIGHT,
        "false_unknown_weight": MISSED_SPEAKER_WEIGHT,
        "authoritative": None,
        "shadow": None,
    }
    signatures = {
        (record["profile_signature"], frozenset(record["all_scores"]))
        for _, _, record in paired
    }
    if not paired or len(shadow_ids) != 1 or len(authoritative_ids) != 1 or len(signatures) != 1:
        result["ready"] = False
        return result

    authoritative_id = next(iter(authoritative_ids))
    shadow_id = next(iter(shadow_ids))
    authoritative_trials = [item[0] for item in paired]
    shadow_trials = [item[1] for item in paired]

    # Operating points are intentionally optimized independently. A cosine score
    # from Resemblyzer is not numerically interchangeable with one from ECAPA.
    result["authoritative"] = asdict(
        _best_engine_operating_point(authoritative_id, authoritative_trials)
    )
    result["shadow"] = asdict(_best_engine_operating_point(shadow_id, shadow_trials))
    return result


def _tune_policy(
    trials: list[_EngineTrial], similarity: float, margin: float
) -> tuple[float, float]:
    """Scan both 0.01 grids, including the exact saved settings, on earlier days.

    Start from rejecting everyone. Each qualifying trial removes one miss
    for a known speaker and/or adds a wrong identity. Bucket these changes by
    the highest margin they clear. A descending sum now scores all margins
    without replaying and allocating metrics for every pair of settings.
    """
    grid = {step / 100 for step in range(101)}
    margins = sorted(grid | {margin})
    known = sum(t.actual_user_id is not None for t in trials)
    remaining = sorted(trials, key=lambda t: t.similarity)
    residents = [0] * len(margins)
    errors = [0] * len(margins)
    best = None
    selected = (similarity, margin)
    for minimum in sorted(grid | {similarity}, reverse=True):
        while remaining and remaining[-1].similarity >= minimum:
            trial = remaining.pop()
            if trial.margin == 0:  # Ties never pass, even with no minimum lead.
                continue
            index = len(margins) - 1 if trial.margin is None else bisect_right(margins, trial.margin) - 1
            residents[index] += trial.actual_user_id is not None
            errors[index] += trial.actual_user_id != trial.candidate_user_id
        misses, wrong = known, 0
        for index in reversed(range(len(margins))):
            gap = margins[index]
            misses -= residents[index]
            wrong += errors[index]
            score = FALSE_ACCEPT_WEIGHT * wrong + MISSED_SPEAKER_WEIGHT * misses
            rank = (score, wrong, abs(minimum - similarity) + abs(gap - margin), -minimum, -gap)
            if best is None or rank < best:
                best = rank
                selected = (minimum, gap)
    return selected


def _proxy_impact(
    validation: list[dict[str, Any]], thresholds: dict[str, float],
    current: dict[str, float], proposed: dict[str, float],
) -> list[dict[str, Any]]:
    """Replay both gates on the same anonymous, held-out turns for each proxy."""
    impacts = []
    for entry_id, minimum in thresholds.items():
        trials = [
            row["trial"] for row in validation
            if row.get("conversation_entry_id") == entry_id
            and type(row.get("identity_applied")) is bool
        ]
        if not trials:
            continue
        impact: dict[str, Any] = {"entry_id": entry_id, "trials": len(trials)}
        for name, policy in (("current", current), ("proposed", proposed)):
            metrics = _evaluate_engine(
                "replay", trials, max(minimum, policy["min_similarity"]), policy["min_margin"]
            )
            impact[name] = {
                "correct_identity": metrics.correct_identity,
                "wrong_speaker": metrics.wrong_speaker,
                "false_accepts": metrics.false_accepts,
                "false_unknowns": metrics.false_unknowns,
                "score": metrics.score,
            }
        impacts.append(impact)
    return impacts


def analyze_backend_thresholds(
    records: Iterable[dict[str, Any]],
    current_policy: dict[str, float],
    *,
    engine_id: str = "resemblyzer",
    proxy_thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Tune a joint grid using existing explicit feedback and raw scores.

    Missing raw evidence is excluded rather than reconstructed from confidence or
    an accepted identity. A None margin retains the backend's single-profile rule.
    """
    labelled = [
        {**record, "trial": trial} for record in records
        if (trial := _raw_trial(record)) is not None
    ]
    trials = [record["trial"] for record in labelled]
    similarity = float(current_policy["min_similarity"])
    margin = float(current_policy["min_margin"])
    current = _evaluate_engine(engine_id, trials, similarity, margin)
    tuning, validation, evidence = _calibration_evidence(labelled)
    result: dict[str, Any] = {
        "ready": False,
        "labelled_count": len(trials),
        "minimum_labelled": MIN_LABELLED_DECISIONS,
        "current_policy": dict(current_policy),
        "current_metrics": asdict(current),
        "recommended_policy": None,
        "proxy_impact": [],
        "recommended_metrics": None,
        "validation_current_metrics": None,
        "evidence": evidence,
        "potential_recoveries": _evaluate_engine(engine_id, trials, 0.0, 0.0).correct_identity - current.correct_identity,
        "summary": "Thresholds are tuned on earlier recording days and checked on later days. A wrong identity costs five times a miss. Recommendations require your approval.",
    }
    if evidence["status"] != "ready":
        return result
    tuning_trials = [record["trial"] for record in tuning]
    validation_trials = [record["trial"] for record in validation]
    best_similarity, best_margin = _tune_policy(tuning_trials, similarity, margin)
    policy = {"min_similarity": best_similarity, "min_margin": best_margin}
    if (
        (best_similarity < similarity or best_margin < margin)
        and evidence["validation_unenrolled"] < MIN_VALIDATION_PER_CLASS
    ):
        evidence["status"] = "need_validation_voices"
        return result
    baseline = _evaluate_engine(engine_id, validation_trials, similarity, margin)
    evaluated = _evaluate_engine(engine_id, validation_trials, best_similarity, best_margin)
    result["validation_current_metrics"] = asdict(baseline)
    impacts = _proxy_impact(validation, proxy_thresholds or {}, current_policy, policy)
    if policy != current_policy and (
        evaluated.score >= baseline.score
        or evaluated.false_accepts > baseline.false_accepts
        or evaluated.wrong_speaker > baseline.wrong_speaker
        or any(
            item["proposed"][key] > item["current"][key]
            for item in impacts for key in ("wrong_speaker", "false_accepts", "score")
        )
    ):
        evidence["status"] = "validation_failed"
        return result
    result["ready"] = True
    result["recommended_policy"] = policy
    result["proxy_impact"] = impacts
    result["recommended_metrics"] = asdict(evaluated)
    return result
