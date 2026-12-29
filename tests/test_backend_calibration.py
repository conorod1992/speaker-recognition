"""Joint calibration uses explicit labels and persisted raw evidence only."""

from pathlib import Path
import runpy

MODULE = runpy.run_path(str(Path(__file__).parents[1] / "custom_components/speaker_recognition/calibration.py"))
analyze = MODULE["analyze_backend_thresholds"]
DEFAULT = {"min_similarity": 0.55, "min_margin": 0.05}


def days(earlier, later):
    return [
        dict(row, created_at=f"2026-11-{day:02d}T12:00:00+00:00")
        for day, rows in [(1, earlier), (2, later)]
        for row in rows
    ]


def record(similarity=0.8, margin=0.1, *, actual="alice", candidate="alice", accepted=True):
    return dict(similarity=similarity, margin=margin, candidate_user_id=candidate,
                actual_user_id=actual, feedback="wrong_speaker" if actual != candidate else "missed_speaker",
                accepted=accepted, user_id=candidate if accepted else None)


def test_insufficient_and_invalid_evidence():
    assert not analyze([record()] * 14, DEFAULT)["ready"]
    invalid = [dict(record(), similarity=float("nan")), dict(record(), margin=float("inf")),
               {"feedback": "correct", "confidence": 0.9}, dict(record(), candidate_user_id="")]
    assert not analyze([record()] * 14 + invalid, DEFAULT)["ready"]
    assert analyze(invalid, DEFAULT)["recommended_policy"] is None


def test_contradictory_historical_label_is_excluded():
    contradiction = dict(record(), feedback="wrong_speaker")
    result = analyze([record()] * 14 + [contradiction], DEFAULT)
    assert result["labelled_count"] == 14
    assert not result["ready"]


def test_similarity_sensitive_misses_recovered():
    miss = record(0.51, accepted=False)
    guest = record(0.3, actual=None, accepted=False)
    result = analyze(days([miss] * 9, [miss] * 6 + [guest] * 3), DEFAULT)
    assert result["current_metrics"]["false_unknowns"] == 15
    assert result["recommended_policy"]["min_similarity"] == 0.51
    assert result["recommended_metrics"]["correct_identity"] == 6
    assert result["validation_current_metrics"]["false_unknowns"] == 6


def test_margin_sensitive_misses_recovered():
    miss = record(margin=0.02, accepted=False)
    guest = record(0.3, actual=None, accepted=False)
    result = analyze(days([miss] * 9, [miss] * 6 + [guest] * 3), DEFAULT)
    assert result["recommended_policy"] == {"min_similarity": 0.55, "min_margin": 0.02}
    assert result["recommended_metrics"]["correct_identity"] == 6


def test_single_enrolled_speaker_can_diagnose_misses_without_a_guest():
    miss = record(0.44, margin=None, accepted=False)
    result = analyze(days([miss] * 9, [miss] * 6), DEFAULT)
    assert result["current_metrics"]["false_unknowns"] == 15
    assert result["potential_recoveries"] == 15
    assert result["evidence"]["unenrolled_count"] == 0
    assert result["recommended_policy"] is None


def test_guests_from_tuning_day_cannot_validate_a_change():
    miss = record(0.51, margin=None, accepted=False)
    guest = record(0.3, margin=None, actual=None, accepted=False)
    result = analyze(days([miss] * 9 + [guest] * 3, [miss] * 6), DEFAULT)
    assert result["evidence"]["unenrolled_count"] == 3
    assert result["evidence"]["validation_unenrolled"] == 0
    assert result["recommended_policy"] is None


def test_guest_false_accept_blocks_backend_change_despite_recoveries():
    miss = record(0.51, margin=None, accepted=False)
    guest = record(0.52, margin=None, actual=None, accepted=False)
    result = analyze(days([miss] * 9, [miss] * 8 + [guest] * 3), DEFAULT)
    assert result["evidence"]["status"] == "validation_failed"
    assert result["recommended_policy"] is None


def test_false_accepts_outweigh_misses():
    rows = [record()] * 10 + [record(actual="bob")] * 5
    result = analyze(days(rows, rows + [record(0.3, actual=None, accepted=False)] * 3), DEFAULT)
    assert result["recommended_metrics"]["wrong_speaker"] == 0
    assert result["recommended_metrics"]["false_unknowns"] == 15
    assert result["recommended_metrics"]["score"] < result["current_metrics"]["score"]


def test_unknown_examples_and_margin_discrimination():
    rows = [record(margin=0.3)] * 10 + [record(margin=0.06, actual=None)] * 5
    result = analyze(days(rows, rows), DEFAULT)
    assert result["recommended_policy"] == {"min_similarity": 0.55, "min_margin": 0.07}
    assert result["recommended_metrics"]["correct_rejection"] == 5
    assert result["recommended_metrics"]["correct_identity"] == 10


def test_legacy_correct_feedback_and_single_profile():
    known = dict(record(margin=None), feedback="correct", identity_eligible=True, user_id="alice", actual_user_id=None)
    unknown = dict(record(0.4, margin=None), feedback="correct", identity_eligible=False, user_id=None)
    result = analyze(days([known] * 10, [known] * 3 + [unknown] * 5), DEFAULT)
    assert result["recommended_policy"] == DEFAULT
    assert result["current_metrics"]["correct_identity"] == 13
    assert result["current_metrics"]["correct_rejection"] == 5


def test_deterministic_and_off_grid_policy_preserved():
    policy = {"min_similarity": 0.553, "min_margin": 0.05}
    examples = [record(0.551, actual=None, margin=None)] * 5 + [record(0.8, margin=0.06, actual=None)] * 5 + [record()] * 5
    rows = days(examples, examples)
    result = analyze(rows, policy)
    assert result == analyze(list(reversed(rows)), policy)
    recommended = result["recommended_policy"]
    # Re-evaluation at the actual recommendation must agree with advertised metrics.
    checked = analyze(rows, recommended)
    assert checked["validation_current_metrics"] == result["recommended_metrics"]
    guest = record(0.3, actual=None, accepted=False)
    assert analyze(days([record()] * 9, [record()] * 3 + [guest] * 3), policy)["recommended_policy"] == policy


def test_finer_policy_rescues_residents_but_only_where_the_proxy_allows_it():
    resident = dict(record(.54, margin=None, accepted=False), identity_applied=False)
    guest = dict(record(.51, margin=None, actual=None, accepted=False), identity_applied=False)
    rows = [dict(row, conversation_entry_id=proxy) for proxy in ("strict", "open")
            for row in [resident] * 3 + [guest] * 2]
    rows.append(dict(resident, identity_applied=None, conversation_entry_id="open"))
    result = analyze(days(rows, rows), DEFAULT, proxy_thresholds={"strict": .75, "open": 0})
    assert result["recommended_policy"] == {"min_similarity": .54, "min_margin": .05}
    assert result["recommended_metrics"]["correct_identity"] == 7
    assert result["recommended_metrics"]["false_accepts"] == 0
    strict, low = result["proxy_impact"]
    assert strict["current"] == strict["proposed"]
    assert low["trials"] == 5
    assert low["proposed"]["correct_identity"] == 3
    assert low["current"]["correct_identity"] == 0


def test_missing_resident_cannot_provide_positive_evidence_for_thresholds():
    absent = dict(record(.8, margin=None, actual="bob"), all_scores={"alice": .8})
    result = analyze(days([absent] * 9, [absent] * 6), DEFAULT)
    assert result["labelled_count"] == 0
    assert result["recommended_policy"] is None


def test_apparent_backend_gain_cannot_trade_away_correct_assist_identities():
    # Backend gains five residents and excludes three guests, but the
    # proxy already rejected the guests and would lose both correct matches.
    rows = [record(.50, .11, accepted=False)] * 5 + [record(.60, .07, actual=None)] * 3
    rows += [record(.75, .06)] * 2
    examples = days(rows, rows)
    assert analyze(examples, DEFAULT)["recommended_policy"] == {"min_similarity": .5, "min_margin": .08}
    for row in examples:
        row.update(conversation_entry_id="strict", identity_applied=row["similarity"] >= .7)
    result = analyze(examples, DEFAULT, proxy_thresholds={"strict": .7})
    assert result["evidence"]["status"] == "validation_failed"
    assert result["recommended_policy"] is None


def test_policy_sweep_matches_exhaustive_joint_search_with_ties_and_off_grid_values():
    import random
    rng = random.Random(351)
    raw = MODULE["_raw_trial"]
    trials = [
        raw(record(rng.choice([.0, .319, .55, .893, 1, -.1]),
                   margin=rng.choice([.0, None, .046, .1, .9, 1.2]),
                   actual=rng.choice(["alice", "bob", None])))
        for _ in range(32)
    ]
    current = (.553, .046)
    def rank(pair):
        s, m = pair
        metric = MODULE["_evaluate_engine"]("test", trials, s, m)
        return (metric.score, metric.false_identifications, abs(s-.553) + abs(m-.046), -s, -m)
    grid = {n / 100 for n in range(101)}
    full = min(((s, m) for s in grid | {.553} for m in grid | {.046}), key=rank)
    assert MODULE["_tune_policy"](trials, *current) == full
