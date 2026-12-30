"""Current-policy replay and async calibration under real Home Assistant."""
import asyncio
import threading
import pytest

from custom_components.speaker_recognition import calibration_runtime as runtime
from custom_components.speaker_recognition.telemetry import get_decision_history
from tests_real_ha.test_events_history_diagnostics import _setup_integration

from tests_real_ha import test_concurrency_failure_isolation as assist

pytestmark = pytest.mark.asyncio


async def test_recommendation_respects_changed_backend_policy(hass, hass_ws_client, hass_storage):
    """Old .05 margin gate rejected guests that now clear a .01 gate."""
    from unittest.mock import AsyncMock
    from custom_components.speaker_recognition.recognition import SpeakerRecognition

    main = assist._main_entry(hass)
    proxy = assist._conversation_entry(hass, threshold=0.80)
    recognizer = SpeakerRecognition(hass, [])
    recognizer._enrolled_users = {"alice", "bob"}
    recognizer._eligible_users = AsyncMock(return_value=recognizer.enrolled_users)
    recognizer._revisions = {"alice": "a1", "bob": "b1"}
    signature = recognizer.profile_signature(recognizer.enrolled_users)
    hass.config_entries.async_update_entry(main, options={
        "acceptance_thresholds": {"min_similarity": 0.55, "min_margin": 0.01}
    })
    records = [dict(
        decision_id=str(i), feedback="missed_speaker", actual_user_id="alice",
        created_at=f"2026-11-{1 if i < 9 else 2:02d}T12:00:00+00:00",
        candidate_user_id="alice", similarity=0.65, confidence=0.65, margin=0.12,
        user_id="alice", accepted=True, identity_eligible=False,
        profile_signature=signature, conversation_entry_id=proxy.entry_id,
        identity_applied=False, all_scores={"alice": .65, "bob": .53},
    ) for i in range(12)]
    records += [dict(
        decision_id=f"guest-{i}", feedback="correct", actual_user_id=None,
        created_at="2026-11-02T12:00:00+00:00",
        candidate_user_id="alice", similarity=0.72, confidence=0.72, margin=0.02,
        user_id=None, accepted=False, identity_eligible=False,
        profile_signature=signature, conversation_entry_id=proxy.entry_id,
        identity_applied=False, all_scores={"alice": .72, "bob": .70},
    ) for i in range(3)]
    key = "speaker_recognition.decision_history"
    hass_storage[key] = {"version": 1, "minor_version": 1, "key": key,
                         "data": {"records": records}}
    await _setup_integration(hass)
    main.runtime_data = recognizer
    client = await hass_ws_client(hass)
    await client.send_json_auto_id({"type": "speaker_recognition/calibration_analysis"})
    result = (await client.receive_json())["result"]
    assert result["backend"]["analysis"]["current_policy"]["min_margin"] == 0.01
    analysis = result["conversation_entries"][0]["analysis"]
    assert analysis["current_threshold"] == 0.80
    assert analysis["labelled_count"] == 15
    assert analysis["threshold_actionable_misses"] == 12
    threshold = analysis["recommended_threshold"]
    # All three guests clear today's backend. A threshold <= .72 admits them.
    assert threshold is None or threshold > 0.72, analysis["recommended_metrics"]


async def test_calibration_worker_coalesces_and_rechecks_current_policy(hass, monkeypatch):
    main = assist._main_entry(hass)
    await _setup_integration(hass)
    loop_thread = threading.get_ident()
    calls = []
    original = runtime._calculate

    def check_worker(inputs, records):
        calls.append(inputs)
        assert threading.get_ident() != loop_thread
        return original(inputs, records)

    monkeypatch.setattr(runtime, "_calculate", check_worker)
    results = await asyncio.gather(*(runtime.async_calibration(hass) for _ in range(6)))
    assert len(calls) == 1
    assert len({item["analysis_id"] for item in results}) == 1
    hass.config_entries.async_update_entry(main, options={
        "acceptance_thresholds": {"min_similarity": 0.62, "min_margin": 0.1},
    })
    with pytest.raises(runtime.CalibrationChanged):
        await runtime.async_calibration(hass, applying=True, analysis_id=results[0]["analysis_id"])
    assert len(calls) == 2 and calls[-1].similarity == 0.62


@pytest.mark.parametrize("backend", [True, False])
async def test_apply_refuses_to_save_if_label_changes_during_worker(
    hass, hass_ws_client, monkeypatch, backend
):
    main = assist._main_entry(hass)
    proxy = assist._conversation_entry(hass)
    await _setup_integration(hass)
    history = get_decision_history(hass)
    ident = history.record_event({"candidate_user_id": "alice", "similarity": 0.7, "margin": 0.2})
    history.add_feedback(ident, "missed_speaker", "alice")
    started, release = asyncio.Event(), threading.Event()
    original = runtime._calculate

    def blocked(inputs, records):
        hass.loop.call_soon_threadsafe(started.set)
        assert release.wait(5)
        assert records[0]["actual_user_id"] == "alice"
        return original(inputs, records)

    monkeypatch.setattr(runtime, "_calculate", blocked)
    client = await hass_ws_client(hass)
    target = main if backend else proxy
    command = "apply_recommended_backend_thresholds" if backend else "apply_recommended_threshold"
    await client.send_json_auto_id({"type": f"speaker_recognition/{command}", "entry_id": target.entry_id})
    try:
        await asyncio.wait_for(started.wait(), timeout=4)
        assert history.add_feedback(ident, "missed_speaker", "bob")
    finally:
        release.set()
    response = await client.receive_json()
    assert response["error"]["code"] == "evidence_changed"
    assert "acceptance_thresholds" not in main.options and "min_confidence" not in proxy.options


async def test_proxy_roster_and_engine_do_not_mix():
    inputs = runtime.CalibrationInputs(
        1, "main", "resemblyzer", "current", 0.55, 0.05,
        (("p1", "One", None, 0.8), ("p2", "Two", None, 0.7)),
    )
    row = dict(candidate_user_id="alice", user_id="alice", similarity=0.76, margin=0.1,
               feedback="missed_speaker", actual_user_id="alice",
               profile_signature="current", conversation_entry_id="p1", identity_applied=False)
    result = runtime._calculate(inputs, [
        row, dict(row, engine_id="another"), dict(row, profile_signature="old"),
        dict(row, conversation_entry_id="p2"), dict(row, conversation_entry_id=None),
    ])
    assert result["backend"]["analysis"]["labelled_count"] == 3
    for proxy in result["conversation_entries"]:
        assert proxy["analysis"]["labelled_count"] == 1
        assert proxy["analysis"]["excluded_count"] == 4


async def test_model_replay_excludes_old_profiles_mixed_models_and_unpaired_guests():
    from dataclasses import replace

    inputs = runtime.CalibrationInputs(
        1, "main", "resemblyzer", "current", .55, .05, (), frozenset({"alice"}),
        campplus_policy=(.45, .05),
    )
    guest = dict(candidate_user_id="alice", user_id="alice", accepted=True, similarity=.65,
                 identity_eligible=True, feedback="wrong_speaker", actual_user_id=None,
                 all_scores={"alice": .65}, shadow_all_scores={"alice": .39},
                 shadow_candidate_user_id="alice", shadow_engine_id="campplus",
                 profile_signature="current", shadow_profile_signature="current")
    resident = dict(guest, feedback="correct", shadow_all_scores={"alice": .51})
    rows = [guest, resident, dict(guest, shadow_engine_id="ecapa_tdnn"),
            dict(guest, profile_signature="old"), dict(guest, shadow_profile_signature="old"),
            dict(guest, feedback=None), dict(guest, shadow_all_scores={"bob": .79})]
    replay = runtime._calculate(inputs, rows)["comparison"]
    assert replay["residents"] == replay["guests"] == 1
    assert replay["primary"]["false_accepts"] == 1
    assert replay["shadow"]["false_accepts"] == 0
    assert replay["shadow"]["correct_identity"] == 1
    stricter = replace(inputs, campplus_policy=(.60, .05))
    assert runtime._calculate(stricter, rows)["comparison"]["shadow"]["correct_identity"] == 0
    assert runtime._calculate(replace(inputs, campplus_policy=None), rows)["comparison"] is None


async def test_missing_signatures_are_excluded_even_when_both_are_unknown():
    inputs = runtime.CalibrationInputs(1, "main", "resemblyzer", None, .55, .05, ())
    row = dict(candidate_user_id="alice", user_id="alice", similarity=.8, margin=None,
               feedback="missed_speaker", actual_user_id="alice", identity_applied=False)
    result = runtime._calculate(inputs, [row] * 16)
    assert result["backend"]["analysis"]["excluded_count"] == 16
    assert result["backend"]["analysis"]["labelled_count"] == 0


async def test_observed_results_include_every_turn_and_separate_applied_identities():
    from custom_components.speaker_recognition.assist_metrics import summarize_assist

    first = dict(satellite_id="kitchen", candidate_user_id="alice", user_id="alice",
                 accepted=True, identity_eligible=False, identity_applied=False,
                 feedback="wrong_speaker", actual_user_id=None, recognition_status="evaluated", added_latency_seconds=.01,
                 all_scores={"alice": .72}, shadow_all_scores={"alice": .80}, shadow_engine_id="test",
                 profile_signature="paired", shadow_profile_signature="paired", shadow_candidate_user_id="alice")
    resident = dict(first, feedback="missed_speaker", actual_user_id="alice",
                    added_latency_seconds=.03, shadow_all_scores=None)
    other = dict(resident, actual_user_id="bob", feedback="wrong_speaker",
                 identity_eligible=True, identity_applied=True, added_latency_seconds=.02)
    authenticated = dict(other, identity_applied=None, added_latency_seconds=.04)
    missing = [{"recognition_status": field, "added_latency_seconds": .2,
                "stt_entity_id": "stt.office"}
               for field in ("unavailable", "timeout", "insufficient_speech")]
    report = summarize_assist([first, resident, other, authenticated, *missing])
    assert report["turns"] == 7
    assert report["timeouts"]["events"] == report["insufficient_speech"]["events"] == 1
    assert report["unavailable"]["events"] == 1
    assert report["shadow_coverage"]["events"] == 1
    assert report["shadow_coverage"]["total"] == 7
    backend, applied = report["recognition"], report["application"]
    assert backend["guest_accepts"]["events"] == 1
    assert applied["guest_accepts"]["events"] == 0
    assert 0.79 < applied["guest_accepts"]["upper"] < .80
    assert applied["resident_misses"]["events"] == 1
    assert applied["wrong_residents"]["events"] == 1
    assert backend["wrong_residents"]["events"] == 2
    assert backend["wrong_residents"]["total"] == 3
    assert applied["wrong_residents"]["total"] == 2
    assert report["latency"] == [
        {"source": "kitchen", "count": 4, "p50_ms": 25, "p95_ms": 40},
        {"source": "stt.office", "count": 3, "p50_ms": 200, "p95_ms": 200},
    ]
    assert "alice" not in repr(report) and "bob" not in repr(report)


async def test_signed_in_and_unknown_contexts_do_not_prove_an_identity_change():
    inputs = runtime.CalibrationInputs(
        1, "main", "resemblyzer", "current", .55, .05,
        (("p1", "One", None, .8),),
    )
    rows = [
        dict(candidate_user_id="alice", user_id="alice", similarity=.73, margin=.30,
             feedback="missed_speaker", actual_user_id="alice", identity_applied=None,
             created_at=f"2026-03-0{day}T08:00:00+00:00",
             profile_signature="current", conversation_entry_id="p1")
        for day in (1, 2) for _ in range(9)
    ]
    rows += [dict(rows[-1], actual_user_id=None, user_id=None, feedback="correct",
                  similarity=.31, accepted=False)] * 3
    del rows[0]["identity_applied"]
    result = runtime._calculate(inputs, rows)
    assert result["backend"]["analysis"]["labelled_count"] == 21
    analysis = result["conversation_entries"][0]["analysis"]
    assert analysis["labelled_count"] == analysis["potential_recoveries"] == 0
    assert analysis["recommended_threshold"] is None
    applicable = [dict(row, identity_applied=False) for row in rows]
    checked = runtime._calculate(inputs, applicable)
    assert checked["conversation_entries"][0]["analysis"]["recommended_threshold"] == .73


async def test_calibration_displays_unlabelled_timeouts_without_treating_them_as_guests(hass):
    await _setup_integration(hass)
    history = get_decision_history(hass)
    history.record_event({"recognition_status": "timeout", "added_latency_seconds": 0.3})
    result = await runtime.async_calibration(hass)
    assert result["observed"]["timeouts"]["events"] == 1
    assert result["observed"]["recognition"]["guest_accepts"]["total"] == 0


@pytest.mark.parametrize("shadow_first", [False, True])
async def test_history_checks_shadow_profile_at_scoring_time(hass, monkeypatch, shadow_first):
    from custom_components.speaker_recognition.assist_metrics import summarize_assist
    from custom_components.speaker_recognition.recognition import ShadowRecognitionResult
    from custom_components.speaker_recognition.shadow_evaluation import _async_run_shadow

    await _setup_integration(hass)
    history = get_decision_history(hass)
    recognizer = runtime.SpeakerRecognition(hass, [])
    signature = "same"

    async def shadow(pcm, sample_rate):
        return ShadowRecognitionResult("ecapa_tdnn", "alice", .83, None, {"alice": .83}, .09, signature)

    monkeypatch.setattr(recognizer, "async_shadow_recognize", shadow)
    for sequence, signature in enumerate(("same", "after-retrain", None), start=1):
        turn = {
            "entity_id": "stt.kitchen", "utterance_sequence": sequence,
            "candidate_user_id": "alice", "all_scores": {"alice": .77}, "profile_signature": "same",
        }
        if not shadow_first:
            history.record_event(turn)
        await _async_run_shadow(
            hass, history, recognizer, pcm_audio=b"test", sample_rate=16000,
            utterance_sequence=sequence, stt_entity_id=turn["entity_id"],
        )
        if shadow_first:
            history.record_event(turn)
    snapshots = history.calibration_snapshot()
    assert [row["shadow_profile_signature"] for row in snapshots] == ["same", "after-retrain", None]
    coverage = summarize_assist(snapshots)["shadow_coverage"]
    assert coverage["events"] == 1
    assert coverage["total"] == 3
