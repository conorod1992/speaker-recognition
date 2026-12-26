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
    main = assist._main_entry(hass)
    hass.config_entries.async_update_entry(main, options={
        "acceptance_thresholds": {"min_similarity": 0.55, "min_margin": 0.01}
    })
    records = [dict(
        decision_id=str(i), feedback="missed_speaker", actual_user_id="alice",
        created_at=f"2026-11-{1 if i < 9 else 2:02d}T12:00:00+00:00",
        candidate_user_id="alice", similarity=0.65, confidence=0.65, margin=0.12,
        user_id="alice", accepted=True, identity_eligible=False,
    ) for i in range(12)]
    records += [dict(
        decision_id=f"guest-{i}", feedback="correct", actual_user_id=None,
        created_at="2026-11-02T12:00:00+00:00",
        candidate_user_id="alice", similarity=0.72, confidence=0.72, margin=0.02,
        user_id=None, accepted=False, identity_eligible=False,
    ) for i in range(3)]
    key = "speaker_recognition.decision_history"
    hass_storage[key] = {"version": 1, "minor_version": 1, "key": key,
                         "data": {"records": records}}
    await _setup_integration(hass)
    assist._conversation_entry(hass, threshold=0.80)
    client = await hass_ws_client(hass)
    await client.send_json_auto_id({"type": "speaker_recognition/calibration_analysis"})
    result = (await client.receive_json())["result"]
    assert result["backend"]["analysis"]["current_policy"]["min_margin"] == 0.01
    analysis = result["conversation_entries"][0]["analysis"]
    assert analysis["current_threshold"] == 0.80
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
               profile_signature="current", conversation_entry_id="p1")
    result = runtime._calculate(inputs, [
        row, dict(row, engine_id="another"), dict(row, profile_signature="old"),
        dict(row, conversation_entry_id="p2"), dict(row, conversation_entry_id=None),
    ])
    assert result["backend"]["analysis"]["labelled_count"] == 3
    for proxy in result["conversation_entries"]:
        assert proxy["analysis"]["labelled_count"] == 1
        assert proxy["analysis"]["excluded_count"] == 4
