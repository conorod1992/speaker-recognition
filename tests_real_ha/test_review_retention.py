"""Retention affects review copies only, including across restart and late events."""
import asyncio
from datetime import timedelta
from unittest.mock import patch

import pytest
from homeassistant.util import dt as dt_util

from custom_components.speaker_recognition.const import DOMAIN
from custom_components.speaker_recognition.telemetry import DecisionHistory, get_decision_history
from tests_real_ha.test_events_history_diagnostics import _setup_integration, _event_data

pytestmark = pytest.mark.asyncio


def _decision(hass, history, seq):
    domain = hass.data[DOMAIN]
    domain["utterance_sequence"] = seq
    domain.setdefault("utterance_audio", {})[seq] = (b"\x01\x00" * 16000, 16000)
    return history.record_event(_event_data(seq))


async def _call(client, command, **values):
    await client.send_json_auto_id({"type": f"{DOMAIN}/{command}", **values})
    return await client.receive_json()


async def test_clear_all_reviewed_and_pending_audio_preserves_labels_across_restart(
    hass, hass_ws_client
):
    await _setup_integration(hass)
    history = get_decision_history(hass)
    client = await hass_ws_client(hass)
    ident = _decision(hass, history, 1)
    history.add_feedback(ident, "correct", None)
    other = _decision(hass, history, 2)
    assert (await _call(client, "decision_audio", decision_id=ident))["success"]
    assert not (await _call(client, "clear_review_audio", confirm=False))["success"]
    result = await _call(client, "clear_review_audio", confirm=True)
    assert result["result"]["removed"] == 2
    assert history.review_audio_ids() == []
    assert not hass.data[DOMAIN]["utterance_audio"]
    for clip in [ident, other]:
        assert (await _call(client, "decision_audio", decision_id=clip))["error"]["code"] == "audio_expired"
    assert history.labelled()[0]["decision_id"] == ident
    _decision(hass, history, 1)
    assert history.review_audio_ids() == []
    restarted = DecisionHistory(hass)
    await restarted.async_load()
    assert not restarted.review_audio_ids()
    assert history.retention_settings()["enabled"]


async def test_count_and_disabled_settings_survive_reload(hass, hass_ws_client):
    await _setup_integration(hass)
    client = await hass_ws_client(hass)
    history = get_decision_history(hass)
    ids = [_decision(hass, history, i) for i in range(1, 13)]
    assert history.review_audio_ids() == ids[-10:]
    for enabled in (True, False):
        response = await _call(client, "configure_review_audio", enabled=enabled, max_clips=2, max_days=0)
        assert response["success"]
        restarted = DecisionHistory(hass)
        await restarted.async_load()
        assert restarted.review_audio_ids() == (ids[-2:] if enabled else [])
        assert restarted.retention_settings()["enabled"] is enabled
    ident = _decision(hass, restarted, 13)
    assert not restarted.review_audio_ids()
    assert restarted.decision(ident)
    assert not restarted.review_recent()[0]["has_audio"]


async def test_an_old_limits_form_cannot_reenable_review_recording(hass, hass_ws_client):
    await _setup_integration(hass)
    first, other = await hass_ws_client(hass), await hass_ws_client(hass)
    history = get_decision_history(hass)
    before = dict(enabled=True, max_clips=10, max_days=0)
    disabled = dict(before, enabled=False)
    assert (await _call(other, "configure_review_audio", **disabled, expected=before))["success"]
    response = await _call(first, "configure_review_audio", **dict(before, max_days=7), expected=before)
    assert response["error"]["code"] == "settings_changed"
    _decision(hass, history, 1)
    assert history.review_audio_ids() == []
    assert not history.retention_settings()["enabled"]
    assert (await _call(first, "configure_review_audio", **before, expected=disabled))["success"]


async def test_history_eviction_removes_playback_even_without_new_audio(hass, hass_ws_client):
    await _setup_integration(hass)
    history = get_decision_history(hass)
    client = await hass_ws_client(hass)
    first = _decision(hass, history, 1)
    second = _decision(hass, history, 2)
    for seq in range(3, 201):
        history.record_event(_event_data(seq))
    assert history.review_audio_ids() == [first, second]
    history.record_event(_event_data(201))
    assert history.decision(first) is None
    page = (await _call(client, "review_decisions"))["result"]
    assert page["retention"]["retained"] == 1
    assert page["retained_turns"] == [2]
    assert (await _call(client, "decision_audio", decision_id=first))["error"]["code"] == "audio_expired"
    assert (await _call(client, "decision_audio", decision_id=second))["success"]


async def test_restart_prunes_orphans_from_older_audio_store(hass):
    await _setup_integration(hass)
    history = get_decision_history(hass)
    missing = _decision(hass, history, 1)
    retained = _decision(hass, history, 2)
    await history._save_retention()
    # The newer history was written, but the audio cleanup was interrupted.
    await history._store.async_save({"records": [history.decision(retained)]})
    restarted = DecisionHistory(hass)
    await restarted.async_load()
    assert restarted.review_audio_for_decision(missing) is None
    assert restarted.review_audio_ids() == [retained]
    stored = await restarted._audio_store.async_load()
    assert [clip["decision_id"] for clip in stored["clips"]] == [retained]


@pytest.mark.parametrize("route", ["timer", "access", "restart"])
async def test_age_limit_purges_quiet_households(hass, hass_ws_client, route):
    await _setup_integration(hass)
    client = await hass_ws_client(hass)
    history = get_decision_history(hass)
    ident = _decision(hass, history, 1)
    result = await _call(client, "configure_review_audio", enabled=True, max_clips=10, max_days=1)
    assert result["result"]["retained"] == 1
    assert history._cancel_expiry is not None
    tomorrow = dt_util.utcnow() + timedelta(days=1, minutes=1)
    with patch.object(dt_util, "utcnow", return_value=tomorrow):
        if route == "timer":
            history._stop_expiry()
            await history._async_expire(tomorrow)
            assert not history._review_audio
        elif route == "restart":
            history._stop_expiry()
            history = DecisionHistory(hass)
            await history.async_load()
            assert not history._review_audio
        assert history.review_audio_for_decision(ident) is None
        assert history._cancel_expiry is None


async def test_privacy_commands_admin_only_and_strictly_bounded(
    hass, hass_ws_client, hass_read_only_access_token,
):
    await _setup_integration(hass)
    readonly = await hass_ws_client(hass, access_token=hass_read_only_access_token)
    for command, args in [
        ("configure_review_audio", {"enabled": False, "max_clips": 1, "max_days": 0}),
        ("clear_review_audio", {"confirm": True}),
    ]:
        result = await _call(readonly, command, **args)
        assert result["error"]["code"] == "unauthorized"
    client = await hass_ws_client(hass)
    for count, days in [(0, 0), (11, 0), (1, -1), (1, 3651), (True, 1)]:
        result = await _call(client, "configure_review_audio", enabled=True, max_clips=count, max_days=days)
        assert not result["success"]


@pytest.mark.parametrize("event", ["clear", "disable", "enable"])
async def test_silent_store_failure_does_not_acknowledge_privacy_change(hass, hass_ws_client, event):
    """A read-only disk must not produce a successful privacy confirmation."""
    await _setup_integration(hass)
    history = get_decision_history(hass)
    client = await hass_ws_client(hass)
    ident = _decision(hass, history, 9)
    initial = await _call(client, "configure_review_audio", enabled=event != "enable",
                          max_clips=10, max_days=0)
    assert initial["success"]
    store = history._audio_store
    with patch.object(type(store), "async_save", return_value=None):
        if event == "clear":
            result = await _call(client, "clear_review_audio", confirm=True)
        else:
            result = await _call(client, "configure_review_audio", enabled=event == "enable",
                                 max_clips=10, max_days=0)
    assert result["error"]["code"] == "save_failed"
    assert not history.review_audio_for_decision(ident)
    if event != "clear":
        assert not history.retention_settings()["enabled"]
    assert (await _call(client, "clear_review_audio", confirm=True))["success"]
    reloaded = DecisionHistory(hass)
    await reloaded.async_load()
    assert not reloaded.review_audio_ids()


async def test_live_preview_shares_review_retention_and_discards_transient_pcm(
    hass, hass_ws_client,
):
    await _setup_integration(hass)
    domain = hass.data[DOMAIN]
    client = await hass_ws_client(hass)

    async def record_live(seq):
        domain["utterance_audio"] = {seq: (b"\x01\x00" * 16000, 16000)}
        domain["live_test_result"] = {
            "utterance_sequence": seq, "stt_entity_id": "stt.speaker_recognition",
        }
        hass.bus.async_fire("speaker_recognition_detected", _event_data(seq))
        await hass.async_block_till_done()
        assert not domain["utterance_audio"]

    assert (await _call(client, "configure_review_audio", enabled=True,
                        max_clips=10, max_days=1))["success"]
    await record_live(7)
    preview = await _call(client, "enhancement_preview", utterance_sequence=7)
    assert preview["result"]["original_wav_base64"]
    clip = get_decision_history(hass).review_audio_for_turn(7, "stt.speaker_recognition")
    assert preview["result"]["expires_at"] == clip["expires_at"] is not None
    clear = await _call(client, "clear_review_audio", confirm=True)
    assert clear["result"]["removed"] == 1
    denied = await _call(client, "enhancement_preview", utterance_sequence=7)
    assert denied["error"]["code"] == "audio_unavailable"
    assert (await _call(client, "configure_review_audio", enabled=False,
                        max_clips=10, max_days=0))["success"]
    await record_live(8)
    denied = await _call(client, "enhancement_preview", utterance_sequence=8)
    assert denied["error"]["code"] == "audio_unavailable"


async def test_clearing_during_a_live_preview_prevents_late_playback(
    hass, hass_ws_client, monkeypatch,
):
    from custom_components.speaker_recognition import enhancement_websocket

    await _setup_integration(hass)
    domain = hass.data[DOMAIN]
    history = get_decision_history(hass)
    _decision(hass, history, 3)
    domain["live_test_result"] = {
        "utterance_sequence": 3, "stt_entity_id": "stt.speaker_recognition",
    }
    previewer, admin = await hass_ws_client(hass), await hass_ws_client(hass)
    processing, release = asyncio.Event(), asyncio.Event()
    add_job = hass.async_add_executor_job

    async def delayed_job(target, *args):
        if target is enhancement_websocket._preview:
            processing.set()
            await release.wait()
            return {"original_wav_base64": "should-not-be-sent"}
        return await add_job(target, *args)

    monkeypatch.setattr(hass, "async_add_executor_job", delayed_job)
    task = asyncio.create_task(_call(previewer, "enhancement_preview", utterance_sequence=3))
    try:
        async with asyncio.timeout(5):
            await processing.wait()
            assert (await _call(admin, "clear_review_audio", confirm=True))["success"]
    finally:
        release.set()
    assert (await task)["error"]["code"] == "audio_unavailable"


@pytest.mark.parametrize("command", ["review_dismiss", "review_dismiss_all"])
async def test_ignore_is_durable_before_the_websocket_reply(hass, hass_ws_client, command):
    """Reload both stores without giving delayed writes time to run."""
    await _setup_integration(hass)
    history = get_decision_history(hass)
    client = await hass_ws_client(hass)
    reviewed = _decision(hass, history, 1)
    history.add_feedback(reviewed, "correct", None)
    ignored = _decision(hass, history, 2)
    other = _decision(hass, history, 3)
    await history._store.async_save({"records": history.recent(10)[::-1]})
    await history._save_retention()
    single = command == "review_dismiss"
    result = await _call(client, command, **({"decision_id": ignored} if single else {}))
    assert result["success"]
    if single:
        assert result["result"]["dismissed"] is True
    else:
        assert result["result"]["dismissed"] == 2
    restarted = DecisionHistory(hass)
    await restarted.async_load()
    assert restarted.review_audio_for_decision(ignored) is None
    assert restarted.decision(ignored)["review_dismissed"]
    assert restarted.review_audio_for_decision(reviewed)
    assert restarted.decision(reviewed)["feedback"] == "correct"
    assert bool(restarted.review_audio_for_decision(other)) == single


async def test_dismissed_audio_cannot_return_from_an_older_audio_store(hass, hass_ws_client):
    """Simulate an interruption between writing the two review stores."""
    await _setup_integration(hass)
    history = get_decision_history(hass)
    ignored = _decision(hass, history, 1)
    retained = _decision(hass, history, 2)
    await history._save_retention()
    records = history.recent(10)[::-1]
    next(row for row in records if row["decision_id"] == ignored)["review_dismissed"] = True
    await history._store.async_save({"records": records})
    restarted = DecisionHistory(hass)
    await restarted.async_load()
    assert restarted.review_audio_ids() == [retained]
    assert [row["decision_id"] for row in (await restarted._audio_store.async_load())["clips"]] == [retained]


@pytest.mark.parametrize("failed_store", ["_store", "_audio_store"])
@pytest.mark.parametrize("command", ["review_dismiss", "review_dismiss_all"])
async def test_ignore_detects_silent_storage_failure_with_an_incoming_turn(
    hass, hass_ws_client, failed_store, command,
):
    """A later delayed save must never be mistaken for a durable deletion."""
    await _setup_integration(hass)
    history = get_decision_history(hass)
    client = await hass_ws_client(hass)
    ignored = _decision(hass, history, 1)
    await history._store.async_save({"records": history.recent(10)[::-1]})
    await history._save_retention()
    failing = getattr(history, failed_store)
    original = type(failing).async_save
    incoming = []

    async def lose_write(store, payload):
        if store is failing:
            incoming.append(_decision(hass, history, 2))
            return
        await original(store, payload)

    args = {"decision_id": ignored} if command == "review_dismiss" else {}
    with patch.object(type(failing), "async_save", lose_write):
        result = await _call(client, command, **args)
    assert result["error"]["code"] == "save_failed"
    assert not history.review_audio_for_decision(ignored)
    assert history.review_audio_for_decision(incoming[0])
    retry = await _call(client, "review_dismiss", decision_id=ignored)
    assert retry["success"]
    restarted = DecisionHistory(hass)
    await restarted.async_load()
    assert restarted.review_audio_ids() == incoming
    assert restarted.decision(ignored)["review_dismissed"]
    assert not restarted.decision(incoming[0]).get("review_dismissed")


async def test_ignore_cannot_delete_a_reviewed_recording(hass, hass_ws_client):
    await _setup_integration(hass)
    history = get_decision_history(hass)
    client = await hass_ws_client(hass)
    reviewed = _decision(hass, history, 1)
    history.add_feedback(reviewed, "correct", None)
    for target in (reviewed, "not-a-decision", ""):
        result = await _call(client, "review_dismiss", decision_id=target)
        assert result["error"]["code"] == "decision_not_dismissible"
    assert history.review_audio_ids() == [reviewed]


async def test_clear_cannot_verify_a_delayed_save_from_an_incoming_turn(hass, hass_ws_client):
    await _setup_integration(hass)
    history = get_decision_history(hass)
    client = await hass_ws_client(hass)
    expired = _decision(hass, history, 1)
    await history._save_retention()
    incoming = []

    async def lose_write(store, payload):
        assert store is history._audio_store
        incoming.append(_decision(hass, history, 2))

    with patch.object(type(history._audio_store), "async_save", lose_write):
        result = await _call(client, "clear_review_audio", confirm=True)
    assert result["error"]["code"] == "save_failed"
    assert not history.review_audio_for_decision(expired)
    assert history.review_audio_ids() == incoming
    assert (await _call(client, "clear_review_audio", confirm=True))["success"]
    restarted = DecisionHistory(hass)
    await restarted.async_load()
    assert not restarted.review_audio_ids()
