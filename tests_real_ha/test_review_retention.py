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
