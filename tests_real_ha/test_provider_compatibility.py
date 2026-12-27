"""Exercise real HA media resolution, review feedback and provider metadata."""
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from homeassistant.helpers import entity_registry as er
from homeassistant.setup import async_setup_component

from custom_components.speaker_recognition import conversation, stt
from custom_components.speaker_recognition.recognition import SpeakerRecognition
from custom_components.speaker_recognition.lifecycle import async_initialize_recognition
from custom_components.speaker_recognition.calibration import _actual_user_for_engine_trial, _has_ground_truth
from custom_components.speaker_recognition.proxy import bind_proxy_source
from tests_real_ha import test_concurrency_failure_isolation as assist
from tests_real_ha.test_review_retention import _setup_integration, get_decision_history, _call
from tests_real_ha.test_events_history_diagnostics import _event_data, async_get_config_entry_diagnostics

pytestmark = pytest.mark.asyncio


async def test_removed_media_root_does_not_abort_restore(hass, tmp_path):
    hass.config.media_dirs = {"local": str(tmp_path)}
    assert await async_setup_component(hass, "media_source", {})
    await hass.async_block_till_done()
    from tests_real_ha.test_config_flow_enrollment import _write_wav

    await hass.async_add_executor_job(_write_wav, tmp_path / "ok.wav")
    good = {"media_content_id": "media-source://media_source/local/ok.wav"}
    missing = {"media_content_id": "media-source://media_source/gone/a.wav"}
    users = {f"user-{i}" for i in range(9)}
    r = SpeakerRecognition(hass, [
        {"user": "broken", "samples": [missing]},
        *({"user": user, "samples": [good] * 6} for user in users),
    ])
    r.async_refresh_status = AsyncMock()
    batches = []

    async def train(path, payload):
        assert path == "/train"
        samples = payload["voice_samples"]
        assert len(samples) == 6
        user, = {sample["user"] for sample in samples}
        batches.append(user)
        return {"trained_users": [user], "accepted_samples": {user: 6}}

    r._async_post = train
    assert await async_initialize_recognition(r)
    assert r.restore_failures == {"broken"}
    assert r.enrolled_users == users
    assert batches == sorted(users)
    assert not r.profiles.pending


async def test_stt_only_label_requires_explicit_speaker(hass, hass_ws_client):
    await _setup_integration(hass)
    user = await hass.auth.async_create_user("Local")
    history = get_decision_history(hass)
    client = await hass_ws_client(hass)
    ident = history.record_event({**_event_data(1), "user_id": user.id, "candidate_user_id": user.id})
    row = history.decision(ident)
    assert row["accepted"] and not row["identity_eligible"]
    assert not _has_ground_truth({**row, "feedback": "correct"})
    args = {"decision_id": ident, "feedback": "correct"}
    assert not (await _call(client, "review_feedback", **args))["success"]
    assert (await _call(client, "review_feedback", **args, actual_user_id=user.id))["success"]
    labelled = history.decision(ident)
    assert _has_ground_truth(labelled)
    assert _actual_user_for_engine_trial(labelled) == user.id
    assert not labelled["identity_eligible"]


async def test_diagnostics_and_unloaded_test(hass, hass_ws_client):
    await _setup_integration(hass)
    entry = assist._main_entry(hass)
    client = await hass_ws_client(hass)
    result = await _call(client, "test_sample", wav_base64="YQ==")
    assert result["error"]["code"] == "not_ready"
    history = get_decision_history(hass)
    for i in range(40):
        history.record_event(_event_data(i))
    result = await async_get_config_entry_diagnostics(hass, entry)
    assert result["runtime"]["decision_history_count"] == 40


async def test_proxy_provider_capabilities(hass):
    main = assist._main_entry(hass)
    chat = assist._conversation_entity(hass, main)
    speech = assist._stt_entity(hass, main)
    agent = SimpleNamespace(supported_languages=["en"], async_prepare=AsyncMock())
    source = assist.ConcurrentSourceSTT()
    source.audio_processing = object()
    source.async_get_audio_processing = lambda metadata: metadata
    control = conversation.conversation.ConversationEntityFeature.CONTROL
    with (
        patch.object(conversation.conversation, "async_get_agent", return_value=agent),
        patch.object(stt, "async_get_speech_to_text_entity", return_value=source),
    ):
        for lang, feature in [("en", control), ("de", 0)]:
            agent.supported_languages = [lang]
            source.supported_languages = [lang]
            hass.states.async_set(assist.CONVERSATION_SOURCE, lang, {"supported_features": feature})
            hass.states.async_set(assist.STT_SOURCE, lang)
            chat._async_state_changed_listener()
            speech._async_state_changed_listener()
            assert chat.supported_languages == speech.supported_languages == [lang]
            assert chat.supported_features == feature
        # No HA state event between capability changes.
        agent.supported_languages = "*"
        source.supported_languages = ["es"]
        source.supported_channels = []
        assert chat.supported_languages == "*"
        assert speech.supported_languages == ["es"]
        assert speech.supported_channels == []
        await chat.async_prepare("de")
        agent.async_prepare.assert_awaited_once_with("de")
        assert speech.audio_processing is source.audio_processing
        metadata = object()
        assert speech.async_get_audio_processing(metadata) is metadata


@pytest.mark.parametrize("offline", [True, False])
async def test_registry_rename(hass, offline):
    registry = er.async_get(hass)
    provider = registry.async_get_or_create("conversation", "demo", "agent", suggested_object_id="concurrent_source")
    entry = assist._conversation_entry(hass)
    removers = []
    with patch.object(type(entry), "async_on_unload", side_effect=removers.append):
        bind_proxy_source(hass, entry, "conversation")
    await hass.async_block_till_done()
    if offline:
        removers[0]()
    registry.async_update_entity(provider.entity_id, new_entity_id="conversation.after")
    await hass.async_block_till_done()
    if offline:
        replacement = registry.async_get_or_create(
            "conversation", "demo", "replacement", suggested_object_id="concurrent_source"
        )
        assert replacement.entity_id == assist.CONVERSATION_SOURCE
        bind_proxy_source(hass, entry, "conversation")
    assert entry.data["source_registry"]["id"] == provider.id
    assert entry.data["conversation_entity"] == "conversation.after"
    diagnostics = await async_get_config_entry_diagnostics(hass, entry)
    assert provider.id not in repr(diagnostics)
    assert "conversation.after" not in repr(diagnostics)


async def test_wait_hint_excludes_timeouts_and_keeps_proxies_separate():
    from custom_components.speaker_recognition.assist_metrics import summarize_assist

    row = dict(stt_entity_id="stt.first", recognition_status="evaluated", added_latency_seconds=.149)
    rows = [row] * 19 + [dict(row, stt_entity_id="stt.second")]
    assert not summarize_assist(rows)["wait_hints"]
    rows += [row, dict(row, recognition_status="unavailable", added_latency_seconds=1.5)]
    assert summarize_assist(rows)["wait_hints"][0]["trial_ms"] == 200
    rows.append(dict(row, recognition_status="timeout"))
    assert summarize_assist(rows)["wait_hints"][0]["trial_ms"] is None


async def test_outage_and_recovery(hass):
    from homeassistant.helpers import issue_registry as ir
    from tests_real_ha.test_main_entry_lifecycle import BackendStub, _main_entry

    backend = BackendStub()
    await backend.start()
    try:
        entry = _main_entry(backend.url)
        entry.add_to_hass(hass)
        with patch("custom_components.speaker_recognition.async_track_time_interval") as timer:
            assert await hass.config_entries.async_setup(entry.entry_id)
            check = timer.call_args.args[1]
        issues = ir.async_get(hass)
        key = ("speaker_recognition", "backend_unavailable_" + entry.entry_id)
        backend.health_status = 503
        await check(None)
        assert not issues.async_get_issue(*key)
        await check(None)
        assert issues.async_get_issue(*key)
        assert entry.runtime_data.backend_unavailable
        backend.health_status = 200
        await check(None)
        assert not issues.async_get_issue(*key)
        assert not entry.runtime_data.backend_unavailable
        await hass.config_entries.async_unload(entry.entry_id)
        await check(None)
        timer.return_value.assert_called_once()
    finally:
        await backend.stop()


async def test_supervisor_suggestion_is_unambiguous_and_never_uses_token(hass):
    from custom_components.speaker_recognition.config_flow import _suggest_addon_url
    from custom_components.speaker_recognition.const import DEFAULT_BACKEND_URL
    from types import ModuleType

    supervisor = ModuleType("hassio")
    slug = "a1234567_speaker_recognition"
    info = {"hostname": slug.replace("_", "-"), "name": "Speaker Recognition",
            "options": {"api_token": "must-not-appear"}}
    apps = {slug: info}
    supervisor.get_addons_info = lambda _: apps
    hass.config.components.add("hassio")
    with patch("homeassistant.components.hassio", supervisor, create=True):
        assert _suggest_addon_url(hass) == "http://a1234567-speaker-recognition:8099"
        apps["local_speaker_recognition"] = dict(info, hostname="local-speaker-recognition")
        assert _suggest_addon_url(hass) == DEFAULT_BACKEND_URL
        apps.pop("local_speaker_recognition")
        info["hostname"] = "elsewhere.example"
        assert _suggest_addon_url(hass) == DEFAULT_BACKEND_URL


@pytest.mark.parametrize("kind", ["stt", "conversation"])
@pytest.mark.parametrize("recreated", [False, True])
async def test_live_rename_reloads_selected_proxy_and_preserves_settings(hass, kind, recreated):
    from homeassistant.config_entries import ConfigEntryState
    from pytest_homeassistant_custom_component.common import MockConfigEntry

    assert await async_setup_component(hass, "homeassistant", {})
    await _setup_integration(hass)
    assist._main_entry(hass)
    registry = er.async_get(hass)
    source = registry.async_get_or_create(kind, "demo", "source", suggested_object_id="before")
    key = kind + "_entity"
    entry = MockConfigEntry(
        domain="speaker_recognition", data={"entry_type": kind, key: kind + ".original"},
        options={key: source.entity_id, "speaker_wait_ms": 517}, version=2, minor_version=0,
    )
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    if recreated:
        registry.async_remove(source.entity_id)
        await hass.async_block_till_done()
        source = registry.async_get_or_create(kind, "demo", "replacement", suggested_object_id="before")
        await hass.async_block_till_done()
        assert source.entity_id == entry.options[key]
    registry.async_update_entity(source.entity_id, new_entity_id=kind + ".after")
    await hass.async_block_till_done()
    assert entry.data["source_registry"]["id"] == source.id
    assert entry.options[key] == kind + ".after"
    assert entry.unique_id == kind + "_" + kind + ".after"
    assert entry.options["speaker_wait_ms"] == 517
    assert entry.state is ConfigEntryState.LOADED
    assert await hass.config_entries.async_unload(entry.entry_id)
