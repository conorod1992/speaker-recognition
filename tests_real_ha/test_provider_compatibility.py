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
    r = SpeakerRecognition(hass, [
        {"user": u, "samples": [{"media_content_id": "media-source://media_source/gone/a.wav"}]}
        for u in ("a", "b")
    ])
    r.async_refresh_status = AsyncMock()
    assert await async_initialize_recognition(r)
    assert r.restore_failures == {"a", "b"}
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
        bind_proxy_source(hass, entry, "conversation")
    assert entry.data["conversation_entity"] == "conversation.after"
