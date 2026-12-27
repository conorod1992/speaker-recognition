"""Regression coverage for stale panels and replacement runtime state."""

import pytest
from homeassistant.components import conversation, stt
from homeassistant.helpers import entity_registry as er
from homeassistant.setup import async_setup_component
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.speaker_recognition.const import DOMAIN
from custom_components.speaker_recognition.telemetry import (
    DecisionHistory,
    get_decision_history,
)
from tests_real_ha.test_main_entry_lifecycle import BackendStub, _main_entry
from tests_real_ha.test_options_retraining_lifecycle import (
    StatefulBackend,
    _enrollment,
    _write_wav,
)
from tests_real_ha.test_options_retraining_lifecycle import (
    _main_entry as enrolled_entry,
)
from tests_real_ha.test_review_retention import _call, _decision, _setup_integration

pytestmark = pytest.mark.asyncio


async def test_stale_review(hass, hass_ws_client):
    await _setup_integration(hass)
    history = get_decision_history(hass)
    first, second = await hass_ws_client(hass), await hass_ws_client(hass)
    ident = _decision(hass, history, 1)
    assert (await _call(first, "review_dismiss", decision_id=ident))["success"]
    result = await _call(
        second,
        "review_feedback",
        decision_id=ident,
        feedback="wrong_speaker",
        actual_user_id=None,
    )
    assert result["error"]["code"] == "decision_dismissed"
    assert not history.add_feedback(ident, "correct", None)
    # Simulate a label already written by an older version.
    row = history.decision(ident)
    row.update(feedback="correct", actual_user_id="alice")
    await history._store.async_save({"records": [row]})
    restored = DecisionHistory(hass)
    await restored.async_load()
    assert not restored.labelled()
    assert not restored.review_recent()
    (observation,) = restored.calibration_snapshot()
    assert observation["review_dismissed"]
    assert not observation.get("feedback")
    assert not observation.get("actual_user_id")


@pytest.mark.parametrize("kind", ["stt", "conversation"])
async def test_proxy_follows_replacement(hass, kind):
    backend = BackendStub()
    await backend.start()
    try:
        assert await async_setup_component(hass, "homeassistant", {})
        await _setup_integration(hass)

        async def setup():
            entry = _main_entry(backend.url)
            entry.add_to_hass(hass)
            assert await hass.config_entries.async_setup(entry.entry_id)
            await hass.async_block_till_done()
            return entry

        original = await setup()
        registry = er.async_get(hass)
        source = registry.async_get_or_create(
            kind, "demo", "source", suggested_object_id="before"
        )
        proxy = MockConfigEntry(
            domain=DOMAIN,
            title="Test proxy",
            data={"entry_type": kind, kind + "_entity": source.entity_id},
            version=2,
            minor_version=0,
        )
        proxy.add_to_hass(hass)
        assert await hass.config_entries.async_setup(proxy.entry_id)
        await hass.async_block_till_done()
        entity_id = er.async_entries_for_config_entry(registry, proxy.entry_id)[
            0
        ].entity_id
        entity = (
            stt.async_get_speech_to_text_entity(hass, entity_id)
            if kind == "stt"
            else conversation.async_get_agent(hass, entity_id)
        )
        assert entity.recognition is original.runtime_data
        await hass.config_entries.async_remove(original.entry_id)
        assert entity.recognition is None
        replacement = await setup()
        assert entity.recognition is replacement.runtime_data
        await hass.config_entries.async_unload(proxy.entry_id)
        await hass.config_entries.async_unload(replacement.entry_id)
    finally:
        await backend.stop()


async def test_restore_clears_only_resolved_failures(hass, tmp_path):
    hass.config.media_dirs = {"local": str(tmp_path)}
    assert await async_setup_component(hass, "media_source", {})
    users = [await hass.auth.async_create_user(name) for name in ("Alice", "Bob")]
    backend = StatefulBackend()
    backend.versioned = True
    await backend.start()
    try:
        entry = enrolled_entry(
            backend.url, [_enrollment(user.id, user.name) for user in users]
        )
        entry.add_to_hass(hass)
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()
        for user in users:
            assert user.id in entry.runtime_data.restore_errors
            assert hass.data[DOMAIN]["training_status"]["state"] == "failed"
            for i in range(5):
                await hass.async_add_executor_job(
                    _write_wav, tmp_path / f"{user.name}-{i}.wav"
                )
            assert await hass.config_entries.async_reload(entry.entry_id)
            await hass.async_block_till_done()
            assert user.id in entry.runtime_data.enrolled_users
        assert not entry.runtime_data.restore_errors
        assert not hass.data[DOMAIN].get("training_status")
        await hass.config_entries.async_unload(entry.entry_id)
    finally:
        await backend.stop()
