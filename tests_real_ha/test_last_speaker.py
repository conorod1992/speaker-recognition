"""Exercise opt-in last speaker entities through the real HA sensor platform."""

import asyncio
from dataclasses import replace

import pytest
from homeassistant.const import STATE_UNKNOWN, STATE_UNAVAILABLE
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers.dispatcher import async_dispatcher_connect, async_dispatcher_send

from custom_components.speaker_recognition import conversation, sensor
from custom_components.speaker_recognition.const import DOMAIN, SIGNAL_SATELLITE_TURN
from custom_components.speaker_recognition.correlation import set_correlated_recognition
from tests_real_ha.test_conversation_proxy_identity import (
    FakeSourceAgent, _conversation_entry, _input, _proxy_entity, _recognition,
)
from tests_real_ha.test_main_entry_lifecycle import BackendStub, _main_entry

pytestmark = pytest.mark.asyncio
KITCHEN = "assist_satellite.kitchen"
STUDY = "assist_satellite.study"


@pytest.fixture
async def main(hass):
    backend = BackendStub()
    await backend.start()
    try:
        hass.states.async_set(KITCHEN, "idle", {"friendly_name": "Kitchen"})
        entry = _main_entry(backend.url)
        entry.add_to_hass(hass)
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()
        yield entry
    finally:
        await backend.stop()


async def enable(hass, entry, *sources):
    registry = er.async_get(hass)
    ids = []
    for source in sources:
        key = sensor._source_key(hass, source)
        entity_id = registry.async_get_entity_id("sensor", DOMAIN, f"last_speaker_{key}")
        assert registry.async_get(entity_id).disabled_by == er.RegistryEntryDisabler.INTEGRATION
        assert hass.states.get(entity_id) is None
        registry.async_update_entity(entity_id, disabled_by=None)
        ids.append(entity_id)
    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    assert all(hass.states.is_state(entity_id, STATE_UNKNOWN) for entity_id in ids)
    return ids


async def test_two_satellites_late_discovery_policy_and_ordering(hass, main, monkeypatch):
    hass.states.async_set(STUDY, "idle")
    await hass.async_block_till_done()
    kitchen, study = await enable(hass, main, KITCHEN, STUDY)
    assert hass.states.get(kitchen).attributes["satellite_id"] == KITCHEN
    assert "Kitchen" in hass.states.get(kitchen).name
    owner = await hass.auth.async_create_user("Owner")
    alice = await hass.auth.async_create_user("Alice")
    bob = await hass.auth.async_create_user("Bob")
    entry = _conversation_entry(hass)
    proxy = _proxy_entity(hass, main, entry)
    agent = FakeSourceAgent()
    monkeypatch.setattr(conversation.conversation, "async_get_agent", lambda *_: agent)
    hass.bus.async_fire("speaker_recognition_detected", {
        "satellite_id": KITCHEN, "user_id": alice.id, "accepted": True
    })
    await hass.async_block_till_done()
    assert hass.states.is_state(kitchen, STATE_UNKNOWN)

    async def turn(index, source, who, signed_in=None, **changes):
        decision = replace(_recognition(who.id, sequence=index), **changes)
        set_correlated_recognition(decision)
        await proxy.async_process(replace(_input(user_id=signed_in), satellite_id=source))
        await hass.async_block_till_done()

    await turn(1, KITCHEN, alice, signed_in=owner.id)
    assert agent.received.context.user_id == owner.id
    assert hass.states.is_state(kitchen, "Alice")
    assert alice.id not in repr(hass.states.get(kitchen).attributes)
    await turn(3, STUDY, bob)
    await turn(2, STUDY, alice)
    assert hass.states.is_state(study, "Bob")
    await turn(4, KITCHEN, bob, accepted=False, user_id=None, signed_in=owner.id)
    assert hass.states.is_state(kitchen, STATE_UNKNOWN)
    await turn(5, STUDY, owner)
    assert hass.states.is_state(study, STATE_UNKNOWN)
    await turn(6, STUDY, bob)
    await turn(7, STUDY, alice, confidence=.2)
    assert hass.states.is_state(study, STATE_UNKNOWN)

    hass.config_entries.async_update_entry(entry, options={"identity_policy": "personalization_only"})
    await turn(8, KITCHEN, alice)
    assert hass.states.is_state(kitchen, "Alice")
    assert agent.received.context.user_id is None
    await turn(9, KITCHEN, alice, profile_signature="expired")
    assert hass.states.is_state(kitchen, STATE_UNKNOWN)
    await turn(8, KITCHEN, alice)
    assert hass.states.is_state(kitchen, STATE_UNKNOWN)


async def test_listening_clears_only_this_room_before_local_intents(hass, main):
    hass.states.async_set(STUDY, "idle")
    await hass.async_block_till_done()
    kitchen, study = await enable(hass, main, KITCHEN, STUDY)
    async_dispatcher_send(hass, SIGNAL_SATELLITE_TURN, KITCHEN, 1, "Alice")
    async_dispatcher_send(hass, SIGNAL_SATELLITE_TURN, STUDY, 2, "Bob")
    await hass.async_block_till_done()
    assert hass.states.is_state(kitchen, "Alice")

    # A guest triggers a local sentence. No Conversation result follows.
    # An earlier unfinished request must not restore Alice's name either.
    hass.data[DOMAIN]["utterance_sequence"] = 3
    hass.states.async_set(KITCHEN, "listening")
    assert hass.states.is_state(kitchen, STATE_UNKNOWN)
    hass.data[DOMAIN]["utterance_sequence"] = 4
    hass.states.async_set(KITCHEN, "processing")
    async_dispatcher_send(hass, SIGNAL_SATELLITE_TURN, KITCHEN, 3, "Alice")
    hass.states.async_set(KITCHEN, "idle")
    await hass.async_block_till_done()
    assert hass.states.is_state(kitchen, STATE_UNKNOWN)
    assert hass.states.is_state(study, "Bob")

    # A same-state update must not mask the current request or its result.
    hass.states.async_set(KITCHEN, "listening")
    hass.data[DOMAIN]["utterance_sequence"] = 5
    hass.states.async_set(KITCHEN, "listening", {"friendly_name": "Kitchen"})
    hass.states.async_set(KITCHEN, "processing")
    async_dispatcher_send(hass, SIGNAL_SATELLITE_TURN, KITCHEN, 5, "Bob")
    await hass.async_block_till_done()
    hass.states.async_set(KITCHEN, "responding")
    assert hass.states.is_state(kitchen, "Bob")
    hass.states.async_set(KITCHEN, "listening")
    assert hass.states.is_state(kitchen, STATE_UNKNOWN)


async def test_unauthorized_sources_and_unrelated_turns_do_not_publish(hass, main, monkeypatch):
    entry = _conversation_entry(hass)
    proxy = _proxy_entity(hass, main, entry)
    monkeypatch.setattr(conversation.conversation, "async_get_agent", lambda *_: FakeSourceAgent())
    await hass.auth.async_create_user("Owner")
    alice = await hass.auth.async_create_user("Alice")
    received = []
    unsub = async_dispatcher_connect(hass, SIGNAL_SATELLITE_TURN, lambda *args: received.append(args))
    try:
        hass.states.async_set("light.kitchen", "on")
        for source in (None, "light.kitchen", STUDY):
            set_correlated_recognition(_recognition(alice.id))
            await proxy.async_process(replace(_input(), satellite_id=source))
        await proxy.async_process(_input())
        monkeypatch.setattr(conversation, "_satellite_pipeline_task", lambda *_: object())
        set_correlated_recognition(_recognition(alice.id))
        await proxy.async_process(_input())
        await hass.async_block_till_done()
        assert not received
    finally:
        unsub()


async def test_rename_keeps_registry_identity_and_replacement_requires_opt_in(hass, main):
    registry = er.async_get(hass)
    source = registry.async_get_or_create("assist_satellite", "test", "registered")
    hass.states.async_set(source.entity_id, "idle")
    await hass.async_block_till_done()
    [original] = await enable(hass, main, source.entity_id)
    registry.async_update_entity(source.entity_id, new_entity_id=STUDY)
    hass.states.async_remove(source.entity_id)
    hass.states.async_set(STUDY, "idle")
    await hass.async_block_till_done()
    assert hass.states.get(original).attributes["satellite_id"] == STUDY
    async_dispatcher_send(hass, SIGNAL_SATELLITE_TURN, STUDY, 1, "Alice")
    await hass.async_block_till_done()
    assert hass.states.is_state(original, "Alice")
    hass.states.async_remove(STUDY)
    registry.async_remove(STUDY)
    replacement = registry.async_get_or_create(
        "assist_satellite", "test", "replacement", suggested_object_id="study"
    )
    hass.states.async_set(replacement.entity_id, "idle")
    await hass.async_block_till_done()
    assert replacement.entity_id == STUDY
    assert hass.states.is_state(original, STATE_UNAVAILABLE)
    replacement_sensor = registry.async_get_entity_id("sensor", DOMAIN, f"last_speaker_{replacement.id}")
    assert registry.async_get(replacement_sensor).disabled_by == er.RegistryEntryDisabler.INTEGRATION


async def test_timeout_removal_and_unload_do_not_restore_names(hass, main, monkeypatch):
    hass.data[DOMAIN]["utterance_sequence"] = 1
    [kitchen] = await enable(hass, main, KITCHEN)
    async_dispatcher_send(hass, SIGNAL_SATELLITE_TURN, KITCHEN, 1, "Early")
    await hass.async_block_till_done()
    assert hass.states.is_state(kitchen, STATE_UNKNOWN)
    monkeypatch.setattr(sensor, "_EXPIRY_SECONDS", .05)
    async_dispatcher_send(hass, SIGNAL_SATELLITE_TURN, KITCHEN, 2, "Alice")
    await hass.async_block_till_done()
    assert hass.states.is_state(kitchen, "Alice")
    await asyncio.sleep(.1)
    assert hass.states.is_state(kitchen, STATE_UNKNOWN)

    monkeypatch.setattr(sensor, "_EXPIRY_SECONDS", 300)
    async_dispatcher_send(hass, SIGNAL_SATELLITE_TURN, KITCHEN, 3, "Bob")
    await hass.async_block_till_done()
    hass.data[DOMAIN]["utterance_sequence"] = 4
    hass.states.async_remove(KITCHEN)
    await hass.async_block_till_done()
    assert hass.states.is_state(kitchen, STATE_UNAVAILABLE)
    hass.states.async_set(KITCHEN, "idle")
    await hass.async_block_till_done()
    assert hass.states.is_state(kitchen, STATE_UNKNOWN)
    async_dispatcher_send(hass, SIGNAL_SATELLITE_TURN, KITCHEN, 4, "Alice")
    await hass.async_block_till_done()
    assert hass.states.is_state(kitchen, STATE_UNKNOWN)
    async_dispatcher_send(hass, SIGNAL_SATELLITE_TURN, KITCHEN, 5, "Bob")
    await hass.async_block_till_done()
    assert hass.states.is_state(kitchen, "Bob")
    assert await hass.config_entries.async_unload(main.entry_id)
    hass.states.async_set(STUDY, "idle")
    async_dispatcher_send(hass, SIGNAL_SATELLITE_TURN, KITCHEN, 6, "Bob")
    await hass.async_block_till_done()
    assert not er.async_get(hass).async_get_entity_id("sensor", DOMAIN, f"last_speaker_{STUDY}")
    assert await hass.config_entries.async_setup(main.entry_id)
    await hass.async_block_till_done()
    assert hass.states.is_state(kitchen, STATE_UNKNOWN)
