"""Verify that speaker recognition and HA account access stay independent."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
from homeassistant.auth.const import GROUP_ID_ADMIN, GROUP_ID_USER
from homeassistant.helpers import chat_session, issue_registry as ir
from homeassistant.helpers.dispatcher import async_dispatcher_connect
from homeassistant.setup import async_setup_component

from custom_components.speaker_recognition import calibration_runtime, conversation, diagnostics
from custom_components.speaker_recognition.const import DOMAIN, SIGNAL_SATELLITE_TURN
from custom_components.speaker_recognition.correlation import set_correlated_recognition
from custom_components.speaker_recognition.telemetry import get_decision_history
from tests_real_ha.test_conversation_proxy_identity import (
    FakeSourceAgent, _conversation_entry, _input, _main_entry, _proxy_entity, _recognition,
)

pytestmark = pytest.mark.asyncio


@pytest.mark.parametrize(("policy", "role", "reason"), [
    (None, "owner", "admin"),
    ("invalid", "admin", "admin"),
    ("non_admins", "admin", "admin"),
    ("non_admins", "resident", None),
    ("personalize_all", "admin", "personalization_only"),
    ("personalize_all", "owner", "personalization_only"),
    ("personalize_all", "resident", None),
    ("personalize_all", "inactive", "inactive_user"),
    ("all_users", "admin", None),
    ("all_users", "owner", None),
    ("all_users", "inactive", "inactive_user"),
    ("personalization_only", "admin", "personalization_only"),
    ("personalization_only", "resident", "personalization_only"),
    ("personalization_only", "inactive", "inactive_user"),
])
async def test_context_session_note_and_diagnostics(hass, monkeypatch, policy, role, reason):
    owner = await hass.auth.async_create_user("Owner")
    assert owner.is_owner
    member = await hass.auth.async_create_user(
        "Member", group_ids=[GROUP_ID_ADMIN if role == "admin" else GROUP_ID_USER]
    )
    if role == "inactive":
        await hass.auth.async_update_user(member, is_active=False)
    speaker = owner if role == "owner" else member
    assert await async_setup_component(hass, DOMAIN, {})
    main = _main_entry(hass)
    entry = _conversation_entry(hass)
    options = {"speaker_note_enabled": True, "speaker_note_template": "{{ user_name or 'unknown' }}"}
    if policy is not None:
        options["identity_policy"] = policy
    hass.config_entries.async_update_entry(entry, options=options)
    proxy = _proxy_entity(hass, main, entry)
    request = _input()
    session = SimpleNamespace(user_id=None, conversation_id=request.conversation_id)
    assigned = speaker.id if reason is None else None
    name = speaker.name if reason in (None, "personalization_only") else "unknown"

    class Source(FakeSourceAgent):
        async def async_process(self, user_input):
            assert session.user_id == assigned
            return await super().async_process(user_input)

    agent = Source()
    monkeypatch.setattr(conversation.conversation, "async_get_agent", lambda *_: agent)
    hass.states.async_set(request.satellite_id, "listening")
    diagnostics.start_live_test(hass, request.satellite_id)
    assert diagnostics.claim_live_test_turn(hass, 1)
    history = get_decision_history(hass)
    history.record_event({"entity_id": "stt.speaker_recognition", "utterance_sequence": 1})
    set_correlated_recognition(_recognition(speaker.id))
    token = chat_session.current_session.set(session)
    turns = []
    unsubscribe = async_dispatcher_connect(hass, SIGNAL_SATELLITE_TURN, lambda *args: turns.append(args))
    try:
        await proxy.async_process(request)
        await hass.async_block_till_done()
    finally:
        unsubscribe()
        chat_session.current_session.reset(token)
    assert turns == [(request.satellite_id, 1, None if name == "unknown" else name)]
    assert agent.received.context.user_id == assigned
    assert session.user_id is None
    assert agent.received.text == f"{name} {request.text}"
    assert request.context.user_id is None
    assert history.count == 1
    row = history.recent()[0]
    live = diagnostics.live_test_status(hass)[1]
    assert row["identity_applied"] is (True if assigned else None)
    assert live["identity_applied"] is bool(assigned)
    for data in (row, live):
        assert data["accepted"] and data["user_id"] == speaker.id
        assert data["conversation_entry_id"] == entry.entry_id
        assert data["identity_policy"] == ("non_admins" if policy in (None, "invalid") else policy)
        assert data["identity_blocked_reason"] == reason
        assert data["identity_eligible"] is bool(assigned)


async def test_role_changes_and_authenticated_notes_use_current_identity(hass, monkeypatch):
    owner = await hass.auth.async_create_user("Owner")
    speaker = await hass.auth.async_create_user("Member", group_ids=[GROUP_ID_USER])
    main, entry = _main_entry(hass), _conversation_entry(hass)
    proxy = _proxy_entity(hass, main, entry)
    agent = FakeSourceAgent()
    monkeypatch.setattr(conversation.conversation, "async_get_agent", lambda *_: agent)
    hass.config_entries.async_update_entry(entry, options={"speaker_note_enabled": True})

    async def turn(sequence, *, user_id=None, **changes):
        set_correlated_recognition(replace(_recognition(speaker.id, sequence=sequence), **changes))
        await proxy.async_process(_input(user_id=user_id))
        return agent.received

    assert (await turn(1)).context.user_id == speaker.id
    await hass.auth.async_update_user(speaker, group_ids=[GROUP_ID_ADMIN])
    assert (await turn(2)).context.user_id is None
    hass.config_entries.async_update_entry(entry, options={
        "speaker_note_enabled": True, "identity_policy": "personalization_only",
    })
    assert (await turn(3, confidence=.1)).text.startswith("[Speaker: unknown]")
    assert (await turn(4, profile_signature="expired")).text.startswith("[Speaker: unknown]")
    signed_in = await turn(5, user_id=owner.id)
    assert signed_in.context.user_id == owner.id
    assert signed_in.text.startswith("[Speaker: Owner]")
    hass.config_entries.async_update_entry(entry, options={"identity_policy": "personalization_only"})
    assert (await turn(6)).text == _input().text
    assert agent.received.context.user_id is None
    hass.config_entries.async_update_entry(entry, options={
        "speaker_note_enabled": True, "identity_policy": "personalize_all",
    })
    anonymous = await turn(7)
    assert anonymous.context.user_id is None
    assert anonymous.text.startswith("[Speaker: Member]")
    signed_in = await turn(8, user_id=owner.id)
    assert signed_in.context.user_id == owner.id
    assert signed_in.text.startswith("[Speaker: Owner]")
    await hass.auth.async_update_user(speaker, group_ids=[GROUP_ID_USER])
    assert (await turn(9)).context.user_id == speaker.id


@pytest.mark.parametrize("policy", ["non_admins", "personalize_all"])
async def test_upgrade_notice_until_explicit_choice_or_proxy_removal(hass, policy):
    assert await async_setup_component(hass, DOMAIN, {})
    _main_entry(hass)
    entry = _conversation_entry(hass)
    issues = ir.async_get(hass)
    key = DOMAIN, f"voice_permissions_{entry.entry_id}"
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    issue = issues.async_get_issue(*key)
    assert issue.translation_key == "voice_permissions"
    assert issue.translation_placeholders == {"entry_id": entry.entry_id, "proxy": entry.title}
    hass.config_entries.async_update_entry(entry, options={"min_confidence": .7})
    await hass.async_block_till_done()
    assert issues.async_get_issue(*key)
    hass.config_entries.async_update_entry(entry, options={"identity_policy": policy})
    await hass.async_block_till_done()
    assert not issues.async_get_issue(*key)
    hass.config_entries.async_update_entry(entry, options={})
    await hass.async_block_till_done()
    assert issues.async_get_issue(*key)
    await hass.config_entries.async_remove(entry.entry_id)
    await hass.async_block_till_done()
    assert not issues.async_get_issue(*key)


async def test_explicit_migration_choice_is_scoped_to_one_proxy(hass, hass_ws_client):
    assert await async_setup_component(hass, DOMAIN, {})
    main, entry = _main_entry(hass), _conversation_entry(hass)
    client = await hass_ws_client(hass)

    async def call(command, **kwargs):
        await client.send_json_auto_id({"type": f"{DOMAIN}/{command}", **kwargs})
        return await client.receive_json()

    old = (await call("settings"))["result"]["conversation_entries"][0]
    assert old["identity_policy_needs_review"] and old["identity_policy"] == "non_admins"
    assert not old["speaker_note_enabled"]
    for key, policy in ((main.entry_id, "all_users"), (entry.entry_id, "unsafe")):
        assert not (await call("update_settings", entry_id=key, identity_policy=policy))["success"]
    for policy in ("non_admins", "personalize_all", "all_users", "personalization_only"):
        response = await call("update_settings", entry_id=entry.entry_id, identity_policy=policy)
        current = response["result"]["values"]
        assert current["identity_policy"] == policy
        assert not current["identity_policy_needs_review"]
        assert "identity_policy" not in main.options
    stale = await call("update_settings", entry_id=entry.entry_id, identity_policy="all_users",
                       expected={"identity_policy": "non_admins"})
    assert stale["error"]["code"] == "settings_changed"
    assert entry.options["identity_policy"] == "personalization_only"


async def test_panel_notes_preserve_template_and_reject_stale_or_invalid_edits(hass, hass_ws_client):
    assert await async_setup_component(hass, DOMAIN, {})
    main, proxy = _main_entry(hass), _conversation_entry(hass)
    template = "Resident {{ user_name }}"
    hass.config_entries.async_update_entry(proxy, options={"speaker_note_template": template})
    client = await hass_ws_client(hass)

    async def write(entry, value, expected):
        await client.send_json_auto_id({
            "type": f"{DOMAIN}/update_settings", "entry_id": entry.entry_id,
            "speaker_note_enabled": value, "expected": {"speaker_note_enabled": expected},
        })
        return await client.receive_json()

    assert not (await write(main, True, False))["success"]
    assert not (await write(proxy, "false", False))["success"]
    result = (await write(proxy, True, False))["result"]["values"]
    assert result["speaker_note_enabled"] and result["identity_policy_needs_review"]
    assert "speaker_note_template" not in result
    assert (await write(proxy, False, False))["error"]["code"] == "settings_changed"
    assert proxy.options["speaker_note_enabled"] is True
    assert (await write(proxy, False, True))["success"]
    assert proxy.options == {"speaker_note_template": template, "speaker_note_enabled": False}


async def test_calibration_rechecks_policy_and_admin_roles_for_old_anonymous_turns(hass):
    assert await async_setup_component(hass, DOMAIN, {})
    await hass.auth.async_create_user("Owner")
    user = await hass.auth.async_create_user("Resident", group_ids=[GROUP_ID_USER])
    main, proxy = _main_entry(hass), _conversation_entry(hass)
    runtime = calibration_runtime.SpeakerRecognition(hass, [{"user": user.id}])
    runtime._enrolled_users = {user.id}
    main.runtime_data = runtime
    history = get_decision_history(hass)
    decision = replace(_recognition(user.id), profile_signature=runtime.profile_signature({user.id}), margin=None)
    row = history.record(decision, None, threshold=.6, identity_eligible=True,
                         identity_applied=True, conversation_entry_id=proxy.entry_id)
    assert history.add_feedback(row, "correct", None)
    blocked = history.record(replace(decision, utterance_sequence=2), None, threshold=.6,
                             identity_eligible=False, identity_applied=None,
                             identity_blocked_reason="admin", conversation_entry_id=proxy.entry_id)
    assert history.add_feedback(blocked, "correct", user.id)

    async def check(count):
        result = await calibration_runtime.async_calibration(hass)
        assert result["conversation_entries"][0]["analysis"]["labelled_count"] == count
        assert result["backend"]["analysis"]["labelled_count"] == 2
        assert result["speakers"][user.id]["application"]["correct"]["total"] == 1
        assert result["speakers"][user.id]["recognition"]["correct"]["total"] == 2
        return result["analysis_id"]

    previous = await check(1)
    await hass.auth.async_update_user(user, group_ids=[GROUP_ID_ADMIN])
    assert previous != await check(0)
    hass.config_entries.async_update_entry(proxy, options={"identity_policy": "personalize_all"})
    await check(0)
    hass.config_entries.async_update_entry(proxy, options={"identity_policy": "all_users"})
    assert previous != await check(1)
    hass.config_entries.async_update_entry(proxy, options={"identity_policy": "personalization_only"})
    await check(0)
