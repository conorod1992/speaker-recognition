"""Review pagination, reversible labels and confirmation boundaries in HA."""

import pytest

from custom_components.speaker_recognition.const import DOMAIN
from custom_components.speaker_recognition.enrollment import async_stage_pcm_sample, staged_samples
from custom_components.speaker_recognition.telemetry import get_decision_history
from tests_real_ha.test_review_retention import _call, _decision, _event_data, _setup_integration

pytestmark = pytest.mark.asyncio


async def test_live_review_notifications_are_admin_only_empty_and_unsubscribable(
    hass, hass_ws_client, hass_read_only_access_token,
):
    await _setup_integration(hass)
    history = get_decision_history(hass)
    reader = await hass_ws_client(hass, access_token=hass_read_only_access_token)
    assert not (await _call(reader, "subscribe_reviews"))["success"]
    client = await hass_ws_client(hass)
    ack = await _call(client, "subscribe_reviews")
    assert ack["success"]
    expected = {"id": ack["id"], "type": "event", "event": {}}
    ident = _decision(hass, history, 1)
    assert await client.receive_json() == expected
    history.add_feedback(ident, "correct", "alice")
    assert await client.receive_json() == expected
    await history.async_set_retention(clear=True)
    assert await client.receive_json() == expected
    await client.send_json_auto_id({"type": "unsubscribe_events", "subscription": ack["id"]})
    assert (await client.receive_json())["success"]
    assert not history._review_listeners
    _decision(hass, history, 2)
    assert (await _call(client, "review_decisions"))["result"]["pending_count"] == 1


async def test_filter_precedes_limit_and_new_arrivals_never_shift_a_cursor(hass, hass_ws_client):
    await _setup_integration(hass)
    history = get_decision_history(hass)
    client = await hass_ws_client(hass)
    pending = [_decision(hass, history, seq) for seq in range(1, 13)]
    for seq in range(13, 23):
        history.add_feedback(_decision(hass, history, seq), "correct", None)
    first = (await _call(client, "review_decisions", scope="pending"))["result"]
    assert first["pending_count"] == 12 and first["reviewed_count"] == 10
    assert first["pending_ids"] == pending[::-1]
    assert len(first["reviewed_ids"]) == 10
    assert set(first["retained_ids"]) == set(first["reviewed_ids"])
    assert [row["decision_id"] for row in first["decisions"]] == pending[2:][::-1]
    assert all(not row["has_audio"] for row in first["decisions"])
    assert "pcm_base64" not in repr(first)
    assert first["next_cursor"] == pending[2]
    extra = _decision(hass, history, 23)
    history.add_feedback(pending[2], "correct", None)
    second = (await _call(client, "review_decisions", scope="pending", after=first["next_cursor"]))["result"]
    assert [row["decision_id"] for row in second["decisions"]] == pending[1::-1]
    assert second["next_cursor"] is None
    reviewed = (await _call(client, "review_decisions", scope="reviewed"))["result"]
    assert len(reviewed["decisions"]) == 10 and reviewed["feedback_count"] == 10
    assert reviewed["reviewed_count"] == 11
    assert reviewed["pending_ids"] == [extra, *pending[3:][::-1], *pending[1::-1]]
    assert reviewed["reviewed_ids"][-1] == pending[2]
    stale = (await _call(client, "review_decisions", scope="pending", after="evicted"))["result"]
    assert not stale["cursor_valid"]
    assert not (await _call(client, "review_dismiss_all", decision_ids=[]))["success"]
    result = await _call(client, "review_dismiss_all", decision_ids=pending[2:])
    assert result["result"]["dismissed"] == 9
    assert history.decision(pending[2])["feedback"] == "correct"
    assert not history.decision(pending[0]).get("review_dismissed")
    assert history.review_audio_for_decision(extra)
    assert not history.decision(extra).get("review_dismissed")


async def test_undo_cannot_overwrite_a_newer_label_or_remove_another_review(hass, hass_ws_client):
    await _setup_integration(hass)
    history = get_decision_history(hass)
    client = await hass_ws_client(hass)
    ident = _decision(hass, history, 1)
    other = _decision(hass, history, 2)
    user = await hass.auth.async_create_user("Review")
    first = await _call(client, "review_feedback", decision_id=ident,
                        feedback="wrong_speaker", actual_user_id=None)
    second = await _call(client, "review_feedback", decision_id=ident,
                         feedback="wrong_speaker", actual_user_id=user.id)
    previous = first["result"]["edit_id"]
    latest = second["result"]["edit_id"]
    for key, edit in ((ident, previous), (other, latest)):
        assert not (await _call(client, "review_undo_feedback", decision_id=key, edit_id=edit))["success"]
    assert history.decision(ident)["actual_user_id"] == user.id
    action = dict(decision_id=ident, edit_id=latest)
    assert (await _call(client, "review_undo_feedback", **action))["success"]
    assert not (await _call(client, "review_undo_feedback", **action))["success"]
    assert history.decision(ident)["actual_user_id"] is None
    assert history.decision(ident)["feedback"] == "wrong_speaker"
    new = await _call(client, "review_feedback", decision_id=other,
                      feedback="wrong_speaker", actual_user_id=None)
    await _call(client, "review_undo_feedback", decision_id=other, edit_id=new["result"]["edit_id"])
    assert not history.decision(other)["feedback"]
    assert history.review_audio_for_decision(other)


async def test_cleanup_preview_refuses_unconfirmed_new_data(hass, hass_ws_client):
    await _setup_integration(hass)
    history = get_decision_history(hass)
    client = await hass_ws_client(hass)
    _decision(hass, history, 1)
    counts = (await _call(client, "settings"))["result"]["local_data"]
    assert counts == {"decisions": 1, "clips": 1, "drafts": 0, "queued": 0, "comparisons": 0}
    incoming = _decision(hass, history, 2)
    result = await _call(client, "delete_local_data", confirm=True, expected_counts=counts)
    assert result["error"]["code"] == "data_changed"
    assert history.review_audio_for_decision(incoming)


@pytest.mark.parametrize("change", ["retake", "rollover", "feedback", "comparison", "pending"])
async def test_cleanup_rejects_changed_items_with_identical_counts(
    hass, hass_ws_client, tmp_path, change
):
    hass.config.media_dirs = {"local": str(tmp_path)}
    await _setup_integration(hass)
    history = get_decision_history(hass)
    evaluation = hass.data[DOMAIN]["live_model_evaluation"]
    client = await hass_ws_client(hass)
    await async_stage_pcm_sample(hass, "alice", 0, bytes([1, 0]) * 16000, 16000)
    for sequence in range(1, 201):
        history.record_event(_event_data(sequence))
    evaluation.pending = {"trial_id": "one", "authoritative": {}, "shadow": {}}
    evaluation.label_pending("alice")

    async def preview():
        return (await _call(client, "settings"))["result"]

    async def erase(settings):
        return await _call(client, "delete_local_data", confirm=True,
                           expected_counts=settings["local_data"],
                           confirmation=settings["local_data_confirmation"])

    initial = await preview()
    token = initial["local_data_confirmation"]
    assert token and "alice" not in token
    assert (await preview())["local_data_confirmation"] == token
    if change == "retake":
        await async_stage_pcm_sample(hass, "alice", 0, bytes([2, 0]) * 16000, 16000)
    elif change == "rollover":
        history.record_event(_event_data(201))
    elif change == "feedback":
        history.add_feedback(history.recent(1)[0]["decision_id"], "correct", "alice")
    else:
        evaluation.pending = {"trial_id": "two", "authoritative": {}, "shadow": {}}
        if change == "comparison":
            evaluation.clear()
            evaluation.label_pending("alice")
    latest = await preview()
    assert latest["local_data"] == initial["local_data"]
    assert latest["local_data_confirmation"] != token
    assert (await erase(initial))["error"]["code"] == "data_changed"
    assert staged_samples(hass, "alice") and history.count == 200 and evaluation.records
    assert (await erase(latest))["success"]
    assert not staged_samples(hass, "alice") and not history.count and not evaluation.records
