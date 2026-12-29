"""Review pagination, reversible labels and confirmation boundaries in HA."""

import pytest

from custom_components.speaker_recognition.telemetry import get_decision_history
from tests_real_ha.test_review_retention import _call, _decision, _setup_integration

pytestmark = pytest.mark.asyncio


async def test_filter_precedes_limit_and_new_arrivals_never_shift_a_cursor(hass, hass_ws_client):
    await _setup_integration(hass)
    history = get_decision_history(hass)
    client = await hass_ws_client(hass)
    pending = [_decision(hass, history, seq) for seq in range(1, 13)]
    for seq in range(13, 23):
        history.add_feedback(_decision(hass, history, seq), "correct", None)
    first = (await _call(client, "review_decisions", scope="pending"))["result"]
    assert first["pending_count"] == 12 and first["reviewed_count"] == 10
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
