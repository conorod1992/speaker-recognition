"""Observed results stay anonymous unless an admin requests a current roster."""

import pytest

from custom_components.speaker_recognition.assist_metrics import summarize_assist, summarize_speakers


@pytest.mark.asyncio
async def test_speaker_metrics_follow_actual_speaker_and_known_application_only():
    base = dict(candidate_user_id="alice", user_id="alice", accepted=True,
                feedback="correct", identity_applied=True, identity_eligible=True)
    rows = [
        base,
        dict(base, identity_applied=None),
        dict(base, feedback="wrong_speaker", actual_user_id="bob"),
        dict(base, feedback="wrong_speaker", actual_user_id="deleted"),
        dict(base, feedback="wrong_speaker", actual_user_id=None),
        dict(base, feedback="wrong_speaker", actual_user_id="alice"),  # contradictory
        dict(base, feedback="missed_speaker", actual_user_id="bob",
             accepted=False, user_id=None, identity_applied=False),
        dict(base, recognition_status="unavailable", recognition_reason="queue_busy"),
        dict(base, recognition_status="timeout"),
        dict(base, recognition_status="unavailable", recognition_reason="deleted"),
    ]
    speakers = summarize_speakers(rows, {"alice", "bob", "unlabelled"})
    assert set(speakers) == {"alice", "bob"}
    assert speakers["alice"]["recognition"]["correct"]["events"] == 2
    assert speakers["alice"]["recognition"]["correct"]["total"] == 2
    assert speakers["alice"]["application"]["correct"]["total"] == 1
    assert speakers["bob"]["recognition"]["wrong_residents"]["events"] == 1
    assert speakers["bob"]["application"]["resident_misses"]["events"] == 1
    assert speakers["bob"]["application"]["correct"]["total"] == 2
    assert speakers["bob"]["application"]["correct"]["events"] == 0
    report = summarize_assist(rows)
    assert report["reasons"] == {"queue_busy": 1, "post_stt_deadline": 1}
    assert all(user not in repr(report) for user in ("alice", "bob", "deleted"))
