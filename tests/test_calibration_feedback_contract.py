"""Contract coverage for calibration telemetry, review and feedback."""

import ast
from pathlib import Path

ROOT = Path(__file__).parents[1] / "custom_components" / "speaker_recognition"


def test_history_is_bounded_persistent_and_privacy_preserving() -> None:
    """Decision metadata stays small and never embeds spoken content."""
    source = (ROOT / "telemetry.py").read_text(encoding="utf-8")
    record = next(node for node in ast.parse(source).body
                  if isinstance(node, ast.ClassDef) and node.name == "DecisionRecord")
    record_schema = {node.target.id for node in record.body
                     if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)}

    assert "_MAX_DECISIONS = 200" in source
    assert "async_delay_save" in source
    assert 'f"{DOMAIN}.decision_history"' in source
    assert "recognition_seconds" in record_schema
    assert "added_latency_seconds" in record_schema
    assert "satellite_id" in record_schema
    assert "utterance_sequence" in record_schema
    assert "stt_entity_id" in record_schema
    assert "signed_in_context" in record_schema
    assert record_schema.isdisjoint({"transcript", "text", "audio_data", "pcm_audio"})


def test_stt_turns_are_recorded_without_requiring_conversation_proxy() -> None:
    """Every normal SR STT result feeds calibration history directly."""
    init_source = (ROOT / "__init__.py").read_text(encoding="utf-8")
    telemetry_source = (ROOT / "telemetry.py").read_text(encoding="utf-8")

    assert '"speaker_recognition_detected"' in init_source
    assert "history.record_event" in init_source
    assert "def record_event" in telemetry_source
    assert "_find_turn" in telemetry_source
    assert "utterance_sequence" in telemetry_source
    assert "stt_entity_id" in telemetry_source


def test_enrollment_turns_are_excluded_from_stt_calibration_history() -> None:
    """Prompted enrollment phrases never appear as normal calibration decisions."""
    init_source = (ROOT / "__init__.py").read_text(encoding="utf-8")
    enrollment_source = (ROOT / "enrollment.py").read_text(encoding="utf-8")

    stt = (ROOT / "stt.py").read_text(encoding="utf-8")
    assert "session.awaiting_conversation" in enrollment_source
    prompt = stt.rsplit("if enrollment_turn_claimed:", 1)[1].split("if live_test_claimed:", 1)[0]
    assert "set_correlated_recognition(correlated, turn)" in prompt
    assert "return result" in prompt
    assert "self.hass.bus.async_fire(" not in prompt
    assert '"calibration_excluded_utterances"' in init_source
    assert "excluded.discard(sequence)" in init_source
    assert "history.record_event" in init_source


def test_conversation_proxy_enriches_instead_of_duplicating_stt_record() -> None:
    """Conversation context evaluation updates the already-recorded STT turn."""
    telemetry_source = (ROOT / "telemetry.py").read_text(encoding="utf-8")
    conversation_source = (ROOT / "conversation.py").read_text(encoding="utf-8")

    assert "existing = self._find_turn" in telemetry_source
    assert '"identity_eligible": identity_eligible' in telemetry_source
    assert '"threshold": threshold' in telemetry_source
    assert "history.record(" in conversation_source


def test_legacy_feedback_api_remains_registered_for_compatibility() -> None:
    """Existing clients can still use the original history and feedback WebSockets."""
    source = (ROOT / "websocket.py").read_text(encoding="utf-8")

    assert '"wrong_speaker"' in source
    assert '"missed_speaker"' in source
    assert "await async_save_decision_feedback(hass, connection, msg)" in source
    assert 'f"{DOMAIN}/decision_history"' in source
    assert 'f"{DOMAIN}/decision_feedback"' in source


def test_frontend_uses_paged_review_api_instead_of_legacy_history() -> None:
    base = (ROOT / "www" / "speaker-recognition-panel.js").read_text(encoding="utf-8")
    review = (ROOT / "www" / "speaker-recognition-calibration-panel.js").read_text(encoding="utf-8")
    assert "speaker_recognition/decision_feedback" not in base
    assert "speaker_recognition/decision_history" not in base
    for route in ("review_decisions", "decision_audio", "review_feedback", "review_undo_feedback"):
        assert f'speaker_recognition/{route}"' in review
    assert "next_cursor" in review
    assert "pending_count" in review


def test_changed_ha_modules_compile() -> None:
    """Catch Python syntax errors in HA files excluded from the backend lint target."""
    for name in (
        "__init__.py",
        "conversation.py",
        "enrollment.py",
        "telemetry.py",
        "websocket.py",
        "review_audio_websocket.py",
    ):
        source = (ROOT / name).read_text(encoding="utf-8")
        compile(source, str(ROOT / name), "exec")
