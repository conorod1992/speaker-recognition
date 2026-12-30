"""Contract tests for live satellite recognition diagnostics."""

from pathlib import Path

ROOT = Path(__file__).parents[1] / "custom_components" / "speaker_recognition"


def test_changed_home_assistant_modules_compile() -> None:
    """Catch syntax errors without importing Home Assistant in the test environment."""
    for filename in (
        "conversation.py",
        "correlation.py",
        "diagnostics.py",
        "enrollment.py",
        "stt.py",
        "websocket.py",
        "whisper.py",
    ):
        source = (ROOT / filename).read_text(encoding="utf-8")
        compile(source, str(ROOT / filename), "exec")


def test_live_test_is_claimed_from_selected_satellite_during_stt() -> None:
    """A live test no longer requires the Speaker Recognition Conversation proxy."""
    diagnostics_source = (ROOT / "diagnostics.py").read_text(encoding="utf-8")
    stt_source = (ROOT / "stt.py").read_text(encoding="utf-8")
    websocket_source = (ROOT / "websocket.py").read_text(encoding="utf-8")

    assert "claim_live_test_turn" in stt_source
    assert "record_live_test_result" in stt_source
    assert "hass.states.get(session.satellite_id)" in diagnostics_source
    assert 'state.state != "listening"' in diagnostics_source
    assert "armed_after" in diagnostics_source
    assert "provisional_sequences" in diagnostics_source
    assert "_satellite_pipeline_task" in diagnostics_source
    assert '"source_confirmed": confirmed' in diagnostics_source
    assert 'f"{DOMAIN}/start_live_test"' in websocket_source
    assert "start_conversation" not in websocket_source.split(
        "def websocket_start_live_test", 1
    )[1].split("def websocket_commit_enrollment", 1)[0]


def test_turn_correlation_exposes_real_latency_breakdown() -> None:
    """Diagnostics distinguish recognition duration from actual Assist delay."""
    correlation_source = (ROOT / "correlation.py").read_text(encoding="utf-8")
    stt_source = (ROOT / "stt.py").read_text(encoding="utf-8")
    diagnostics_source = (ROOT / "diagnostics.py").read_text(encoding="utf-8")

    for field in (
        "stt_seconds",
        "recognition_seconds",
        "preparation_seconds",
        "added_latency_seconds",
        "audio_seconds",
    ):
        assert field in correlation_source
        assert field in diagnostics_source

    assert "recognition_completed_at - stt_completed_at" in stt_source
    assert "max(0.0" in stt_source


def test_live_test_exposes_whispering_independently_of_speaker_identity() -> None:
    """A rejected/unknown speaker can still produce a generic whisper result."""
    correlation_source = (ROOT / "correlation.py").read_text(encoding="utf-8")
    diagnostics_source = (ROOT / "diagnostics.py").read_text(encoding="utf-8")
    stt_source = (ROOT / "stt.py").read_text(encoding="utf-8")
    whisper_source = (ROOT / "whisper.py").read_text(encoding="utf-8")
    panel = (ROOT / "www" / "speaker-recognition-enhancement-panel.js").read_text(
        encoding="utf-8"
    )

    for field in ("whispering", "whisper_score", "whisper_available"):
        assert field in correlation_source
        assert field in diagnostics_source
        assert field in stt_source

    assert "schedule_whisper_analysis" in stt_source
    assert "detect_whisper" in diagnostics_source
    assert "async_create_background_task" in diagnostics_source
    assert "speaker_recognition_whisper_detected" in diagnostics_source
    assert '"whispering": correlated.whispering' in stt_source
    assert '"whispering": recognition.whispering' in diagnostics_source
    assert 'data-key="whisper"' in panel
    assert 't("Whisper detection")' in panel
    assert 'result.whispering ? "Yes" : "No"' in panel

    for field in (
        "spectral_flatness",
        "spectral_centroid_hz",
        "low_frequency_ratio",
        "high_frequency_ratio",
        "voicing_score",
        "spectral_score",
    ):
        assert field in whisper_source

    assert "whisper_results" in diagnostics_source
    assert '"whisper_diagnostics"' in diagnostics_source
    assert "_whisperDetails" in panel
    assert "Voicing evidence" in panel
    assert "Spectral evidence" in panel
    assert "Spectral flatness" in panel
    assert "Spectral centroid" in panel


def test_frontend_explains_live_test_in_plain_language() -> None:
    """The panel keeps realistic testing clear while hiding raw metrics by default."""
    panel = (ROOT / "www" / "speaker-recognition-enhancement-panel.js").read_text(encoding="utf-8")
    assert "Test a satellite" in panel
    assert "Start test" in panel
    assert "A normal Assist request will run" in panel
    assert "Waiting for source confirmation" in panel
    assert "appliedOutcome" in panel
    assert "renderDetails" in panel
    assert "{delay} added to Assist" in panel
