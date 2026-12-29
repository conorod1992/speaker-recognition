"""Contract coverage for the ten-item playable calibration review queue."""

from pathlib import Path

ROOT = Path(__file__).parents[1] / "custom_components" / "speaker_recognition"


def test_review_audio_is_separate_bounded_and_does_not_pollute_decision_schema() -> None:
    source = (ROOT / "telemetry.py").read_text(encoding="utf-8")
    record_schema = source.split("class DecisionRecord:", 1)[1].split(
        "class DecisionHistory:", 1
    )[0]

    assert '_AUDIO_STORAGE_KEY = f"{DOMAIN}.decision_review_audio"' in source
    assert "_MAX_REVIEW_AUDIO = 10" in source
    assert "_MAX_REVIEW_AUDIO_SECONDS = 30" in source
    assert "self._review_audio = self._review_audio[-self._retention.max_clips:]" in source
    assert "def review_recent" in source
    assert 'copy["has_audio"]' in source
    assert "pcm_base64" not in record_schema
    assert "audio_data" not in record_schema
    assert "transcript" not in record_schema


def test_review_audio_is_captured_from_the_existing_correlated_pcm_cache() -> None:
    source = (ROOT / "telemetry.py").read_text(encoding="utf-8")

    assert 'get("utterance_audio")' in source
    assert "def _capture_review_audio" in source
    assert "self._capture_review_audio(item)" in source
    assert "self._capture_review_audio(existing)" in source
    assert "base64.b64encode(bounded_pcm)" in source


def test_review_websocket_exposes_only_ten_decisions_and_lazy_audio() -> None:
    source = (ROOT / "review_audio_websocket.py").read_text(encoding="utf-8")

    assert "_REVIEW_PAGE_SIZE = 10" in (ROOT / "telemetry.py").read_text(encoding="utf-8")
    assert 'f"{DOMAIN}/review_decisions"' in source
    assert 'history.review_page(msg["scope"], msg.get("after"))' in source
    assert 'f"{DOMAIN}/decision_audio"' in source
    assert "history.review_audio_for_decision" in source
    assert '"audio_expired"' in source
    assert 'f"{DOMAIN}/review_feedback"' in source
    assert "websocket_review_feedback" in source
    assert 'f"{DOMAIN}/review_dismiss"' in source
    assert 'f"{DOMAIN}/review_dismiss_all"' in source


def test_calibration_ui_defaults_to_listen_decide_and_hides_diagnostics() -> None:
    source = (
        ROOT / "www" / "speaker-recognition-calibration-panel.js"
    ).read_text(encoding="utf-8")

    assert 'type: "speaker_recognition/review_decisions"' in source
    assert 'type: "speaker_recognition/decision_audio"' in source
    assert "▶ Play recording" in source
    assert "<summary>Technical details</summary>" in source
    panel = (ROOT / "www" / "speaker-recognition-panel.js").read_text(encoding="utf-8")
    assert "Correctly unknown" in panel
    assert "Someone not enrolled" in panel
    assert "Ignore" in panel
    assert "Ignore all" in source
    assert "speaker_recognition/review_dismiss" in source
    assert "speaker_recognition/review_dismiss_all" in source
    assert "Review the latest recognition results" in source
    assert "retention?.max_clips ?? 10" in source
    assert "Audio retention is off" in source


def test_review_header_actions_are_bound_after_the_header_is_rendered() -> None:
    source = (
        ROOT / "www" / "speaker-recognition-calibration-panel.js"
    ).read_text(encoding="utf-8")

    render_position = source.index('actions.innerHTML =')
    bind_method_position = source.index("  _bindCalibrationEvents() {")
    ignore_binding_position = source.index(
        'this.shadowRoot.getElementById("ignoreAllReviewsBtn")',
        bind_method_position,
    )
    toggle_binding_position = source.index(
        'this.shadowRoot.getElementById("toggleReviewedBtn")',
        bind_method_position,
    )

    assert render_position < bind_method_position
    assert ignore_binding_position > bind_method_position
    assert toggle_binding_position > bind_method_position
    assert source.count(
        'this.shadowRoot.getElementById("ignoreAllReviewsBtn")'
    ) == 1


def test_review_feedback_supports_not_enrolled_ground_truth() -> None:
    websocket = (ROOT / "review_audio_websocket.py").read_text(encoding="utf-8")
    frontend = (
        ROOT / "www" / "speaker-recognition-panel.js"
    ).read_text(encoding="utf-8")

    assert 'vol.Optional("actual_user_id"): vol.Any(str, None)' in websocket
    assert 'feedback == "missed_speaker"' in websocket
    assert 'feedback == "correct"' in websocket
    assert "__unknown__" in frontend
    assert "Someone not enrolled" in frontend



def test_review_queue_can_hide_dismissed_results_without_losing_reviewed_history() -> None:
    source = (ROOT / "telemetry.py").read_text(encoding="utf-8")
    frontend = (
        ROOT / "www" / "speaker-recognition-calibration-panel.js"
    ).read_text(encoding="utf-8")

    assert 'if item.get("review_dismissed"):' in source
    assert "def dismiss_review" in source
    assert "def dismiss_pending_reviews" in source
    assert 'item["review_dismissed"] = True' in source
    assert "this._showReviewed = false" in frontend
    assert 'allDecisions.filter(item => !item.feedback)' in frontend
    assert "Show reviewed" in frontend

def test_review_audio_python_modules_compile() -> None:
    for name in ("telemetry.py", "review_audio_websocket.py"):
        path = ROOT / name
        compile(path.read_text(encoding="utf-8"), str(path), "exec")
