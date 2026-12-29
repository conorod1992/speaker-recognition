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
    results = (ROOT / "www" / "speaker-recognition-results.js").read_text(encoding="utf-8")
    assert "data-review-play" in results
    assert '<details class="decisionDiagnostics"' in results
    assert "data-review-ignore" in results
    assert "speaker_recognition/review_dismiss" in source
    assert "speaker_recognition/review_dismiss_all" in source
    assert "decision_ids: ids" in source
    assert 'id="retentionNotice"' in source
    assert "Audio retention is off" in source


def test_review_header_actions_are_scoped_to_the_current_page() -> None:
    source = (ROOT / "www" / "speaker-recognition-calibration-panel.js").read_text(encoding="utf-8")
    assert 'id="ignorePage"' in source
    assert 'on("ignorePage", () => this._dismissAllReviews())' in source
    assert 'this._visibleDecisions().filter(item => !item.feedback)' in source
    assert 'this._showReviewed ? "reviewed" : "pending"' in source


def test_review_feedback_supports_not_enrolled_ground_truth() -> None:
    websocket = (ROOT / "review_audio_websocket.py").read_text(encoding="utf-8")
    frontend = (
        ROOT / "www" / "speaker-recognition-results.js"
    ).read_text(encoding="utf-8")

    assert 'vol.Optional("actual_user_id"): vol.Any(str, None)' in websocket
    assert 'feedback == "missed_speaker"' in websocket
    assert 'feedback == "correct"' in websocket
    assert "__unknown__" in frontend
    assert "Unenrolled guest" in frontend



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
    assert 'data-scope="reviewed"' in frontend
    assert 'data-scope="pending"' in frontend

def test_review_audio_python_modules_compile() -> None:
    for name in ("telemetry.py", "review_audio_websocket.py"):
        path = ROOT / name
        compile(path.read_text(encoding="utf-8"), str(path), "exec")
