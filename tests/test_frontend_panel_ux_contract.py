"""Cross-module panel contracts. Interaction tests live in tests_frontend."""

from pathlib import Path
import re

WWW = Path(__file__).parents[1] / "custom_components" / "speaker_recognition" / "www"


def _source(module: str) -> str:
    return (WWW / f"speaker-recognition-{module}.js").read_text(encoding="utf-8")


def test_registered_module_loads_production_views_without_patching_prototypes() -> None:
    seen = set()
    remaining = ["settings-panel"]
    while remaining:
        module = remaining.pop()
        if module in seen:
            continue
        seen.add(module)
        source = _source(module)
        assert ".prototype." not in source
        assert "_cardByHeading" not in source
        remaining.extend(re.findall(r'import .*?"\./speaker-recognition-([a-z-]+)\.js"', source))
    assert {"panel", "voices", "results", "calibration-panel", "enhancement-panel",
            "styles", "view", "locales"} <= seen
    assert "evaluation-panel" not in seen


def test_panel_renders_only_the_selected_task_with_stable_keys() -> None:
    source = _source("panel")
    for section in ("enrollment", "calibration", "recognition", "settings"):
        assert f'case "{section}"' in source
    assert 'role="tablist"' in source
    assert 'role="tabpanel"' in source
    assert 'active === key ? content : ""' in source
    assert "data-decision-id" in _source("results")
    assert "data-key" in _source("voices")
    assert "aria-current" in _source("voices")


def test_panel_uses_available_width_and_accessible_interaction_states() -> None:
    styles = _source("styles")
    assert "@container speaker-panel" in styles
    assert ":focus-visible" in styles
    assert "min-height: 44px" in styles
    assert "button:disabled" in styles
    assert ".message.good" in styles
    assert ".message.warning" in styles
    assert ":host([dark])" in styles


def test_browser_recording_is_bounded_and_controls_survive_navigation() -> None:
    panel = _source("panel")
    assert "setTimeout(() => this._stopRecording(), 30000)" in panel
    assert "clearTimeout(this._recordingStopTimer)" in panel
    assert "this._recordingStopTimer = null" in panel
    assert 'id="stopBtn"' in panel and "cancelRecordingBtn" in panel
    assert '<meter id="level"' in panel
    assert 'role="status"' in panel
    assert 'role="alert"' in panel
    assert 'id="capture"' in panel


def test_setup_readiness_uses_both_proxies_and_confirmed_satellite() -> None:
    panel = _source("settings-panel")
    assert "test?.conversation_checked && test.source_confirmed && currentPolicy" in panel
    assert "test.identity_applied || personalized" in panel
    assert 'test.identity_blocked_reason === "personalization_only" && test.signed_in_context === false' in panel
    assert "test.user_id === test.expected_user_id" in panel
    assert "/config/voice-assistants" in panel
    assert 'data-field="min_confidence"' in panel
    assert 'data-field="acceptance_thresholds.min_margin"' in panel
    assert 'data-field="acceptance_thresholds.min_similarity"' in panel
    assert '<details class="advancedSettings"' in panel
