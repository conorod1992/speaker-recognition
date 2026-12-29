"""Contract coverage for threshold guidance and manual application."""

from pathlib import Path

ROOT = Path(__file__).parents[1] / "custom_components" / "speaker_recognition"


def test_websocket_exposes_analysis_and_manual_apply() -> None:
    source = (ROOT / "websocket.py").read_text(encoding="utf-8")

    assert 'f"{DOMAIN}/calibration_analysis"' in source
    assert 'f"{DOMAIN}/apply_recommended_threshold"' in source
    worker = (ROOT / "calibration_runtime.py").read_text(encoding="utf-8")
    assert "await hass.async_add_executor_job(_calculate, inputs, records)" in worker
    assert "analyze_thresholds(scoped, threshold, policy)" in worker
    assert source.count("await async_calibration(hass, applying=True") == 2
    assert "options[CONF_MIN_CONFIDENCE] = float(recommendation)" in source
    assert '"insufficient_evidence"' in source
    assert "vol.Required(\"entry_id\")" in source


def test_frontend_requires_explicit_apply_and_explains_limitations() -> None:
    frontend = (ROOT / "frontend.py").read_text(encoding="utf-8")
    settings_panel = (
        ROOT / "www" / "speaker-recognition-settings-panel.js"
    ).read_text(encoding="utf-8")
    calibration_panel = (
        ROOT / "www" / "speaker-recognition-calibration-panel.js"
    ).read_text(encoding="utf-8")

    assert 'PANEL_ELEMENT = "speaker-recognition-settings-panel"' in frontend
    assert "speaker-recognition-settings-panel.js" in frontend
    assert 'import "./speaker-recognition-enhancement-panel.js"' in settings_panel
    tests = (ROOT / "www" / "speaker-recognition-enhancement-panel.js").read_text(encoding="utf-8")
    assert 'import "./speaker-recognition-calibration-panel.js"' in tests
    assert "No better setting verified" in calibration_panel
    assert "False accepts are unmeasured" in calibration_panel
    assert "Apply recommendation" in calibration_panel
    assert "apply_recommended_threshold" in calibration_panel
    assert "Some misses happened before Assist checked identity" in calibration_panel
    assert "Wrong-person matches are weighted more heavily" in calibration_panel
    assert "Compare on the same later recordings" in calibration_panel


def test_changed_python_modules_compile() -> None:
    for name in ("calibration.py", "telemetry.py", "websocket.py", "frontend.py"):
        source = (ROOT / name).read_text(encoding="utf-8")
        compile(source, str(ROOT / name), "exec")
