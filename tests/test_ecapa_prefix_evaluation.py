"""Regression coverage for ECAPA early-audio duration experiments."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).parents[1]
INTEGRATION = ROOT / "custom_components" / "speaker_recognition"


def _analysis_module():
    path = INTEGRATION / "live_evaluation_analysis.py"
    spec = importlib.util.spec_from_file_location("prefix_evaluation_analysis_test", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _engine(score: float, *, backend: float = 0.2, effective: float = 0.0) -> dict:
    return {
        "engine_id": "ecapa_tdnn",
        "profile_signature": "revision1",
        "candidate_user_id": "alice",
        "similarity": score,
        "margin": None,
        "all_scores": {"alice": score},
        "backend_processing_seconds": backend,
        "call_seconds": backend + 0.02,
        "effective_added_latency_seconds": effective,
        "effective_added_latency_upper_bound": False,
    }


def _authoritative(score: float) -> dict:
    return {
        **_engine(score, backend=0.1),
        "engine_id": "resemblyzer",
    }


def test_prefix_analysis_uses_same_explicit_ground_truth() -> None:
    """A short ECAPA view can win or lose independently without defining truth."""
    module = _analysis_module()
    records = [
        {
            "trial_id": "first", "audio_seconds": 2.8,
            "actual_user_id": "alice",
            "authoritative": _authoritative(0.8),
            "shadow": _engine(0.8),
            "shadow_prefixes": {
                "1.0": _engine(0.15),
                "1.5": _engine(0.65),
                "2.0": _engine(0.75),
            },
        },
        {
            "trial_id": "second", "audio_seconds": 2.1,
            "actual_user_id": None,
            "authoritative": _authoritative(0.8),
            "shadow": _engine(0.2),
            "shadow_prefixes": {
                "1.0": _engine(0.7),
                "1.5": _engine(0.2),
                "2.0": _engine(0.2),
            },
        },
    ]

    result = module.analyze_live_evaluation(records)

    assert result["trial_count"] == 2
    assert result["shadow_prefixes"]["1.0"]["trials"] == 2
    assert result["shadow_prefixes"]["1.5"]["trials"] == 2
    assert result["shadow_prefixes"]["2.0"]["trials"] == 2
    assert result["shadow_prefixes"]["1.5"]["correct"] == 2
    assert result["shadow_prefixes"]["2.0"]["correct"] == 2


def test_short_utterances_are_excluded_only_from_unavailable_prefixes() -> None:
    """A 1-second-capable turn still contributes when 1.5/2 seconds are unavailable."""
    module = _analysis_module()
    record = {
        "trial_id": "short", "audio_seconds": 1.1,
        "actual_user_id": "alice",
        "authoritative": _authoritative(0.8),
        "shadow": _engine(0.8),
        "shadow_prefixes": {"1.0": _engine(0.7)},
    }

    result = module.analyze_live_evaluation([record])

    assert result["shadow_prefixes"]["1.0"]["trials"] == 1
    assert result["shadow_prefixes"]["1.5"] is None
    assert result["shadow_prefixes"]["2.0"] is None
    assert result["shadow"]["trials"] == 1


def test_prefix_and_full_comparisons_require_identical_turns_and_versions():
    module = _analysis_module()
    base = {
        "trial_id": "a", "audio_seconds": 1.4, "actual_user_id": "alice",
        "authoritative": _authoritative(.9), "shadow": _engine(.8),
        "shadow_prefixes": {"1.0": _engine(.6), "1.5": _engine(.5)},
    }
    guest = dict(base, trial_id="b", actual_user_id=None, audio_seconds=2.2,
                 shadow_prefixes={
                     "1.0": dict(_engine(.9), profile_signature="other"),
                     "1.5": dict(_engine(.9), all_scores={"alice": .9, "bob": .7}),
                     "2.0": _engine(.9),
                 })
    records = [
        base, guest, dict(base),  # duplicate trial ID
        dict(base, trial_id="old", authoritative=dict(_authoritative(.7), profile_signature=None)),
        dict(base, trial_id="mismatch", shadow=dict(_engine(.7), profile_signature="other")),
        dict(base, trial_id="wrong_engine", shadow=_authoritative(.7)),
        dict(base, trial_id="roster", shadow=dict(_engine(.7), all_scores={"alice": .7, "bob": .5})),
        dict(base, trial_id="missing", actual_user_id="unknown"),
        dict(base, trial_id="bad", shadow=_engine(float("nan"))),
        dict(base, trial_id="bad_time", shadow=dict(_engine(.7), call_seconds=None)),
        {key: value for key, value in dict(base, trial_id="unlabelled").items() if key != "actual_user_id"},
        dict(base, trial_id="newer", authoritative=dict(_authoritative(.9), profile_signature="other"),
             shadow=dict(_engine(.8), profile_signature="other")),
    ]
    scope = module.EvaluationScope("resemblyzer", "ecapa_tdnn", "revision1", frozenset({"alice"}))
    result = module.analyze_live_evaluation(records, scope)
    assert result["trial_count"] == 2
    assert result["saved_trial_count"] == len(records)
    assert result["excluded_trial_count"] == len(records) - 2
    assert result["authoritative"]["latency_kind"] == "measured"
    assert result["shadow"]["latency_kind"] == "projected"
    assert result["shadow_prefixes"]["1.5"] is None
    for key, known in (("1.0", 1), ("2.0", 0)):
        prefix = result["shadow_prefixes"][key]
        assert prefix["latency_kind"] == "projected"
        for summary in (prefix, prefix["paired_authoritative"], prefix["paired_full"]):
            assert summary["trials"] == 1
            assert summary["known_trials"] == known
    assert module.analyze_live_evaluation(records)["trial_count"] == 1


def test_live_evaluator_uses_fixed_prefixes_and_projects_early_start_latency() -> None:
    source = (INTEGRATION / "live_evaluation.py").read_text(encoding="utf-8")

    assert "PREFIX_DURATIONS_SECONDS = (1.0, 1.5, 2.0)" in source
    assert "def _prefix_pcm" in source
    assert 'current["shadow_prefixes"] = prefixes' in source
    assert "prefix_seconds + call_seconds - stt_seconds" in source
    assert 'engine["projected_early_start"] = True' in source
    assert "await _score(pcm_audio)" in source


def test_evaluation_ui_surfaces_duration_table_and_per_turn_prefix_diagnostics() -> None:
    frontend = (
        INTEGRATION / "www" / "speaker-recognition-evaluation-panel.js"
    ).read_text(encoding="utf-8")

    assert "{shadow} audio-length experiment" in frontend
    assert "Eligible labelled trials" in frontend
    assert '["1.0", "1.5", "2.0"]' in frontend
    assert "prefix.paired_full" in frontend
    assert "prefix.paired_authoritative" in frontend
    assert "2.5 s" not in frontend
    assert "Projected Assist latency" in frontend
    assert "same labelled turns" in frontend
    assert "{shadow} early-audio diagnostics" in frontend


def test_updated_evaluation_modules_compile() -> None:
    for name in ("live_evaluation.py", "live_evaluation_analysis.py"):
        path = INTEGRATION / name
        compile(path.read_text(encoding="utf-8"), str(path), "exec")
