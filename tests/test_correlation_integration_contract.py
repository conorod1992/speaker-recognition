"""Integration-contract checks for correlated speaker decisions."""

from pathlib import Path


def test_correlated_decision_carries_stt_turn_identity() -> None:
    """Correlation state retains the STT proxy and utterance sequence."""
    root = Path(__file__).parents[1] / "custom_components" / "speaker_recognition"
    source = (root / "correlation.py").read_text(encoding="utf-8")

    assert "stt_entity_id: str | None" in source
    assert "utterance_sequence: int" in source


def test_conversation_preserves_context_without_logging_identity() -> None:
    """The consumer joins task-local recognition with device/satellite metadata."""
    root = Path(__file__).parents[1] / "custom_components" / "speaker_recognition"
    source = (root / "conversation.py").read_text(encoding="utf-8")

    assert "user_input.device_id" in source
    assert "user_input.satellite_id" in source
    assert "speaker_data.utterance_sequence" in source
    import ast

    for filename in ("stt.py", "conversation.py"):
        tree = ast.parse((root / filename).read_text(encoding="utf-8"))
        for call in ast.walk(tree):
            if isinstance(call, ast.Call) and ast.unparse(call.func).startswith("_LOGGER."):
                assert not any(isinstance(node, ast.Attribute) and
                               node.attr in ("user_id", "candidate_user_id", "all_scores")
                               for node in ast.walk(call))
