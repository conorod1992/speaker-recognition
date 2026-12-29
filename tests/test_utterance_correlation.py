"""Regression tests for per-Assist-turn speaker correlation."""

from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path
import sys


def _load_correlation_module():
    module_path = (
        Path(__file__).parents[1]
        / "custom_components"
        / "speaker_recognition"
        / "correlation.py"
    )
    spec = importlib.util.spec_from_file_location(
        "speaker_recognition_integration_correlation", module_path
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _decision(module, user_id: str, sequence: int):
    return module.CorrelatedRecognition(
        user_id=user_id,
        candidate_user_id=user_id,
        confidence=0.9,
        similarity=0.9,
        margin=0.3,
        accepted=True,
        all_scores={user_id: 0.9},
        stt_entity_id="stt.speaker_recognition",
        utterance_sequence=sequence,
    )


def test_correlation_is_consumed_once() -> None:
    """A conversation turn cannot accidentally reuse a prior STT decision."""
    module = _load_correlation_module()
    decision = _decision(module, "alice", 1)

    module.set_correlated_recognition(decision)

    assert module.take_correlated_recognition() == decision
    assert module.take_correlated_recognition() is None


def test_clear_removes_inherited_or_stale_decision() -> None:
    """Starting a new STT turn clears any task-local decision left behind."""
    module = _load_correlation_module()
    module.set_correlated_recognition(_decision(module, "alice", 1))

    module.clear_correlated_recognition()

    assert module.take_correlated_recognition() is None


def test_unprepared_turn_can_only_be_consumed_once_by_the_originating_task() -> None:
    """Children inherit ContextVars even when STT had no Assist preparation."""
    from contextvars import copy_context

    module = _load_correlation_module()

    async def run(child_first):
        decision = _decision(module, "alice", 1)
        assert module.begin_stt_turn(object(), object()) is None
        module.set_correlated_recognition(decision)
        copy = copy_context()
        ready = asyncio.Event()

        async def child():
            await ready.wait()
            return module.take_correlated_recognition()

        task = asyncio.create_task(child())
        if child_first:
            ready.set()
            assert await task is None
        assert module.take_correlated_recognition() == decision
        assert copy.run(module.take_correlated_recognition) is None
        ready.set()
        assert await task is None

    asyncio.run(run(True))
    asyncio.run(run(False))


def test_concurrent_assist_tasks_keep_their_own_speaker() -> None:
    """Overlapping pipelines cannot steal one another's recognition result."""
    module = _load_correlation_module()

    async def run() -> tuple[str, str]:
        first_ready = asyncio.Event()
        second_ready = asyncio.Event()

        async def first() -> str:
            module.clear_correlated_recognition()
            module.set_correlated_recognition(_decision(module, "alice", 1))
            first_ready.set()
            await second_ready.wait()
            result = module.take_correlated_recognition()
            assert result is not None
            return result.user_id or ""

        async def second() -> str:
            await first_ready.wait()
            module.clear_correlated_recognition()
            module.set_correlated_recognition(_decision(module, "bob", 2))
            second_ready.set()
            await asyncio.sleep(0)
            result = module.take_correlated_recognition()
            assert result is not None
            return result.user_id or ""

        first_user, second_user = await asyncio.gather(first(), second())
        return first_user, second_user

    assert asyncio.run(run()) == ("alice", "bob")


def test_integration_no_longer_uses_global_last_result_cache() -> None:
    """The STT/conversation hand-off must not regress to a shared global cache."""
    root = Path(__file__).parents[1] / "custom_components" / "speaker_recognition"
    stt_source = (root / "stt.py").read_text(encoding="utf-8")
    conversation_source = (root / "conversation.py").read_text(encoding="utf-8")

    assert 'domain_data["last_result"]' not in stt_source
    assert '.get("last_result")' not in conversation_source
    assert "set_correlated_recognition" in stt_source
    assert "take_correlated_recognition" in conversation_source


def test_child_transcribers_return_only_to_their_own_pipeline() -> None:
    """Many overlapping speech providers must not swap parent identities."""
    module = _load_correlation_module()
    provider = object()

    async def pipeline(index):
        parent = asyncio.current_task()
        metadata = {"rate": 16000}
        module.prepare_assist_turn(provider, metadata)

        async def transcribe():
            turn = module.begin_stt_turn(provider, metadata)
            assert turn is not None and turn.owner() is parent
            await asyncio.sleep(0)
            module.set_correlated_recognition(_decision(module, str(index), index), turn)
            assert module.take_correlated_recognition() is None

        async def other_task():
            return module.take_correlated_recognition()

        await asyncio.create_task(transcribe())
        assert await asyncio.create_task(other_task()) is None
        result = module.take_correlated_recognition()
        assert result.user_id == str(index) and result.utterance_sequence == index
        assert module.take_correlated_recognition() is None

    async def run():
        await asyncio.gather(*(pipeline(i) for i in range(50)))

    asyncio.run(run())


def test_preparation_is_single_use_and_binds_provider_and_metadata_identity() -> None:
    module = _load_correlation_module()
    provider, metadata = object(), {"rate": 16000}

    async def try_claim(source, data):
        return module.begin_stt_turn(source, data)

    async def run():
        module.prepare_assist_turn(provider, metadata)
        assert await asyncio.create_task(try_claim(object(), metadata)) is None
        assert await asyncio.create_task(try_claim(provider, dict(metadata))) is None
        turn = await asyncio.create_task(try_claim(provider, metadata))
        assert turn is not None
        assert await asyncio.create_task(try_claim(provider, metadata)) is None
        assert module.take_correlated_recognition() is None

    asyncio.run(run())


def test_abandoned_child_cannot_attach_to_a_newer_pipeline_request() -> None:
    module = _load_correlation_module()
    provider, metadata = object(), object()

    async def run():
        started, finish = asyncio.Event(), asyncio.Event()

        async def abandoned():
            turn = module.begin_stt_turn(provider, metadata)
            started.set()
            await finish.wait()
            module.set_correlated_recognition(_decision(module, "old", 1), turn)

        module.prepare_assist_turn(provider, metadata)
        task = asyncio.create_task(abandoned())
        await started.wait()
        module.prepare_assist_turn(provider, metadata)
        turn = module.begin_stt_turn(provider, metadata)
        module.set_correlated_recognition(_decision(module, "new", 2), turn)
        finish.set()
        await task
        assert module.take_correlated_recognition().user_id == "new"
        assert module.take_correlated_recognition() is None

    asyncio.run(run())
