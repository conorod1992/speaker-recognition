"""Concurrency regressions for STT audio fan-out."""

import asyncio
import importlib.util
from pathlib import Path

import pytest


def _load_stream_module():
    module_path = (
        Path(__file__).parents[1]
        / "custom_components"
        / "speaker_recognition"
        / "stream.py"
    )
    spec = importlib.util.spec_from_file_location(
        "speaker_recognition_integration_stream", module_path
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.asyncio
async def test_recognition_overlaps_wrapped_stt_completion() -> None:
    """Recognition starts at incoming EOF while STT is still finalizing."""
    stream_module = _load_stream_module()
    recognition_started = asyncio.Event()
    allow_stt_to_finish = asyncio.Event()

    async def incoming_stream():
        yield b"first"
        yield b"second"

    async def stt_handler(stream):
        received = [chunk async for chunk in stream]
        assert received == [b"first", b"second"]
        await allow_stt_to_finish.wait()
        return "original transcription"

    async def recognition_handler(audio: bytes):
        assert audio == b"firstsecond"
        recognition_started.set()
        return "speaker"

    processing = asyncio.create_task(
        stream_module.async_process_buffered_stream(
            incoming_stream(), stt_handler, recognition_handler
        )
    )

    await asyncio.wait_for(recognition_started.wait(), timeout=1)
    assert not processing.done()
    allow_stt_to_finish.set()
    assert await processing == ("original transcription", "speaker")


@pytest.mark.asyncio
@pytest.mark.parametrize("final_result", [None, "   "])
async def test_failed_or_blank_after_eof_returns_before_recognition_cleanup(final_result):
    module = _load_stream_module()
    started, cancelled = asyncio.Event(), asyncio.Event()
    release, finished = asyncio.Event(), asyncio.Event()
    deadlines = []

    async def stream():
        yield b"quiet"

    async def transcribe(chunks):
        assert [chunk async for chunk in chunks] == [b"quiet"]
        await started.wait()
        return final_result

    async def recognize(audio):
        started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            cancelled.set()
            await release.wait()
            finished.set()
            return "late match"

    try:
        result = await asyncio.wait_for(
            module.async_process_buffered_stream(
                stream(), transcribe, recognize,
                recognition_wait_seconds=60,
                accept_final_result=lambda text: bool((text or "").strip()),
                on_recognition_timeout=lambda: deadlines.append(True),
            ),
            timeout=1,
        )
        assert result == (final_result, None)
        assert not deadlines
        await asyncio.wait_for(cancelled.wait(), timeout=1)
        assert not finished.is_set()
    finally:
        release.set()
    await asyncio.wait_for(finished.wait(), timeout=1)


@pytest.mark.asyncio
async def test_recognition_failure_preserves_stt_result() -> None:
    """Unexpected speaker failures cannot break a completed transcription."""
    stream_module = _load_stream_module()

    async def incoming_stream():
        yield b"audio"

    async def stt_handler(stream):
        async for _chunk in stream:
            pass
        return "transcription"

    async def recognition_handler(audio: bytes):
        del audio
        raise RuntimeError("backend unavailable")

    result = await stream_module.async_process_buffered_stream(
        incoming_stream(), stt_handler, recognition_handler
    )

    assert result == ("transcription", None)


@pytest.mark.asyncio
@pytest.mark.parametrize("early_return", [False, True])
async def test_recognition_deadline_returns_stt_before_late_result(early_return) -> None:
    stream_module = _load_stream_module()
    started = asyncio.Event()
    cancelled = asyncio.Event()
    finish_cleanup = asyncio.Event()
    finished = asyncio.Event()
    timeouts = []

    async def incoming_stream():
        yield b"audio"

    async def stt_handler(stream):
        if early_return:
            async for chunk in stream:
                assert chunk == b"audio"
                break
            assert not started.is_set()
            return "transcription"
        assert [chunk async for chunk in stream] == [b"audio"]
        await started.wait()
        return "transcription"

    async def recognition_handler(audio):
        started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            cancelled.set()
            await finish_cleanup.wait()
            finished.set()
            return "late speaker"

    result = await asyncio.wait_for(
        stream_module.async_process_buffered_stream(
            incoming_stream(), stt_handler, recognition_handler,
            recognition_wait_seconds=0.01,
            on_recognition_timeout=lambda: timeouts.append(True),
            accept_early_return=lambda result: result == "transcription",
        ),
        timeout=1,
    )
    assert result == ("transcription", None)
    assert timeouts == [True]
    await asyncio.wait_for(cancelled.wait(), timeout=1)
    finish_cleanup.set()
    await asyncio.wait_for(finished.wait(), timeout=1)


@pytest.mark.asyncio
async def test_oversized_audio_is_forwarded_but_not_recognized(monkeypatch) -> None:
    """Buffer overflow must fail open for STT without retaining the utterance."""
    stream_module = _load_stream_module()
    monkeypatch.setattr(stream_module, "MAX_RECOGNITION_BUFFER_BYTES", 8)
    recognition_called = False

    async def incoming_stream():
        yield b"123456"
        yield b"7890"

    async def stt_handler(stream):
        received = [chunk async for chunk in stream]
        assert received == [b"123456", b"7890"]
        return "transcription"

    async def recognition_handler(audio: bytes):
        nonlocal recognition_called
        recognition_called = True
        return audio

    result = await stream_module.async_process_buffered_stream(
        incoming_stream(), stt_handler, recognition_handler
    )

    assert result == ("transcription", None)
    assert recognition_called is False


@pytest.mark.asyncio
async def test_early_return_without_acceptance_skips_recognition() -> None:
    """Without a caller decision, audio read before an early return is ignored."""
    stream_module = _load_stream_module()
    recognition_called = False

    async def incoming_stream():
        yield b"first"
        yield b"second"

    async def stt_handler(stream):
        async for _chunk in stream:
            break
        return "transcription"

    async def recognition_handler(audio: bytes):
        nonlocal recognition_called
        recognition_called = True
        return audio

    result = await stream_module.async_process_buffered_stream(
        incoming_stream(), stt_handler, recognition_handler
    )

    assert result == ("transcription", None)
    assert recognition_called is False


@pytest.mark.asyncio
async def test_accepted_early_return_recognizes_audio_read_by_provider() -> None:
    """A provider that ends the utterance itself still gets speaker recognition."""
    stream_module = _load_stream_module()
    checked_results = []

    async def incoming_stream():
        yield b"first"
        yield b"second"
        yield b"never-read"

    async def stt_handler(stream):
        received = []
        async for chunk in stream:
            received.append(chunk)
            if len(received) == 2:
                break
        return "transcription"

    async def recognition_handler(audio: bytes):
        return audio

    def accept_early_return(stt_result) -> bool:
        checked_results.append(stt_result)
        return True

    result = await stream_module.async_process_buffered_stream(
        incoming_stream(),
        stt_handler,
        recognition_handler,
        accept_early_return=accept_early_return,
    )

    assert result == ("transcription", b"firstsecond")
    assert checked_results == ["transcription"]


@pytest.mark.asyncio
async def test_rejected_early_return_skips_recognition() -> None:
    """A failed early return never feeds a fragment to recognition."""
    stream_module = _load_stream_module()
    recognition_called = False

    async def incoming_stream():
        yield b"fragment"
        yield b"rest"

    async def stt_handler(stream):
        async for _chunk in stream:
            break
        return "error"

    async def recognition_handler(audio: bytes):
        nonlocal recognition_called
        recognition_called = True
        return audio

    result = await stream_module.async_process_buffered_stream(
        incoming_stream(),
        stt_handler,
        recognition_handler,
        accept_early_return=lambda stt_result: stt_result != "error",
    )

    assert result == ("error", None)
    assert recognition_called is False


@pytest.mark.asyncio
async def test_failing_early_return_check_preserves_stt_result() -> None:
    """An exception in the acceptance check skips recognition, never STT."""
    stream_module = _load_stream_module()

    async def incoming_stream():
        yield b"audio"
        yield b"rest"

    async def stt_handler(stream):
        async for _chunk in stream:
            break
        return "transcription"

    async def recognition_handler(audio: bytes):
        return audio

    def accept_early_return(stt_result) -> bool:
        raise RuntimeError("broken check")

    result = await stream_module.async_process_buffered_stream(
        incoming_stream(),
        stt_handler,
        recognition_handler,
        accept_early_return=accept_early_return,
    )

    assert result == ("transcription", None)


@pytest.mark.asyncio
async def test_acceptance_check_is_not_consulted_after_full_consumption() -> None:
    """Fully consumed input keeps recognition overlapping STT completion."""
    stream_module = _load_stream_module()

    async def incoming_stream():
        yield b"audio"

    async def stt_handler(stream):
        assert [chunk async for chunk in stream] == [b"audio"]
        return "transcription"

    async def recognition_handler(audio: bytes):
        return audio

    def accept_early_return(stt_result) -> bool:
        raise AssertionError("only consulted for an early return")

    result = await stream_module.async_process_buffered_stream(
        incoming_stream(),
        stt_handler,
        recognition_handler,
        accept_early_return=accept_early_return,
    )

    assert result == ("transcription", b"audio")
