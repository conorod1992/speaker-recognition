"""Race-safe audio stream fan-out for STT and speaker recognition."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterable, Awaitable, Callable
import logging
from typing import TypeVar

_LOGGER = logging.getLogger(__name__)

SttResultT = TypeVar("SttResultT")
RecognitionResultT = TypeVar("RecognitionResultT")

MAX_RECOGNITION_BUFFER_BYTES = 32 * 1024 * 1024


async def async_process_buffered_stream(
    stream: AsyncIterable[bytes],
    stt_handler: Callable[[AsyncIterable[bytes]], Awaitable[SttResultT]],
    recognition_handler: Callable[[bytes], Awaitable[RecognitionResultT]],
    *,
    recognition_wait_seconds: float | None = None,
    on_recognition_timeout: Callable[[], None] | None = None,
    accept_early_return: Callable[[SttResultT], bool] | None = None,
) -> tuple[SttResultT, RecognitionResultT | None]:
    """Feed STT immediately and recognize at EOF or on an accepted early return.

    The wrapped STT controls backpressure while yielded chunks are copied into a
    bounded utterance buffer. If the recognition buffer limit is exceeded, STT
    continues normally but supplemental speaker recognition is skipped for that
    utterance instead of allowing unbounded memory growth.

    A provider that detects the end of speech itself may return before the
    input reaches EOF. Recognition then runs on the audio the provider read,
    after it returned, if ``accept_early_return`` accepts its result; without
    the callback such an utterance is skipped.
    """
    audio_buffer = bytearray()
    buffer_overflowed = False
    stream_finished = asyncio.Event()
    stream_was_fully_consumed = False
    early_return_accepted = False

    async def buffered_stream() -> AsyncIterable[bytes]:
        nonlocal buffer_overflowed, stream_was_fully_consumed
        async for chunk in stream:
            if not buffer_overflowed:
                remaining = MAX_RECOGNITION_BUFFER_BYTES - len(audio_buffer)
                if len(chunk) <= remaining:
                    audio_buffer.extend(chunk)
                else:
                    buffer_overflowed = True
                    audio_buffer.clear()
                    _LOGGER.warning(
                        "Skipping speaker recognition because buffered STT audio "
                        "exceeded %d bytes",
                        MAX_RECOGNITION_BUFFER_BYTES,
                    )
            yield chunk
        stream_was_fully_consumed = True
        stream_finished.set()

    async def recognize_buffered_audio() -> RecognitionResultT | None:
        await stream_finished.wait()
        if (
            not (stream_was_fully_consumed or early_return_accepted)
            or buffer_overflowed
            or not audio_buffer
        ):
            return None
        try:
            return await recognition_handler(bytes(audio_buffer))
        except Exception:
            # Speaker recognition is supplemental and must never invalidate STT.
            _LOGGER.exception("Speaker recognition failed after audio buffering")
            return None

    recognition_task = asyncio.create_task(
        recognize_buffered_audio(), name="speaker-recognition-buffered-audio"
    )
    try:
        stt_result = await stt_handler(buffered_stream())
    except BaseException:
        stream_finished.set()
        recognition_task.cancel()
        await asyncio.gather(recognition_task, return_exceptions=True)
        raise
    else:
        if not stream_was_fully_consumed:
            # The provider returned without exhausting its input, for example
            # because it ended the utterance itself. The buffer holds what it
            # read; recognize it only if the caller accepts the result.
            early_return_accepted = _accepts_early_return(
                accept_early_return, stt_result
            )
        stream_finished.set()

    if recognition_wait_seconds is not None:
        try:
            await asyncio.wait((recognition_task,), timeout=recognition_wait_seconds)
        except asyncio.CancelledError:
            recognition_task.cancel()
            raise
        if not recognition_task.done():
            recognition_task.cancel()
            if on_recognition_timeout is not None:
                on_recognition_timeout()
            return stt_result, None
    return stt_result, await recognition_task


def _accepts_early_return(
    accept_early_return: Callable[[SttResultT], bool] | None,
    stt_result: SttResultT,
) -> bool:
    """Return whether audio read before an early STT return may be recognized."""
    if accept_early_return is None:
        return False
    try:
        return bool(accept_early_return(stt_result))
    except Exception:
        # The check is supplemental like recognition and must not break STT.
        _LOGGER.exception("Checking an early STT return for recognition failed")
        return False
