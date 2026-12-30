"""Regression contract for authoritative recognition lock contention."""

from pathlib import Path


ROOT = Path(__file__).parents[1]
API = ROOT / "speaker_recognition" / "api.py"


def test_live_recognition_limits_contention() -> None:
    """A full waiting slot must keep the original fail-fast behavior."""
    source = API.read_text(encoding="utf-8")
    recognize_body = source.split("def recognize(", 1)[1].split("\n\n@app.post(", 1)[0]

    assert "_RECOGNIZER_LOCK.acquire_live(_RECOGNITION_GRACE_SECONDS)" in recognize_body
    assert "status_code=503" in recognize_body
    assert "_RECOGNIZER_LOCK.release()" in recognize_body


def test_recognition_endpoint_documents_busy_response() -> None:
    """The API schema should expose transient model contention as unavailable."""
    source = API.read_text(encoding="utf-8")
    decorator = source.split('    "/recognize",', 1)[1].split("def recognize(", 1)[0]

    assert '503: {"model": ErrorResponse}' in decorator


def test_one_waiter_can_succeed_and_excess_turns_fail_fast(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace
    from threading import Event
    import pytest
    from fastapi import HTTPException
    from speaker_recognition import api

    started = Event()
    monkeypatch.setattr(api, "recognizer", SimpleNamespace(recognize=lambda _: SimpleNamespace()))
    monkeypatch.setattr(api, "_RECOGNITION_GRACE_SECONDS", 2)
    lock = api._RECOGNIZER_LOCK

    wait = lock._changed.wait

    def observe_wait(timeout=None):
        if timeout is not None:
            started.set()
        return wait(timeout)

    monkeypatch.setattr(lock._changed, "wait", observe_wait)
    with ThreadPoolExecutor(max_workers=1) as pool:
        with lock:
            second = pool.submit(api.recognize, None)
            assert started.wait(1)
            with pytest.raises(HTTPException) as exc:
                api.recognize(None)
            assert exc.value.status_code == 503
        assert second.result(timeout=1).processing_seconds > 0
    assert lock.acquire_live(0)
    lock.release()


def test_training_cannot_hold_an_assist_turn_indefinitely():
    from time import perf_counter
    import pytest
    from fastapi import HTTPException
    from speaker_recognition import api

    with api._RECOGNIZER_LOCK:
        start = perf_counter()
        with pytest.raises(HTTPException) as exc:
            api.recognize(None)
        assert exc.value.status_code == 503
        assert api.health_check().recognition_grace_ms == 180
        assert .14 < perf_counter() - start < .6
    assert api._RECOGNIZER_LOCK.acquire_live(0)
    api._RECOGNIZER_LOCK.release()
