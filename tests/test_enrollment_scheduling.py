"""Verify ownership, admission, priority and freshness under real contention."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock
import base64

from fastapi import HTTPException
import numpy as np
import pytest

from speaker_recognition import api
from speaker_recognition.engines import EngineInfo
from speaker_recognition.model_access import ModelAccess, PreviewQueue
from speaker_recognition.models import Config, ProfileSyncRequest, RecognitionRequest, TrainingRequest
from speaker_recognition.recognizer import SpeakerRecognizer


def audio(value):
    return {"audio_data": base64.b64encode(bytes((value, 0))).decode()}


def training(*values, user="alice"):
    return TrainingRequest(voice_samples=[{"user": user, "audio": audio(v)} for v in values])


class ControlledEngine:
    info = EngineInfo("fake", "Controlled")
    embedding_dimension = 2

    def __init__(self):
        self.started, self.resume = Event(), Event()
        self.calls = []
        self.exclusive = Lock()

    def prepare_audio(self, sample):
        return base64.b64decode(sample.audio_data)[0]

    def embed_prepared(self, value):
        assert self.exclusive.acquire(blocking=False), "two threads entered the same encoder"
        try:
            self.calls.append(value)
            if value == 4:
                self.started.set()
                assert self.resume.wait(5)
            return np.array([0, 1] if 4 <= value <= 6 else [1, 0], dtype=np.float32)
        finally:
            self.exclusive.release()


@pytest.fixture
def model(tmp_path, monkeypatch):
    engine = ControlledEngine()
    backend = SpeakerRecognizer(Config(embeddings_directory=str(tmp_path)), engine=engine)
    backend.train(training(1, 2, 3))
    engine.calls.clear()
    monkeypatch.setattr(api, "recognizer", backend)
    monkeypatch.setattr(api, "_RECOGNIZER_LOCK", ModelAccess())
    monkeypatch.setattr(api, "_PREVIEWS", PreviewQueue())
    monkeypatch.setattr(api, "_RECOGNITION_GRACE_SECONDS", 3)
    return backend


def wait_signal(monkeypatch, condition, *, timed=None):
    """Signal only after a worker has actually entered its wait."""
    waiting = Event()
    wait = condition.wait

    def observed(timeout=None):
        if timed is None or timed == (timeout is not None):
            waiting.set()
        return wait(timeout)

    monkeypatch.setattr(condition, "wait", observed)
    return waiting


@pytest.mark.parametrize("endpoint", [api.train, api.enrollment_quality])
def test_live_turn_runs_between_samples_against_previous_snapshot(model, monkeypatch, endpoint):
    previous = model.profile_revisions
    request = RecognitionRequest(audio=audio(7), profile_revisions=previous)
    waiting = wait_signal(monkeypatch, api._RECOGNIZER_LOCK._changed)
    with ThreadPoolExecutor(2) as pool:
        work = pool.submit(endpoint, training(4, 5, 6))
        try:
            assert model.engine.started.wait(2)
            turn = pool.submit(api.recognize, request)
            assert waiting.wait(2)
            assert api.health_check().profiles_busy
        finally:
            model.engine.resume.set()
        assert turn.result(timeout=3).user_id == "alice"
        work.result(timeout=3)
    assert model.engine.calls == [4, 7, 5, 6]
    if endpoint == api.train:
        assert model.profile_revisions != previous
        with pytest.raises(HTTPException) as error:
            api.recognize(request)
        assert error.value.status_code == 409
        assert api.recognize(RecognitionRequest(audio=audio(7))).user_id is None
    else:
        assert model.profile_revisions == previous
        api.train(training(4, 5, 6))
        assert model.engine.calls == [4, 7, 5, 6]  # preview cache reused


@pytest.mark.parametrize("endpoint", [api.train, api.enrollment_quality])
def test_removal_interleaves_without_stale_commit_or_cache_refill(model, monkeypatch, endpoint):
    waiting = wait_signal(monkeypatch, api._RECOGNIZER_LOCK._changed)
    removal = ProfileSyncRequest(desired_users=[], remove_revisions=model.profile_revisions)
    with ThreadPoolExecutor(2) as pool:
        work = pool.submit(endpoint, training(4, 5, 6))
        try:
            assert model.engine.started.wait(2)
            deleted = pool.submit(api.sync_profiles, removal)
            assert waiting.wait(2)
        finally:
            model.engine.resume.set()
        assert deleted.result(timeout=2).removed_users == ["alice"]
        with pytest.raises(HTTPException) as error:
            work.result(timeout=2)
        assert error.value.status_code == (409 if endpoint == api.train else 503)
    assert not model._preview_embeddings
    assert not model.enrolled_users
    assert not model._profile_path("alice").exists()
    assert model.engine.calls == [4]


def test_only_latest_preview_for_speaker_runs_after_current_sample(model, monkeypatch):
    waiting = wait_signal(monkeypatch, api._PREVIEWS._changed)
    with ThreadPoolExecutor(3) as pool:
        first = pool.submit(api.enrollment_quality, training(4, 5, 6))
        try:
            assert model.engine.started.wait(2)
            with pytest.raises(HTTPException) as busy:
                api.enrollment_quality(training(8, user="someone else"))
            assert busy.value.status_code == 503
            second = pool.submit(api.enrollment_quality, training(9, 10))
            assert waiting.wait(2)
            last = pool.submit(api.enrollment_quality, training(4, 11))
            with pytest.raises(HTTPException) as superseded:
                second.result(timeout=2)
            assert superseded.value.status_code == 503
        finally:
            model.engine.resume.set()
        with pytest.raises(HTTPException) as superseded:
            first.result(timeout=2)
        assert superseded.value.status_code == 503
        assert len(last.result(timeout=2).samples) == 2
    assert model.engine.calls == [4, 11]


def test_removal_fences_an_already_queued_preview(model, monkeypatch):
    waiting = wait_signal(monkeypatch, api._PREVIEWS._changed)
    with ThreadPoolExecutor(1) as pool:
        with api._PREVIEWS.claim("alice"):
            pending = pool.submit(api.enrollment_quality, training(7, 8))
            assert waiting.wait(2)
            api.sync_profiles(ProfileSyncRequest(desired_users=[]))
        with pytest.raises(HTTPException) as error:
            pending.result(timeout=2)
        assert error.value.status_code == 503
    assert not model._preview_embeddings and not model.engine.calls


def test_training_queue_is_bounded_and_cannot_recreate_after_removal(model, monkeypatch):
    waiting = Event()
    lock = Lock()

    class ObservedLock:
        def __enter__(self):
            waiting.set()
            lock.acquire()

        def __exit__(self, *args):
            lock.release()

    monkeypatch.setattr(api, "_TRAINING_LOCK", ObservedLock())
    with ThreadPoolExecutor(2) as pool:
        lock.acquire()
        try:
            first = pool.submit(api.train, training(1, 2, 3))
            assert waiting.wait(2)
            waiting.clear()
            second = pool.submit(api.train, training(1, 2, 3))
            assert waiting.wait(2)
            with pytest.raises(HTTPException) as busy:
                api.train(training(1, 2, 3))
            assert busy.value.status_code == 503
            api.sync_profiles(ProfileSyncRequest(desired_users=[]))
        finally:
            lock.release()
        for job in (first, second):
            with pytest.raises(HTTPException) as stale:
                job.result(timeout=2)
            assert stale.value.status_code == 409
    assert not model.enrolled_users and not model.engine.calls
    assert api.train(training(1, 2, 3)).trained_users == ["alice"]


def test_sync_after_last_sample_cannot_resurrect_pending_creation(model, monkeypatch):
    ready, resume = Event(), Event()
    diagnostics = model._profile_diagnostics

    def wait_for_sync(values):
        ready.set()
        assert resume.wait(5)
        return diagnostics(values)

    monkeypatch.setattr(model, "_profile_diagnostics", wait_for_sync)
    with ThreadPoolExecutor(1) as pool:
        creating = pool.submit(api.train, training(7, 8, 9, user="new"))
        try:
            assert ready.wait(2)
            removed = api.sync_profiles(ProfileSyncRequest(desired_users=["alice"]))
            assert not removed.removed_users
        finally:
            resume.set()
        with pytest.raises(HTTPException) as stale:
            creating.result(timeout=2)
    assert stale.value.status_code == 409
    assert not model._profile_path("new").exists()
    assert model.enrolled_users == ["alice"]


def test_foreground_burst_cannot_starve_background(monkeypatch):
    gate = ModelAccess()
    background_waiting = wait_signal(monkeypatch, gate._changed, timed=False)
    waiting = wait_signal(monkeypatch, gate._changed, timed=True)
    order = []

    def background():
        with gate:
            order.append("background")

    def live(index, acquired, resume):
        assert gate.acquire_live(3)
        try:
            order.append(index)
            acquired.set()
            assert resume.wait(5)
        finally:
            gate.release()

    with ThreadPoolExecutor(4) as pool:
        acquired = [Event() for _ in range(3)]
        resume = [Event() for _ in range(3)]
        with gate:
            job = pool.submit(background)
            assert background_waiting.wait(2)
            calls = [pool.submit(live, 0, acquired[0], resume[0])]
            assert waiting.wait(2)
        try:
            for i in (1, 2):
                assert acquired[i - 1].wait(2)
                waiting.clear()
                calls.append(pool.submit(live, i, acquired[i], resume[i]))
                assert waiting.wait(2)
                resume[i - 1].set()
        finally:
            for event in resume:
                event.set()
        for task in [job, *calls]:
            task.result(timeout=2)
    assert order == [0, 1, "background", 2]


def test_phase_timings_and_admission_counts_are_request_local(model, monkeypatch):
    from importlib import import_module

    request = RecognitionRequest(audio=audio(7))
    with api._RECOGNIZER_LOCK:
        monkeypatch.setattr(api, "_RECOGNITION_GRACE_SECONDS", 0)
        with pytest.raises(HTTPException) as busy:
            api.recognize(request)
        assert busy.value.status_code == 503
    stamps = iter([1.0, 1.1, 1.6])
    model_stamps = iter([1.1, 1.2, 1.4, 1.4, 1.5])
    monkeypatch.setattr(api, "perf_counter", lambda: next(stamps))
    monkeypatch.setattr(import_module("speaker_recognition.recognizer"), "perf_counter",
                        lambda: next(model_stamps))
    result = api.recognize(request)
    assert result.queue_seconds == pytest.approx(.1)
    assert result.preprocessing_seconds == pytest.approx(.1)
    assert result.embedding_seconds == pytest.approx(.2)
    assert result.scoring_seconds == pytest.approx(.1)
    assert result.processing_seconds == pytest.approx(.6)
    status = api.health_check()
    assert status.recognition_requests == 2 and status.recognition_busy_count == 1
