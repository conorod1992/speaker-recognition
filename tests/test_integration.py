"""Integration tests for speaker recognition API and client."""

import base64
import os
import socket
import sys
import wave
from multiprocessing import get_context
from pathlib import Path

import pytest

from speaker_recognition import SpeakerRecognitionClient
from speaker_recognition.models import (
    AudioInput,
    RecognitionRequest,
    TrainingRequest,
    VoiceSample,
)

EXAMPLE_DATA_DIR = Path(__file__).parent.parent / "example_data"
API_HOST = "127.0.0.1"


def start_api_server(port: int, workspace: Path) -> None:
    """Exercise the CLI in an isolated process and working directory."""
    os.chdir(workspace)
    os.environ["EMBEDDINGS_DIR"] = str(workspace / "profiles")
    os.environ["SHADOW_ENGINE"] = "none"
    os.environ["API_TOKEN"] = ""
    sys.argv = ["speaker_recognition", "--host", API_HOST, "--port", str(port),
                "--log-level", "error", "--no-access-log", "--cpu-threads", "1",
                "--recognition-grace-ms", "145"]
    from speaker_recognition.__main__ import main

    main()


def read_audio_file_as_base64(file_path: Path) -> tuple[str, int]:
    """Read WAV file and encode PCM data as base64."""
    with wave.open(str(file_path), "rb") as wav_file:
        sample_rate = wav_file.getframerate()
        pcm_data = wav_file.readframes(wav_file.getnframes())
        return base64.b64encode(pcm_data).decode("utf-8"), sample_rate


@pytest.fixture(scope="module")
def api_server(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Start API server for testing."""
    import time

    import httpx

    with socket.socket() as server_socket:
        server_socket.bind((API_HOST, 0))
        port = server_socket.getsockname()[1]

    api_base_url = f"http://{API_HOST}:{port}"
    # The suite can initialize Torch in the parent before the API subprocess.
    # A fresh interpreter avoids inheriting its worker threads/locks on Linux.
    workspace = tmp_path_factory.mktemp("speaker-service")
    scratch_name = "a" * 64 + "_profile.txn"
    for folder in ("embeddings", "profiles"):
        (workspace / folder).mkdir()
        (workspace / folder / scratch_name).write_bytes(b"unfinished transaction")
    server_process = get_context("spawn").Process(target=start_api_server, args=(port, workspace))
    server_process.start()

    try:
        deadline = time.monotonic() + 45
        while server_process.is_alive() and time.monotonic() < deadline:
            try:
                response = httpx.get(f"{api_base_url}/health", timeout=1.0)
                if response.status_code == 200:
                    break
            except (httpx.ConnectError, httpx.TimeoutException):
                pass
            time.sleep(0.5)
        else:
            raise RuntimeError(f"API server did not become ready (exit code {server_process.exitcode})")
        assert (workspace / "embeddings" / scratch_name).is_file()
        assert not (workspace / "profiles" / scratch_name).exists()
        yield api_base_url
    finally:
        if server_process.is_alive():
            server_process.terminate()
        server_process.join(timeout=5)
        if server_process.is_alive():
            server_process.kill()
            server_process.join()


@pytest.mark.asyncio
async def test_train_and_recognize_speakers(api_server: str):
    """Test robust multi-sample training and recognition for two speakers."""
    speaker1_training_file = EXAMPLE_DATA_DIR / "speaker1_1.wav"
    speaker2_training_file = EXAMPLE_DATA_DIR / "speaker2_1.wav"
    speaker1_recognition_file = EXAMPLE_DATA_DIR / "speaker1_2.wav"
    speaker2_recognition_file = EXAMPLE_DATA_DIR / "speaker2_2.wav"

    for path in (
        speaker1_training_file,
        speaker2_training_file,
        speaker1_recognition_file,
        speaker2_recognition_file,
    ):
        assert path.exists(), f"Missing {path}"

    async with SpeakerRecognitionClient(api_server, timeout=60.0) as client:
        health = await client.health_check()
        assert health.status == "healthy"
        assert health.cpu_threads == 1
        assert health.recognition_grace_ms == 145
        assert health.scoped_diagnostics

        speaker1_audio_data, speaker1_rate = read_audio_file_as_base64(
            speaker1_training_file
        )
        speaker2_audio_data, speaker2_rate = read_audio_file_as_base64(
            speaker2_training_file
        )
        def examples(user, encoded, rate):
            # Exercise the API with different crops of each bundled training
            # clip. These are synthetic fixtures, not independent utterances.
            pcm = base64.b64decode(encoded)
            return [VoiceSample(user=user, audio=AudioInput(
                audio_data=base64.b64encode(pcm[skip:]).decode(), sample_rate=rate,
            )) for skip in (0, (rate // 20) * 2, (rate // 10) * 2)]

        training_request = TrainingRequest(
            voice_samples=examples("speaker1", speaker1_audio_data, speaker1_rate)
            + examples("speaker2", speaker2_audio_data, speaker2_rate)
        )

        training_result = await client.train(training_request)
        assert training_result.status == "success"
        assert training_result.count >= 2
        assert {"speaker1", "speaker2"} <= set(training_result.trained_users)
        assert training_result.accepted_samples["speaker1"] >= 3
        assert training_result.accepted_samples["speaker2"] >= 3

        persisted_status = await client.health_check()
        assert persisted_status.trained
        assert {"speaker1", "speaker2"} <= set(persisted_status.enrolled_users)

        import httpx

        # This input has a nonzero peak but contains only an impulse and silence.
        impulse = b"\x14\x00" + b"\x00\x00" * 31999
        async with httpx.AsyncClient() as http:
            rejected = await http.post(f"{api_server}/recognize", json={
                "audio": {
                    "audio_data": base64.b64encode(impulse).decode("ascii"),
                    "sample_rate": 16000,
                },
            })
        assert rejected.status_code == 422
        assert rejected.json()["detail"]["code"] == "insufficient_speech"

        speaker1_recognition_audio, speaker1_rec_rate = read_audio_file_as_base64(
            speaker1_recognition_file
        )
        recognition_result_1 = await client.recognize(
            RecognitionRequest(
                audio=AudioInput(
                    audio_data=speaker1_recognition_audio,
                    sample_rate=speaker1_rec_rate,
                )
            )
        )
        assert recognition_result_1.user_id == "speaker1", (
            f"Expected speaker1, got {recognition_result_1.user_id} "
            f"with confidence {recognition_result_1.confidence}. "
            f"All scores: {recognition_result_1.all_scores}"
        )
        phases = (
            recognition_result_1.queue_seconds, recognition_result_1.preprocessing_seconds,
            recognition_result_1.embedding_seconds, recognition_result_1.scoring_seconds,
        )
        assert all(t is not None and t >= 0 for t in phases)
        assert 0 < sum(phases) <= recognition_result_1.processing_seconds

        speaker2_recognition_audio, speaker2_rec_rate = read_audio_file_as_base64(
            speaker2_recognition_file
        )
        recognition_result_2 = await client.recognize(
            RecognitionRequest(
                audio=AudioInput(
                    audio_data=speaker2_recognition_audio,
                    sample_rate=speaker2_rec_rate,
                )
            )
        )
        assert recognition_result_2.user_id == "speaker2", (
            f"Expected speaker2, got {recognition_result_2.user_id} "
            f"with confidence {recognition_result_2.confidence}. "
            f"All scores: {recognition_result_2.all_scores}"
        )
