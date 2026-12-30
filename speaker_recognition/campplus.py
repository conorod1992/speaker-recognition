"""WeSpeaker VoxCeleb CAM++ inference with an isolated, verified ONNX cache."""

from __future__ import annotations

import base64
from hashlib import sha256
from importlib import import_module
from math import gcd
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from urllib.request import urlopen

import numpy as np
from numpy.typing import NDArray
from scipy.signal import resample_poly  # type: ignore[import-untyped]

from speaker_recognition.const import CAMPPLUS_ENGINE_ID
from speaker_recognition.engines import CAMPPLUS_INFO, EngineLoadError, InsufficientSpeechError
from speaker_recognition.models import AudioInput

# Original, unmodified WeSpeaker VoxCeleb CAM++ (not CAM++_LM).
# See docs/campplus.md for attribution, model license and offline provisioning.
MODEL_REVISION = "acf623ad8ca746e50baa432255cf8fc57c669c45"
MODEL_URL = (
    "https://huggingface.co/Wespeaker/wespeaker-voxceleb-campplus/"
    f"resolve/{MODEL_REVISION}/voxceleb_CAM%2B%2B.onnx"
)
MODEL_SHA256 = "b50810498b5bcf5773d086f6993d344476bd0c88b566a41e8d801aaf8461efad"
MODEL_BYTES = 29_292_449
_SAMPLE_RATE = 16000


def _read_model(path: Path) -> bytes:
    """Verify cached and downloaded bytes before handing them to the native runtime."""
    cached = path.is_file()
    with (path.open("rb") if cached else urlopen(MODEL_URL, timeout=30)) as source:
        data: bytes = source.read(MODEL_BYTES + 1)
    if len(data) != MODEL_BYTES or sha256(data).hexdigest() != MODEL_SHA256:
        raise ValueError("CAM++ model checksum mismatch")
    if not cached:
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = NamedTemporaryFile(dir=path.parent, delete=False)
        temporary = Path(handle.name)
        try:
            with handle:
                handle.write(data)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return data


def _require_speech(samples: NDArray[np.float32]) -> None:
    """Use a fresh WebRTC detector for each clip, leaving model input unchanged."""
    try:
        vad = import_module("webrtcvad").Vad(3)
    except ImportError as error:
        raise EngineLoadError("CAM++ speech detection unavailable") from error
    # Limit gain on near-silent clips and attenuate loud stationary noise.
    # The initial detector transient can flag several frames of pure noise.
    rms = float(np.sqrt(np.mean(samples * samples)))
    gain = min(10.0, 0.01 / max(rms, 1e-8))
    frame = _SAMPLE_RATE * 30 // 1000
    pcm = (np.clip(samples * gain, -1, 1) * 32767).astype("<i2")
    voiced = 0
    for start in range(0, len(pcm) - frame + 1, frame):
        if vad.is_speech(pcm[start:start + frame].tobytes(), _SAMPLE_RATE):
            voiced += 1
            if voiced >= 6:  # 180 ms, including the detector's speech tail
                return
    raise InsufficientSpeechError("CAM++ requires usable speech")


class CampPlusEngine:
    """CPU inference with WeSpeaker's 80-bin, mean-centred Kaldi features."""

    info = CAMPPLUS_INFO
    embedding_dimension = 512

    def __init__(self, model_cache_directory: str, cpu_threads: int) -> None:
        self._path = Path(model_cache_directory) / CAMPPLUS_ENGINE_ID / "voxceleb_CAM++.onnx"
        self._threads = cpu_threads
        self._session: Any = None
        self._kaldi: Any = None

    def _load(self) -> None:
        if self._session is not None:
            return
        try:
            ort = import_module("onnxruntime")
            self._kaldi = import_module("kaldi_native_fbank")
            options = ort.SessionOptions()
            options.intra_op_num_threads = self._threads
            options.inter_op_num_threads = 1
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            self._session = ort.InferenceSession(
                _read_model(self._path), options, providers=["CPUExecutionProvider"]
            )
        except Exception as error:
            raise EngineLoadError(
                "CAM++ initialization failed. Check the runtime, model cache and checksum."
            ) from error

    def prepare_audio(self, audio_input: AudioInput) -> NDArray[np.float32]:
        """Accept mono PCM16 and limit inference memory for unusually long input."""
        pcm = np.frombuffer(base64.b64decode(audio_input.audio_data), dtype="<i2")
        rate = audio_input.sample_rate
        if pcm.size < rate // 4 or pcm.min() == pcm.max():
            raise InsufficientSpeechError("CAM++ requires at least 250 ms of usable audio")
        if pcm.size > 30 * rate:
            raise ValueError("CAM++ accepts at most 30 seconds per recording")
        samples = pcm.astype(np.float32) / 32768.0
        if rate != _SAMPLE_RATE:
            factor = gcd(rate, _SAMPLE_RATE)
            samples = resample_poly(samples, _SAMPLE_RATE // factor, rate // factor)
        samples = np.asarray(samples, dtype=np.float32)
        _require_speech(samples)
        return samples

    def _features(self, waveform: NDArray[np.float32]) -> NDArray[np.float32]:
        options = self._kaldi.FbankOptions()
        options.frame_opts.samp_freq = _SAMPLE_RATE
        options.frame_opts.frame_length_ms = 25
        options.frame_opts.frame_shift_ms = 10
        options.frame_opts.dither = 0
        options.frame_opts.window_type = "hamming"
        options.mel_opts.num_bins = 80
        bank = self._kaldi.OnlineFbank(options)
        # WeSpeaker reads unnormalised signed PCM. Keep the shared waveform
        # contract in [-1, 1] until feature extraction (also used for warm-up).
        bank.accept_waveform(_SAMPLE_RATE, (waveform * 32768.0).tolist())
        features = np.asarray(
            [bank.get_frame(i) for i in range(bank.num_frames_ready)], dtype=np.float32
        )
        features -= features.mean(axis=0)
        return features[np.newaxis]

    def embed_prepared(self, waveform: NDArray[np.float32]) -> NDArray[np.float32]:
        """Return a single raw vector. SpeakerRecognizer handles L2 normalization."""
        self._load()
        output = self._session.run(["embs"], {"feats": self._features(waveform)})[0]
        if output.shape != (1, self.embedding_dimension):
            raise EngineLoadError("Unexpected CAM++ output shape")
        return np.asarray(output[0], dtype=np.float32)
