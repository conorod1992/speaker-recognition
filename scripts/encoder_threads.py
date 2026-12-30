"""Run from the root of a Speaker Recognition checkout with server dependencies installed.

Usage: uv run python scripts/encoder_threads.py

Measures warm base64 PCM decode, Resemblyzer preprocessing and embedding on CPU.
The score check compares each bundled clip against the same vectors from the
baseline run. No profile is trained and no audio or embedding is written.
The four files do not establish household accuracy or end-to-end Assist delay.
"""
from pathlib import Path
import argparse
import base64
import importlib.metadata
import math
import platform
import statistics
import sys
import time
import wave

import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()))
from speaker_recognition.engines import ResemblyzerEngine  # noqa: E402
from speaker_recognition.models import AudioInput  # noqa: E402


def load_clips():
    clips = []
    for path in sorted(Path("example_data").glob("*.wav")):
        with wave.open(str(path)) as clip:
            assert clip.getsampwidth() == 2 and clip.getnchannels() == 1
            clips.append(AudioInput(
                sample_rate=clip.getframerate(),
                audio_data=base64.b64encode(clip.readframes(clip.getnframes())).decode("ascii"),
            ))
    if not clips:
        raise ValueError("Run from the project root with example_data/*.wav available")
    return clips


def unit(vector):
    return vector / float(np.linalg.norm(vector))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=10, help="Timed calls per clip and thread count")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least one")
    encoder = ResemblyzerEngine()
    if encoder.encoder.device.type != "cpu":
        raise RuntimeError("Run on CPU, for example with CUDA_VISIBLE_DEVICES disabled")
    clips = load_clips()
    default = torch.get_num_threads()
    print(platform.platform(), "Python", platform.python_version(), "PyTorch", torch.__version__,
          "Resemblyzer", importlib.metadata.version("resemblyzer"), "NumPy", np.__version__)
    print("Default intra-op threads", default, "Clips", len(clips))
    scenarios = list(dict.fromkeys([default, 1, 2, 4]))
    times = {n: [] for n in scenarios}
    residuals = {n: [] for n in scenarios}
    scores = {n: [] for n in scenarios}
    references = np.stack([unit(encoder.embed_prepared(encoder.prepare_audio(x))) for x in clips])
    for repeat in range(args.repeats):
        order = scenarios if repeat % 2 == 0 else scenarios[::-1]
        for n in order:
            torch.set_num_threads(n)
            for i, clip in enumerate(clips):
                # Warm the same shape before each timed call.
                encoder.embed_prepared(encoder.prepare_audio(clip))
                t0 = time.perf_counter()
                vector = encoder.embed_prepared(encoder.prepare_audio(clip))
                times[n].append((time.perf_counter() - t0) * 1000)
                normalized = unit(vector)
                residuals[n].append(np.max(np.abs(normalized - references[i])))
                baseline = references @ references[i]
                scores[n].append(np.max(np.abs(references @ normalized - baseline)))
        print(f"Finished round {repeat+1} of {args.repeats}", flush=True)
    for n in scenarios:
        timings = sorted(times[n])
        print(n, "threads,", len(timings), "calls, median %.2f ms, p95 %.2f ms,"
              " max abs embedding delta %.3g, max abs cosine delta %.3g" %
              (statistics.median(timings), timings[math.ceil(0.95 * len(timings)) - 1],
               max(residuals[n]), max(scores[n])))


if __name__ == "__main__":
    main()
