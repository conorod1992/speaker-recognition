# Changelog

## Unreleased

- Compare WeSpeaker CAM++ against Resemblyzer on the same reviewed requests.
  CAM++ can also serve as the active model. Profiles and matching settings
  stay separate. See the [trial and rollback guide](../docs/campplus.md).
- Add an optional Torch-free CAM++ build. The standard image still supports
  Resemblyzer and ECAPA.
- New installs use one CPU thread by default. Allow one overlapping request
  to wait up to 180 ms, configurable with `recognition_grace_ms`. Yield to
  recognition between enrollment samples.
- Keep health checks available when profile recovery needs attention. Allow
  a confirmed rebuild after preserving the damaged journal and profile files.
- Update the integration alongside the app. Existing Conversation proxies
  exclude administrators and owners until explicitly allowed. Review voice
  permissions after upgrading.

## 3.4.1

- Preserve profiles across interrupted updates and add safeguards for
  reviewed recordings, enrollment and cleanup.

## 3.4.0

- Improve Home Assistant compatibility, Assist latency and diagnostics.

## 3.3.0

- Add revision checks, journaled profile updates and recovery of interrupted
  writes. Back up embeddings with the Home Assistant media.

## 3.2.0–3.2.7

- Improve enrollment guidance, concurrent recognition, streaming conversation
  support and profile management in the Home Assistant panel.

## 3.1.0

- Apply per-request similarity and margin settings, expose profile diagnostics
  and let users improve enrollment with reviewed clips.

## 3.0.0–3.0.7

- Add optional SpeechBrain ECAPA-TDNN shadow evaluation and a persistent model
  cache. Improve ARM64 packaging, OpenMP support, startup and contention handling.
- Add duration comparisons, recording review and app-to-integration tests.

## 2.8.0–2.10.0

- Secure remote API calls with a token, support same-host Supervisor access
  and check both architectures before publishing release images.

## 2.4.0–2.6.0

- Add encoder warm-up and audio processing experiments for transcription,
  including a local denoising preview.

## 2.1.0–2.3.0

- Add satellite testing, reviewed recognition feedback, threshold guidance,
  whisper detection improvements, status reporting and audio previews.

## 2.0.0

- Support multi-recording voice profiles, enrollment from Home Assistant,
  per-request Assist correlation and recognition diagnostics.

## 1.1.0

- Make the app directory a complete Supervisor Docker build context.
- Replace deprecated `build.yaml` configuration with a multi-architecture Dockerfile.
- Use a Debian base and CPU-only PyTorch packages compatible with `amd64` and `aarch64`.
- Register and smoke-test the s6 service and preserve embeddings under `/share`.
