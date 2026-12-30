# Changelog

## 3.5.0

Back up enrollment media, HA configuration and embeddings. Update the app
first, then the HACS integration and restart Home Assistant.

**Review voice permissions after upgrading.** Existing Conversation proxies
exclude administrator and owner accounts by default. Open **Settings → System
→ Repairs** or **Speaker Recognition → Settings → Voice permissions**. Choose
**Names for everyone, accounts for non-admins** to share an administrator’s
name without granting their permissions. For AI agents, turn on **Include a
speaker note** separately and select **Save service**. A recording or mistaken
match could grant account privileges if you allow administrator access.

**Try CAM++ in the background.** Keep `primary_engine: resemblyzer`, set
`shadow_engine: campplus`, restart the app and reload the integration.
The first run downloads the model and uses the saved enrollment recordings.
Label residents and guests in **Review**, then open **Compare with CAM++**.
Set `shadow_engine: none` to stop the comparison. See the
[trial and rollback guide](https://github.com/conorod1992/speaker-recognition/blob/3.5.0/docs/campplus.md)
for offline setup, switching models and the optional Torch-free build.

- Use the redesigned Voices, Review, Test and Settings views in English or
  German. Review results live, undo feedback and test a fresh recording.
- Use one CPU thread by default on new installs. Let one overlapping request
  wait up to 180 ms and prioritize recognition between training clips.
- Check recording quality, compare settings on reviewed requests and protect
  draft changes across tabs. Recover damaged profile storage through Repairs.
- Enable an optional last-speaker sensor for each satellite. It clears when
  listening starts, including for commands handled locally.

[Full release notes](https://github.com/conorod1992/speaker-recognition/releases/tag/3.5.0)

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
