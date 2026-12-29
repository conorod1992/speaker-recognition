# Experimental ECAPA shadow evaluation

The application can optionally run SpeechBrain ECAPA-TDNN as a non-authoritative shadow engine while Resemblyzer continues to make every Home Assistant identity decision.

## Enable it

For the Home Assistant app, set `shadow_engine` to `ecapa_tdnn` and restart the app. Leave it at the default `none` for normal operation. The first shadow training run downloads the pinned `speechbrain/spkrec-ecapa-voxceleb` model into the configured model cache; subsequent starts reuse that cache.

For Docker Compose, set `SHADOW_ENGINE=ecapa_tdnn` before starting the service.

## Safety and performance behavior

- Resemblyzer remains the authoritative `/recognize` engine.
- ECAPA uses separate persisted profiles under `embeddings/shadow/ecapa_tdnn`.
- Existing enrollment WAVs are reused to build shadow profiles; users do not need to re-enroll.
- HA rebuilds missing or outdated paired profiles in the background. Versioned training checks the authoritative revision before using the recordings. A different unpaired copy is left untouched.
- Removing a paired voice also schedules cleanup of its experimental profile. If the shadow engine was disabled, enable the same engine and reload HA to finish cleanup.
- ECAPA scoring runs in a separate task after the normal recognition event. Assist does not wait for the result. Both models can still compete for CPU and memory.
- A failed optional model load ends that batch. Retrying or reloading HA can recover from a transient failure. A damaged optional journal is left intact for recovery. Check `shadow_error` in `/health`. The primary model remains available when the optional engine is degraded.
- History stores engine IDs, profile signatures, scores, margins and timings. The optional comparison adds no recording or transcript. Review audio follows the separate retention settings.

## Evaluate results

Open **Review → Observed performance** for Assist delay and shadow coverage.
The optional maintainer panel adds live, explicitly labelled trials. The standard
sidebar does not load it. Live comparisons require current paired profiles.
Saved trials outside the active roster, revisions or engine pair are excluded
from analysis. Each prefix estimate uses its own paired subset.

Active delay is measured. The estimated shadow delay includes the signed interval
between model start and the end of transcription. For instance, starting 50 ms
after transcription and taking 100 ms implies 150 ms of added delay. A projected
value does not include every cost of changing the live engine.

The admin WebSocket command `speaker_recognition/shadow_comparison` compares
historical labels. It counts only pairs with matching profile signatures and
the same speakers. Old records without both signatures reduce measured coverage.
If the pairs span different profile revisions, rosters or engines the endpoint
withholds the aggregate. Each model has its own similarity and margin settings.
The figures use the same examples to select thresholds and measure outcomes
(`in_sample: true`). The 15-pair readiness indicator is a sample count, not
independent validation. A false identification costs five times a missed match.

## Evaluation hygiene for future model changes

For offline comparisons, use consented real speech from both enrolled and
unenrolled speakers, recorded on the microphones and in the rooms where Assist
is normally used. Generated speech verifies integration behaviour, but cannot
establish real-person recognition accuracy. Keep evaluation audio outside the
repository unless appropriate consent, retention and redistribution rights exist.

The offline `speaker_recognition.evaluation` helpers expose separately:
- known-speaker identification and wrong-speaker rates (denominator: known trials);
- unknown-speaker correct rejection and false-accept rates (denominator: unknown trials);
- overall accuracy, error counts and median processing latency.

Never report a zero error rate when the relevant class has no trials: inspect
`known_trials` and `unknown_trials` alongside the reported rate.

Use `split_evaluation_records` with stable utterance-level `trial_id` values
**before** selecting thresholds. Paired Resemblyzer and ECAPA results with the
same trial ID are assigned to the same train/holdout partition, even if input
record order changes. Tune each engine's operating point on its training set,
then use only the untouched held-out examples for the comparison. Do not tune
again against the held-out results. A small holdout is diagnostic, not proof
of future accuracy; report its sample counts and data limitations.

This tooling does not change runtime recognition or automatically apply any
model or threshold change.
