# Trying CAM++ in Home Assistant

[WeSpeaker VoxCeleb CAM++](https://huggingface.co/Wespeaker/wespeaker-voxceleb-campplus)
is an optional speaker model. The default installation still uses Resemblyzer
on its own. Start by running both on the same Assist requests. The comparison
model runs in the background and cannot apply a Home Assistant account.

> [!WARNING]
> Voices can be confused and recordings can be replayed. Before testing with
> guests, choose **Personalization only** in each Conversation proxy under
> **Speaker Recognition → Settings**. This keeps anonymous requests anonymous.
> Speaker notes are a separate option for sending a name to an AI agent.
> Limit what the agent can do and tell everyone how their audio will be used.

## Compare without changing live matches

1. Update both the app and integration. Back up the entire embeddings directory,
   Home Assistant configuration and enrollment media. Finish pending updates.
2. In the app configuration, set `primary_engine` to `resemblyzer` and
   `shadow_engine` to `campplus`. Leave `cpu_threads` at 1 on a shared host
   as a starting point. In Docker use `PRIMARY_ENGINE`, `SHADOW_ENGINE`
   and `CPU_THREADS`. Only one shadow engine runs at a time.
3. Restart the app, then reload the integration. On first use the app
   downloads the verified model or reads a [preloaded copy](#model-and-attribution).
   Home Assistant reuses the saved recordings to build separate shadow
   profiles. Allow time for this to finish. Check `shadow_engine_id`,
   `shadow_trained`, `shadow_enrolled_users` and `shadow_error` in `GET /health`
   if comparisons are missing.
4. Use the same satellite and short commands you normally use. With consent,
   collect several days of requests from residents and people without a
   profile. Include quiet and noisy rooms. In **Review**, label who actually
   spoke. Label guests even when the displayed match looks convincing.
   Avoid selecting only mistakes or unusually clear requests.
5. Open **Review → Compare with CAM++**. Check **Guests accepted**, **Wrong
   resident** and **Correct resident** together. Compare the denominators.
   Check **Observed performance** for shadow coverage and the time Assist
   actually waited after transcription.

CAM++ checks for speech locally before enrollment or matching. It needs six
30 ms frames classified as speech. This can reject short or very quiet takes
and cannot guarantee that every non-speech sound is rejected. Detection
preserves the original speech and pauses for the model.

The comparison applies the saved settings for each model to the same labelled
turns with matching voices and profile revisions. It uses stored scores,
so it can work with review audio disabled. It adds no saved audio. A missing
comparison, an old roster or an unlabelled turn cannot count as a successful
rejection. Low coverage can bias the results. A few examples with no mistakes
cannot establish a safe false acceptance rate.

Median backend time measures work on the paired requests. It does not predict
the added delay when that engine runs as primary. Both models share CPU and
memory. To end the trial, set `shadow_engine` to `none`, restart the app and
reload the integration.

## Use CAM++ for live requests

Only make this change if the results fit your household. Keep backups. Start
with the full installation so you can switch back without replacing the image.

| App setting | Default | Compare | Use CAM++ |
| --- | --- | --- | --- |
| `primary_engine` | `resemblyzer` | `resemblyzer` | `campplus` |
| `shadow_engine` | `none` | `campplus` | `none` |
| Initial similarity / minimum lead | 0.55 / 0.05 | Live 0.55 / 0.05, shadow 0.45 / 0.05 | 0.45 / 0.05 |

Restart the app and reload the integration after changing engines. Check all
voices in **Voices**, run a new **Test** and review **Recognition strictness**.
Scores are model-specific. These starting values are experimental and make no
guarantee about guest acceptance. Home Assistant keeps separate model settings.
Each Conversation proxy's optional higher minimum still applies across models.
Check it before enabling account access.

Embeddings are incompatible. The original profiles stay in `embeddings/`,
CAM++ primary profiles in `embeddings/primary/campplus/` and CAM++ comparison
profiles in `embeddings/shadow/campplus/`. Switching does not promote a shadow
file or convert old vectors. Home Assistant reconciles the selected model
against the saved enrollment recordings. Leave those WAVs accessible.
Independently changed or unpaired profiles need administrator review.

To roll back, restore `primary_engine: resemblyzer` and `shadow_engine: none`,
restart and reload. Recheck the active profiles and any queued cleanup. To
finish deleting an inactive copy, select that engine again in its original
role and reload. Protect old model folders, quarantine folders and backups
as you would enrollment media.

## Smaller installation

The standard app retains Resemblyzer, PyTorch and the optional ECAPA comparison.
For a dedicated CAM++ deployment, build a local image from the repository root.

```sh
docker build --target campplus -t speaker-recognition:campplus .
```

Use this image with the same API token, network settings and persistent
volumes as the [standard server](../README.md#docker). Set
`PRIMARY_ENGINE=campplus` and `SHADOW_ENGINE=none` explicitly, especially when
using Compose. A custom Supervisor image can use `--build-arg CAMPPLUS_ONLY=true`
with the `speaker_recognition_addon` build context and the same app options.
For Python 3.9, install `.[campplus]` in a clean environment. This variant
omits Torch, Resemblyzer and SpeechBrain. Switch back to the full image before
requesting Resemblyzer or ECAPA.

## Model and attribution

This integration uses the unmodified **VoxCeleb CAM++** ONNX file by the
[WeSpeaker team](https://github.com/wenet-e2e/wespeaker).
[WeSpeaker's pretrained model guide](https://github.com/wenet-e2e/wespeaker/blob/master/docs/pretrained.md)
specifies [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for the
VoxCeleb weights. The [repository card](https://huggingface.co/Wespeaker/wespeaker-voxceleb-campplus)
lists Apache-2.0. Follow the upstream model-specific attribution guidance when
sharing the weights. This project's MIT license covers its integration code.

The weights are downloaded only when CAM++ is selected. Inference and feature
extraction run locally. The model host receives a file request without any
enrollment audio, names or embeddings. Existing transcription and conversation
providers still receive their usual inputs.

For an offline install, place the [pinned ONNX file](https://huggingface.co/Wespeaker/wespeaker-voxceleb-campplus/resolve/acf623ad8ca746e50baa432255cf8fc57c669c45/voxceleb_CAM%2B%2B.onnx)
at `<model_cache_dir>/campplus/voxceleb_CAM++.onnx`. The app defaults to
`/share/speaker_recognition/models` and Docker to `/data/models`. Verify its
29,292,449 bytes against this SHA-256 digest.

```text
b50810498b5bcf5773d086f6993d344476bd0c88b566a41e8d801aaf8461efad
```

The server checks size and digest before loading either a new download or an
existing cache entry. If verification fails, check disk space, permissions
and the exact filename. Set the damaged cache file aside and provide a clean
copy or allow a fresh download. Restart the app and reload the integration.
A shadow model failure leaves primary recognition available. A primary failure
cannot grant a match through the comparison engine.
