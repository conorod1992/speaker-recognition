# Speaker Recognition Add-on

The service listens on container port **8099**. To use a different host-facing
port, change the mapping in the app's **Network** section and use that port in
the integration's backend URL. The configuration `port` value stays at 8099.

Speaker recognition service for Home Assistant using voice embeddings.

This app (formerly called an add-on) supports 64-bit x86 (`amd64`) and 64-bit
Arm (`aarch64`) Home Assistant systems.

## Installation

1. In Home Assistant, open **Settings > Apps > Install app**.
2. Open the three-dot menu, choose **Repositories**, and add
   `https://github.com/conorod1992/speaker-recognition`.
3. Find **Speaker Recognition**, select **Install**, and wait for Home Assistant
   to download the image for your architecture.
4. Keep the default configuration for the first start, then select **Start**.
5. Open **Logs**. A healthy start reports the selected configuration, the
   Supervisor-discovered trusted local host addresses, loads the Resemblyzer
   voice encoder, and starts Uvicorn on `0.0.0.0:8099`.

The release image includes the CPU runtime. The first download and model
warm-up can take several minutes.

## About

This add-on provides a speaker recognition service that can identify speakers based on their voice characteristics. It uses voice embeddings to create unique speaker profiles and can identify speakers in real-time.

## Configuration

### Option: `host`

The network address to bind the service to.

- Default: `0.0.0.0`
- Type: `string`

Keep this at `0.0.0.0` so Home Assistant can reach the service.

### Option: `port`

The port the service listens on.

- Default: `8099`
- Type: `port`

The published container port is `8099`; keep this default unless you also know
how the integration will reach a non-default internal port.

### Option: `log_level`

The logging level for the service.

- Default: `info`
- Type: `list(debug|info|warning|error|critical)`

### Option: `access_log`

Enable or disable HTTP access logging.

- Default: `true`
- Type: `bool`

### CPU threads

New installs use **1** to limit contention with speech recognition on shared
hosts. Existing settings are preserved. Set `cpu_threads` to **0** to keep
the native runtime and environment defaults, or 1–64 to set the thread
count for OpenMP, OpenBLAS, MKL and inference.
Restart the app to change it. The standalone service accepts
`--cpu-threads` or `CPU_THREADS`. The `cpu_threads` field in `/health`
reports the configured override, with zero meaning automatic.

On a shared CPU, compare automatic, 1, 2 and 4 with the same requests.
Check the added Assist delay and missed or timed-out matches with and
without concurrent transcription and enrollment. From a repository
checkout, `uv run python scripts/encoder_threads.py` times the bundled
clips and compares their embeddings and scores. This local benchmark
cannot establish recognition accuracy or measure whole Assist turns.

### Overlapping requests

One additional live recognition can wait up to `recognition_grace_ms`
(default **180**, range 0–500). Set 0 to fail immediately when busy.
Further arrivals get a busy response immediately. This setting does
not extend the Home Assistant recognition deadline. The standalone
equivalents are `--recognition-grace-ms` and `RECOGNITION_GRACE_MS`.

### Speaker models

The full app uses `primary_engine: resemblyzer` and `shadow_engine: none`.
For an optional local comparison, select `campplus` or `ecapa_tdnn` as the
shadow engine. Restart the app and reload the integration. A shadow match
never changes the active result. See the [CAM++ guide](../docs/campplus.md)
for model attribution, offline installation, interpreting guest matches,
switching to CAM++ and rolling back.

Use `primary_engine: campplus` and `shadow_engine: none` to run CAM++ alone.
The same model cannot run in both roles. Optional model weights are fetched
on first use and cached in `model_cache_dir` (default
`/share/speaker_recognition/models`). The app checks the pinned CAM++ file
before loading. Rebuilding profiles requires access to saved enrollment WAVs.

### Option: `embeddings_dir`

Directory where voice embeddings are stored.

- Default: `/share/speaker_recognition/embeddings`
- Type: `string`

### Option: `api_token`

Optional token for clients that are not running on the Home Assistant host.
The normal Home Assistant OS/Supervised integration path does not need a token:
the app asks Supervisor for the host's active interface addresses and trusts
only those same-host callers plus loopback/the Supervisor gateway. Arbitrary LAN
addresses are not trusted automatically.

Keep `allow_insecure_remote` disabled unless you intentionally want to expose
the API without authentication.

## API

The service exposes `/health`, `/train`, `/profiles/sync`, and `/recognize` on
the configured port. Requests originating from Home Assistant itself are
accepted without an API token. Requests from other LAN or remote devices require
the configured `api_token` and an `Authorization: Bearer ...` header (HTTP Basic
with the token as username or password is also supported).

The `/health` response includes `status`, `trained`, `enrolled_users`, and encoder
warm-up information. The profile fields let the integration restore recognition
availability without retraining on each Home Assistant restart.

If recovery of the optional shadow profiles fails, the service keeps the
primary model available. Check `shadow_error` in `/health` and the app log.
Back up the shadow folder and repair its storage or restore a known-good
backup before restarting. Avoid deleting a pending transaction journal.

If the primary transaction cannot be verified, `/health` reports
`profile_recovery_required` while the app pauses recognition and writes.
Back up the full embeddings directory, HA configuration and enrollment
media. Restore a known-good backup, fix storage or open **Settings → System
→ Repairs**. When safe, the repair offers to preserve the affected files
in a private quarantine folder and rebuild from readable recordings. Review
the counts first. Quarantined files contain voice data. Protect them and
include them when planning permanent deletion.

Update the app before the integration and verify `profile_protocol` is 1.
The `profile_revisions` map identifies committed profile versions. A busy
snapshot cannot confirm whether training finished. HA retries from its saved
media references after an interrupted request. Keep the embeddings and
enrollment media together when backing up.

On servers advertising `scoped_diagnostics`, POST the eligible
`profile_revisions` map to `/profiles/diagnostics` to check just those
voices. An empty map returns no voices. If a revision is stale, refresh
the roster after HTTP 409. The response echoes the checked revisions.
Link a warning to an original recording only when the corresponding
profile has `original_sample_numbers` set to true.

The primary encoder runs one operation at a time. Live recognition gets
priority between preview and training recordings. One live request can
wait up to 60 ms for the encoder. A full wait slot or an expired wait
returns HTTP 503. After two live calls the next queued enrollment or
sync step gets a turn. A newer preview for the same speaker supersedes the
older one. A training job can have one queued successor.

Until a successful training commit, recognition sees the previous complete
profiles. If a removal overtakes training, refresh the roster and check
the desired profiles before retrying HTTP 409. A scoped sync with
`remove_revisions` set to an empty map is read-only and leaves pending
work alone.

`/health` counts primary encoder admission attempts in `recognition_requests`
and busy responses in `recognition_busy_count`. Both counts reset at service
startup. Successful `/recognize` responses include queue wait, preprocessing,
embedding and scoring times in `queue_seconds`, `preprocessing_seconds`,
`embedding_seconds` and `scoring_seconds`. Their total is part of
`processing_seconds`. Network and Home Assistant delays are measured separately.

To remove a paired voice use **Voices → Remove selected voice** in HA. Direct
API clients should always pass `remove_revisions` with `desired_users` to
`/profiles/sync`. An empty map preserves everything. Omitting the map requests
legacy full-roster synchronization and can erase other profiles.

## Data persistence

Speaker embeddings are stored in `/share/speaker_recognition/embeddings`.
Because `/share` is mapped read/write by Supervisor, embeddings survive app
container rebuilds and upgrades. Uninstalling the app does not remove files in
the shared folder automatically.

The original Resemblyzer profiles stay in the top-level embeddings folder.
Primary CAM++ profiles live under `primary/campplus` and each optional engine
uses its own folder under `shadow`. If a profile is removed while an engine is
inactive, select it in the same role and reload HA to finish pending cleanup.

Multi-sample enrollment stores a normalized reference centroid per user together
with all accepted sample embeddings. Retraining one user rebuilds only that
profile. Legacy single-embedding `.npy` files are loaded for compatibility and
migrated when that user is retrained.

New or retrained profiles require at least three distinct usable recordings.
Repeated mono PCM at the same sample rate counts once per person, including
when calculating outliers and the two strongest example scores. Existing
profiles remain readable. If a replacement or rebuild lacks three distinct
usable takes, record fresh samples. A failed replacement leaves the active
profile intact.

`duplicate_samples` lists excluded one-based positions alongside
`failed_samples` and `outlier_samples`. When `supports_required_samples` is
true in `/health`, a transaction may specify `required_samples` with a
list of one-based positions. If any of those recordings duplicates another
take or fails quality checks, the entire training request fails.

## Integration setup

Install the custom integration from this repository separately, restart Home
Assistant, then go to **Settings > Devices & services > Add integration** and
choose **Speaker Recognition**. Set the backend URL to
`http://HOME_ASSISTANT_IP:8099`; do not use `localhost`, because Home Assistant
Core and the app run in different containers.

For the normal Home Assistant OS/Supervised app path, leave **Backend API token**
blank. If you instead point the integration at a standalone backend on another
machine, configure `API_TOKEN` there and enter the same value in the integration.

Verify `/health` in the app logs before configuring voice samples.

## Development

Supervisor builds with `speaker_recognition_addon/` as the Docker context, so a
copy of the backend package is committed in this directory. The repository-root
package remains canonical. After changing it, run:

```shell
python scripts/sync_addon_sources.py
```

CI rejects a pull request if the committed copy drifts or if the Docker image
cannot be built from the actual Supervisor context.

## Support

For issues and feature requests, use
<https://github.com/conorod1992/speaker-recognition/issues>.
