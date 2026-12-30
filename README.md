# Speaker Recognition for Home Assistant

![Python Version](https://img.shields.io/badge/python-3.9-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Home Assistant](https://img.shields.io/badge/Home%20Assistant-integration-blue)

**Identify who is speaking to Home Assistant using their voice.**

Speaker Recognition can learn the voices of Home Assistant users and identify
which enrolled user is speaking during voice interactions.

It works alongside your existing speech-to-text (STT) provider and conversation
agent. Speaker recognition runs in parallel with STT where possible, then the
conversation proxy can attach the recognised Home Assistant user to that exact
Assist turn.

> [!WARNING]
> A guest or a replayed recording can match an enrolled voice. Keep sensitive
> actions behind separate authorization. After upgrading, review **Settings →
> Voice permissions** for each Conversation proxy. Administrators and owners
> are excluded by default, including on existing proxies. Choose
> **Personalization only** to keep anonymous turns anonymous.

> [!IMPORTANT]
> For a normal Home Assistant installation, Speaker Recognition has **two
> parts**:
>
> 1. The **Speaker Recognition app/add-on**, which performs the actual voice
>    matching.
> 2. The **Speaker Recognition integration**, installed through HACS, which
>    connects Home Assistant to the app and provides enrollment, STT,
>    conversation and diagnostics features.
>
> Most Home Assistant users should install **both**.

## Features

- 🎤 Identifies enrolled Home Assistant users from their voice
- 👤 Guided enrollment and retraining from a Home Assistant sidebar panel
- 🎙️ Records enrollment samples in the browser when microphone access is available
- 🛰️ Can capture enrollment samples through compatible Assist satellites
- 🗣️ Runs alongside an existing speech-to-text provider
- 💬 Runs alongside an existing conversation agent
- 🔗 Correlates recognition to the exact Assist turn
- ⚡ Runs recognition and STT concurrently where possible
- 🧪 Live satellite testing using the normal wake-word and Assist path
- 📊 Shows recognition timing, similarity, margin and added Assist latency
- 🧭 Stores decision metadata and, by default, up to ten playable review clips
- ✅ Accepts explicit feedback on correct, wrong-speaker and missed decisions
- 🎚️ Can recommend thresholds from labelled real requests
- 📈 Compares [CAM++](docs/campplus.md) or [ECAPA](docs/ecapa-shadow-evaluation.md) against the active model in the background
- 🛰️ Offers an optional [last speaker sensor](#last-speaker-sensors) for each satellite
- 🔄 Retraining one user does not replace other users' profiles
- 💾 Trained voice profiles are retained across restarts
- 🐳 Can also run separately using Docker
- 🔌 REST API and Python client available for advanced use

---

# Installation

## Home Assistant OS / Supervised

This is the recommended setup if your Home Assistant installation supports
apps/add-ons.

You will install the Speaker Recognition app first, then install the Home
Assistant integration through HACS.

### 1. Install the Speaker Recognition app

1. In Home Assistant, open **Settings → Apps**.

   On older Home Assistant versions this may be called **Add-ons** or
   **Add-on Store**.

2. Open the **three-dot menu** and select **Repositories**.
3. Add:

   ```text
   https://github.com/conorod1992/speaker-recognition
   ```

4. Find and install **Speaker Recognition**.
5. The default settings should be suitable for most installations:

   ```yaml
   host: "0.0.0.0"
   port: 8099
   log_level: "info"
   access_log: true
   embeddings_dir: "/share/speaker_recognition/embeddings"
   ```

6. Start the app.

Release versions use prebuilt `amd64` and `aarch64` images, so Home Assistant
normally downloads the matching image rather than rebuilding the machine-learning
stack on the device.

The app currently supports:

- `amd64`
- `aarch64`

Your trained voice profiles are stored under
`/share/speaker_recognition/embeddings`, so they are retained when the app or
Home Assistant restarts.

### 2. Install the Home Assistant integration through HACS

If you have not used a custom HACS repository before:

1. Open **HACS**.
2. Open **Integrations**.
3. Select the **three-dot menu → Custom repositories**.
4. Enter:

   ```text
   https://github.com/conorod1992/speaker-recognition
   ```

5. Select **Integration** as the repository type.
6. Add the repository.
7. Find **Speaker Recognition** in HACS and select **Download**.
8. Restart Home Assistant.

You do **not** need to manually copy anything into `custom_components`.

### 3. Add Speaker Recognition to Home Assistant

After restarting Home Assistant:

1. Open **Settings → Devices & services**.
2. Select **Add integration**.
3. Search for **Speaker Recognition**.
4. Confirm the address of the Speaker Recognition app. On supervised systems
   setup can suggest the internal hostname of a single installed Speaker
   Recognition app. Check it before entering your API token. If discovery is
   unavailable or ambiguous, enter the address manually.

For example:

```text
http://192.168.1.100:8099
```

Replace `192.168.1.100` with the IP address of your Home Assistant system.

> [!TIP]
> If Home Assistant and the Speaker Recognition app are running on the same
> machine, this is still the address of the Speaker Recognition service — not
> a web page you need to use during normal operation.

Open **Speaker Recognition** in the Home Assistant sidebar as an administrator.
The panel follows the Home Assistant theme. Its main controls support English
and German. The panel and the configuration flow share the same English
enrollment phrases. The setup checklist shows the next unfinished step above
your voices and collapses once setup is complete. Use the menu button at the
top left to return to the Home Assistant sidebar.

| Where | What you can do |
| --- | --- |
| **Voices** | Enroll someone, resume a draft, check the active profile or replace one recording. |
| **Review** | Play recent requests, correct matches and see whether different thresholds would help. |
| **Test** | Follow a real satellite request from transcription to the identity Assist used. |
| **Settings** | Choose providers, adjust the speaker wait, change retention or delete local data. |

![Voices during enrollment with three saved takes](docs/images/voices.png)

---

# Enrolling a speaker

1. Open **Voices**. Choose a Home Assistant user from the name at the top
   or from **Household voices**.
2. Use **Satellite** with the microphone and room you normally speak in.
   The panel selects it first when available. Choose **This device** or
   **WAV file** to use a different recording source.
3. Read the displayed phrase naturally. For a browser recording, select
   **Start recording**, then **Stop**. Play the take, then choose **Retake**
   or **Use this take**. The latter saves the draft to Home Assistant.
4. Save any five clear, distinct takes. Vary distance and speaking volume
   within your normal range. Select a numbered phrase to retake it. A sixth
   phrase is optional. Repeated audio at the same sample rate does not count
   twice, even if the WAV container differs.
5. Choose **Create profile**. After training, try **Test this voice on a
   satellite** with a fresh request or **Test a recording** with a new take.

### Browser microphone enrollment

Browser recording uses the normal browser microphone permission. Most browsers
only expose microphone APIs in a secure context, normally **HTTPS** or
`localhost`.

The level meter shows microphone input and the countdown shows the time left. If you switch tabs after recording
starts, **Stop** and **Cancel** stay visible with the original name and phrase.
Changing tabs while permission is pending cancels the request. Recording stops
after 30 seconds or when you leave the panel.

**WAV file** works without a browser microphone. Choose an uncompressed
16-bit PCM WAV at 8–96 kHz, up to 16 MiB. Select **Use this take** after
checking playback. You can also select local media in the integration options.

### Satellite enrollment

Wait for the satellite to be idle and choose **Prompt satellite**. Repeat
the phrase once. Use both proxies on that satellite. When the transcription
step cannot verify the room, the Conversation proxy must confirm the same
turn before Home Assistant saves it. Verified enrollment replies stay out of
command handling even if a recording cannot be saved.

Select **Cancel** to stop waiting. The prompt expires after 90 seconds or if
the satellite disconnects or stops listening before the proxy receives the
turn. If a recording fails, select that phrase and try again. A new recording
in another browser can change the draft. Review any conflict before saving.

### Retraining a user

In **Voices**, select the person and use **Replace one recording** to
choose a recording to retake. Record or import a replacement, then select
**Apply replacement**. The browser and satellite use the original
guided phrase when it is available. Use **Start a new draft** to replace the full set.

Retraining updates only the selected person. A duplicate warning means at least
two clips have the same decoded audio. Use different takes for better coverage.
After training, check how many recordings were used. Excluded numbers refer to
the original list, including any unusable clips before them. If a single
replacement fails the checks, the backend leaves the previous recording in
place. Retake the replacement or discard its draft.

### Recovering an interrupted update

While **Checking training status** is visible, keep the recordings and let HA
reconcile the operation. Matching may pause for that person. Closing the sidebar
does not cancel training. Reopen **Voices** or select **Check status**. HA checks
the committed revision after a lost response or interruption. It resumes
unfinished work on reload or restart. Wait for the update to finish before
changing backend settings or submitting another enrollment. If the native
form reports a busy profile, resubmit the same form once training finishes.
A rejected draft stays available for correction. If HA cannot read a WAV,
restore access or capture a fresh set.

After changing backend, review **Confirm the backend profile** before selecting
**Rebuild from saved recordings**. Only confirm a service you intend to receive
the WAVs. A newer or unpaired remote copy is excluded until you approve the
replacement. Use a separate backend for each installation.

### When profile storage needs repair

If the app cannot determine which files were committed, it keeps `/health`
available and pauses matching and writes. **Voice profile recovery needed**
appears in **Settings → System → Repairs**. Back up the entire embeddings
directory, HA configuration and enrollment media before doing anything else.

- To preserve the previous model state, restore a known-good backup and
  restart the app. Check storage permissions and free space.
- For a damaged transaction journal, the repair can offer a rebuild.
  Verify the file and profile counts. Confirmation moves the active model's
  profiles, backups and journal into a private quarantine folder and starts
  with no active voices. HA checks the saved recordings before requesting
  this change, then rebuilds from them. Profiles without usable recordings
  may require fresh enrollment. Closing the repair leaves the files in place.
- If the files change, HA cannot verify the recordings or the app cannot
  safely copy the files, resolve the reported problem before retrying.
  Keep quarantine folders protected until you have checked the new profiles.
  They contain voice data and are outside normal profile cleanup.

### Removing a profile

In **Voices**, open **Manage profile → Remove selected voice** or find a former user under
**Inactive or deleted accounts**. Review the counts and confirm. HA removes the
local profile, its managed WAVs, unfinished recordings and pending training
copies. The integration requests removal of the paired embedding and its
matching experimental copy. It leaves external WAVs, other installations'
profiles, existing backups, decision history and the HA account alone.
Reserve the media folder `speaker_recognition_enrollment` for panel recordings.
Only the generated sample filenames in that folder, including those from
older releases, are eligible for automatic deletion.

Inactive accounts are excluded from matching. If someone left before finishing
enrollment, use **Discard recordings** under **Inactive or deleted accounts** to
remove their draft. Profile removal remains an explicit administrator action.
If an engine is offline, check the panel for cleanup status. Switch back to
each previously used primary or shadow engine in the same role and reload the
integration to reconcile any deferred removals. Independently changed copies
are preserved. Use **Clear review audio** separately to
remove retained review clips.

If a managed WAV is locked or storage is unavailable, the panel reports
pending cleanup. Restore media access and reload the integration to retry.
Pending deletion survives a restart and does not include recordings still
referenced by an active profile.

---

# Testing a profile

## Test an unsaved take

Open an active profile in **Voices** and select **Test a recording**. Record
a fresh sentence or import a WAV, then choose **Test against active voices**.
Expand **Why this result?** to see how the recording scored and which
thresholds applied. End the test to discard the recording.

The same test is available when previewing an unsaved enrollment take.
Testing does not stage the audio, run an Assist command, add a review or
consume a live evaluation trial. Use a recording outside the training set
to check how well a profile performs.

The first recognition after the backend starts can be slower while the
recognition engine becomes warm. Later recognitions are normally faster.

## Live satellite test

1. In Home Assistant **Settings → Voice assistants**, choose the assistant
   assigned to your satellite. Select both Speaker Recognition proxies.
2. Open **Speaker Recognition → Test**. Choose the satellite and expected
   person, then select **Start test**.
3. Use the wake word within 90 seconds. Ask a harmless question your
   Conversation agent can handle, such as “Suggest three names for a garden
   shed.” The request runs normally.

A transcription on its own can be provisional. The result names the satellite
once the Assist task or Conversation source confirms it. Setup is verified
when both proxies handle the turn and Assist applies the expected identity.
A signed-in request keeps its existing user. In **Personalization only**, a
correct anonymous match completes setup as **Verified voice only**. Repeat the test
after changing profiles or permissions.

Sentence triggers and preferred local intents can answer a question such as
“What time is it?” before the Conversation proxy runs. Those paths do not
receive the identity from this proxy, even if STT recognised the speaker.
The proxies follow registered provider renames and forward provider audio
preferences, agent preparation and Home Assistant control support.

Open **Why this result?** to see similarity, the lead over the next voice,
the applicable thresholds and timings. Similarity measures how closely voices
match. A score of 0.8 does not mean an 80% chance of being right.
**Added to Assist** measures the wait after speech-to-text (STT) finishes.
Most recognition time can overlap with transcription.

Assist waits up to **300 ms** by default. Change it in the STT service under
**Settings → Audio processing and speaker wait**. If transcription fails or
returns blank text, HA cancels the identity wait immediately. Inference already
running on the service may finish.

Some providers, including Home Assistant Cloud's new speech-to-text engine,
detect the end of speech and return before the audio stream ends. On a
successful early return, speaker recognition starts with the audio the
provider read. The full recognition time then counts towards the wait limit.

If **Speaker wait expired** repeats, check **Review → Observed performance**
and try one 50 ms increase. Check both the number of correct identities
delivered to Assist and the extra wait. A busy service, a network timeout,
a stale profile, too little speech or a failed transcriber need different
remedies. See the suggestion beside each result.

Whisper analysis runs separately and may arrive after
the identity result. Automations that use whisper detection can listen for
`speaker_recognition_whisper_detected` and correlate it by `entity_id` and
`utterance_sequence`. The existing `speaker_recognition_detected` event still
reports the speaker result immediately, with `whisper_pending` indicating
whether background analysis was scheduled. A busy analyzer skips additional
turns.

---

## Last speaker sensors

To use a name in an automation, open the integration's entities under
**Settings → Devices & services**. Enable **Last speaker on …** for each
desired Assist satellite. These sensors start disabled. Their state is a
display name and their `satellite_id` attribute identifies the satellite.
Names can be shared by multiple people. Use them only for personalization.

Both proxies must handle the same request. The sensor reports a permitted
voice match, including in personalization-only mode, even when speaker notes
are off. A signed-in account alone never supplies a name. The next correlated
unknown or restricted match clears it. The state also expires after five
minutes and is not restored after a restart. The sensor clears the previous
name as soon as the satellite starts listening. Local intents that bypass
the Conversation proxy leave the sensor unknown. The earlier
`speaker_recognition_detected` event remains a recognition result, before
the Conversation proxy knows which satellite handled the request.

Other users and automations with access to the entity may see
the name. Recorder can keep its history after the state expires. Exclude the
entity from Recorder before enabling it if you do not want that history.

---

# Recognition calibration

Open **Review** to see pending requests. The badge counts the entire queue.
Use **Older** and **Newer** to move through it. **Reviewed** shows past labels.
Home Assistant keeps up to 200 recent decisions with scores, timings and
feedback. It does not store transcripts in decision history.

- Answer **Was this Alex?** or **Was this an unenrolled guest?** with **Yes**
  or **No**. After **No**, choose who spoke. Select **Unenrolled guest**
  only for a person without a profile. Judge the voice match even if Assist
  kept a signed-in account.
- New requests appear live. While listening to a clip or choosing a correction,
  use the new requests button when you are ready to see them.
- Use **Undo** to reverse the latest feedback edit. To revisit an older
  label, open **Reviewed → Change feedback**. Labels cannot change who
  handled an earlier command.
- **Ignore** dismisses a pending decision and deletes any retained review
  audio. **Ignore these …** applies to the displayed page. Check the count
  and how many clips will be deleted before confirming. Audio removal is final.

![The Review tab with a match and an unknown voice](docs/images/review.png)

Home Assistant retains up to ten playable review clips separately. Clips
survive restarts and may be included in backups. A clip can expire before
its decision does. Dismissal is confirmed after the decision is saved and
the audio removal is checked. An interrupted removal is retried at startup.

Under **Settings → Review audio**, choose whether to keep clips, a count of
1–10 and a maximum age of 0–3650 days. Each clip contains at most 30 seconds.
The existing default is ten clips and no age limit (0 days). The first limit
reached applies. Age expiry runs even when no new commands arrive and is checked
again at startup. Turning retention off clears review audio and prevents new
review clips. **Clear review audio** clears pending and reviewed recordings
without changing future retention. Neither action removes metadata, labels,
training copies or recordings in backups. HA still processes live speech for
recognition and any enabled diagnostics. Live audio comparisons use the same
retained review clip and become unavailable when it is cleared or expires.
Failed or empty transcriptions do not save a review clip.

Config entry diagnostics redact backend addresses, credentials, proxy sources,
voice sample references, enrollment details and the speaker note template.
Normal recognition logs omit user IDs and score maps. HA events and the
administrator panel still carry identity information for their intended uses.
Protect access to events, diagnostics, media, storage and backups.

Unfinished browser, satellite, or imported enrollment samples are saved as WAV
files within Home Assistant's managed media directory. Reopen **Voices** and
select the same person to resume the draft after a Home Assistant restart.
If media was unavailable at startup, restore access and reload the integration.
Unavailable recordings stay in the draft and are marked in **Voices**. You can
record the affected phrases again or discard the draft.
Choose **Manage draft → Discard unfinished recordings** to keep an existing
profile and remove the draft. Home Assistant cleans up abandoned enrollment
files at startup after a 24-hour grace period. Recordings referenced by
active profiles, recovery journals, saved drafts or pending promotions are
protected. Finish interrupted updates before editing the affected drafts.

**Observed performance** suggests a speaker wait per STT proxy after 20
evaluated turns. It rounds the measured 95th percentile of added delay up
to a 50 ms step and adds 50 ms, capped at 2000 ms. With timeouts it suggests
an incremental trial instead. No setting changes automatically.

## Threshold guidance

You can review your own commands to diagnose missed matches. An unenrolled
speaker is optional for setup, enrollment, and day-to-day use. If only your
own voice is in the review history, the panel shows how many past misses might
have been recovered and identifies false accepts as unmeasured. The current
settings stay in effect.

Threshold recommendations use at least 15 usable reviews across different
recording days. The analyzer groups recordings by their UTC capture date, tunes
on earlier days, and checks one candidate on the latest third of dates. The check
requires at least three enrolled trials. A looser setting also requires at
least three unenrolled trials on those later dates. A changed setting must
improve the weighted score without adding a wrong-person match or accepting more
unenrolled speech on the held-out recordings. Three trials are a starting point.
More speakers and conditions give a better picture of false accepts.

The recommendation deliberately treats applying the **wrong person's identity**
as more serious than failing to recognise somebody. It also distinguishes
misses that were already rejected by the backend, because changing the Home
Assistant threshold cannot rescue those cases.

Go to **Review → Improve accuracy** and select the Conversation proxy.
Choose **Apply recommendation** to save a verified change. If the evidence
or policy changed, refresh the analysis. Only anonymous turns with an
observed Conversation outcome for that proxy inform the identity threshold.
The calculation excludes account use blocked by voice permissions.
Signed-in turns can still inform acoustic matching.

With CAM++ running in the background, open **Compare with CAM++** to
[compare guest accepts, resident matches and timing](docs/campplus.md)
on the same labelled turns.

Home Assistant runs the calculation in its executor and shares the cached
result across concurrent requests. It replays the current backend gates before
testing each Conversation threshold. It excludes other engines, unrelated
proxies and scores from different profile revisions. Saving an unrelated
provider edit keeps the new thresholds. The panel asks before overwriting
conflicting unsaved edits.

**Observed performance** summarizes the last 200 retained turns across settings.
It separates backend results from voice identity applied to anonymous Assist
conversations. Existing authenticated contexts are preserved and excluded from
that second metric. Guest accepts use reviewed guest examples. Wrong identities
and misses use reviewed residents. Timeouts, insufficient speech, unavailable
results and paired shadow coverage use all retained turns. Skipped shadow work
therefore lowers coverage. Delay is the measured wait after transcription,
grouped by satellite or STT source. The panel reports the median and the
nearest-rank 95th percentile.

The 95% Wilson intervals describe the reviewed examples. A handful of selected
commands cannot establish household accuracy. For a separate evaluation, reserve
new days, rooms, microphones and consenting unenrolled speakers. Keep this final
set out of training and routine tuning. Include distance, background noise and
short requests. Compare the same turns and keep the default thresholds until
there is enough evidence to change them.

### Advanced recognition thresholds

Use **Settings → Recognition strictness** for everyday tuning. This minimum
similarity defaults to **0.55** for Resemblyzer or **0.45** for CAM++.
Expand **Advanced recognition thresholds** to set **Minimum lead**, the
required margin over the next person (default **0.05**). Both accept values from 0 to 1. With margin set to zero, any
positive gap is sufficient. Exact ties remain unknown. A single profile has no
competing margin. Lowering either threshold can increase incorrect identities.
The integration saves both settings separately for each model. Each Conversation
proxy can require a stronger match using the same score. Its optional
**Identity threshold** defaults to zero. A lower value there cannot undo a
backend rejection. Review existing proxy overrides when changing models.

The existing HA config entry persists the policy. HA sends it with each
recognition request and the authoritative backend applies and echoes it. This
avoids separate settings files, shared-backend global mutations, extra round trips,
and restart windows with stale defaults. The `/health` response includes the backend
default policy and capability. Responses to recognition requests identify the
applied policy. Entries without an override retain the defaults. If a service
cannot acknowledge the requested policy, Assist continues without a speaker
identity.

### Joint backend calibration

Threshold guidance also evaluates the backend's similarity and margin gates
against the existing bounded labelled history, including rejected decisions.
It uses the same earlier-day tuning and later-day validation as the conversation
recommendation, with usable raw similarity, margin, and candidate evidence.
Records with missing raw scores are omitted.
The search checks hundredth increments and the exact saved values. A wrong
identity costs five times as much as a miss. Ties favor fewer wrong identities,
then proximity to the current policy and finally stricter gates.

Expand **Compare on the same later recordings** to see the validation counts.
The analysis replays each proxy's identity minimum on applicable turns. A
setting that increases wrong speakers, guest accepts or weighted error for a
proxy on this evidence is rejected. **No better setting verified** leaves the
policy unchanged. Recommendations always require administrator approval.

### Improve a profile with reviewed Assist clips

In **Review → Reviewed**, choose **Add to voice profile** on a retained
recording you explicitly confirmed for an active resident. Check the source
and date. Select different real requests from the rooms that matter. A
prediction alone cannot add a recording.

Promotion saves a separate training copy. To train, open **Voices**, choose
the person and select **Update with confirmed clips**, or finish a full
enrollment draft to train both sets together. A single-recording replacement
leaves the queue pending. A rejected update leaves the original profile in
place. Some older backends need an update before they can verify every
queued clip in a batch.

A training copy survives expiry of the playable review clip. If its label
leaves the 200-decision history or becomes invalid, select **Discard** beside
that copy. The other queued clips and draft stay intact. To change a label
used by an active profile, replace that recording or rebuild the set first.

The staged media index uses a small versioned Home Assistant Store so pending clips
survive restart without entering the live voice-sample configuration prematurely.
It holds at most 24 pending clips overall, with at most six promoted clips per user
across pending and current training material. Only explicit promotions gain this
managed training lifetime. Review audio follows the separate retention settings
and metadata is limited to 200 decisions. No automatic self-training is performed.

### Advisory enrollment embedding checks

**Recording quality** shows the optional background check for each saved take.
Record a new take for missing, repeated or unusable audio. A take that sounds
different from the others is a suggestion to listen again. The details include
internal consistency and, when available, similarity to the existing profile.
If the backend cannot preview a take, it remains available for training.
Preview never writes a trained profile.

The preview reuses training's normalization and outlier diagnostics.
Resemblyzer also flags average consistency below 0.5. CAM++ checks each
take against the remaining non-outliers using its default 0.45 similarity minimum.
These warnings are advisory. Final training
still performs its existing minimum-sample, outlier and transactional checks.
Successful preview embeddings are cached only in backend memory, keyed by engine,
sample rate and audio hash, for up to 15 minutes and at most 48 samples. Training
can reuse those embeddings while rerunning all profile checks. No cache is used on
normal Assist recognition and no audio is retained in this cache.

Analysis is on capture only, coalesces rapid retakes, ignores stale results, and is
cancelled on integration unload. Each request handles at most six phrase samples plus six explicitly promoted clips.
Promoted Assist clips are labelled separately and analysed when promoted, too.
Live recognition gets priority between preview and training samples on one
model worker. One live request can wait up to 180 ms by default for the worker.
A full slot or an expired wait produces HTTP 503. A newer preview for the same
speaker supersedes an older one. The service rechecks profile revisions before
publishing training results. See
[CPU thread tuning and service timings](speaker_recognition_addon/README.md#cpu-threads).

### Cross-speaker profile health

Choose a person under **Voices** and open the details under **Voice check**.
The comparison uses only currently eligible profiles and their revisions. It
shows consistency, the nearest other voice and separation (one minus cosine
similarity, from 0 to 2). Higher separation means the voices are farther apart.
The panel identifies unavailable checks, including a paused voice or no other
enrolled voice. A flagged recording can be replaced individually when its
original position is known.

For Resemblyzer, separation below 0.10 prompts a review warning. Stored samples are
flagged when another profile's similarity is at least 0.80 and the sample's
own-versus-other similarity gap is at most 0.05.

CAM++ leaves each take out of its own profile before comparing it with other
voices. A competing score of at least 0.45 within 0.05 of the remaining
profile's score or beating it triggers a warning. A warning against the nearest
voice or centroid separation of 0.05 or less also flags the pair. These checks
use model defaults independently of live overrides. They never alter training
or matching decisions.

For newly trained profiles, sample numbers identify the original one-based
recording positions even when another recording was excluded. Older archives
without stored numbers can only show positions in their retained set. A
centroid-only file cannot identify individual recordings.

Diagnostics use a short, consistent snapshot of existing profile/sample embeddings;
there is no additional model inference, background ML job, or persisted derived
state. Retraining and removing profiles are reflected on the next refresh. The
admin-only HA endpoint resolves active eligible users to their display names.
An older or temporarily unavailable backend leaves profile health unavailable
without affecting recognition or enrollment.

---

# Using Speaker Recognition with Home Assistant voice

Speaker Recognition does **not** replace your existing speech-to-text provider
or conversation agent. Instead, it wraps them with optional proxy entities.

## STT proxy

The **STT proxy** wraps an existing Home Assistant speech-to-text entity.

Your normal STT provider still converts speech into text, while Speaker
Recognition analyses the same voice input to determine who was speaking.

To add it:

1. Open **Settings → Devices & services**.
2. Open Speaker Recognition and choose **Add STT proxy**.
3. Select the speech-to-text entity you already use.

Speaker recognition and speech-to-text are performed in parallel where
possible. If speaker recognition fails, the original STT result is still
returned.

## Conversation proxy

The **Conversation proxy** wraps an existing Home Assistant conversation agent.
It consumes the recognition result correlated to that exact Assist turn.

To add it:

1. Open Speaker Recognition under **Settings → Devices & services**.
2. Choose **Add Conversation proxy**.
3. Select your existing conversation agent.
4. Choose **Voice identity permissions**. Leave **Minimum confidence** at zero
   unless this proxy needs a stricter minimum than the active voice model.

Review **Voice permissions** in the panel's **Settings** for each proxy.
After upgrading a proxy with no saved policy, open **Settings → System →
Repairs** in Home Assistant. The notice links to that proxy's setting.
Choose an option and select **Save service** to clear the notice, even
when keeping the default.

| Choice | What happens on an anonymous request with an accepted match |
| --- | --- |
| **Personalization only** | Assist keeps the request and chat session anonymous. Enable the [speaker note](#speaker-note) separately to tell an AI agent the matched name. |
| **Non-administrator accounts** (default) | Assist can act as a matched ordinary user. Administrator and owner matches supply neither account nor name to the agent. |
| **Names for everyone, accounts for non-admins** | Assist can act as a matched ordinary user. Administrator and owner matches stay anonymous but can supply a name to the optional speaker note and last speaker sensor. |
| **All accounts, including administrators** | Assist can also act as the matched administrator or owner. A mistaken match could grant those privileges to a guest. |

Signed-in requests keep their existing account. A voice permission controls
use of a match by the proxy. The underlying agent can still perform whatever
actions it already permits on anonymous requests. Restrict its exposed tools
and entities accordingly.

Your original conversation agent continues to handle the request.

The proxy also streams whenever that agent does: if the wrapped agent supports
streaming and the pipeline's text-to-speech engine accepts streaming input, speech
starts while the agent is still answering. Otherwise the turn returns one complete
answer as before. No setting is needed. Home Assistant generally starts streaming
after about 60 characters; a tool call after some text can also trigger streaming.

### Speaker note

When the proxy applies an account, the agent can read the Home Assistant user
of the turn as `user_name`. Recognition can change between two
sentences, for example on a very short one. Home Assistant then renders a new system
prompt. Anthropic can reject thinking blocks from earlier turns when the system
prompt changes, causing an API error.

**Write a speaker note into every message** puts who is speaking in front of each
message, so speaker details can be removed from the system prompt.

```text
[Speaker: Alex] What's my name?
[Speaker: unknown] Turn it up a bit.
```

To use it:

1. In **Speaker Recognition → Settings**, find your Conversation proxy.
   Under **Voice permissions**, turn on **Include a speaker note** and select
   **Save service**. The switch is off by default and independent of account
   permissions. Edit the note template under **Devices & services** in the
   proxy's options.
2. Remove `user_name` and personal details from the agent's prompt.
3. Tell the agent in its prompt what the note means, and not to read it aloud.

This option does not freeze the system prompt or remove stored thinking blocks.
Home Assistant can still regenerate the prompt when the user changes, including
API-provided instructions, exposed entities, or the current time. Agents without
a clock tool may receive a changing time prompt even if their own instructions
are static. Speaker notes therefore reduce speaker-related prompt changes but
do not guarantee protection against every Anthropic thinking-signature error.

The note is a template with `user_name`, `user_id`, `device_id` and `satellite_id`, so
it can carry preferences of the current speaker, and only theirs:

```jinja
[Speaker: {{ user_name or "unknown" }}.
{%- if user_name %} Preferences: {{ states("input_text.preferences_" ~ (user_name | slugify)) }}.{% endif %}]
```

Only use it with AI agents: the built-in Home Assistant agent does not understand the
extra text. If the template fails, the sentence is sent without a note. The note
describes the speaker for the agent and grants no permissions, which still depend on
the Home Assistant user of the turn.

On Home Assistant 2026.11 and later, the proxy temporarily assigns an anonymous
active chat session to an eligible recognized user while the wrapped agent runs,
then restores the prior owner, including on failure or cancellation. It does not
replace an existing named owner. This compatibility behavior relies on Home
Assistant's internal session ownership fields.

> [!NOTE]
> For live satellite recognition, the Assist pipeline needs to use both the
> Speaker Recognition STT proxy and Speaker Recognition Conversation proxy.

---

# How speaker recognition works

You do not need to understand the recognition system to use the integration,
but in simplified terms:

1. You provide several recordings of a person's voice.
2. Speaker Recognition converts those recordings into mathematical voice
   embeddings.
3. It retains both a combined profile and useful information from the
   individual enrollment samples.
4. New speech is compared with the enrolled profiles.
5. A match must satisfy the backend's similarity/ambiguity checks before it can
   be considered for the additional Home Assistant confidence threshold.

[Resemblyzer](https://github.com/resemble-ai/Resemblyzer) is the default.
You can [compare CAM++ and switch models](docs/campplus.md) without
re-recording readable enrollment WAVs. Compare both household and guest
voices on the microphones you actually use before relying on a new setting.
A high score cannot verify identity.

---

# Troubleshooting

Home Assistant checks backend health every minute while loaded. After two
consecutive failures, check **Settings → System → Repairs** and the Voices
panel. The warning clears on recovery. Setup failures use Home Assistant's
normal retry schedule.

Before uninstalling, use **Voices** to remove any profiles you no longer need.
Then open **Settings → Delete local data**. Check the counts before confirming. This admin-only
action clears decisions, labels, review audio, experimental model comparisons,
draft recordings, pending training copies and obsolete recovery journals for
all users. It disables review recording. New commands can still create decision
metadata while the integration is running. If cleanup is interrupted, restore
access to storage and media and repeat the action.

Active profiles, their training files and recovery journals, connection settings,
unrelated media, shared backend data and existing backups are preserved.
Uninstalling alone does not run cleanup.

## Speaker Recognition does not appear in HACS

Make sure the repository was added as a **Custom repository** with the type set
to **Integration**:

```text
https://github.com/conorod1992/speaker-recognition
```

Then search for **Speaker Recognition** again in HACS.

## Speaker Recognition does not appear under Devices & services

After downloading a custom integration through HACS, Home Assistant normally
needs to be restarted before the integration becomes available.

Restart Home Assistant and then go to:

**Settings → Devices & services → Add integration**

## Home Assistant cannot connect to the backend

Check that:

- the Speaker Recognition app is running;
- port `8099` is available;
- the backend URL contains the correct Home Assistant/server IP address; and
- the URL begins with `http://` unless you have separately configured HTTPS.

Remote backend API requests are authenticated by default. For a standalone
backend, test the health endpoint with the same token configured in Home
Assistant:

```bash
curl -H "Authorization: Bearer YOUR_TOKEN" \
  http://SPEAKER_RECOGNITION_HOST:8099/health
```

A healthy service should return JSON containing:

```json
{
  "status": "healthy"
}
```

A browser opening `/health` directly from another machine will normally receive
`401 Unauthorized`, because the browser is not sending that bearer token. The
Home Assistant OS/Supervised add-on path remains trusted through the Supervisor
gateway.

## Browser microphone recording is unavailable

Browser microphone access normally requires HTTPS (or localhost). If your Home
Assistant frontend is not in a secure browser context, use satellite enrollment
or the existing WAV selection flow instead.

## A WAV sample is rejected

The fallback WAV enrollment flow expects a local, uncompressed **16-bit PCM
WAV** file with enough usable audio. Renaming an MP3 file to `.wav` does not
convert its audio encoding.

## Recognition is unreliable

Speaker recognition is affected by recording conditions.

For better results:

- use clear recordings with little background noise;
- speak naturally during enrollment;
- avoid recordings that are extremely quiet or distorted;
- use enrollment recordings made in conditions reasonably similar to normal
  voice use;
- use **Test** to check the real microphone/path; and
- retrain the affected user if their original samples were poor.

If a missed recognition was already rejected by the backend, lowering only the
Home Assistant conversation threshold will not fix it.

---

# Updating

Back up HA configuration and enrollment media together with the backend
embeddings. Pause the old integration during the upgrade, especially when
moving to an existing backend. Old releases can request full-roster deletion.
Update the backend and check `GET /health` for `profile_protocol: 1`. Then
update and re-enable the HA integration. The tracked release
version stays unchanged until the Release workflow runs.

On an in-place upgrade, matching configured users can keep their existing
profiles. Empty setup never clears an existing backend. Missing profiles are
restored one person per request. HA retries incomplete updates after a restart.
When the backend reports a changed roster during Assist, the affected turn
continues without voice identity. HA checks the current revisions in the
background, restores missing profiles, and pauses independently changed
profiles for administrator review.

A private, per-entry HA Store records intended media references and operation
receipts. The backend journals staged archive changes before replacing files.
Run a single writer per embeddings directory. Older backends lack revision
checks. Single-recording replacement requires the updated backend, and legacy
cleanup cannot detect a concurrent change made by another client.

Changing the URL scheme, host or effective port clears the saved credential
for the new address. Set a new token in the integration's connection settings.
Home Assistant migrates legacy credentials to a single origin-bound config entry field on
setup. Clearing or replacing a token removes the old value from the active
configuration. Revoke old tokens at the backend if backups may contain them.
A blank password keeps it on the same origin. The clear option removes it from
use. Enter the final URL directly because HA does not follow backend redirects.

## Updating the integration

Updates to the Home Assistant integration are delivered through HACS.

Open **HACS** and install an available Speaker Recognition update in the same
way as other custom integrations. Restart Home Assistant if prompted.

## Updating the app

Updates to the Speaker Recognition app appear through Home Assistant's app /
add-on update system.

Your enrolled voice profiles are stored separately from the application and
should remain available after ordinary updates or restarts.

---

# Advanced installation

The sections below are intended for users running Speaker Recognition outside
Home Assistant OS/Supervised, or for developers integrating directly with the
service.

## Docker

The recognition backend can be run as a standalone Docker container:

```bash
docker run -d \
  -p 8099:8099 \
  -e API_TOKEN="replace-with-a-long-random-token" \
  -v ./embeddings:/data/embeddings \
  ghcr.io/conorod1992/speaker-recognition:latest
```

Then configure the Home Assistant integration to use the address of that
server, for example:

```text
http://192.168.1.50:8099
```

Enter the same value from `API_TOKEN` in the integration's **Backend API token**
field. Remote standalone backends reject unauthenticated requests by default.
The Home Assistant OS/Supervised add-on path does not require this token because
the Supervisor gateway is trusted locally.

---

# REST API

The recognition backend also exposes a REST API for advanced integrations.
Remote callers must send `Authorization: Bearer <token>` unless insecure remote
access has been explicitly enabled. Loopback and the normal Supervisor gateway
remain trusted locally.

## `GET /health`

Returns the current backend status and information about persisted enrolled
users.

Example:

```json
{
  "status": "healthy",
  "trained": true,
  "enrolled_users": [
    "Alice",
    "Bob"
  ]
}
```

The example shows a subset of the response. A versioned service also returns
`profile_protocol`, `profile_revisions`, `shadow_profile_revisions`,
`profiles_busy` and `invalid_profile_count`. A busy snapshot cannot confirm a
commit. A damaged archive is isolated from other profiles. Inspect storage and
restore a backup if an archive is unreadable.

Home Assistant uses this persisted status during setup. A normal Home Assistant
restart or integration reload does not retrain every enrolled user.

## `POST /train`

Provide at least three usable recordings per speaker. The sidebar asks for five.
Replace each placeholder with a distinct Base64 encoding of mono, signed
little-endian PCM16 samples, without a WAV header. A request can contain up to
48 samples and 64 MiB of decoded audio in total, up to 12 MiB per sample.

```json
{
  "transaction": {
    "operation_id": "74bff298927c46e09ff834c14b11d3b9",
    "expected_revision": null
  },
  "voice_samples": [
    {"user": "Alice", "audio": {"audio_data": "<pcm-1>", "sample_rate": 16000}},
    {"user": "Alice", "audio": {"audio_data": "<pcm-2>", "sample_rate": 16000}},
    {"user": "Alice", "audio": {"audio_data": "<pcm-3>", "sample_rate": 16000}}
  ]
}
```

For a versioned update, submit one speaker and generate a fresh 32-character
lowercase hex operation ID. Use `null` only to create a missing profile. To
replace an existing profile, supply its exact current revision. An optional
one-based `required_sample` makes rejection of that recording reject the whole
update. The response includes `profile_revisions`, `accepted_samples`,
`failed_samples`, `outlier_samples` and `rejected_samples`. The operation ID is
the new revision. Repeat the identical request after a lost response to recover
the current receipt. A stale revision or conflicting reuse returns HTTP 409.
Unversioned multi-user requests still work and lack the conflict check.

## `POST /profiles/sync`

Supply an explicit `desired_users` list and `remove_revisions` map. For example,
to keep Alice and remove a specific revision of Bob, send

```json
{
  "desired_users": ["Alice"],
  "remove_revisions": {"Bob": "79a499d0a6b9403abfa3930a67afd007"}
}
```

Use `"remove_revisions": {}` for a read-only check. If a targeted revision
has changed, refresh before confirming removal. **Omitting the map retains
legacy full-roster deletion semantics.** An empty list without a scope removes
every loaded profile. Missing lists, unexpected fields and blank user IDs are
invalid. The shadow sync endpoint uses the same contract.

## `POST /recognize`

Attempts to identify the speaker in supplied audio.

Example request:

```json
{
  "audio": {
    "audio_data": "base64-string",
    "sample_rate": 16000
  }
}
```

A recognition result includes the candidate and decision information used by
the Home Assistant integration, including similarity, margin and whether the
backend accepted the match. To restrict competition to specific current
profiles, include a `profile_revisions` map of speaker IDs to observed revisions.
A stale scope returns HTTP 409. An exact tie always yields an unknown speaker.

---

# Python client

The repository includes a Python client for advanced applications that need to
communicate with the Speaker Recognition service directly. This fork is **not
published to PyPI**.

For development or direct use, clone the repository and install it locally:

```bash
git clone https://github.com/conorod1992/speaker-recognition.git
cd speaker-recognition
python -m pip install .
```

To include the recognition server dependencies:

```bash
python -m pip install ".[server]"
```

The package currently supports Python 3.9.

Release builds also attach the source archive and wheel to the corresponding
GitHub Release for advanced users who prefer a packaged artifact.

Example recognition request against an authenticated remote backend:

```python
import asyncio
import base64
from pathlib import Path

from speaker_recognition import SpeakerRecognitionClient
from speaker_recognition.models import AudioInput, RecognitionRequest


async def main():
    pcm = Path("query.pcm").read_bytes()  # mono signed PCM16 at 16 kHz
    async with SpeakerRecognitionClient(
        "https://voice.example.org",
        api_token="replace-with-the-backend-token",
    ) as client:
        result = await client.recognize(RecognitionRequest(
            audio=AudioInput(
                audio_data=base64.b64encode(pcm).decode("ascii"),
                sample_rate=16000,
            )
        ))

    print("Speaker", result.user_id if result.accepted else "Unknown")
    print("Diagnostic candidate", result.candidate_user_id)
    print(f"Cosine similarity score {result.similarity:.3f}")


asyncio.run(main())
```

---

# Backend configuration

The Home Assistant app uses these default settings:

```yaml
host: "0.0.0.0"
port: 8099
log_level: "info"
access_log: true
cpu_threads: 1
recognition_grace_ms: 180
embeddings_dir: "/share/speaker_recognition/embeddings"
model_cache_dir: "/share/speaker_recognition/models"
primary_engine: "resemblyzer"
shadow_engine: "none"
api_token: ""
allow_insecure_remote: false
```

For standalone installations, the backend also supports the following
environment variables:

| Variable | Purpose | Default |
| --- | --- | --- |
| `HOST` | Address the server listens on | `0.0.0.0` |
| `PORT` | API port | `8099` |
| `LOG_LEVEL` | Logging level | `info` |
| `ACCESS_LOG` | Enable HTTP access logging | `true` |
| `CPU_THREADS` | Native math and inference threads per operation, 1–64 or 0 for automatic | `1` in Docker and new app installs, `0` for the Python CLI |
| `RECOGNITION_GRACE_MS` | Maximum wait for one overlapping request, 0–500 ms | `180` |
| `EMBEDDINGS_DIR` | Voice-profile storage directory | `./embeddings` |
| `MODEL_CACHE_DIR` | Cache for optional model files | `./models` |
| `PRIMARY_ENGINE` | Active model, `resemblyzer` or [`campplus`](docs/campplus.md) | `resemblyzer` |
| `SHADOW_ENGINE` | Optional [`campplus`](docs/campplus.md) or [`ecapa_tdnn`](docs/ecapa-shadow-evaluation.md) comparison | `none` |
| `API_TOKEN` | Bearer token for non-local API clients | empty |
| `ALLOW_INSECURE_REMOTE` | Permit unauthenticated non-local clients | `false` |

Restart the service and reload the integration after changing engines.
Restart the service after changing the thread count. Compare the default
with one or two threads on your own hardware before choosing an override.
See [CPU thread tuning](speaker_recognition_addon/README.md#cpu-threads) for
the benchmark and the checks to make while Assist is in use.

---

# Development

## Requirements

For server development:

- Python 3.9
- [uv](https://github.com/astral-sh/uv)

The packaged backend/client currently supports Python 3.9.

## Set up the development environment

```bash
git clone https://github.com/conorod1992/speaker-recognition.git
cd speaker-recognition

uv sync --all-groups
```

Run the tests:

```bash
uv run pytest tests/ -v
```

The browser panel has behavioral regression tests using Node.js 24.15 or newer:

```bash
npm ci
npm test
```

For `tests_real_ha`, use the Home Assistant Python version and dependencies from
`.github/workflows/real-ha.yml`, then run:

```bash
python -m scripts.run_real_ha_tests tests_real_ha -v --tb=short --asyncio-mode=auto
```

The launcher imports Home Assistant before pytest auto-loads HTTP mocking
plugins, allowing HA to initialize its dependency aliases. This matches Home
Assistant's own test bootstrap and supports stable and upcoming versions.

Run linting:

```bash
uv run ruff check .
```

Run type checking:

```bash
uv run mypy --strict speaker_recognition
```

## Home Assistant compatibility and releases

Use a separate HA environment. CI resolves the Python version for the harness
and each additional compatibility probe. Harness 0.13.375 needs
`tests_real_ha/constraints-0.13.375.txt` for **every** pip install in the HA
test environment. The stable lane verifies dependency consistency. The newer
Core lanes deliberately override the harness's Core pin. They are separate
compatibility probes. Production installations do not use the test constraint.

The manual release runs the backend and frontend checks, stable HA suite,
container acceptance and HA bridge on the dispatch commit. Master must still
match that commit before building release artifacts. Both add-on architectures
are checked before the version bump. Keep tracked versions unchanged in feature
branches.

## Testing the panel

Use the Node version in `package.json` and an installed Chrome browser. Set
`CHROME_PATH` to an alternative Chromium executable if needed.

```bash
npm ci
npm test
npm run test:browser
```

The Chrome suite loads the registered modules with a simulated Home Assistant
connection and browser-generated audio. Set `PANEL_SCREENSHOTS` to an output
directory to save the tested views. The Integration Quality workflow keeps
these images as a short-lived artifact. To add a panel language, start with
`speaker-recognition-locales.js` in the integration's `www` directory.

## Running the server locally

```bash
uv run python -m speaker_recognition
```

Or specify the host and port:

```bash
uv run python -m speaker_recognition \
  --host 0.0.0.0 \
  --port 8099
```

## Add-on source synchronization

The Home Assistant app/add-on contains a committed copy of the recognition
package used as its Supervisor Docker build context.

After changing files under `speaker_recognition/`, synchronize that copy with:

```bash
python scripts/sync_addon_sources.py
```

Verify that it has not drifted with:

```bash
python scripts/sync_addon_sources.py --check
```

---

# Project structure

```text
speaker-recognition/
├── speaker_recognition/          # Recognition backend and Python client
├── custom_components/
│   └── speaker_recognition/      # Home Assistant integration
├── speaker_recognition_addon/    # Home Assistant app/add-on
├── tests/                        # Test suite
└── example_data/                 # Example audio files
```

---

# Contributing

Contributions, bug reports and feature suggestions are welcome.

If contributing code:

1. Fork the repository.
2. Create a feature branch.
3. Make your changes.
4. Run the relevant tests and checks.
5. Commit your changes.
6. Push your branch.
7. Open a pull request.

Please:

- use descriptive names;
- add type annotations where appropriate;
- add or update tests for behavioural changes; and
- keep changes focused where possible.

---

# Support

Start with [Troubleshooting](#troubleshooting) and the [upgrade guide](#updating).
This fork does not accept GitHub Issues. For a proposed change, see
[Development](#development) and [existing pull requests](https://github.com/conorod1992/speaker-recognition/pulls).
Keep API tokens, personal identifiers and voice recordings out of public reports.

---

# License

This project is licensed under the [MIT License](LICENSE.md).

## Acknowledgements

Speaker Recognition makes use of:

- [Resemblyzer](https://github.com/resemble-ai/Resemblyzer) for speaker voice
  embeddings
- [Home Assistant](https://www.home-assistant.io/)
- [FastAPI](https://fastapi.tiangolo.com/)

---

Made with ❤️ for the Home Assistant community
