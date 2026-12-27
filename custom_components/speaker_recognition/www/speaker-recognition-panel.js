class SpeakerRecognitionPanel extends HTMLElement {
  constructor() {
    super();
    this.attachShadow({ mode: "open" });
    this._hass = null;
    this._status = null;
    this._history = null;
    this._userId = "";
    this._feedbackSelections = new Map();
    this._sampleIndex = 0;
    this._replacementIndex = null;
    this._satelliteId = "";
    this._liveSatelliteId = "";
    this._liveTestSessionId = "";
    this._liveExpectedUserId = "";
    this._recording = null;
    this._recordingPending = false;
    this._recordingGeneration = 0;
    this._statusGeneration = 0;
    this._trainingPollTimer = null;
    this._pendingTraining = null;
    this._satelliteCapture = null;
    this._lastWav = null;
    this._lastTrainedUserId = null;
    this._message = "";
    this._liveMessage = "";
    this._historyMessage = "";
    this._busy = false;
    this._liveBusy = false;
    this._pollTimer = null;
    this._livePollTimer = null;
    this._qualityPollTimer = null;
    this._qualityPollAttempts = 0;
    this._recordingStopTimer = null;
  }

  set hass(value) {
    this._hass = value;
    if (!this._status) this._refresh();
  }

  connectedCallback() {
    if (this._status && this._hass) this._refresh(true);
    this._render();
  }

  disconnectedCallback() {
    if (this._satelliteCapture) this._cancelCapture();
    if (this._pollTimer) clearTimeout(this._pollTimer);
    if (this._livePollTimer) clearTimeout(this._livePollTimer);
    this._statusGeneration++;
    clearTimeout(this._trainingPollTimer);
    if (this._qualityPollTimer) clearTimeout(this._qualityPollTimer);
    this._clearLocalRecording();
  }

  _clearLocalRecording() {
    // A microphone prompt or file read may finish after the selected
    // person, recording, or the latest attempt has already changed.
    this._recordingGeneration++;
    this._recordingPending = false;
    clearTimeout(this._recordingStopTimer);
    this._recordingStopTimer = null;
    this._stopRecorderTracks();
    this._recording = null;
    this._stopRecordingPlayback();
    this._lastWav = null;
  }

  async _call(message) {
    if (!this._hass) throw new Error("Home Assistant connection is not ready");
    return this._hass.connection.sendMessagePromise(message);
  }

  async _refresh(silent = false) {
    if (!this._hass) return;
    const generation = ++this._statusGeneration;
    try {
      const status = await this._call({ type: "speaker_recognition/status" });
      if (generation !== this._statusGeneration) return;
      this._status = status;
      this._checkTrainingStatus();
      if (this._qualityPollTimer) clearTimeout(this._qualityPollTimer);
      if (this.isConnected && this._qualityPollAttempts < 30 && Object.values(this._status.enrollment_quality || {}).some(item => item.state === "analyzing")) {
        this._qualityPollAttempts += 1;
        this._qualityPollTimer = setTimeout(() => this._refresh(true), 1000);
      }
      if (!this._status.users.some(item => item.id === this._userId)) {
        this._clearLocalRecording();
        this._replacementIndex = null;
        this._userId = "";
      }
      if (!this._userId && this._status.users.length) {
        this._userId = this._status.users[0].id;
        this._sampleIndex = this._nextIncompleteSample(-1);
      }
      const replacement = this._status.replacement_drafts?.[this._userId];
      if (replacement != null && this._replacementIndex !== replacement) {
        this._replacementIndex = replacement;
        this._sampleIndex = 0;
        this._clearLocalRecording();
      }
      const enrollmentSatellites = this._status.enrollment_satellites || this._status.satellites || [];
      if (!this._satelliteId && enrollmentSatellites.length) {
        this._satelliteId = enrollmentSatellites[0].entity_id;
      }
      const availableSatellites = this._status.satellites.filter(satellite => satellite.available);
      if (!availableSatellites.some(satellite => satellite.entity_id === this._liveSatelliteId)) {
        this._liveSatelliteId = availableSatellites[0]?.entity_id || "";
      }
      if (!(this._status.backend_profiles || []).includes(this._liveExpectedUserId)) this._liveExpectedUserId = "";
      if (this._sampleIndex && this._sampleIndex >= this._status.phrases.length) {
        this._clearLocalRecording();
        this._sampleIndex = this._nextIncompleteSample(-1);
      }
      if (!silent) {
        this._message = "";
        await this._refreshHistory(true);
      }
    } catch (err) {
      if (generation !== this._statusGeneration) return;
      this._message = this._errorText(err);
      if (this.isConnected && (this._pendingTraining || this._trainingBlocked())) {
        clearTimeout(this._trainingPollTimer);
        this._trainingPollTimer = setTimeout(() => this._refresh(true), 5000);
      }
    }
    this._render();
  }

  async _refreshHistory(silent = false) {
    if (!this._hass) return;
    try {
      this._history = await this._call({ type: "speaker_recognition/decision_history" });
      if (!silent) this._historyMessage = "";
    } catch (err) {
      this._historyMessage = this._errorText(err);
    }
    this._render();
  }

  _errorText(err) {
    return err && (err.message || err.code) ? String(err.message || err.code) : String(err);
  }

  _stagedIndexes() {
    if (!this._status || !this._status.staged) return [];
    return this._status.staged[this._userId] || [];
  }

  _unavailableIndexes() {
    return this._status?.unavailable_drafts?.[this._userId] || [];
  }

  _readyIndexes() {
    const unavailable = this._unavailableIndexes();
    const quality = this._status?.enrollment_quality?.[this._userId]?.samples || {};
    return this._stagedIndexes().filter(index => !unavailable.includes(index))
      .filter(index => quality[index]?.assessment !== "insufficient_speech");
  }

  _nextIncompleteSample(afterIndex = -1) {
    const count = this._status && this._status.phrases ? this._status.phrases.length : 0;
    if (!count) return 0;
    const staged = new Set(this._readyIndexes());
    for (let offset = 1; offset <= count; offset++) {
      const index = (afterIndex + offset + count) % count;
      if (!staged.has(index)) return index;
    }
    return Math.min(Math.max(afterIndex, 0), count - 1);
  }

  _canUseMicrophone() {
    return Boolean(window.isSecureContext && navigator.mediaDevices && navigator.mediaDevices.getUserMedia);
  }

  async _startRecording() {
    if (this._recordingPending || this._recording || this._busy) return;
    this._clearLocalRecording();
    if (!this._canUseMicrophone()) {
      this._message = "Microphone access is unavailable here. Open Home Assistant over HTTPS, record with a voice satellite, or upload an existing WAV file from the integration options.";
      this._render();
      return;
    }
    const generation = this._recordingGeneration;
    this._recordingPending = true;
    this._message = "";
    this._render();
    let stream, context, source, processor;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      if (generation !== this._recordingGeneration || !this.isConnected) {
        for (const track of stream.getTracks()) track.stop();
        return;
      }
      const AudioContextClass = window.AudioContext || window.webkitAudioContext;
      context = new AudioContextClass();
      source = context.createMediaStreamSource(stream);
      processor = context.createScriptProcessor(4096, 1, 1);
      const chunks = [];
      processor.onaudioprocess = (event) => {
        chunks.push(new Float32Array(event.inputBuffer.getChannelData(0)));
      };
      source.connect(processor);
      processor.connect(context.destination);
      this._recording = { stream, context, source, processor, chunks, sampleRate: context.sampleRate };
      this._recordingStopTimer = setTimeout(() => this._stopRecording(), 30000);
      this._render();
    } catch (err) {
      this._stopRecorderTracks({ stream, context, source, processor });
      if (generation === this._recordingGeneration) {
        this._message = `Could not access the microphone: ${this._errorText(err)}`;
      }
    } finally {
      if (generation === this._recordingGeneration) {
        this._recordingPending = false;
        this._render();
      }
    }
  }

  _stopRecorderTracks(rec = this._recording) {
    if (!rec) return;
    try { rec.processor.disconnect(); } catch (_) {}
    try { rec.source.disconnect(); } catch (_) {}
    for (const track of rec.stream?.getTracks() || []) track.stop();
    rec.context?.close().catch(() => {});
  }

  async _stopRecording() {
    if (this._recordingStopTimer) clearTimeout(this._recordingStopTimer);
    this._recordingStopTimer = null;
    const rec = this._recording;
    if (!rec) return;
    this._stopRecorderTracks();
    const length = rec.chunks.reduce((sum, chunk) => sum + chunk.length, 0);
    const samples = new Float32Array(length);
    let offset = 0;
    for (const chunk of rec.chunks) {
      samples.set(chunk, offset);
      offset += chunk.length;
    }
    this._recording = null;
    if (samples.length < rec.sampleRate / 2) {
      this._message = "That recording was too short. Please try the phrase again.";
      this._render();
      return;
    }
    this._lastWav = this._encodeWav(samples, rec.sampleRate);
    this._render();
  }

  _encodeWav(samples, sampleRate) {
    const buffer = new ArrayBuffer(44 + samples.length * 2);
    const view = new DataView(buffer);
    const write = (offset, text) => {
      for (let i = 0; i < text.length; i++) view.setUint8(offset + i, text.charCodeAt(i));
    };
    write(0, "RIFF");
    view.setUint32(4, 36 + samples.length * 2, true);
    write(8, "WAVE");
    write(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    write(36, "data");
    view.setUint32(40, samples.length * 2, true);
    let pos = 44;
    for (let i = 0; i < samples.length; i++, pos += 2) {
      const value = Math.max(-1, Math.min(1, samples[i]));
      view.setInt16(pos, value < 0 ? value * 32768 : value * 32767, true);
    }
    return new Uint8Array(buffer);
  }

  _bytesToBase64(bytes) {
    let binary = "";
    const chunkSize = 0x8000;
    for (let i = 0; i < bytes.length; i += chunkSize) {
      binary += String.fromCharCode(...bytes.subarray(i, i + chunkSize));
    }
    return btoa(binary);
  }

  _stopAudio(audio) {
    if (!audio.paused) audio.pause();
    audio.removeAttribute("src");
    if (audio.readyState) audio.load();
  }

  _stopRecordingPlayback() {
    const current = this._recordingPlayback;
    if (!current) return;
    this._recordingPlayback = null;
    const { audio, url } = current;
    audio.onended = audio.onerror = null;
    this._stopAudio(audio);
    URL.revokeObjectURL(url);
  }

  async _playRecording() {
    if (!this._lastWav || this._recordingPending || this._recording) return;
    this._stopRecordingPlayback();
    const audio = new Audio();
    const url = URL.createObjectURL(new Blob([this._lastWav], { type: "audio/wav" }));
    const current = { audio, url };
    this._recordingPlayback = current;
    const failed = () => {
      if (current !== this._recordingPlayback) return;
      this._stopRecordingPlayback();
      this._message = "Could not play this recording. Check the WAV or record a new take.";
      this._render();
    };
    audio.onended = () => {
      if (current === this._recordingPlayback) this._stopRecordingPlayback();
    };
    audio.onerror = failed;
    try {
      audio.src = url;
      await audio.play();
    } catch {
      failed();
    }
  }

  async _importWav(file) {
    if (!file || this._busy || this._recordingPending || this._recording) return;
    this._clearLocalRecording();
    const generation = this._recordingGeneration;
    try {
      if (file.size > 16 * 1024 * 1024) throw new Error("WAV file exceeds the 16 MiB upload limit");
      const wav = await file.arrayBuffer();
      if (!this.isConnected || generation !== this._recordingGeneration) return;
      this._lastWav = new Uint8Array(wav);
      this._message = "WAV loaded. Play it back or choose Use this recording to save it.";
    } catch (err) {
      if (!this.isConnected || generation !== this._recordingGeneration) return;
      this._message = this._errorText(err);
    }
    this._render();
  }

  async _useRecording() {
    if (this._busy || !this._lastWav || !this._userId || this._recordingPending || this._recording) return;
    this._busy = true;
    this._message = "Saving sample…";
    this._render();
    try {
      this._qualityPollAttempts = 0;
      const savedIndex = this._sampleIndex;
      const quality = await this._call({
        type: "speaker_recognition/stage_sample",
        user_id: this._userId,
        sample_index: savedIndex,
        ...(this._replacementIndex == null ? {} : { replacement_index: this._replacementIndex }),
        wav_base64: this._bytesToBase64(this._lastWav),
      });
      const warnings = [];
      if (quality.too_quiet) warnings.push("audio level was low");
      if (quality.clipping) warnings.push("some audio clipped");
      const label = this._replacementIndex == null ? `Sample ${savedIndex + 1}` : `Replacement for recording ${this._replacementIndex + 1}`;
      this._message = `${label} saved as a draft (${quality.duration}s)` +
        (warnings.length ? `. Note: ${warnings.join(" and ")}.` : ".");
      this._clearLocalRecording();
      await this._refresh(true);
      if (this._replacementIndex == null) this._sampleIndex = this._nextIncompleteSample(savedIndex);
    } catch (err) {
      this._message = this._errorText(err);
    } finally {
      this._busy = false;
      this._render();
    }
  }

  async _startSatellite() {
    this._qualityPollAttempts = 0;
    if (!this._userId || !this._satelliteId || this._busy || this._recording || this._recordingPending) return;
    this._clearLocalRecording();
    this._busy = true;
    this._message = "The selected satellite will read the phrase, then listen for your reply…";
    this._render();
    try {
      const started = await this._call({
        type: "speaker_recognition/start_satellite_sample",
        user_id: this._userId,
        satellite_id: this._satelliteId,
        sample_index: this._sampleIndex,
        ...(this._replacementIndex == null ? {} : { replacement_index: this._replacementIndex }),
      });
      this._satelliteCapture = { satellite_id: this._satelliteId, session_id: started.session_id };
      if (!this.isConnected) return this._cancelCapture();
      this._pollForSatelliteCapture(this._sampleIndex, started.session_id);
      this._render();
    } catch (err) {
      this._busy = false;
      this._message = this._errorText(err);
      this._render();
    }
  }

  async _cancelCapture() {
    const capture = this._satelliteCapture;
    if (!capture) return;
    try {
      const result = await this._call({ type: "speaker_recognition/cancel_satellite_sample", ...capture });
      if (this._satelliteCapture !== capture) return;
      clearTimeout(this._pollTimer);
      this._satelliteCapture = null;
      this._busy = false;
      this._message = result.captured ? "Recording already saved. You can retake it." : "Capture cancelled. Retry when ready.";
      await this._refresh(true);
    } catch (err) {
      this._message = this._errorText(err);
    }
    this._render();
  }

  _pollForSatelliteCapture(index, sessionId) {
    clearTimeout(this._pollTimer);
    const started = Date.now();
    const capture = this._satelliteCapture;
    const poll = async () => {
      if (!this.isConnected || capture !== this._satelliteCapture) return;
      await this._refresh(true);
      if (!this.isConnected || !this._status || capture !== this._satelliteCapture) return;
      const completed = this._status.completed_satellite_captures || [];
      const failed = this._status.failed_satellite_captures || [];
      if (completed.includes(sessionId)) {
        this._message = this._replacementIndex == null
          ? `Sample ${index + 1} captured from the satellite.`
          : `Replacement for recording ${this._replacementIndex + 1} captured. Train to apply it.`;
        this._clearLocalRecording();
        if (this._replacementIndex == null) this._sampleIndex = this._nextIncompleteSample(index);
      } else if (failed.includes(sessionId) || Date.now() - started > 90000) {
        this._message = "No matching satellite recording was saved. Check the proxy settings and retry this phrase.";
      } else {
        this._pollTimer = setTimeout(poll, 1000);
        return;
      }
      this._satelliteCapture = null;
      this._busy = false;
      this._render();
    };
    if (this.isConnected) this._pollTimer = setTimeout(poll, 1000);
  }

  async _discardStagedEnrollment(user = this._userId) {
    const inactive = this._status?.inactive_drafts?.find(item => item.id === user);
    const question = inactive
      ? `Discard ${inactive.count} unfinished recording(s) for ${inactive.name}? This cannot be undone.`
      : "Discard unfinished voice recordings? Your active profile will be kept.";
    if (!user || this._busy || !window.confirm(question)) return;
    this._busy = true;
    this._render();
    try {
      const result = await this._call({
        type: "speaker_recognition/discard_staged_samples",
        user_id: user,
      });
      if (user === this._userId) {
        this._clearLocalRecording();
        this._replacementIndex = null;
      }
      this._message = `${result.discarded} unfinished recording(s) discarded. Active profile unchanged.`;
      await this._refresh(true);
    } catch (err) {
      this._message = this._errorText(err);
    } finally {
      this._busy = false;
      this._render();
    }
  }

  _trainingBlocked() {
    return this._status?.backend_loaded === false ||
      ["training", "retrying"].includes(this._status?.training_status?.state);
  }

  _checkTrainingStatus() {
    clearTimeout(this._trainingPollTimer);
    const progress = this._status.training_status || {};
    const pending = this._pendingTraining;
    const receipt = pending?.id && this._status.training_receipts?.[pending.id];
    const confirmed = pending && receipt === (pending.remove ? "removed" : "trained");
    const finished = pending?.id && progress.operation_id === pending.id && ["ready", "failed"].includes(progress.state);
    if (pending && finished && progress.state === "ready" && this._status.training_receipts && !confirmed) {
      this._message = "The profile update could not be confirmed. Refresh the profile before trying again.";
    } else if (pending && (confirmed || finished)) {
      this._pendingTraining = null;
      const success = confirmed || progress.state === "ready";
      const outcome = pending.remove ? "Voice profile removed." : (pending.index != null
        ? `Recording ${pending.index + 1} replaced.` : "Voice profile updated.");
      this._message = success ? [outcome, this._trainingSummary(this._status.training_details?.[pending.user])].filter(Boolean).join(" ") : progress.message;
      if (success && !pending.remove && (this._status.backend_profiles || []).includes(pending.user)) {
        this._lastTrainedUserId = pending.user;
        if (this._userId === pending.user && this._replacementIndex != null) {
          this._clearLocalRecording();
          this._replacementIndex = null;
        }
      }
    }
    if (this.isConnected && this._trainingBlocked()) {
      this._trainingPollTimer = setTimeout(() => this._refresh(true), progress.state === "training" ? 2000 : 10000);
    }
  }

  _trainingSummary(details) {
    if (!Number.isInteger(details?.accepted)) return "";
    const issues = [...(details.failed || []), ...(details.outliers || [])].map(Number).sort((a, b) => a - b);
    const duplicates = (details.duplicates || []).map(Number);
    return [
      `${details.accepted} recordings used.`,
      details.rejected ? `${Number(details.rejected)} excluded${issues.length ? " (" + issues.join(", ") + ")" : ""}.` : "",
      duplicates.length ? `Recordings ${duplicates.join(", ")} repeat earlier audio. Try fresh recordings for more variety.` : "",
    ].filter(Boolean).join(" ");
  }

  async _commitEnrollment() {
    if (this._busy || !this._userId || this._trainingBlocked()) return;
    const user = this._userId;
    const index = this._replacementIndex;
    const confirm = this._status.profile_conflicts?.[user];
    if (confirm && !window.confirm(`Rebuild ${this._userName(user)} on the selected backend using these Home Assistant recordings? This will replace any different backend copy.`)) return;
    this._busy = true;
    this._pendingTraining = null;
    this._lastTrainedUserId = null;
    this._message = index == null ? "Training the updated profile…" : `Checking replacement for recording ${index + 1}…`;
    this._render();
    try {
      const result = await this._call({
        type: "speaker_recognition/commit_enrollment",
        user_id: user,
        ...(confirm ? { replace_backend: confirm } : {}),
      });
      if (result?.pending && result.operation_id) {
        this._pendingTraining = { user, id: result.operation_id, index };
        this._message = "Checking training status. Your recordings are saved.";
      } else if (result?.committed === true || (result?.committed == null && !result?.pending && Number.isInteger(result?.samples) && result.samples > 0)) {
        const outcome = index == null ? "Voice profile updated." : `Recording ${index + 1} replaced.`;
        this._message = [outcome, this._trainingSummary(result.details)].filter(Boolean).join(" ");
        this._lastTrainedUserId = user;
        if (this._userId === user && this._replacementIndex != null) {
          this._clearLocalRecording();
          this._replacementIndex = null;
        }
      } else {
        this._message = "Training could not be confirmed. Refresh the profile before trying again.";
      }
      await this._refresh(true);
    } catch (err) {
      this._message = this._errorText(err);
      await this._refresh(true);
    } finally {
      this._busy = false;
      this._render();
    }
  }

  async _removeProfile(user) {
    const preview = this._status.removal_previews?.[user];
    if (!preview || this._busy || this._trainingBlocked()) return;
    const impact = [
      `Remove the voice profile for ${this._status.inactive_profiles?.find(item => item.id === user)?.name || this._userName(user)}?`,
      preview.paired ? "The paired backend voice and its configured shadow copy will be removed." : "This removes the local profile only. The unpaired backend copy will stay.",
      `This deletes ${preview.managed} managed recordings, ${preview.drafts} drafts and ${preview.promoted} pending training clips.`,
      `${preview.external} external WAVs, review history and the Home Assistant account will stay.`,
    ];
    if (!window.confirm(impact.join("\n\n"))) return;
    this._busy = true;
    this._pendingTraining = null;
    this._message = "Removing voice profile…";
    this._render();
    try {
      const result = await this._call({
        type: "speaker_recognition/remove_profile", user_id: user, confirmation: preview.confirmation,
      });
      if (result.pending) this._pendingTraining = { user, id: result.operation_id, remove: true };
      this._message = result.removed ? "Voice profile removed." : "Checking removal status…";
      if (user === this._userId) {
        this._replacementIndex = null;
        this._sampleIndex = 0;
        this._clearLocalRecording();
      }
      if (user === this._lastTrainedUserId) this._lastTrainedUserId = null;
      this._profileHealthUserId = null;
      await this._refresh(true);
      await this._refreshProfileHealth?.();
    } catch (err) {
      this._message = this._errorText(err);
      await this._refresh(true);
    } finally {
      this._busy = false;
      this._render();
    }
  }

  async _testProfile() {
    if (this._busy || this._recordingPending || this._recording || this._trainingBlocked()) return;
    if (!this._lastWav) {
      this._message = "Record an arbitrary phrase first, then choose Test profile.";
      this._render();
      return;
    }
    this._busy = true;
    this._render();
    try {
      const result = await this._call({
        type: "speaker_recognition/test_sample",
        wav_base64: this._bytesToBase64(this._lastWav),
      });
      if (!result.available) {
        this._message = "No trained speaker profile is currently available.";
      } else {
        const similarity = Number(result.similarity).toFixed(3);
        const margin = result.margin == null ? "n/a" : Number(result.margin).toFixed(3);
        this._message = `Candidate: ${result.candidate_user_id || "unknown"} · similarity ${similarity} · margin ${margin} · ${result.accepted ? "accepted" : "unknown/rejected"}`;
      }
    } catch (err) {
      this._message = this._errorText(err);
    } finally {
      this._busy = false;
      this._render();
    }
  }

  async _startLiveTest() {
    if (!this._liveSatelliteId) return;
    this._liveBusy = true;
    this._liveMessage = "Use this satellite's wake word and say a harmless command you normally use.";
    this._render();
    try {
      const started = await this._call({
        type: "speaker_recognition/start_live_test",
        satellite_id: this._liveSatelliteId,
        ...(this._liveExpectedUserId ? { expected_user_id: this._liveExpectedUserId } : {}),
      });
      this._liveTestSessionId = started.session_id;
      this._pollForLiveTest(started.session_id);
    } catch (err) {
      this._liveBusy = false;
      this._liveMessage = this._errorText(err);
      this._render();
    }
  }

  _pollForLiveTest(sessionId) {
    if (this._livePollTimer) clearTimeout(this._livePollTimer);
    const started = Date.now();
    const poll = async () => {
      if (!this.isConnected || this._liveTestSessionId !== sessionId) return;
      await this._refresh(true);
      if (!this.isConnected || this._liveTestSessionId !== sessionId) return;
      const result = this._status?.live_test_result;
      const matched = result?.session_id === sessionId;
      if (matched && result.conversation_checked) {
        const wasBusy = this._liveBusy;
        this._liveBusy = false;
        this._liveMessage = result.identity_applied
          ? (result.expected_user_id && result.expected_user_id !== result.user_id
            ? "Both proxies worked, but Assist used a different voice profile. Try again and review the profiles if that persists."
            : "Both proxies worked and applied the voice identity shown below.")
          : result.recognition_status === "timeout"
            ? "Both proxies worked, but identification took too long. Try again before adjusting settings."
            : result.recognition_status === "insufficient_speech"
              ? "Both proxies worked, but there was insufficient speech. Try speaking clearly into the satellite."
              : "Both proxies worked. Try a longer command in your normal voice and check your enrollment if it still misses.";
        if (wasBusy) await this._refreshHistory(true);
        this._render();
        if (result.whisper_pending && Date.now() - started < 90000 && this.isConnected
          && this._liveTestSessionId === sessionId) this._livePollTimer = setTimeout(poll, 1000);
        return;
      }
      if (Date.now() - started > 90000) {
        this._liveBusy = false;
        this._liveMessage = matched
          ? "The speech-to-text proxy received your request. Select the Speaker Recognition conversation proxy in this satellite's pipeline and try again."
          : "The speech-to-text proxy did not detect a request. Check that this satellite uses the pipeline with the Speaker Recognition speech-to-text proxy.";
        this._render();
        return;
      }
      this._livePollTimer = setTimeout(poll, 1000);
    };
    this._livePollTimer = setTimeout(poll, 1000);
  }

  _confirmedSpeaker(decisionId) {
    const row = this._history?.decisions?.find(item => item.decision_id === decisionId);
    return row?.accepted && row.user_id && !row.identity_eligible ? { actual_user_id: row.user_id } : {};
  }

  _recognitionOutcome(item) {
    if (!(item.accepted || item.identity_eligible) || !item.user_id) return "Not recognised";
    const name = this._escape(this._userName(item.user_id));
    return item.identity_applied === true ? `Recognised as ${name} (identity applied)`
      : item.identity_applied === false || !item.identity_eligible
        ? `Recognised as ${name} (identity not applied)` : `Recognised as ${name}`;
  }

  async _submitFeedback(decisionId, feedback, actualUserId) {
    const message = {
      type: "speaker_recognition/decision_feedback",
      decision_id: decisionId,
      feedback,
    };
    if (feedback !== "correct") message.actual_user_id = actualUserId;
    else Object.assign(message, this._confirmedSpeaker(decisionId));
    try {
      await this._call(message);
      this._feedbackSelections.delete(decisionId);
      this._historyMessage = "Feedback saved.";
      await this._refreshHistory(true);
    } catch (err) {
      this._historyMessage = this._errorText(err);
    }
    this._render();
  }

  _userName(userId) {
    if (!userId || !this._status) return userId || "Unknown";
    const user = this._status.users.find(item => item.id === userId);
    return user ? user.name : userId;
  }

  _formatMs(seconds) {
    return `${Math.round(Number(seconds || 0) * 1000)} ms`;
  }

  _renderLiveResult(result) {
    if (!result) return "";
    const candidate = this._escape(this._userName(result.candidate_user_id));
    const recognized = result.identity_applied && result.user_id
      ? this._escape(this._userName(result.user_id))
      : "No confident match";
    const similarity = Number(result.similarity || 0).toFixed(3);
    const margin = result.margin == null ? "n/a" : Number(result.margin).toFixed(3);
    const threshold = Number(result.threshold || 0).toFixed(2);
    const scoreRows = Object.entries(result.all_scores || {})
      .sort((a, b) => Number(b[1]) - Number(a[1]))
      .map(([userId, score]) => `<li>${this._escape(this._userName(userId))}: ${Number(score).toFixed(3)}</li>`)
      .join("");
    const outcome = result.identity_applied
      ? `✓ Recognised as ${recognized}`
      : !result.conversation_checked
        ? (this._liveBusy ? "Speech-to-text proxy verified. Waiting for the conversation proxy." : "Speech-to-text proxy verified. Conversation proxy still needs verification.")
        : result.recognition_status === "timeout"
          ? "Speaker identity timed out"
          : result.recognition_status === "insufficient_speech"
            ? "Insufficient speech"
          : result.identity_eligible
            ? "Speaker matched, but no voice identity was applied"
            : "No speaker was confidently recognised";
    return `<div class="result ${result.identity_applied ? "success" : ""}" role="status">
      <strong>${outcome}</strong>
      <details>
        <summary>Technical details</summary>
        <div class="metrics">
          <span><b>Best match</b><br>${candidate}</span>
          <span><b>Similarity</b><br>${similarity}</span>
          <span><b>Margin</b><br>${margin}</span>
          <span><b>Identity threshold</b><br>${threshold}</span>
          <span><b>Recognition time</b><br>${this._formatMs(result.recognition_seconds)}</span>
          <span><b>Added delay</b><br>${this._formatMs(result.added_latency_seconds)}</span>
          <span><b>Speech-to-text time</b><br>${this._formatMs(result.stt_seconds)}</span>
          <span><b>Audio length</b><br>${Number(result.audio_seconds || 0).toFixed(1)} s</span>
        </div>
        ${scoreRows ? `<details><summary>All voice scores</summary><ul>${scoreRows}</ul></details>` : ""}
      </details>
    </div>`;
  }

  _renderFeedbackActions(item, allowIgnore = false) {
    const decisionId = this._escape(item.decision_id);
    const applied = Boolean((item.accepted || item.identity_eligible) && item.user_id);
    const users = this._status?.users || [];
    const enrolled = (this._status?.enrolled_users || []).filter(id => users.some(u => u.id === id));
    const choices = enrolled.filter(id => !applied || id !== item.user_id)
      .map(id => ({ id, name: users.find(user => user.id === id)?.name || id }));
    if (applied) choices.push({ id: "__unknown__", name: "Someone not enrolled" });
    const savedSelection = this._feedbackSelections.get(item.decision_id);
    const selected = choices.some(choice => choice.id === savedSelection) ? savedSelection : "";
    return `<div class="feedback-actions" data-feedback-card="${decisionId}">
      <button class="secondary" data-feedback="correct">${applied ? "Correct" : "Correctly unknown (someone not enrolled)"}</button>
      ${choices.length ? `<select aria-label="Who actually spoke?" data-feedback-speaker>
        <option value="">Choose who spoke</option>
        ${choices.map(({id, name}) => `<option value="${this._escape(id)}" ${id === selected ? "selected" : ""}>${this._escape(name)}</option>`).join("")}
      </select>
      <button class="secondary" data-feedback="${applied ? "wrong_speaker" : "missed_speaker"}" ${selected ? "" : "disabled"}>${applied ? "Wrong person" : "Missed speaker"}</button>` : ""}
      ${allowIgnore ? `<button class="secondary" data-review-ignore="${decisionId}">Ignore</button>` : ""}
    </div>`;
  }

  _renderHistory() {
    const decisions = this._history && this._history.decisions ? this._history.decisions : [];
    if (!decisions.length) return `<p class="muted">No recognition results have been recorded yet.</p>`;
    return decisions.slice(0, 10).map(item => {
      const candidate = this._escape(this._userName(item.candidate_user_id));
      const outcome = this._recognitionOutcome(item);
      const margin = item.margin == null ? "n/a" : Number(item.margin).toFixed(3);
      const when = new Date(item.created_at).toLocaleString();
      let feedback = "";
      if (item.feedback) {
        const labels = { correct: "Correct", wrong_speaker: "Wrong speaker", missed_speaker: "Should have recognised speaker" };
        const actual = item.actual_user_id ? ` · actual: ${this._escape(this._userName(item.actual_user_id))}` : "";
        feedback = `<span class="feedback-saved">Feedback: ${labels[item.feedback] || this._escape(item.feedback)}${actual}</span>
          <details><summary>Change feedback</summary>${this._renderFeedbackActions(item)}</details>`;
      } else {
        feedback = this._renderFeedbackActions(item);
      }
      return `<div class="decision">
        <div><strong>${outcome}</strong> · candidate ${candidate}</div>
        <div class="muted">${this._escape(when)} · similarity ${Number(item.similarity || 0).toFixed(3)} · margin ${margin} · recognition ${this._formatMs(item.recognition_seconds)} · added latency ${this._formatMs(item.added_latency_seconds)}</div>
        ${feedback}
      </div>`;
    }).join("");
  }

  _renderEnrollmentQuality() {
    const quality = this._status?.enrollment_quality?.[this._userId];
    if (!quality) return "";
    if (quality.state === "analyzing") return `<p class="muted">Checking this recording…</p>`;
    if (quality.state === "unavailable") return `<p class="muted">This recording was saved. The optional quality check is temporarily unavailable.</p>`;
    const sampleLabel = index => Number(index) < 6 ? `Phrase ${Number(index) + 1}` : `Confirmed recording ${Number(index) - 5}`;
    const labels = {good: "Looks good", inconsistent: "Sounds different from the others — consider recording it again", insufficient_evidence: "More recordings needed before this can be checked", insufficient_speech: "Insufficient speech — record this sample again"};
    const items = Object.entries(quality.samples || {});
    const warnings = items.filter(([, item]) => item.duplicate || ["inconsistent", "insufficient_speech"].includes(item.assessment));
    return `<div class="result">
      <strong>${warnings.length ? "Some recordings may need another try" : "Recording quality check"}</strong>
      ${items.map(([index, item]) => `<p>${sampleLabel(index)}: ${labels[item.assessment] || "Could not check"}${item.duplicate ? ". Duplicate audio. Record a fresh take for more variety." : ""}</p>`).join("")}
      <details>
        <summary>Technical details</summary>
        <p>Internal consistency: ${quality.consistency == null ? "Not enough recordings yet" : Number(quality.consistency).toFixed(3)}</p>
        ${items.filter(([, item]) => item.profile_similarity != null).map(([index, item]) => `<p>${sampleLabel(index)}, existing-profile similarity: ${Number(item.profile_similarity).toFixed(3)}</p>`).join("")}
      </details>
    </div>`;
  }

  _render() {
    if (!this.shadowRoot) return;
    const s = this._status;
    const promoted = (s?.promoted_samples || []).filter(item => item.user === this._userId);
    const staged = this._stagedIndexes();
    const minimum = s ? s.minimum_samples : 5;
    const replacing = this._replacementIndex != null;
    const clips = s?.profile_clips?.[this._userId] || [];
    // Replacements share draft slot zero. Their original phrase can be different.
    const prompt = replacing ? clips.find(item => item.index === this._replacementIndex)?.prompt_index ?? 0 : this._sampleIndex;
    const phrase = s?.phrases?.[prompt] || "";
    const ready = this._readyIndexes();
    const unavailable = this._unavailableIndexes();
    const missingPromotions = !replacing && s?.unavailable_promotions?.includes(this._userId);
    const missingMessage = replacing ? "The replacement recording is unavailable." :
      `Missing audio for ${unavailable.length === 1 ? "phrase" : "phrases"} ${unavailable.map(i => Number(i) + 1).join(", ")}.`;
    const invalidDraft = missingPromotions || ready.length !== staged.length;
    const micAvailable = this._canUseMicrophone();
    const restoreError = s?.training_errors?.[this._userId];
    const progress = s?.training_status;
    const blocked = this._trainingBlocked();
    const unpaired = s?.profile_conflicts?.[this._userId];
    const canRebuild = unpaired && clips.length && !staged.length && !promoted.length;
    const summary = this._trainingSummary(s?.training_details?.[this._userId]);
    const enrollmentSatellites = s ? (s.enrollment_satellites || s.satellites || []) : [];
    const liveResult = s ? s.live_test_result : null;
    const liveSatellites = (s?.satellites || []).filter(satellite => satellite.available);
    const liveProfiles = s?.backend_profiles || [];
    const viewState = this._captureViewState();
    const previousNodes = Array.from(this.shadowRoot.childNodes);
    // The original and DSP clips can be byte-for-byte identical.
    const retainedAudio = new Set(this.shadowRoot.querySelectorAll("audio[src]"));
    const template = document.createElement("template");
    template.innerHTML = `
      <style>
        :host { display:block; box-sizing:border-box; padding:24px; color:var(--primary-text-color); background:var(--primary-background-color); min-height:100vh; }
        * { box-sizing:border-box; }
        .wrap { max-width:900px; margin:0 auto; }
        h1 { margin-top:0; font-size:28px; }
        h2 { margin:0 0 12px; font-size:20px; }
        .card { background:var(--card-background-color); border-radius:12px; padding:20px; margin:16px 0; box-shadow:var(--ha-card-box-shadow, 0 2px 6px rgba(0,0,0,.15)); }
        .row { display:flex; gap:12px; flex-wrap:wrap; align-items:center; }
        label { display:block; font-weight:600; margin:10px 0 6px; }
        select, button { font:inherit; }
        select { min-width:260px; padding:9px; border-radius:6px; background:var(--card-background-color); color:var(--primary-text-color); border:1px solid var(--divider-color); }
        button { padding:10px 15px; border:0; border-radius:8px; cursor:pointer; background:var(--primary-color); color:var(--text-primary-color, white); }
        button.secondary { background:var(--card-background-color); color:var(--primary-color); border:1px solid var(--primary-color); }
        button:disabled { opacity:.5; cursor:not-allowed; }
        .phrase { font-size:20px; line-height:1.45; padding:16px; border-left:4px solid var(--primary-color); background:var(--secondary-background-color); border-radius:6px; }
        .muted { color:var(--secondary-text-color); }
        .message { padding:12px; margin-top:12px; background:var(--secondary-background-color); border-radius:8px; }
        .samples { display:flex; gap:6px; flex-wrap:wrap; margin:12px 0; }
        .sample { padding:6px 9px; border-radius:999px; background:var(--secondary-background-color); }
        .sample.done { color:var(--primary-text-color); background:var(--card-background-color); outline:2px solid var(--primary-color); }
        .warning { color:var(--warning-color, #e67e22); }
        .result { margin-top:16px; padding:16px; border-radius:8px; background:var(--secondary-background-color); }
        .result.success { border-left:4px solid var(--success-color, #43a047); }
        .metrics { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:12px; margin-top:14px; }
        .metrics span { padding:10px; background:var(--card-background-color); border-radius:6px; }
        .decision { padding:14px 0; border-top:1px solid var(--divider-color); }
        .decision:first-of-type { border-top:0; }
        .feedback-actions { display:flex; gap:8px; flex-wrap:wrap; margin-top:8px; }
        .feedback-actions button { padding:7px 10px; }
        .feedback-saved { display:inline-block; margin-top:8px; font-weight:600; }
      </style>
      <div class="wrap">
        <h1>Speaker Recognition</h1>
        ${!s ? `<div class="card">${this._message ? `<p role="alert">${this._escape(this._message)}</p><button id="retryStatusBtn">Retry connection</button>` : "Loading…"}</div>` : !s.configured ? `<div class="card"><strong>Finish setting up the Speaker Recognition integration first.</strong></div>` : `
          <div class="card">
            <h2>Enroll or retrain a voice</h2>
            ${s.backend_unavailable || s.backend_loaded === false ? '<p role="alert">Recognition service unavailable. Check the app and connection settings. Your saved profiles are retained.</p>' : ""}
            <label for="userSelect">User</label>
            <select id="userSelect">${s.users.map(u => `<option value="${u.id}" ${u.id === this._userId ? "selected" : ""}>${this._escape(u.name)}</option>`).join("")}</select>
            ${blocked || restoreError || progress?.state === "failed" && (!progress.user_id || progress.user_id === this._userId) ? `
              <div id="trainingStatus" class="result" role="status" aria-live="polite">
                ${this._escape((!blocked && restoreError) || progress?.message || "Waiting for the backend. You can keep recording a draft.")}
                <button class="secondary" id="refreshTrainingBtn">Check status</button>
              </div>` : ""}
            ${summary ? `<p class="muted" id="profileTrainingDetails">Last training · ${this._escape(summary)}</p>` : ""}
            ${s.unmanaged_count ? `<p class="muted">${Number(s.unmanaged_count)} other backend profiles are outside this installation. These voices are excluded from matching.</p>` : ""}
            ${s.invalid_profile_count ? `<p class="warning">${Number(s.invalid_profile_count)} stored profiles could not be read. Check the backend storage and backups.</p>` : ""}
            ${s.shadow_conflict_count ? `<p class="warning">A different experimental profile was found. That copy was left unchanged and excluded from comparisons.</p>` : ""}
            ${s.changed_remote_count ? `<p class="warning">A backend profile changed independently during removal. Its newer copy was kept outside this installation.</p>` : ""}
            ${s.media_cleanup_pending ? `<p class="warning">Some old recordings could not be removed. Check media access. Cleanup will retry on reload.</p>` : ""}
            ${s.shadow_cleanup_deferred ? '<p class="warning">Re-enable the experimental engine to finish removing its voice profile copies.</p>' : ""}
            ${s.shadow_cleanup_pending ? `<p class="warning">The experimental engine still needs to finish profile removal. Home Assistant will retry.</p>` : ""}
            ${unpaired ? `<div class="result warningStatus"><strong>Confirm the backend profile</strong>
              <p>This voice is paused until you approve rebuilding it from Home Assistant recordings on this backend.</p>
              ${canRebuild ? `<button id="rebuildProfileBtn" ${blocked ? "disabled" : ""}>Rebuild from saved recordings</button>` : ""}
            </div>` : ""}
            ${unavailable.length ? `<p class="warning" role="status">${missingMessage} Restore media access and reload the integration, record again or discard the draft.</p>` : ""}
            ${missingPromotions ? '<p class="warning" role="status">A confirmed recording is unavailable. Restore media access and reload the integration or discard the pending copies.</p>' : ""}
            ${this._renderEnrollmentQuality()}
            ${clips.length && s.versioned_profiles === false ? '<p class="muted">Update the backend to replace a single recording safely.</p>' : ""}
            ${clips.length && s.versioned_profiles !== false && !staged.length && !replacing ? `<label>Replace one profile recording <select id="replaceSampleSelect" ${this._busy ? "disabled" : ""}><option value="">Choose a recording</option>${clips.map(clip => `<option value="${Number(clip.index)}">${Number(clip.index) + 1}. ${this._escape(clip.promoted ? "Confirmed Assist recording" : clip.phrase || "Recording")}</option>`).join("")}</select></label>` : ""}
            ${replacing
              ? `<p><strong>Replacing recording ${this._replacementIndex + 1}</strong> ${staged.length ? "" : '<button class="secondary" id="cancelReplaceBtn">Cancel replacement</button>'}</p>`
              : `<div class="samples">${s.phrases.map((_, i) => `<button class="sample ${ready.includes(i) ? "done" : "secondary"}" data-sample="${i}">${i + 1}${staged.includes(i) && !ready.includes(i) ? " !" : ready.includes(i) ? " ✓" : ""}</button>`).join("")}</div>`}
            <div class="phrase"><strong>${replacing ? "Replacement phrase" : `Phrase ${this._sampleIndex + 1}`}</strong><br>${this._escape(phrase)}</div>
            <label>Import WAV <input type="file" id="importEnrollmentWav" accept=".wav,audio/wav" ${this._busy || this._recordingPending || this._recording ? "disabled" : ""}></label>
            <h3>Record with this device</h3>
            ${!micAvailable ? `<p class="warning">Microphone unavailable. Import a WAV or use a voice satellite.</p>` : ""}
            <div class="row">
              ${micAvailable && this._recording ? `<button id="stopBtn">Stop recording (maximum 30 seconds)</button>` : micAvailable ? `<button id="recordBtn" ${this._busy || this._recordingPending ? "disabled" : ""}>${this._recordingPending ? "Waiting for microphone…" : "Start recording"}</button>` : ""}
              ${this._lastWav ? `<button id="playBtn" class="secondary">Play back</button><button id="useBtn" ${this._busy || !this._userId ? "disabled" : ""}>Use this recording</button><button id="testBtn" class="secondary" ${this._busy || this._trainingBlocked() ? "disabled" : ""}>Test profile</button>` : ""}
            </div>
            <h3>Record with a voice satellite</h3>
            ${enrollmentSatellites.length ? `<div class="row"><select id="satelliteSelect" aria-label="Enrollment voice satellite">${enrollmentSatellites.map(x => `<option value="${x.entity_id}" ${x.entity_id === this._satelliteId ? "selected" : ""}>${this._escape(x.name || x.entity_id)}${x.available ? "" : " (unavailable)"}</option>`).join("")}</select><button id="satelliteBtn" ${this._busy ? "disabled" : ""}>Prompt satellite</button></div>` : `<p class="muted">No compatible voice satellite is available.</p>`}
            ${this._satelliteCapture ? '<button id="cancelCaptureBtn" class="secondary">Cancel capture</button>' : ""}
            <p class="muted">Only a successful turn from the selected satellite is saved. Use the Conversation proxy if the source cannot be confirmed during transcription.</p>
            ${s.profile_promoted_counts?.[this._userId] ? `<p class="muted">Current profile includes ${s.profile_promoted_counts[this._userId]} confirmed real-world recording(s).</p>` : ""}
            ${promoted.length && !replacing ? `<div class="result"><strong>Confirmed real-world recordings: ${promoted.length}</strong><p>These confirmed recordings can be used to improve the voice profile. Keep the recordings until training is confirmed. Voice matching may pause during the update.</p><button id="trainPromotedBtn" ${this._busy || blocked || staged.length || missingPromotions ? "disabled" : ""}>Update with confirmed recordings</button><button id="discardPromotedBtn" class="secondary" ${this._busy ? "disabled" : ""}>Discard recordings</button>${staged.length ? `<p>Finish recording the selected phrases first.</p>` : ""}</div>` : ""}
            <div class="row"><button id="commitBtn" ${staged.length < (replacing ? 1 : minimum) || invalidDraft || this._busy || blocked || !this._userId ? "disabled" : ""}>${replacing ? "Train with replacement" : `Train with ${staged.length} staged sample${staged.length === 1 ? "" : "s"}`}</button><span class="muted">${replacing ? "The other recordings will be kept." : `Minimum ${minimum}; up to ${s.phrases.length}.`}</span>${staged.length ? `<button class="secondary" id="discardStagedBtn" ${this._busy ? "disabled" : ""}>Discard unfinished recordings</button>` : ""}</div>
            ${s.removal_previews?.[this._userId] ? `<p><button class="secondary" data-remove-profile="${this._escape(this._userId)}" ${blocked ? "disabled" : ""}>Remove selected voice…</button></p>` : ""}
            ${s.inactive_profiles?.length || s.inactive_drafts?.length ? `<div class="result"><strong>Inactive or deleted accounts</strong>
              <p>These voices are excluded from matching. Review the impact before removing their recordings.</p>
              ${(s.inactive_profiles || []).map(user => `<p>${this._escape(user.name)} <button class="secondary" data-remove-profile="${this._escape(user.id)}" ${blocked ? "disabled" : ""}>Remove profile…</button></p>`).join("")}
              ${(s.inactive_drafts || []).map(item => `<p>${this._escape(item.name)} · ${Number(item.count)} unfinished <button class="secondary" data-discard-draft="${this._escape(item.id)}">Discard recordings…</button></p>`).join("")}
            </div>` : ""}
            ${this._lastTrainedUserId === this._userId && liveSatellites.length ? '<button class="secondary" id="testTrainedVoice">Test this voice on a satellite</button>' : ""}
            ${this._message ? `<div class="message" role="status" aria-live="polite">${this._escape(this._message)}</div>` : ""}
          </div>
          <div class="card">
            <h2>Profile diagnostics</h2>
            <p>Enrolled users: ${s.enrolled_users.length ? s.enrolled_users.map(x => this._escape(this._userName(x))).join(", ") : "none"}</p>
            <p class="muted">Record any phrase above and choose <strong>Test profile</strong> to see the candidate, similarity, runner-up margin and accepted/unknown decision. The first recognition after the backend starts can take longer while the recognition engine gets ready; later recognitions are normally faster.</p>
          </div>
          <div class="card">
            <h2>Live satellite test</h2>
            <p>Check recognition using the microphone and room conditions you normally use. Select a satellite, start the test, then make a normal voice request within 90 seconds.</p>
            ${liveSatellites.length ? `<div class="row"><select id="liveSatelliteSelect" aria-label="Live test voice satellite" ${this._liveBusy ? "disabled" : ""}>${liveSatellites.map(x => `<option value="${this._escape(x.entity_id)}" ${x.entity_id === this._liveSatelliteId ? "selected" : ""}>${this._escape(x.name || x.entity_id)}</option>`).join("")}</select>
              ${liveProfiles.length ? `<label>Expected speaker for setup verification
                <select id="liveExpectedUser" ${this._liveBusy ? "disabled" : ""}>
                  <option value="">Choose a speaker</option>
                  ${liveProfiles.map(id => `<option value="${this._escape(id)}" ${id === this._liveExpectedUserId ? "selected" : ""}>${this._escape(this._userName(id))}</option>`).join("")}
                </select></label>` : ""}
              <button id="liveTestBtn" ${this._liveBusy ? "disabled" : ""}>${this._liveBusy ? "Waiting for voice request…" : "Start live test"}</button></div>` : `<p class="muted">No voice satellites are available.</p>`}
            <p class="muted">Your voice request will run normally while Speaker Recognition checks who spoke.</p>
            ${this._liveMessage ? `<div class="message" role="status" aria-live="polite">${this._escape(this._liveMessage)}</div>` : ""}
            ${this._renderLiveResult(liveResult)}
          </div>
          <div class="card">
            <h2>Recognition calibration</h2>
            <p class="muted">Review recent recognition results to help Speaker Recognition recommend better settings.</p>
            <div class="row">
              <button id="refreshHistoryBtn" class="secondary">Refresh</button>
            </div>
            ${this._historyMessage ? `<div class="message">${this._escape(this._historyMessage)}</div>` : ""}
            ${this._renderHistory()}
          </div>
        `}
      </div>`;
    const incoming = template.content.querySelector(".wrap");
    this.shadowRoot.append(template.content);
    for (const audio of incoming.querySelectorAll("audio[src]")) {
      const retained = Array.from(retainedAudio).find(old => old.getAttribute("src") === audio.getAttribute("src"));
      if (!retained) continue;
      retainedAudio.delete(retained);
      // State-preserving moves keep playback alive on browsers that support them.
      if (audio.parentNode.moveBefore) {
        audio.parentNode.moveBefore(retained, audio);
        audio.remove();
      } else {
        audio.replaceWith(retained);
      }
    }
    for (const audio of retainedAudio) this._stopAudio(audio);
    for (const node of previousNodes) node.remove();
    if (this._busy || this._recording || this._recordingPending || this._status?.training_status?.state === "training") {
      for (const control of this.shadowRoot.querySelectorAll("#userSelect, [data-sample], #replaceSampleSelect, #cancelReplaceBtn, #satelliteSelect, #satelliteBtn, #commitBtn, #trainPromotedBtn, #discardStagedBtn, #discardPromotedBtn, [data-remove-profile], [data-discard-draft], #rebuildProfileBtn")) control.disabled = true;
    }
    this._restoreViewState(viewState);
    this._bindEvents();
  }

  _captureViewState() {
    const active = this.shadowRoot.activeElement;
    return {
      focusId: active?.id,
      selection: active && typeof active.selectionStart === "number" ? [active.selectionStart, active.selectionEnd] : null,
      details: new Map(Array.from(this.shadowRoot.querySelectorAll("details")).map(details => [this._detailsKey(details), details.open])),
    };
  }

  _detailsKey(details) {
    const card = details.closest(".card");
    const entry = details.closest("[data-settings-entry]")?.dataset.settingsEntry || "";
    const review = details.closest(".reviewDecision")?.querySelector("[data-review-decision], [data-decision]");
    const decision = review?.dataset.reviewDecision || review?.dataset.decision || "";
    return `${card?.id || card?.querySelector("h2")?.textContent}:${entry}:${decision}:${details.querySelector("summary")?.textContent}`;
  }

  _restoreViewState(state) {
    for (const details of this.shadowRoot.querySelectorAll("details")) {
      const key = this._detailsKey(details);
      if (state.details.has(key)) details.open = state.details.get(key);
    }
    const active = state.focusId && this.shadowRoot.getElementById(state.focusId);
    if (active && !active.disabled && !active.closest("[hidden]")) {
      active.focus({ preventScroll: true });
      if (state.selection && active.setSelectionRange) active.setSelectionRange(...state.selection);
    }
  }

  _escape(value) {
    return String(value ?? "").replace(/[&<>'"]/g, ch => ({ "&":"&amp;", "<":"&lt;", ">":"&gt;", "'":"&#39;", '"':"&quot;" })[ch]);
  }

  _bindEvents() {
    const $ = (id) => this.shadowRoot.getElementById(id);
    if ($("retryStatusBtn")) $("retryStatusBtn").onclick = () => this._refresh();
    if ($("userSelect")) $("userSelect").onchange = (e) => {
      if (this._busy || this._recording || this._recordingPending) return;
      this._message = "";
      this._userId = e.target.value;
      this._replacementIndex = this._status.replacement_drafts?.[this._userId] ?? null;
      this._sampleIndex = this._replacementIndex == null ? this._nextIncompleteSample(-1) : 0;
      this._clearLocalRecording();
      this._render();
    };
    if ($("satelliteSelect")) $("satelliteSelect").onchange = (e) => { this._satelliteId = e.target.value; };
    if ($("liveSatelliteSelect")) $("liveSatelliteSelect").onchange = (e) => { this._liveSatelliteId = e.target.value; };
    if ($("recordBtn")) $("recordBtn").onclick = () => this._startRecording();
    if ($("importEnrollmentWav")) $("importEnrollmentWav").onchange = event => this._importWav(event.target.files[0]);
    if ($("replaceSampleSelect")) $("replaceSampleSelect").onchange = event => {
      if (!event.target.value) return;
      this._message = "";
      this._replacementIndex = Number(event.target.value);
      this._sampleIndex = 0;
      this._clearLocalRecording();
      this._render();
    };
    if ($("cancelReplaceBtn")) $("cancelReplaceBtn").onclick = () => {
      this._replacementIndex = null;
      this._clearLocalRecording();
      this._render();
    };
    if ($("stopBtn")) $("stopBtn").onclick = () => this._stopRecording();
    if ($("playBtn")) $("playBtn").onclick = () => this._playRecording();
    if ($("useBtn")) $("useBtn").onclick = () => this._useRecording();
    if ($("testBtn")) $("testBtn").onclick = () => this._testProfile();
    if ($("satelliteBtn")) $("satelliteBtn").onclick = () => this._startSatellite();
    if ($("cancelCaptureBtn")) $("cancelCaptureBtn").onclick = () => this._cancelCapture();
    if ($("commitBtn")) $("commitBtn").onclick = () => this._commitEnrollment();
    if ($("rebuildProfileBtn")) $("rebuildProfileBtn").onclick = () => this._commitEnrollment();
    if ($("refreshTrainingBtn")) $("refreshTrainingBtn").onclick = () => this._refresh(true);
    for (const button of this.shadowRoot.querySelectorAll("[data-discard-draft]")) {
      button.onclick = () => this._discardStagedEnrollment(button.dataset.discardDraft);
    }
    for (const button of this.shadowRoot.querySelectorAll("[data-remove-profile]")) {
      button.onclick = () => this._removeProfile(button.dataset.removeProfile);
    }
    if ($("discardStagedBtn")) $("discardStagedBtn").onclick = () => this._discardStagedEnrollment();
    if ($("trainPromotedBtn")) $("trainPromotedBtn").onclick = () => this._commitEnrollment();
    if ($("discardPromotedBtn")) $("discardPromotedBtn").onclick = async () => {
      try {
        await this._call({type: "speaker_recognition/discard_promoted_samples", user_id: this._userId});
        await this._refresh();
      } catch (err) { this._message = this._errorText(err); this._render(); }
    };
    if ($("liveExpectedUser")) $("liveExpectedUser").onchange = (event) => { this._liveExpectedUserId = event.target.value; };
    if ($("liveTestBtn")) $("liveTestBtn").onclick = () => this._startLiveTest();
    if ($("refreshHistoryBtn")) $("refreshHistoryBtn").onclick = () => this._refreshHistory();
    for (const button of this.shadowRoot.querySelectorAll("[data-sample]")) {
      button.onclick = () => { this._sampleIndex = Number(button.dataset.sample); this._clearLocalRecording(); this._render(); };
    }
    for (const button of this.shadowRoot.querySelectorAll("[data-feedback]")) {
      const card = button.closest("[data-feedback-card]");
      const select = card.querySelector("[data-feedback-speaker]");
      const decisionId = card.dataset.feedbackCard;
      const feedback = button.dataset.feedback;
      if (select && feedback !== "correct") {
        select.onchange = () => {
          if (select.value) this._feedbackSelections.set(decisionId, select.value);
          else this._feedbackSelections.delete(decisionId);
          button.disabled = !select.value;
        };
      }
      button.onclick = () => {
        if (feedback !== "correct" && !select?.value) return;
        this._submitFeedback(decisionId, feedback, select?.value === "__unknown__" ? null : select?.value);
      };
    }
  }
}

customElements.define("speaker-recognition-panel", SpeakerRecognitionPanel);
