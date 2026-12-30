import { icon, updateView } from "./speaker-recognition-view.js";
import { styles } from "./speaker-recognition-styles.js";
import { reasonText } from "./speaker-recognition-results.js";
import { translate } from "./speaker-recognition-locales.js";
import { renderVoices, waveform } from "./speaker-recognition-voices.js";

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
    this._panelSection = "enrollment";
    this._source = "mic";
    this._testOnly = false;
    this._editing = false;
    this._recordWhenReady = false;
    this._messageTone = "";
    this._lastLevel = 0;
    this._inFlight = new Map();
    const sheet = document.createElement("style");
    sheet.textContent = styles;
    this._main = document.createElement("main");
    this.shadowRoot.append(sheet, this._main);
  }

  set hass(value) {
    const language = this._hass?.language;
    const changed = this._hass?.connection !== value?.connection;
    this._hass = value;
    this._syncMenu();
    if (changed && this.isConnected) this._subscribeReviews?.();
    this.toggleAttribute("dark", Boolean(value?.themes?.darkMode));
    if (!this.isConnected || !value) return;
    if (!this._status && !this._initialRequest) this._load();
    else if (language !== value.language) this._render();
  }

  connectedCallback() {
    this._render();
    this._subscribeReviews?.();
    if (this._hass) this._load();
  }

  set narrow(value) {
    this._narrow = value;
    this._syncMenu();
  }

  _syncMenu() {
    // Recent HA versions consume context. Older versions accept properties.
    const menu = this.shadowRoot.querySelector("ha-menu-button");
    if (menu && this._hass) {
      menu.hass = this._hass;
      menu.narrow = this._narrow;
    }
  }

  _load() {
    // Home Assistant assigns hass on every state change, including while the
    // initial request is pending. A failed connection has an explicit retry.
    this._initialRequest = true;
    this._refresh();
  }

  disconnectedCallback() {
    if (this._satelliteCapture) this._cancelCapture();
    if (this._pollTimer) clearTimeout(this._pollTimer);
    this._inFlight.clear();
    this._liveStart = null;
    this._initialRequest = false;
    this._liveBusy = false;
    this._liveTestSessionId = "";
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
    this._sampleNote = "";
    this._lastLevel = 0;
    this._lastWav = null;
    this._takeConfirmation = null;
    this._takeWave = null;
    this._voiceTestResult = null;
  }

  _t(message, values) {
    return translate(this._hass?.language, message, values);
  }

  _label(message, values) {
    return this._escape(this._t(message, values));
  }

  _escape(value) {
    return String(value ?? "").replace(/[&<>'"]/g, ch => ({ "&":"&amp;", "<":"&lt;", ">":"&gt;", "'":"&#39;", '"':"&quot;" })[ch]);
  }


  _notify(text, tone = "") {
    this._message = text;
    this._messageTone = tone;
  }

  _notice(text, tone = "", id = "") {
    return `<div${id ? ` id="${id}"` : ""} class="message ${tone}" role="${tone === "warning" ? "alert" : "status"}">${this._escape(text)}</div>`;
  }

  // Superseded replies must not roll a newer settings write or profile check back.
  async _query(key, message, accept, reject) {
    if (!this._hass) return;
    const token = {};
    this._inFlight.set(key, token);
    try {
      const result = await this._call(message);
      if (this._inFlight.get(key) === token) accept(result);
    } catch (error) {
      if (this._inFlight.get(key) === token) reject(error);
    } finally {
      if (this._inFlight.get(key) === token) {
        this._inFlight.delete(key);
        this._render();
      }
    }
  }

  async _call(message) {
    if (!this._hass) throw new Error(this._t("Home Assistant connection is not ready"));
    return this._hass.connection.sendMessagePromise(message);
  }

  async _refresh(silent = false) {
    if (!this._hass) return;
    const generation = ++this._statusGeneration;
    try {
      const status = await this._call({ type: "speaker_recognition/status" });
      const before = this._status;
      if (generation !== this._statusGeneration) return;
      this._status = status;
      if (!status.configured && !status.users) {
        this._clearLocalRecording();
        this._render();
        return;
      }
      this._needsProfileRefresh = false;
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
        this._testOnly = this._editing = false;
        this._recordWhenReady = false;
      }
      if (!this._userId && this._status.users.length) {
        this._userId = this._status.users[0].id;
        this._sampleIndex = this._nextIncompleteSample(-1);
      }
      // An unsaved local replacement can coexist with an empty remote draft.
      // A replacement removed elsewhere, or a new regular draft, changes what
      // pressing Save or Train means. Never carry the old target into that view.
      const replacement = status.replacement_drafts?.[this._userId] ?? null;
      const changed = replacement != null || before?.replacement_drafts?.[this._userId] != null
        || this._stagedIndexes().length;
      if (changed && this._replacementIndex !== replacement) {
        this._replacementIndex = replacement;
        this._sampleIndex = replacement == null ? this._nextIncompleteSample() : 0;
        this._testOnly = this._editing = this._recordWhenReady = false;
        this._clearLocalRecording();
      }
      const enrollmentSatellites = this._status.enrollment_satellites || this._status.satellites || [];
      const available = enrollmentSatellites.find(item => item.available);
      if (!this._busy && !enrollmentSatellites.some(item => item.entity_id === this._satelliteId && (item.available || this._chosenSatellite))) {
        this._satelliteId = available?.entity_id || enrollmentSatellites[0]?.entity_id || "";
        this._chosenSatellite = false;
      }
      if (!this._enrollmentSource) {
        let preference;
        try { preference = localStorage.getItem("speaker_recognition.enrollment_source"); } catch {}
        this._enrollmentSource = ["mic", "file", "sat"].includes(preference) && (preference !== "sat" || available)
          ? preference : available ? "sat" : "mic";
        if (!this._testOnly && !this._lastWav && !this._recording) this._source = this._enrollmentSource;
      }
      const availableSatellites = (this._status.satellites || []).filter(satellite => satellite.available);
      if (!availableSatellites.some(satellite => satellite.entity_id === this._liveSatelliteId)) {
        this._liveSatelliteId = availableSatellites[0]?.entity_id || "";
      }
      if (!(this._status.backend_profiles || []).includes(this._liveExpectedUserId)) this._liveExpectedUserId = "";
      if (this._sampleIndex && this._sampleIndex >= this._status.phrases.length) {
        this._clearLocalRecording();
        this._sampleIndex = this._nextIncompleteSample(-1);
      }
      if (this._voiceTestResult && before?.profile_signature !== status.profile_signature) {
        this._voiceTestResult = null;
        this._notify(this._t("The active voices changed. Test this recording again."));
      }
      this._onStatus(before, silent);
      if (!silent && !before) this._notify("");
      this._render();
      if (!silent) await this._refreshHistory?.(true);
    } catch (err) {
      if (generation !== this._statusGeneration) return;
      this._notify(this._errorText(err), "warning");
      if (this.isConnected && (this._pendingTraining || this._trainingBlocked())) {
        clearTimeout(this._trainingPollTimer);
        this._trainingPollTimer = setTimeout(() => this._refresh(true), 5000);
      }
    }
    this._render();
  }


  _onStatus() {}

  _voiceState(user) {
    const status = this._status;
    const enrolled = status.enrolled_users || [];
    if (!enrolled.includes(user)) return "new";
    if (status.backend_loaded === false || status.backend_unavailable || status.profile_conflicts?.[user]) return "paused";
    if (this._trainingBlocked() && (!status.training_status?.user_id || status.training_status.user_id === user)) return "checking";
    if (!(status.backend_profiles || enrolled).includes(user) || status.restore_failures?.includes(user)) return "paused";
    return "active";
  }

  _locked() {
    return Boolean(this._needsProfileRefresh || this._settingsBusy === "cleanup" ||
      this._busy || this._recording || this._recordingPending ||
      this._status?.training_status?.state === "training");
  }

  _confirmRetake() {
    return !this._lastWav || window.confirm(this._t("Discard this unsaved take? Saved drafts will stay."));
  }

  _selectVoice(user) {
    if (this._locked() || user === this._userId || !this._confirmRetake()) {
      this._render();
      return;
    }
    this._notify("");
    this._clearLocalRecording();
    this._testOnly = this._editing = false;
    this._source = this._enrollmentSource || this._source;
    this._recordWhenReady = false;
    this._userId = user;
    this._replacementIndex = this._status.replacement_drafts?.[user] ?? null;
    this._sampleIndex = this._replacementIndex == null ? this._nextIncompleteSample() : 0;
    this._render();
    this.shadowRoot.getElementById("userSelect")?.focus();
    this.shadowRoot.getElementById("voiceTask")?.scrollIntoView?.({ block: "nearest" });
    this._ensureHealth?.();
  }

  _replaceRecording(index) {
    if (this._locked() || this._stagedIndexes().length || !this._confirmRetake()) return;
    this._notify("");
    this._clearLocalRecording();
    this._replacementIndex = index;
    this._sampleIndex = index == null ? this._nextIncompleteSample() : 0;
    this._testOnly = this._editing = false;
    this._recordWhenReady = false;
    this._render();
    this.shadowRoot.getElementById("voiceTask")?.scrollIntoView?.({ block: "nearest" });
  }

  _errorText(err) {
    return err && (err.message || err.code) ? String(err.message || err.code) : String(err);
  }

  _draftSnapshot(user = this._userId) {
    const token = this._status?.draft_confirmations?.[user];
    return token ? { draft_confirmation: token } : {};
  }

  _stagedIndexes() {
    if (!this._status || !this._status.staged) return [];
    return this._status.staged[this._userId] || [];
  }

  _unavailableIndexes() {
    return this._status?.unavailable_drafts?.[this._userId] || [];
  }


  _duplicateIndexes(user = this._userId) {
    const samples = this._status?.enrollment_quality?.[user]?.samples || {};
    const duplicate = new Set(this._status?.duplicate_drafts?.[user] || []);
    for (const index of this._status?.staged?.[user] || []) {
      if (samples[index]?.duplicate) duplicate.add(index);
    }
    return [...duplicate];
  }

  _readyIndexes(user = this._userId) {
    const unavailable = this._status?.unavailable_drafts?.[user] || [];
    const repeated = this._duplicateIndexes(user);
    const quality = this._status?.enrollment_quality?.[user]?.samples || {};
    return (this._status?.staged?.[user] || []).filter(index =>
      !unavailable.includes(index) && !repeated.includes(index) &&
      quality[index]?.assessment !== "insufficient_speech");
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
    if (this._locked() || !this._userId) return;
    this._clearLocalRecording();
    if (!this._canUseMicrophone()) {
      this._notify(this._t("Microphone unavailable. Open Home Assistant over HTTPS, use a satellite or import a WAV file."), "warning");
      this._render();
      return;
    }
    const generation = this._recordingGeneration;
    this._takeConfirmation = this._draftSnapshot().draft_confirmation;
    this._recordingPending = true;
    this._notify("");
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
        if (generation !== this._recordingGeneration || this._recording?.processor !== processor) return;
        const samples = new Float32Array(event.inputBuffer.getChannelData(0));
        chunks.push(samples);
        let sum = 0, peak = 0;
        for (const sample of samples) {
          sum += sample * sample;
          peak = Math.max(peak, Math.abs(sample));
        }
        // Display a log-scaled RMS level over the last input buffer, -60 to 0 dBFS.
        this._lastLevel = Math.max(0, Math.min(1, 1 + Math.log10(Math.sqrt(sum / samples.length)) / 3));
        this._recording.peak = Math.max(this._recording.peak, peak);
        this._recording.levels.push(this._lastLevel);
        this._updateMeter();
      };
      source.connect(processor);
      processor.connect(context.destination);
      this._recording = { stream, context, source, processor, chunks, levels: [], sampleRate: context.sampleRate, started: Date.now(), peak: 0 };
      this._recording.timer = setInterval(() => this._updateMeter(), 250);
      for (const track of stream.getTracks()) {
        track.onended = () => {
          if (this._recording?.stream !== stream) return;
          this._clearLocalRecording();
          this._notify(this._t("Microphone disconnected. Reconnect and try again."), "warning");
          this._render();
        };
      }
      this._recordingStopTimer = setTimeout(() => this._stopRecording(), 30000);
      this._render();
    } catch (err) {
      this._stopRecorderTracks({ stream, context, source, processor });
      if (generation === this._recordingGeneration) {
        this._notify(this._t("Could not access the microphone. Check its permissions. {reason}", { reason: this._errorText(err) }), "warning");
      }
    } finally {
      if (generation === this._recordingGeneration) {
        this._recordingPending = false;
        this._render();
      }
    }
  }

  _updateMeter() {
    const meter = this.shadowRoot.getElementById("level");
    const elapsed = this.shadowRoot.getElementById("elapsed");
    if (!this._recording || !meter || !elapsed) return;
    meter.value = this._lastLevel;
    const wave = this.shadowRoot.querySelector("#recorder .wave path");
    if (wave) wave.setAttribute("d", waveform(this._recording.levels));
    const seconds = Math.max(0, 30 - Math.floor((Date.now() - this._recording.started) / 1000));
    elapsed.textContent = this._t("{n} s left", { n: seconds });
    elapsed.classList.toggle("warning", seconds <= 5);
  }

  _stopRecorderTracks(rec = this._recording) {
    if (!rec) return;
    clearInterval(rec.timer);
    if (rec.processor) rec.processor.onaudioprocess = null;
    try { rec.processor.disconnect(); } catch (_) {}
    try { rec.source.disconnect(); } catch (_) {}
    for (const track of rec.stream?.getTracks() || []) {
      track.onended = null;
      track.stop();
    }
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
    if (this._panelSection !== "enrollment") this._activate("enrollment");
    if (samples.length < rec.sampleRate / 2 || rec.peak === 0) {
      this._notify(this._t(samples.length < rec.sampleRate / 2 ? "That recording was too short. Try again." : "No sound recorded. Check your microphone and try again."), "warning");
      this._render();
      return;
    }
    this._takeWave = waveform(rec.levels);
    this._lastWav = this._encodeWav(samples, rec.sampleRate);
    this._sampleNote = rec.peak >= .999 ? this._t("The audio may clip. Try moving a little further away.")
      : rec.peak < .02 ? this._t("Very quiet audio. Try moving closer to the microphone.") : "";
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
      this._notify(this._t("Could not play this recording. Check the WAV or record a new take."), "warning");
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
    if (!file || this._locked()) return;
    this._clearLocalRecording();
    const generation = this._recordingGeneration;
    this._takeConfirmation = this._draftSnapshot().draft_confirmation;
    try {
      if (file.size > 16 * 1024 * 1024) throw new Error(this._t("WAV file exceeds the 16 MiB upload limit"));
      const wav = await file.arrayBuffer();
      if (!this.isConnected || generation !== this._recordingGeneration) return;
      this._lastWav = new Uint8Array(wav);
      this._notify(this._t(this._testOnly ? "WAV loaded. Ready to test." : "WAV loaded. Play it back before saving."));
    } catch (err) {
      if (!this.isConnected || generation !== this._recordingGeneration) return;
      this._notify(this._errorText(err), "warning");
    }
    this._render();
  }

  async _useRecording() {
    if (this._testOnly || this._locked() || !this._lastWav || !this._userId) return;
    const snapshot = this._draftSnapshot();
    if (this._takeConfirmation && snapshot.draft_confirmation !== this._takeConfirmation &&
        !window.confirm(this._t("The draft changed while you were recording. Save this take over the current one?"))) return;
    this._busy = true;
    this._notify(this._t("Saving take…"));
    this._render();
    try {
      this._qualityPollAttempts = 0;
      const savedIndex = this._sampleIndex;
      const quality = await this._call({
        type: "speaker_recognition/stage_sample",
        user_id: this._userId,
        sample_index: savedIndex,
        ...snapshot,
        ...(this._replacementIndex == null ? {} : { replacement_index: this._replacementIndex }),
        wav_base64: this._bytesToBase64(this._lastWav),
      });
      const label = this._replacementIndex == null
        ? this._t("Phrase {n} saved as a draft.", { n: savedIndex + 1 })
        : this._t("Replacement for recording {n} saved as a draft.", { n: this._replacementIndex + 1 });
      const warnings = [];
      if (quality.too_quiet) warnings.push(this._t("Quiet audio. Move closer for the next take."));
      if (quality.clipping) warnings.push(this._t("Clipping detected. Try moving further away."));
      this._notify([label, ...warnings].join(" "), warnings.length ? "warning" : "good");
      this._recordWhenReady = false;
      this._clearLocalRecording();
      await this._refresh(true);
      if (this._replacementIndex == null) this._sampleIndex = this._nextIncompleteSample(savedIndex);
    } catch (err) {
      this._notify(this._errorText(err), "warning");
      if (err?.code === "profile_changed") await this._refresh(true);
    } finally {
      this._busy = false;
      this._render();
    }
  }

  async _startSatellite() {
    this._qualityPollAttempts = 0;
    if (this._testOnly || !this._userId || !this._satelliteId || this._locked()) return;
    this._clearLocalRecording();
    this._busy = true;
    this._notify(this._t("The selected satellite will read the phrase, then listen for your reply…"));
    this._render();
    try {
      const started = await this._call({
        type: "speaker_recognition/start_satellite_sample",
        user_id: this._userId,
        ...this._draftSnapshot(),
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
      this._notify(this._errorText(err), "warning");
      if (err?.code === "profile_changed") await this._refresh(true);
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
      this._notify(this._t(result.captured ? "Recording already saved. You can retake it." : "Capture cancelled. Retry when ready."));
      await this._refresh(true);
    } catch (err) {
      this._notify(this._errorText(err), "warning");
    }
    this._render();
  }

  _pollForSatelliteCapture(index, sessionId) {
    clearTimeout(this._pollTimer);
    const started = Date.now();
    const capture = this._satelliteCapture;
    this._satelliteDeadline = started + 90000;
    const poll = async () => {
      if (!this.isConnected || capture !== this._satelliteCapture) return;
      await this._refresh(true);
      if (!this.isConnected || !this._status || capture !== this._satelliteCapture) return;
      const completed = this._status.completed_satellite_captures || [];
      const failed = this._status.failed_satellite_captures || [];
      if (completed.includes(sessionId)) {
        this._notify(this._replacementIndex == null
          ? this._t("Sample {n} captured from the satellite.", { n: index + 1 })
          : this._t("Replacement for recording {n} captured. Train to apply it.", { n: this._replacementIndex + 1 }), "good");
        this._clearLocalRecording();
        this._recordWhenReady = false;
        if (this._replacementIndex == null) this._sampleIndex = this._nextIncompleteSample(index);
      } else if (failed.includes(sessionId) || Date.now() - started > 90000) {
        this._notify(this._t("No matching satellite recording was saved. Check the proxy settings and retry this phrase."), "warning");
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
      ? this._t("Discard {n} unfinished recording(s) for {name}? This cannot be undone.", { n: inactive.count, name: inactive.name })
      : this._t("Discard unfinished voice recordings? Your active profile will be kept.");
    if (!user || this._locked() || !window.confirm(question)) return;
    this._busy = true;
    this._render();
    try {
      const result = await this._call({
        type: "speaker_recognition/discard_staged_samples",
        user_id: user,
        ...this._draftSnapshot(user),
      });
      if (user === this._userId) {
        this._clearLocalRecording();
        this._replacementIndex = null;
        this._editing = false;
        this._recordWhenReady = false;
        this._sampleIndex = 0;
      }
      this._notify(this._t("{n} unfinished recording(s) discarded. Active profile unchanged.", { n: result.discarded }), "good");
      await this._refresh(true);
    } catch (err) {
      this._notify(this._errorText(err), "warning");
      if (err?.code === "profile_changed") await this._refresh(true);
    } finally {
      this._busy = false;
      this._render();
    }
  }

  async _discardPromotions(id) {
    const user = this._userId;
    const preview = this._status.promotion_previews?.[user];
    if (this._locked() || (!id && !preview)) return;
    const question = id ? this._t("Discard this training copy? The active voice and other queued clips will stay.")
      : this._t("Discard all {n} queued training copies for {name}? Active recordings and drafts will stay.",
        { n: preview.count, name: this._userName(user) });
    if (!window.confirm(question)) return;
    this._busy = true;
    this._render();
    try {
      await this._call({
        type: "speaker_recognition/discard_promoted_samples", user_id: user, confirm: true,
        ...(id ? { decision_id: id } : { confirmation: preview.confirmation }),
      });
      this._notify(this._t("Training queue updated. The active profile is unchanged."), "good");
    } catch (error) {
      this._notify(this._errorText(error), "warning");
    } finally {
      await this._refresh(true);
      this._busy = false;
      this._render();
    }
  }

  _trainingBlocked() {
    return Boolean(this._status?.backend_unavailable) || this._status?.backend_loaded === false ||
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
      this._notify(this._t("The profile update could not be confirmed. Refresh the profile before trying again."), "warning");
    } else if (pending && (confirmed || finished)) {
      this._pendingTraining = null;
      const success = confirmed || progress.state === "ready";
      const outcome = pending.remove ? this._t("Voice profile removed.") : (pending.index != null
        ? this._t("Recording {n} replaced.", { n: pending.index + 1 }) : this._t("Voice profile updated."));
      this._messageTone = success ? "good" : "warning";
      this._message = success ? [outcome, this._trainingSummary(this._status.training_details?.[pending.user])].filter(Boolean).join(" ") : progress.message;
      if (success && !pending.remove && (this._status.backend_profiles || []).includes(pending.user)) {
        this._lastTrainedUserId = pending.user;
        if (this._userId === pending.user) this._editing = false;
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
      this._t("{n} recordings used.", { n: details.accepted }),
      details.rejected ? this._t("{n} excluded{issues}.", { n: Number(details.rejected), issues: issues.length ? " (" + issues.join(", ") + ")" : "" }) : "",
      duplicates.length ? this._t("Recordings {numbers} repeat earlier audio. Try fresh recordings for more variety.", { numbers: duplicates.join(", ") }) : "",
    ].filter(Boolean).join(" ");
  }

  async _commitEnrollment() {
    if (this._testOnly || this._locked() || this._lastWav || !this._userId || this._trainingBlocked()) return;
    const user = this._userId;
    const index = this._replacementIndex;
    const confirm = this._status.profile_conflicts?.[user];
    if (confirm && !window.confirm(this._t("Rebuild {name} on the selected backend using these Home Assistant recordings? This will replace any different backend copy.", { name: this._userName(user) }))) return;
    this._busy = true;
    this._pendingTraining = null;
    this._lastTrainedUserId = null;
    this._notify(index == null ? this._t("Training the updated profile…") : this._t("Checking replacement for recording {n}…", { n: index + 1 }));
    this._render();
    try {
      const result = await this._call({
        type: "speaker_recognition/commit_enrollment",
        user_id: user,
        ...this._draftSnapshot(user),
        promotion_confirmation: this._status.promotion_previews?.[user]?.confirmation || "",
        ...(confirm ? { replace_backend: confirm } : {}),
      });
      if (result?.pending && result.operation_id) {
        this._pendingTraining = { user, id: result.operation_id, index };
        this._notify(this._t("Checking training status. Your recordings are saved."));
      } else if (result?.committed === true || (result?.committed == null && !result?.pending && Number.isInteger(result?.samples) && result.samples > 0)) {
        const outcome = index == null ? this._t("Voice profile updated.") : this._t("Recording {n} replaced.", { n: index + 1 });
        this._message = [outcome, this._trainingSummary(result.details)].filter(Boolean).join(" ");
        this._lastTrainedUserId = user;
        this._messageTone = "good";
        this._editing = false;
        if (this._userId === user && this._replacementIndex != null) {
          this._clearLocalRecording();
          this._replacementIndex = null;
        }
      } else {
        this._notify(this._t("Training could not be confirmed. Refresh the profile before trying again."), "warning");
      }
      await this._refresh(true);
    } catch (err) {
      this._notify(this._errorText(err), "warning");
      await this._refresh(true);
    } finally {
      this._busy = false;
      this._render();
    }
  }

  async _removeProfile(user) {
    const preview = this._status.removal_previews?.[user];
    if (!preview || this._locked() || this._trainingBlocked()) return;
    const impact = [
      this._t("Remove the voice profile for {name}?", { name: this._status.inactive_profiles?.find(item => item.id === user)?.name || this._userName(user) }),
      this._t(preview.paired ? "The paired backend voice and its configured shadow copy will be removed." : "This removes the local profile only. The unpaired backend copy will stay."),
      this._t("This deletes {managed} managed recordings, {drafts} drafts and {promoted} pending training clips.", preview),
      this._t("{external} external WAVs, review history and the Home Assistant account will stay.", preview),
    ];
    if (!window.confirm(impact.join("\n\n"))) return;
    this._busy = true;
    this._pendingTraining = null;
    this._notify(this._t("Removing voice profile…"));
    this._render();
    try {
      const result = await this._call({
        type: "speaker_recognition/remove_profile", user_id: user, confirmation: preview.confirmation,
      });
      if (result.pending) this._pendingTraining = { user, id: result.operation_id, remove: true };
      this._notify(this._t(result.removed ? "Voice profile removed." : "Checking removal status…"), result.removed ? "good" : "");
      if (user === this._userId) {
        this._replacementIndex = null;
        this._sampleIndex = 0;
        this._clearLocalRecording();
      }
      if (user === this._lastTrainedUserId) this._lastTrainedUserId = null;
      this._profileHealth = null;
      this._editing = false;
      await this._refresh(true);
      this._ensureHealth?.();
    } catch (err) {
      this._notify(this._errorText(err), "warning");
      await this._refresh(true);
    } finally {
      this._busy = false;
      this._render();
    }
  }

  _userName(userId) {
    if (!userId || !this._status) return userId || this._t("Unknown");
    const user = this._status.users.find(item => item.id === userId) || this._status.inactive_profiles?.find(item => item.id === userId);
    if (user) return user.name;
    const value = String(userId);
    return this._t("Unknown HA user ({id})", { id: value.length <= 12 ? value : `${value.slice(0, 6)}…${value.slice(-4)}` });
  }

  _recordingTest(enabled) {
    if (this._locked() || (enabled && this._voiceState(this._userId) !== "active")) return;
    this._clearLocalRecording();
    this._testOnly = enabled;
    this._editing = false;
    this._source = enabled ? (this._canUseMicrophone() ? "mic" : "file") : this._enrollmentSource || "mic";
    this._notify("");
    this._render();
    this.shadowRoot.querySelector(enabled ? "#recorder [aria-pressed=true]" : "#openRecordingTest")?.focus();
  }

  async _testProfile() {
    if (this._locked() || this._trainingBlocked()) return;
    if (!this._lastWav) {
      this._notify(this._t("Record a phrase first, then test it against active voices."));
      this._render();
      return;
    }
    const generation = this._recordingGeneration;
    const signature = this._status.profile_signature;
    this._voiceTestResult = null;
    this._busy = true;
    this._notify(this._t("Checking this recording…"));
    this._render();
    try {
      const result = await this._call({
        type: "speaker_recognition/test_sample",
        wav_base64: this._bytesToBase64(this._lastWav),
      });
      if (generation !== this._recordingGeneration) return;
      if (!result.available) {
        const reason = result.recognition_reason;
        this._notify(reasonText(this, reason) + ". " + reasonText(this, reason, true), "warning");
      } else if (signature !== this._status.profile_signature ||
          (signature && result.profile_signature && result.profile_signature !== signature)) {
        this._notify(this._t("The active voices changed. Test this recording again."), "warning");
      } else {
        this._voiceTestResult = result;
        const id = result.candidate_user_id || result.user_id;
        const name = id ? this._userName(id) : this._t("Unknown");
        if (!result.accepted) this._notify(this._t("No confident voice match was found."));
        else if (this._testOnly && id !== this._userId) {
          this._notify(this._t("Matched {name} instead of {expected}.", { name, expected: this._userName(this._userId) }), "warning");
        } else this._notify(this._t("Recognised as {name}.", { name }), "good");
      }
    } catch (err) {
      if (generation === this._recordingGeneration) this._notify(this._errorText(err), "warning");
    } finally {
      this._busy = false;
      this._render();
    }
  }

  async _startLiveTest() {
    if (!this._liveSatelliteId || this._liveBusy || this._satelliteCapture || this._locked()) return;
    // A previous test may still be polling for late audio diagnostics.
    clearTimeout(this._livePollTimer);
    this._liveTestSessionId = "";
    this._status.live_test_result = null;
    this._liveTone = "";
    this._clearEnhancementPreview?.();
    const request = this._liveStart = {};
    this._liveBusy = true;
    this._liveMessage = this._t("Use the satellite’s wake word, then ask a question your Conversation agent can answer.");
    this._render();
    try {
      const started = await this._call({
        type: "speaker_recognition/start_live_test",
        satellite_id: this._liveSatelliteId,
        ...(this._liveExpectedUserId ? { expected_user_id: this._liveExpectedUserId } : {}),
      });
      if (!this.isConnected || request !== this._liveStart) return;
      this._liveTestSessionId = started.session_id;
      this._pollForLiveTest(started.session_id);
    } catch (err) {
      if (request !== this._liveStart) return;
      this._liveBusy = false;
      this._liveTone = "warning";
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
      if (matched && result.source_confirmed && (result.conversation_checked || result.recognition_reason === "provider_failure")) {
        const wasBusy = this._liveBusy;
        this._liveBusy = false;
        this._liveMessage = "";
        if (wasBusy) await this._refreshHistory(true);
        this._render();
        if (result.whisper_pending && Date.now() - started < 90000 && this.isConnected
          && this._liveTestSessionId === sessionId) this._livePollTimer = setTimeout(poll, 1000);
        return;
      }
      if (Date.now() - started > 90000) {
        this._liveBusy = false;
        this._liveTone = "warning";
        this._liveMessage = matched && result.recognition_reason === "provider_failure"
          ? this._t("Transcription failed. Check the speech-to-text provider and try again.")
          : matched && !result.source_confirmed
            ? this._t("Could not confirm the source. Check the Conversation proxy, then try the chosen satellite again.")
            : matched ? this._t("No Conversation result. Check that the satellite uses the Conversation proxy.")
              : this._t("No request from the satellite. Check its pipeline and speech-to-text proxy.");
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

  _formatMs(seconds) {
    return `${Math.round(Number(seconds || 0) * 1000)} ms`;
  }


  _pendingCount() {
    return this._history?.pending_count ??
      this._history?.decisions?.filter(row => !row.feedback).length ?? 0;
  }

  _sections() {
    return [
      ["enrollment", "Voices", "people"],
      ["calibration", "Review", "review"],
      ["recognition", "Test", "test"],
      ["settings", "Settings", "settings"],
    ];
  }

  _activate(section) {
    if (this._panelSection === section) return;
    if (this._recordingPending) this._clearLocalRecording();
    if (this._panelSection === "recognition") this._clearEnhancementPreview?.();
    this._stopRecordingPlayback();
    for (const audio of this.shadowRoot.querySelectorAll("audio")) {
      if (!audio.paused) audio.pause();
    }
    this._panelSection = section;
    this._render();
    this.shadowRoot.getElementById(`tab-${section}`)?.focus();
    if (section === "enrollment") this._ensureHealth?.();
    if (section === "calibration") {
      this._refreshHistory(true);
      this._refreshCalibration(true);
    }
    if (section === "settings") this._refreshSettings(true);
    if (section === "evaluation") this._refreshComparison(true);
  }

  _captureStrip() {
    const t = this._label.bind(this);
    if (!this._recording && !this._recordingPending && !this._satelliteCapture) return "";
    const satellite = Boolean(this._satelliteCapture);
    const label = satellite ? "Listening on satellite" : this._recording ? "Recording" : "Waiting for permission";
    const which = this._testOnly ? t("Test recording") : this._replacementIndex == null ? t("Phrase {n}", { n: this._sampleIndex + 1 })
      : t("Recording {n}", { n: this._replacementIndex + 1 });
    return `<div class="row between">
      <div class="grow">
        <strong role="status"><i class="dot"></i>${t(label)} · ${this._escape(this._userName(this._userId))} · ${which}</strong>
        ${satellite ? `<span role="timer">${t("{n} s left", { n: Math.max(0, Math.ceil((this._satelliteDeadline - Date.now()) / 1000)) })}</span>` : ""}
        ${this._recording ? `<div class="row"><meter id="level" aria-label="${t("Microphone level")}" min="0" max="1"></meter>
          <span id="elapsed" role="timer"></span></div>` : ""}
      </div>
      ${this._recording ? `<button class="stop" id="stopBtn">${icon("stop")}${t("Stop")}</button>` : ""}
      <button id="${satellite ? "cancelCaptureBtn" : "cancelRecordingBtn"}">${t("Cancel")}</button>
    </div>`;
  }

  _body() {
    switch (this._panelSection) {
      case "enrollment": return renderVoices(this);
      case "recognition": return this._renderTest();
      case "calibration": return this._renderReview();
      case "settings": return this._renderSettingsCard();
      case "evaluation": return this._renderComparisonCard();
      default: return "";
    }
  }

  _render() {
    const status = this._status;
    const t = this._label.bind(this);
    const sections = this._sections();
    const pending = this._pendingCount();
    const ready = status?.configured;
    const offline = status?.backend_unavailable || status?.backend_loaded === false;
    const active = this._panelSection;
    const content = ready ? this._body() : "";
    updateView(this._main, `
      <header id="masthead">
        <div class="row brand">
          <ha-menu-button></ha-menu-button>
          <button id="fallbackMenu" class="flat" aria-label="${t("Open menu")}">${icon("menu")}</button>
          <span class="logo">${icon("wave")}</span><h1>${t("Speaker Recognition")}</h1>
        </div>
        <div class="row">
          ${ready ? `<small class="service ${offline ? "warning" : "good"}"><i class="dot"></i>${t(offline ? "Service offline" : "Service connected")}</small>
            <button id="refreshBtn" class="flat" title="${t("Refresh")}" aria-label="${t("Refresh")}">${icon("refresh")}</button>` : ""}
        </div>
      </header>
      ${!ready ? `<section class="card" id="connection">${!status
        ? this._message ? `<p role="alert">${this._escape(this._message)}</p><button id="retryStatusBtn">${t("Retry connection")}</button>` : t("Loading…")
        : `<a href="/config/integrations/integration/speaker_recognition">${t("Finish setting up Speaker Recognition")}</a>`}</section>`
        : `<nav id="sections" role="tablist" aria-label="${t("Speaker Recognition")}">
          ${sections.map(([key, title, symbol]) => `<button role="tab" id="tab-${key}" data-panel-tab="${key}"
            aria-controls="panel-${key}" aria-selected="${active === key}" tabindex="${active === key ? 0 : -1}">
            ${icon(symbol)}${t(title)}${key === "calibration" && pending ? `<span class="count">${Number(pending)}</span>` : ""}
          </button>`).join("")}
        </nav>
        <div id="capture" class="capture">${this._captureStrip()}</div>
        ${offline ? this._notice(this._t("Recognition service unavailable. Check the connection in Settings. You can still record drafts."), "warning", "offline") : ""}
        ${sections.map(([key]) => `<div id="panel-${key}" role="tabpanel" aria-labelledby="tab-${key}"
          ${active === key ? 'tabindex="0"' : "hidden"}>${active === key ? content : ""}</div>`).join("")}`}
    `);
    this._syncMenu();
    this._updateMeter();
    this._bindPanelTabs();
    this._bindEvents();
  }

  _bindPanelTabs() {
    if (!this.shadowRoot) return;
    for (const button of this.shadowRoot.querySelectorAll("[data-panel-tab]")) {
      const key = button.dataset.panelTab;
      button.onclick = () => this._activate(key);
      button.onkeydown = event => {
        const tabs = Array.from(this.shadowRoot.querySelectorAll("[data-panel-tab]"));
        const index = tabs.indexOf(button);
        let next;
        if (event.key === "ArrowRight") next = (index + 1) % tabs.length;
        if (event.key === "ArrowLeft") next = (index + tabs.length - 1) % tabs.length;
        if (event.key === "Home") next = 0;
        if (event.key === "End") next = tabs.length - 1;
        if (next === undefined) return;
        event.preventDefault();
        tabs[next].click();
      };
    }
  }


  _bindEvents() {
    const $ = id => this.shadowRoot.getElementById(id);
    const on = (id, handler) => { if ($(id)) $(id).onclick = handler; };
    const each = (attr, fn) => {
      for (const button of this.shadowRoot.querySelectorAll("[" + attr + "]")) {
        button.onclick = () => fn(button.getAttribute(attr));
      }
    };
    on("fallbackMenu", () => this.dispatchEvent(new CustomEvent("hass-toggle-menu", { bubbles: true, composed: true })));
    on("retryStatusBtn", () => this._load());
    on("refreshBtn", () => {
      this._refresh();
      if (this._panelSection === "calibration") this._refreshCalibration();

    });
    if ($("userSelect")) $("userSelect").onchange = e => this._selectVoice(e.target.value);
    each("data-user", user => this._selectVoice(user));
    each("data-section", name => this._activate(name));
    each("data-sample", index => {
      if (this._locked() || !this._confirmRetake()) return;
      this._sampleIndex = Number(index);
      this._clearLocalRecording();
      this._recordWhenReady = true;
      this._notify("");
      this._render();
    });
    each("data-source", source => {
      if (this._locked() || (this._source !== source && !this._confirmRetake())) return;
      if (!this._testOnly) {
        this._enrollmentSource = source;
        try { localStorage.setItem("speaker_recognition.enrollment_source", source); } catch {}
      }
      if (this._source === source) return;
      this._source = source;
      this._clearLocalRecording();
      this._notify("");
      this._render();
    });
    if ($("satelliteSelect")) $("satelliteSelect").onchange = e => {
      this._satelliteId = e.target.value;
      this._chosenSatellite = true;
      this._render();
    };
    if ($("liveSatelliteSelect")) $("liveSatelliteSelect").onchange = e => { this._liveSatelliteId = e.target.value; };
    if ($("liveExpectedUser")) $("liveExpectedUser").onchange = e => { this._liveExpectedUserId = e.target.value; };
    if ($("importEnrollmentWav")) $("importEnrollmentWav").onchange = e => {
      this._importWav(e.target.files[0]);
      e.target.value = "";
    };
    on("chooseFile", () => $("importEnrollmentWav").click());
    on("openRecordingTest", () => this._recordingTest(true));
    on("endRecordingTest", () => this._recordingTest(false));
    on("newDraftBtn", () => { this._editing = true; this._notify(""); this._render(); });
    on("closeDraftBtn", () => {
      if (!this._confirmRetake()) return;
      this._clearLocalRecording();
      this._editing = false;
      this._render();
    });
    if ($("replaceSampleSelect")) $("replaceSampleSelect").onchange = e => {
      if (e.target.value) this._replaceRecording(Number(e.target.value));
    };
    each("data-replace", index => this._replaceRecording(Number(index)));
    on("cancelReplaceBtn", () => this._replaceRecording(null));
    on("recordBtn", () => this._startRecording());
    on("stopBtn", () => this._stopRecording());
    on("cancelRecordingBtn", () => {
      this._clearLocalRecording();
      this._notify(this._t("Recording cancelled."));
      this._render();
    });
    on("playBtn", () => this._playRecording());
    on("retakeBtn", () => {
      this._clearLocalRecording();
      this._notify("");
      this._render();
    });
    on("useBtn", () => this._useRecording());
    on("testBtn", () => this._testProfile());
    on("satelliteBtn", () => this._startSatellite());
    on("cancelCaptureBtn", () => this._cancelCapture());
    on("commitBtn", () => this._commitEnrollment());
    on("rebuildProfileBtn", () => this._commitEnrollment());
    on("refreshTrainingBtn", () => this._refresh(true));
    each("data-discard-draft", id => this._discardStagedEnrollment(id));
    each("data-remove-profile", id => this._removeProfile(id));
    on("discardStagedBtn", () => this._discardStagedEnrollment());
    on("trainPromotedBtn", () => this._commitEnrollment());
    on("discardPromotedBtn", () => this._discardPromotions());
    each("data-discard-clip", id => this._discardPromotions(id));
    on("testTrainedVoice", () => {
      this._liveExpectedUserId = this._userId;
      this._activate("recognition");
    });
    on("liveTestBtn", () => this._startLiveTest());
  }
}

customElements.define("speaker-recognition-panel", SpeakerRecognitionPanel);
