import "./speaker-recognition-calibration-panel.js";
import { icon } from "./speaker-recognition-view.js";
import { reasonFor, reasonLabel, renderDetails, recognitionOutcome, appliedOutcome } from "./speaker-recognition-results.js";

const BasePanel = customElements.get("speaker-recognition-calibration-panel");

class SpeakerRecognitionTestPanel extends BasePanel {
  _onStatus(before, silent) {
    super._onStatus(before, silent);
    const sequence = this._status.live_test_result?.utterance_sequence;
    if (this._enhancementSequence != null && sequence !== this._enhancementSequence) {
      this._clearEnhancementPreview();
    }
  }

  _clearEnhancementPreview(reason = "") {
    this._enhancementRequest = null;
    clearTimeout(this._enhancementExpiry);
    this._enhancementSequence = reason ? this._status?.live_test_result?.utterance_sequence : null;
    this._enhancementPreview = null;
    this._enhancementError = reason;
    this._enhancementBusy = false;
    for (const audio of this.shadowRoot.querySelectorAll(".audioCompare audio")) {
      this._stopAudio(audio);
    }
  }

  async _loadEnhancementPreview(sequence) {
    if (["privacy", "cleanup"].includes(this._settingsBusy) || this._history?.retention?.enabled === false) return;
    this._clearEnhancementPreview();
    const request = this._enhancementRequest = {};
    this._enhancementBusy = true;
    this._enhancementSequence = sequence;
    this._render();
    try {
      const preview = await this._call({
        type: "speaker_recognition/enhancement_preview",
        utterance_sequence: sequence,
      });
      if (request !== this._enhancementRequest || !this.isConnected ||
          sequence !== this._status?.live_test_result?.utterance_sequence) return;
      this._enhancementPreview = preview;
      // Only keep the comparison in memory while it is being used. The
      // server may have received a retention change from another session.
      {
        const deadline = Math.min(Date.now() + 60000,
          preview.expires_at ? Date.parse(preview.expires_at) : Infinity);
        const expire = () => {
          if (this._enhancementPreview !== preview) return;
          const remaining = deadline - Date.now();
          if (remaining > 0) {
            this._enhancementExpiry = setTimeout(expire, Math.min(remaining, 2147483647));
            return;
          }
          this._clearEnhancementPreview(preview.expires_at && Date.parse(preview.expires_at) <= Date.now()
            ? this._t("This test recording has expired.") : "");
          this._render();
        };
        expire();
      }
    } catch (err) {
      if (request === this._enhancementRequest) this._enhancementError = this._errorText(err);
    } finally {
      if (request === this._enhancementRequest) {
        this._enhancementRequest = null;
        this._enhancementBusy = false;
        this._render();
      }
    }
  }

  _renderEnhancementComparison(result) {
    const t = this._label.bind(this);
    if (!result.source_confirmed || !result.utterance_sequence) return "";
    const preview = this._enhancementPreview;
    const show = this._enhancementSequence === result.utterance_sequence;
    if (show && this._enhancementBusy) return `<p role="status">${t("Preparing audio comparison…")}</p>`;
    if (show && this._enhancementError) return `<p>${this._escape(this._enhancementError)}</p>`;
    if (!show || !preview) {
      if (this._history?.retention?.enabled === false) return `<p>${t("Audio retention is off.")}</p>`;
      return `<button id="compareAudio">${t("Compare original and cleaned audio")}</button>`;
    }
    const metric = (label, m) => `<tr><th scope="row">${t(label)}</th>${m?.noise_floor_dbfs == null
      ? `<td colspan="3">${t("Unavailable")}</td>`
      : `<td>${Number(m.noise_floor_dbfs).toFixed(1)} dBFS</td>
          <td>${Number(m.speech_level_dbfs).toFixed(1)} dBFS</td>
          <td>${Number(m.estimated_snr_db).toFixed(1)} dB</td>`}</tr>`;
    const metrics = preview.comparison_metrics || {};
    const time = this._formatMs(preview.basic_processing_seconds ?? preview.processing_seconds);
    return `<div data-key="comparison-${Number(this._enhancementSequence)}">
      <h3>${t("Audio comparison")}</h3>
      <p>${t("Both players use this request. Basic DSP only affects transcription. Speaker recognition and whisper detection use the original audio.")}</p>
      <div class="audioCompare">
        <div><b>${t("Original")}</b>
          <audio data-key="original" aria-label="${t("Original")}" controls preload="metadata" src="data:audio/wav;base64,${this._escape(preview.original_wav_base64)}"></audio>
        </div>
        <div><b>${t("Basic DSP")}</b>
          <audio data-key="cleaned" aria-label="${t("Basic DSP")}" controls preload="metadata" src="data:audio/wav;base64,${this._escape(preview.enhanced_wav_base64)}"></audio>
        </div>
      </div>
      <p>${t("Basic DSP")} · ${time} · ${Number(preview.audio_seconds || 0).toFixed(1)} s · ${Number(preview.sample_rate)} Hz</p>
      <div class="metricTableWrap"><table class="metricTable">
        <thead><tr><th>${t("Path")}</th><th>${t("Noise floor")}</th><th>${t("Speech level")}</th><th>${t("Estimated SNR")}</th></tr></thead>
        <tbody>${metric("Original", metrics.original)}${metric("Basic DSP", metrics.basic)}</tbody>
      </table></div>
      <p>${t("Noise and SNR estimates compare quiet and speech-heavy frames of this request.")}</p>
    </div>`;
  }

  _whisperDetails(result) {
    const t = this._label.bind(this);
    const d = result.whisper_diagnostics || {};
    const value = result.whisper_pending ? t("Analysis pending") : !result.whisper_available
      ? t("Unavailable") : t(result.whispering ? "Yes" : "No");
    const rows = [
      ["Voicing evidence", d.voicing_score], ["Spectral evidence", d.spectral_score],
      ["Normal-voice rescue", d.normal_voicing_rescue], ["Periodicity", d.periodicity],
      ["Peak periodicity", d.peak_periodicity], ["Voiced frames", d.voiced_fraction, "%"],
      ["Strong voiced frames", d.strong_voiced_fraction, "%"], ["Spectral flatness", d.spectral_flatness],
      ["Spectral centroid", d.spectral_centroid_hz, "Hz"], ["Low-band energy", d.low_frequency_ratio, "%"],
      ["High-band energy", d.high_frequency_ratio, "%"], ["Zero crossing rate", d.zero_crossing_rate],
      ["Difference ratio", d.difference_ratio],
    ];
    return `<details data-key="whisper">
      <summary>${t("Whisper detection")} · ${value}</summary>
      ${result.whisper_available ? `<p>${t("Diagnostic score {n}. Strong normal voicing can lower this score.", { n: Number(result.whisper_score).toFixed(2) })}</p>
        <dl class="facts">${rows.filter(([, n]) => n != null).map(([label, n, unit]) => `<dt>${t(label)}</dt>
          <dd>${unit === "%" ? Math.round(n * 100) + "%" : unit ? Math.round(n) + " Hz" : Number(n).toFixed(2)}</dd>`).join("")}</dl>`
        : `<p>${value}</p>`}
    </details>`;
  }

  _renderLiveResult(result) {
    if (!result || (this._liveBusy && result.session_id !== this._liveTestSessionId)) return "";
    const t = this._label.bind(this);
    const confirmed = result.source_confirmed;
    const reason = reasonFor(result);
    const wrong = result.expected_user_id && result.identity_applied && result.expected_user_id !== result.user_id;
    const pending = this._liveBusy || (this._status.live_test_active?.session_id && this._status.live_test_active.session_id === result.session_id);
    const status = !confirmed ? t(pending ? "Waiting for source confirmation" : "Source not confirmed")
      : wrong ? t("Assist used a different voice")
        : reason ? reasonLabel(this, reason)
          : recognitionOutcome(this, result);
    const time = this._reviewWhen(result.created_at);
    const added = result.added_latency_seconds;
    const muchOverlap = added != null && result.recognition_seconds > 2 * added;
    return `<section class="card" data-key="live-${this._escape(result.session_id)}" id="liveResult">
      <div class="row between heading">
        <h2 aria-live="polite" aria-atomic="true">${status}</h2>
        ${time ? `<small>${t("Last checked {when}", { when: time })}</small>` : ""}
      </div>
      ${!confirmed ? `<p>${t("A speech-to-text turn arrived. Its room and speaker are unverified.")}</p>` : `
        <p>${t("Confirmed source · {name}", { name: this._sourceName(result) })}</p>
        <p><b>${appliedOutcome(this, result)}</b></p>
        ${result.expected_user_id ? `<p>${t("Expected {name}", { name: this._userName(result.expected_user_id) })}</p>` : ""}
        ${reason ? `<p>${reasonLabel(this, reason, true)}</p>` : wrong || !result.accepted ?
          `<p>${t("Try a longer command in your normal voice. If this repeats, check the recordings in Voices.")}</p>` : ""}
        ${added == null ? "" : `<div class="note"><strong>${t("{delay} added to Assist", { delay: this._formatMs(added) })}</strong>
          <p>${t(muchOverlap ? "{duration} recognition, mostly during transcription" : "{duration} recognition", {
              duration: this._formatMs(result.recognition_seconds) })}</p></div>`}
        ${renderDetails(this, result)}
        ${this._whisperDetails(result)}
        ${this._renderEnhancementComparison(result)}
      `}
    </section>`;
  }

  _renderTest() {
    const s = this._status;
    const t = this._label.bind(this);
    const sources = (s.satellites || []).filter(device => device.available);
    const voices = (s.backend_profiles || []).filter(user => this._voiceState(user) === "active");
    const disabled = this._liveBusy || this._satelliteCapture || this._recording || this._recordingPending ? "disabled" : "";
    const locked = !sources.length || !this._liveSatelliteId || !voices.length || this._trainingBlocked();
    return `<div class="grid">
      <div class="stack">
        <section class="card" id="testSetup">
          <h2 class="heading">${t("Test a satellite")}</h2>
          ${sources.length ? `<div class="row">
            <label>${t("Satellite")}<select id="liveSatelliteSelect" ${disabled}>
              ${sources.map(item => `<option value="${this._escape(item.entity_id)}" ${item.entity_id === this._liveSatelliteId ? "selected" : ""}>
                ${this._escape(item.name || item.entity_id)}</option>`).join("")}
            </select></label>
            <label>${t("Expected person")}<select id="liveExpectedUser" ${disabled}>
              <option value="" ${!this._liveExpectedUserId ? "selected" : ""}>${t("Anyone")}</option>
              ${voices.map(user => `<option value="${this._escape(user)}" ${user === this._liveExpectedUserId ? "selected" : ""}>
                ${this._escape(this._userName(user))}</option>`).join("")}
            </select></label>
          </div>
          <p>${t("A normal Assist request will run. Try asking for three garden shed names. Local commands can bypass the Conversation proxy.")}</p>
          <button class="primary" id="liveTestBtn" ${locked ? "disabled" : disabled}>${icon("test")}${t(this._liveBusy ? "Listening…" : "Start test")}</button>`
            : `<p>${t("No satellite is available. You can still record or import audio and test your profile in Voices.")}</p>
              <button data-section="enrollment">${t("Open Voices")}</button>`}
          ${this._notice(this._liveMessage, this._liveTone, "testNotice")}
        </section>
        ${this._renderLiveResult(s.live_test_result)}
      </div>
      <aside class="stack">
        ${this._setupHint("recognition")}
        <section class="card"><h3>${t("About this test")}</h3>
          <p>${t("The speech-to-text proxy checks the voice. The Conversation proxy decides whether Assist can use that identity.")}</p>
          <p>${t("A signed-in request keeps its existing user. A voice match is not authentication.")}</p>
          <button class="link" data-section="calibration">${t("Open review")}${icon("next")}</button>
        </section>
      </aside>
    </div>`;
  }

  _bindEvents() {
    super._bindEvents();
    const compare = this.shadowRoot.getElementById("compareAudio");
    if (compare) compare.onclick = () => this._loadEnhancementPreview(this._status.live_test_result.utterance_sequence);
  }
}

customElements.define("speaker-recognition-test-panel", SpeakerRecognitionTestPanel);
