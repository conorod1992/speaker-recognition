const { test } = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { JSDOM } = require("jsdom");

function setup(t, evaluation = false) {
  const dom = new JSDOM("<!doctype html><body></body>", { runScripts: "outside-only", url: "https://ha.example/" });
  const w = dom.window;
  w.CSS = { escape: value => value };
  w.URL.revokeObjectURL = () => {};
  const files = ["panel", "calibration-panel", "enhancement-panel", "settings-panel"];
  if (evaluation) files.push("evaluation-panel");
  const read = file => readFileSync(join(__dirname, "../custom_components/speaker_recognition/www",
    `speaker-recognition-${file}.js`), "utf8").replace(/^import .*;\r?\n/gm, "").replace(/^export /gm, "");
  const helpers = ["view", "styles", "locales", "results", "voices"].map(read);
  // jsdom runs classic scripts. Production imports are exercised in real Chrome.
  w.eval([...helpers, ...files.map(file => `{\n${read(file)}\n}`)].join("\n"));
  const p = w.document.createElement(evaluation ? "speaker-recognition-evaluation-panel" : "speaker-recognition-settings-panel");
  w.document.body.append(p);
  p._status = {
    configured: true, users: [{ id: "alice", name: "Alice" }, { id: "bob", name: "Bob" }],
    enrolled_users: ["alice", "bob"], staged: { alice: [0, 1, 2, 4] },
    satellites: [], enrollment_satellites: [], phrases: ["A", "B", "C", "D", "E", "F"], minimum_samples: 5,
  };
  p._userId = "alice";
  p._settings = {
    main: { entry_id: "main", backend_url: "http://backend:8099", acceptance_thresholds: { min_similarity: .55, min_margin: .05 } },
    stt_entries: [], conversation_entries: [{ entry_id: "conversation", conversation_entity: "conversation.source", conversation_options: ["conversation.source"], min_confidence: .73 }],
  };
  p._render();
  t.after(() => { p.remove(); w.close(); });
  return { p, w };
}

function media(w, p) {
  p._canUseMicrophone = () => true;
  const pending = [], tracks = [], contexts = [];
  Object.defineProperty(w.navigator, "mediaDevices", { configurable: true, value: {
    getUserMedia: () => new Promise((resolve, reject) => pending.push({ resolve, reject })),
  } });
  w.AudioContext = class {
    constructor() { this.sampleRate = 16000; this.destination = {}; this.closed = false; contexts.push(this); }
    createMediaStreamSource() { return { connect() {}, disconnect() {} }; }
    createScriptProcessor() { return { connect() {}, disconnect() {} }; }
    close() { this.closed = true; return Promise.resolve(); }
  };
  return { pending, tracks, contexts, grant(index = 0) {
    const track = { stopped: false, stop() { this.stopped = true; } };
    tracks.push(track);
    pending[index].resolve({ getTracks: () => [track] });
  } };
}

test("registered panel serializes permission acquisition and stops all resources", async t => {
  const { p, w } = setup(t), m = media(w, p);
  const start = p._startRecording();
  assert.equal(p.shadowRoot.getElementById("recordBtn").disabled, true);
  await p._startRecording();
  assert.equal(m.pending.length, 1);
  m.grant();
  await start;
  await p._stopRecording();
  assert.equal(m.tracks[0].stopped, true);
  assert.equal(m.contexts[0].closed, true);
});

test("permission granted after navigation is immediately released", async t => {
  const { p, w } = setup(t), m = media(w, p);
  const start = p._startRecording();
  p.remove();
  m.grant();
  await start;
  assert.equal(p._recording, null);
  assert.equal(m.tracks[0].stopped, true);
  assert.equal(m.contexts.length, 0);
});

test("partial audio initialization failure releases the acquired stream", async t => {
  const { p, w } = setup(t), m = media(w, p);
  w.AudioContext.prototype.createScriptProcessor = () => { throw new Error("processor failed"); };
  const start = p._startRecording();
  m.grant();
  await start;
  assert.equal(m.tracks[0].stopped, true);
  assert.equal(m.contexts[0].closed, true);
  assert.equal(p._recordingPending, false);
});

for (const failure of ["short", "denied"]) {
  test(`${failure} retake cannot reuse the previous recording`, async t => {
    const { p, w } = setup(t), m = media(w, p);
    p._lastWav = new Uint8Array([1, 2, 3]);
    const start = p._startRecording();
    assert.equal(p._lastWav, null);
    if (failure === "denied") m.pending[0].reject(new Error("denied"));
    else m.grant();
    await start;
    if (failure === "short") await p._stopRecording();
    assert.equal(p.shadowRoot.getElementById("useBtn"), null);
    assert.equal(p._lastWav, null);
  });
}

test("wrong-person feedback requires an explicit per-decision speaker", async t => {
  const { p, w } = setup(t);
  p._history = { decisions: [
    { decision_id: "first", identity_eligible: true, user_id: "alice" },
    { decision_id: "second", identity_eligible: true, user_id: "bob" },
  ] };
  p._panelSection = "calibration";
  p._render();
  const card = () => p.shadowRoot.querySelector('[data-feedback-card="first"]');
  assert.equal(card().querySelector("select"), null);
  card().querySelector("[data-correct-person]").click();
  const select = card().querySelector("select");
  assert.equal(select.value, "");
  assert.equal(select.querySelector('option[value="alice"]'), null);
  assert.equal(card().querySelector('[data-feedback="wrong_speaker"]').disabled, true);
  select.value = "__unknown__";
  select.dispatchEvent(new w.Event("change", { bubbles: true }));
  p._render();
  assert.equal(card().querySelector("select").value, "__unknown__");
  assert.equal(p.shadowRoot.querySelector('[data-feedback-card="second"] select'), null);
  const sent = [];
  p._call = async message => { sent.push(message); return {}; };
  p._refreshHistory = async () => {};
  card().querySelector('[data-feedback="wrong_speaker"]').click();
  assert.equal(sent[0].type, "speaker_recognition/review_feedback");
  assert.equal(sent[0].decision_id, "first");
  assert.equal(sent[0].actual_user_id, null);
});

test("setup requires evidence from the conversation proxy", t => {
  const { p } = setup(t);
  p._panelSection = "settings";
  p._settings.stt_entries = [{ entry_id: "stt", stt_entity: "stt.source" }];
  p._status.backend_loaded = true;
  p._status.backend_profiles = ["alice"];
  p._status.satellites = [{ entity_id: "assist_satellite.kitchen", available: true }];
  p._status.live_test_result = {
    user_id: "alice", identity_eligible: true, expected_user_id: "alice",
    satellite_id: "assist_satellite.kitchen",
  };
  p._render();
  const setupStatus = () => p.shadowRoot.getElementById("setupReadiness").textContent;
  assert.match(setupStatus(), /expected person selected/);
  p.shadowRoot.getElementById("openSetupLiveTest").click();
  assert.equal(p._panelSection, "recognition");
  p._status.live_test_result.conversation_checked = true;
  p._status.live_test_result.identity_applied = true;
  p._render();
  p._activate("settings");
  assert.doesNotMatch(setupStatus(), /Last verified test/);
  p._status.live_test_result.source_confirmed = true;
  p._render();
  assert.match(setupStatus(), /Last verified test · Alice/);
  p._status.live_test_result.expected_user_id = "bob";
  p._render();
  assert.match(setupStatus(), /expected person selected/);
});

test("a WAV can be imported for one profile recording", async t => {
  const { p, w } = setup(t);
  p._status.staged.alice = [];
  p._status.profile_clips = { alice: [{ index: 1, phrase: "Voice phrase" }] };
  p._render();
  const select = p.shadowRoot.getElementById("replaceSampleSelect");
  select.value = "1";
  select.dispatchEvent(new w.Event("change"));
  const sent = [];
  p._call = async msg => { sent.push(msg); return { duration: 1 }; };
  await p._importWav({ size: 4, arrayBuffer: async () => Uint8Array.of(1, 2, 3, 4).buffer });
  await p._useRecording();
  assert.equal(sent[0].type, "speaker_recognition/stage_sample");
  assert.equal(sent[0].sample_index, 0);
  assert.equal(sent[0].replacement_index, 1);
  assert.equal(sent[0].wav_base64, "AQIDBA==");
});

test("resident-only calibration shows diagnostics without an apply action", t => {
  const { p } = setup(t);
  p._calibration = {
    conversation_entries: [],
    backend: { entry_id: "main", analysis: {
      ready: false, labelled_count: 15, minimum_labelled: 15, potential_recoveries: 4,
      current_policy: { min_similarity: 0.55, min_margin: 0.05 },
      current_metrics: { false_unknowns: 12 },
      evidence: {
        status: "need_validation_voices", unenrolled_count: 0,
        validation_count: 6, validation_known: 6, validation_unenrolled: 0,
        minimum_validation_per_class: 3,
      },
    } },
  };
  p._render();
  p._activate("calibration");
  const card = p.shadowRoot.getElementById("backendCalibration");
  assert.match(card.textContent, /False accepts are unmeasured/);
  assert.match(card.textContent, /recovered 4 of 12 reviewed misses/);
  assert.equal(card.querySelector("#applyBackendCalibrationBtn"), null);
});

test("quality refresh preserves settings draft, caret, focus, and disclosure", t => {
  const { p, w } = setup(t);
  p._panelSection = "settings";
  p._render();
  const input = p.shadowRoot.getElementById("backendUrl");
  input.closest("details").open = true;
  input.value = "http://changed:8099";
  input.dispatchEvent(new w.Event("input", { bubbles: true }));
  input.focus();
  input.setSelectionRange(4, 7);
  p._render();
  const updated = p.shadowRoot.getElementById("backendUrl");
  assert.equal(updated.value, "http://changed:8099");
  assert.equal(updated.closest("details").open, true);
  assert.equal(p.shadowRoot.activeElement, updated);
  assert.equal(updated.selectionStart, 4);
});

test("successful save clears only the saved entry's draft", async t => {
  const { p, w } = setup(t);
  p._activate("settings");
  const input = p.shadowRoot.getElementById("backendUrl");
  input.value = "http://changed:8099";
  input.dispatchEvent(new w.Event("input", { bubbles: true }));
  p._settingsDrafts.set("conversation:min_confidence", ".81");
  p._call = async () => ({});
  p._refreshSettings = async () => { p._settings.main.backend_url = "http://changed:8099"; };
  await p._saveSettings({ backend_url: input.value }, "main");
  assert.equal(p._settingsDrafts.has("main:backend_url"), false);
  assert.equal(p._settingsDrafts.has("conversation:min_confidence"), true);
});

test("review audio node and playback position survive refresh", t => {
  const { p } = setup(t);
  p._history = { decisions: [{ decision_id: "d", has_audio: true, user_id: "alice", candidate_user_id: "alice", identity_eligible: true }] };
  p._activate("calibration");
  p._reviewAudioUrls.set("d", "blob:test-audio");
  p._render();
  const audio = p.shadowRoot.querySelector("audio");
  audio.currentTime = 1.25;
  p._render();
  assert.equal(p.shadowRoot.querySelector("audio"), audio);
  assert.equal(audio.currentTime, 1.25);
});

test("satellite completion advances to next incomplete phrase in registered subclass", async t => {
  const { p, w } = setup(t);
  let poll;
  w.setTimeout = callback => { poll = callback; return 1; };
  p._refresh = async () => {};
  p._sampleIndex = 0;
  p._status.completed_satellite_captures = ["session"];
  p._pollForSatelliteCapture(0, "session");
  await poll();
  assert.equal(p._sampleIndex, 3);
});

test("initial status failure exposes the error and a working retry", async t => {
  const { p } = setup(t);
  const status = p._status;
  p._status = null;
  p._hass = { states: {} };
  p._call = async () => { throw new Error("Disconnected from Home Assistant"); };
  await p._refresh();
  assert.match(p.shadowRoot.querySelector('[role="alert"]').textContent, /Disconnected/);
  p._call = async () => status;
  p._refreshHistory = async () => {};
  p.shadowRoot.getElementById("retryStatusBtn").click();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(p._status, status);
});

test("tabs support keyboard navigation and label their visible panel", t => {
  const { p, w } = setup(t);
  const first = p.shadowRoot.querySelector('[role="tab"][tabindex="0"]');
  first.dispatchEvent(new w.KeyboardEvent("keydown", { key: "End", bubbles: true }));
  const active = p.shadowRoot.querySelector('[role="tab"][tabindex="0"]');
  assert.equal(active.dataset.panelTab, "settings");
  assert.equal(p.shadowRoot.activeElement, active);
  const region = p.shadowRoot.getElementById(active.getAttribute("aria-controls"));
  assert.equal(region.hidden, false);
  assert.equal(region.getAttribute("aria-labelledby"), active.id);
  assert.equal(p.shadowRoot.getElementById("backendUrl").closest('[role="tabpanel"]'), region);
  const slider = p.shadowRoot.querySelector("[data-confidence]");
  assert.equal(slider.value, "0.73");
  assert.equal(slider.validity.stepMismatch, false);
});

test("optional evaluation tab also participates in accessible navigation", t => {
  const { p } = setup(t, true);
  const tab = p.shadowRoot.querySelector('[data-panel-tab="evaluation"]');
  tab.click();
  assert.equal(p.shadowRoot.getElementById("panel-evaluation").hidden, false);
  assert.equal(p.shadowRoot.getElementById("tab-evaluation").tabIndex, 0);
});

test("imported WAV can be used without a microphone", async t => {
  const {p, w} = setup(t);
  p._canUseMicrophone = () => false;
  const data = p._encodeWav(new w.Float32Array(16000).fill(0.1), 16000);
  await p._importWav(new w.File([data], "test.wav", {type:"audio/wav"}));
  assert.equal(p._lastWav.length, 32044);
  for (const id of ["useBtn", "playBtn", "testBtn"]) {
    assert.ok(p.shadowRoot.getElementById(id), id + " should be accessible");
  }
});

test("a completed enrollment cannot mark a different profile as trained", async t => {
  const {p, w} = setup(t);
  p._status.staged.alice = [0,1,2,3,4];
  p._refresh = async () => {};
  let finish;
  let target;
  p._call = msg => {
    target = msg.user_id;
    return new Promise(resolve => { finish = resolve; });
  };
  const pending = p._commitEnrollment();
  assert.equal(target, "alice");
  const selector = p.shadowRoot.getElementById("userSelect");
  if (!selector.disabled) {
    selector.value = "bob";
    selector.dispatchEvent(new w.Event("change"));
  }
  finish({samples:5});
  await pending;
  assert.notEqual(p._lastTrainedUserId, "bob");
});


test("failed replacement keeps the exact draft and never claims the voice was updated", async t => {
  const { p } = setup(t);
  p._replacementIndex = 3;
  p._status.staged.alice = [0];
  p._refresh = async () => {};
  p._call = async () => { throw new Error("The replacement was rejected. Record it again."); };
  await p._commitEnrollment();
  assert.equal(p._replacementIndex, 3);
  assert.match(p._message, /rejected/);
  assert.equal(p._lastTrainedUserId, null);
  p._call = async () => ({ committed: true, details: { accepted: 4, rejected: 1, outliers: [5] } });
  await p._commitEnrollment();
  assert.match(p._message, /Recording 4 replaced.*4 recordings used.*1 excluded.*5/);
  assert.equal(p._lastTrainedUserId, "alice");
});

test("pending training waits for its own receipt and locks the relevant controls", async t => {
  const { p } = setup(t);
  p._status.staged.alice = [0, 1, 2, 3, 4];
  p._refresh = async () => {};
  p._call = async () => ({ committed: false, pending: true, operation_id: "train-1" });
  await p._commitEnrollment();
  assert.equal(p._lastTrainedUserId, null);
  assert.match(p._message, /Checking training status/);
  p._status.training_status = { state: "training", message: "Working", operation_id: "train-1" };
  p._render();
  assert.equal(p.shadowRoot.getElementById("commitBtn").disabled, true);
  assert.equal(p.shadowRoot.getElementById("userSelect").disabled, true);
  p._status.backend_profiles = ["alice", "bob"];
  p._status.training_status = { state: "ready", message: "Complete", operation_id: "train-2" };
  p._checkTrainingStatus();
  assert.equal(p._lastTrainedUserId, null);
  p._status.training_status.operation_id = "train-1";
  p._checkTrainingStatus();
  assert.equal(p._lastTrainedUserId, "alice");
  assert.equal(p._pendingTraining, null);
});

test("profile removal shows impact, handles cancellation and passes the preview token", async t => {
  const { p, w } = setup(t);
  p._status.inactive_profiles = [{ id: "inactive", name: "Former resident" }];
  p._status.removal_previews = { inactive: { confirmation: "latest", managed: 2, external: 3, drafts: 1, promoted: 1, paired: true } };
  const sent = [];
  p._call = async msg => { sent.push(msg); throw new Error("Review the latest recordings before removing this profile."); };
  p._refresh = async () => {};
  p._render();
  const button = p.shadowRoot.querySelector('[data-remove-profile="inactive"]');
  assert.ok(button);
  let impact;
  w.confirm = note => { impact = note; return false; };
  button.click();
  assert.match(impact, /Former resident/);
  assert.match(impact, /2 managed recordings/);
  assert.match(impact, /3 external WAVs/);
  assert.equal(sent.length, 0);
  w.confirm = () => true;
  await p._removeProfile("inactive");
  assert.equal(sent.length, 1);
  assert.equal(sent[0].confirmation, "latest");
  assert.equal(sent[0].user_id, "inactive");
  assert.equal(sent[0].type, "speaker_recognition/remove_profile");
  assert.match(p._message, /Review the latest/);
});

test("changing backend requires confirmation before rebuilding from stored audio", async t => {
  const { p, w } = setup(t);
  p._status.staged.alice = [];
  p._status.profile_clips = { alice: [{ index: 0 }] };
  p._status.profile_conflicts = { alice: "backend-revision" };
  p._render();
  const sent = [];
  p._call = async msg => { sent.push(msg); return { committed: true }; };
  p._refresh = async () => {};
  const rebuild = p.shadowRoot.getElementById("rebuildProfileBtn");
  w.confirm = () => false;
  rebuild.click();
  assert.equal(sent.length, 0);
  w.confirm = () => true;
  await p._commitEnrollment();
  assert.equal(sent[0].replace_backend, "backend-revision");
});

test("satellite failure unlocks the same phrase and cancellation names the original prompt", async t => {
  const { p, w } = setup(t);
  let poll;
  w.setTimeout = cb => { poll = cb; return 1; };
  p._refresh = async () => {};
  p._sampleIndex = 2;
  p._busy = true;
  p._satelliteCapture = { satellite_id: "assist_satellite.one", session_id: "initial" };
  p._status.failed_satellite_captures = ["initial"];
  p._pollForSatelliteCapture(2, "initial");
  await poll();
  assert.equal(p._busy, false);
  assert.equal(p._sampleIndex, 2);
  assert.match(p._message, /retry/);
  const sent = [];
  p._call = async msg => { sent.push(msg); return { captured: false }; };
  p._satelliteCapture = { satellite_id: "assist_satellite.one", session_id: "next" };
  await p._cancelCapture();
  assert.equal(sent[0].session_id, "next");
  assert.equal(sent[0].type, "speaker_recognition/cancel_satellite_sample");
  assert.equal(p._satelliteCapture, null);
});

test("local cleanup requires confirmation, revokes playback and reports incomplete deletion", async t => {
  const { p, w } = setup(t);
  p._activate("settings");
  p._settings.review_audio = { enabled: true, max_clips: 10, max_days: 0, retained: 2 };
  p._render();
  const calls = [];
  p._call = async msg => { calls.push(msg); };
  p._refresh = p._refreshSettings = p._refreshHistory = async () => {};
  w.confirm = () => false;
  await p.shadowRoot.getElementById("deleteLocalData").onclick();
  assert.equal(calls.length, 0);
  w.confirm = () => true;
  w.URL.revokeObjectURL = () => {};
  p._reviewAudioUrls.set("old", "blob:old");
  await p._deleteLocalData();
  assert.equal(calls[0].type, "speaker_recognition/delete_local_data");
  assert.equal(calls[0].confirm, true);
  assert.equal(p._reviewAudioUrls.size, 0);
  assert.match(p._settingsMessage, /recording is off/);
  const take = new Uint8Array([1, 2]);
  p._lastWav = take;
  p._replacementIndex = 2;
  p._call = async () => { throw new Error("Check storage"); };
  await p._deleteLocalData();
  assert.equal(p._lastWav, take);
  assert.equal(p._replacementIndex, 2);
  assert.match(p._settingsMessage, /Check storage/);
  let finish;
  p._call = () => new Promise(resolve => { finish = resolve; });
  const pending = p._deleteLocalData();
  p._clearLocalRecording();
  const newer = new Uint8Array([3, 4]);
  p._lastWav = newer;
  finish({ deleted: true });
  await pending;
  assert.equal(p._lastWav, newer);
  p._call = async () => ({ deleted: true });
  await p._deleteLocalData();
  assert.equal(p._lastWav, null);
  assert.equal(p._settingsBusy, "");
});

test("privacy controls validate counts, persist opt-out and revoke existing and late playback", async t => {
  const { p, w } = setup(t);
  p._activate("settings");
  p._settings.review_audio = { enabled: true, max_clips: 10, max_days: 0, retained: 2 };
  p._reviewAudioUrls.set("saved", "blob:old");
  p._history = { decisions: [{ decision_id: "late", has_audio: true }] };
  p._render();
  const revoked = [], sent = [];
  w.URL.revokeObjectURL = url => revoked.push(url);
  let finish;
  p._call = msg => {
    if (msg.type.endsWith("/decision_audio")) return new Promise(resolve => { finish = resolve; });
    sent.push(msg);
    return Promise.resolve({ enabled: false, max_days: 7, max_clips: 3, retained: 0, removed: 2 });
  };
  p._refreshHistory = async () => {};
  const pending = p._playReviewAudio("late");
  const count = p.shadowRoot.getElementById("reviewLimit");
  count.value = "11";
  await p._saveReviewPrivacy(false);
  assert.equal(sent.length, 0);
  count.value = "3";
  p.shadowRoot.getElementById("reviewDays").value = "7";
  p.shadowRoot.getElementById("keepReviewAudio").checked = false;
  w.confirm = () => true;
  await p._saveReviewPrivacy(false);
  finish({ sample_rate: 16000, pcm_base64: "AQA=" });
  await pending;
  assert.equal(sent[0].type, "speaker_recognition/configure_review_audio");
  assert.equal(sent[0].enabled, false);
  assert.equal(sent[0].max_days, 7);
  assert.equal(sent[0].max_clips, 3);
  assert.deepEqual(revoked, ["blob:old"]);
  assert.equal(p._reviewAudioUrls.size, 0);
});

test("recording guidance flags duplicates even when the audio is usable", t => {
  const { p } = setup(t);
  p._status.enrollment_quality = { alice: { state: "ready", samples: { 1: { assessment: "good", duplicate: true } } } };
  p._render();
  assert.match(p.shadowRoot.textContent, /Duplicate audio/);
});


test("restart receipts finish only the original replacement even after another update", t => {
  const { p } = setup(t);
  p._replacementIndex = 2;
  p._pendingTraining = { id: "original", user: "alice", index: 2 };
  p._status.backend_profiles = ["alice", "bob"];
  p._status.training_status = { operation_id: "other", state: "ready" };
  p._status.training_receipts = { original: "removed", other: "trained" };
  p._checkTrainingStatus();
  assert.equal(p._lastTrainedUserId, null);
  p._status.training_receipts.original = "trained";
  p._checkTrainingStatus();
  assert.equal(p._lastTrainedUserId, "alice");
  assert.equal(p._replacementIndex, null);
  assert.match(p._message, /Recording 3 replaced/);
});

test("incomplete responses cannot mark training successful or discard a draft", async t => {
  const { p } = setup(t);
  p._replacementIndex = 0;
  p._refresh = async () => {};
  for (const result of [{}, { pending: true }, { committed: false }, null]) {
    p._call = async () => result;
    await p._commitEnrollment();
    assert.equal(p._replacementIndex, 0);
    assert.equal(p._lastTrainedUserId, null);
    assert.match(p._message, /could not be confirmed/);
  }
});

test("panel profile tests cannot submit while a recording or training is active", async t => {
  const { p } = setup(t);
  let count = 0;
  p._call = async () => { count++; return { available: false }; };
  p._lastWav = new Uint8Array([0, 0]);
  p._recordingPending = true;
  await p._testProfile();
  p._recordingPending = false;
  p._status.training_status = { state: "training" };
  await p._testProfile();
  assert.equal(count, 0);
  p._status.training_status = { state: "ready" };
  await p._testProfile();
  assert.equal(count, 1);
});


test("performance displays coverage, confidence intervals and safe device names", t => {
  const { p } = setup(t);
  const event = { events: 0, total: 3, lower: 0, upper: .5615 };
  const reviewed = { guest_accepts: event, wrong_residents: event, resident_misses: event };
  p._calibration = { observed: {
    turns: 12, timeouts: event, insufficient_speech: event, unavailable: event,
    shadow_coverage: { ...event, events: 3, total: 12 }, recognition: reviewed, application: reviewed,
    latency: [{source: "<i>kitchen</i>", count: 12, p50_ms: 10, p95_ms: 88}],
  } };
  p._render();
  p._activate("calibration");
  const report = p.shadowRoot.querySelector("#observedAssist");
  assert.ok(report);
  assert.match(report.textContent, /3 of 12/);
  assert.match(report.textContent, /88 ms/);
  assert.match(report.textContent, /56\.1%|56\.2%/);
  assert.equal(report.querySelector("i"), null);
  assert.equal(report.querySelectorAll("dl.facts").length, 2);
  for (const list of report.querySelectorAll("dl.facts")) {
    assert.equal(list.querySelectorAll("dt").length, 3);
    assert.equal(list.querySelectorAll("dd").length, 3);
    assert.match(list.textContent, /Guests accepted/);
  }
});


test("one-recording drafts and unpaired profiles get accurate guidance", t => {
  const { p } = setup(t);
  p._status.backend_profiles = ["bob"];
  p._status.profile_conflicts = { alice: "confirm" };
  p._status.staged.alice = [0];
  p._replacementIndex = 3;
  p._render();
  const status = p.shadowRoot.getElementById("voiceTask");
  assert.match(status.textContent, /Profile paused/);
  assert.match(status.textContent, /Replacing recording 4[\s\S]*Replacement saved/);
  assert.doesNotMatch(status.textContent, /more recordings|profile active/);
});

test("the visible profile summary respects backend conflicts, busy state and availability", t => {
  const { p } = setup(t);
  p._status.backend_profiles = ["alice", "bob"];
  p._status.staged = {};
  const summary = () => {
    p._render();
    const badges = p.shadowRoot.querySelectorAll("#voiceTask .heading .tag");
    assert.equal(badges.length, 1);
    return badges[0];
  };
  assert.match(summary().textContent, /Active profile/);
  p._status.profile_conflicts = { alice: "confirm" };
  assert.match(summary().textContent, /Profile paused/);
  assert.doesNotMatch(summary().textContent, /Active profile/);
  assert.equal(p.shadowRoot.getElementById("commitBtn"), null);
  assert.ok(p.shadowRoot.getElementById("newDraftBtn"));
  p._status.profile_conflicts = {};
  p._status.training_status = { state: "retrying", user_id: "alice" };
  assert.match(summary().textContent, /Checking/);
  assert.doesNotMatch(summary().textContent, /Active profile/);
  p._status.training_status.user_id = "bob";
  assert.match(summary().textContent, /Active profile/);
  p._status.backend_loaded = false;
  assert.match(summary().textContent, /Profile paused/);
});

test("one resident's restore problem stays visible after another profile succeeds", t => {
  const { p } = setup(t);
  p._status.training_status = { user_id: "bob", state: "ready", message: "Finished" };
  p._status.training_errors = { alice: "Choose fewer recordings." };
  p._status.shadow_cleanup_deferred = true;
  p._render();
  assert.match(p.shadowRoot.getElementById("trainingStatus").textContent, /Choose fewer/);
  assert.match(p.shadowRoot.textContent, /Re-enable the experimental engine/);
  p._userId = "bob";
  p._render();
  assert.equal(p.shadowRoot.getElementById("trainingStatus"), null);
});

test("a former user's unfinished recordings can be removed without clearing the selected draft", async t => {
  const { p, w } = setup(t);
  p._status.inactive_drafts = [{ id: "inactive", name: "<i>Former</i>", count: 2 }];
  p._replacementIndex = 1;
  p._render();
  const button = p.shadowRoot.querySelector('[data-discard-draft="inactive"]');
  assert.ok(button);
  assert.equal(button.parentElement.querySelector("i"), null);
  const sent = [];
  p._refresh = async () => {};
  p._call = async msg => { sent.push(msg); return { discarded: 2 }; };
  w.confirm = () => false;
  button.click();
  assert.equal(sent.length, 0);
  w.confirm = question => question.includes("2 unfinished");
  await p._discardStagedEnrollment("inactive");
  assert.equal(sent[0].user_id, "inactive");
  assert.equal(sent[0].type, "speaker_recognition/discard_staged_samples");
  assert.equal(p._replacementIndex, 1);
});


test("ready without the promised receipt cannot confirm a recording replacement", t => {
  const { p } = setup(t);
  p._replacementIndex = 0;
  p._pendingTraining = { user: "alice", id: "original", index: 0 };
  p._status.training_receipts = {};
  p._status.training_status = { state: "ready", operation_id: "original" };
  p._status.backend_profiles = ["alice"];
  p._checkTrainingStatus();
  assert.equal(p._lastTrainedUserId, null);
  assert.equal(p._replacementIndex, 0);
  assert.match(p._message, /could not be confirmed/);
  p._status.training_receipts.original = "trained";
  p._checkTrainingStatus();
  assert.match(p._message, /Recording 1 replaced/);
  assert.equal(p._lastTrainedUserId, "alice");
});


test("a retake asks for the original phrase and full retraining remains optional", t => {
  const { p, w } = setup(t);
  p._status.backend_profiles = ["alice", "bob"];
  p._status.staged = {};
  p._status.profile_clips = { alice: [
    { index: 0, phrase: "A", prompt_index: 0 },
    { index: 1, phrase: "C", prompt_index: 2 },
  ] };
  p._message = "Recording 1 replaced.";
  p._render();
  const select = p.shadowRoot.getElementById("replaceSampleSelect");
  select.value = "1";
  select.dispatchEvent(new w.Event("change"));
  assert.equal(p._sampleIndex, 0);
  assert.match(p.shadowRoot.querySelector(".prompt").textContent, /Replacement phrase[\s\S]*C/);
  assert.doesNotMatch(p.shadowRoot.textContent, /Recording 1 replaced/);
  p.shadowRoot.getElementById("cancelReplaceBtn").click();
  assert.ok(p.shadowRoot.getElementById("newDraftBtn"));
  assert.equal(p.shadowRoot.getElementById("recorder"), null);
  assert.doesNotMatch(p.shadowRoot.getElementById("voiceTask").textContent, /more needed/);
  p._status.enrolled_users = ["bob"];
  p._render();
  assert.match(p.shadowRoot.querySelector("#selectedEnrollmentStatus").textContent, /0 of 5 ready/);
});

const comparisonClip = { original_wav_base64: "d2F2MQ==", enhanced_wav_base64: "d2F2Mg==", sample_rate: 16000 };

test("clearing review recordings removes both live comparison players and blocks late replies", async t => {
  const { p, w } = setup(t);
  p._status.live_test_result = { source_confirmed: true, utterance_sequence: 4, stt_entity_id: "stt.a" };
  p._activate("recognition");
  p._settings.review_audio = { enabled: true, max_clips: 10, max_days: 0, retained: 1 };
  p._call = async () => comparisonClip;
  await p._loadEnhancementPreview(4);
  const players = [...p.shadowRoot.querySelectorAll(".audioCompare audio[src]")];
  assert.equal(players.length, 2);
  w.confirm = () => true;
  p._refreshHistory = async () => {};
  p._call = async () => ({ ...p._settings.review_audio, retained: 0, removed: 1 });
  p._activate("settings");
  await p._saveReviewPrivacy(true);
  assert.equal(p._enhancementPreview, null);
  assert.equal(p.shadowRoot.querySelectorAll(".audioCompare audio[src]").length, 0);
  assert.ok(players.every(player => !player.hasAttribute("src")));
  let resolve;
  p._call = () => new Promise(done => { resolve = done; });
  const reply = p._loadEnhancementPreview(4);
  p._clearReviewPlayback();
  resolve(comparisonClip);
  await reply;
  assert.equal(p._enhancementPreview, null);
  assert.equal(p._enhancementBusy, false);
});

test("comparison audio follows expiration, dismissal, supersession and disconnect", async t => {
  const { p } = setup(t);
  p._status.live_test_result = { utterance_sequence: 7, stt_entity_id: "stt.a" };
  p._call = async () => ({ ...comparisonClip, expires_at: new Date(Date.now() - 1000).toISOString() });
  await p._loadEnhancementPreview(7);
  assert.equal(p._enhancementPreview, null);
  p._call = async () => comparisonClip;
  await p._loadEnhancementPreview(7);
  p._hass = { states: {} };
  p._call = async msg => msg.type.endsWith("/settings") ? p._settings : { decisions: [] };
  await p._refreshHistory();
  assert.equal(p._enhancementPreview, null);
  let resolve;
  p._call = () => new Promise(done => { resolve = done; });
  const old = p._loadEnhancementPreview(7);
  p._status.live_test_result = { utterance_sequence: 8, stt_entity_id: "stt.a" };
  resolve(comparisonClip);
  await old;
  assert.equal(p._enhancementPreview, null);
  p._call = async () => comparisonClip;
  await p._loadEnhancementPreview(8);
  assert.ok(p._enhancementPreview);
  p.remove();
  assert.equal(p._enhancementPreview, null);
  assert.equal(p.shadowRoot.querySelectorAll(".audioCompare audio[src]").length, 0);
});

test("late WAV imports cannot replace a newer take for the same recording", async t => {
  const { p } = setup(t);
  let finish;
  const older = p._importWav({ size: 2, arrayBuffer: () => new Promise(resolve => { finish = resolve; }) });
  await p._importWav({ size: 2, arrayBuffer: async () => Uint8Array.of(3, 4).buffer });
  finish(Uint8Array.of(1, 2).buffer);
  await older;
  assert.deepEqual([...p._lastWav], [3, 4]);
  let reject;
  const stale = p._importWav({ size: 1, arrayBuffer: () => new Promise((_, no) => { reject = no; }) });
  await p._importWav({ size: 2, arrayBuffer: async () => Uint8Array.of(5, 6).buffer });
  reject(new Error("outdated import failure"));
  await stale;
  assert.doesNotMatch(p._message, /outdated/);
});

test("enrollment playback stops on user change, failed playback and disconnect", async t => {
  const { p, w } = setup(t);
  const revoked = [], players = [];
  let nextId = 0;
  w.URL.createObjectURL = () => "blob:test-" + nextId++;
  w.URL.revokeObjectURL = value => revoked.push(value);
  w.Audio = class {
    constructor(url) { this.src = url; players.push(this); }
    play() { return players.length === 2 ? Promise.reject(new Error("bad WAV")) : Promise.resolve(); }
    pause() { this.paused = true; }
    removeAttribute(key) { delete this[key]; }
  };
  p._lastWav = Uint8Array.of(1, 2);
  w.confirm = () => true;
  await p._playRecording();
  const select = p.shadowRoot.getElementById("userSelect");
  select.value = "bob";
  select.dispatchEvent(new w.Event("change"));
  assert.ok(players[0].paused);
  assert.deepEqual(revoked, ["blob:test-0"]);
  p._lastWav = Uint8Array.of(3, 4);
  await p._playRecording();
  assert.match(p._message, /play/i);
  await p._playRecording();
  p.remove();
  assert.ok(players[2].paused);
  assert.deepEqual(revoked, ["blob:test-0", "blob:test-1", "blob:test-2"]);
});

test("disappearing users cannot transfer an active microphone take to another profile", async t => {
  const { p, w } = setup(t), m = media(w, p);
  p._hass = { states: {} };
  const granted = p._startRecording();
  m.grant();
  await granted;
  const newer = { ...p._status, users: [{ id: "bob", name: "Bob" }] };
  p._call = async () => newer;
  await p._refresh(true);
  assert.equal(p._userId, "bob");
  assert.equal(m.tracks[0].stopped, true);
  assert.equal(p._recording, null);
  assert.equal(p._lastWav, null);
  assert.equal(p._recordingStopTimer, null);
});

test("identical live clips keep both players on refresh and stop both on dismissal", async t => {
  const { p } = setup(t);
  p._status.live_test_result = { source_confirmed: true, utterance_sequence: 4, stt_entity_id: "stt.a" };
  p._call = async () => ({ ...comparisonClip, enhanced_wav_base64: comparisonClip.original_wav_base64 });
  await p._loadEnhancementPreview(4);
  p._activate("recognition");
  const players = () => [...p.shadowRoot.querySelectorAll(".audioCompare audio[src]")];
  const [original, enhanced] = players();
  p._render();
  assert.equal(players()[0], original);
  assert.equal(players()[1], enhanced);
  p._status.live_test_result = null;
  p._render();
  assert.equal(players().length, 0);
  assert.equal(original.hasAttribute("src"), false);
  assert.equal(enhanced.hasAttribute("src"), false);
});

test("offline media is visible, excluded from ready counts and recoverable", t => {
  const { p } = setup(t);
  p._status.staged = { alice: [0, 1, 2, 3, 4] };
  p._status.unavailable_drafts = { alice: [1] };
  p._render();
  const button = p.shadowRoot.querySelector('[data-sample="1"]');
  assert.match(button.title, /unavailable/i);
  assert.doesNotMatch(button.textContent, /\u2713/);
  assert.match(p.shadowRoot.querySelector("#selectedEnrollmentStatus").textContent, /4 of 5/);
  assert.doesNotMatch(p.shadowRoot.querySelector("#selectedEnrollmentStatus").textContent, /ready to update/i);
  assert.equal(p._nextIncompleteSample(-1), 1);
  assert.ok(p.shadowRoot.querySelector("#commitBtn").disabled);
  assert.ok(!p.shadowRoot.querySelector("#discardStagedBtn").disabled);
  p._status.unavailable_drafts = {};
  p._render();
  assert.ok(!p.shadowRoot.querySelector("#commitBtn").disabled);
  p._status.staged = {};
  p._status.promoted_samples = [{ user: "alice", decision_id: "missing", reason: "missing" }];
  p._status.unavailable_promotions = ["alice"];
  p._render();
  assert.ok(p.shadowRoot.querySelector("#trainPromotedBtn").disabled);
  assert.ok(!p.shadowRoot.querySelector("[data-discard-clip]").disabled);
  assert.match(p.shadowRoot.textContent, /restore media access/i);
});

test("training guidance never reports an unusable or missing take as ready", t => {
  const { p } = setup(t);
  p._status.staged = { alice: [0, 1, 2, 3, 4, 5] };
  p._status.enrollment_quality = { alice: { state: "ready", samples: {
    1: { assessment: "insufficient_speech" }
  } } };
  p._render();
  const status = () => p.shadowRoot.querySelector("#selectedEnrollmentStatus").textContent;
  assert.ok(p.shadowRoot.querySelector("#commitBtn").disabled);
  assert.doesNotMatch(status(), /ready to update/i);
  assert.match(status(), /record again|retake/i);
  assert.equal(p._nextIncompleteSample(0), 1);
  assert.match(p.shadowRoot.querySelector('[data-sample="1"]').title, /retake/i);
  assert.match(status(), /5 of 5 ready/);
  assert.doesNotMatch(status(), /Ready to train/);
  p._status.staged = { alice: [0] };
  p._status.unavailable_drafts = { alice: [0] };
  p._replacementIndex = 3;
  p._render();
  assert.doesNotMatch(status(), /Apply it to keep/i);
  assert.match(status(), /unavailable/i);
  p._status.unavailable_drafts = {};
  p._status.enrollment_quality.alice.samples = { 0: { assessment: "insufficient_speech" } };
  p._render();
  assert.doesNotMatch(status(), /Apply it to keep/i);
  assert.match(status(), /retake/i);
  p._status.enrollment_quality.alice.samples = {};
  p._render();
  assert.match(status(), /Apply it to keep/i);
});

for (const bulk of [false, true]) {
  test("ignoring " + (bulk ? "pending reviews" : "one review") + " releases playback before a failed refresh", async t => {
    const { p, w } = setup(t);
    const released = [];
    w.URL.revokeObjectURL = url => released.push(url);
    w.confirm = () => true;
    p._status.live_test_result = { source_confirmed: true, utterance_sequence: 4, stt_entity_id: "stt.a" };
    p._history = { decisions: [
      { decision_id: "one", has_audio: true, utterance_sequence: 4 },
      { decision_id: "two", has_audio: true, utterance_sequence: 5 },
      { decision_id: "keep", has_audio: true, utterance_sequence: 6, feedback: "correct" },
    ] };
    for (const id of ["one", "two", "keep"]) p._reviewAudioUrls.set(id, "blob:" + id);
    p._call = async () => comparisonClip;
    await p._loadEnhancementPreview(4);
    p._activate("calibration");
    const old = p.shadowRoot.querySelector('[data-review-audio="one"]');
    assert.ok(old.hasAttribute("src"));
    p._call = async () => ({ dismissed: bulk ? 2 : true });
    p._refreshHistory = async () => { throw new Error("offline"); };
    if (bulk) await p._dismissAllReviews();
    else await p._dismissReview("one");
    assert.equal(old.hasAttribute("src"), false);
    assert.deepEqual(released, bulk ? ["blob:one", "blob:two"] : ["blob:one"]);
    assert.equal(p._enhancementPreview, null);
    assert.equal(p._history.decisions.length, bulk ? 1 : 2);
    assert.equal(p._reviewAudioUrls.get("keep"), "blob:keep");
  });
}

test("STT-only reviews confirm a speaker separately from Assist identity", async t => {
  const { p } = setup(t);
  const row = { decision_id: "stt", accepted: true, user_id: "alice", identity_eligible: false };
  p._history = { decisions: [row] };
  p._panelSection = "calibration";
  p._render();
  assert.match(p.shadowRoot.textContent, /Matched Alice[\s\S]*No Conversation result/);
  const sent = [];
  p._call = async msg => { sent.push(msg); return {}; };
  p._refreshHistory = async () => {};
  const card = p.shadowRoot.querySelector('[data-feedback-card="stt"]');
  assert.equal(card.querySelector("option[value=alice]"), null);
  card.querySelector('[data-feedback="correct"]').click();
  assert.equal(sent[0].actual_user_id, "alice");
  row.feedback = "correct";
  p._showReviewed = true;
  p._render();
  assert.match(p.shadowRoot.textContent, /Feedback needs correction/);
  row.actual_user_id = "alice";
  row.identity_applied = true;
  row.identity_eligible = true;
  p._render();
  assert.match(p.shadowRoot.textContent, /Matched Alice[\s\S]*Assist used Alice/);
});

test("wait guidance is per proxy and warns about censored timeouts", t => {
  const { p } = setup(t);
  const hint = {source: "stt.<source>", trial_ms: 250, count: 25};
  p._calibration = {observed: { turns: 25, latency: [], recognition: {}, application: {}, wait_hints: [hint] }};
  assert.match(p._renderObservedResults(), /250 ms speaker wait/);
  assert.doesNotMatch(p._renderObservedResults(), /<source>/);
  hint.trial_ms = null;
  hint.timeouts = 2;
  assert.match(p._renderObservedResults(), /2 timed out/);
  p._status.backend_unavailable = true;
  p._render();
  assert.match(p.shadowRoot.textContent, /Recognition service unavailable/);
});
