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
    local_data: { decisions: 3, clips: 2, drafts: 4, queued: 0, comparisons: 0 },
    local_data_confirmation: "preview",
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
  w.confirm = () => false;
  card().querySelector('[data-feedback="wrong_speaker"]').click();
  assert.equal(sent.length, 1);
  assert.equal(sent[0].type, "speaker_recognition/review_feedback");
  assert.equal(sent[0].decision_id, "first");
  assert.equal(sent[0].actual_user_id, null);
});

test("live review updates coalesce, preserve edits on a full page and revoke expired audio", async t => {
  const { p, w } = setup(t);
  const old = { decision_id: "a", accepted: true, user_id: "alice", utterance_sequence: 4, has_audio: true };
  const fresh = { decision_id: "b", accepted: false };
  const newest = { decision_id: "c", accepted: false };
  let calls = 0, closed = 0, event;
  const page = { pending_ids: ["a"], reviewed_ids: [], decisions: [old], pending_count: 1, retained_turns: [4] };
  p._history = page;
  p._panelSection = "calibration";
  p._render();
  p.hass = { connection: {
    subscribeMessage(fn, msg) {
      assert.equal(msg.type, "speaker_recognition/subscribe_reviews");
      event = fn;
      return Promise.resolve(() => { closed++; });
    },
  }};
  const tick = () => new Promise(resolve => w.setTimeout(resolve, 210));
  const q = selector => p.shadowRoot.querySelector(selector);
  q("[data-correct-person]").click();
  const select = q("[data-feedback-speaker]");
  select.value = "bob";
  select.dispatchEvent(new w.Event("change"));
  p._reviewAudioUrls.set("a", "blob:old");
  p._render();
  const player = q("audio");
  let reply = { ...page, pending_ids: ["c", "b", "a"], decisions: [newest, fresh], pending_count: 3 };
  p._call = async msg => { calls++; return reply; };
  event({}); event({});
  await tick();
  assert.equal(calls, 1);
  assert.match(q("#showNewRequests").textContent, /2 new requests/);
  assert.equal(q("[data-feedback-speaker]"), select);
  assert.equal(select.value, "bob");
  assert.equal(q("audio"), player);
  assert.equal(q("[data-decision-id=b]"), null);
  // A different retained decision can share a turn number after a restart.
  reply = { ...reply, retained_ids: ["c"], retained_turns: [4] };
  event({});
  await tick();
  assert.equal(q("audio"), null);
  assert.equal(p._reviewAudioUrls.size, 0);
  q("#showNewRequests").click();
  await tick();
  assert.equal(q("#showNewRequests"), null);
  assert.equal(q("[data-decision-id]").dataset.decisionId, "c");
  reply = { ...reply, pending_ids: ["d","c","b"], decisions: [{ ...fresh, decision_id: "d" }, newest] };
  event({});
  await tick();
  assert.equal(q("[data-decision-id]").dataset.decisionId, "d");
  assert.equal(p._feedbackSelections.size, 0);
  p.remove();
  assert.equal(closed, 1);
  const before = calls;
  event({});
  await tick();
  assert.equal(calls, before);
});

test("Yes labels an unenrolled guest in one click without a dialog", t => {
  const { p, w } = setup(t);
  p._history = { decisions: [{ decision_id: "guest", accepted: false, candidate_user_id: "alice" }] };
  p._panelSection = "calibration";
  p._render();
  let saved;
  p._submitFeedback = (...args) => { saved = args; };
  const yes = p.shadowRoot.querySelector('[data-feedback="correct"]');
  assert.match(p.shadowRoot.querySelector(".review h3").textContent, /unenrolled guest/);
  w.confirm = () => false;
  yes.click();
  assert.deepEqual(saved, ["guest", "correct", undefined]);
});

test("the HA menu works before setup, with native and fallback controls", t => {
  const { p, w } = setup(t);
  let event;
  w.document.addEventListener("hass-toggle-menu", e => { event = e; });
  p.narrow = true;
  p.hass = { language: "en" };
  const menu = p.shadowRoot.querySelector("ha-menu-button");
  assert.equal(menu.hass.language, "en");
  assert.equal(menu.narrow, true);
  p.shadowRoot.getElementById("fallbackMenu").click();
  assert.ok(event.composed && event.bubbles);
  const setupCard = p.shadowRoot.getElementById("setupReadiness");
  assert.ok(setupCard.compareDocumentPosition(p.shadowRoot.getElementById("voiceTask")) & 4);
});

test("satellite enrollment prefers an available source and remembers explicit browser choices", async t => {
  const { p } = setup(t);
  p._status.enrollment_satellites = [{ entity_id: "offline" }, { entity_id: "office", available: true }];
  p._hass = {};
  p._onStatus = () => {};
  p._call = async () => p._status;
  await p._refresh(true);
  assert.equal(p._source, "sat");
  assert.equal(p.shadowRoot.getElementById("satelliteSelect").value, "office");
  p.shadowRoot.querySelector('[data-source="file"]').click();
  p._enrollmentSource = null;
  await p._refresh(true);
  assert.equal(p._source, "file");
  p._recordingTest(true);
  p.shadowRoot.querySelector('[data-source="mic"]').click();
  p._recordingTest(false);
  assert.equal(p._source, "file");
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
  p._status.live_test_result.profile_signature = "verified";
  p._status.profile_signature = "changed";
  p._render();
  assert.match(setupStatus(), /profiles have changed/);
  assert.doesNotMatch(setupStatus(), /Last verified test/);
  p._status.profile_signature = "verified";
  p._status.live_test_result.expected_user_id = "bob";
  p._render();
  assert.match(setupStatus(), /expected person selected/);
});

test("personalization completes setup only for an expected anonymous match on the current proxy", t => {
  const { p } = setup(t);
  p._settings.stt_entries = [{ entry_id: "stt" }];
  const proxy = p._settings.conversation_entries[0];
  proxy.identity_policy = "personalization_only";
  p._status.backend_loaded = true;
  p._status.backend_profiles = ["alice"];
  p._status.satellites = [{ entity_id: "assist_satellite.study", available: true }];
  const result = p._status.live_test_result = {
    user_id: "alice", expected_user_id: "alice", accepted: true, source_confirmed: true,
    satellite_id: "assist_satellite.study", conversation_checked: true, identity_applied: false,
    identity_policy: proxy.identity_policy, identity_blocked_reason: "personalization_only",
    signed_in_context: false, conversation_entry_id: proxy.entry_id, threshold: proxy.min_confidence,
  };
  const status = () => p._setupHint("settings");
  assert.match(status(), /Verified voice only · Alice/);
  for (const [field, value] of Object.entries({
    accepted: false, expected_user_id: "bob", identity_blocked_reason: "admin",
    source_confirmed: false, conversation_checked: false, signed_in_context: true,
    conversation_entry_id: "deleted", threshold: .12,
  })) {
    const before = result[field];
    result[field] = value;
    assert.doesNotMatch(status(), /Verified voice only/, field);
    result[field] = before;
  }
  proxy.identity_policy = result.identity_policy = "personalize_all";
  assert.match(status(), /Verified voice only · Alice/);
  proxy.identity_policy = "non_admins";
  assert.match(status(), /Test the satellite again/);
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
  p._refresh = async () => { p._needsProfileRefresh = false; };
  p._refreshSettings = async () => {
    p._settings.local_data = { decisions: 0, clips: 0, drafts: 0, queued: 0, comparisons: 0 };
    p._settings.local_data_confirmation = "refreshed";
  };
  p._refreshHistory = async () => {};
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
  // A rejected update can leave the prior profile active.
  assert.equal(p._voiceState("alice"), "active");
  p._status.restore_failures = ["alice"];
  assert.equal(p._voiceState("alice"), "paused");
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
  assert.match(p.shadowRoot.textContent, /Was this Alice\?[\s\S]*No Conversation result/);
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

function changeField(w, field, value, type = "change") {
  field.value = value;
  field.dispatchEvent(new w.Event(type, { bubbles: true }));
}

const tick = () => new Promise(resolve => setImmediate(resolve));

test("recording strip stays operable across tasks and keeps the originating person and phrase", async t => {
  const { p, w } = setup(t), m = media(w, p);
  const root = p.shadowRoot;
  p._sampleIndex = 3;
  const start = p._startRecording();
  m.grant();
  await start;
  const node = root.getElementById("capture");
  assert.match(node.textContent, /Recording · Alice · Phrase 4/);
  assert.equal(root.getElementById("userSelect").disabled, true);
  assert.ok([...root.querySelectorAll("[data-sample]")].every(button => button.disabled));
  const wave = () => root.querySelector(".wave path").getAttribute("d");
  const silence = wave();
  p._recording.processor.onaudioprocess({ inputBuffer: { getChannelData: () => new w.Float32Array(16000).fill(.25) } });
  const signal = wave();
  assert.notEqual(signal, silence);
  assert.ok(root.getElementById("level").value > .6);
  root.getElementById("tab-settings").click();
  assert.equal(root.getElementById("capture"), node);
  assert.equal(root.getElementById("stopBtn").closest("[hidden]"), null);
  assert.equal(m.tracks[0].stopped, false);
  root.getElementById("stopBtn").click();
  assert.equal(m.tracks[0].stopped, true);
  assert.equal(p._panelSection, "enrollment");
  assert.ok(p._lastWav);
  assert.equal(wave(), signal);
  assert.equal(p._sampleIndex, 3);
  assert.equal(p._userId, "alice");
  assert.ok(root.getElementById("useBtn"));
  w.confirm = () => false;
  changeField(w, root.getElementById("userSelect"), "bob");
  assert.equal(p._userId, "alice");
  assert.equal(root.getElementById("userSelect").value, "alice");
  assert.ok(p._lastWav);
  w.confirm = () => true;
  changeField(w, root.getElementById("userSelect"), "bob");
  assert.equal(p._userId, "bob");
  assert.equal(p._lastWav, null);
});

test("cancel and section change reject pending grants and release all tracks", async t => {
  const { p, w } = setup(t), m = media(w, p);
  for (const [i, id] of ["cancelRecordingBtn", "tab-calibration"].entries()) {
    const start = p._startRecording();
    p.shadowRoot.getElementById(id).click();
    m.grant(i);
    await start;
    assert.equal(p._recording, null);
    assert.ok(m.tracks[i].stopped);
    assert.equal(m.contexts.length, 0);
  }
  p._activate("enrollment");
  const third = p._startRecording();
  m.grant(2);
  await third;
  p._activate("settings");
  p.shadowRoot.getElementById("cancelRecordingBtn").click();
  assert.ok(m.tracks[2].stopped);
  assert.equal(p._lastWav, null);
});

test("silence is actionable and does not become an enrollment take", async t => {
  const { p, w } = setup(t), m = media(w, p);
  const start = p._startRecording();
  m.grant();
  await start;
  p._recording.processor.onaudioprocess({ inputBuffer: { getChannelData: () => new w.Float32Array(16000) } });
  await p._stopRecording();
  assert.equal(p._lastWav, null);
  assert.match(p.shadowRoot.querySelector("#voiceNotice[role=alert]").textContent, /No sound/);
});

test("profile health never substitutes another name or an obsolete revision", async t => {
  const { p } = setup(t);
  p._status.profile_signature = "v1";
  p._status.backend_profiles = ["bob"];
  p._profileHealth = { available: true, profile_signature: "v1", profiles: [{ user_id: "bob", internal_consistency: .874 }] };
  p._render();
  const health = () => p.shadowRoot.getElementById("profileHealth");
  assert.match(health().textContent, /No current check for Alice/);
  assert.doesNotMatch(health().textContent, /0\.87/);
  p._status.backend_profiles.push("alice");
  p._render();
  assert.doesNotMatch(health().textContent, /0\.87/);
  p._hass = { states: {} };
  let reply;
  p._call = () => new Promise(done => { reply = done; });
  const pending = p._refreshProfileHealth();
  p._status.profile_signature = "v2";
  reply({ profile_signature: "v1", available: true, profiles: [{ user_id: "alice", internal_consistency: .99 }] });
  await pending;
  assert.doesNotMatch(health().textContent, /0\.99/);
  assert.match(health().textContent, /profile changed/i);
  p._status.staged.alice = [];
  p._status.profile_clips = { alice: [{ index: 4, prompt_index: 2 }] };
  p._call = async () => ({ available: true, profile_signature: "v2", profiles: [
    { user_id: "alice", internal_consistency: .72, comparison_unavailable: true,
      sample_warnings: [{ recording_index: null, sample_index: 9 }, { recording_index: 4, sample_index: 3 }] },
  ] });
  await p._refreshProfileHealth();
  assert.match(health().textContent, /0\.72/);
  assert.match(health().textContent, /Update the recognition service/);
  assert.equal(health().querySelectorAll("[data-replace]").length, 1);
  health().querySelector("[data-replace]").click();
  assert.equal(p._replacementIndex, 4);
  assert.match(p.shadowRoot.querySelector("blockquote").textContent, /C/);
});

test("only the chosen review disclosure stays open, with focus and playback stable when a row arrives", t => {
  const { p } = setup(t);
  p._panelSection = "calibration";
  p._history = { retention: { enabled: false }, decisions: [
    { decision_id: "a" }, { decision_id: "b" },
  ] };
  p._render();
  const root = p.shadowRoot;
  const details = () => [...root.querySelectorAll(".decisionDiagnostics")];
  const selected = details()[1];
  selected.open = true;
  const button = selected.querySelector("summary");
  button.focus();
  p._history.decisions.unshift({ decision_id: "new" });
  p._render();
  assert.deepEqual(details().map(d => d.open), [false, false, true]);
  assert.equal(details()[2], selected);
  assert.equal(root.activeElement, button);
  assert.match(root.getElementById("retentionNotice").textContent, /Audio retention is off/);
  assert.equal(root.querySelector("[data-review-play]"), null);
  p._history.decisions.shift();
  p._render();
  assert.deepEqual(details().map(d => d.open), [false, true]);
});

test("review header pages pending and reviewed separately and dismisses only the visible page", async t => {
  const { p, w } = setup(t);
  p._panelSection = "calibration";
  p._hass = { states: {} };
  const sent = [];
  let dismissed = false, confirmation = "";
  w.confirm = message => { confirmation = message; return true; };
  p._call = async msg => {
    sent.push(msg);
    if (msg.type.endsWith("/review_dismiss_all")) {
      dismissed = true;
      return { dismissed: 2 };
    }
    if (msg.type.endsWith("/calibration_analysis")) return {};
    assert.equal(msg.type, "speaker_recognition/review_decisions");
    const rows = msg.scope === "reviewed" ? [{ decision_id: "reviewed", feedback: "correct" }]
      : msg.after ? dismissed ? [] : [{ decision_id: "ten", has_audio: true }, { decision_id: "eleven" }]
        : [{ decision_id: "nine" }];
    return { decisions: rows, pending_count: dismissed ? 10 : 12, reviewed_count: 21,
      next_cursor: msg.after || msg.scope === "reviewed" ? null : "nine", cursor_valid: true };
  };
  await p._refreshHistory();
  const root = p.shadowRoot;
  assert.equal(sent[0].scope, "pending");
  assert.match(root.getElementById("tab-calibration").textContent, /12/);
  root.getElementById("nextPage").click();
  await tick();
  assert.equal(sent[1].after, "nine");
  assert.equal(root.querySelectorAll("[data-decision-id]").length, 2);
  await root.getElementById("ignorePage").onclick();
  await tick();
  assert.match(confirmation, /2 results.*1 review clip/);
  assert.deepEqual(Array.from(sent[2].decision_ids), ["ten", "eleven"]);
  assert.ok(root.querySelector('[data-decision-id="nine"]'));
  root.querySelector('[data-scope="reviewed"]').click();
  await tick();
  assert.equal(sent.at(-1).scope, "reviewed");
  assert.equal(sent.at(-1).after, undefined);
  assert.ok(root.querySelector('[data-decision-id="reviewed"]'));
  assert.equal(root.getElementById("ignorePage"), null);
});

test("undo sends the most recent feedback receipt and cannot undo deletion", async t => {
  const { p } = setup(t);
  p._panelSection = "calibration";
  p._history = { decisions: [{ decision_id: "d", identity_eligible: true, user_id: "bob" }] };
  const sent = [];
  p._call = async msg => { sent.push(msg); return { saved: true, edit_id: "receipt" }; };
  p._refreshHistory = async () => {};
  await p._submitFeedback("d", "correct");
  await p.shadowRoot.getElementById("undoFeedback").onclick();
  assert.deepEqual({ ...sent[1] }, { type: "speaker_recognition/review_undo_feedback", decision_id: "d", edit_id: "receipt" });
  assert.equal(p.shadowRoot.getElementById("undoFeedback"), null);
  await p._dismissReview("d");
  assert.equal(p.shadowRoot.getElementById("undoFeedback"), null);
});

test("technical failures never solicit a guest label or use the wrong timeout advice", t => {
  const { p } = setup(t);
  p._panelSection = "calibration";
  p._history = { decisions: [
    { decision_id: "cpu", recognition_reason: "queue_busy", recognition_status: "unavailable" },
    { decision_id: "http", recognition_reason: "request_timeout" },
    { decision_id: "stt", recognition_reason: "post_stt_deadline" },
    { decision_id: "blank", recognition_status: "insufficient_speech" },
  ] };
  p._render();
  assert.equal(p.shadowRoot.querySelectorAll("[data-feedback]").length, 0);
  assert.equal(p.shadowRoot.querySelectorAll("[data-review-ignore]").length, 4);
  const row = id => p.shadowRoot.querySelector('[data-decision-id="' + id + '"]').textContent;
  assert.match(row("cpu"), /Recognition busy/);
  assert.match(row("blank"), /Too little speech/);
  assert.match(row("stt"), /increasing the speaker wait/);
  assert.doesNotMatch(row("http"), /speaker wait/);
});

function twoProxies(p) {
  const entry = p._settings.conversation_entries[0];
  entry.conversation_options = ["conversation.source", "conversation.other"];
  p._settings.conversation_entries.push({ ...entry, entry_id: "second", min_confidence: .58 });
  p._calibration = {
    analysis_id: "evidence",
    backend: { entry_id: "main", analysis: {
      current_policy: { min_similarity: .55, min_margin: .05 },
      recommended_policy: { min_similarity: .6, min_margin: .06 }, ready: true,
      current_metrics: { false_unknowns: 3 },
      validation_current_metrics: { false_unknowns: 1 }, recommended_metrics: { false_unknowns: 0 },
      proxy_impact: [{ entry_id: "conversation", trials: 1, current: { correct_identity: 0, wrong_speaker: 0, false_accepts: 0 },
        proposed: { correct_identity: 1, wrong_speaker: 0, false_accepts: 0 } }],
    } },
    conversation_entries: p._settings.conversation_entries.map(row => ({ entry_id: row.entry_id,
      analysis: { ready: true, current_threshold: row.min_confidence, recommended_threshold: .84, current_metrics: { missed_speakers: 2 } } })),
  };
}

test("applying a recommendation survives a failed refresh, a stale reply and a later provider-only save", async t => {
  const { p, w } = setup(t);
  twoProxies(p);
  const old = JSON.parse(JSON.stringify(p._settings));
  const root = p.shadowRoot;
  p._panelSection = "settings";
  p._render();
  changeField(w, root.querySelector('[data-confidence="second"]'), "0.81", "input");
  p._panelSection = "calibration";
  p._render();
  assert.match(root.getElementById("backendCalibration").textContent, /correct identities 0 → 1/);
  const updates = [];
  p._hass = { states: {} };
  let reply;
  p._call = async () => new Promise(resolve => { reply = resolve; });
  const slow = p._refreshSettings();
  p._call = async msg => {
    if (msg.type.endsWith("/apply_recommended_threshold")) return { new_threshold: .84 };
    if (msg.type.endsWith("/update_settings")) {
      updates.push(msg);
      return { values: { conversation_entity: "conversation.other", min_confidence: .84 } };
    }
    throw new Error("offline");
  };
  await root.getElementById("applyCalibrationBtn").onclick();
  reply(old);
  await slow;
  assert.equal(p._calibration, null);
  assert.equal(p._settings.conversation_entries[0].min_confidence, .84);
  p._activate("settings");
  const slider = root.querySelector('[data-confidence="conversation"]');
  assert.equal(slider.value, "0.84");
  assert.equal(root.querySelector('[data-confidence="second"]').value, "0.81");
  assert.equal(root.querySelector('[data-confidence-label="second"]').textContent, "0.81");
  changeField(w, root.querySelector('[data-conversation-entity="conversation"]'), "conversation.other");
  await root.querySelector('[data-save-conversation="conversation"]').onclick();
  assert.deepEqual(JSON.parse(JSON.stringify(updates[0])), {
    type: "speaker_recognition/update_settings", entry_id: "conversation",
    conversation_entity: "conversation.other", expected: { conversation_entity: "conversation.source" },
  });
  assert.equal(p._settings.conversation_entries[0].min_confidence, .84);
  assert.equal(p._settingsDrafts.get("second:min_confidence"), "0.81");
});

test("backend recommendations clear only confirmed competing edits and refresh the affected estimates", async t => {
  const { p, w } = setup(t);
  twoProxies(p);
  const root = p.shadowRoot;
  p._activate("settings");
  changeField(w, root.getElementById("backendUrl"), "http://other:8099", "input");
  changeField(w, root.getElementById("backendSimilarity"), ".79", "input");
  p._activate("calibration");
  const calls = [];
  p._call = async msg => {
    calls.push(msg);
    return { new_policy: { min_similarity: .6, min_margin: .06 } };
  };
  let reads = 0;
  p._refreshSettings = p._refreshCalibration = async () => { reads++; };
  w.confirm = () => false;
  await p._applyBackendCalibration();
  assert.equal(calls.length, 0);
  assert.ok(p._hasDraft("main", "acceptance_thresholds"));
  w.confirm = () => true;
  await p._applyBackendCalibration();
  assert.equal(calls[0].analysis_id, "evidence");
  assert.equal(calls[0].type, "speaker_recognition/apply_recommended_backend_thresholds");
  assert.equal(reads, 2);
  assert.equal(p._calibration, null);
  assert.equal(p._hasDraft("main", "acceptance_thresholds"), false);
  assert.ok(p._hasDraft("main", "backend_url"));
  p._activate("settings");
  assert.equal(root.getElementById("backendMargin").value, "0.06");
  assert.equal(root.getElementById("backendSimilarity").value, "0.6");
  assert.equal(root.getElementById("backendUrl").value, "http://other:8099");
});

test("strictness saves only engine-specific thresholds, keeping independent proxy edits", async t => {
  const { p, w } = setup(t);
  const root = p.shadowRoot;
  const q = selector => root.querySelector(selector);
  p._settings.main.engine_id = "campplus";
  p._activate("settings");
  assert.match(q('[data-settings-entry="main"]').textContent, /CAM\+\+/);
  assert.equal(q("#strictnessRange").closest("details"), null);
  const override = q('[data-confidence="conversation"]');
  assert.equal(override.closest("details").open, false);
  changeField(w, override, "0.86", "input");
  changeField(w, q("#strictnessRange"), "0.68", "input");
  assert.equal(q("#backendSimilarity").value, "0.68");
  const calls = [];
  p._call = async msg => { calls.push(msg); return {}; };
  p._refreshCalibration = async () => {};
  const refresh = p._refreshSettings.bind(p);
  p._refreshSettings = async () => {};
  await q("#saveMainSettings").onclick();
  assert.equal(calls.length, 1);
  assert.equal(calls[0].engine_id, "campplus");
  assert.equal(calls[0].min_confidence, undefined);
  assert.equal(calls[0].acceptance_thresholds.min_similarity, .68);
  assert.equal(calls[0].acceptance_thresholds.min_margin, .05);
  assert.equal(calls[0].expected.acceptance_thresholds.min_similarity, .55);
  assert.equal(override.value, "0.86");
  changeField(w, q("#backendSimilarity"), "0.64", "input");
  assert.equal(q("#strictnessRange").value, "0.64");
  p._hass = {};
  p._call = async () => ({ ...p._settings, main: { ...p._settings.main, engine_id: "resemblyzer" } });
  await refresh(true);
  assert.equal(p._hasDraft("main", "acceptance_thresholds"), false);
  assert.match(q("#settingsNotice").textContent, /engine changed/);
  assert.equal(override.value, "0.86");
});

test("a Repairs link selects the relevant proxy once and offers names without admin access", t => {
  const { p, w } = setup(t);
  w.history.replaceState({}, "", "/speaker-recognition?voice_permissions=second");
  const linked = w.document.createElement("speaker-recognition-settings-panel");
  w.document.body.append(linked);
  linked._status = p._status;
  linked._settings = p._settings;
  const proxy = linked._settings.conversation_entries[0];
  Object.assign(proxy, { identity_policy: "non_admins", speaker_note_enabled: false });
  linked._settings.conversation_entries.push({ ...proxy, entry_id: "second", identity_policy_needs_review: true });
  linked._render();
  const root = linked.shadowRoot;
  const target = root.querySelector('[data-settings-entry="second"] [data-field="identity_policy"]');
  assert.ok(target);
  assert.equal(root.activeElement, target);
  changeField(w, target, "personalize_all");
  assert.match(target.closest(".policy").textContent, /without granting account access/);
  assert.equal(target.closest(".policy").querySelector('[role="switch"]').checked, false);
  assert.equal(proxy.identity_policy, "non_admins");
  const other = root.querySelector('[data-settings-entry="conversation"] [data-field="identity_policy"]');
  other.focus();
  linked._render();
  assert.equal(root.activeElement, other);
  linked.remove();
});

test("speaker notes save independently, survive redraw and stay scoped to the edited proxy", async t => {
  const { p } = setup(t);
  const proxy = p._settings.conversation_entries[0];
  Object.assign(proxy, { identity_policy: "personalize_all", speaker_note_enabled: false });
  p._settings.conversation_entries.push({ ...proxy, entry_id: "other" });
  const calls = [];
  p._call = async msg => { calls.push(msg); return {}; };
  p._refreshSettings = p._refreshCalibration = async () => {};
  p._activate("settings");
  const toggle = id => p.shadowRoot.querySelector(`[data-settings-entry="${id}"] [role="switch"]`);
  const save = () => p.shadowRoot.querySelector('[data-save-conversation="conversation"]').onclick();
  for (const enabled of [true, false]) {
    toggle("conversation").click();
    p._render();
    assert.equal(toggle("conversation").checked, enabled);
    assert.equal(toggle("other").checked, false);
    assert.equal(proxy.speaker_note_enabled, !enabled);
    await save();
    assert.deepEqual(JSON.parse(JSON.stringify(calls.at(-1))), {
      type: "speaker_recognition/update_settings", entry_id: "conversation",
      expected: { speaker_note_enabled: !enabled }, speaker_note_enabled: enabled,
    });
    assert.equal(proxy.speaker_note_enabled, enabled);
  }
});

test("voice account permissions require explicit decisions and warn about admin access", async t => {
  const { p, w } = setup(t);
  const proxy = p._settings.conversation_entries[0];
  Object.assign(proxy, { identity_policy: "non_admins", identity_policy_needs_review: true, speaker_note_enabled: false });
  p._activate("settings");
  const q = selector => p.shadowRoot.querySelector(selector);
  const select = q('[data-field="identity_policy"]');
  const save = () => q('[data-save-conversation="conversation"]').onclick();
  const calls = [];
  p._call = async msg => { calls.push(msg); return {}; };
  p._refreshSettings = p._refreshCalibration = async () => {};
  assert.equal(select.value, "");
  changeField(w, select, "non_admins");
  await save();
  assert.equal(calls[0].expected.identity_policy, "non_admins");
  assert.equal(calls[0].identity_policy, "non_admins");
  assert.equal(proxy.identity_policy_needs_review, false);
  changeField(w, select, "personalization_only");
  assert.match(q(".policy").textContent, /speaker note/);
  await save();
  assert.equal(calls[1].identity_policy, "personalization_only");
  assert.equal(calls[1].speaker_note_enabled, undefined);
  changeField(w, select, "all_users");
  assert.match(q(".policy .warning").textContent, /administrator permissions/);
  w.confirm = () => false;
  await save();
  assert.equal(calls.length, 2);
  w.confirm = () => true;
  await save();
  assert.equal(calls[2].expected.identity_policy, "personalization_only");
  assert.equal(calls[2].identity_policy, "all_users");
  assert.equal(calls[2].min_confidence, undefined);
});

test("signed-in requests take precedence over a blocked voice match", t => {
  const { p } = setup(t);
  const row = { accepted: true, user_id: "alice", decision_id: "id", identity_blocked_reason: "admin" };
  p._history = { decisions: [row] };
  p._activate("calibration");
  const content = () => p.shadowRoot.querySelector(".reviewDecision").textContent;
  assert.match(content(), /exclude administrators/);
  row.signed_in_context = true;
  p._render();
  assert.match(content(), /signed-in user/);
  assert.doesNotMatch(content(), /exclude administrators/);
});

test("manual threshold changes keep the edit baseline and invalidate cached guidance", async t => {
  const { p, w } = setup(t);
  twoProxies(p);
  const root = p.shadowRoot;
  p._activate("settings");
  const slider = root.querySelector('[data-confidence="conversation"]');
  changeField(w, slider, "0.78", "input");
  p._settings.conversation_entries[0].min_confidence = .9;
  p._render();
  const updates = [];
  p._call = async msg => {
    updates.push(msg);
    return { saved: true, values: { min_confidence: .78 } };
  };
  w.confirm = () => false;
  const save = () => root.querySelector('[data-save-conversation="conversation"]').onclick();
  await save();
  assert.equal(updates.length, 0);
  assert.equal(slider.value, "0.78");
  w.confirm = () => true;
  await save();
  assert.equal(updates[0].expected.min_confidence, .9);
  assert.equal(updates[0].min_confidence, .78);
  assert.equal(updates[0].conversation_entity, undefined);
  assert.equal(p._calibration, null);
});

test("the test page separates source, recognition and identity and hides single-voice margin", t => {
  const { p } = setup(t);
  p._panelSection = "recognition";
  const result = p._status.live_test_result = {
    session_id: "one", source_confirmed: false, satellite_id: null, accepted: true,
    user_id: "alice", candidate_user_id: "alice", margin: null, all_scores: { alice: .54 }, similarity: .54,
    backend_thresholds: { min_similarity: .55, min_margin: .05 }, added_latency_seconds: .012, recognition_seconds: .104,
    conversation_checked: false, expected_user_id: "alice",
  };
  p._render();
  const content = () => p.shadowRoot.getElementById("liveResult").textContent;
  assert.match(content(), /Source not confirmed/);
  p._status.live_test_active = { session_id: "one" };
  p._render();
  assert.match(content(), /Waiting for source confirmation/);
  assert.doesNotMatch(content(), /Alice/);
  Object.assign(result, { source_confirmed: true, satellite_id: "assist_satellite.kitchen", accepted: false,
    conversation_checked: true, signed_in_context: true });
  p._render();
  assert.match(content(), /kept the signed-in user/);
  assert.match(content(), /12 ms added to Assist/);
  assert.match(content(), /104 ms recognition, mostly during transcription/);
  assert.match(content(), /Below minimum 0.550/);
  assert.doesNotMatch(content(), /Lead over runner/);
  Object.assign(result, { margin: .01, all_scores: { alice: .54, bob: .53 } });
  p._render();
  assert.match(content(), /Lead over runner-up/);
  assert.match(content(), /Below minimum 0.050/);
});

test("the fifth distinct take unlocks training and an expired queued copy can be removed alone", async t => {
  const { p, w } = setup(t);
  const s = p._status;
  s.staged.alice = [0, 1, 2, 3, 5];
  s.duplicate_drafts = { alice: [2] };
  p._render();
  const root = p.shadowRoot;
  assert.equal(root.getElementById("commitBtn").disabled, true);
  assert.match(root.textContent, /Duplicate audio on phrase 3/);
  s.duplicate_drafts = {};
  s.promoted_samples = [{ user: "alice", decision_id: "a", reason: "expired" }, { user: "alice", decision_id: "b", reason: null }];
  s.promotion_previews = { alice: { count: 2, confirmation: "both" } };
  p._render();
  assert.equal(root.getElementById("commitBtn").disabled, true);
  assert.match(root.textContent, /Review label expired/);
  const sent = [];
  p._call = async msg => { sent.push(msg); return { discarded: true, count: 1 }; };
  p._refresh = async () => {
    s.promoted_samples = s.promoted_samples.filter(row => row.decision_id === "b");
    s.promotion_previews.alice = { count: 1, confirmation: "only-b" };
  };
  w.confirm = () => true;
  await root.querySelector('[data-discard-clip="a"]').onclick();
  assert.deepEqual({ ...sent[0] }, {
    type: "speaker_recognition/discard_promoted_samples", user_id: "alice", confirm: true, decision_id: "a",
  });
  assert.equal(root.getElementById("commitBtn").disabled, false);
  await root.getElementById("commitBtn").onclick();
  assert.equal(sent[1].promotion_confirmation, "only-b");
});

test("local cleanup sends the displayed impact and its snapshot token", async t => {
  const { p, w } = setup(t);
  const counts = { decisions: 26, clips: 2, drafts: 4, queued: 1, comparisons: 0 };
  Object.assign(p._settings, { local_data: counts, local_data_confirmation: "exact-preview" });
  p._activate("settings");
  let question, sent;
  w.confirm = message => { question = message; return true; };
  p._call = async msg => { sent = msg; return { deleted: true }; };
  await p._deleteLocalData();
  assert.match(question, /26 decisions, 2 review clips, 4 drafts/);
  assert.equal(sent.confirmation, "exact-preview");
  assert.deepEqual(sent.expected_counts, counts);
});

test("the optional panel binds labels to the displayed trial and does not interfere with Test", async t => {
  const { p, w } = setup(t, true);
  const root = p.shadowRoot;
  const engine = { candidate_user_id: "alice", similarity: .84 };
  p._comparison = {
    running: true, shadow_status: { ready: true, configured_users: ["alice", "bob"] },
    pending: { trial_id: "take-1", authoritative: engine, shadow: engine },
  };
  p._activate("evaluation");
  const save = root.getElementById("evaluationSaveGroundTruthBtn");
  assert.ok(save.disabled);
  changeField(w, root.getElementById("evaluationGroundTruthSelect"), "bob");
  assert.ok(!save.disabled);
  const sent = [];
  p._hass = { states: {} };
  p._call = async msg => {
    sent.push(msg);
    return { ...p._comparison, pending: { ...p._comparison.pending, trial_id: "take-2" } };
  };
  save.click();
  await tick();
  assert.equal(sent[0].trial_id, "take-1");
  assert.equal(sent[0].actual_user_id, "bob");
  assert.equal(root.getElementById("evaluationGroundTruthSelect").value, "");
  root.getElementById("evaluationDiscardBtn").click();
  await tick();
  assert.equal(sent[1].trial_id, "take-2");
  p._status.live_test_result = { session_id: "test", source_confirmed: true, utterance_sequence: 4 };
  p._activate("recognition");
  assert.ok(root.getElementById("compareAudio"));
});

test("guest counts exclude wrong residents and terminal tests do not promise more results", t => {
  const { p } = setup(t);
  twoProxies(p);
  const analysis = p._calibration.conversation_entries[0].analysis;
  analysis.current_metrics = { false_accepts: 3, guest_false_accepts: 1, wrong_speaker: 2, missed_speakers: 3 };
  p._activate("calibration");
  assert.match(p.shadowRoot.getElementById("identityCalibration").textContent, /2 wrong person · 1 guests accepted/);
  const result = p._status.live_test_result = { source_confirmed: true, conversation_checked: false, session_id: "test" };
  p._activate("recognition");
  const content = () => p.shadowRoot.getElementById("liveResult").textContent;
  assert.match(content(), /No Conversation result/);
  p._status.live_test_active = { session_id: "test" };
  p._render();
  assert.match(content(), /Waiting for the Conversation proxy/);
  result.recognition_reason = "provider_failure";
  p._render();
  assert.doesNotMatch(content(), /Waiting for the Conversation proxy/);
  assert.match(content(), /Transcription failed/);
});

test("cleanup success keeps recording off when follow-up reads fail", async t => {
  const { p, w } = setup(t);
  const old = { enabled: true, max_days: 0, max_clips: 10, retained: 1 };
  p._settings.review_audio = old;
  p._activate("settings");
  p._hass = { states: {} };
  w.confirm = () => true;
  const writes = [];
  let deletions = 0;
  p._status.live_test_result = { session_id: "old" };
  p._status.inactive_drafts = [{ id: "inactive", count: 2 }];
  p._status.promotion_previews = { alice: { confirmation: "old" } };
  p._comparison = { pending: { trial_id: "old" } };
  p._call = async msg => {
    if (msg.type.endsWith("/delete_local_data")) { deletions++; return { deleted: true }; }
    if (msg.type.endsWith("/configure_review_audio")) {
      writes.push(msg);
      return { ...old, enabled: false, retained: 0, removed: 0 };
    }
    throw new Error("offline");
  };
  await p._deleteLocalData();
  assert.equal(p.shadowRoot.getElementById("keepReviewAudio").checked, false);
  assert.equal(p.shadowRoot.getElementById("deleteLocalData").disabled, true);
  assert.equal(p._stagedIndexes().length, 0);
  assert.equal(p._status.inactive_drafts.length, 0);
  assert.equal(p._status.promotion_previews.alice, undefined);
  assert.equal(p._status.live_test_result, null);
  assert.equal(p._comparison, null);
  await p._deleteLocalData();
  assert.equal(deletions, 1);
  await p._saveReviewPrivacy(false);
  assert.equal(writes[0].enabled, false);
  assert.equal(writes[0].expected.enabled, false);
});

test("remote opt-out revokes all players and invalidates late audio", async t => {
  const { p } = setup(t);
  p._status.live_test_result = { utterance_sequence: 4, source_confirmed: true };
  p._activate("recognition");
  p._call = async () => comparisonClip;
  await p._loadEnhancementPreview(4);
  const players = [...p.shadowRoot.querySelectorAll(".audioCompare audio")];
  assert.equal(players.length, 2);
  p._reviewAudioUrls.set("old", "blob:old");
  p._hass = { states: {} };
  p._history = { decisions: [{ decision_id: "old", has_audio: true }] };
  p._call = async () => ({ ...p._settings, review_audio: { enabled: false, retained: 0 } });
  await p._refreshSettings();
  assert.equal(p._reviewAudioUrls.size, 0);
  assert.equal(p._history.decisions[0].has_audio, false);
  assert.ok(players.every(player => !player.hasAttribute("src")));
  assert.equal(p._enhancementPreview, null);
  assert.equal(p.shadowRoot.getElementById("compareAudio"), null);
});

test("review dismissal releases local playback even on a storage error", async t => {
  const { p, w } = setup(t);
  w.confirm = () => true;
  p._history = { decisions: [{ decision_id: "old", has_audio: true }] };
  p._reviewAudioUrls.set("old", "blob:old");
  p._activate("calibration");
  const audio = p.shadowRoot.querySelector("[data-review-audio]");
  p._call = async () => { throw { code: "save_failed", message: "Disk full" }; };
  await p._dismissReview("old");
  assert.equal(p._reviewAudioUrls.size, 0);
  assert.equal(audio.hasAttribute("src"), false);
  assert.match(p._historyMessage, /Disk full/);
});

test("language changes translate panel copy without reparsing names or translating recordings", t => {
  const { p } = setup(t);
  const root = p.shadowRoot;
  const name = "Alice & {n} <img id=unsafe>";
  p._status.users[0].name = name;
  p._status.phrases[0] = "Say this exact sentence.";
  p._hass = { language: "de-AT", states: {} };
  p._render();
  assert.equal(root.querySelector("h1").textContent, "Sprecherkennung");
  assert.deepEqual([...root.querySelectorAll('[role="tab"]')].map(tab => tab.textContent.trim()),
    ["Stimmen", "Prüfen", "Test", "Optionen"]);
  assert.ok(root.textContent.includes(name));
  assert.equal(root.querySelector("#unsafe"), null);
  assert.ok(root.textContent.includes(p._status.phrases[0]));
  assert.equal(p._t("Phrase {n} saved as a draft.", { n: 3 }), "Satz 3 als Entwurf gespeichert.");
  assert.equal(p._t("Fallback {name}", { name }), "Fallback " + name);
  p.hass = { language: "fr", states: {} };
  assert.equal(root.querySelector("h1").textContent, "Speaker Recognition");
  assert.equal(root.getElementById("tab-settings").textContent.trim(), "Settings");
});

test("refresh distinguishes a local replacement, a remote replacement and a new full draft", async t => {
  const { p } = setup(t);
  const old = { ...p._status, staged: {}, replacement_drafts: {}, draft_confirmations: { alice: "empty" } };
  let incoming = old;
  p._status = old;
  p._hass = { states: {} };
  p._profileHealth = { profiles: [] };
  p._call = async () => incoming;
  p._replaceRecording(2);
  const take = new Uint8Array([5, 6]);
  p._lastWav = take;
  await p._refresh(true);
  assert.equal(p._replacementIndex, 2);
  assert.equal(p._lastWav, take);
  incoming = { ...old, staged: { alice: [0] }, replacement_drafts: { alice: 4 } };
  await p._refresh(true);
  assert.equal(p._replacementIndex, 4);
  assert.equal(p._lastWav, null);
  incoming = old;
  await p._refresh(true);
  assert.equal(p._replacementIndex, null);
  p._replaceRecording(1);
  incoming = { ...old, staged: { alice: [0, 1] } };
  await p._refresh(true);
  assert.equal(p._replacementIndex, null);
  assert.equal(p._sampleIndex, 2);
});

test("capture, training and discard are bound to the displayed person's exact draft", async t => {
  const { p, w } = setup(t);
  const sent = [];
  p._status.draft_confirmations = { alice: "alice-1", inactive: "inactive-1" };
  p._status.inactive_drafts = [{ id: "inactive", count: 2, name: "Former resident" }];
  let refreshes = 0;
  p._refresh = async () => { refreshes++; };
  p._call = async msg => {
    sent.push(msg);
    if (msg.type.endsWith("/stage_sample")) return {};
    throw { code: "profile_changed", message: "Recordings changed." };
  };
  await p._importWav({ size: 2, arrayBuffer: async () => new ArrayBuffer(2) });
  assert.equal(p.shadowRoot.querySelector(".wave"), null);
  p._status.draft_confirmations.alice = "alice-2";
  w.confirm = () => false;
  await p._useRecording();
  assert.equal(sent.length, 0);
  assert.equal(p._lastWav.length, 2);
  w.confirm = () => true;
  await p._useRecording();
  p._satelliteId = "assist_satellite.study";
  await p._startSatellite();
  await p._commitEnrollment();
  await p._discardStagedEnrollment("inactive");
  assert.deepEqual(sent.map(msg => msg.draft_confirmation), ["alice-2", "alice-2", "alice-2", "inactive-1"]);
  assert.equal(refreshes, 4);
  assert.equal(p._messageTone, "warning");
});

test("privacy uses the original edit baseline and asks before replacing stricter limits", async t => {
  const { p, w } = setup(t);
  const old = { enabled: false, max_days: 0, max_clips: 10, retained: 0 };
  p._settings.review_audio = old;
  p._activate("settings");
  const root = p.shadowRoot;
  changeField(w, root.getElementById("reviewDays"), "120", "input");
  root.getElementById("keepReviewAudio").click();
  p._syncRetention({ ...old, max_days: 1, max_clips: 3 });
  p._render();
  assert.equal(root.getElementById("keepReviewAudio").checked, true);
  assert.equal(root.getElementById("reviewLimit").value, "3");
  const sent = [];
  p._call = async msg => { sent.push(msg); return { ...old, ...msg, removed: 0 }; };
  let question;
  w.confirm = message => { question = message; return false; };
  await p._saveReviewPrivacy(false);
  assert.equal(sent.length, 0);
  assert.match(question, /changed since/);
  w.confirm = () => true;
  await p._saveReviewPrivacy(false);
  assert.equal(sent[0].enabled, true);
  assert.equal(sent[0].max_days, 120);
  assert.equal(sent[0].max_clips, 3);
  assert.equal(sent[0].expected.max_days, 1);
  assert.equal(sent[0].expected.enabled, false);
  p._syncRetention(old);
  p._render();
  assert.equal(root.getElementById("keepReviewAudio").checked, false);
});

test("each live session owns its disclosures and explains signed-in context and tied scores", t => {
  const { p } = setup(t);
  p._status.backend_profiles = ["alice", "bob"];
  p._settings.stt_entries = [{ entry_id: "stt" }];
  p._status.satellites = [{ entity_id: "assist_satellite.study", available: true }];
  p._status.live_test_result = {
    session_id: "first", conversation_checked: true, source_confirmed: true,
    signed_in_context: true, accepted: false, similarity: .9, margin: 0,
    all_scores: { alice: .9, bob: .9 }, confidence: .9, threshold: .55,
    backend_thresholds: { min_similarity: .55, min_margin: 0 },
  };
  p._activate("recognition");
  const root = p.shadowRoot;
  const details = () => root.querySelector("#liveResult .decisionDiagnostics");
  assert.match(root.getElementById("setupReadiness").textContent, /Both proxies responded/);
  assert.match(details().textContent, /Tied scores/);
  assert.doesNotMatch(details().textContent, /Assist identity/);
  details().open = true;
  p._render();
  assert.ok(details().open);
  p._status.live_test_result.session_id = "second";
  p._render();
  assert.equal(details().open, false);
});

test("late audio polling cannot end a newer test while its first request is in flight", async t => {
  const { p, w } = setup(t);
  const old = { session_id: "old", conversation_checked: true, source_confirmed: true };
  p._liveSatelliteId = "assist_satellite.study";
  p._status.live_test_result = old;
  p._liveTestSessionId = "old";
  p._activate("recognition");
  let poll, start, release;
  w.setTimeout = cb => { poll = cb; return 123; };
  p._refresh = () => new Promise(resolve => { release = resolve; });
  p._pollForLiveTest("old");
  const late = poll();
  p._call = () => new Promise(resolve => { start = resolve; });
  const pending = p._startLiveTest();
  p._status.live_test_result = old;
  release();
  await late;
  assert.equal(p._liveBusy, true);
  assert.equal(p.shadowRoot.getElementById("liveResult"), null);
  start({ session_id: "new" });
  await pending;
  assert.equal(p._liveTestSessionId, "new");
  assert.equal(p._liveBusy, true);
});

test("disabled evaluation recommends a distinct model and never starts a disabled trial", t => {
  const { p } = setup(t, true);
  const status = { primary_engine_id: "resemblyzer", enabled: false, engine_id: null, ready: true };
  p._comparison = { running: false, shadow_status: status };
  p._activate("evaluation");
  const q = selector => p.shadowRoot.querySelector(selector);
  assert.equal(q("#evaluationStartStopBtn").disabled, true);
  assert.doesNotMatch(q(".comparisonEmpty").textContent, /Start testing/);
  assert.equal(q("#modelComparisonCard code").textContent, "shadow_engine: campplus");
  assert.match(q(".comparisonNotice").textContent, /Resemblyzer remains authoritative/);
  status.primary_engine_id = "campplus";
  p._render();
  assert.match(q(".comparisonNotice").textContent, /CAM\+\+ remains authoritative/);
  assert.equal(q("#modelComparisonCard code").textContent, "shadow_engine: ecapa_tdnn");
  assert.doesNotMatch(q("#modelComparisonCard").textContent, /Resemblyzer/);
  p._comparison.running = true;
  p._render();
  assert.equal(q("#evaluationStartStopBtn").disabled, false);
});

test("comparison, projection and pending trial use the reported engine pair in both languages", t => {
  const { p } = setup(t, true);
  const status = { enabled: true, ready: true, primary_engine_id: "resemblyzer", engine_id: "campplus" };
  const auth = { engine_id: "resemblyzer", similarity: .62 };
  const shadow = { engine_id: "campplus", similarity: .71 };
  const data = p._comparison = {
    shadow_status: status, authoritative: auth, shadow, scoring: true,
    shadow_prefixes: { "1.5": { ...shadow, paired_authoritative: auth, paired_full: shadow } },
  };
  p._activate("evaluation");
  const read = selector => p.shadowRoot.querySelector(selector).textContent;
  assert.match(read(".comparisonStatusRow"), /uses CAM\+\+/);
  assert.match(read(".prefixTable thead"), /CAM\+\+ 1.5 s.*CAM\+\+ full.*Resemblyzer \(measured\)/s);
  data.pending = { trial_id: "one", authoritative: auth, shadow, shadow_prefixes: { "1.0": shadow } };
  data.scoring = false;
  p._render();
  assert.match(read(".prefixPending h4"), /CAM\+\+ early-audio/);
  assert.doesNotMatch(read("#modelComparisonCard"), /ECAPA/);
  auth.engine_id = status.primary_engine_id = "campplus";
  shadow.engine_id = status.engine_id = "ecapa_tdnn";
  p._hass = { language: "de-DE" };
  p._render();
  assert.match(read(".comparisonNotice"), /CAM\+\+ bleibt maßgeblich.*ECAPA-TDNN dient nur dem Vergleich/s);
  assert.match(read(".prefixExperiment h3"), /ECAPA-TDNN · Test der Aufnahmedauer/);
  assert.match(read(".prefixPending h4"), /ECAPA-TDNN · Diagnose/);
  assert.doesNotMatch(read("#modelComparisonCard"), /Resemblyzer/);
  auth.engine_id = status.primary_engine_id = "<img src=x>";
  shadow.engine_id = status.engine_id = "<svg onload=alert()>";
  p._render();
  assert.equal(p.shadowRoot.querySelector("#modelComparisonCard img, #modelComparisonCard svg"), null);
  assert.match(read(".comparisonNotice"), /<img src=x>/);
});

test("optional evaluation can recover an initial failure and stop a degraded session", async t => {
  const { p } = setup(t, true);
  p._hass = { states: {} };
  p._call = async () => { throw new Error("Status offline"); };
  p._activate("evaluation");
  await tick();
  const root = p.shadowRoot;
  assert.match(root.getElementById("modelComparisonCard").textContent, /Status offline/);
  p._call = async () => ({ running: true, shadow_status: { ready: false } });
  await root.getElementById("refreshComparisonBtn").onclick();
  const stop = root.getElementById("evaluationStartStopBtn");
  assert.equal(stop.textContent, "Stop testing");
  assert.equal(stop.disabled, false);
});

test("testing an unsaved take calls recognition without changing the draft", async t => {
  const { p } = setup(t);
  const bytes = p._lastWav = new Uint8Array([0, 1, 2]);
  const calls = [];
  p._call = async request => {
    calls.push(request);
    return { available: true, accepted: true, candidate_user_id: "bob" };
  };
  p._render();
  const button = p.shadowRoot.getElementById("testBtn");
  assert.match(button.textContent, /Test against active voices/);
  button.click();
  await tick();
  assert.equal(calls.length, 1);
  assert.equal(calls[0].type, "speaker_recognition/test_sample");
  assert.equal(calls[0].wav_base64, "AAEC");
  assert.match(p.shadowRoot.getElementById("voiceNotice").textContent, /Recognised as Bob/);
  assert.deepEqual(p._status.staged.alice, [0, 1, 2, 4]);
  assert.equal(p._lastWav, bytes);
});

test("whisper detection follows the verified source even if the speaker is unknown", t => {
  const { p } = setup(t);
  const result = p._status.live_test_result = {
    session_id: "whisper", source_confirmed: false, accepted: false, whisper_pending: true,
  };
  p._activate("recognition");
  const section = () => p.shadowRoot.querySelector('#liveResult [data-key="whisper"]');
  assert.equal(section(), null);
  result.source_confirmed = true;
  p._render();
  assert.match(section().textContent, /Analysis pending/);
  section().open = true;
  Object.assign(result, {
    whisper_pending: false, whisper_available: true, whispering: true, whisper_score: .81,
    whisper_diagnostics: { voicing_score: .12, spectral_centroid_hz: 1875 },
  });
  p._render();
  assert.ok(section().open);
  assert.match(section().querySelector("summary").textContent, /Whisper detection · Yes/);
  assert.match(section().textContent, /1875 Hz/);
  result.whispering = false;
  p._render();
  assert.match(section().querySelector("summary").textContent, /Whisper detection · No/);
  result.whisper_available = false;
  p._render();
  assert.match(section().querySelector("summary").textContent, /Unavailable/);
  assert.doesNotMatch(section().textContent, /1875 Hz/);
});

test("a private profile test never stages or promotes a recording and rejects stale results", async t => {
  const { p } = setup(t);
  p._status.staged = {};
  p._status.profile_signature = "v1";
  p._render();
  const el = id => p.shadowRoot.getElementById(id);
  el("openRecordingTest").click();
  assert.ok(el("chooseFile"));
  assert.equal(el("satelliteBtn"), null);
  const bytes = new Uint8Array([0, 1, 2]);
  await p._importWav({ size: bytes.length, arrayBuffer: async () => bytes.buffer });
  assert.equal(el("useBtn"), null);
  assert.equal(el("commitBtn"), null);
  assert.equal(el("newDraftBtn"), null);
  const calls = [];
  let result = { available: false, recognition_reason: "queue_busy" };
  p._call = async request => { calls.push(request.type); return result; };
  await p._useRecording();
  await p._commitEnrollment();
  await p._startSatellite();
  assert.deepEqual(calls, []);
  el("testBtn").click();
  await tick();
  assert.match(el("voiceNotice").textContent, /Recognition busy/);
  result = { available: true, accepted: true, user_id: "bob", similarity: .84, profile_signature: "v1" };
  await p._testProfile();
  assert.match(el("voiceNotice").textContent, /Matched Bob instead of Alice/);
  assert.ok(el("voiceTask").querySelector(".decisionDiagnostics"));
  const stale = p._testProfile();
  p._status.profile_signature = "v2";
  await stale;
  assert.match(el("voiceNotice").textContent, /active voices changed/);
  assert.equal(el("voiceTask").querySelector(".decisionDiagnostics"), null);
  el("endRecordingTest").click();
  assert.equal(p._lastWav, null);
  assert.deepEqual(calls, Array(3).fill("speaker_recognition/test_sample"));
  assert.deepEqual(p._status.staged, {});
  assert.ok(el("openRecordingTest"));
});

test("Settings and the live result preserve heading navigation and polite updates", t => {
  const { p } = setup(t);
  p._activate("settings");
  const headings = [...p.shadowRoot.querySelectorAll("h1, h2, h3")];
  assert.deepEqual(headings.slice(0, 3).map(el => el.tagName), ["H1", "H2", "H3"]);
  assert.equal(headings[1].textContent, "Settings");
  p._status.live_test_result = { session_id: "one", source_confirmed: true, accepted: false };
  p._activate("recognition");
  const title = p.shadowRoot.querySelector("#liveResult h2");
  assert.equal(title.getAttribute("role"), null);
  assert.equal(title.getAttribute("aria-live"), "polite");
  assert.equal(title.getAttribute("aria-atomic"), "true");
  p._status.live_test_result.accepted = true;
  p._status.live_test_result.user_id = "alice";
  p._render();
  assert.equal(p.shadowRoot.querySelector("#liveResult h2"), title);
  assert.match(title.textContent, /Matched Alice/);
});
