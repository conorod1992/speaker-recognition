export const styles = `
  :host {
    display: block;
    height: 100%;
    overflow: auto;
    container: speaker-panel / inline-size;
    color: var(--primary-text-color, #172d39);
    background: var(--primary-background-color, #f3f6f8);
    font-family: var(--ha-font-family-body, inherit);
    font-size: 15px;
    line-height: 1.48;
    --paper: var(--primary-background-color, #f3f6f8);
    --card: var(--ha-card-background, var(--card-background-color, white));
    --ink: var(--primary-text-color, #172d39);
    --sub: color-mix(in srgb, var(--ink) 70%, var(--card));
    --line: color-mix(in srgb, var(--ink) 15%, var(--card));
    --quiet: color-mix(in srgb, var(--ink) 6%, var(--card));
    --accent: var(--speaker-recognition-accent, #00766e);
    --on-accent: var(--speaker-recognition-on-accent, #fff);
    --warn: #a13741;
    --focus: #6554c0;
    --tint: color-mix(in srgb, var(--accent) 10%, var(--card));
    --danger-bg: color-mix(in srgb, var(--warn) 9%, var(--card));
  }
  :host([dark]) {
    color-scheme: dark;
    --card: var(--ha-card-background, var(--card-background-color, #192a32));
    --ink: var(--primary-text-color, #eff6f8);
    --accent: var(--speaker-recognition-accent, #69dfc8);
    --on-accent: var(--speaker-recognition-on-accent, #102725);
    --focus: #c3b9ff;
    --warn: #ffa0a6;
    color: var(--ink);
    background: var(--primary-background-color, #111d22);
  }
  *, *::before, *::after { box-sizing: border-box; }
  [hidden] { display: none !important; }
  .visuallyHidden { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); white-space: nowrap; }
  main {
    width: min(100% - 44px, 1024px);
    margin: 32px auto;
    padding-bottom: max(24px, env(safe-area-inset-bottom));
    overflow-wrap: anywhere;
  }
  h1, h2, h3, h4, p, dl, dd { margin: 0; }
  h1, h2, h3, h4, strong, b { color: var(--ink); font-weight: 650; }
  h1 { font-size: clamp(20px, 3cqw, 26px); letter-spacing: -.65px; line-height: 1.2; }
  h2 { font-size: 21px; letter-spacing: -.45px; line-height: 1.32; }
  h3 { font-size: 16px; }
  h4 { font-size: 15px; }
  p, small, .muted, dt { color: var(--sub); }
  p { margin: 8px 0 12px; }
  p:last-child { margin-bottom: 0; }
  small, .meta { font-size: 13px; }
  .meta { font-weight: 450; color: var(--sub); }
  .good, a { color: var(--accent); }
  .warning, button.danger { color: var(--warn); }
  .warning strong, .good strong { color: inherit; }
  button, input, select {
    color: inherit;
    font: inherit;
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 11px;
    padding: 9px 14px;
    min-height: 44px;
    min-width: 0;
    max-width: 100%;
    overflow-wrap: anywhere;
    accent-color: var(--accent);
  }
  button, select, summary, input[type="checkbox"] { cursor: pointer; }
  input:not([type="checkbox"]), label select { width: 100%; }
  input[type="checkbox"] { width: 20px; height: 20px; flex: none; }
  input[type="range"] { padding: 0; margin: 0; }
  select, input:not([type="checkbox"]) { display: block; padding-inline: 10px; font-weight: 400; }
  label { display: block; font-weight: 600; }
  label:not(.row) > select, label:not(.row) > input { margin-top: 6px; }
  button {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 8px;
    font-weight: 550;
    transition: background-color .15s, border-color .15s;
  }
  button:hover:enabled, select:hover:enabled { background: var(--quiet); }
  button:disabled, input:disabled, select:disabled { opacity: .6; cursor: default; }
  :focus-visible { outline: 3px solid var(--focus); outline-offset: 3px; }
  svg { width: 21px; height: 21px; flex: none; vertical-align: middle; }
  .flat, nav button, .link { background: none; border: 0; }
  .link { color: var(--accent); padding: 8px; }
  .flat { padding: 10px; }
  .primary, .primary:hover:enabled { color: var(--on-accent); background: var(--accent); padding: 12px 21px; border-color: transparent; }
  .primary:hover:enabled { filter: brightness(.92); }
  .row, header, nav { display: flex; align-items: center; gap: 10px; }
  .row { flex-wrap: wrap; }
  .row > *, .grid > *, .stack > *, .person > * { min-width: 0; }
  .row > label, .grow { flex: 1 1 160px; }
  .between, header { justify-content: space-between; }
  .heading { margin-bottom: 18px; }
  .logo, .avatar {
    display: grid;
    place-items: center;
    flex: none;
    width: 42px;
    height: 42px;
    border-radius: 13px;
    background: var(--accent);
    color: var(--on-accent);
  }
  .logo svg { width: 27px; height: 27px; }
  .brand { flex-wrap: nowrap; min-width: 0; }
  ha-menu-button:not(:defined), ha-menu-button:defined + #fallbackMenu { display: none; }
  #fallbackMenu, ha-menu-button { flex: none; }
  .avatar {
    border-radius: 50%;
    background: color-mix(in srgb, var(--focus) 11%, var(--card));
    color: var(--focus);
    font-weight: 650;
    font-size: 15px;
  }
  .dot { display: inline-block; width: 8px; height: 8px; background: currentColor; border-radius: 50%; margin-inline-end: 6px; vertical-align: 2px; }
  nav { gap: 20px; margin: 20px 0 24px; border-bottom: 1px solid var(--line); }
  nav button { position: relative; padding: 14px 8px; color: var(--sub); border-radius: 8px 8px 0 0; }
  nav [aria-selected="true"] { color: var(--accent); }
  nav [aria-selected="true"]::after { content: ''; position: absolute; bottom: -1px; height: 3px; inset-inline: 0; border-radius: 3px; background: currentColor; }
  .count { font-size: 12px; padding: 1px 7px; background: var(--accent); color: var(--on-accent); border-radius: 12px; }
  .grid { display: grid; grid-template-columns: minmax(0, 1.9fr) minmax(270px, 1fr); gap: 22px; align-items: start; }
  .stack { display: grid; grid-template-columns: minmax(0, 1fr); gap: 16px; }
  .card {
    min-width: 0;
    padding: 24px;
    border: 1px solid var(--line);
    background: var(--card);
    border-radius: 18px;
    box-shadow: 0 3px 7px #18455705;
  }
  .tag { padding: 4px 10px; font-weight: 550; font-size: 13px; background: var(--tint); color: var(--accent); border-radius: 8px; }
  .tag.quiet { color: var(--sub); background: var(--quiet); }
  .source { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); background: var(--quiet); border-radius: 12px; padding: 4px; margin: 18px 0; }
  .source.testSources { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .source button { font-size: 14px; background: none; border: 0; color: var(--sub); padding: 8px; gap: 7px; }
  .source button[aria-pressed="true"] { color: var(--ink); background: var(--card); box-shadow: 0 1px 4px #11293520; border-radius: 9px; }
  .prompt { overflow: hidden; padding: 25px 24px 12px; border-radius: 15px; background: var(--tint); text-align: center; }
  .prompt small { color: var(--accent); font-weight: 650; letter-spacing: 1.5px; text-transform: uppercase; font-size: 12px; }
  blockquote { font-size: clamp(22px, 3cqw, 29px); font-weight: 550; letter-spacing: -.6px; line-height: 1.28; margin: 14px auto 10px; max-width: 450px; text-wrap: balance; }
  .wave { display: block; color: var(--accent); width: 100%; height: 60px;
    mask-image: linear-gradient(90deg, #0005, #000 45%, #000 55%, #0005); }
  .steps { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 7px; margin: 12px 0 18px; }
  .steps button { font-size: 14px; font-weight: 550; padding: 4px; border-radius: 9px; }
  .steps .done { background: var(--tint); border-color: transparent; color: var(--accent); }
  .steps button:last-child { border-style: dashed; border-color: var(--sub); }
  .steps button[aria-current] { background: var(--accent); color: var(--on-accent); font-weight: 700; }
  .action { justify-content: center; margin-top: 18px; }
  .help { margin-top: 10px; font-size: 14px; text-align: center; }
  .person { width: 100%; text-align: start; justify-content: flex-start; padding: 12px 10px; gap: 12px; border: 1px solid transparent; margin-top: 6px; }
  .person[aria-pressed="true"] { border-color: var(--accent); background: var(--tint); }
  .person small { display: block; font-weight: 400; }
  .person svg { margin-inline-start: auto; color: var(--sub); }
  .person:nth-of-type(even) .avatar { background: var(--quiet); color: var(--ink); }
  summary { color: var(--sub); font-weight: 550; padding: 12px 0; min-height: 44px; }
  details { border-top: 1px solid var(--line); margin-top: 16px; }
  details.card { margin-top: 0; padding-block: 10px; }
  details.card[open] { padding-bottom: 22px; }
  details.card > summary { color: var(--ink); font-size: 16px; }
  details.setup { padding-block: 0; margin-bottom: 12px; }
  details.setup > summary { color: var(--accent); font-size: 14px; }
  details.setup > summary small { margin-inline-start: 6px; font-variant-numeric: tabular-nums; }
  .setup ol { display: flex; flex-wrap: wrap; list-style: none; gap: 8px 18px; padding: 0; font-size: 14px; }
  .setup li svg { margin-inline-end: 4px; width: 16px; }
  .strictness { flex-wrap: nowrap; }
  .strictness #strictnessRange { flex: 1; padding-inline: 0; }
  .strictness #backendSimilarity { width: 92px; }
  .policy { margin-top: 16px; }
  .speakerNote { display: flex; align-items: center; justify-content: space-between; gap: 12px; min-height: 44px; cursor: pointer; }
  .speakerNote + p { margin-top: 0; color: var(--sub); }
  @media (forced-colors: none) {
    label.speakerNote input[role="switch"] { appearance: none; width: 40px; height: 24px; min-height: 0; padding: 3px; margin: 0; border: 0; border-radius: 12px; background: var(--sub); }
    .speakerNote input::before { content: ""; display: block; width: 18px; height: 18px; border-radius: 50%; background: var(--card); }
    .speakerNote input:checked { background: var(--accent); }
    .speakerNote input:checked::before { margin-inline-start: auto; background: var(--on-accent); }
  }
  .note, .message { background: var(--quiet); padding: 12px 16px; border-radius: 12px; margin: 12px 0; }
  .message.good { background: var(--tint); }
  .message.warning { background: var(--danger-bg); }
  .capture { position: sticky; top: 8px; z-index: 10; padding: 10px 14px; background: var(--card); border: 2px solid currentColor; color: var(--warn); border-radius: 12px; margin-bottom: 12px; }
  .capture:empty, .message:empty { display: none; }
  .capture strong { color: inherit; }
  .capture meter { width: 100%; max-width: 190px; height: 22px; flex: 1 1 55px; }
  .capture [role="timer"] { font-variant-numeric: tabular-nums; color: var(--ink); }
  .capture .warning { color: var(--warn); font-weight: 650; }
  .capture .stop { background: var(--warn); color: var(--on-accent); }
  #reviewScope { display: inline-flex; background: var(--quiet); padding: 4px; gap: 4px; border-radius: 12px; }
  #reviewScope button { background: transparent; color: var(--sub); font-size: 14px; padding: 8px 12px; border: 0; }
  #reviewScope [aria-pressed="true"] { background: var(--card); color: var(--accent); box-shadow: 0 1px 4px #11293520; }
  #reviews .heading { margin-bottom: 10px; }
  #reviewPager:not(:empty) { margin-top: 16px; }
  #showNewRequests { margin: 8px 0 14px; width: 100%; color: var(--accent); background: var(--tint); }
  .review [data-feedback="correct"] { background: var(--tint); color: var(--accent); border-color: transparent; }
  .review [data-feedback="correct"]:hover { border-color: var(--accent); }
  .review, .divider { padding: 14px 0; border-top: 1px solid var(--line); }
  .review:last-child, .divider:last-child { padding-bottom: 0; }
  .review .row + .row, .divider .row + .row { margin-top: 12px; }
  .review details { border: 0; margin: 4px 0 0; }
  .review summary { font-size: 14px; padding-bottom: 0; }
  .review button { padding: 9px 13px; }
  .review select { font-size: 14px; }
  .review .feedback-actions { margin-top: 8px; }
  .feedback-actions [data-review-ignore] { margin-inline-start: auto; }
  .feedback-actions [data-feedback], .feedback-actions [data-correct-person] { min-width: 70px; }
  .metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(150px, 100%), 1fr)); gap: 12px; margin-top: 12px; }
  .metrics span { background: var(--quiet); border-radius: 10px; padding: 12px; }
  .metrics b, .metrics small { display: block; }
  .metrics b { font-size: 18px; font-variant-numeric: tabular-nums; }
  .facts { margin-top: 12px; display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 8px 16px; }
  .facts dd { text-align: end; font-variant-numeric: tabular-nums; }
  #modelReplay table { width: 100%; table-layout: fixed; border-collapse: collapse; font-size: 13px; overflow-wrap: anywhere; }
  #modelReplay th, #modelReplay td { text-align: end; padding: 9px 3px; border-bottom: 1px solid var(--line); font-variant-numeric: tabular-nums; }
  #modelReplay th:first-child { text-align: start; width: 38%; }
  .audioCompare { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(240px, 100%), 1fr)); gap: 16px; }
  audio { display: block; width: 100%; margin-top: 8px; }
  .metricTableWrap { overflow-x: auto; margin-top: 12px; }
  .metricTable { width: 100%; border-collapse: collapse; font-size: 14px; }
  .metricTable th, .metricTable td { text-align: start; padding: 7px; border-bottom: 1px solid var(--line); }
  #voiceTask > .divider, #calibrationCard > .divider { margin-top: 16px; }
  .personPicker { position: relative; display: flex; align-items: center; min-height: 44px; margin-block: -6px; }
  .personPicker svg { width: 16px; height: 16px; margin-inline-start: 4px; transform: rotate(90deg); }
  .personPicker select { position: absolute; inset: 0; width: 100%; height: 100%; opacity: 0; }
  .personPicker:focus-within { outline: 3px solid var(--focus); outline-offset: 3px; border-radius: 6px; }
  @container speaker-panel (max-width: 810px) {
    main { width: calc(100% - 26px); max-width: 620px; margin: 18px auto; }
    nav { justify-content: space-between; gap: 0; margin: 10px 0 16px; }
    nav button { font-size: 14px; padding: 12px 5px; gap: 4px; }
    nav svg, .service, .source svg { display: none; }
    .grid { grid-template-columns: minmax(0, 1fr); gap: 14px; }
    .card { padding: 16px; border-radius: 14px; }
    .prompt { padding: 16px 12px 6px; }
    .source button { font-size: 13px; padding: 4px; }
    .source { margin: 12px 0; }
    .steps { gap: 5px; margin: 8px 0 14px; }
    .wave { height: 42px; }
    .heading { margin-bottom: 14px; }
    h2 { font-size: 18px; }
    .action { margin-top: 14px; }
    .primary { padding: 11px 16px; }
    .logo { display: none; }
    .logo svg { width: 23px; }
    header, .row { gap: 7px; }
    .capture { font-size: 13px; }
    .capture button { padding: 6px; }
    .tag { font-size: 12px; }
    .review .row { gap: 6px; }
    .count { padding: 0 5px; }
    .capture .grow { flex-basis: 110px; }
  }
  @container speaker-panel (max-width: 360px) {
    main { width: calc(100% - 16px); }
    .card { padding: 12px; }
    nav button, .source button { font-size: 12px; padding-inline: 3px; }
    h1 { font-size: 18px; }
    .steps { gap: 3px; }
  }
`;
