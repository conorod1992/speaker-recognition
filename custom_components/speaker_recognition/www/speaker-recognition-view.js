// Keep controls and media mounted while an unrelated part of the panel updates.
// Nodes that can move relative to their siblings need a stable key. Other nodes
// are matched by type in document order, scoped to their immediate parent.
function key(node) {
  return node.dataset?.key || node.id;
}

function patch(current, next) {
  if (current.nodeType !== Node.ELEMENT_NODE) {
    if (current.nodeValue !== next.nodeValue) current.nodeValue = next.nodeValue;
    return;
  }
  for (const attr of Array.from(current.attributes)) {
    if (attr.name === "open" && current.localName === "details") continue;
    if (!next.hasAttribute(attr.name)) current.removeAttribute(attr.name);
  }
  for (const { name, value } of next.attributes) {
    if (name === "open" && current.localName === "details") continue;
    if (current.getAttribute(name) !== value) current.setAttribute(name, value);
  }
  reconcile(current, next);
  if (current.localName === "input" && current.type !== "file") {
    if (current.type === "checkbox") current.checked = next.checked;
    else if (current.value !== next.value) current.value = next.value;
  }
  if (current.localName === "select") {
    const selected = current.querySelector("option[selected]");
    if (selected && current.value !== selected.value) current.value = selected.value;
  }
}

function reconcile(parent, next) {
  const prior = Array.from(parent.childNodes);
  const keyed = new Map(prior.filter(key).map(node => [key(node), node]));
  const unkeyed = prior.filter(node => !key(node));
  const retained = new Set();
  const order = Array.from(next.childNodes, node => {
    const old = key(node) ? keyed.get(key(node)) : unkeyed.shift();
    if (!old || old.nodeName !== node.nodeName) return node;
    patch(old, node);
    retained.add(old);
    return old;
  });
  // Remove obsolete siblings first. This avoids moving a focused control or
  // audio player when the item immediately before it is dismissed.
  for (const node of prior) {
    if (retained.has(node)) continue;
    const players = node.localName === "audio" ? [node] : node.querySelectorAll?.("audio") || [];
    for (const player of players) {
      if (!player.paused) player.pause();
      player.removeAttribute("src");
      if (player.readyState) player.load();
    }
    node.remove();
  }
  for (let i = 0; i < order.length; i++) {
    const anchor = parent.childNodes[i];
    if (anchor !== order[i]) parent.insertBefore(order[i], anchor || null);
  }
}

export function updateView(parent, markup) {
  const template = document.createElement("template");
  template.innerHTML = markup;
  reconcile(parent, template.content);
}

const paths = {
  menu: 'M3 6h18M3 12h18M3 18h18',
  wave: 'M3 10v4m4-8v12m5-16v20m5-16v12m4-8v4',
  mic: 'M9 5a3 3 0 0 1 6 0v7a3 3 0 0 1-6 0zM5 11v1a7 7 0 0 0 14 0v-1M12 19v3M9 22h6',
  people: 'M10 12a4 4 0 1 0 0-8 4 4 0 0 0 0 8M2 21v-1a8 6 0 0 1 16 0v1M17 5a4 4 0 0 1 0 7m2 3q3 1 3 5',
  tick: 'M5 12l5 5L20 6',
  review: 'M4 3h16v15h-9l-5 4v-4H4zM8 10l3 3 5-6',
  test: 'M2 12h5l3-9 4 18 3-9h5',
  settings: 'M4 6h9m4 0h3M4 12h3m4 0h9M4 18h9m4 0h3M13 4h4v4h-4zM7 10h4v4H7zM13 16h4v4h-4z',
  sat: 'M6 4a2 2 0 0 1 2-2h8a2 2 0 0 1 2 2v16a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2zM12 18a3 3 0 1 0 0-6 3 3 0 0 0 0 6M11 6h2',
  file: 'M5 2h9l5 5v15H5zM14 2v6h5M9 15h1m2-2v5m3-4v2',
  next: 'M9 5l7 7-7 7',
  play: 'M6 4l13 8-13 8Z',
  stop: 'M5 5h14v14H5Z',
  refresh: 'M4 10a8 8 0 1 1 1 7M4 4v6h6',
  close: 'M5 5l14 14M19 5 5 19',
  back: 'M15 5l-7 7 7 7',
  undo: 'M9 4l-6 6 6 6M3 10h11a6 6 0 0 1 0 12',
};

export function icon(name) {
  return `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85"
    stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${paths[name]}"/></svg>`;
}
