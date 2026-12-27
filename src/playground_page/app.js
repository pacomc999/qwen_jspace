// The playground page. It keeps the edits, draws the map and asks the server (playground_ui.py)
// to do the work. Order of this file: state, server, map, cell box, edit cards, answers, start.

const $ = id => document.getElementById(id);

// ---- State ----

const page = {
  model: null, layers: [], pieces: [], job: null,
  maps: {},             // {normal: Map("layer,position" -> words), edited: ...}
  view: "normal",       // which map is shown
  found: null,          // {word, normal: {cell: rank}, edited: ...} after "Find a word"
  edits: [], active: null, nextId: 1,
  mode: "text", looked: null, history: [],
};

const KINDS = {
  swap: "Swap two words", remove: "Remove a word", add: "Put a word in", clear: "Empty the J-space",
};

// Where each edit works best, from our experiments (docs/report.md, section 6)
const DEFAULTS = {
  qwen4: { swap: [15, 36, 2], remove: [10, 38, 1], add: [16, 16, 0.4], clear: [15, 30, 10] },
  "4b": { swap: [10, 20, 1], remove: [5, 29, 1], add: [12, 12, 0.3], clear: [10, 22, 10] },
};

// Tried on Qwen 4. Each edit: [kind, words, settings that differ from the defaults]
const EXAMPLES = [
  { name: "Swap France for China", mode: "text", text: "The capital of France is", new: 6,
    edits: [["swap", ["France", "China"]]] },
  { name: "A hidden thought: find Paris", mode: "text", new: 12, find: "Paris",
    text: "The capital of the country where the Eiffel Tower stands is", edits: [] },
  { name: "Think of a sport, then swap it", mode: "chat", new: 4, opening: "Answer:",
    text: "Think of a sport. Answer in one word.", edits: [["swap", ["Tennis", "Soccer"]]] },
  { name: "Put the ocean into its morning", mode: "chat", new: 22,
    text: "Write one sentence about your morning.", edits: [["add", ["ocean"]]] },
  { name: "Empty the J-space", mode: "text", text: "The capital of France is", new: 12, edits: [["clear", []]] },
];

// ---- Talking to the server ----

async function ask(action, data = {}) {
  const reply = await fetch(`/api/${action}`, {
    method: "POST", headers: { "X-Playground": "1" }, body: JSON.stringify(data),
  });
  const answer = await reply.json();
  if (!reply.ok) throw new Error(answer.error || "The playground did not understand this.");
  return answer;
}

function say(text, problem = false) {
  $("status").textContent = text;
  $("status").classList.toggle("problem", problem);
}

function showBusy(busy) {
  $("bar").classList.toggle("busy", busy);
  $("stop").hidden = !busy || page.job?.kind === "load";
  for (const id of ["look", "model"]) $(id).disabled = busy;
  $("run").disabled = busy || !page.edits.some(e => e.on);
}

// Follow the running job until it ends. onUpdate gets every state on the way.
async function follow(onUpdate = () => {}) {
  for (;;) {
    const state = await ask("state");
    Object.assign(page, { model: state.model, layers: state.layers, pieces: state.pieces, job: state.job });
    const job = state.job;
    const running = job?.status === "running";
    showBusy(running);
    if (job) await onUpdate(job, state);
    if (!running) return job;
    say(job.stage + (job.progress === null ? "" : `, ${Math.round(100 * job.progress)}%`));
    await new Promise(resolve => setTimeout(resolve, 300));
  }
}

async function work(action, data, onUpdate) {
  try {
    await ask(action, data);
    const job = await follow(onUpdate);
    if (job.status === "error") say(job.error, true);
    else say(job.status === "stopped" ? "Stopped" : "Ready");
    return job.status === "done" ? job : null;
  } catch (problem) {
    showBusy(false);
    say(problem instanceof TypeError ? "The playground is not running. Start it again and reload this page." : problem.message, true);
    return null;
  }
}

// ---- The map ----

const show = piece => piece.replace(/\n/g, "↵").replace(/\t/g, "⇥").trim() || "␣";
const cellKey = (layer, position) => `${layer},${position}`;

// Chat tags are the hidden words around a question; the last word always stays visible
function visiblePositions() {
  const all = page.pieces.map((_, i) => i);
  if (page.looked?.mode !== "chat" || $("tags").checked) return all;
  const start = 3;                                     // <|im_start|> user newline
  const end = page.pieces.lastIndexOf("<|im_end|>");
  const thinkEnd = page.pieces.lastIndexOf("</think>");
  return all.filter(i => (i >= start && i < end) || i > thinkEnd + 1 || i === all.length - 1);
}

function rankHeat(rank) {
  return rank === 1 ? .75 : rank <= 10 ? .5 : rank <= 100 ? .28 : rank <= 1000 ? .1 : 0;
}

function drawMap() {
  // Drawing again empties the table for a moment, which would lose the place we scrolled to
  const { scrollTop, scrollLeft } = $("gridbox");
  buildMap();
  Object.assign($("gridbox"), { scrollTop, scrollLeft });
}

function buildMap() {
  const shown = page.maps[page.view === "changed" ? "edited" : page.view];
  $("empty").hidden = Boolean(shown);
  $("tagsbox").hidden = page.looked?.mode !== "chat";
  for (const button of $("view").children) {
    button.setAttribute("aria-pressed", button.dataset.view === page.view);
    if (button.dataset.view !== "normal") button.disabled = !page.maps.edited;
  }
  const grid = $("grid");
  grid.replaceChildren();
  drawHint();
  if (!shown) return;

  const positions = visiblePositions();
  const active = page.edits.find(e => e.id === page.active && e.on);
  if (active) grid.style.setProperty("--now", `var(--${active.kind})`);
  const touches = p => active && p > 0 && (active.positions === null || active.positions.includes(p));

  // Short texts leave room for more than the top word in each cell
  page.perCell = page.found ? 1 : Math.min(4, Math.max(1, Math.floor(($("gridbox").clientWidth - 90) / positions.length / 95)));
  grid.style.setProperty("--cell", `${page.perCell * 95 + 9}px`);

  // --- Top row: the words of the prompt ---
  const head = grid.createTHead().insertRow();
  head.append(Object.assign(document.createElement("th"), { className: "corner", textContent: "layer" }));
  for (const p of positions) {
    const th = document.createElement("th");
    th.textContent = show(page.pieces[p]);
    th.dataset.position = p;
    th.title = p === 0 ? "The first word is never edited: the lens cannot read it well"
      : "Click: the chosen edit acts on this word only (click more words to add them)";
    th.classList.toggle("first", p === 0);
    th.classList.toggle("picked", Boolean(touches(p)));
    head.append(th);
  }

  // --- One row per layer ---
  const body = grid.createTBody();
  for (const layer of page.layers) {
    const row = body.insertRow();
    const label = document.createElement("th");
    label.dataset.layer = layer;
    label.title = "Drag over the layers to choose where the edit acts";
    const inRange = active && layer >= active.first && layer <= active.last;
    label.classList.toggle("picked", Boolean(inRange));
    label.append(lanes(layer), String(layer));
    row.append(label);
    for (const p of positions) row.append(drawCell(shown, layer, p, inRange && touches(p)));
  }
}

// Coloured stripes beside the layer number: which edits act here
function lanes(layer) {
  const box = document.createElement("span");
  box.className = "lanes";
  for (const edit of page.edits.filter(e => e.on)) {
    const stripe = document.createElement("i");
    if (layer >= edit.first && layer <= edit.last) stripe.style.background = `var(--${edit.kind})`;
    box.append(stripe);
  }
  return box;
}

function drawCell(shown, layer, position, touched) {
  const td = document.createElement("td");
  const key = cellKey(layer, position);
  const words = shown.get(key);
  if (!words) { td.className = "none"; return td; }
  td.dataset.cell = key;
  td.textContent = show(words[0][1]);
  if (page.perCell > 1) td.append(make("small", { textContent: words.slice(1, page.perCell).map(w => `  ${show(w[1])}`).join("") }));
  td.title = words.slice(0, 5).map(w => show(w[1])).join("   ");
  td.classList.toggle("touched", Boolean(touched));

  // Colour: how far the top word stands out, or the place of the word we look for
  const ranks = page.found?.[page.view === "changed" ? "edited" : page.view];
  if (ranks) {
    const rank = ranks[key];
    td.textContent = rank <= 1000 ? rank : "";
    td.style.setProperty("--heat", rankHeat(rank));
  } else {
    td.style.setProperty("--heat", Math.min(Math.max((words[0][2] - 6) / 14, 0), 1) * .6);
  }
  if (page.view === "changed") td.classList.toggle("same", page.maps.normal.get(key)?.[0][0] === words[0][0]);
  return td;
}

function drawHint() {
  $("findclear").hidden = !page.found;
  if (!page.maps.normal) { $("maphint").textContent = ""; return; }
  $("maphint").textContent = page.found
    ? `Place of "${page.found.word}" among all 248,320 words: 1 is the top word. Empty cells: below place 1,000.`
    : page.view === "changed"
      ? "Bright cells have a new top word because of your edits. Pale ones stayed the same."
      : "The top words the lens reads in each cell. Stronger colour: the first one stands out more. The first layers are mostly noise.";
}

async function fetchMap(name) {
  const cells = await ask("map", { name });
  page.maps[name] = new Map(cells.map(c => [cellKey(c.layer, c.position), c.words]));
}

// ---- Choosing layers (drag) and words (click) for the active edit ----

let dragStart = null;

function activeEdit() {
  const edit = page.edits.find(e => e.id === page.active);
  if (!edit) say("Add an edit first, then choose its layers and words here.");
  return edit;
}

$("grid").addEventListener("pointerdown", event => {
  const label = event.target.closest("tbody th");
  if (!label || !activeEdit()) return;
  event.preventDefault();
  dragStart = Number(label.dataset.layer);
  setLayers(dragStart, dragStart);
});
document.addEventListener("pointermove", event => {
  if (dragStart === null) return;
  const row = document.elementFromPoint(event.clientX, event.clientY)?.closest?.("#grid tbody tr");
  if (row) setLayers(dragStart, Number(row.cells[0].dataset.layer));
});
document.addEventListener("pointerup", () => { dragStart = null; });

function setLayers(a, b) {
  const edit = page.edits.find(e => e.id === page.active);
  const [first, last] = [Math.min(a, b), Math.max(a, b)];
  if (!edit || (edit.first === first && edit.last === last)) return;
  Object.assign(edit, { first, last });
  drawEdits();
}

function togglePosition(position) {
  const edit = activeEdit();
  if (!edit || position === 0) return;
  const chosen = new Set(edit.positions ?? []);
  chosen.has(position) ? chosen.delete(position) : chosen.add(position);
  edit.positions = chosen.size ? [...chosen].sort((a, b) => a - b) : null;
  drawEdits();
}

$("grid").addEventListener("click", event => {
  const head = event.target.closest("thead th[data-position]");
  if (head) return togglePosition(Number(head.dataset.position));
  const cell = event.target.closest("td[data-cell]");
  if (cell) openCell(cell);
});

// ---- The box that opens on a cell ----

function make(tag, props = {}, ...children) {
  const element = Object.assign(document.createElement(tag), props);
  element.append(...children);
  return element;
}

function openCell(cell) {
  closeCell();
  cell.classList.add("open");
  const [layer, position] = cell.dataset.cell.split(",").map(Number);
  const words = page.maps[page.view === "changed" ? "edited" : page.view].get(cell.dataset.cell);
  const top = words[0][2];
  const button = (text, kind, word) => make("button", {
    textContent: text, onclick: () => { closeCell(); addEdit(kind, { token: word[0], text: word[1].trim() }); },
  });
  const list = make("ol");
  for (const word of words) {
    const name = make("span", { textContent: show(word[1]), title: `${word[2]} standard deviations above the average word` });
    name.style.setProperty("--share", `${Math.max(0, 100 * word[2] / top)}%`);
    const usable = word[1].trim() && !word[1].includes("\uFFFD");
    list.append(make("li", {}, name, ...(usable
      ? [button("Remove", "remove", word), button("Swap", "swap", word), button("Add", "add", word)] : [])));
  }
  $("popover").replaceChildren(
    make("p", {}, make("b", { textContent: `Layer ${layer}, at "${show(page.pieces[position])}"` })), list);

  // Beside the cell, but never outside the window
  $("popover").hidden = false;
  const at = cell.getBoundingClientRect(), box = $("popover").getBoundingClientRect();
  const left = at.right + 8 + box.width > innerWidth ? at.left - box.width - 8 : at.right + 8;
  $("popover").style.left = `${Math.max(8, left)}px`;
  $("popover").style.top = `${Math.max(8, Math.min(at.top, innerHeight - box.height - 8))}px`;
}

function closeCell() {
  $("popover").hidden = true;
  document.querySelector("#grid td.open")?.classList.remove("open");
}
document.addEventListener("pointerdown", event => {
  if (!event.target.closest("#popover") && !event.target.closest("td[data-cell]")) closeCell();
});
document.addEventListener("keydown", event => { if (event.key === "Escape") closeCell(); });
$("gridbox").addEventListener("scroll", closeCell);

// ---- Edit cards ----

// A word box: the text typed, and what the server says Qwen makes of it
const emptyWord = () => ({ text: "", token: null, tokens: [], problem: "" });

function addEdit(kind, word = null, settings = {}) {
  const [first, last, strength] = DEFAULTS[page.model ?? "qwen4"][kind];
  const edit = {
    id: page.nextId++, kind, on: true, first, last, strength, positions: null,
    writing: kind === "add" || kind === "remove",
    words: kind === "clear" ? [] : kind === "swap" ? [emptyWord(), emptyWord()] : [emptyWord()], ...settings,
  };
  page.edits.push(edit);
  page.active = edit.id;
  drawEdits();
  if (word) setWord(edit, 0, word.text, word.token);
  // The cursor goes to the first box that still needs a word
  const boxes = $("edits").lastElementChild.querySelectorAll("input[type=text]");
  boxes[word && kind === "swap" ? 1 : word ? -1 : 0]?.focus();
  return edit;
}

async function setWord(edit, index, text, token = null) {
  const word = edit.words[index] = { ...emptyWord(), text };
  if (text.trim()) {
    word.waiting = ask("word", token === null ? { text } : { text, token })
      .then(found => Object.assign(word, { token: found.token, tokens: found.tokens }))
      .catch(problem => { word.problem = problem.message; });
    await word.waiting;
  }
  drawEdits();
}

function drawEdits() {
  // Keep the cursor where it is while the cards are drawn again
  const focused = document.activeElement?.dataset?.field;
  $("edits").replaceChildren(...page.edits.map(drawCard));
  if (focused) document.querySelector(`[data-field="${focused}"]`)?.focus();
  $("run").disabled = page.job?.status === "running" || !page.edits.some(e => e.on);
  drawMap();
}

function drawCard(edit) {
  const card = make("div", { className: `card${edit.id === page.active ? " active" : ""}${edit.on ? "" : " off"}` });
  card.style.setProperty("--kind", `var(--${edit.kind})`);
  card.addEventListener("focusin", () => {
    if (page.active === edit.id) return;
    page.active = edit.id;
    for (const other of $("edits").children) other.classList.toggle("active", other === card);
    drawMap();
  });

  const wordBox = (index, placeholder) => {
    const box = make("input", { type: "text", value: edit.words[index].text, placeholder, spellcheck: false });
    box.dataset.field = `${edit.id}-word${index}`;
    box.setAttribute("aria-label", placeholder);
    box.onchange = () => setWord(edit, index, box.value);
    return box;
  };
  const number = (name, value, min, max, step, change) => {
    const box = make("input", { type: "number", value, min, max, step });
    box.dataset.field = `${edit.id}-${name}`;
    box.setAttribute("aria-label", name);
    box.onchange = () => {
      const typed = Number(box.value);
      change(box.value === "" || Number.isNaN(typed) ? value : Math.min(Math.max(typed, min), max));
      drawEdits();
    };
    return box;
  };
  const line = (...parts) => make("div", {}, ...parts);
  const lastLayer = page.layers.at(-1) ?? 39;

  // --- Title, on/off, delete ---
  const on = make("input", { type: "checkbox", checked: edit.on, title: "Use this edit" });
  on.setAttribute("aria-label", "Use this edit");
  on.onchange = () => { edit.on = on.checked; drawEdits(); };
  const away = make("button", { className: "quiet", textContent: "Delete" });
  away.onclick = () => {
    page.edits = page.edits.filter(e => e !== edit);
    page.active = page.edits.at(-1)?.id ?? null;
    drawEdits();
  };
  const top = line(on, make("b", { textContent: KINDS[edit.kind] }), away);
  top.className = "top";
  card.append(top);

  // --- The words, and how strong ---
  const strength = (label, min, max, step) => line(make("span", { textContent: label }),
    number("strength", edit.strength, min, max, step, v => { edit.strength = v; }));
  if (edit.kind === "swap") {
    card.append(line(wordBox(0, "this word"), "becomes", wordBox(1, "this one")));
    card.append(strength("Strength (1 = exact swap, 2 = double)", 0.1, 5, 0.5));
  } else if (edit.kind === "remove") {
    card.append(line(wordBox(0, "word to remove")));
    if (edit.words[0].tokens.length > 1) card.append(make("p", { className: "hint", textContent: `All ${edit.words[0].tokens.length} spellings of it (with capitals, without the space).` }));
  } else if (edit.kind === "add") {
    card.append(line(wordBox(0, "word to put in")));
    card.append(strength("Strength (0.2 light, 0.4 clear, 1 too much)", 0.02, 3, 0.1));
  } else {
    card.append(strength("Take out the top words of each cell:", 1, 12, 1));
    card.append(make("p", { className: "hint", textContent: "Whatever words the lens reads there, the answer included." }));
  }
  for (const word of edit.words) if (word.problem) card.append(make("p", { className: "problem", textContent: word.problem }));

  // --- Where ---
  card.append(line("Layers",
    number("first layer", edit.first, 0, lastLayer, 1, v => { edit.first = v; edit.last = Math.max(v, edit.last); }), "to",
    number("last layer", edit.last, 0, lastLayer, 1, v => { edit.last = v; edit.first = Math.min(v, edit.first); })));
  if (edit.positions) {
    const all = make("button", { className: "link", textContent: "Use all words" });
    all.onclick = () => { edit.positions = null; drawEdits(); };
    card.append(line(`Only at: ${edit.positions.map(p => show(page.pieces[p] ?? "?")).join(", ")}`, all));
  } else {
    card.append(make("p", { className: "hint", textContent: `On every word of the text${page.mode === "chat" ? ", the hidden chat tags too" : ""}. Click words above the map to choose.` }));
  }
  if (edit.kind !== "clear") {
    const writing = make("input", { type: "checkbox", checked: edit.writing });
    writing.onchange = () => { edit.writing = writing.checked; };
    card.append(make("label", {}, writing, " Keep doing it while Qwen writes"));
  }
  return card;
}

const describe = edit => ({
  swap: () => `${edit.words[0].text} becomes ${edit.words[1].text}`,
  remove: () => `without ${edit.words[0].text}`,
  add: () => `with ${edit.words[0].text}`,
  clear: () => `top ${edit.strength} words out`,
}[edit.kind]() + `, layers ${edit.first} to ${edit.last}`);

// ---- Running ----

async function runModel(withEdits) {
  closeCell();
  const text = $("text").value, opening = page.mode === "chat" ? $("opening").value : "";
  const looked = { text, opening, mode: page.mode, model: page.model };
  const newText = JSON.stringify(looked) !== JSON.stringify(page.looked);
  await Promise.all(page.edits.flatMap(e => e.words.map(w => w.waiting)));
  if (newText) {
    // Chosen words belong to the old text
    for (const edit of page.edits) if (!edit.fixed) edit.positions = null;
    page.maps = {}; page.found = null; page.view = "normal";
  }
  for (const edit of page.edits) edit.fixed = false;     // only just restored edits keep them once
  page.looked = looked;
  delete page.maps.edited;
  if (page.view !== "normal") page.view = "normal";
  if (page.found) page.found.edited = undefined;
  const edits = withEdits ? page.edits.filter(e => e.on) : [];
  drawEdits();

  const body = {
    text, opening, mode: page.mode, new: Number($("new").value) || 15, control: withEdits && $("control").checked,
    edits: edits.map(e => ({
      kind: e.kind, first: e.first, last: e.last, strength: e.strength, positions: e.positions, writing: e.writing,
      tokens: e.kind === "remove" ? e.words[0].tokens : e.words.filter(w => w.token !== null).map(w => w.token),
    })),
  };
  const job = await work("run", body, async job => {
    drawAnswers(job);
    for (const name of job.maps) if (!page.maps[name]) { await fetchMap(name); drawMap(); }
  });
  if (!job) return;
  if (page.maps.edited) { page.view = "edited"; drawMap(); }
  if (page.found) await findWord(page.found.word);
  if (edits.length) remember(edits, job.texts.edited);
}

$("look").onclick = () => runModel(false);
$("run").onclick = () => runModel(true);
$("stop").onclick = () => ask("stop");

// ---- Answers ----

function drawAnswers(job) {
  const names = { normal: "Normal", edited: "With your edits", random: "Meaningless edit, same size" };
  $("answers").replaceChildren(...Object.keys(names).filter(n => n in job.texts).map(name =>
    make("div", { className: `answer ${name}` }, make("small", { textContent: names[name] }),
      make("span", { textContent: job.texts[name].trim() || "..." }))));
  if (job.change !== null) $("answers").append(make("p", {
    className: "hint", textContent: job.change === 0 ? "The edits changed nothing inside."
      : `At its strongest layer the edit changed the numbers inside by ${(100 * job.change).toFixed(job.change < .1 ? 1 : 0)}% of their size.`,
  }));

  // --- Chances of the very next word ---
  $("chances").replaceChildren();
  if (!job.next_words.length) return;
  const runs = Object.keys(names).filter(n => n in job.next_words[0]);
  const table = make("table");
  table.append(make("tr", {}, ...["Next word", ...runs.map(n => ({ normal: "Normal", edited: "Edited", random: "Meaningless" })[n])]
    .map(t => make("th", { textContent: t }))));
  for (const word of job.next_words) {
    const cells = runs.map(n => {
      const td = make("td", { textContent: word[n] < .001 ? "0%" : `${(100 * word[n]).toFixed(1)}%` });
      td.style.setProperty("--share", `${100 * word[n]}%`);
      return td;
    });
    table.append(make("tr", {}, make("td", { textContent: show(word.word) }), ...cells));
  }
  $("chances").append(table);
}

// Earlier tries: click one to get its text and edits back
function remember(edits, answer) {
  const copy = structuredClone(edits.map(({ words, ...e }) => ({ ...e, words: words.map(({ waiting, ...w }) => w) })));
  page.history.unshift({ ...page.looked, edits: copy, answer });
  page.history.length = Math.min(page.history.length, 20);
  $("historybox").hidden = false;
  $("history").replaceChildren(...page.history.map(old => {
    const button = make("button", {}, old.answer.trim().slice(0, 90) || "(nothing)",
      make("small", { textContent: `${old.text.slice(0, 50)}: ${old.edits.map(describe).join("; ")}` }));
    button.onclick = () => {
      if (old.model !== page.model) return say("This try was made with the other model.", true);
      fillPrompt(old);
      page.edits = structuredClone(old.edits).map(e => ({ ...e, id: page.nextId++, fixed: true }));
      page.active = page.edits.at(-1)?.id ?? null;
      drawEdits();
    };
    return make("li", {}, button);
  }));
}

// ---- Find a word ----

async function findWord(text) {
  let found;
  try { found = await ask("word", { text }); } catch (problem) { return say(problem.message, true); }
  const job = await work("trace", { tokens: found.tokens });
  if (!job) return;
  page.found = { word: found.word };
  for (const [name, cells] of Object.entries(job.ranks))
    page.found[name] = Object.fromEntries(cells.map(([l, p, rank]) => [cellKey(l, p), rank]));
  drawMap();
}
$("find").onsubmit = event => {
  event.preventDefault();
  if (!page.maps.normal) return say("Press Look inside first.");
  if ($("findword").value.trim()) findWord($("findword").value);
};
$("findclear").onclick = () => { page.found = null; $("findword").value = ""; drawMap(); };

// ---- Prompt, examples, model ----

function setMode(mode) {
  page.mode = mode;
  for (const button of $("mode").children) button.setAttribute("aria-pressed", button.dataset.mode === mode);
  $("openingbox").hidden = mode !== "chat";
}

function fillPrompt({ text, mode, opening }) {
  $("text").value = text;
  $("opening").value = opening ?? "";
  setMode(mode);
}

$("mode").onclick = event => event.target.dataset.mode && setMode(event.target.dataset.mode);
$("view").onclick = event => {
  if (event.target.dataset.view) { page.view = event.target.dataset.view; closeCell(); drawMap(); }
};
$("tags").onchange = drawMap;
addEventListener("resize", drawMap);
$("text").onkeydown = event => {
  if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); if (!$("look").disabled) $("look").click(); }
};
document.querySelectorAll("[data-add]").forEach(button => { button.onclick = () => addEdit(button.dataset.add); });

$("example").onchange = async () => {
  const example = EXAMPLES[$("example").value];
  $("example").value = "";
  if (!example) return;
  fillPrompt(example);
  $("new").value = example.new;
  $("findword").value = example.find ?? "";
  page.edits = [];
  for (const [kind, words, settings] of example.edits) {
    const edit = addEdit(kind, null, settings);
    words.forEach((word, i) => setWord(edit, i, word));
  }
  drawEdits();
  $("look").focus();
};

$("model").onchange = async () => {
  page.maps = {}; page.found = null; page.edits = []; page.looked = null;
  $("answers").replaceChildren(); $("chances").replaceChildren();
  drawEdits();
  // The server starts afresh with the other model, so it is away for a moment
  try { await ask("load", { model: $("model").value }); } catch (problem) { return say(problem.message, true); }
  say("Changing the model");
  showBusy(true);
  $("stop").hidden = true;
  await waitForServer();
  await connect();
};

async function waitForServer() {
  for (let tries = 0; tries < 60; tries++) {
    await new Promise(resolve => setTimeout(resolve, 700));
    try { return await ask("state"); } catch { /* not back yet */ }
  }
}

// Fill in the models, wait until one is loaded, and show it
async function connect() {
  try {
    const state = await ask("state");
    $("model").replaceChildren(...state.models.map(m => make("option", { value: m.id, textContent: m.name, disabled: !m.here })));
    const job = await follow();
    if (job?.status === "error") return say(job.error, true);
    $("model").value = page.model;
    say("Ready");
    drawEdits();
  } catch (problem) { say(`The playground is not running (${problem.message}).`, true); }
}
EXAMPLES.forEach((e, i) => $("example").append(make("option", { value: i, textContent: e.name })));
connect();
