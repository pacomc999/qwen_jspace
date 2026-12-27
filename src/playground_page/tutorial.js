// "Show me how to swap": a small guide that points at the next thing to click.
// It never clicks for you. Four times per second it looks at the page, finds the first step that
// is not done yet, and puts the bubble there. So closing a box or going back cannot confuse it.

let tutorialTimer = null;

// A cell where the lens reads " France", as near to the top of its list as possible
function franceCell() {
  let best = null;
  for (const [key, words] of page.maps.normal) {
    const [layer, position] = key.split(",").map(Number);
    const place = words.findIndex(w => w[1] === " France");
    if (position > 0 && layer >= 15 && layer <= 36 && place >= 0 && (!best || place < best.place)) best = { key, place };
  }
  return best && document.querySelector(`td[data-cell="${best.key}"]`);
}

// The step to do now: [step number, what to point at, what to say]
function tutorialStep() {
  const swap = page.edits.find(e => e.kind === "swap");
  const busy = page.job?.status === "running";
  if (!page.maps.normal) return busy
    ? [1, $("status"), "Qwen is reading. This takes about 20 seconds."]
    : [1, $("look"), "Press Look inside. Qwen reads the text and the lens reads every layer."];
  if (!swap && $("popover").hidden) return [2, franceCell(), "Here Qwen has France in mind. Click this cell."];
  if (!swap) {
    const row = [...document.querySelectorAll("#popover li")].find(li => li.firstChild.textContent === "France");
    return [3, row?.children[2], "These are all the words in this cell. Press Swap next to France."];
  }
  if (swap.words[1].token === null) return [4, document.querySelector(`[data-field="${swap.id}-word1"]`), "Type China here and press Enter."];
  if (!page.maps.edited) return busy
    ? [5, $("status"), "Qwen answers again, now with China in place of France. Wait until it is done."]
    : [5, $("run"), "Press Run with my edits. The purple stripes on the map show the layers where the swap acts."];
  return [6, $("answers"), "Compare the two answers: Paris has become Beijing. Now try other words, or press Only what changed above the map."];
}

function showStep() {
  const [number, target, text] = tutorialStep();
  document.querySelectorAll(".pointed").forEach(e => e !== target && e.classList.remove("pointed"));
  target?.classList.add("pointed");
  $("tutorialtext").textContent = `${number} of 6. ${text}`;
  $("tutorialclose").textContent = number === 6 ? "Done" : "Close the tutorial";
  const bubble = $("tutorial");
  if (bubble.dataset.step !== String(number)) {
    bubble.dataset.step = number;
    target?.scrollIntoView({ block: "center", inline: "nearest" });
  }

  // Under the target if there is room, otherwise above it, and always inside the window
  const at = (target ?? $("gridbox")).getBoundingClientRect(), box = bubble.getBoundingClientRect();
  const top = at.bottom + 12 + box.height < innerHeight ? at.bottom + 12 : at.top - box.height - 12;
  bubble.style.top = `${Math.max(8, top)}px`;
  bubble.style.left = `${Math.max(8, Math.min(at.left, innerWidth - box.width - 24))}px`;
}

function startTutorial() {
  if (page.job?.status === "running") return say("Qwen is still busy. Wait a moment, then start the tutorial.");
  fillPrompt({ text: "The capital of France is", mode: "text" });
  $("new").value = 6;
  $("control").checked = false;
  Object.assign(page, { edits: [], active: null, maps: {}, found: null, looked: null, view: "normal" });
  $("answers").replaceChildren();
  $("chances").replaceChildren();
  closeCell();
  drawEdits();
  $("tutorial").hidden = false;
  delete $("tutorial").dataset.step;
  clearInterval(tutorialTimer);
  tutorialTimer = setInterval(showStep, 250);
  showStep();
}

function stopTutorial() {
  clearInterval(tutorialTimer);
  $("tutorial").hidden = true;
  document.querySelectorAll(".pointed").forEach(e => e.classList.remove("pointed"));
}

$("howto").onclick = startTutorial;
$("tutorialclose").onclick = stopTutorial;
