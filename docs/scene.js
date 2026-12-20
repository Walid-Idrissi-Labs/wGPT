// Draws the pipeline as an isometric figure in plain SVG, and handles hover and selection.
// World axes: x runs along the pipeline, y across the plate, z up.

const SVG_NS = "http://www.w3.org/2000/svg";
const fig = document.getElementById("fig");
const legend = document.getElementById("legend");
const toggle = document.getElementById("toggle");
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
const BUILT = typeof DATA === "undefined" ? {} : DATA;   // the page still works without data.js

for (const [id] of LINE) console.assert(PARTS.some((p) => p.id === id), "unknown part on the plate: " + id);

// ---- camera: world -> screen ------------------------------------------------

const AZIMUTH = 64, ELEVATION = 26;            // degrees: how far round to the side, how far above
const K = 40;                                  // drawing units per world unit
const rad = (deg) => deg * Math.PI / 180;
const sinA = Math.sin(rad(AZIMUTH)), cosA = Math.cos(rad(AZIMUTH));
const sinE = Math.sin(rad(ELEVATION)), cosE = Math.cos(rad(ELEVATION));
const sx = (x, y) => (x * sinA - y * cosA) * K;
const sy = (x, y, z) => ((x * cosA + y * sinA) * sinE - z * cosE) * K;
const pt = (x, y, z) => sx(x, y).toFixed(1) + "," + sy(x, y, z).toFixed(1);

// ---- layout -----------------------------------------------------------------

const DEPTH = 5;                               // how far a slice reaches across the plate
const BACK = 0.8, FRONT = BACK + DEPTH;        // where the slices start and end across the plate
const PLATE_DEPTH = FRONT + 2.8;               // room in front for the two paths that run back
const MARGIN = 1.6;                            // plate sticking out past each end
const GAP_CLOSED = 0.1, GAP_OPEN = 1.5;
const thickness = LINE.reduce((sum, [, t]) => sum + t, 0);
const lengthAt = (gap) => thickness + gap * (LINE.length - 1);
const LENGTH = lengthAt(GAP_OPEN);             // the plate is as long as the opened pipeline

// Where each slice starts and ends along the plate. open: 0 = pushed together, 1 = taken apart.
function positions(open) {
  const gap = GAP_CLOSED + (GAP_OPEN - GAP_CLOSED) * open;
  let x = (LENGTH - lengthAt(gap)) / 2;        // keep the machine centred on the plate
  return LINE.map(([, t]) => { const x0 = x; x += t + gap; return [x0, x0 + t]; });
}
const middle = (pos, id) => { const [a, b] = pos[LINE.findIndex(([p]) => p === id)]; return (a + b) / 2; };

// ---- drawing ----------------------------------------------------------------

function el(name, attrs, parent) {
  const node = document.createElementNS(SVG_NS, name);
  for (const key in attrs) node.setAttribute(key, attrs[key]);
  parent.appendChild(node);
  return node;
}
const setPoints = (polygon, points) => polygon.setAttribute("points", points.map((p) => pt(...p)).join(" "));

// A box shows three faces: top, front (the edge facing us) and side (the big downstream face).
const makeBox = (parent) => ["top", "front", "side"].map((face) => el("polygon", { class: face }, parent));
function setBox([top, front, side], x0, x1, y0, y1, z0, z1) {
  setPoints(top, [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]]);
  setPoints(front, [[x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1]]);
  setPoints(side, [[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]]);
}

// One clickable piece of a part.
const instance = (id, built = BUILT[id]) => el("g", { class: built ? "inst is-built" : "inst", "data-part": id }, fig);
const redraw = [];                             // each entry redraws one piece for the current positions

// The plate everything lies on.
setBox(makeBox(el("g", { class: "plate" }, fig)), -MARGIN, LENGTH + MARGIN, 0, PLATE_DEPTH, -0.35, 0);

// A flat path on the plate with arrowheads along it, from x = from(pos) to x = to(pos).
function track(id, [y0, y1], from, to, outline) {
  const g = instance(id);
  const path = el("polygon", { class: "flat" }, g);
  const heads = [1, 2, 3, 4].map(() => el("polygon", { class: "head" }, g));
  redraw.push((pos) => {
    const a = from(pos), b = to(pos), y = (y0 + y1) / 2;
    setPoints(path, outline(a, b).map(([px, py]) => [px, py, 0]));
    heads.forEach((head, i) => {
      const x = a + (b - a) * (i + 1) / 5, dir = Math.sign(b - a);
      setPoints(head, [[x + 0.3 * dir, y, 0], [x - 0.12 * dir, y - 0.16, 0], [x - 0.12 * dir, y + 0.16, 0]]);
    });
  });
}

// Two paths run back along the front of the plate.
// The near one carries the new token back to the text: the loop that writes.
const LOOP = [FRONT + 0.6, FRONT + 0.9];
track("next", LOOP, (pos) => middle(pos, "next"), (pos) => middle(pos, "text"), (a, b) => [
  [b - 0.15, FRONT], [b - 0.15, LOOP[1]], [a + 0.15, LOOP[1]], [a + 0.15, FRONT],
  [a - 0.15, FRONT], [a - 0.15, LOOP[0]], [b + 0.15, LOOP[0]], [b + 0.15, FRONT],
]);

// The far one carries the blame back during training: the loop that learns.
const RAIL = [FRONT + 1.6, FRONT + 1.9];
track("backprop", RAIL, (pos) => middle(pos, "probabilities") - 0.6, (pos) => middle(pos, "embedding") + 0.7,
  (a, b) => [[b, RAIL[0]], [a, RAIL[0]], [a, RAIL[1]], [b, RAIL[1]]]);

// The slices standing on the plate, back to front so nearer ones cover farther ones.
const placed = {};                             // how many slices of each part stand on the plate so far
LINE.forEach(([id, , height], i) => {
  placed[id] = (placed[id] || 0) + 1;
  // a part that appears several times can say that only its first sheets exist yet
  const g = instance(id, BUILT[id] && placed[id] <= (BUILT[id].sheets ?? Infinity));
  const bars = id === "probabilities" ? 7 : 1;                 // probabilities stand as a row of bars
  const y0 = id === "next" ? FRONT - 0.8 : BACK;               // the new token is a single tile
  const boxes = Array.from({ length: bars }, () => makeBox(g));
  redraw.push((pos) => {
    const [x0, x1] = pos[i], step = (FRONT - y0) / bars, inset = bars > 1 ? 0.1 : 0;
    boxes.forEach((box, b) => setBox(box, x0, x1, y0 + b * step + inset, y0 + (b + 1) * step - inset, 0, height));
  });
});

// A block standing on the far path, level with one of the slices.
function stand(id, level, half, height) {
  const box = makeBox(instance(id));
  redraw.push((pos) => {
    const x = middle(pos, level);
    setBox(box, x - half, x + half, FRONT + 1.35, FRONT + 2.15, 0, height);
  });
}
stand("optimizer", "embedding", 0.7, 1.0);
stand("loss", "probabilities", 0.6, 1.3);

const draw = (open) => redraw.forEach((piece) => piece(positions(open)));

// Fit the view to the plate and the tallest slice.
{
  const tallest = Math.max(...LINE.map(([, , h]) => h));
  const xs = [], ys = [];
  for (const x of [-MARGIN, LENGTH + MARGIN]) for (const y of [0, PLATE_DEPTH]) for (const z of [-0.35, tallest]) {
    xs.push(sx(x, y)); ys.push(sy(x, y, z));
  }
  const pad = 24, left = Math.min(...xs) - pad, top = Math.min(...ys) - pad;
  fig.setAttribute("viewBox", [left, top, Math.max(...xs) + pad - left, Math.max(...ys) + pad - top].map(Math.round).join(" "));
}

// ---- opening and closing ----------------------------------------------------

let open = 0, target = 0, frame = 0;
function tick() {
  open += (target - open) * 0.16;
  if (Math.abs(target - open) < 0.002) open = target;
  draw(open);
  frame = open === target ? 0 : requestAnimationFrame(tick);
}
function setOpen(want) {
  target = want ? 1 : 0;
  toggle.textContent = want ? "Close it up" : "Take it apart";
  if (still) { open = target; draw(open); } else if (!frame) frame = requestAnimationFrame(tick);
}
toggle.addEventListener("click", () => setOpen(target === 0));

// ---- hover, selection, panel ------------------------------------------------

const number = (part) => String(PARTS.indexOf(part) + 1).padStart(2, "0");
const find = (id) => PARTS.find((p) => p.id === id);
const pieces = () => [...fig.querySelectorAll(".inst"), ...legend.children];
let active = null;

function say(part) {                           // the one-line readout under the figure
  document.getElementById("readout").textContent = part ? number(part) + "  " + part.name + " · " + part.line : "";
}

function hover(id) {
  for (const node of pieces()) node.classList.toggle("is-hover", !!id && node.dataset.part === id);
  say(find(id) || active);
}

function select(id) {
  active = find(id) || null;
  fig.classList.toggle("has-active", !!active);
  for (const node of pieces()) node.classList.toggle("is-active", !!active && node.dataset.part === active.id);
  for (const button of legend.children) button.setAttribute("aria-pressed", button.dataset.part === active?.id);
  history.replaceState(null, "", "#" + (active ? active.id : ""));   // only the #part changes, so it works from file:// too

  const built = PARTS.filter((p) => BUILT[p.id]).length;
  document.getElementById("progress").textContent = built + " of " + PARTS.length + " parts built";
  document.getElementById("panel-kind").textContent = active ? number(active) + " · " + active.kind : "overview";
  document.getElementById("panel-name").textContent = active ? active.name : "The pipeline";
  document.getElementById("panel-about").textContent = active ? active.about
    : "Each block is one part of the model, in the order the text passes through it. Brighter blocks are built and show real numbers; the rest are outlines of what is coming. Pick any part to see what it does.";
  const data = active && BUILT[active.id];
  const status = document.getElementById("panel-status");
  status.textContent = !active ? "" : data ? "Built" : "Not built yet";
  status.classList.toggle("is-built", !!data);
  const code = document.getElementById("panel-code");
  code.hidden = !data;
  if (data) code.href = data.code;

  const facts = document.getElementById("panel-facts");
  facts.replaceChildren();
  for (const [label, value] of data?.facts || []) {
    const pair = document.createElement("div");   // keeps each label above its own value in the grid
    const dt = document.createElement("dt");
    const dd = document.createElement("dd");
    dt.textContent = label;
    dd.textContent = value;
    pair.append(dt, dd);
    facts.append(pair);
  }
  const view = document.getElementById("panel-view");
  view.replaceChildren();
  if (data && typeof VIEWS !== "undefined" && VIEWS[active.id]) VIEWS[active.id](data, view);

  say(active);
  if (active) setOpen(true);
}

for (const part of PARTS) {
  const button = document.createElement("button");
  button.type = "button";
  button.dataset.part = part.id;
  button.classList.toggle("is-built", !!BUILT[part.id]);
  const n = document.createElement("span");
  n.className = "n";
  n.textContent = number(part);
  button.append(n, part.name);
  button.addEventListener("click", () => select(part === active ? null : part.id));
  button.addEventListener("pointerenter", () => hover(part.id));
  button.addEventListener("pointerleave", () => hover(null));
  button.addEventListener("focus", () => hover(part.id));
  button.addEventListener("blur", () => hover(null));
  legend.appendChild(button);
}

fig.addEventListener("pointerover", (e) => hover(e.target.closest(".inst")?.dataset.part));
fig.addEventListener("pointerleave", () => hover(null));
fig.addEventListener("click", (e) => {
  const id = e.target.closest(".inst")?.dataset.part;
  select(id === active?.id ? null : id);
});

document.addEventListener("keydown", (e) => {
  if (e.target.closest?.("input, textarea, select")) return;   // in a form control the arrow keys belong to the control
  if (e.key === "Escape") return select(null);
  const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
  if (!step) return;
  e.preventDefault();
  const i = PARTS.indexOf(active), n = PARTS.length;
  select(PARTS[i < 0 ? (step > 0 ? 0 : n - 1) : (i + step + n) % n].id);
});

// ---- start ------------------------------------------------------------------

draw(0);
select(location.hash.slice(1));                // a link can point straight at a part
setOpen(true);
