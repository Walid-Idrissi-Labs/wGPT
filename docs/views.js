// What a built part shows in the panel besides its facts. VIEWS[id](data, box) fills box.

// ---- the model on show ----

// data.js brings the model after its training, before.js the same model before any. DATA always holds the one on show, so all that reads it
// follows. With ?before in its address the page opens on the untrained one.
const MODELS = typeof DATA === "undefined" || typeof BEFORE === "undefined" ? [] : [BEFORE, { ...DATA }];
if (MODELS.length && new URLSearchParams(location.search).has("before")) Object.assign(DATA, BEFORE);
const stepsBehind = ({ trained }) => trained.toLocaleString("en-US") + " steps";
const nameOf = (model) => (model.trained ? "after " + stepsBehind(model) : "before any training");
// what the overview says about the model on show, and how to get to the other one
const whichModel = () => (!MODELS.length ? [] : [DATA.trained
  ? " What you see is the model after " + stepsBehind(DATA) + " of training. Switch to \"" + nameOf(MODELS[0]) + "\" to see, in every part, the random numbers it started from."
  : " What you see is the model before any training, so its numbers mean nothing yet. Switch to \"" + nameOf(MODELS[1]) + "\" to see, in every part, what training made of them.",
  " The last part, the ", partLink("training"), ", shows the way from one to the other."]);
// for the parts that have nothing to learn from the stories: the switch changes nothing there
const untouched = () => (MODELS.length ? [note("Training does not change this part: it is the same in both models.")] : []);
// where the numbers of the embedding table come from, for the two views that show them
const comeFrom = () => (DATA.trained ? "These numbers were random at first. Training has changed them in " + stepsBehind(DATA) + "."
  : "These numbers are random: this model has had no training.");

const caption = (text) => {
  const p = document.createElement("p");
  p.className = "caption";
  p.textContent = text;
  return p;
};

// the small grey line under a picture: words, and maybe links
const note = (...pieces) => {
  const p = document.createElement("p");
  p.className = "key";
  p.append(...pieces);
  return p;
};

// a box with a class for the stylesheet, and what is in it
const block = (className, ...nodes) => {
  const div = document.createElement("div");
  div.className = className;
  div.append(...nodes);
  return div;
};

const SHOWN = { " ": "␣", "\n": "↵" };            // characters you cannot see, drawn as symbols
const NAMED = { " ": "space", "\n": "new line", '"': "quote mark" };

// The same text-to-ids rule as the Python tokenizer. Touches no DOM, so it can be tested alone.
const lookups = new WeakMap();                   // one character-to-id map per tokens array
function encode(text, tokens) {
  if (!lookups.has(tokens)) {
    const map = new Map();
    tokens.forEach((t, id) => { if (id >= 2 && [...t].length === 1 && !map.has(t)) map.set(t, id); });
    lookups.set(tokens, map);
  }
  const map = lookups.get(tokens);
  const ids = [];
  // the Python version also reads a NUL character as the end marker
  text.replaceAll("\0", tokens[0]).split(tokens[0]).forEach((piece, i) => {
    if (i > 0) ids.push(0);
    for (const ch of piece) ids.push(map.get(ch) ?? 1);
  });
  return ids;
}

// One tile: the token on top, its id underneath. Ids 0 and 1 are the end marker and the unknown token.
const tokenTile = (token, id) => {
  const tile = document.createElement("span");
  const top = document.createElement("b");
  const low = document.createElement("i");
  const name = id === 0 ? "end of story" : id === 1 ? "unknown character" : NAMED[token] || '"' + token + '"';
  top.textContent = id === 0 ? "END" : id === 1 ? "?" : SHOWN[token] || token;
  low.textContent = id;
  if (id === 0) tile.className = "is-end";
  if (id === 1) tile.className = "is-unknown";
  tile.setAttribute("role", "img");
  tile.title = name + " is token " + id;
  tile.setAttribute("aria-label", tile.title);
  tile.append(top, low);
  return tile;
};

const tileRow = () => {
  const row = document.createElement("div");
  row.className = "tiles tall";
  return row;
};

const svgNode = (tag, attrs = {}) => {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const k in attrs) el.setAttribute(k, attrs[k]);
  return el;
};

// gives a function that adds a shape, or some words, to a drawing
const drawOn = (svg) => (tag, attrs, words) => {
  const node = svgNode(tag, attrs);
  if (words !== undefined) node.textContent = words;
  svg.append(node);
  return node;
};

// diverging scale: red below zero, grey at zero, blue above
const NEG = [235, 98, 99], MID = [56, 56, 56], POS = [51, 140, 237];     // #eb6263, #383838, #338ced
const rgb = (c) => "rgb(" + c.join(", ") + ")";
const signed = (v, digits = 3) => {
  const n = Number(v.toFixed(digits));             // so a value that rounds to zero shows as 0.000, with no sign
  return (n < 0 ? "−" : n > 0 ? "+" : "") + Math.abs(n).toFixed(digits);
};

// maps a number to a colour: the diverging mix, full strength at +/- scale
const colourScale = (scale) => (v) => {
  const t = Math.max(-1, Math.min(1, v / scale));
  const end = t < 0 ? NEG : POS;
  return rgb(MID.map((m, i) => Math.round(m + (end[i] - m) * Math.abs(t))));
};

// how a token id is drawn on a label, and how it is named in a sentence
const glyph = (id) => {
  const t = DATA.tokenizer.tokens[id];
  return id === 0 ? "END" : id === 1 ? "?" : SHOWN[t] || t;
};
const tokenName = (id) => {
  const t = DATA.tokenizer.tokens[id];
  return id === 0 ? "END" : id === 1 ? "unknown" : NAMED[t] || '"' + t + '"';
};

// a table of numbers as a picture with one pixel per number, given as the address of that picture
const tablePicture = (rows, cols, colour, value) => {
  const canvas = document.createElement("canvas");
  canvas.width = cols;
  canvas.height = rows;
  const ctx = canvas.getContext("2d");
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      ctx.fillStyle = colour(value(r, c));
      ctx.fillRect(c, r, 1, 1);
    }
  }
  return canvas.toDataURL();
};

// a probability as text, and as a colour. The square root lets the small ones show: 1% is still a tenth of the full colour
const percent = (p) => (p > 0 && p < 0.00005 ? "<0.01%" : (p * 100).toFixed(2) + "%");
const chanceColour = (p) => colourScale(1)(Math.sqrt(p));

// The same steps as the Python softmax: the highest score moved to 0 and all divided by the temperature, e to that, divided by the total.
const softmax = (scores, temperature) => {
  const highest = Math.max(...scores);
  const moved = scores.map((s) => (s - highest) / temperature);
  const powers = moved.map(Math.exp);
  const total = powers.reduce((a, b) => a + b, 0);
  return { moved, powers, total, chances: powers.map((p) => p / total) };
};

// the line that says whether the page's own copy of a Python function gives the same answers
const verdict = (name, checks, agrees) => {
  const n = checks.length, wrong = checks.filter((check) => !agrees(check)).length;
  console.assert(!wrong, name + " differs from Python");
  const p = document.createElement("p");
  p.className = wrong ? "count is-bad" : "count";
  p.textContent = wrong ? "Differs from the Python " + name + " on " + wrong + " of " + n + " test cases."
    : "Matches the Python " + name + " on all " + n + " test cases.";
  return p;
};

// a grid of coloured cells as one SVG; value(r, c) is the number shown in each cell. Without a colour it draws none, and is only what lies over them
const heatGrid = (rows, cols, px, py, gutter, colour, value) => {
  const W = gutter + cols * px, H = rows * py;
  const svg = svgNode("svg", { class: "heat", viewBox: "0 0 " + W + " " + H, role: "img" });
  let paint = () => {};
  if (colour && rows * cols > 500) {
    // A big table is one picture, with the lines between the cells drawn over it.
    // One element for each of thousands of cells makes a part slow to open on a small machine.
    const image = svgNode("image", { x: gutter, width: cols * px, height: H, preserveAspectRatio: "none" });
    let lines = "";                              // none where the cells are so thin that the lines would cover them
    for (let c = 1; px > 2 && c <= cols; c++) lines += "M" + (gutter + c * px - 0.5) + " 0V" + H;
    for (let r = 1; py > 2 && r <= rows; r++) lines += "M" + gutter + " " + (r * py - 0.5) + "H" + W;
    svg.append(image, svgNode("path", { class: "gaps", d: lines }));
    paint = () => image.setAttribute("href", tablePicture(rows, cols, colour, value));
  } else if (colour) {
    const group = svgNode("g", { "shape-rendering": "crispEdges" });
    const rects = [];
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const rect = svgNode("rect", { x: gutter + c * px, y: r * py, width: px - 1, height: py - 1 });
        rects.push(rect);
        group.appendChild(rect);
      }
    }
    svg.appendChild(group);
    paint = () => rects.forEach((rect, i) => rect.setAttribute("fill", colour(value(Math.floor(i / cols), i % cols))));
  }
  // pointer position in viewBox units, then plain arithmetic
  const cellAt = (e) => {
    const box = svg.getBoundingClientRect();
    const x = (e.clientX - box.left) * W / box.width, y = (e.clientY - box.top) * H / box.height;
    const r = Math.floor(y / py), c = Math.floor((x - gutter) / px);
    return r >= 0 && r < rows && c >= 0 && c < cols ? [r, c] : null;
  };
  // an outline round a block of cells; call it with no arguments to hide it
  const frame = (className) => {
    const outline = svgNode("rect", { class: className, visibility: "hidden" });
    svg.appendChild(outline);
    return (r, c, nRows = 1, nCols = 1) => {
      if (r === undefined) return outline.setAttribute("visibility", "hidden");
      outline.setAttribute("x", gutter + c * px - 1);
      outline.setAttribute("y", r * py - 1);
      outline.setAttribute("width", nCols * px + 1);
      outline.setAttribute("height", nRows * py + 1);
      outline.setAttribute("visibility", "visible");
    };
  };
  paint();
  return { svg, paint, cellAt, frame };
};

// the colour bar under a heatmap, with its two ends and zero
const scaleLegend = (scale, digits = 2, colour = colourScale(scale)) => {
  const box = document.createElement("div");
  box.className = "scale";
  box.setAttribute("aria-hidden", "true");
  const bar = document.createElement("div");
  bar.style.background = "linear-gradient(90deg, " + [-1, -0.6, -0.3, -0.1, 0, 0.1, 0.3, 0.6, 1].map((t) => colour(t * scale) + " " + (50 + 50 * t) + "%").join(", ") + ")";
  const ends = document.createElement("div");
  for (const text of ["−" + scale.toFixed(digits), "0", "+" + scale.toFixed(digits)]) {
    const span = document.createElement("span");
    span.textContent = text;
    ends.appendChild(span);
  }
  box.append(bar, ends);
  return box;
};

// the line that names the number under the pointer. A value that is text already is shown as it is
const cellReadout = (idle = "Point at a cell to read its number.", digits = 3) => {
  const node = document.createElement("p");
  node.className = "cell-readout";
  node.setAttribute("aria-live", "off");
  const clear = () => { node.textContent = idle; };
  const show = (value, text, shown = digits) => {
    const b = document.createElement("b");
    b.textContent = typeof value === "string" ? value : signed(value, shown);
    node.replaceChildren(b, text);
  };
  clear();
  return { node, show, clear };
};

// words for those who want to know more, folded away
const moreAbout = (...notes) => {
  const node = document.createElement("details");
  node.className = "numbers";
  node.append(Object.assign(document.createElement("summary"), { textContent: "More about these pictures" }), ...notes);
  return node;
};
// the folded list of every number in a vector. Again, text stays as it is
const numberList = (noun = "numbers", digits = 3) => {
  const node = document.createElement("details");
  node.className = "numbers";
  const summary = document.createElement("summary");
  const list = document.createElement("ol");
  node.append(summary, list);
  const fill = (values, labels) => {
    summary.textContent = "Show the " + values.length + " " + noun;
    list.replaceChildren(...values.map((v, i) => {
      const li = document.createElement("li");
      li.textContent = (labels ? labels[i] + " " : "") + (typeof v === "string" ? v : signed(v, digits));
      return li;
    }));
  };
  return { node, fill };
};

// the drop-down that lists every token with its id, or only some tokens, by their names; onPick gets the chosen id
const tokenPicker = (onPick, some) => {
  const picker = document.createElement("select");
  picker.setAttribute("aria-label", "Token");
  for (const id of some ?? DATA.tokenizer.tokens.keys()) {
    const option = document.createElement("option"), t = DATA.tokenizer.tokens[id];
    option.value = id;
    option.textContent = (id === 0 ? "END" : id === 1 ? "unknown" : NAMED[t] || t) + (some ? "" : " · id " + id);
    picker.appendChild(option);
  }
  picker.addEventListener("change", () => onPick(Number(picker.value)));
  return picker;
};

// a row of buttons, one per token of the text; mark(t) shows which one is picked
const tokenRow = (ids, onPick) => {
  const T = ids.length;
  const node = document.createElement("div");
  node.className = "columns";
  node.style.gridTemplateColumns = "repeat(" + T + ", minmax(var(--token-min, 0px), 1fr))";   // the stylesheet can ask for a smallest width
  const buttons = ids.map((id, t) => {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = glyph(id);
    b.setAttribute("aria-label", tokenName(id) + ", token " + (t + 1) + " of " + T);
    b.addEventListener("click", () => onPick(t));
    return b;
  });
  node.append(...buttons);
  const mark = (t) => buttons.forEach((b, i) => {
    b.className = ids[i] === ids[t] ? (i === t ? "is-same is-picked" : "is-same") : "";
    b.setAttribute("aria-pressed", i === t);
  });
  return { node, mark };
};

// A row of buttons. Each is given as its words and what a click does.
const actionRow = (...pairs) => {
  const node = document.createElement("div");
  node.className = "actions";
  const buttons = pairs.map(([words, onClick]) => {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = words;
    b.addEventListener("click", onClick);
    node.append(b);
    return b;
  });
  return { node, buttons };
};

// A slider that moves in powers of ten, so that tiny values get as much room as large ones. onInput gets the value, rounded to two digits.
const powerSlider = (label, lowest, highest, value, sides, onInput, onChange) => {
  const slider = document.createElement("input"), ends = document.createElement("div");
  Object.assign(slider, { type: "range", min: lowest, max: highest, step: 0.01, value: Math.log10(value) });
  slider.setAttribute("aria-label", label);
  ends.className = "range-ends";
  for (const words of sides) ends.appendChild(document.createElement("span")).textContent = words;
  slider.addEventListener("input", () => onInput(Number((10 ** slider.value).toPrecision(2))));
  slider.addEventListener("change", onChange);
  return { slider, ends };
};

// Thin vertical bars on a common zero line, between lo and hi. draw() can also move hi. A dashed line can mark one value.
const barChart = (count, lo, hi, format, marked) => {
  const GUTTER = 44, PX = 6, TOP = 16, PLOT = 140;
  const W = GUTTER + count * PX, H = TOP + PLOT + 6;
  const y = (v) => TOP + (hi - v) / (hi - lo) * PLOT;
  const svg = svgNode("svg", { class: "bars", viewBox: "0 0 " + W + " " + H, role: "img" });
  const [highest] = (lo < 0 ? [hi, 0, lo] : [hi, 0]).map((v) => {
    const text = svgNode("text", { class: "tick", x: GUTTER - 6, y: y(v) });
    text.textContent = v === 0 ? "0" : format(v);
    const line = svgNode("line", { class: v === 0 ? "tick-line is-zero" : "tick-line", x1: GUTTER, x2: W, y1: y(v), y2: y(v) });
    svg.append(line, text);
    return text;
  });
  const bars = [];
  for (let i = 0; i < count; i++) {
    const bar = svgNode("rect", { class: "bar", x: GUTTER + i * PX + 1, width: PX - 2 });
    bars.push(bar);
    svg.appendChild(bar);
  }
  const outline = svgNode("rect", { class: "hover-cell", x: 0, y: TOP, width: PX, height: PLOT, visibility: "hidden" });
  const tag = svgNode("text", { class: "bar-label", visibility: "hidden" });
  const dashes = marked === undefined ? null : svgNode("line", { class: "tick-line is-mark", x1: GUTTER, x2: W });
  svg.append(...(dashes ? [dashes] : []), outline, tag);
  let shown = [];
  const draw = (values, top = hi, picked) => {     // picked: the one bar that matters, if there is one
    shown = values;
    hi = top;
    highest.textContent = format(hi);
    for (const end of dashes ? ["y1", "y2"] : []) dashes.setAttribute(end, y(marked));
    bars.forEach((bar, i) => {
      const v = values[i];
      bar.setAttribute("y", Math.min(y(0), y(v)));
      bar.setAttribute("height", Math.abs(y(0) - y(v)));
      bar.setAttribute("fill", rgb(v >= 0 ? POS : NEG));
      bar.classList.toggle("is-picked", i === picked);
    });
  };
  // the place of a bar and the frame round it are asked for as in heatGrid, see pointAt
  const cellAt = (e) => {
    const box = svg.getBoundingClientRect();
    const i = Math.floor(((e.clientX - box.left) * W / box.width - GUTTER) / PX);
    return i >= 0 && i < count ? [i] : null;
  };
  const frame = () => (i) => {
    if (i === undefined) return outline.setAttribute("visibility", "hidden");
    outline.setAttribute("x", GUTTER + i * PX);
    outline.setAttribute("visibility", "visible");
  };
  const label = (i, text) => {
    if (i === undefined) return tag.setAttribute("visibility", "hidden");
    // Over a bar that points down, it clears the others too. But where those stand tall it would seem to name one of them: then it goes beside the end of its own
    const top = shown[i] >= 0 ? shown[i] : Math.max(0, ...shown), beside = shown[i] < 0 && y(0) - y(top) > 8;
    tag.classList.toggle("is-beside", beside);
    tag.setAttribute("x", GUTTER + i * PX + (beside ? PX + 2 : PX / 2));
    tag.setAttribute("y", beside ? y(shown[i]) - 1 : y(top) - 4);
    tag.textContent = text;
    tag.setAttribute("visibility", "visible");
  };
  return { svg, draw, cellAt, frame, label };
};

// Lets a chart or a grid say what is under the pointer: read() gets the place of the bar or the cell. With pick, a click picks that place.
const pointAt = (picture, readout, read, pick) => {
  const outline = picture.frame("hover-cell");
  picture.svg.addEventListener("pointermove", (e) => {
    const at = picture.cellAt(e);
    if (!at) { outline(); return readout.clear(); }
    outline(...at);
    read(...at);
  });
  picture.svg.addEventListener("pointerleave", () => { outline(); readout.clear(); });
  if (!pick) return;
  picture.svg.addEventListener("click", (e) => {
    const at = picture.cellAt(e);
    if (!at) return;
    pick(...at);
    read(...at);
  });
};

// the bar chart for probabilities. Its top is a round number just above the highest bar, so tiny ones can be seen too
const chanceChart = (count, marked) => barChart(count, 0, 1, (v) => Math.round(v * 100) + "%", marked);
const roundTop = (highest) => [0.01, 0.02, 0.05, 0.1, 0.2, 0.5].find((top) => highest <= top) ?? 1;

// The probabilities side by side from 0 to 1, each as wide as its share, and a pointer where the random point fell.
const ruler = (count) => {
  const W = 566, TOP = 30, TALL = 26;
  const svg = svgNode("svg", { class: "ruler", viewBox: "0 0 " + W + " 74", role: "img" });
  const pieces = Array.from({ length: count }, () => svgNode("rect", { class: "piece", y: TOP, height: TALL }));
  const pointer = svgNode("g", { class: "pointer" }), drop = svgNode("g"), sign = svgNode("text", { y: 9 });
  drop.append(svgNode("path", { d: "M-5 18h10l-5 9z" }), sign);
  pointer.append(svgNode("path", { class: "needle", d: "M0 27V" + (TOP + TALL + 4) }), drop);
  svg.append(...pieces, pointer);
  for (const [x, text, anchor] of [[0, "0", "start"], [W / 2, "0.5", "middle"], [W, "1", "end"]]) {
    const tick = svgNode("text", { class: "tick", x, y: 68, "text-anchor": anchor });
    tick.textContent = text;
    svg.append(tick);
  }
  let shown = [];
  const draw = ({ chances, point, token }) => {
    shown = chances;
    let x = 0, odd = true;
    pieces.forEach((piece, i) => {
      if (chances[i] * W > 0.5) odd = !odd;        // a piece too thin to be seen does not count, or the two beside it would look like one
      piece.setAttribute("x", x * W);
      piece.setAttribute("width", chances[i] * W);
      piece.classList.toggle("is-odd", odd);
      piece.classList.toggle("is-picked", i === token);
      x += chances[i];
    });
    pointer.style.transform = "translateX(" + point * W + "px)";
    sign.textContent = glyph(token);
    sign.setAttribute("text-anchor", point < 0.02 ? "start" : point > 0.98 ? "end" : "middle");
  };
  const fall = () => drop.animate([{ transform: "translateY(-18px)", opacity: 0 }, { transform: "none", opacity: 1 }], { duration: 350, easing: "cubic-bezier(0.5, 0, 0.9, 0.6)" });
  const tokenAt = (e) => {
    const box = svg.getBoundingClientRect();
    return under(shown, (e.clientX - box.left) / box.width);
  };
  return { svg, draw, fall, tokenAt };
};

// the ids of the example this page follows through every part
const exampleIds = () => DATA.ids.sample.slice(0, DATA.text.example).map((pair) => pair[1]);

// which token of the example the visitor last picked, the same in every view. At first it is one that comes back later in the example
let chosen = typeof DATA === "undefined" ? 0 : Math.max(exampleIds().findIndex((id, t, ids) => ids.lastIndexOf(id) > t), 0);
let guest = null;                                // a token that is not in the example, while the visitor sends it through the MLP
const choose = (t) => {
  if (t === chosen && guest === null) return;
  chosen = t;
  guest = null;
  relight("probabilities", "mlp");               // their blocks show the likeliest tokens after the picked one, and the neurons it sets off
};
// the token whose neurons are on show, and how another one takes its place
const thinker = () => guest ?? exampleIds()[chosen];
const invite = (id) => {
  const t = exampleIds().indexOf(id);
  if (t >= 0) return choose(id === exampleIds()[chosen] ? chosen : t);
  if (id === guest) return;
  guest = id;
  relight("mlp");
};
// the largest number of a table, whatever its sign
const largest = (rows) => rows.reduce((most, row) => row.reduce((m, v) => Math.max(m, Math.abs(v)), most), 0);
// The two sheets of vectors that exist so far: the example as it comes from the embedding, and once the MLP has added to it. scale: the number that has the full colour
const sheet = (nth) => (nth ? { table: DATA.vectors.after, scale: reach() } : DATA.vectors);
let temperature = 1;                             // where the visitor left the slider of softmax. Everything after softmax follows it
const probabilities = () => DATA.logits.table.map((scores) => softmax(scores, temperature).chances);      // (T, V), like the scores

// ---- the model at work: it writes on from the example ----

// The seven tables of a model, by the names they have here. A copy, made once for each model: all its rows are of the kind of array that is fastest to add up.
const copyRows = (rows) => rows.map((row) => Float64Array.from(row));
const copyOf = ({ table, hidden, out, weight, bias }) => ({ table: copyRows(table), weight: copyRows(weight), bias: Float64Array.from(bias),
  ...(hidden && { hidden: { weight: copyRows(hidden.weight), bias: Float64Array.from(hidden.bias) }, out: { weight: copyRows(out.weight), bias: Float64Array.from(out.bias) } }) });
const madeFast = new Map();
const tablesOf = ({ trained, embedding, mlp, unembedding }) => {
  if (!madeFast.has(trained)) madeFast.set(trained, copyOf({ table: embedding.table, ...mlp, ...unembedding }));
  return madeFast.get(trained);
};
// those of the model on show, whichever that is
const MODEL = typeof DATA === "undefined" ? null : { get table() { return tablesOf(DATA).table; }, get hidden() { return tablesOf(DATA).hidden; }, get out() { return tablesOf(DATA).out; },
  get weight() { return tablesOf(DATA).weight; }, get bias() { return tablesOf(DATA).bias; } };

// Two loops that nearly all of the work goes through, so they are kept plain. Adds a row of numbers, times something, to a sum.
const addRow = (sum, times, row) => { for (let i = 0; i < row.length; i++) sum[i] += times * row[i]; };
// On the way back: the blame that a row of weights passes on, while the blame on those weights themselves, what came in times the blame, is noted.
const passBack = (row, blamed, came, noted) => {
  let sum = 0;
  for (let i = 0; i < row.length; i++) { sum += row[i] * blamed[i]; noted[i] += came * blamed[i]; }
  return sum;
};

// One token through the model, like GPT.forward in Python. x: its row of the table. got: what each neuron makes of it, the vector times the weights of the neuron, plus
// its bias. A neuron that gets more than 0 fires, and adds to the vector. after: the vector then. scores: one per token that could follow.
// Without an MLP, see folded(), the vector goes on as it is.
const pass = (id, { table, hidden, out, weight, bias }) => {
  const x = table[id], got = hidden && hidden.bias.slice(), after = x.slice(), scores = bias.slice();
  if (hidden) {
    for (let c = 0; c < x.length; c++) addRow(got, x[c], hidden.weight[c]);
    for (let j = 0; j < got.length; j++) if (got[j] > 0) addRow(after, got[j], out.weight[j]);
    addRow(after, 1, out.bias);
  }
  for (let c = 0; c < x.length; c++) addRow(scores, after[c], weight[c]);
  return { x, got, after, scores: Array.from(scores) };
};
const scoresAfter = (ids, data = DATA) => pass(ids.at(-1), tablesOf(data)).scores;
// the token under a point from 0 to 1, when the probabilities lie side by side on a ruler of that length
const under = (chances, point) => {
  let edge = 0;
  const j = chances.findIndex((p) => (edge += p) > point);
  return j < 0 ? chances.length - 1 : j;         // rounding can leave the last edge a hair below 1
};
let written = [];                                // the example and every token drawn after it
let last = null;                                 // the last draw: its probabilities, its random point, the token under it, the temperature
const BARS = 5;                                  // how many tokens stand as bars of glass in the drawing
// the bars when one token matters: that token and the likeliest others, in the order they have on the ruler
const barsFor = (chances, token) =>
  chances.map((_, id) => id).sort((a, b) => (b === token) - (a === token) || chances[b] - chances[a]).slice(0, BARS).sort((a, b) => a - b);
const drawToken = (point = Math.random()) => {
  const chances = softmax(scoresAfter(written), temperature).chances, token = under(chances, point);
  last = { chances, point, token, temperature, bars: barsFor(chances, token) };      // the bars are those the arm chooses from
  written.push(token);
};
const isOver = (draw = last) => draw.token === 0;   // END was drawn: the text is over, so the model stops, like GPT.generate
const startOver = (point) => { written = exampleIds(); drawToken(point); };
if (typeof DATA !== "undefined") startOver(DATA.next.checks[0][0][0]);           // the first point is Python's, so the page always opens the same

// ---- the loss: how surprised the model is by the token that really came ----

// The same steps as the Python loss: the highest score moved to 0, e to that, the total. The logarithm of the total minus the score of the right token.
const surpriseAt = (scores, right) => {
  const { moved, total } = softmax(scores, 1);
  return Math.log(total) - moved[right];
};
// What the loss looks at after one token of the example: the probabilities, always at temperature 1, and the token that really came.
const answer = (t = chosen) => {
  const scores = DATA.logits.table[t], token = DATA.loss.targets[t], chances = softmax(scores, 1).chances;
  return { chances, token, surprise: surpriseAt(scores, token), bars: barsFor(chances, token) };
};

// ---- backprop: the blame on every number, worked back from the loss ----

// The example through a model given as its tables: the loss, and for each different token its pass, the chances it leads to, and where in the example it stands.
// The model sees one token at a time, so a token that stands there five times goes through once.
const passExample = (model) => {
  const ids = DATA.logits.tokens, targets = DATA.loss.targets, tokens = new Map();
  let loss = 0;
  ids.forEach((id, t) => {
    if (!tokens.has(id)) { const passed = pass(id, model); tokens.set(id, { ...passed, ...softmax(passed.scores, 1), stands: [] }); }
    const { moved, total, stands } = tokens.get(id);
    stands.push(t);
    loss += (Math.log(total) - moved[targets[t]]) / ids.length;                               // its surprise at the token that really came
  });
  return { loss, tokens };
};

// The same steps as the backward methods in Python, for the whole example at once. What is found has the shape of the model: a blame for each of its numbers.
const blameOf = (model) => {
  const { table, hidden, out, weight, bias } = model, T = DATA.logits.tokens.length, C = weight.length;
  const like = (rows) => rows.map((row) => new Float64Array(row.length)), { loss, tokens } = passExample(model);
  const found = { loss, chances: [], scores: [], bias: new Float64Array(bias.length), weights: like(weight), rows: like(table) };
  if (hidden) for (const [name, { weight, bias }] of [["hidden", hidden], ["out", out]]) found[name] = { weight: like(weight), bias: new Float64Array(bias.length) };
  for (const [id, { x, got, after, chances, stands }] of tokens) {
    const blamed = new Float64Array(bias.length), onAfter = new Float64Array(C), onNeurons = got && new Float64Array(got.length), back = found.rows[id];
    for (const t of stands) {
      const right = DATA.loss.targets[t];
      found.chances[t] = chances;
      found.scores[t] = chances.map((p, j) => (p - (j === right ? 1 : 0)) / T);                // the loss: the probability, minus 1 for the token that came, shared over the positions
      found.scores[t].forEach((g, j) => { blamed[j] += g; });
    }
    addRow(found.bias, 1, blamed);                                                            // the unembedding: its biases, its weights, and what it passes back
    for (let c = 0; c < C; c++) onAfter[c] = passBack(weight[c], blamed, after[c], found.weights[c]);
    addRow(back, 1, onAfter);                                                                 // the add sent the vector two ways: straight on, and through the neurons
    if (!hidden) continue;
    addRow(found.out.bias, 1, onAfter);
    got.forEach((v, j) => { if (v > 0) onNeurons[j] = passBack(out.weight[j], onAfter, v, found.out.weight[j]); });      // a silent neuron did nothing, so it gets none
    addRow(found.hidden.bias, 1, onNeurons);
    for (let c = 0; c < C; c++) back[c] += passBack(hidden.weight[c], onNeurons, x[c], found.hidden.weight[c]);      // both ways end in the row of the token
  }
  return found;
};
// the blame on the model on show, with the strongest blame on a table as `scale`. Kept until the other model comes, see putOnShow
let worked = null;
const blame = () => worked ??= ((found) => ({ ...found, scale: Math.max(largest(found.weights), largest(found.rows)) }))(blameOf(MODEL));

// ---- the optimizer: a copy of the model that takes real steps on the example ----

const BLOWN = 1e6;                               // a loss this high will not come down again: the steps were too big
let stepSize = 1;                                // where the visitor left the slider of the optimizer
let compared = false;                            // and the switch under it: whether the model without its neurons is shown taking the same steps
let practice = null;                             // the copy, see learner(). Its twin is one of the model without its neurons
// One step, like SGD.step in Python: every number minus the step size times its blame.
const stepOn = (model, found, size) => {
  const move = (rows, blamed) => rows.forEach((row, r) => addRow(row, -size, blamed[r]));
  move([model.bias, ...model.weight, ...model.table], [found.bias, ...found.weights, ...found.rows]);
  if (model.hidden) for (const name of ["hidden", "out"]) move([model[name].bias, ...model[name].weight], [found[name].bias, ...found[name].weight]);
};
// The same model with its MLP folded away: what the neurons add to the vector of each token is written straight into the row of that token. So it gives the same
// scores, and has no neurons to learn with. Kept with the blame on it, like the blame on the model on show.
let foldedNow = null;
const folded = () => foldedNow ??= ((model) => ({ model, blame: blameOf(model) }))({ table: passes().map(({ after }) => after), weight: MODEL.weight, bias: MODEL.bias });
// A copy that learns: its tables, how many steps it has taken, its blame now, and the loss at the start and after each step.
const learner = (model, found) => ({ model: copyOf(model), taken: 0, now: found, path: [found.loss] });
const isBlown = ({ now }) => !(now.loss < BLOWN);
const startPractice = () => { practice = { ...learner(MODEL, blame()), twin: learner(folded().model, folded().blame) }; };
// One step for both, whether they are compared or not: so they always have the same steps behind them. One that has blown up stands still.
const practiceStep = () => {
  for (const one of [practice, practice.twin]) {
    if (isBlown(one)) continue;
    stepOn(one.model, one.now, stepSize);
    one.now = blameOf(one.model);
    one.taken++;
    one.path.push(one.now.loss);
  }
};
// The loss on the example after some steps of one size, from the model on show, or from the one with its MLP folded away. Kept too: for one model the answer is always the same.
// trying() works it out in slices, a step at each yield, for a view that does not want to wait for it.
const lossesAfter = new Map();
const trying = function* (size, steps, without = false) {
  const key = size + " " + steps + " " + without;
  if (!lossesAfter.has(key)) {
    const model = copyOf(without ? folded().model : MODEL);
    let found = without ? folded().blame : blame();
    for (let n = 1; n <= steps; n++) { stepOn(model, found, size); if (n < steps) { found = blameOf(model); yield; } }
    lossesAfter.set(key, passExample(model).loss);
  }
  return lossesAfter.get(key);
};
const lossAfter = (...asked) => {
  const work = trying(...asked);
  let slice;
  do slice = work.next(); while (!slice.done);
  return slice.value;
};

// ---- the neurons: which of them each token sets off, and where they lie ----

// Every token the model knows through the model on show, see pass(). Kept until the other model comes.
let passed = null;
const passes = () => passed ??= DATA.tokenizer.tokens.map((_, id) => pass(id, MODEL));
// What a neuron must get to be at full light: half of the most that any gets. Few come near that.
const fullLight = () => Math.max(...passes().map(({ got }) => Math.max(...got))) / 2;
// the tokens that are not rare in the stories. END closes every one of them
const oftenUsed = () => {
  const counts = new Map(DATA.text.alphabet);
  return DATA.tokenizer.tokens.flatMap((ch, id) => (id === 0 || counts.get(ch) > 1000 ? [id] : []));
};
// How alike the neurons are that two tokens set off: 1 for the same ones, equally strong, and about 0 for two that have nothing to do with each other.
const alike = (a, b) => {
  setOff ??= passes().map(({ got }) => evened(got.map((v) => Math.max(v, 0))));
  return setOff[a].reduce((sum, v, j) => sum + v * setOff[b][j], 0);
};
let setOff = null;                               // what each token sets off, made ready for this. Kept like passes()
// a row of numbers less their average, and then as long as 1: two such rows, multiplied and added up, say how well they go together
const evened = (row) => {
  const mean = row.reduce((sum, v) => sum + v, 0) / row.length, off = row.map((v) => v - mean), size = Math.hypot(...off) || 1;
  return off.map((v) => v / size);
};

// Which neuron lies where in the pictures: ACROSS in a row, and as many rows. The neurons of a layer have no order, so here those that fire for the same tokens lie side by side:
// then a token lights up patches, and alike tokens the same ones. The places are those of the trained model for both models, so on the switch every neuron stays where it is.
// Found by swapping. Two neurons trade places if both together come to lie among more of their likes, and now and then, ever less often, also if they do not, or it would get stuck.
// The luck is always the same, so the places are too. It is work for a small machine, so it is done in slices, one at each yield: see lightUp() in scene.js.
const ACROSS = 16;
let laid = null;
const laying = (function* () {
  const model = tablesOf(MODELS.at(-1) ?? DATA), N = ACROSS * ACROSS;
  const seen = oftenUsed().map((id) => pass(id, model).got.map((v) => Math.max(v, 0)));
  // the likeness of every two neurons: how well what they do goes together over those tokens
  const does = Array.from({ length: N }, (_, j) => evened(Float64Array.from(seen, (got) => got[j])));
  yield;
  const likes = does.map((a) => Float64Array.from(does, (b) => { let sum = 0; for (let t = 0; t < a.length; t++) sum += a[t] * b[t]; return sum; }));
  yield;
  const round = Array.from({ length: N }, (_, s) => {                           // the places round each place
    const r = Math.floor(s / ACROSS), c = s % ACROSS, list = [];
    for (let y = Math.max(0, r - 2); y <= Math.min(ACROSS - 1, r + 2); y++) {
      for (let x = Math.max(0, c - 2); x <= Math.min(ACROSS - 1, c + 2); x++) {
        if (y * ACROSS + x !== s && (y - r) ** 2 + (x - c) ** 2 <= 5) list.push(y * ACROSS + x);
      }
    }
    return list;
  });
  const lies = Array.from({ length: N }, (_, j) => j), SWAPS = 40000;
  const among = (j, s, but) => { let sum = 0; const mine = likes[j]; for (const other of round[s]) if (other !== but) sum += mine[lies[other]]; return sum; };
  let seed = 1;
  const luck = () => (seed = seed * 48271 % 2147483647) / 2147483647;
  for (let n = 0; n < SWAPS; n++) {
    const a = Math.floor(luck() * N), b = Math.floor(luck() * N), one = lies[a], two = lies[b];
    const gain = among(two, a, b) + among(one, b, a) - among(one, a, b) - among(two, b, a);
    if (gain > 0 || luck() < Math.exp(gain / (1.5 * (1 - n / SWAPS) ** 2))) { lies[a] = two; lies[b] = one; }
    if (n % 5000 === 4999) yield;
  }
  laid = lies;
})();
const places = () => { while (!laid && !laying.next().done); return laid; };

// ---- the training loop: the model at the moments of its training that were kept ----

// Which of these moments the visitor looks at. At first, and when the other model comes, it is that of the model on show.
const ownMoment = () => DATA.training.moments.findIndex(([steps]) => steps === DATA.trained);
let moment = typeof DATA === "undefined" ? 0 : ownMoment();
let replayed = false;                            // the run has been played, or the visitor has gone through it: it does not start by itself again
// The chances the trained model gives after a token, whichever model is on show. They never change, so they are kept.
const expected = new Map();
const chancesAfter = (id) => {
  if (!expected.has(id)) expected.set(id, softmax(scoresAfter([id], MODELS.at(-1)), 1).chances);
  return expected.get(id);
};
// How well each token of a text fits after the one before it: 1 for the token the trained model finds likeliest there, 0.5 for one half as likely.
const fitsOf = (ids) => ids.map((id, i) => {
  const chances = chancesAfter(i ? ids[i - 1] : exampleIds().at(-1));      // the text goes on from the example
  return chances[id] / Math.max(...chances);
});
// A table of what follows what comes as one character for each chance. Its place among these, from 0 to 1, is the square root of the chance.
const LEVELS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-_";
const rootsOf = (letters) => Array.from(letters, (ch) => LEVELS.indexOf(ch) / (LEVELS.length - 1));
// One of these chances in words. They were rounded on the way here: a percent can be one off, or two
const about = (root) => (root ** 2 < 0.005 ? "<1%" : "~" + Math.round(root ** 2 * 100) + "%");

// Puts one of the two models on show. Whatever was worked out from the numbers of the other one, and kept, must go here.
// What the visitor chose stays: the token, the temperature, the step size.
const putOnShow = (model) => {
  Object.assign(DATA, model);
  worked = practice = foldedNow = passed = setOff = null;
  moment = ownMoment();
  if (active?.id === "training") replayed = true;       // the switch is a way through the run too
  lossesAfter.clear();
  startOver(DATA.next.checks[0][0][0]);
};

// A line through some points in a box: up from 0 to top, and across as far as the points say. Dashed lines mark some heights.
// A line that climbs out of the box leaves through its top. One point has a ring round it and words beside it.
// A second line can lie behind it, with a dot in place of the ring, so that both are seen where they meet. Then, if there is one dashed line, a stem from it to
// each of the two points shows how far that one has jumped.
const lineChart = (top, marks) => {
  const W = 566, LEFT = 44, TOP = 16, WIDE = W - LEFT - 12, TALL = 132;
  const y = (v) => TOP + (1 - (v <= top ? v : top) / top) * TALL, at = (x, v) => (LEFT + x * WIDE).toFixed(1) + " " + y(v).toFixed(1);
  const svg = svgNode("svg", { class: "bars curve steps-curve", viewBox: "0 0 " + W + " " + (TOP + TALL + 24), role: "img", style: "cursor: auto" });     // nothing to point at here
  const add = drawOn(svg);
  const heights = [0, ...marks].map((v) => {
    add("line", { class: v ? "tick-line is-mark" : "tick-line is-zero", x1: LEFT, x2: LEFT + WIDE, y1: y(v), y2: y(v) });
    return add("text", { class: "tick", x: LEFT - 6, y: y(v) }, v ? v.toFixed(2) : "0");
  });
  const across = add("g", {});
  // the first of the two lies on top, so it is made last
  const pair = (shape, name, small, large) => [add(shape, { class: name + " is-twin", ...small }), add(shape, { class: name, ...large })].reverse();
  const lines = pair("path", "line"), jumps = pair("path", "jump"), rings = pair("circle", "ring", { r: 4 }, { r: 7 }), tags = pair("text", "bar-label");
  const trace = (points) => {
    let d = "", pen = false;                     // pen: the last point was inside the box, so the line is being drawn
    points.forEach(([x, v], i) => {
      const inside = v <= top, [x0, v0] = points[i - 1] || [];
      // between a point inside and a point outside, the line meets the top edge here
      const edge = i && inside !== pen && Number.isFinite(v + v0) ? at(x0 + (x - x0) * (top - v0) / (v - v0), top) : "";
      if (inside) d += (pen ? "L" : edge ? "M" + edge + "L" : "M") + at(x, v);
      else if (pen && edge) d += "L" + edge;
      pen = inside;
    });
    return d;
  };
  // The size of the letters, larger on a phone. To read it makes the browser work out all styles at once, so it is read again only when the chart has got another width: then it is drawn anew
  let em = 0, last = null;
  new ResizeObserver(() => { em = 0; if (last && svg.isConnected) draw(...last); }).observe(svg);
  // ticks: [how far across, from 0 to 1, the words under it]. drawn: one line or two, each with its points, [how far across, how high], the point with the ring, and the words there
  const draw = (ticks, ...drawn) => {
    last = [ticks, ...drawn];
    em ||= parseFloat(getComputedStyle(tags[0]).fontSize);
    marks.forEach((v, i) => heights[i + 1].setAttribute("y", Math.min(y(v), y(0) - em)));       // in large letters, a number close to the 0 stands a little higher than its line
    const spots = drawn.map(({ ring }) => at(...ring).split(" ").map(Number));
    across.replaceChildren(...ticks.map(([x, text]) => {
      const tick = svgNode("text", { class: "tick", x: LEFT + x * WIDE, y: y(0) + em + 3, style: "text-anchor: " + (x < 1 ? "middle" : "end") });     // the last one ends at the edge
      tick.textContent = text;
      return tick;
    }));
    let stand;                                   // for the words at each ring: beside what place they stand, how high, and whether on its left
    if (drawn.length === 1) {
      const [[cx, cy]] = spots, over = Math.max(cy - 0.9 * em, 0.9 * em);
      const crossed = marks.some((v) => Math.abs(y(v) - over + 0.3 * em) < 0.7 * em);       // over the ring the words would lie on a dashed line, as if they were its value
      stand = [[cx, crossed ? cy + 8 + 0.9 * em : over, cx > LEFT + (crossed ? 0.85 : 0.6) * WIDE]];  // on the side where there is room. Under the ring they stay right for longer: the line is on the left there
    } else {
      const wide = drawn.map(({ words }) => 12 + 0.61 * em * words.length);
      if (marks[1]) {
        // The words of two stand on the first dashed line, each after its ring, or before it where there is no room. Where they would lie on each other
        // one of them goes up: the one at the ring further on, out of the way of that ring
        const lefts = spots.map(([cx], n) => cx + wide[n] > W), up = Number(spots[1][0] > spots[0][0]);
        const [[from, to], [from2, to2]] = spots.map(([cx], n) => (lefts[n] ? [cx - wide[n], cx - 12] : [cx + 12, cx + wide[n]]));
        const crowded = from < to2 + 8 && from2 < to + 8;
        stand = lefts.map((left, n) => [spots[n][0], y(marks[0]) - (crowded && n === up ? 1.7 : 0.5) * em, left]);
      } else {
        // Where no second dashed line lies low in the box, nothing comes near its foot: they stand there in a row, under their rings, and stop at the ends of the axis
        const under = Math.min(Math.max(spots[0][0], LEFT + wide[0]), LEFT + WIDE - wide[1]);
        stand = [true, false].map((left) => [under, y(0) - 0.5 * em, left]);
      }
    }
    svg.classList.toggle("is-compared", drawn.length > 1);
    drawn.forEach(({ points, words }, n) => {
      const [cx, cy] = spots[n], [beside, base, left] = stand[n];
      const from = y(marks[0]), edge = n ? 0 : 7;      // it does not run into the ring
      jumps[n].setAttribute("d", marks[1] || Math.abs(cy - from) <= edge ? "" : "M" + cx + " " + from + "V" + (cy + Math.sign(from - cy) * edge));
      lines[n].setAttribute("d", trace(points));
      rings[n].setAttribute("cx", cx);
      rings[n].setAttribute("cy", cy);
      tags[n].setAttribute("x", beside + (left ? -12 : 12));
      tags[n].setAttribute("y", base);
      tags[n].style.textAnchor = left ? "end" : "start";
      tags[n].textContent = words;
    });
  };
  return { svg, draw };
};

// A number as light in dark glass: red below zero, blue above, and dark at zero, so that blame stands out where it lands. The square root lets small numbers show beside large ones.
// lightOf gives the colour, and how much light there is of it, from 0 to 1. From `scale` on it is full. inGlass mixes such light with the dark of the glass.
const lightOf = (v, scale) => [v < 0 ? NEG : POS, Math.sqrt(Math.min(1, Math.abs(v) / scale))];
const UNLIT = [24, 22, 40], inGlass = (colour, light) => rgb(UNLIT.map((dark, i) => Math.round(dark + (colour[i] - dark) * light)));
const litColour = (scale) => (v) => inGlass(...lightOf(v, scale));

// What the model wrote, a tile for each letter with as much light as it fits.
const letterTiles = (count) => {
  const node = block("wrote");
  node.setAttribute("role", "img");
  const tiles = Array.from({ length: count }, () => node.appendChild(document.createElement("span")));
  let before = performance.now();
  const show = (ids, fits) => {
    // a letter that changes turns over, one after another from left to right. Not when one text follows another in a rush, as under a slider
    const now = performance.now(), calm = !still && now - before > 250;
    before = now;
    tiles.forEach((tile, i) => {
      const sign = i < ids.length ? glyph(ids[i]) : "", other = tile.textContent !== sign;
      tile.textContent = sign;
      tile.className = ids[i] < 2 ? "is-special" : "";
      tile.style.setProperty("--fit", Math.sqrt(fits[i] ?? 0).toFixed(2));
      if (other && calm) tile.animate([{ transform: "rotateX(-85deg)", opacity: 0.3 }, { transform: "none", opacity: 1 }],
        { duration: 240, delay: i % 30 * 6, easing: "ease-out", fill: "backwards" });
    });
  };
  return { node, show };
};

// The time axis of the training run, the same for every picture of it: how wide the picture is, where the first moment stands, how far it is to the last.
const AXIS = { wide: 566, from: 44, over: 510 };
// Lines through the moments of the run, from `low` at the foot to `high`. A strand of light stands under the last line at each moment, any other line lies
// behind it, wide and faint. levels: [the words, the value] of a line across, dashed if it has words. to(i) puts the light on the line at a moment.
// With names, one for each, all the lines are alike: each has its own light, and its name beside it where it is halfway up.
const runChart = (tall, low, high, lines, levels, write, names) => {
  const TOP = 14, H = TOP + tall + 16, values = lines.at(-1), right = AXIS.from + AXIS.over;
  const x = (i) => AXIS.from + AXIS.over * i / (values.length - 1), y = (v) => TOP + (1 - (v - low) / (high - low)) * tall;
  const svg = svgNode("svg", { class: "bars curve", viewBox: "0 0 " + AXIS.wide + " " + H, role: "img" }), add = drawOn(svg), node = block("run-chart", svg);
  for (const [words, v] of levels) {
    add("line", { class: words ? "tick-line is-mark" : "tick-line", x1: AXIS.from, x2: right, y1: y(v), y2: y(v) });
    add("text", { class: "tick", x: AXIS.from - 6, y: y(v) }, write(v));
    if (!words) continue;
    const label = node.appendChild(document.createElement("span"));        // not in the picture, so that it stays readable on a small screen
    label.textContent = words;
    label.className = v === low ? "is-under" : "";                         // out of the way of the line, which ends there
    label.style.top = 100 * y(v) / H + "%";
  }
  if (!names) add("path", { class: "strands-up", d: values.map((v, i) => "M" + x(i) + " " + y(v).toFixed(1) + "V" + y(low)).join("") });
  lines.forEach((line) => add("path", { class: names || line === values ? "line" : "line is-behind", d: "M" + line.map((v, i) => x(i) + " " + y(v).toFixed(1)).join("L") }));
  names?.forEach((name, n) => {
    const half = (low + high) / 2, after = lines[n].findIndex((v) => v >= half), [v0, v1] = [lines[n][after - 1], lines[n][after]];
    const sign = node.appendChild(document.createElement("b")), [far, level] = after < 0 ? [values.length - 1, lines[n].at(-1)] : [after - (v1 - half) / (v1 - v0), half];
    sign.textContent = name;
    sign.className = after < 0 ? "is-over" : "";                           // a line that never gets there has its name over its end
    sign.style.left = 100 * x(far) / AXIS.wide + "%";
    sign.style.top = 100 * y(level) / H + "%";
  });
  const lights = (names ? lines : [values]).map((line) => [line, [["glow", 8], ["core", 3.5]].map(([name, r]) => add("circle", { class: name, r }))]);
  const to = (i) => lights.forEach(([line, light]) => light.forEach((dot) => { dot.setAttribute("cx", x(i)); dot.setAttribute("cy", y(line[i])); }));
  return { node, svg, to };
};

// What follows what, as light in dark glass: a row for the token that came last, a column for each that could follow. A ring is as large as the chance in
// the stories, the light in it as large as the chance the model gives. Large means the area, so the square roots, which is how they come, are the radii.
const lightTable = (ids, truth) => {
  const N = ids.length, CELL = 10, EDGE = 14, AIR = 4, MOST = 6.5, SIZE = N * CELL + 2 * AIR, FINE = 2;      // AIR: the glass round the lights. FINE: pixels for one unit
  const grid = heatGrid(N, N, CELL, CELL, EDGE), add = drawOn(grid.svg);
  const middle = (n) => (n + 0.5) * CELL, spots = truth.map((_, i) => [middle(i % N), middle(Math.floor(i / N))]);
  add("path", { class: "rings", d: truth.map((root, i) => {
    const [x, y] = spots[i], r = MOST * root;
    return root ** 2 < 0.02 ? "" : "M" + (EDGE + x - r) + " " + y + "a" + r + " " + r + " 0 1 0 " + 2 * r + " 0a" + r + " " + r + " 0 1 0 " + -2 * r + " 0";       // too small a ring is only a speck
  }).join("") });
  ids.forEach((id, i) => add("text", { x: EDGE + middle(i), y: -AIR - 6 }, glyph(id)));
  const letters = ids.map((id, i) => add("text", { x: EDGE - AIR - 6, y: middle(i) - (glyph(id) === SHOWN[" "] ? 3 : 0) }, glyph(id)));      // the sign for a space hangs low
  // Two pictures of the light: the new one comes on and then the old one goes out. So each moment is drawn once, however long that takes
  const pictures = [0, 1].map(() => Object.assign(document.createElement("canvas"), { width: FINE * SIZE, height: FINE * SIZE }));
  const show = (roots) => {
    const [fresh, old] = pictures.reverse(), ctx = fresh.getContext("2d");
    ctx.setTransform(FINE, 0, 0, FINE, FINE * AIR, FINE * AIR);
    ctx.clearRect(-AIR, -AIR, SIZE, SIZE);
    // The lights, and then the brighter middles of the larger ones. The many small ones are specks: as squares they look the same, and are drawn much faster
    for (const [part, colour, least] of [[1, rgb(POS), 0.03], [0.5, "#9fd0ff", 0.2]]) {
      ctx.fillStyle = colour;
      ctx.beginPath();
      roots.forEach((root, i) => {
        const [x, y] = spots[i], r = part * MOST * root;
        if (root < least) return;
        if (root < 0.2) return ctx.fillRect(x - 0.9 * r, y - 0.9 * r, 1.8 * r, 1.8 * r);
        ctx.moveTo(x + r, y);
        ctx.arc(x, y, r, 0, 2 * Math.PI);
      });
      ctx.fill();
    }
    fresh.className = "is-lit";
    old.className = "";
    // a letter on the left lights up as its row comes close to that of the stories. How far off it is: half of all the differences
    letters.forEach((letter, r) => {
      const off = truth.slice(r * N, (r + 1) * N).reduce((sum, root, c) => sum + Math.abs(root ** 2 - roots[r * N + c] ** 2), 0) / 2;
      letter.style.setProperty("--known", clamp((0.3 - off) / 0.2).toFixed(2));
    });
  };
  return { node: block("known-table", ...pictures, grid.svg), grid, show };
};
// One lamp: an empty socket, or with light, from 0 to 1, a disc with a bright middle. size: the room it has
const lampAt = (ctx, x, y, size, colour, light) => {
  const spot = (r, fill) => { ctx.fillStyle = fill; ctx.beginPath(); ctx.arc(x, y, r * size, 0, 2 * Math.PI); ctx.fill(); };
  spot(0.1, "rgba(184, 176, 255, 0.28)");
  if (light <= 0) return;
  spot(0.46 * (0.45 + 0.55 * light), see(rgb(colour), 0.08 + 0.85 * light));
  spot(0.24 * (0.45 + 0.55 * light), see(rgb(colour.map((v) => Math.round(v + (255 - v) * 0.7))), 0.85 * light));
};
// The neurons of the MLP as lamps in dark glass, each in its place, see places(). For neuron j, lamp(j) gives its colour and how much light it has, from 0 to 1.
// One without light is only an empty socket. grid is what lies over them, to point at one: neuronAt(r, c) says which.
const neuronMap = (lamp) => {
  const CELL = 20, SIZE = ACROSS * CELL, FINE = 2, grid = heatGrid(ACROSS, ACROSS, CELL, CELL, 0);
  const picture = Object.assign(document.createElement("canvas"), { width: FINE * SIZE, height: FINE * SIZE }), ctx = picture.getContext("2d");
  ctx.scale(FINE, FINE);
  places().forEach((j, s) => lampAt(ctx, (s % ACROSS + 0.5) * CELL, (Math.floor(s / ACROSS) + 0.5) * CELL, CELL, ...lamp(j)));
  return { node: block("neurons", picture, grid.svg), grid, neuronAt: (r, c) => places()[r * ACROSS + c] };
};
// How far the colours of the vectors after the MLP reach: as far as those before it, or to twice the usual size of a number. A few are far larger, and would leave the others without colour
const reach = () => {
  const all = DATA.vectors.after.flat();
  return Math.max(DATA.vectors.scale, 2 * Math.sqrt(all.reduce((sum, v) => sum + v * v, 0) / all.length));
};
// The MLP as a neural network between the two sheets of vectors, from left to right: the column of one token, pulled out of the sheet that comes in; the wall of neurons, each in its place; what the MLP adds;
// and the sum, which goes back into the sheet that goes out. The vector itself goes round the wall, to where it is added, as in GPT.forward. The strands come to the wall from behind and leave it at its front:
// so it is seen at an angle. It is drawn for the width there is, so it must be on the page before the first show().
const network = (ids, onToken, onNeuron) => {
  const C = DATA.vectors.table[0].length, colour = litColour(reach()), FINE = devicePixelRatio > 1 ? 2 : 1, STRANDS = 240;
  const tables = [0, 1].map((nth) => sheet(nth).table), sheets = tables.map((table) => heatGrid(C, ids.length, 8, 8, 0, colour, (r, t) => table[t][r]));
  let shown = [[], [], [], []];                    // the numbers of the four strips: the vector, what is added, the vector again, the sum
  const strips = shown.map((_, n) => heatGrid(C, 1, 8, 8, 0, colour, (r) => shown[n][r] ?? 0));
  const frames = sheets.map((grid, n) => {
    const over = grid.frame("hover-cell");
    grid.svg.addEventListener("pointermove", (e) => { const at = grid.cellAt(e); if (at) over(0, at[1], C, 1); else over(); });
    grid.svg.addEventListener("pointerleave", () => over());
    grid.svg.addEventListener("click", (e) => { const at = grid.cellAt(e); if (at) onToken(at[1]); });
    grid.svg.setAttribute("aria-label", "The vectors of the example " + (n ? "after the MLP" : "before the MLP") + ": one column per token, " + C + " numbers in each. Red is negative, dark is zero, blue is positive.");
    return grid.frame("picked");
  });
  for (const { svg } of [...sheets, ...strips]) svg.setAttribute("preserveAspectRatio", "none");
  strips.forEach(({ svg }) => svg.setAttribute("aria-hidden", "true"));

  const svg = svgNode("svg", { role: "img" }), add = drawOn(svg), ways = ["way", "way is-core"].map((name) => add("path", { class: name }));
  const wall = add("path", { class: "wall" }), pulled = add("path", { class: "pulled" });
  const lamp = add("g", { class: "lamp" });         // the lamp of the neuron up close
  for (const [name, r] of [["ring", 0.72], ["disc", 0.5], ["middle", 0.27]]) lamp.append(svgNode("circle", { class: name, r }));
  const names = ["is-start", "is-end", "", "is-start"].map((side) => add("text", { class: side })), signs = ["+", "="].map((sign) => add("text", {}, sign)), count = add("text", {});
  const canvas = () => document.createElement("canvas"), lights = [0, 1].map(() => block("mlp-light", block("", canvas(), canvas()))), rays = canvas(), front = block("mlp-front"), area = block("mlp-wall");
  const node = block("mlp-stage", ...sheets.map(({ svg }) => svg), block("mlp-lights", ...lights, front), rays, ...strips.map(({ svg }) => svg), svg, area);

  const split = matchMedia("(min-width: 1240px)");          // there the drawing has the whole panel, and its words stand in its corners, see the stylesheet
  const most = fullLight(), glow = (j) => Math.sqrt(clamp(now.thought.got[j] / most));       // how bright neuron j is, from 0 to 1
  let g = null, now = null, up = -1;               // the measures of the drawing; the token on its way, see show(); the neuron up close
  const lampSpot = (s) => { const c = (s % ACROSS + 0.5) / ACROSS, r = (Math.floor(s / ACROSS) + 0.5) / ACROSS; return [g.left + c * g.wide, g.top + g.rise * (1 - c) + r * g.high]; };
  const rowY = (n) => g.y + (n + 0.45) * g.tall / C;
  const start = (canvas, fine = 1, x = 0, y = 0) => {      // x, y: where the canvas lies in the drawing
    const ctx = canvas.getContext("2d");
    ctx.setTransform(fine, 0, 0, fine, -x * fine, -y * fine);
    ctx.clearRect(0, 0, g.W, g.H);
    return ctx;
  };
  const onWall = (ctx, draw) => { ctx.save(); ctx.transform(g.wide / ACROSS, -g.rise / ACROSS, 0, g.high / ACROSS, g.left, g.top + g.rise); draw(); ctx.restore(); };       // the wall as a square of ACROSS by ACROSS
  // the strands between a neuron and the numbers on one side of it: all of them, or only the few strongest
  const strandsOf = (ctx, s, list, x, few, much) => {
    const [cx, cy] = lampSpot(s), most = largest([list]), left = list.slice();
    ctx.globalCompositeOperation = "lighter";
    ctx.lineWidth = 1;
    for (let k = 0; most && k < few; k++) {
      let n = k;
      if (few < list.length) { n = left.reduce((best, v, i) => (Math.abs(v) > Math.abs(left[best]) ? i : best), 0); left[n] = 0; }
      ctx.strokeStyle = see(rgb(list[n] < 0 ? NEG : POS), much(Math.abs(list[n]) / most));
      line(ctx, [x, rowY(n)], [cx, cy]);
    }
    ctx.globalCompositeOperation = "source-over";
  };
  // what each number of the vector does to neuron j, and what neuron j does to each number that goes out
  const { hidden, out } = MODEL, into = (j) => now.thought.x.map((v, c) => v * hidden.weight[c][j]), outOf = (j) => out.weight[j].map((w) => w * Math.max(now.thought.got[j], 0));

  // The whole network at work: the strands that come in, the glass of the wall over them, the strands that go out, and the lamps. The strands are nearly all of the work, and look soft anyway. So they are drawn
  // no finer than the page is wide, and only the strongest few of each neuron. The lamps have a finer canvas, just over the wall. And it is done in slices, one for each frame: the light has a way to go
  // before it gets to them. atOnce: without waiting
  let slice = 0;
  const draw = (atOnce) => {
    cancelAnimationFrame(slice);
    if (!laid && !atOnce) return slice = requestAnimationFrame(() => { laying.next(); draw(); });
    const lit = places().map((j, s) => [j, s, glow(j)]).filter(([, , light]) => light > 0), few = Math.max(1, Math.min(4, Math.round(STRANDS / lit.length)));
    const [strands, lamps] = lights[0].firstChild.children, ctx = start(strands), fine = start(lamps, FINE, g.left, g.top);
    const half = (listOf, x, from) => () => lit.forEach(([j, s, light], n) => n % 2 === from && strandsOf(ctx, s, listOf(j), x, few, (share) => (0.1 + 0.4 * light) * share));       // every second neuron
    const steps = [half(into, g.x[0] + g.strip, 0), half(into, g.x[0] + g.strip, 1), () => {
      ctx.fillStyle = "rgba(13, 12, 30, 0.62)";
      onWall(ctx, () => ctx.fillRect(0, 0, ACROSS, ACROSS));
    }, half(outOf, g.x[1], 0), half(outOf, g.x[1], 1), () => onWall(fine, () => places().forEach((j, s) => lampAt(fine, s % ACROSS + 0.5, Math.floor(s / ACROSS) + 0.5, 1, POS, glow(j))))];
    const step = () => { steps.shift()(); if (steps.length) slice = requestAnimationFrame(step); };
    if (atOnce) steps.forEach((one) => one()); else slice = requestAnimationFrame(step);
  };
  // One neuron up close: its strands from all the numbers, and if it fires its strands to all of them. The others step back
  const near = (j) => {
    const s = (up = j) < 0 ? -1 : places().indexOf(j);
    node.classList.toggle("is-near", s >= 0);
    if (s < 0) return;
    const ctx = start(rays), [x, y] = lampSpot(s), light = glow(j);
    for (const [list, side] of [[into(j), g.x[0] + g.strip], [outOf(j), g.x[1]]]) strandsOf(ctx, s, list, side, C, (share) => 0.1 + 0.8 * share);
    lamp.setAttribute("transform", "translate(" + x + " " + y + ") scale(" + 1.2 * g.wide / ACROSS + " " + g.high / ACROSS + ")");
    lamp.style.setProperty("--light", light && 0.35 + 0.65 * light);
  };

  // measures the drawing for the width there is, and puts everything in its place
  const fit = () => {
    const W = node.clientWidth, big = clamp((W - 350) / 670), mix = (small, large) => small + (large - small) * big;
    if (!W || W === g?.W) return false;
    const whole = mix(216, 316), wide = mix(112, 206), rise = 0.17 * whole, sheetWide = mix(28, 176), tall = mix(128, 192);      // the wall, and the sheets
    const strip = mix(6, 10), step = strip + mix(9, 24), gap = mix(6, 24), top = split.matches ? 2 : 24, y = top + (whole - tall) / 2;
    const x0 = sheetWide + gap, x3 = W - x0 - strip, x1 = x3 - 2 * step, left = Math.round((x0 + strip + x1 - wide) / 2), foot = top + whole + 8;
    g = { W, H: foot + 5, sheet: sheetWide, top, rise, high: whole - rise, wide, left, y, tall, strip, x: [x0, x1, x1 + step, x3] };
    const put = (node, x, y, wide, tall) => Object.assign(node.style, { left: x + "px", top: y + "px", width: wide + "px", height: tall + "px" });
    node.style.height = g.H + "px";
    node.parentNode.style.setProperty("--sheet", sheetWide + "px");
    node.parentNode.style.setProperty("--top", y + "px");
    node.parentNode.style.setProperty("--foot", y + tall + "px");
    sheets.forEach(({ svg }, n) => put(svg, n ? W - sheetWide : 0, y, sheetWide, tall));
    strips.forEach(({ svg }, n) => put(svg, g.x[n], y, strip, tall));
    svg.setAttribute("viewBox", "0 0 " + W + " " + g.H);
    const a = x0 + strip / 2, b = g.x[2] + strip / 2;
    for (const way of ways) way.setAttribute("d", "M" + a + " " + (y + tall + 4) + "V" + (foot - 7) + "a7 7 0 0 0 7 7H" + (b - 7) + "a7 7 0 0 0 7 -7V" + (y + tall + 4));
    wall.setAttribute("d", "M" + left + " " + (top + rise) + "L" + (left + wide) + " " + top + "V" + (top + g.high) + "L" + left + " " + (top + whole) + "Z");
    const set = (text, x, y) => { text.setAttribute("x", x); text.setAttribute("y", y); };
    names.forEach((name, n) => set(name, g.x[n] + strip * [0, 1, 0.5, 0][n], y - 11));      // the two words lean away from the token between them
    signs.forEach((sign, n) => set(sign, g.x[n + 2] - (step - strip) / 2, y + tall / 2));
    if (split.matches) set(count, left - 6, y - 25); else set(count, 0, top + 10);
    count.setAttribute("class", split.matches ? "is-end" : "is-start");
    put(area, left, top + rise, wide, g.high);
    area.style.transform = "skewY(" + -Math.atan(rise / wide) + "rad)";
    for (const [strands, lamps] of [[rays], ...lights.map((light) => light.firstChild.children)]) {
      Object.assign(strands, { width: W, height: Math.ceil(g.H) });
      if (lamps) { put(lamps, left, top, Math.ceil(wide), Math.ceil(whole)); Object.assign(lamps, { width: Math.ceil(wide) * FINE, height: Math.ceil(whole) * FINE }); }
    }
    place();
    near(up);
    return true;
  };
  new ResizeObserver(() => fit() && draw(true)).observe(node);             // the window has another width now
  // the column of the token in both sheets, and the lines along which it is pulled out
  const place = () => {
    const { t, letter } = now, one = g.sheet / ids.length;
    frames.forEach((frame) => (t < 0 ? frame() : frame(0, t, C, 1)));
    pulled.setAttribute("d", t < 0 ? "" : [g.y - 1, g.y + g.tall + 1].map((y) => "M" + (t + 1) * one + " " + y + "H" + g.x[0] + "M" + (g.x[3] + g.strip) + " " + y + "H" + (g.W - (ids.length - t) * one)).join(""));
    [letter, "added", letter, "new"].forEach((words, n) => { names[n].textContent = words; });
    names[2].setAttribute("dy", letter.startsWith('"') && g.x[3] - g.x[1] > 40 ? 0 : -14);       // on a small screen, and for a name like END, it stands over the words on its two sides
  };

  // The light runs from left to right: the picture of the new token comes in behind a front of light, and that of the old one goes. Both stay where they are, only the window over each of them moves
  let motions = [];
  const run = (delay) => {
    const how = { duration: 900, delay, easing: "ease-in-out", fill: "both" }, [fresh, old] = lights;
    const slide = (node, ...ways) => node.animate(ways.map((x) => ({ transform: "translateX(" + x + ")", visibility: "visible" })), how);
    motions.forEach((motion) => motion.cancel());
    motions = [slide(fresh, "-100%", "0"), slide(fresh.firstChild, "100%", "0"), slide(old, "0", "100%"), slide(old.firstChild, "0", "-100%"), front.animate(
      [{ transform: "translateX(-70%)", opacity: 0 }, { opacity: 1, offset: 0.15 }, { opacity: 1, offset: 0.85 }, { transform: "translateX(calc(" + g.W + "px - 70%))", opacity: 0 }], how)];
  };
  // thought: what pass() says about the token. name and letter: how it is called and drawn. t: where it stands in the example, or -1
  const show = (token, delay) => {
    now = token;
    const { x, after, got } = now.thought, fires = got.filter((v) => v > 0).length;
    shown = [x, after.map((v, c) => v - x[c]), x, after];
    strips.forEach((strip) => strip.paint());
    count.textContent = fires + " of " + got.length + " neurons fire";
    svg.setAttribute("aria-label", "The MLP as a neural network, from left to right: the " + C + " numbers of " + now.name + ", the " + got.length + " neurons, of which " + fires + " fire, the " + C + " numbers the MLP adds, and the new vector.");
    lights.reverse();
    lights[0].className = "mlp-light is-lit";
    lights[1].className = "mlp-light";
    if (g) place(); else fit();
    draw(still);
    if (!still) run(delay);
  };
  // which neuron is under the pointer
  const neuronAt = (e) => {
    const box = node.getBoundingClientRect(), spot = (v) => Math.max(0, Math.min(ACROSS - 1, Math.floor(v * ACROSS)));
    const c = (e.clientX - box.left - g.left) / g.wide, r = (e.clientY - box.top - g.top - g.rise * (1 - c)) / g.high;
    return places()[spot(r) * ACROSS + spot(c)];
  };
  area.addEventListener("pointermove", (e) => onNeuron(neuronAt(e)));
  area.addEventListener("pointerleave", () => onNeuron(-1));
  area.addEventListener("click", (e) => onNeuron(neuronAt(e), true));
  return { node, show, near };
};
// The run in three acts: [the name, the first moment, what happens]. Until the model beats one that only knows how common each token is, it may not have looked
// at the last token at all. The last act begins when almost nothing is left to gain: 2 in 100 of all that there was.
const actsOf = (losses, noIdea, common, floor) => {
  const [often, next] = DATA.text.alphabet.map(([ch]) => NAMED[ch] || '"' + ch + '"');
  return [
    ["first: which tokens are common", 0, "It is finding out which tokens are common, such as " + often + " and " + next + ": their columns light up. Every row is still about the same, whatever token came last."],
    ["then: what follows what", losses.findIndex((loss) => loss < common), "Now the last token counts: the rows begin to differ, and the light moves into the rings. The rows at the top, those of the common tokens, come first."],
    ["last: the rare cases", losses.findIndex((loss) => loss - floor < 0.02 * (noIdea - floor)), "The loss hardly falls any more, but the model still learns. The rows at the bottom come last: those tokens are rare."],
  ].filter(([, from]) => from >= 0);
};

// How a probability becomes a surprise: minus its logarithm, as a curve. A dot for each token of the example, and a ring round the picked one.
const surpriseCurve = (count, noIdea) => {
  const W = 566, LEFT = 44, TOP = 16, WIDE = W - LEFT - 12, TALL = 132, MOST = 7;      // a surprise above MOST is drawn at the top
  const x = (p) => LEFT + p * WIDE, y = (s) => TOP + (1 - Math.min(s, MOST) / MOST) * TALL;
  const svg = svgNode("svg", { class: "bars curve", viewBox: "0 0 " + W + " " + (TOP + TALL + 24), role: "img" });
  const add = drawOn(svg);
  add("line", { class: "tick-line is-zero", x1: LEFT, x2: x(1), y1: y(0), y2: y(0) });
  add("line", { class: "tick-line is-mark", x1: LEFT, x2: x(1), y1: y(noIdea), y2: y(noIdea) });
  for (const s of [0, noIdea]) add("text", { class: "tick", x: LEFT - 6, y: y(s) }, s ? s.toFixed(2) : "0");
  for (const p of [0, 0.25, 0.5, 0.75, 1]) add("text", { class: "tick", x: x(p), y: y(0) + 14, style: "text-anchor: middle" }, p * 100 + "%");
  let d = "";
  for (let s = MOST; s > -0.01; s -= 0.05) d += (d ? "L" : "M") + x(Math.exp(-s)).toFixed(1) + " " + y(s).toFixed(1);
  add("path", { class: "line", d });
  const dots = Array.from({ length: count }, () => add("circle", { class: "dot", r: 3 }));
  const ring = add("circle", { class: "ring", r: 7 }), tag = add("text", { class: "bar-label" });
  const spot = add("circle", { class: "spot", r: 3, visibility: "hidden" });
  const put = (node, p) => { node.setAttribute("cx", x(p)); node.setAttribute("cy", y(-Math.log(p))); };
  const draw = (chances, picked) => {
    dots.forEach((dot, i) => put(dot, chances[i]));
    put(ring, chances[picked]);
    const far = chances[picked] > 0.6;             // the words stand on the side where there is room
    const level = y(-Math.log(chances[picked])), over = Math.max(level - 10, 10);
    tag.setAttribute("x", x(chances[picked]) + (far ? -12 : 12));
    tag.setAttribute("y", Math.abs(y(noIdea) - over + 3) < 8 ? level + 4 : over);     // not on the dashed line
    tag.style.textAnchor = far ? "end" : "start";
    tag.textContent = percent(chances[picked]) + " gives " + (-Math.log(chances[picked])).toFixed(2);
  };
  // the probability under the pointer, with a spot on the curve there. Without an event the spot goes
  const at = (e) => {
    spot.setAttribute("visibility", e ? "visible" : "hidden");
    if (!e) return null;
    const box = svg.getBoundingClientRect();
    const p = Math.max(Math.exp(-MOST), Math.min(1, ((e.clientX - box.left) * W / box.width - LEFT) / WIDE));
    put(spot, p);
    return p;
  };
  return { svg, draw, at, MOST };
};

// a heat map of a whole data part: one column per token of the example, too small to read
const chipGrid = (table, rowHeight, prefix, unit, colour) => {
  const T = table.length, C = table[0].length;
  const grid = heatGrid(C, T, 12, rowHeight, 0, colour, (r, c) => table[c][r]);
  grid.svg.classList.add("chip");
  grid.svg.setAttribute("aria-label", prefix + T + " columns of " + C + " " + unit + ".");
  return grid.svg;
};

// small pictures of the whole example at each stage of the pipeline
const CHIP = {
  text() {
    const p = document.createElement("p");
    p.className = "chip-text";
    p.textContent = DATA.text.start.slice(0, DATA.text.example);
    return p;
  },
  ids() {
    const row = tileRow();
    row.classList.add("is-small");
    row.append(...exampleIds().map((id) => tokenTile(DATA.tokenizer.tokens[id], id)));
    return row;
  },
  vectors: (nth) => chipGrid(sheet(nth).table, 2, "The vectors of the example" + (nth ? " after the MLP: " : ": "), "numbers", colourScale(sheet(nth).scale)),
  logits: () => chipGrid(DATA.logits.table, 1.5, "The scores for the example: ", "scores", colourScale(DATA.logits.scale)),
  probabilities: () => chipGrid(probabilities(), 1.5, "The probabilities for the example: ", "probabilities", chanceColour),
};

// some words as a button that does something
const actionLink = (words, onClick) => {
  const b = document.createElement("button");
  b.type = "button";
  b.className = "flow-link";
  b.textContent = words;
  b.addEventListener("click", onClick);
  return b;
};
// a part's name as a button that shows that part
const partLink = (id) => actionLink(PARTS.find((p) => p.id === id).name, () => select(id));

// a caption with nodes after its text
const heading = (text, ...nodes) => {
  const p = caption(text);
  p.append(...nodes);
  return p;
};

// the names of some parts as links, with something between them
const partLinks = (ids, between = ", ") => ids.flatMap((id, i) => [i ? between : "", partLink(id)]);

// a link to one of the two sheets of vectors
const sheetLink = (nth) => actionLink("vectors", () => { onSheet = nth; select("vectors"); });

// where a part sits in the flow: what comes in and what goes out, or who makes and who reads it
const flow = (part, box) => {
  if (part.id === "mlp") return;                   // its drawing shows what comes in and what goes out, see network()
  if (part.takes && part.gives) {
    const arrow = document.createElement("div");
    arrow.className = "flow-arrow";
    arrow.setAttribute("aria-hidden", "true");
    const after = part.id === "unembedding";       // the embedding writes the vectors before the MLP, the unembedding reads those after it
    const link = (id) => (id === "vectors" ? sheetLink(after ? 1 : 0) : partLink(id));
    box.append(heading("Comes in: ", link(part.takes), after ? ", after the MLP" : ""), CHIP[part.takes](after), arrow,
      heading("Goes out: ", link(part.gives)), DATA[part.gives] ? CHIP[part.gives]() : note("Not built yet."));
  } else if (part.id === "next") {
    box.append(heading("Drawn from: ", partLink("probabilities")), heading("Goes back to: ", partLink("text")));
  } else if (part.id === "loss") {
    box.append(heading("Reads: ", partLink("probabilities")), heading("Read by: ", partLink("backprop"), DATA.backprop ? "" : " (not built yet)"));
  } else if (part.id === "backprop") {
    box.append(heading("Starts from: ", partLink("loss")), heading("Finds the blame in: ", ...partLinks(part.learns)),
      heading("Read by: ", partLink("optimizer"), DATA.optimizer ? "" : " (not built yet)"));
  } else if (part.id === "optimizer") {
    box.append(heading("Reads: ", partLink("backprop")), heading("Moves the numbers of: ", ...partLinks(part.learns)),
      heading("Repeated by: ", partLink("training")));
  } else if (part.id === "training") {
    // what one step goes through, on a ring where a light goes round and round
    box.append(caption("One step, and then the next"), block("cycle", heading("", ...partLinks([part.takes, ...part.repeats], " → "))));
  } else if (part.kind === "data") {
    const [maker, ...adders] = PARTS.filter((p) => p.gives === part.id);
    if (maker) box.append(heading("Made by: ", partLink(maker.id)), ...adders.map((op) => heading("Added to by: ", partLink(op.id))));
    else if (part.id === "text") box.append(caption("Comes from"), note("Short stories written in simple English, from the TinyStories dataset."));
    const readers = PARTS.filter((p) => p.takes === part.id);
    if (readers.length === 0) return;
    const nodes = [];
    readers.forEach((op, i) => {
      if (i > 0) nodes.push(", ");
      nodes.push(partLink(op.id));
      if (!DATA[op.id]) nodes.push(" (not built yet)");
    });
    box.append(heading("Read by: ", ...nodes));
  }
};

// What the scores and the probabilities have in common: for each token of the example one number per token that could follow.
// top(values) says how high the chart reaches for the picked token.
const barsPerToken = (table, box, { chart, top, one, many, write, about, notes }) => {
  const ids = DATA.logits.tokens, T = ids.length;
  const row = tokenRow(ids, (t) => { choose(t); update(); });
  const readout = cellReadout("Point at a bar to read its " + one + ".");
  pointAt(chart, readout, (j) => readout.show(write(table[chosen][j]), " is the " + one + " of " + tokenName(j) + " after " + tokenName(ids[chosen])));

  const five = document.createElement("ol");       // the five best tokens
  five.className = "top5";
  const line = note("");                           // says what the picked token leads to
  const numbers = numberList(many);

  const update = () => {
    const values = table[chosen], name = tokenName(ids[chosen]);
    const order = values.map((_, j) => j).sort((a, b) => values[b] - values[a]).slice(0, 5);
    const best = order[0];
    row.mark(chosen);
    chart.draw(values, top(values));
    chart.label(best, glyph(best));
    chart.svg.setAttribute("aria-label", "The " + many + " after " + name + ", one bar per token that could follow. The highest is " + tokenName(best) + ".");
    five.replaceChildren(...order.map((j) => {
      const li = document.createElement("li");
      const b = document.createElement("b");
      const meter = document.createElement("span");
      const value = document.createElement("i");
      b.textContent = glyph(j);
      meter.className = "meter";
      meter.style.width = Math.max(0, values[j] / values[best] * 100) + "%";
      value.textContent = write(values[j]);
      li.append(b, meter, value);
      return li;
    }));
    line.textContent = "After " + name + " (token " + (chosen + 1) + " of " + T + "), the highest " + one + " goes to " + tokenName(best) + ": " + write(values[best]) + "." +
      (ids.indexOf(ids[chosen]) !== ids.lastIndexOf(ids[chosen]) ? " Every " + name + " in the text gets these same " + many + ": the model looks at one token at a time." : "");
    numbers.fill(values.map(write), values.map((_, j) => glyph(j)));
    readout.clear();
  };

  box.append(caption("The start of the training text. Pick the token that goes in."), row.node,
    caption(about), chart.svg, readout.node, caption("The five highest"), five, ...notes.map((words) => note(words)), line, numbers.node);
  update();
};

let onSheet = 0;                                 // which of the two sheets of vectors the visitor looks at

const VIEWS = {
  text(data, box) {
    const story = document.createElement("pre");
    story.className = "story";
    const mark = document.createElement("mark");
    mark.textContent = data.start.slice(0, data.example);
    story.append(mark, data.start.slice(data.example));
    box.append(caption("The start of the training text"), story,
      note("The highlighted start, " + data.example + " characters, is the example this page follows through every part."));

    const counts = data.alphabet;
    const most = counts[0][1];
    const tiles = document.createElement("div");
    tiles.className = "tiles";
    for (const [ch, count] of counts) {
      const tile = document.createElement("span");
      const name = NAMED[ch] || '"' + ch + '"';
      const label = name + " appears " + (count === 1 ? "1 time" : count.toLocaleString("en-US") + " times");
      tile.textContent = SHOWN[ch] || ch;
      tile.setAttribute("role", "img");            // so the label is read out
      tile.title = label;
      tile.setAttribute("aria-label", label);
      // log scale: the rare characters would vanish on a linear one
      const alpha = 0.08 + 0.52 * Math.log(count) / Math.log(most);
      tile.style.background = "rgba(143, 124, 255, " + alpha.toFixed(3) + ")";
      tiles.appendChild(tile);
    }
    box.append(caption("The " + counts.length + " characters in the text, most common first."), tiles,
      note("Brighter means more common (log scale)."), ...untouched());
  },
  tokenizer(data, box) {
    const tokens = data.tokens;
    const field = document.createElement("textarea");
    field.rows = 2;
    field.spellcheck = false;
    field.setAttribute("aria-label", "Text to turn into tokens");
    field.value = "A tiny robot ate a crêpe.";
    const row = tileRow();
    const count = document.createElement("p");
    count.className = "count";
    const show = () => {
      const ids = encode(field.value, tokens);
      // the marker and the NUL shortcut both give id 0; the unknown token is shown as "?"
      row.replaceChildren(...ids.map((id) => tokenTile(tokens[id], id)));
      count.textContent = ids.length + (ids.length === 1 ? " token" : " tokens");
    };
    field.addEventListener("input", show);
    show();
    box.append(caption("Try it: type something"), field, row, count);

    box.append(...untouched(), verdict("tokenizer", data.checks, ([text, want]) => String(encode(text, tokens)) === String(want)));
  },

  ids(data, box) {
    const n = DATA.text.example;
    const row = tileRow();
    data.sample.forEach(([token, id], i) => {
      const tile = tokenTile(token, id);
      if (i < n) tile.classList.add("is-example");
      row.appendChild(tile);
    });
    box.append(caption("The start of the training text, as the model sees it."), row,
      note("The first " + n + " are the example."));

    const tokens = DATA.tokenizer.tokens;             // the vocabulary: each token's position is its id
    const vocab = tileRow();
    tokens.forEach((t, id) => vocab.appendChild(tokenTile(t, id)));
    box.append(caption("The " + tokens.length + " tokens and their ids."), vocab,
      note("The unseen text is other stories, kept apart: the model never trains on them."), ...untouched());
  },

  embedding(data, box) {
    const table = data.table;
    const ids = exampleIds();
    const rows = table.length, cols = table[0].length;
    const GUTTER = 30, PX = 8, PY = 5, STRIP = 26;
    const colour = colourScale(data.scale);
    let picked = 0;

    const row = tokenRow(ids, (t) => pick(ids[t], t));
    const picker = tokenPicker((id) => {
      pick(id);
      readout.clear();                               // a reading left from another row would mislead
    });

    // the big heatmap, one rect per number
    const big = heatGrid(rows, cols, PX, PY, GUTTER, colour, (r, c) => table[r][c]);
    big.svg.setAttribute("aria-label", "Heatmap of the embedding table: " + rows + " rows, one per token, and " +
      cols + " numbers in each row. Red is negative, grey is zero, blue is positive.");
    const pickRow = big.frame("picked");
    const pickLabel = svgNode("text", { class: "pick-label", x: GUTTER - 6 });
    big.svg.appendChild(pickLabel);
    const used = [...new Set(ids)];                  // a mark in the gutter on each row the example uses
    for (const id of used) {
      big.svg.appendChild(svgNode("rect", { class: "used", x: GUTTER - 4, y: id * PY, width: 2, height: PY - 1 }));
    }

    // the picked row on its own, columns lined up under the heatmap
    const strip = heatGrid(1, cols, PX, STRIP, GUTTER, colour, (r, c) => table[picked][c]);
    strip.svg.classList.add("strip");
    const stripLabel = svgNode("text", { class: "pick-label", x: GUTTER - 6, y: STRIP / 2 });
    strip.svg.appendChild(stripLabel);

    const readout = cellReadout();
    const read = (r, c) => readout.show(table[r][c],
      " is number " + (c + 1) + " of " + cols + " for " + tokenName(r) + " (token " + r + ")");

    const line = note("");                           // says which token is picked
    const numbers = numberList();

    // t is the token of the example to mark: the first place the id occurs, or none
    const pick = (id, t = ids.indexOf(id)) => {
      picked = id;
      if (t >= 0) choose(t);
      row.mark(t);
      picker.value = id;
      pickRow(id, 0, 1, cols);
      pickLabel.setAttribute("y", id * PY + PY / 2);
      pickLabel.textContent = stripLabel.textContent = glyph(id);
      strip.paint();
      strip.svg.setAttribute("aria-label", "The " + cols + " numbers for " + tokenName(id) + ", as colours.");
      line.textContent = tokenName(id) + " is token " + id + ". These " + cols + " numbers are its vector.";
      numbers.fill(table[id]);
    };

    pointAt(big, readout, read, (id) => pick(id));
    strip.svg.addEventListener("pointermove", (e) => {
      const at = strip.cellAt(e);
      if (at) read(picked, at[1]); else readout.clear();
    });
    strip.svg.addEventListener("pointerleave", readout.clear);

    box.append(caption("Pick a token of the example, or any token in the list"), row.node, picker,
      caption("The table: " + rows + " rows, one per token. " + cols + " numbers in each."),
      note("The marks on the left are the " + used.length + " rows the example uses."),
      big.svg, scaleLegend(data.scale), readout.node,
      note(comeFrom() + (DATA.trained ? " The grey rows belong to tokens the stories hardly ever use, so training has barely touched them." : "")),
      caption("Its row, pulled out"), strip.svg, line, numbers.node);
    pick(ids[chosen], chosen);
  },

  vectors(data, box) {
    const ids = data.tokens, T = ids.length, C = data.table[0].length;
    // the two sheets: the vectors as they come from the embedding, and once the MLP has added to them
    let table, scale;
    const turn = (nth) => { onSheet = nth; ({ table, scale } = sheet(nth)); };
    turn(onSheet);

    const row = tokenRow(ids, (t) => pick(t));
    const grid = heatGrid(C, T, 20, 5, 0, (v) => colourScale(scale)(v), (r, c) => table[c][r]);
    const pickCol = grid.frame("picked");
    row.node.append(grid.svg);

    const readout = cellReadout();
    const read = (r, c) => readout.show(table[c][r],
      " is number " + (r + 1) + " of " + C + " for " + tokenName(ids[c]) + " (token " + (c + 1) + " of " + T + ")");
    pointAt(grid, readout, read, (r, t) => pick(t));

    const line = note("");                           // says which token is picked
    const numbers = numberList();

    const pick = (t) => {
      choose(t);
      pickCol(0, t, C, 1);
      row.mark(t);
      const n = ids.filter((id) => id === ids[t]).length;
      line.textContent = tokenName(ids[t]) + " is token " + (t + 1) + " of " + T + " in the text. " +
        (n > 1 ? "It appears " + n + " times here, with the same vector each time." : "It appears once here.");
      numbers.fill(table[t]);
    };

    const legend = block("legend"), what = note(""), from = note("");
    const { node: choice, buttons } = actionRow(...["before the MLP", "after the MLP"].map((words, nth) => [words, () => {
      turn(nth);
      grid.paint();
      if (!still) grid.svg.animate([{ opacity: 0.2 }, { opacity: 1 }], 300);
      show();
    }]));
    const show = () => {
      buttons.forEach((b, nth) => b.setAttribute("aria-pressed", nth === onSheet));
      grid.svg.setAttribute("aria-label", "The vectors of the first " + T + " tokens of the training text" + (onSheet ? ", after the MLP" : "") + ": one column per token, " +
        C + " numbers in each. Red is negative, grey is zero, blue is positive.");
      legend.replaceChildren(scaleLegend(scale));
      what.textContent = onSheet ? "The same columns, once the MLP has added to them." : "Each column is one token's row from the embedding table, with its " + C + " numbers running down.";
      from.textContent = !onSheet ? comeFrom() : DATA.trained ? "It adds more than was there: before it no number is further from 0 than " + largest(data.table).toFixed(2) + ", after it they go as far as " + largest(table).toFixed(2) + ". From " + scale.toFixed(2) + " on they are at full colour."
        : "Before training it adds next to nothing, so the two pictures look the same.";
      pick(chosen);
      readout.clear();
    };
    choice.classList.add("is-choice");

    box.append(caption("The start of the training text: " + T + " tokens, one vector each."), choice, row.node, legend, readout.node, what, from, line, numbers.node);
    show();
  },

  mlp(data, box) {
    const ids = exampleIds(), N = data.hidden.bias.length, ALIKE = 0.5;
    const often = oftenUsed(), row = tokenRow(ids, (t) => { choose(t); update(); }), picker = tokenPicker((id) => go(id));
    let picked = -1, seen = -1;                      // the neuron the visitor took, and the one up close now: that under the pointer, if there is one. -1 is none
    let thought, pushes, best;                       // the token on its way, what each neuron does to the score of the likeliest next token, and which token that is
    const net = network(ids, (t) => { choose(t); update(); }, (j, taken) => {
      if (taken) return look(picked = j === picked ? -1 : j);        // a second click on it lets go
      const next = j < 0 ? picked : j;
      if (next !== seen) look(next, true);
    });

    const same = note(""), like = block("alike"), about = note(""), share = note("");
    const list = document.createElement("select");
    list.setAttribute("aria-label", "Neuron");
    list.append(...[-1, ...Array(N).keys()].map((j) => Object.assign(document.createElement("option"), { value: j, textContent: j < 0 ? "all " + N : j })));
    list.addEventListener("change", () => look(picked = Number(list.value)));
    const small = (v) => (v >= 0.1 ? v.toFixed(2) : Number(v.toPrecision(2)).toLocaleString("en-US", { maximumFractionDigits: 9 }));

    // the words about one neuron, or about all of them
    const look = (j, passing) => {
      one.setAttribute("aria-live", passing ? "off" : "polite");       // or every neuron the pointer crosses would be read out
      seen = j;
      list.value = j;
      net.near(j);
      const name = tokenName(thinker()), firing = thought.got.filter((v) => v > 0).length, together = pushes.reduce((sum, v) => sum + v, 0);
      const score = " the score of " + tokenName(best) + ", the likeliest next token, by ";
      if (j < 0) {
        about.textContent = "Pick one here, or click a light in the wall above, to see all of its strands and what it does.";
        share.textContent = DATA.trained ? "Together the " + firing + " that fire raise" + score + small(together) + ". The strongest of them alone: " + small(Math.max(...pushes)) + "."
          : "What they add is next to nothing: this model has had no training.";
        return;
      }
      const got = thought.got[j], sets = often.filter((id) => passes()[id].got[j] > 0).sort((a, b) => passes()[b].got[j] - passes()[a].got[j]), first = sets.slice(0, 4).map(tokenName);
      about.textContent = "From " + name + " it gets " + (got < 0 ? "−" : "+") + small(Math.abs(got)) + (got > 0 ? ": above 0, so it fires." : ": not above 0, so it stays silent.") +
        " Of the " + often.length + " most common tokens it fires for " + (sets.length || "none") +
        (sets.length > 4 ? ", most of all for " : sets.length ? ": " : "") + (first.length > 1 ? first.slice(0, -1).join(", ") + " and " : "") + (first.at(-1) ?? "") + ".";
      share.textContent = got <= 0 ? "It adds nothing to this vector." : !DATA.trained ? "What it adds is next to nothing: this model has had no training."
        : "It " + (pushes[j] < 0 ? "lowers" : "raises") + score + small(Math.abs(pushes[j])) + ". All " + firing + " that fire raise it by " + small(together) + " together.";
    };
    const update = (delay) => {
      const id = thinker(), name = tokenName(id), pair = [",", "!"].map((ch) => DATA.tokenizer.tokens.indexOf(ch));
      const rare = DATA.trained && !often.includes(id), lists = rare ? [] : often.filter((other) => other !== id).map((other) => [other, alike(id, other)]).filter(([, much]) => much >= ALIKE).sort((a, b) => b[1] - a[1]).slice(0, 5);
      const others = lists.length || rare || alike(...pair) < ALIKE ? lists : pair.map((other) => [other, alike(...pair)]);
      thought = passes()[id];
      best = thought.scores.indexOf(Math.max(...thought.scores));
      pushes = Array.from(thought.got, (v, j) => (v > 0 ? v * MODEL.out.weight[j].reduce((sum, w, c) => sum + w * MODEL.weight[c][best], 0) : 0));
      row.mark(guest === null ? chosen : -1);
      picker.value = id;
      same.textContent = rare ? "The stories hardly ever use " + (id === 1 ? "the unknown token" : name) + ", so training has changed its vector little."
        : lists.length ? "These light the wall much like " + name + ":"
        : "No other token lights the wall quite like " + name + "." + (others.length ? " Try " + pair.map(tokenName).join(" and ") + ": those two look almost the same." : "");
      like.replaceChildren(...others.map(([other, much]) => {
        const b = actionLink(glyph(other), (e) => go(other, e.detail === 0));
        b.setAttribute("aria-label", tokenName(other));
        b.style.setProperty("--fit", much);
        return b;
      }));
      net.show({ thought, name, letter: id > 1 && glyph(id) !== '"' ? '"' + glyph(id) + '"' : name, t: guest === null ? chosen : -1 }, delay);
      look(seen);
    };
    // to a token that need not be in the example. byKey: the button that was pressed is gone then, so the keyboard goes on at the list, which says the same
    const go = (id, byKey) => { invite(id); update(); if (byKey) picker.focus({ preventScroll: true }); };

    const one = block("mlp-one", heading("Neuron ", list), about, share);
    net.node.append(heading("Comes in: ", sheetLink(0)), heading("Goes out: ", sheetLink(1)));
    box.append(
      block("mlp-net", block("mlp-pick", caption("Pick a token"), row.node, picker), net.node, scaleLegend(reach(), 2, litColour(reach()))),
      block("mlp-words",
        note("A blue strand pushes a neuron to fire, a red one holds it back. On the way out, blue adds to a number and red takes from it."),
        block("mlp-like", same, like), one,
        moreAbout(
          note("A strand that comes in is a number of the vector, times one of the " + DATA.vectors.table[0].length + " weights of the neuron. The neuron adds them all up with its bias, and fires if that makes more than 0: the more, the brighter. Only the strongest strands are drawn, and in the block of glass only every fourth number and neuron."),
          note(DATA.trained ? "The neurons of a layer have no order, so here those that fire for the same tokens lie side by side: a token lights up patches."
            : "The neurons lie as in the trained model, where those that fire for the same tokens are side by side. Before training there are no patches: which ones fire is chance. And they fire so weakly that their light is turned up here."),
          note("For one token a table would do just as well: in the part ", partLink("optimizer"), " all " + N + " neurons can be folded into the embedding table, and the model gives the same scores. They are there for what comes next. Once ",
            partLink("attention"), " brings each vector something of the tokens before it, there will be too many cases for any table.")),
        verdict("MLP", ids.map((id, t) => [id, DATA.vectors.after[t]]), ([id, want]) => passes()[id].after.every((v, c) => Math.abs(v - want[c]) < 2e-5))));
    update(500);                                     // the light sets out once the view has come in
  },

  unembedding(data, box) {
    const weight = data.weight, bias = data.bias;
    const C = weight.length, V = bias.length;
    const colour = colourScale(data.scale);
    const ids = exampleIds();
    const vectors = sheet(1).table, scores = DATA.logits.table;       // it reads the vectors after the MLP
    // the token with the highest score after the t-th token of the example
    const best = (t) => scores[t].indexOf(Math.max(...scores[t]));
    let scored = 0;                                  // the token being scored
    let productMax = 1;                              // the largest absolute product of the pair on show

    const row = tokenRow(ids, (t) => {
      choose(t);
      scored = best(t);
      update();
      readout.clear();
    });
    const picker = tokenPicker((id) => {
      scored = id;
      update();
      readout.clear();
    });
    scored = best(chosen);

    const mark = document.createElement("div");
    mark.className = "column-mark";
    const letter = document.createElement("span");
    mark.appendChild(letter);

    // the three strips of the worked score
    const strip = (label, colourOf, valueOf) => {
      const g = heatGrid(1, C, 8, 18, 0, colourOf, valueOf);
      g.svg.classList.add("strip");
      g.svg.setAttribute("aria-label", label);
      return g;
    };
    const inputStrip = strip("The numbers of the input vector, as colours.", colourScale(reach()),
      (r, c) => vectors[chosen][c]);
    const weightStrip = strip("The weights of the token to score, as colours.", colour,
      (r, c) => weight[c][scored]);
    const productStrip = strip("The products of the two rows above, as colours.", (v) => colourScale(productMax)(v),
      (r, c) => vectors[chosen][c] * weight[c][scored]);
    const inputNote = note(""), weightNote = note("");
    const sumNote = note("");

    const grid = heatGrid(C, V, 6, 5, 0, colour, (r, c) => weight[r][c]);
    grid.svg.setAttribute("aria-label", "Heatmap of the unembedding weights: " + V + " columns, one per token, and " +
      C + " numbers in each column. Red is negative, grey is zero, blue is positive.");
    const pickCol = grid.frame("picked");

    const scoreStrip = heatGrid(1, V, 6, 14, 0, colourScale(DATA.logits.scale), (r, c) => scores[chosen][c]);
    scoreStrip.svg.classList.add("strip");
    scoreStrip.svg.setAttribute("aria-label", "All " + V + " scores for the picked input, one per token, as colours.");
    const pickScore = scoreStrip.frame("picked");

    const biasStrip = heatGrid(1, V, 6, 14, 0, colourScale(Math.max(...bias.map(Math.abs)) || 1), (r, c) => bias[c]);
    biasStrip.svg.classList.add("strip");
    biasStrip.svg.setAttribute("aria-label", "The " + V + " biases, one per token, as colours.");
    const pickBias = biasStrip.frame("picked");

    const readout = cellReadout();
    const input = () => tokenName(ids[chosen]);
    const name = (j) => tokenName(j) + " (token " + j + ")";
    // every grid and strip says what its number is; the last argument is whether a click picks the token to score
    const wire = (g, read, clickable) => pointAt(g, readout, read, clickable && ((r, c) => { scored = c; update(); }));
    wire(inputStrip, (r, c) => readout.show(vectors[chosen][c],
      " is number " + (c + 1) + " of " + C + " in the vector of " + input() + " after the MLP"));
    wire(weightStrip, (r, c) => readout.show(weight[c][scored],
      " is weight " + (c + 1) + " of " + C + " for " + name(scored)));
    wire(productStrip, (r, c) => readout.show(vectors[chosen][c] * weight[c][scored],
      " is product " + (c + 1) + " of " + C, 4));
    wire(grid, (r, c) => readout.show(weight[r][c],
      " is weight " + (r + 1) + " of " + C + " for " + name(c)), true);
    wire(scoreStrip, (r, c) => readout.show(scores[chosen][c],
      " is the score of " + tokenName(c) + " after " + input(), 4), true);
    wire(biasStrip, (r, c) => readout.show(bias[c], " is the bias for " + name(c)), true);

    const numbers = numberList("weights");

    const update = () => {
      const products = vectors[chosen].map((v, c) => v * weight[c][scored]);
      productMax = Math.max(...products.map(Math.abs), 1e-9);
      picker.value = scored;
      row.mark(chosen);
      pickCol(0, scored, C, 1);
      pickBias(0, scored, 1, 1);
      pickScore(0, scored, 1, 1);
      letter.textContent = glyph(scored);
      letter.style.left = ((scored + 0.5) / V * 100) + "%";
      for (const g of [inputStrip, weightStrip, productStrip, scoreStrip]) g.paint();
      inputNote.textContent = "The vector of " + input() + " after the MLP, " + C + " numbers:";
      weightNote.textContent = "times the weights of " + tokenName(scored) + ", number by number:";
      sumNote.textContent = "Added up, plus the bias of " + tokenName(scored) + " (" + signed(bias[scored]) +
        "), they make its score: " + signed(scores[chosen][scored], 4) + ".";
      numbers.fill(weight.map((r) => r[scored]));
    };

    box.append(caption("Pick the token that goes in"), row.node,
      caption("Pick the token to score"), picker,
      caption("How that one score is made"),
      inputNote, inputStrip.svg, weightNote, weightStrip.svg, note("gives " + C + " products:"), productStrip.svg, sumNote,
      caption("All the weights: one column per token, " + C + " numbers in each."), mark, grid.svg,
      caption("All " + V + " scores for this input, each under its column."), scoreStrip.svg,
      caption("The biases: one number per token."), biasStrip.svg,
      scaleLegend(data.scale), readout.node,
      note("The legend is for the weights. The vector, the products, the scores and the biases are each coloured on a scale of their own."),
      note(DATA.trained ? "The weights were random at first, and every bias was zero. Training has changed them all in " + stepsBehind(DATA) +
        ". Tokens that are common in the stories got a high bias, rare ones a low one: a head start, whatever token goes in."
        : "The weights are random and every bias is zero: this model has had no training."),
      numbers.node);
    update();
  },

  logits(data, box) {
    const V = data.table[0].length;
    barsPerToken(data.table, box, {
      chart: barChart(V, -data.scale, data.scale, (v) => signed(v, data.scale < 1 ? 3 : 1)), top: () => data.scale,
      one: "score", many: "scores", write: (v) => signed(v, 4),
      about: "The " + V + " scores that come out, one per token that could follow.",
      notes: ["Each bar is one token that could come next, in the order of the ids. A higher score means the model finds it more likely.",
        DATA.trained ? "Training has pulled these scores apart in " + stepsBehind(DATA) + ". A token that often comes next in the stories now has a high one, and a token below 0 has next to no chance."
          : "This model has had no training. Its scores come from random weights, so they are all close to 0 and mean nothing yet."],
    });
  },

  softmax(data, box) {
    const { table: scores, tokens: ids, scale } = DATA.logits;
    const V = scores[0].length, FOLLOWED = 5;        // how many tokens the table takes through the steps

    const row = tokenRow(ids, (t) => { choose(t); update(); });

    const reading = document.createElement("b");
    const { slider, ends } = powerSlider("Temperature", -3, 0.3, temperature, ["plays it safe", "adventurous"], (value) => {
      temperature = value;
      update();
    }, () => {                                                             // the rest of the page follows once the slider is let go
      document.querySelector("#panel-flow .chip:last-child").replaceWith(CHIP.probabilities());
      relight("softmax", "probabilities");
    });

    // the scores as a strip, each one over the bar it turns into
    const strip = heatGrid(1, V, 6, 14, 44, colourScale(scale), (r, c) => scores[chosen][c]);
    strip.svg.classList.add("strip");
    strip.svg.setAttribute("aria-label", "The " + V + " scores of the picked token, as colours.");
    const chart = chanceChart(V);
    const readout = cellReadout("Point at a bar to read its probability.");
    let chances = [];
    pointAt(chart, readout, (j) => readout.show(percent(chances[j]), " is the probability of " + tokenName(j) + ". Its score is " + signed(scores[chosen][j], 4)));

    const steps = document.createElement("table");
    steps.className = "steps";
    const cells = (tag, texts) => texts.reduce((tr, text) => {
      tr.appendChild(document.createElement(tag)).textContent = text;
      return tr;
    }, document.createElement("tr"));
    steps.createTHead().append(cells("th", ["token", "score", "highest to 0, ÷ temperature", "e to that", "÷ total"]));
    const body = steps.createTBody();
    const line = note("");

    const update = () => {
      const result = softmax(scores[chosen], temperature);
      chances = result.chances;
      const order = chances.map((_, j) => j).sort((a, b) => scores[chosen][b] - scores[chosen][a]);
      const best = order[0], rest = order.slice(FOLLOWED);
      const sum = (values) => rest.reduce((a, j) => a + values[j], 0);
      row.mark(chosen);
      reading.textContent = temperature;
      slider.setAttribute("aria-valuetext", temperature);
      strip.paint();
      chart.draw(chances, roundTop(chances[best]));
      chart.label(best, glyph(best));
      chart.svg.setAttribute("aria-label", "The " + V + " probabilities at temperature " + temperature + ". The highest is " + tokenName(best) + " with " + percent(chances[best]) + ".");
      body.replaceChildren(
        ...order.slice(0, FOLLOWED).map((j) => cells("td", [glyph(j), signed(scores[chosen][j], 4),
          signed(result.moved[j], temperature < 0.05 ? 2 : 4), result.powers[j].toFixed(3), percent(chances[j])])),
        cells("td", [rest.length + " more", "", "", sum(result.powers).toFixed(3), percent(sum(chances))]),
        cells("td", ["all " + V, "", "", result.total.toFixed(3), "100%"]));
      line.textContent = "At temperature " + temperature + ", " + tokenName(best) + " gets " + percent(chances[best]) + " after " + tokenName(ids[chosen]) +
        ". If all " + V + " were equal, each would get " + percent(1 / V) + ".";
      readout.clear();
    };

    box.append(caption("Pick the token that goes in"), row.node,
      heading("Temperature: ", reading), slider, ends,
      caption("The " + V + " scores go in"), strip.svg, caption("and " + V + " probabilities come out"), chart.svg, readout.node, line,
      caption("Step by step, for the five highest scores"), steps,
      note("A lower temperature stretches the differences between the scores, so the highest takes more and more. The order never changes."),
      note(DATA.trained ? "Training has pulled the scores apart in " + stepsBehind(DATA) + ", so even at temperature 1 some tokens get far more than others."
        : "This model has had no training: its scores are almost equal, so at temperature 1 every token gets about the same."),
      verdict("softmax", data.checks, ([t, warmth, want]) => softmax(scores[t], warmth).chances.every((p, j) => Math.abs(p - want[j]) < 1e-6)));
    update();
  },

  probabilities(data, box) {
    const table = probabilities(), V = table[0].length;
    if (temperature !== 1) box.append(heading("At temperature " + temperature + ", set in ", partLink("softmax")));
    barsPerToken(table, box, {
      chart: chanceChart(V, 1 / V), top: (values) => roundTop(Math.max(...values)),
      one: "probability", many: "probabilities", write: percent,
      about: "The " + V + " probabilities, one per token that could follow. Together they make 100%.",
      notes: ["The dashed line is one in " + V + ", what every token would get if the model had no idea.",
        "The five bars of glass above are these five, the likeliest in front. The fullest one is the highest of them, not 100%.",
        DATA.trained ? "After " + stepsBehind(DATA) + " of training, the high bars are the tokens that often come next in the stories."
          : "This model has had no training, so " + (temperature === 1 ? "to it every token is about equally likely." : "what it finds likely is pure chance.")],
    });
  },

  loss(data, box) {
    const ids = DATA.logits.tokens, T = ids.length, V = DATA.tokenizer.tokens.length, noIdea = Math.log(V);
    const all = ids.map((_, t) => answer(t));        // what the loss looks at after each token of the example
    const mean = all.reduce((sum, { surprise }) => sum + surprise, 0) / T;
    const given = all.map(({ chances, token }) => chances[token]);         // the probability the right token got, at each position

    const row = tokenRow(ids, (t) => { choose(t); update(); });
    const curve = surpriseCurve(T, noIdea);
    // under each token, how surprised the model was by the one that came after it
    const marks = all.map(({ surprise }) => {
      const mark = document.createElement("span");
      mark.className = "surprise";
      mark.style.setProperty("--level", (100 * Math.min(1, surprise / curve.MOST)).toFixed(1) + "%");
      return mark;
    });
    row.node.append(...marks);
    const line = note("");

    const chart = chanceChart(V, 1 / V);
    const readout = cellReadout("Point at a bar to read its probability.");
    pointAt(chart, readout, (j) =>
      readout.show(percent(all[chosen].chances[j]), " is the probability of " + tokenName(j) + (j === all[chosen].token ? ", the token that really came" : "")));

    const reading = cellReadout("Point at the curve to try other probabilities.");
    curve.svg.addEventListener("pointermove", (e) => {
      const p = curve.at(e);
      reading.show(percent(p), " for the right token gives a surprise of " + (-Math.log(p)).toFixed(2));
    });
    curve.svg.addEventListener("pointerleave", () => { curve.at(); reading.clear(); });

    const total = document.createElement("b");
    total.textContent = mean.toFixed(4);
    const most = Math.max(...data.levels.map(([, value]) => value));
    const levels = document.createElement("ol");
    levels.className = "top5 levels";
    levels.append(...data.levels.map(([label, value], i) => {
      const li = document.createElement("li"), b = document.createElement("b"), meter = document.createElement("span"), number = document.createElement("i");
      if (i === 0) li.className = "is-model";        // the first one is this model
      b.textContent = label;
      meter.className = "meter";
      meter.style.width = value / most * 100 + "%";
      number.textContent = value.toFixed(3);
      li.append(b, meter, number);
      return li;
    }));

    const update = () => {
      const { chances, token, surprise } = all[chosen], name = tokenName(ids[chosen]);
      row.mark(chosen);
      marks.forEach((mark, t) => mark.classList.toggle("is-picked", t === chosen));
      chart.draw(chances, roundTop(Math.max(...chances)), token);
      chart.label(token, glyph(token));
      chart.svg.setAttribute("aria-label", "The " + V + " probabilities after " + name + ". The token that really came, " + tokenName(token) + ", got " + percent(chances[token]) + ".");
      curve.draw(given, chosen);
      curve.svg.setAttribute("aria-label", "The curve from probability to surprise: 100% gives 0, and the smaller the probability, the faster the surprise grows. " +
        percent(chances[token]) + " gives " + surprise.toFixed(2) + ".");
      line.textContent = "After " + name + " (token " + (chosen + 1) + " of " + T + ") really came " + tokenName(token) + ". The model gave it " + percent(chances[token]) +
        ". Its surprise: " + surprise.toFixed(4) + ".";
      readout.clear();
    };

    box.append(caption("The start of the training text. Pick a token: the model saw it and had to guess the next one. Under each, how surprised it was."), row.node, line,
      caption("What it expected: " + V + " probabilities. The light bar is the token that really came."), chart.svg, readout.node,
      caption("From that probability to a surprise: minus its logarithm"), curve.svg, reading.node,
      note("Sure and right costs nothing. The smaller the probability of the right token, the faster the surprise grows. The dashed lines mark a model with no idea: one in " +
        V + " for every token, a surprise of " + noIdea.toFixed(2) + "."),
      heading("The loss is the average of the " + T + " surprises: ", total),
      caption("What that number means"), levels,
      note("The first of these is measured on unseen text: other stories, kept apart, which the model never trains on. Training has one aim: to bring this number down. Our model sees only the last token for now, so over the whole text it cannot get below " +
        data.levels.at(-1)[1].toFixed(3) + "." + (DATA.trained ? " After " + stepsBehind(DATA) + " it is at " + data.levels[0][1].toFixed(3) + ": almost as low as it can go." : "")),
      ...(temperature === 1 ? [] : [note("The loss is always measured at temperature 1, so nothing here follows the slider in softmax.")]),
      note("In the drawing, the outlined bar is the token that really came. The block of the loss holds a strand for each of the " + T + " surprises, and their average."),
      verdict("loss", data.checks, ([seen, came, want]) =>
        Math.abs(seen.reduce((sum, id, t) => sum + surpriseAt(scoresAfter([id]), came[t]), 0) / seen.length - want) < 1e-4));
    update();
  },

  backprop(data, box) {
    const ids = DATA.logits.tokens, T = ids.length, { scores, bias, weights, rows, scale } = blame(), V = bias.length, C = weights.length;
    const small = (v) => signed(v, 2), write = (v) => signed(v, 5), lowest = (values) => -roundTop(-Math.min(...values));

    const buttons = actionRow(["Send the blame back again", () => sendBlame()]).node;

    const row = tokenRow(ids, (t) => { choose(t); update(); });
    const line = note("");
    const all = scores.flat();
    const chart = barChart(V, lowest(all), roundTop(Math.max(...all)), small), said = cellReadout("Point at a bar to read its blame.", 5);
    pointAt(chart, said, (j) => said.show(scores[chosen][j], " is the blame on the score of " + tokenName(j)));

    // the biases and, column for column under them, the weights
    const biases = barChart(V, lowest(bias), roundTop(Math.max(...bias)), small);
    const colour = litColour(scale), grid = heatGrid(C, V, 6, 4, 44, colour, (r, c) => weights[r][c]);
    const read = cellReadout("Point at a bar or a cell to read its blame.", 5);
    const came = (j) => ids.filter((_, t) => DATA.loss.targets[t] === j).length;
    pointAt(biases, read, (j) => read.show(bias[j], " is the blame on the bias of " + tokenName(j) + ". It came " + (came(j) || "no") + (came(j) === 1 ? " time" : " times")));
    pointAt(grid, read, (r, c) => read.show(weights[r][c], " is the blame on weight " + (r + 1) + " of " + C + " for " + tokenName(c)));
    biases.draw(bias);
    const most = bias.indexOf(Math.min(...bias));
    biases.label(most, glyph(most));
    biases.svg.setAttribute("aria-label", "The blame on the " + V + " biases. The strongest is " + write(bias[most]) + " for " + tokenName(most) + ".");
    grid.svg.setAttribute("aria-label", "Heatmap of the blame on the unembedding weights: " + V + " columns, one per token, and " + C + " numbers in each. Red is negative, dark is zero, blue is positive.");

    // the MLP: its neurons, each in its place and lit by the blame that reached it. That is also the blame on its bias
    const arrived = blame().hidden.bias, N = arrived.length, fired = Array.from(arrived, (_, j) => ids.filter((id) => passes()[id].got[j] > 0).length);
    const quiet = fired.filter((n) => !n).length, top = arrived.map(Math.abs).indexOf(largest([arrived]));
    const map = neuronMap((j) => lightOf(arrived[j], scale)), heard = cellReadout("Point at a neuron to read its blame.", 5);
    map.grid.svg.setAttribute("aria-label", "The blame on the " + N + " neurons of the MLP, as lights. The strongest is " + write(arrived[top]) + " for neuron " + top + ".");
    pointAt(map.grid, heard, (r, c) => {
      const j = map.neuronAt(r, c);
      if (fired[j]) heard.show(arrived[j], " is the blame on neuron " + j + ". It fired for " + fired[j] + " of the " + T + " tokens");
      else heard.show("0", ": neuron " + j + " stayed silent for all " + T + " tokens, so it gets no blame");
    });

    const used = [...new Set(ids)];
    const table = heatGrid(V, C, 8, 4, 54, colour, (r, c) => rows[r][c]);
    for (const id of used) table.svg.append(svgNode("rect", { class: "used", x: 48, y: id * 4, width: 3, height: 3 }));
    table.svg.setAttribute("aria-label", "Heatmap of the blame on the embedding table: " + V + " rows, one per token. Only " + used.length + " rows are not zero.");
    const told = cellReadout("Point at a cell to read its blame.", 5);
    pointAt(table, told, (r, c) => used.includes(r) ? told.show(rows[r][c], " is the blame on number " + (c + 1) + " of " + C + " in the row of " + tokenName(r))
      : told.show("0", ": " + tokenName(r) + " is not in the example, so its row gets no blame"));

    const update = () => {
      const blamed = scores[chosen], token = DATA.loss.targets[chosen];
      row.mark(chosen);
      chart.draw(blamed);
      chart.label(token, glyph(token));
      chart.svg.setAttribute("aria-label", "The blame on the " + V + " scores after " + tokenName(ids[chosen]) + ": " + write(blamed[token]) + " for " + tokenName(token) + ", the token that really came, and above zero for all others.");
      line.textContent = "After " + tokenName(ids[chosen]) + " (token " + (chosen + 1) + " of " + T + ") really came " + tokenName(token) + ". Its score gets " + write(blamed[token]) +
        ". The other " + (V - 1) + " share " + write(-blamed[token]) + ", the likelier ones more. Together they make 0.";
      said.clear();
    };

    const [before, after] = data.step;
    if (!still) box.append(buttons);                 // without motion there is nothing to send again
    box.append(caption("The start of the training text. Pick a token to see the blame on its scores."), row.node, line,
      caption("The blame on its " + V + " scores. Red: raise me and the loss goes down. Blue: lower me."), chart.svg, said.node,
      caption("The unembedding: the blame on its " + V + " biases. All " + T + " charts like the one above, added up."), biases.svg,
      caption("and on its " + (C * V).toLocaleString("en-US") + " weights, each column under the bias of the same token"), grid.svg, read.node,
      caption("The MLP: the blame that reached its " + N + " neurons"),
      block("blamed-neurons", map.node, block("", note("Red: fire more and the loss goes down. Blue: fire less."),
        note("A neuron gets blame only from the tokens that set it off, added up. " + (quiet ? quiet + " of the " + N + " stayed silent for all " + T + ", so " + (quiet === 1 ? "it gets" : "they get") + " none."
          : "Here every neuron fired for at least one of the " + T + ".")),
        note("The " + C + " weights it reads the vector with and the " + C + " it writes with get their blame in the same pass."))), heard.node,
      caption("The embedding: the blame on its table, one row per token"),
      note("On its way to the scores the vector went straight on and through the neurons. The blame comes back both ways, and is added up in the row of the token."),
      table.svg, scaleLegend(scale, 4, colour), told.node,
      note("The marks on the left are the " + used.length + " different tokens of the example. The other " + (V - used.length) + " rows had no part in the loss, so they get no blame. The legend is for both tables and for the neurons."),
      note("Backprop itself moves nothing. One step against all this blame would take the loss on the example from " + before.toFixed(4) + " to " + after.toFixed(4) + ". Taking such steps is the work of the optimizer."),
      moreAbout(note("In the drawing, the blocks of the unembedding, the MLP and the embedding show this blame instead of what they hold. In the two tables a strand stands for a small patch, and shows the strongest blame in it. In the MLP every fourth neuron is drawn, and a line is the blame on one weight.")),
      verdict("backprop", data.checks, ([what, place, want]) => {
        const { hidden, out } = blame(), mine = { bias: () => bias, weights: () => weights.map((r) => r[place]), rows: () => rows[place],
          hidden: () => hidden.weight.map((r) => r[place]), "hidden bias": () => hidden.bias, out: () => out.weight[place], "out bias": () => out.bias }[what]();
        return mine.length === want.length && mine.every((v, i) => Math.abs(v - want[i]) < 2e-5);
      }));
    update();
  },

  optimizer(data, box) {
    const ids = DATA.logits.tokens, targets = DATA.loss.targets, T = ids.length, V = DATA.tokenizer.tokens.length, MANY = 100, TAKE_MANY = "Take " + MANY + " steps";
    const start = blame().loss, often = blame().bias.indexOf(Math.min(...blame().bias));       // the token whose bias is blamed most: it came more often than the model expected
    if (!practice) startPractice();
    const whole = (n) => Math.round(n).toLocaleString("en-US"), stepsOf = ({ taken }) => whole(taken) + (taken === 1 ? " step" : " steps");
    // a large loss in whole numbers. One that has blown up can have twenty digits: it is only said to be over the limit
    const write = (loss, digits) => (loss < 100 ? loss.toFixed(digits) : loss < BLOWN ? whole(loss) : "over " + whole(BLOWN));

    // The switch. On, the model without its neurons joins in: its lines come out of those of the model itself, and go back into them when it is turned off again
    let apart = Number(compared), since = 0;         // how far they have come out, from 0 to 1, and the time of the last frame
    const twinned = (loss, own) => (apart === 1 || own === undefined ? loss : own ** (1 - apart) * loss ** apart);      // own: what the model itself has at that place
    // which of the two are on show, 0 for the model and 1 for the one without neurons, and the words at their rings
    const shown = () => (apart > 0 ? [0, 1] : [0]), named = (loss, n) => (apart > 0 ? ["with neurons: ", "without: "][n] : "") + (loss < BLOWN ? write(loss, 2) : "blown up");
    const compare = Object.assign(document.createElement("button"), { type: "button", className: "compare", textContent: "Compare with the model without neurons" });
    compare.setAttribute("role", "switch");
    compare.setAttribute("aria-checked", compared);
    const glide = (time) => {
      if (!compare.isConnected) return;
      apart = still ? Number(compared) : near(apart, Number(compared), 1 - Math.exp(-Math.max(0, Math.min(time - since, 50)) / 130), 0.02);
      since = time;
      drawSizes();
      drawPaths();
      if (apart !== Number(compared)) requestAnimationFrame(glide);
    };
    compare.addEventListener("click", () => {
      const resting = apart === Number(compared);
      compared = !compared;
      compare.setAttribute("aria-checked", compared);
      saySizes();
      sayPaths();
      since = performance.now();
      if (resting) glide(since);
    });

    // the step size, and what a first step of that size does to the loss
    const reading = document.createElement("b"), first = note(""), why = note("");
    const { slider, ends } = powerSlider("Step size", -1, 2, stepSize, ["small steps", "big steps"], (value) => { stepSize = value; sized(); }, () => relight("optimizer"));
    const across = (size) => (Math.log10(size) + 1) / 3;                   // the sizes run from 0.1 to 100, in powers of ten
    // For the model and for the one without neurons: the losses found so far, one for each size, and the size from which on a first step does harm
    const sizes = Array.from({ length: 25 }, (_, i) => 10 ** (i / 8 - 1)), tried = [[], []], harm = [];
    const curve = lineChart(Math.ceil(1.75 * start), [start]);
    // These sizes lie far apart. Between two of them the line is a curve that leads on smoothly from those before to those after, in powers of ten like the sizes themselves:
    // it comes within a hair of the losses there
    const bent = (losses) => losses.map(Math.log).flatMap((b, i, all) => (i + 1 === all.length ? [b] : [0, 0.25, 0.5, 0.75].map((t) => {
      const a = all[i - 1] ?? b, c = all[i + 1], d = all[i + 2] ?? c;
      return b + t * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a))) / 2;
    }))).map((v, i) => [i / (4 * (sizes.length - 1)), Math.exp(v)]);
    const jump = (n) => lossAfter(stepSize, 1, n > 0);                      // where a first step of the chosen size takes the loss, for either of the two
    const drawSizes = () => curve.draw([0.1, 1, 10, 100].map((size) => [across(size), String(size)]), ...shown().map((n) => ({
      points: bent(n ? tried[1].map((loss, i) => twinned(loss, tried[0][i])) : tried[0]), ring: [across(stepSize), n ? twinned(jump(1), jump(0)) : jump(0)], words: named(jump(n), n) })));
    // the copies at work: their loss step by step
    const path = lineChart(Math.ceil(1.25 * start), [start, data.least]), status = note("");
    const drawPaths = () => {
      const both = shown().map((n) => (n ? practice.twin : practice)), wide = Math.max(20, ...both.map(({ taken }) => taken));
      path.draw([[0, "0"], [1, whole(wide) + " steps"]], ...both.map((one, n) => {
        const losses = n ? one.path.map((loss, i) => twinned(loss, practice.path[i])) : one.path;
        return { points: losses.map((loss, i) => [i / wide, loss]), ring: [one.taken / wide, losses.at(-1)], words: named(one.now.loss, n) };
      }));
    };

    // the words under the first chart
    const saySizes = () => {
      const now = practice.model.bias[often], blamed = practice.now.bias[often];
      first.textContent = "A first step of size " + stepSize + " takes the loss from " + start.toFixed(4) + " to " + write(jump(0), 4) +
        (compared ? ", and without neurons to " + write(jump(1), 4) + "." : "." + (jump(0) > start ? " That is worse than before: the step was too big." : ""));
      // the words that go when the copy has blown up leave their room behind, or the buttons under them would move away from the pointer
      if (compared || !isBlown(practice)) why.style.minHeight = ""; else why.style.minHeight ||= why.offsetHeight + "px";
      why.textContent = compared ? (!harm[0] || !harm[1] ? "Both start from the same scores." : "With neurons a first step does harm from size " + harm[0] + " on, without them " +
          (DATA.trained ? "only from " + harm[1] + " on, though both start from the same scores. A step moves all tables at once, and each multiplies what the one before it gives: with neurons there are four in a row, without them two, so a step that is too big grows much more on its way."
            : "from " + harm[1] + " on. That is almost the same, because before any training the neurons add next to nothing. But they learn with every step."))
        : "Every number moves by the step size times its blame, the other way." + (isBlown(practice) ? "" : " Take the bias of " + tokenName(often) + ": its blame is now " +
          signed(blamed, 4) + ", so a step of size " + stepSize + " moves it from " + signed(now, 4) + " to " + signed(now - stepSize * blamed, 4) + ".");
      const lowest = (n) => {
        const [far] = bent(tried[n]).reduce((low, point) => (point[1] < low[1] ? point : low));
        return " is lowest near size " + Number((10 ** (3 * far - 1)).toPrecision(2)) + ", and at size " + stepSize + " it is " + write(jump(n), 2) + ".";
      };
      curve.svg.setAttribute("aria-label", "The loss after a first step, by the size of the step, from 0.1 to 100. Before the step it was " + start.toFixed(2) + "." +
        (tried[1].length < sizes.length ? "" : " It" + lowest(0) + (compared ? " Without neurons it" + lowest(1) : "")));
    };
    // and under the second: what has become of the copy, and of the one without neurons
    const sayPaths = () => {
      const { twin } = practice, fate = (one) => (isBlown(one) ? "has blown up to " + write(one.now.loss) : "is " + write(one.now.loss, 4)), TOO_BIG = ": the steps were too big.";
      let words = "After " + stepsOf(practice) + " the loss " + fate(practice);
      if (!practice.taken) words = "No step taken yet. The loss on these " + T + " tokens is " + start.toFixed(4) + (compared ? " for both." : ".");
      else if (compared && !isBlown(practice) && !isBlown(twin)) words += ", and without neurons " + write(twin.now.loss, 4) + ".";
      else {
        words += isBlown(practice) ? TOO_BIG : ".";
        if (compared) words += " Without neurons it " + (stuck() ? "took " + stepsOf(twin) + "." : fate(twin) + " after " + stepsOf(twin) + (isBlown(twin) ? TOO_BIG : "."));
        else if (practice.now.loss - data.least < 0.005) words += " That is as low as this model can get on these tokens.";
        if (stuck()) words += " Start over with a smaller size.";
      }
      // there the two part for good, on both models. One that has learned already may bear such steps, so it starts over
      if (compared && !left && !isBlown(practice)) words += (practice.taken ? " Start over and try" : " Try") + " size 4 and " + MANY + " steps.";
      status.textContent = words;
      path.svg.setAttribute("aria-label", "The loss of the copy after each step. " + words);
    };
    const sized = () => {
      reading.textContent = stepSize;
      slider.setAttribute("aria-valuetext", stepSize);
      drawSizes();
      saySizes();
    };

    // what the copy expects after the picked token
    const expects = note(""), row = tokenRow(ids, (t) => { choose(t); expect(); });
    const chart = chanceChart(V, 1 / V), readout = cellReadout("Point at a bar to read its probability.");
    pointAt(chart, readout, (j) => readout.show(percent(practice.now.chances[chosen][j]), " is what the copy gives " + tokenName(j) + " after " + tokenName(ids[chosen])));
    const expect = () => {
      const chances = practice.now.chances[chosen], token = targets[chosen], name = tokenName(ids[chosen]);
      const kinds = new Set(targets.filter((_, t) => ids[t] === ids[chosen])).size;            // how many different tokens follow the picked one in the example
      row.mark(chosen);
      chart.draw(chances, roundTop(Math.max(...chances)), token);
      chart.label(token, glyph(token));
      chart.svg.setAttribute("aria-label", "The " + V + " probabilities of the copy after " + name + ". The token that really came, " + tokenName(token) + ", gets " + percent(chances[token]) + ".");
      expects.textContent = "After " + name + " (token " + (chosen + 1) + " of " + T + ") really came " + tokenName(token) + ". The copy now gives it " + percent(chances[token]) + "." +
        (kinds > 1 ? " In these " + T + " tokens, " + kinds + " different tokens follow " + name + ". The model sees only " + name + ", so the best it can do is share its bets among them." : "");
      readout.clear();
    };
    // what changes with a step. Of the words under the first chart, only those on how a number moves do
    const grow = () => { if (!compared) saySizes(); drawPaths(); sayPaths(); }, show = () => { grow(); expect(); };

    let left = 0, had = 0;                           // how many steps are still to come in one go, and how many the copy had taken before
    const stuck = () => isBlown(practice) && (!compared || isBlown(practice.twin));      // no one on show can take another step
    const run = () => {
      if (!row.node.isConnected) return;             // the visitor has gone to another part
      const t0 = performance.now();
      if (left > 0 && !stuck()) {
        // Two at a time, so that the lines can be seen to grow, or only one where that takes long. The bars glide to their places, so it is enough to move them now and then
        for (let n = 0; left > 0 && !stuck() && (still || n < 2) && performance.now() - t0 < 4; n++, left--) practiceStep();
        if (!still && left % 10 < 2) show();
        else if (!still) grow();
        setTimeout(run, still ? 0 : 30 - (performance.now() - t0));
      } else {
        left = 0;
        many.textContent = TAKE_MANY;
        show();
        if (practice.taken > had) sendBlame();       // the drawing follows once the steps are taken. None are, after Start over
      }
    };
    const { node: buttons, buttons: [, many] } = actionRow(["Take a step", () => {
      if (left > 0 || stuck()) return;
      had = practice.taken;
      practiceStep();
      show();
      if (practice.taken > had) sendBlame();         // the drawing shows the copy with its neurons. It stands still once that one has blown up
    }], [TAKE_MANY, () => {
      if (left > 0) { left = 0; return; }            // the button says Stop while the steps are taken
      if (stuck()) return;
      had = practice.taken;
      left = MANY;
      many.textContent = "Stop";
      run();
    }], ["Start over", () => {
      left = 0;
      startPractice();
      show();
      relight(...LEARNED);
    }]);
    const byHeart = note("This is learning " + T + " tokens by heart, which is not learning English. For that, every step must see fresh text" +
      (DATA.trained ? ", as each of the " + stepsBehind(DATA) + " behind this model did" : "") + ". That is the work of the ", partLink("training"), ".");
    const more = moreAbout(
      note("Without neurons: what they add to each token is written into its row of the embedding table, and then they are taken out. So the scores stay the same."),
      note("The dashed lines are the loss before the first of these steps, and " + data.least.toFixed(2) + ", the least this model can reach on these " + T + " tokens."),
      note("The other parts of the page show the model itself, not this copy. In the drawing, the blocks of the unembedding, the MLP and the embedding show the copy while the optimizer is chosen, and its own block shows the step size."));

    box.append(heading("Step size: ", reading), slider, ends, compare,
      caption("The loss after one step, by the size of the step"), curve.svg, first, why,
      caption("Real steps, on a copy of the model"), buttons, path.svg, status,
      caption("Pick a token: what the copy expects after it now. The light bar is the token that really came."), row.node, chart.svg, readout.node, expects,
      byHeart, more);

    // What has to be tried out for this view: the two lines, from which size on a first step does harm, and Python's test cases. A little of it is done in each frame, so that nothing has
    // to wait for it: the lines grow as it goes on, and the words come once all of it is known
    const cases = [...data.checks, ...data.without.map((one) => [...one, true])], agrees = ([size, steps, want, without]) => Math.abs(lossAfter(size, steps, without) - want) < 5e-4;
    const work = (function* () {
      for (const size of sizes) for (const n of [0, 1]) { tried[n].push(yield* trying(size, 1, n > 0)); yield; }
      for (const n of [0, 1]) {
        const i = tried[n].findIndex((loss) => loss > start);
        if (i < 1) continue;
        let [low, high] = [sizes[i - 1], sizes[i]];     // it lies between these two, and they close in on it
        for (let halved = 0; halved < 10; halved++) {
          const middle = Math.sqrt(low * high);
          if ((yield* trying(middle, 1, n > 0)) > start) high = middle; else low = middle;
          yield;
        }
        const digit = 10 ** (Math.floor(Math.log10(high)) - 1);
        harm[n] = Number((Math.ceil(high / digit) * digit).toPrecision(2));      // rounded up to two digits
      }
      for (const [size, steps, , without] of cases) { yield* trying(size, steps, without); yield; }
    })();
    const workOn = () => {
      if (!compare.isConnected) return;              // the visitor has gone to another part, or the other model has come
      const t0 = performance.now();
      let slice;
      do slice = work.next(); while (!slice.done && performance.now() - t0 < 6);
      if (!still || slice.done) drawSizes();
      if (!slice.done) return requestAnimationFrame(workOn);
      saySizes();
      box.append(verdict("optimizer", cases, agrees));
    };
    sized();
    show();
    requestAnimationFrame(workOn);
  },

  training(data, box) {
    const [steps, onTraining, onUnseen, wrote] = [0, 1, 2, 3].map((n) => data.moments.map((row) => row[n])), end = steps.length - 1;
    const levels = DATA.loss.levels.slice(1), [noIdea, common, floor] = levels.map(([, value]) => value);
    const inWords = (n) => n.toLocaleString("en-US"), stepsIn = (n) => inWords(n) + (n === 1 ? " step" : " steps");
    const reading = (words = "") => Object.assign(document.createElement("b"), { textContent: words });
    const atOnce = data.pieces * data.piece, inStory = data.tokens / data.stories;       // how many tokens one step reads, and how many a story has

    // the screen: how far the training is, and what the model writes then
    const count = reading(), unit = document.createElement("span"), head = block("run-count", count, unit), read = note(""), screen = letterTiles(Math.max(...wrote.map((ids) => ids.length))), fits = wrote.map(fitsOf);

    // all it knows: the table of what follows what, and one of its rows pulled out
    const ids = data.common, N = ids.length, truth = rootsOf(data.counted), tables = data.follows.map(rootsOf);
    const table = lightTable(ids, truth), frameRow = table.grid.frame("picked");
    const bars = document.createElement("ol"), five = Array.from({ length: 5 }, () => {
      const li = bars.appendChild(document.createElement("li")), [letter, tube, meter, value] = ["b", "span", "span", "i"].map((tag) => li.appendChild(document.createElement(tag)));
      tube.className = "tube";
      meter.className = "meter";
      return { letter, tube, meter, value };
    });
    bars.className = "top5 tubes";
    let picked = 0, row = 0;                         // the row the visitor chose, and the one pulled out now: that under the pointer, if there is one
    const showRow = (r = row) => {
      row = r;
      picker.value = ids[r];
      frameRow(r, 0, 1, N);
      const at = (roots, c) => roots[row * N + c], order = ids.map((_, c) => c).sort((a, b) => at(truth, b) - at(truth, a)).slice(0, five.length);
      const most = Math.max(...[truth, ...tables].flatMap((roots) => order.map((c) => at(roots, c)))), wide = (root) => 100 * (root / most) ** 2 + "%";      // one scale for all moments, so that only the light moves
      five.forEach(({ letter, tube, meter, value }, n) => {
        const now = at(tables[moment], order[n]);
        letter.textContent = glyph(ids[order[n]]);
        tube.style.width = wide(at(truth, order[n]));
        meter.style.width = wide(now);
        value.textContent = about(now);
      });
    };
    const pick = (r) => {
      picked = r;
      const t = exampleIds().indexOf(ids[r]);
      if (t >= 0 && exampleIds()[chosen] !== ids[r]) choose(t);              // a token of the example is picked in every part
      showRow(r);
    };
    const picker = tokenPicker((id) => pick(ids.indexOf(id)), ids);
    picker.setAttribute("aria-label", "The token that came last");
    pointAt(table.grid, { clear: () => showRow(picked) }, (r) => r !== row && showRow(r), pick);

    // the time axis: a slider, and all that is known of the moments under it
    const slider = Object.assign(document.createElement("input"), { type: "range", min: 0, max: end, step: 1 });
    slider.setAttribute("aria-label", "Moment of the training");
    const loss = runChart(104, floor, noIdea, [onTraining, onUnseen], levels, (v) => v.toFixed(2)), [unseen, seen] = [reading(), reading()];
    loss.svg.setAttribute("aria-label", "The loss on unseen text falls from " + onUnseen[0].toFixed(2) + " to " + onUnseen[end].toFixed(2) + ", four fifths of the way within the first " +
      stepsIn(steps[onUnseen.findIndex((v) => onUnseen[0] - v >= 0.8 * (onUnseen[0] - onUnseen[end]))]) + ".");
    const pairs = runChart(60, 0, 1, data.pairs.map((pair) => pair[4]), [["", 1], ["", 0]], (v) => v * 100 + "%", data.pairs.map(([a, b]) => glyph(a) + glyph(b)));
    pairs.svg.setAttribute("aria-label", "The chance of the second token after the first, for five pairs. The step by which it has passed a half: " +
      data.pairs.map(([a, b, , , sure]) => tokenName(a) + " then " + tokenName(b) + ", " + (steps[sure.findIndex((v) => v >= 0.5)]?.toLocaleString("en-US") ?? "never")).join("; ") + ".");
    const ticks = block("run-ticks", ...steps.flatMap((n, i) => {
      if (!/^(0|10*)$/.test(n)) return [];           // only 0, 1, 10, 100 and so on
      const tick = document.createElement("span");
      tick.textContent = inWords(n);
      tick.style.setProperty("--at", i / end);
      tick.classList.toggle("is-last", i === end);
      return [tick];
    }));
    const tracks = block("run-tracks", heading("The loss on unseen text: ", unseen, ", on the training text: ", seen), loss.node,
      caption("How sure it is of five pairs"), pairs.node, ticks);
    const acts = actsOf(onUnseen, noIdea, common, floor), names = acts.map(([name]) => Object.assign(document.createElement("span"), { textContent: name }));
    const actRow = block("run-acts", ...names), story = note(""), film = block("run", slider, tracks, actRow);
    actRow.style.gridTemplateColumns = acts.map(([, from], n) => (acts[n + 1]?.[1] ?? steps.length) - from + "fr").join(" ");
    const signs = block("known-signs", ...["seen in the stories", "expected by the model"].map((words) => Object.assign(document.createElement("span"), { textContent: words })));
    const knows = block("known", table.node, block("known-side", signs, story, block("known-row", heading("After ", picker), bars)));
    for (const node of [head, read, knows, film]) node.setAttribute("aria-live", "off");       // or every moment would be read out while the run is replayed

    const show = () => {
      const now = steps[moment], tokens = now * atOnce, act = acts.findLastIndex(([, from]) => from <= moment);
      count.textContent = inWords(now);
      unit.textContent = now === 1 ? " step" : " steps";
      read.textContent = now ? inWords(tokens) + " tokens read, about " + inWords(Number((tokens / inStory).toPrecision(2))) + " stories' worth" : "nothing read yet";
      screen.show(wrote[moment], fits[moment]);
      screen.node.setAttribute("aria-label", "After " + stepsIn(now) + " it writes: " + wrote[moment].map(glyph).join(""));
      slider.value = moment;
      slider.setAttribute("aria-valuetext", "after " + stepsIn(now) + ", loss " + onUnseen[moment].toFixed(2));
      film.style.setProperty("--at", moment / end);
      loss.to(moment);
      pairs.to(moment);
      table.show(tables[moment]);
      table.grid.svg.setAttribute("aria-label", "What follows what " + (now ? "after " + stepsIn(now) : "before any training") + ": a row for each of the " + N + " most common tokens, and in it a light for each that could follow.");
      showRow();
      unseen.textContent = onUnseen[moment].toFixed(4);
      seen.textContent = onTraining[moment].toFixed(4);
      names.forEach((name, n) => name.classList.toggle("is-now", n === act));
      story.textContent = !now ? "No training yet: a little light everywhere, and empty rings. It writes noise."
        : moment === end ? "The light fills the rings: the model expects what the stories do. Seeing only the last token, it can learn hardly more than this." : acts[act][2];
      const other = MODELS.find(({ trained }) => trained === now && trained !== DATA.trained);
      if (other) story.append(" ", actionLink("Show this model in every part", () => {
        turnTo(other);
        choices[MODELS.indexOf(other)].focus({ preventScroll: true });     // this link is gone with the old view: the keyboard goes on at the switch, which says the same
      }));
    };

    // To a moment: on the stairs in the drawing, and here. The drawing goes first: it asks how large it is, and after show() the browser would have to work that out anew
    const go = (to) => { moment = to; replayed = true; run(); show(); };
    // The run is replayed moment by moment. In the drawing a light goes round the loop from each to the next
    const WATCH = "Watch it learn", BEAT = 460;      // ms from one moment to the next
    let coming = 0;                                  // the timer of the next moment, 0 when the run stands still
    const halt = () => { if (coming) { clearTimeout(coming); coming = 0; button.textContent = WATCH; } };
    const onward = () => {
      if (!film.isConnected) return;                 // the visitor has gone to another part
      if (moment === end) return halt();
      sendBlame(BEAT);
      go(moment + 1);
      coming = setTimeout(onward, BEAT);
    };
    const play = () => {
      button.textContent = "Stop";
      if (moment === end) go(0);
      coming = setTimeout(onward, BEAT);
    };
    const { node: buttons, buttons: [button] } = actionRow([WATCH, () => (coming ? halt() : play())]);
    slider.addEventListener("input", () => { halt(); go(Number(slider.value)); });
    const press = (e) => {                           // everything under the slider can be pressed and dragged too
      const { left, width } = tracks.getBoundingClientRect();
      halt();
      go(Math.round(clamp(((e.clientX - left) / width * AXIS.wide - AXIS.from) / AXIS.over) * end));
    };
    tracks.addEventListener("click", press);
    tracks.addEventListener("pointermove", (e) => { if (e.buttons) press(e); });
    // The first time it is replayed by itself: once half of the table can be seen, and the first light has gone round the loop
    if (!still && !replayed && moment === end) {
      const eye = new IntersectionObserver(([{ isIntersecting }]) => {
        if (!isIntersecting) return;
        eye.disconnect();
        setTimeout(() => { if (film.isConnected && !replayed) play(); }, touring() ? ROUND : 600);
      }, { threshold: 0.5 });
      eye.observe(table.node);
    }

    const gap = Math.max(...onUnseen.map((v, i) => Math.abs(v - onTraining[i]))), [often, rare] = [data.pairs[0], data.pairs.at(-1)], counts = new Map(DATA.text.alphabet);
    const more = moreAbout(
      note("The table holds the " + N + " most common tokens, the most common first. Of 100 tokens in the stories, almost " + Math.ceil(100 * ids.reduce((sum, id) => sum + (counts.get(DATA.tokenizer.tokens[id]) ?? 0), 0) / data.tokens) +
        " are one of these. A letter on the left lights up as its row comes close to that of the stories."),
      note("Each letter it writes is drawn from the row of the one before it. The luck is the same at every moment, so only the model differs. How a letter is drawn is shown in ", partLink("next"), "."),
      note("The loss says how surprised the model is by the token that really comes next. Unseen text is other stories: the model never trains on them. The wide line behind is the loss on the text it does train on. The two are never more than " + gap.toFixed(4) + " apart, so the model is not learning the stories by heart."),
      note("In the drawing, each of the " + steps.length + " moments is a stair, as high as the loss still is above the lowest this model can reach. The light stands on the one you see here."));
    box.append(block("run-head", head, ...(still ? [] : [buttons])), read,                    // without motion there is nothing to watch: the slider does it all
      heading("What it writes after ", reading('"' + DATA.text.start.slice(0, DATA.text.example) + '"')), screen.node,
      note("The brighter, the better it fits the letter before it."),
      caption("All it knows: what follows what"), note("Down: the last token. Across: the next one."), knows, film,
      note("In the stories, the second of each pair comes after the first at least " + Math.floor(100 * Math.min(...data.pairs.map((pair) => pair[3]))) + " times in 100. But " + tokenName(often[0]) + " is there " + inWords(often[2]) +
        " times and " + tokenName(rare[0]) + " only " + inWords(rare[2]) + " times: the rarer a token, the later the model learns what follows it."),
      note("After " + stepsIn(steps[end]) + " it still does not write English. More steps would hardly help: the loss is at " + onUnseen[end].toFixed(4) +
        ", and a model that sees only the last token cannot get below " + floor.toFixed(4) + ". It has to look further back. That will be the work of ", partLink("attention"), "."), more);
    pick(Math.max(ids.indexOf(exampleIds()[chosen]), 0));
    show();
  },

  next(data, box) {
    const V = DATA.tokenizer.tokens.length, MANY = 50, WRITE = "Write up to " + MANY + " more";
    if (last.temperature !== temperature) {          // softmax was changed since: the same point falls on a ruler with other pieces
      written.pop();
      drawToken(last.point);
    }

    const story = document.createElement("pre");
    story.className = "story";
    story.setAttribute("aria-live", "off");          // or every single token would be read out while the model writes
    const mark = document.createElement("mark");
    mark.textContent = DATA.text.start.slice(0, DATA.text.example);
    story.append(mark);
    const strip = ruler(V);
    const readout = cellReadout("Point at the ruler to read a piece.");
    const line = note("");

    const show = () => {
      while (story.childElementCount <= written.length - DATA.text.example) {
        const id = written[DATA.text.example + story.childElementCount - 1], span = document.createElement("span");
        span.className = id < 2 ? "is-new is-special" : "is-new";
        span.textContent = id < 2 ? glyph(id) : DATA.tokenizer.tokens[id];
        story.append(span);
      }
      story.querySelector(".is-latest")?.classList.remove("is-latest");
      story.lastElementChild.classList.add("is-latest");
      story.scrollTop = story.scrollHeight;
      strip.draw(last);
      strip.svg.setAttribute("aria-label", "The " + V + " probabilities side by side, from 0 to 1. The point fell at " + last.point.toFixed(3) + ", on " + tokenName(last.token) + ".");
      line.textContent = "The point fell at " + last.point.toFixed(3) + ", on " + tokenName(last.token) + ". Its piece takes up " + percent(last.chances[last.token]) +
        " of the ruler. It joins the text" + (isOver() ? " and closes it: the model stops writing here." : ", and the whole model runs again.");
      readout.clear();
    };

    let left = 0;                                    // how many tokens are still to come in one go
    const once = (draw) => {
      left = 0;
      draw();
      show();
      if (!still) strip.fall();
      sendArm();
    };
    const writeOn = () => {
      if (left > 0 && story.isConnected) {           // the visitor may have gone to another part
        do { drawToken(); left = isOver() ? 0 : left - 1; } while (still && left > 0);
        show();
        sendArm();
        setTimeout(writeOn, 90);
      } else {
        left = 0;
        many.textContent = WRITE;
      }
    };
    const { node: buttons, buttons: [, many] } = actionRow(["Draw the next token", () => once(drawToken)], [WRITE, () => {
      if (left > 0) { left = 0; return; }            // the button says Stop while the model writes
      left = MANY;
      many.textContent = "Stop";
      writeOn();
    }], ["Start over", () => once(() => { story.replaceChildren(mark); startOver(); })]);

    strip.svg.addEventListener("pointermove", (e) => {
      const j = strip.tokenAt(e);
      readout.show(percent(last.chances[j]), " of the ruler belongs to " + tokenName(j));
    });
    strip.svg.addEventListener("pointerleave", readout.clear);

    box.append(caption("The text so far. After the example, the model writes"), story, buttons,
      caption("The draw: the " + V + " probabilities side by side, and a random point"), strip.svg, readout.node, line,
      note("In the drawing, " + BARS + " bars stand for this ruler: the likeliest tokens and the drawn one, in the same order. The arm fetches the drawn one, even when another bar is fuller."),
      heading("Temperature: " + temperature + ", set in ", partLink("softmax")),
      note("The wider a piece, the more often the point falls on it. A lower temperature makes the widest piece wider still. Always taking that piece would send this model round in circles: it only sees the last token, so the same token would always be followed by the same one."),
      note("Drawing END stops the writing: END closes every story in the training text. " + (DATA.trained ? "After " + stepsBehind(DATA) + " of training, the model draws it almost only where a sentence ends."
        : "This model has had no training, so it writes noise and stops by chance.")),
      ...(DATA.trained && temperature >= 0.5 ? [note("From one letter to the next, what it writes looks like English. But only a few short words come out, by luck: the model sees only the last token, so it does not know how the word began.")] : []),
      verdict("model", data.checks, ([points, want]) => {
        const ids = exampleIds();
        for (const point of points) {
          ids.push(under(softmax(scoresAfter(ids), 1).chances, point));
          if (ids.at(-1) === 0) break;               // END
        }
        return String(ids.slice(DATA.text.example)) === String(want);
      }));
    show();
  },
};
