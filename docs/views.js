// What a built part shows in the panel besides its facts. VIEWS[id](data, box) fills box.

const caption = (text) => {
  const p = document.createElement("p");
  p.className = "caption";
  p.textContent = text;
  return p;
};

// the small grey line under a picture
const note = (text) => {
  const p = document.createElement("p");
  p.className = "key";
  p.textContent = text;
  return p;
};

const SHOWN = { " ": "␣", "\n": "↵" };            // characters you cannot see, drawn as symbols
const NAMED = { " ": "space", "\n": "new line" };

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

// a grid of coloured cells as one SVG; value(r, c) is the number shown in each cell
const heatGrid = (rows, cols, px, py, gutter, colour, value) => {
  const W = gutter + cols * px, H = rows * py;
  const svg = svgNode("svg", { class: "heat", viewBox: "0 0 " + W + " " + H, role: "img" });
  let paint;
  if (rows * cols > 500) {
    // A big table is one picture, with the lines between the cells drawn over it.
    // One element for each of thousands of cells makes a part slow to open on a small machine.
    const image = svgNode("image", { x: gutter, width: cols * px, height: H, preserveAspectRatio: "none" });
    let lines = "";                              // none where the cells are so thin that the lines would cover them
    for (let c = 1; px > 2 && c <= cols; c++) lines += "M" + (gutter + c * px - 0.5) + " 0V" + H;
    for (let r = 1; py > 2 && r <= rows; r++) lines += "M" + gutter + " " + (r * py - 0.5) + "H" + W;
    svg.append(image, svgNode("path", { class: "gaps", d: lines }));
    paint = () => image.setAttribute("href", tablePicture(rows, cols, colour, value));
  } else {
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

// the drop-down that lists every token; onPick gets the chosen id
const tokenPicker = (onPick) => {
  const picker = document.createElement("select");
  picker.setAttribute("aria-label", "Token");
  DATA.tokenizer.tokens.forEach((t, id) => {
    const option = document.createElement("option");
    option.value = id;
    option.textContent = (id === 0 ? "END" : id === 1 ? "unknown" : NAMED[t] || t) + " · id " + id;
    picker.appendChild(option);
  });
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
    tag.setAttribute("x", GUTTER + i * PX + PX / 2);
    tag.setAttribute("y", y(shown[i] >= 0 ? shown[i] : Math.max(0, ...shown)) - 4);      // over a bar that points down, it clears its neighbours too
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
const roundTop = (highest) => [0.02, 0.05, 0.1, 0.2, 0.5].find((top) => highest <= top) ?? 1;

// The probabilities side by side from 0 to 1, each as wide as its share, and a pointer where the random point fell.
const ruler = (count) => {
  const W = 566, TOP = 30, TALL = 26;
  const svg = svgNode("svg", { class: "ruler", viewBox: "0 0 " + W + " 74", role: "img" });
  const pieces = Array.from({ length: count }, (_, i) => svgNode("rect", { class: i % 2 ? "piece is-odd" : "piece", y: TOP, height: TALL }));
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
    let x = 0;
    pieces.forEach((piece, i) => {
      piece.setAttribute("x", x * W);
      piece.setAttribute("width", chances[i] * W);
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
const choose = (t) => {
  if (t === chosen) return;
  chosen = t;
  relight("probabilities");                      // its block shows the likeliest tokens after the picked one
};
let temperature = 1;                             // where the visitor left the slider of softmax. Everything after softmax follows it
const probabilities = () => DATA.logits.table.map((scores) => softmax(scores, temperature).chances);      // (T, V), like the scores

// ---- the model at work: it writes on from the example ----

// The model as it is today: the vector of the last token, times the weights, plus the bias. One score per token that could follow.
const scoresAfter = (ids) => {
  const vector = DATA.embedding.table[ids.at(-1)], { weight, bias } = DATA.unembedding;
  return bias.map((b, j) => vector.reduce((sum, v, c) => sum + v * weight[c][j], b));
};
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

// The same steps as the backward methods in Python, for the whole example at once.
let worked = null;                               // kept once it is worked out: nothing it depends on changes on the page
const blame = () => {
  if (worked) return worked;
  const { table } = DATA.embedding, { weight } = DATA.unembedding, ids = DATA.logits.tokens, T = ids.length;
  const sum = (a, by) => a.reduce((total, v, i) => total + v * by(i), 0);
  // the loss, (T, V): the probability, minus 1 for the token that really came, shared over the positions
  const scores = ids.map((_, t) => { const { chances, token } = answer(t); return chances.map((p, j) => (p - (j === token ? 1 : 0)) / T); });
  // the unembedding: its biases (V,), its weights (C, V), and what it passes back, (T, C)
  const columns = scores[0].map((_, j) => scores.map((row) => row[j]));
  const bias = columns.map((column) => sum(column, () => 1));
  const weights = weight.map((_, c) => columns.map((column) => sum(column, (t) => table[ids[t]][c])));
  const vectors = scores.map((row) => weight.map((out) => sum(row, (j) => out[j])));
  // the embedding, (V, C): each row gets what arrived where its token stood
  const rows = table.map((row) => row.map(() => 0));
  ids.forEach((id, t) => vectors[t].forEach((v, c) => { rows[id][c] += v; }));
  return worked = { scores, bias, weights, rows, scale: Math.max(...[weights, rows].flat(2).map(Math.abs)) };
};

// Blame as a colour: red below zero, blue above, and dark at zero, so that it stands out where it lands. The square root lets weak blame show.
const UNLIT = [24, 22, 40];
const blameColour = (v) => {
  const t = Math.sqrt(Math.min(1, Math.abs(v) / blame().scale)), end = v < 0 ? NEG : POS;
  return rgb(UNLIT.map((dark, i) => Math.round(dark + (end[i] - dark) * t)));
};

// How a probability becomes a surprise: minus its logarithm, as a curve. A dot for each token of the example, and a ring round the picked one.
const surpriseCurve = (count, noIdea) => {
  const W = 566, LEFT = 44, TOP = 16, WIDE = W - LEFT - 12, TALL = 132, MOST = 7;      // a surprise above MOST is drawn at the top
  const x = (p) => LEFT + p * WIDE, y = (s) => TOP + (1 - Math.min(s, MOST) / MOST) * TALL;
  const svg = svgNode("svg", { class: "bars curve", viewBox: "0 0 " + W + " " + (TOP + TALL + 24), role: "img" });
  const add = (tag, attrs, words) => {
    const node = svgNode(tag, attrs);
    if (words !== undefined) node.textContent = words;
    svg.append(node);
    return node;
  };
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
    tag.setAttribute("x", x(chances[picked]) + (far ? -12 : 12));
    tag.setAttribute("y", Math.max(y(-Math.log(chances[picked])) - 10, 10));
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
  vectors: () => chipGrid(DATA.vectors.table, 2, "The vectors of the example: ", "numbers", colourScale(DATA.vectors.scale)),
  logits: () => chipGrid(DATA.logits.table, 1.5, "The scores for the example: ", "scores", colourScale(DATA.logits.scale)),
  probabilities: () => chipGrid(probabilities(), 1.5, "The probabilities for the example: ", "probabilities", chanceColour),
};

// a part's name as a button that shows that part
const partLink = (id) => {
  const b = document.createElement("button");
  b.type = "button";
  b.className = "flow-link";
  b.textContent = PARTS.find((p) => p.id === id).name;
  b.addEventListener("click", () => select(id));
  return b;
};

// a caption with nodes after its text
const heading = (text, ...nodes) => {
  const p = caption(text);
  p.append(...nodes);
  return p;
};

// where a part sits in the flow: what comes in and what goes out, or who makes and who reads it
const flow = (part, box) => {
  if (part.takes && part.gives) {
    const arrow = document.createElement("div");
    arrow.className = "flow-arrow";
    arrow.setAttribute("aria-hidden", "true");
    box.append(heading("Comes in: ", partLink(part.takes)), CHIP[part.takes](), arrow,
      heading("Goes out: ", partLink(part.gives)), DATA[part.gives] ? CHIP[part.gives]() : note("Not built yet."));
  } else if (part.id === "next") {
    box.append(heading("Drawn from: ", partLink("probabilities")), heading("Goes back to: ", partLink("text")));
  } else if (part.id === "loss") {
    box.append(heading("Reads: ", partLink("probabilities")), heading("Read by: ", partLink("backprop"), DATA.backprop ? "" : " (not built yet)"));
  } else if (part.id === "backprop") {
    box.append(heading("Starts from: ", partLink("loss")), heading("Finds the blame in: ", ...part.blames.flatMap((id, i) => [i ? ", " : "", partLink(id)])),
      heading("Read by: ", partLink("optimizer"), DATA.optimizer ? "" : " (not built yet)"));
  } else if (part.kind === "data") {
    const maker = PARTS.find((p) => p.gives === part.id);
    if (maker) box.append(heading("Made by: ", partLink(maker.id)));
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
    chart.draw(values, top);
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
    caption(about), chart.svg, readout.node, caption("The five highest"), five, ...notes.map(note), line, numbers.node);
  update();
};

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
      note("Brighter means more common (log scale)."));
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

    box.append(verdict("tokenizer", data.checks, ([text, want]) => String(encode(text, tokens)) === String(want)));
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
    box.append(caption("The " + tokens.length + " tokens and their ids."), vocab);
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
      note("These numbers are random for now. Training will change them."),
      caption("Its row, pulled out"), strip.svg, line, numbers.node);
    pick(ids[chosen], chosen);
  },

  vectors(data, box) {
    const ids = data.tokens, table = data.table;
    const T = ids.length, C = table[0].length;
    const colour = colourScale(data.scale);

    const row = tokenRow(ids, (t) => pick(t));
    const grid = heatGrid(C, T, 20, 5, 0, colour, (r, c) => table[c][r]);
    grid.svg.setAttribute("aria-label", "The vectors of the first " + T + " tokens of the training text: one column per token, " +
      C + " numbers in each. Red is negative, grey is zero, blue is positive.");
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

    box.append(caption("The start of the training text: " + T + " tokens, one vector each."), row.node,
      scaleLegend(data.scale), readout.node,
      note("Each column is one token's row from the embedding table, with its " + C + " numbers running down."),
      note("These numbers are random for now. Training will change them."), line, numbers.node);
    pick(chosen);
  },

  unembedding(data, box) {
    const weight = data.weight, bias = data.bias;
    const C = weight.length, V = bias.length;
    const colour = colourScale(data.scale);
    const ids = exampleIds();
    const vectors = DATA.vectors.table, scores = DATA.logits.table;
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
    const inputStrip = strip("The numbers of the input vector, as colours.", colourScale(DATA.vectors.scale),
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

    const biasStrip = heatGrid(1, V, 6, 14, 0, colour, (r, c) => bias[c]);
    biasStrip.svg.classList.add("strip");
    biasStrip.svg.setAttribute("aria-label", "The " + V + " biases, one per token, as colours.");
    const pickBias = biasStrip.frame("picked");

    const readout = cellReadout();
    const input = () => tokenName(ids[chosen]);
    const name = (j) => tokenName(j) + " (token " + j + ")";
    // every grid and strip says what its number is; the last argument is whether a click picks the token to score
    const wire = (g, read, clickable) => pointAt(g, readout, read, clickable && ((r, c) => { scored = c; update(); }));
    wire(inputStrip, (r, c) => readout.show(vectors[chosen][c],
      " is number " + (c + 1) + " of " + C + " in the vector of " + input()));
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
      inputNote.textContent = "The vector of " + input() + ", " + C + " numbers:";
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
      note("The legend is for the weights and the biases. The products and the scores are numbers of another size, so each is coloured on its own scale."),
      note("These weights are random for now" + (bias.every((b) => b === 0) ? " and every bias is zero" : "") +
        ". Training will change them."),
      numbers.node);
    update();
  },

  logits(data, box) {
    const V = data.table[0].length;
    barsPerToken(data.table, box, {
      chart: barChart(V, -data.scale, data.scale, (v) => signed(v, 3)), top: data.scale,
      one: "score", many: "scores", write: (v) => signed(v, 4),
      about: "The " + V + " scores that come out, one per token that could follow.",
      notes: ["Each bar is one token that could come next, in the order of the ids. A higher score means the model finds it more likely.",
        "These scores come from random weights for now. Training will change them."],
    });
  },

  softmax(data, box) {
    const { table: scores, tokens: ids, scale } = DATA.logits;
    const V = scores[0].length, FOLLOWED = 5;        // how many tokens the table takes through the steps

    const row = tokenRow(ids, (t) => { choose(t); update(); });

    // the slider moves in powers of ten, so that the tiny temperatures get as much room as the large ones
    const slider = document.createElement("input");
    slider.type = "range";
    slider.min = -3;
    slider.max = 0.3;
    slider.step = 0.01;
    slider.value = Math.log10(temperature);
    slider.setAttribute("aria-label", "Temperature");
    const reading = document.createElement("b");
    const ends = document.createElement("div");
    ends.className = "range-ends";
    for (const text of ["plays it safe", "adventurous"]) {
      const span = document.createElement("span");
      span.textContent = text;
      ends.appendChild(span);
    }
    slider.addEventListener("input", () => {
      temperature = Number((10 ** slider.value).toPrecision(2));
      update();
    });
    slider.addEventListener("change", () => {                             // the rest of the page follows once the slider is let go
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
      note("The scores come from random weights for now, so at temperature 1 every token gets about the same. Training will change that."),
      verdict("softmax", data.checks, ([t, warmth, want]) => softmax(scores[t], warmth).chances.every((p, j) => Math.abs(p - want[j]) < 1e-6)));
    update();
  },

  probabilities(data, box) {
    const table = probabilities(), V = table[0].length;
    if (temperature !== 1) box.append(heading("At temperature " + temperature + ", set in ", partLink("softmax")));
    barsPerToken(table, box, {
      chart: chanceChart(V, 1 / V), top: roundTop(Math.max(...table.flat())),
      one: "probability", many: "probabilities", write: percent,
      about: "The " + V + " probabilities, one per token that could follow. Together they make 100%.",
      notes: ["The dashed line is one in " + V + ", what every token would get if the model had no idea.",
        "The five bars of glass above are these five, the likeliest in front. The fullest one is the highest of them, not 100%.",
        "This all comes from random weights for now" + (temperature === 1 ? ", so everything is about equally likely" : "") + ". Training will change that."],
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
      note("Training has one aim: to bring this number down. Our model sees only the last token for now, so over the whole text it cannot get below " + data.levels.at(-1)[1].toFixed(3) + "."),
      ...(temperature === 1 ? [] : [note("The loss is always measured at temperature 1, so nothing here follows the slider in softmax.")]),
      note("In the drawing, the outlined bar is the token that really came. The block of the loss holds a strand for each of the " + T + " surprises, and their average."),
      verdict("loss", data.checks, ([seen, came, want]) =>
        Math.abs(seen.reduce((sum, id, t) => sum + surpriseAt(scoresAfter([id]), came[t]), 0) / seen.length - want) < 1e-4));
    update();
  },

  backprop(data, box) {
    const ids = DATA.logits.tokens, T = ids.length, { scores, bias, weights, rows, scale } = blame(), V = bias.length, C = weights.length;
    const small = (v) => signed(v, 2), write = (v) => signed(v, 5), lowest = (values) => -roundTop(-Math.min(...values));

    const again = document.createElement("button"), buttons = document.createElement("div");
    buttons.className = "actions";
    again.type = "button";
    again.textContent = "Send the blame back again";
    again.addEventListener("click", sendBlame);
    buttons.append(again);

    const row = tokenRow(ids, (t) => { choose(t); update(); });
    const line = note("");
    const all = scores.flat();
    const chart = barChart(V, lowest(all), Math.max(0.01, ...all), small), said = cellReadout("Point at a bar to read its blame.", 5);
    pointAt(chart, said, (j) => said.show(scores[chosen][j], " is the blame on the score of " + tokenName(j)));

    // the biases and, column for column under them, the weights
    const biases = barChart(V, lowest(bias), roundTop(Math.max(...bias)), small);
    const grid = heatGrid(C, V, 6, 4, 44, blameColour, (r, c) => weights[r][c]);
    const read = cellReadout("Point at a bar or a cell to read its blame.", 5);
    const came = (j) => ids.filter((_, t) => DATA.loss.targets[t] === j).length;
    pointAt(biases, read, (j) => read.show(bias[j], " is the blame on the bias of " + tokenName(j) + ". It came " + (came(j) || "no") + (came(j) === 1 ? " time" : " times")));
    pointAt(grid, read, (r, c) => read.show(weights[r][c], " is the blame on weight " + (r + 1) + " of " + C + " for " + tokenName(c)));
    biases.draw(bias);
    const most = bias.indexOf(Math.min(...bias));
    biases.label(most, glyph(most));
    biases.svg.setAttribute("aria-label", "The blame on the " + V + " biases. The strongest is " + write(bias[most]) + " for " + tokenName(most) + ".");
    grid.svg.setAttribute("aria-label", "Heatmap of the blame on the unembedding weights: " + V + " columns, one per token, and " + C + " numbers in each. Red is negative, dark is zero, blue is positive.");

    const used = [...new Set(ids)];
    const table = heatGrid(V, C, 8, 4, 54, blameColour, (r, c) => rows[r][c]);
    for (const id of used) table.svg.append(svgNode("rect", { class: "used", x: 48, y: id * 4, width: 3, height: 3 }));
    table.svg.setAttribute("aria-label", "Heatmap of the blame on the embedding table: " + V + " rows, one per token. Only " + used.length + " rows are not zero.");
    const told = cellReadout("Point at a cell to read its blame.", 5);
    pointAt(table, told, (r, c) => used.includes(r) ? told.show(rows[r][c], " is the blame on number " + (c + 1) + " of " + C + " in the row of " + tokenName(r))
      : told.show("0", ": " + tokenName(r) + " is not in the example, so its row gets no blame"));

    const update = () => {
      const blamed = scores[chosen], token = DATA.loss.targets[chosen], other = -blamed[token] / (V - 1);
      row.mark(chosen);
      chart.draw(blamed);
      chart.label(token, glyph(token));
      chart.svg.setAttribute("aria-label", "The blame on the " + V + " scores after " + tokenName(ids[chosen]) + ": " + write(blamed[token]) + " for " + tokenName(token) + ", the token that really came, and a little above zero for all others.");
      line.textContent = "After " + tokenName(ids[chosen]) + " (token " + (chosen + 1) + " of " + T + ") really came " + tokenName(token) + ". Its score gets " + write(blamed[token]) +
        ", and each of the other " + (V - 1) + " gets about " + write(other) + ". Together they make 0.";
      said.clear();
    };

    const [before, after] = data.step;
    if (!still) box.append(buttons);                 // without motion there is nothing to send again
    box.append(caption("The start of the training text. Pick a token to see the blame on its scores."), row.node, line,
      caption("The blame on its " + V + " scores. Red: raise me and the loss goes down. Blue: lower me."), chart.svg, said.node,
      caption("The unembedding: the blame on its " + V + " biases. All " + T + " charts like the one above, added up."), biases.svg,
      caption("and on its " + (C * V).toLocaleString("en-US") + " weights, each column under the bias of the same token"), grid.svg, read.node,
      caption("The embedding: the blame on its table, one row per token"), table.svg, scaleLegend(scale, 4, blameColour), told.node,
      note("The marks on the left are the " + used.length + " different tokens of the example. The other " + (V - used.length) + " rows had no part in the loss, so they get no blame. The legend is for both tables."),
      note("In the drawing, the blocks of the unembedding and the embedding show this blame instead of their weights. A strand stands for a small patch of the table, and shows the strongest blame in it."),
      note("Nothing has moved yet. One step against all this blame would take the loss on the example from " + before.toFixed(4) + " to " + after.toFixed(4) + ". Taking such steps is the work of the optimizer."),
      verdict("backprop", data.checks, ([what, place, want]) => {
        const mine = { bias: () => bias, weights: () => weights.map((r) => r[place]), rows: () => rows[place] }[what]();
        return mine.length === want.length && mine.every((v, i) => Math.abs(v - want[i]) < 2e-5);
      }));
    update();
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

    const buttons = document.createElement("div");
    buttons.className = "actions";
    const button = (text, onClick) => {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = text;
      b.addEventListener("click", onClick);
      buttons.append(b);
      return b;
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
    button("Draw the next token", () => once(drawToken));
    const many = button(WRITE, () => {
      if (left > 0) { left = 0; return; }            // the button says Stop while the model writes
      left = MANY;
      many.textContent = "Stop";
      writeOn();
    });
    button("Start over", () => once(() => { story.replaceChildren(mark); startOver(); }));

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
      note("Drawing END stops the writing: END closes every story in the training text. The weights are random for now, so this model writes noise and stops by chance. After training, this same loop will write stories."),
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
