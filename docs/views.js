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
const percent = (p) => (p > 0 && p < 0.00005 ? "<0.01%" : p < 1 && p > 0.99995 ? ">99.99%" : (p * 100).toFixed(2) + "%");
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
const numberList = (noun = "numbers") => {
  const node = document.createElement("details");
  node.className = "numbers";
  const summary = document.createElement("summary");
  const list = document.createElement("ol");
  node.append(summary, list);
  const fill = (values, labels) => {
    summary.textContent = "Show the " + values.length + " " + noun;
    list.replaceChildren(...values.map((v, i) => {
      const li = document.createElement("li");
      li.textContent = (labels ? labels[i] + " " : "") + (typeof v === "string" ? v : signed(v));
      return li;
    }));
  };
  return { node, fill };
};

// the drop-down that lists every token with its id, or only the tokens of `some`; onPick gets the chosen id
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
    b.setAttribute("aria-label", tokenName(id) + " at place " + t);
    b.addEventListener("click", () => onPick(t));
    return b;
  });
  node.append(...buttons);
  // with the keyboard on a token, left and right go along the text
  node.addEventListener("keydown", (e) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key], next = step && buttons.includes(e.target) && buttons[buttons.indexOf(e.target) + step];
    if (!step) return;
    e.preventDefault();
    e.stopPropagation();                         // elsewhere on the page they lead to the next part
    if (next) { next.focus({ preventScroll: true }); next.click(); }
  });
  // on a phone the row is wider than the screen: it fades out where there is more of it
  const fade = () => { node.classList.toggle("has-before", node.scrollLeft > 2); node.classList.toggle("has-after", node.scrollLeft + node.clientWidth < node.scrollWidth - 2); };
  node.addEventListener("scroll", fade, { passive: true });
  const mark = (t) => {
    buttons.forEach((b, i) => {
      b.className = ids[i] === ids[t] ? (i === t ? "is-same is-picked" : "is-same") : "";
      b.setAttribute("aria-pressed", i === t);
    });
    if (t < 0 || !narrow.matches || node.matches(".looks, .blamed-row")) return;      // none is picked, or the whole row is in sight anyway: to measure it makes the browser lay the page out at once
    // on a phone any other row is wider than the screen: the picked token comes into sight
    const row = node.getBoundingClientRect(), { left, right } = buttons[t].getBoundingClientRect();
    if (left < row.left || right > row.right) node.scrollLeft += (left + right - row.left - row.right) / 2;
    fade();
  };
  return { node, mark };
};

// One row of a list of bars: a sign, a bar as wide as its share of the widest there can be, and its value in words.
const meterRow = (sign, share, words) => {
  const li = document.createElement("li"), [letter, meter, value] = ["b", "span", "i"].map((tag) => li.appendChild(document.createElement(tag)));
  letter.textContent = sign;
  meter.className = "meter";
  meter.style.width = Math.max(0, share * 100) + "%";
  value.textContent = words;
  return li;
};

// Of the example up to one of its tokens, the word it is in, so far: a space belongs to the word before it.
const wordTo = (t) => { const text = DATA.text.start.slice(0, t + 1); return text.slice(text.trimEnd().lastIndexOf(" ") + 1); };
// The same token at its other places: a button for each, with the word it is in so far and what say(t) adds. For a token that stands only once there is nothing.
const elsewhere = (say, onPick) => {
  const node = block("elsewhere");
  let shown = -1;
  const mark = () => {
    const ids = exampleIds(), places = ids.flatMap((id, t) => (id === ids[chosen] ? [t] : []));
    if (shown !== ids[chosen]) node.replaceChildren(...(places.length < 2 ? [] : places.map((t) => {
      const letters = Array.from(wordTo(t), (ch) => SHOWN[ch] || ch), b = document.createElement("button"), letter = document.createElement("b");
      b.type = "button";
      letter.textContent = letters.pop();
      b.append(letters.join(""), letter, " " + say(t));
      b.setAttribute("aria-label", tokenName(ids[t]) + " at place " + t + ": " + say(t).replace("→", "then"));
      b.addEventListener("click", () => onPick(t));
      return b;
    })));
    shown = ids[chosen];
    if (places.length > 1) [...node.children].forEach((b, n) => b.setAttribute("aria-pressed", places[n] === chosen));
    return places.length;
  };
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
    b.addEventListener("click", () => { b.style.minWidth = b.offsetWidth + "px"; onClick(); });      // its words may change now: it keeps its width, or the next button would slide under the pointer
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
// the example up to one of its tokens, in quotes: what the model has read when it looks for the next one
const soFar = (t) => '"' + DATA.text.start.slice(0, t + 1) + '"';

// Which token of the example the visitor last picked, the same in every view. At first it is the "e" of "the": it stands in the example four times, and here several words are still open, such as the, there, they
let chosen = typeof DATA === "undefined" ? 0 : DATA.text.start.indexOf("there") + 2;
const choose = (t) => {
  if (t === chosen) return;
  chosen = t;
  relight("probabilities", "mlp", "attention");  // their blocks show what goes on at the picked token: the likeliest next ones, the neurons it sets off, where it looks
};
// the largest number of a table, whatever its sign
const largest = (rows) => rows.reduce((most, row) => row.reduce((m, v) => Math.max(m, Math.abs(v)), most), 0);
// The three pictures of the vectors of the example: 0 as they go in, 1 once attention has added to them, 2 once the MLP has added to that too. The first and the last are the two sheets on the plate.
// The colours mean the same in all three, so one can see the numbers grow: see reach()
const sheet = (nth) => [DATA.vectors.table, DATA.vectors.attended, DATA.vectors.after][nth];
let temperature = 1;                             // where the visitor left the slider of softmax. Everything after softmax follows it
const probabilities = () => DATA.logits.table.map((scores) => softmax(scores, temperature).chances);      // (T, V), like the scores

// ---- the model at work: it reads a text, and writes on from the example ----

// The sixteen tables of a model, under the names they have in the data. A copy, made once for each model: all its rows are of the kind of array that is fastest to add up.
const copyRows = (rows) => rows.map((row) => Float64Array.from(row)), copyLayer = ({ weight, bias }) => ({ weight: copyRows(weight), bias: Float64Array.from(bias) });
const copyOf = ({ embedding, position, attention: { query, key, value, out }, mlp, unembedding }) => ({
  embedding: { table: copyRows(embedding.table) }, position: { table: copyRows(position.table) },
  attention: { query: copyLayer(query), key: copyLayer(key), value: copyLayer(value), out: copyLayer(out) },
  mlp: { hidden: copyLayer(mlp.hidden), out: copyLayer(mlp.out) }, unembedding: copyLayer(unembedding) });
// All sixteen side by side, each as its rows, in the order of GPT.parameters in Python. The biases of a layer are a table of one row
const tablesIn = ({ embedding, position, attention: { query, key, value, out }, mlp, unembedding }) =>
  [embedding.table, position.table, ...[query, key, value, out, mlp.hidden, mlp.out, unembedding].flatMap(({ weight, bias }) => [weight, [bias]])];
const madeFast = new Map();
const modelOf = (data) => {
  if (!madeFast.has(data.trained)) madeFast.set(data.trained, copyOf(data));
  return madeFast.get(data.trained);
};
const onShow = () => modelOf(DATA);              // the model on show, whichever that is

// The loops that nearly all of the work goes through, so they are kept plain, and what goes in are always rows of that same kind. Adds a row of numbers, times something, to a sum.
const addRow = (sum, times, row) => { for (let i = 0; i < row.length; i++) sum[i] += times * row[i]; };
// Two rows multiplied number by number, and added up.
const timesRow = (a, b) => { let sum = 0; for (let i = 0; i < a.length; i++) sum += a[i] * b[i]; return sum; };
// On the way back: the blame that a row of weights passes on, while the blame on those weights themselves, what came in times the blame, is noted.
const passBack = (row, blamed, came, noted) => {
  let sum = 0;
  for (let i = 0; i < row.length; i++) { sum += row[i] * blamed[i]; noted[i] += came * blamed[i]; }
  return sum;
};
const plus = (a, b) => { const sum = a.slice(); addRow(sum, 1, b); return sum; };
// What a layer makes of a vector, like Linear.forward in Python: each number that comes in times its row of weights, all added up, plus the biases. A 0 adds nothing, so it is passed over.
const through = (x, { weight, bias }) => {
  const made = bias.slice();
  for (let c = 0; c < x.length; c++) if (x[c]) addRow(made, x[c], weight[c]);
  return made;
};
// The numbers of a query, a key, a value or a mix shared out among the heads of attention: the first few are those of head 0, the next as many those of head 1, and so on. These are the numbers
// themselves, not copies: what is added to a part is added to the row.
const HEADS = typeof DATA === "undefined" ? 1 : DATA.attention.shares.length;
const sharedOut = (row) => Array.from({ length: HEADS }, (_, h) => row.subarray(h * row.length / HEADS, (h + 1) * row.length / HEADS));
// A neuron that gets more than 0 fires, any other stays silent.
const fires = (got) => { const fired = new Float64Array(got.length); for (let j = 0; j < got.length; j++) if (got[j] > 0) fired[j] = got[j]; return fired; };

// The next token of a text through the model, like GPT.forward in Python. text: what was read before it, one entry like this for each token. A token never looks ahead, so nothing in there changes.
// x: the row of the token plus the row of its place. query, key, value: what it looks for, what it offers, what it has to say. queries, keys, values: the part of each head of these. match: for each head,
// how well its part of the query goes with that of the key of each token so far, itself last. shares: the same, made to add up to 1. mix: that much of the value of each token, each head in its own part.
// attended: the vector once attention has added to it. got: what each neuron makes of that. after: the vector once the MLP has added to it too. scores: one per token that could follow.
const readOn = (text, id, { embedding, position, attention, mlp, unembedding }) => {
  const x = plus(embedding.table[id], position.table[text.length]), [query, key, value] = ["query", "key", "value"].map((name) => through(x, attention[name]));
  const [queries, keys, values] = [query, key, value].map(sharedOut), seen = [...text, { keys, values }], mix = new Float64Array(x.length);
  const heads = sharedOut(mix).map((part, h) => {
    const match = seen.map((one) => timesRow(queries[h], one.keys[h]) / Math.sqrt(part.length)), { chances: shares } = softmax(match, 1);
    seen.forEach((one, s) => addRow(part, shares[s], one.values[h]));
    return { match, shares };
  });
  const attended = plus(x, through(mix, attention.out)), got = through(attended, mlp.hidden), after = plus(attended, through(fires(got), mlp.out));
  return { id, x, query, key, value, queries, keys, values, match: heads.map(({ match }) => match), shares: heads.map(({ shares }) => shares), mix, attended, got, after, scores: Array.from(through(after, unembedding)) };
};
const readText = (ids, model, text = []) => { for (const id of ids) text.push(readOn(text, id, model)); return text; };
// The heads of attention the visitor has switched off in its part. Only that part and its block follow it, everything else shows the whole model. It ends with the visit, see attention() and putOnShow()
const silent = new Set();
// A model with some heads of attention switched off: what they bring back leads nowhere.
const without = (model, off) => {
  const { out } = model.attention, nothing = new Float64Array(out.bias.length);
  return { ...model, attention: { ...model.attention, out: { ...out, weight: out.weight.map((row, j) => (off.has(Math.floor(j * HEADS / out.weight.length)) ? nothing : row)) } } };
};
// Where the tokens of a text that was read look: a table for each head, and in it a row for each token with its share of itself and of every token before it.
const looksOf = (text) => Array.from({ length: HEADS }, (_, h) => text.map(({ shares }) => shares[h]));
// The example as the model on show reads it. Kept until the other model comes, see putOnShow
let exampleRead = null;
const example = () => exampleRead ??= readText(exampleIds(), onShow());

// Reads a text for the scores after it, a token at each yield. `text` is what has been read of it already, and is read on. Like GPT.generate, the model reads no more tokens than it has places for: the
// latest. Once there are more, each new one moves all the others one place on, so nothing that was read holds any longer. text.from: where in the whole text it begins. Once it begins elsewhere,
// another reading has taken over, and this one ends.
const readingOn = function* (ids, text) {
  const model = onShow(), all = ids.length, from = Math.max(0, all - model.position.table.length);
  text.length = from === (text.from ?? 0) ? Math.min(text.length, all - from) : 0;
  text.from = from;
  while (text.from === from && text.length < all - from) { text.push(readOn(text, ids[from + text.length], model)); yield; }
};
const scoresAfter = (ids, text = []) => { for (const token of readingOn(ids, text)); return text.at(-1).scores; };
// the places of a list of numbers, that of the largest first
const ranked = (values) => values.map((_, i) => i).sort((a, b) => values[b] - values[a]);
// the token under a point from 0 to 1, when the probabilities lie side by side on a ruler of that length
const under = (chances, point) => {
  let edge = 0;
  const j = chances.findIndex((p) => (edge += p) > point);
  return j < 0 ? chances.length - 1 : j;         // rounding can leave the last edge a hair below 1
};
let written = [];                                // the example and every token drawn after it
let readSoFar = [];                              // as much of it as the model on show has read, see scoresAfter()
let last = null;                                 // the last draw: its probabilities, its random point, the token under it, the temperature
const BARS = 5;                                  // how many tokens stand as bars of glass in the drawing
// the bars when one token matters: that token and the likeliest others, in the order they have on the ruler
const barsFor = (chances, token) =>
  chances.map((_, id) => id).sort((a, b) => (b === token) - (a === token) || chances[b] - chances[a]).slice(0, BARS).sort((a, b) => a - b);
const drawToken = (point = Math.random()) => {
  const chances = softmax(scoresAfter(written, readSoFar), temperature).chances, token = under(chances, point);
  last = { chances, point, token, temperature, bars: barsFor(chances, token) };      // the bars are those the arm chooses from
  written.push(token);
};
// Does some work in slices, a few ms in each frame, so that nothing has to wait for it. It stops once `node` has left the page. each: what to do after every slice. done: what to do with what comes out in the end.
const inSlices = (work, node, done = () => {}, each = () => {}) => {
  const t0 = performance.now();
  let slice;
  do slice = work.next(); while (!slice.done && performance.now() - t0 < 4);
  each();
  if (slice.done) done(slice.value); else requestAnimationFrame(() => node.isConnected && inSlices(work, node, done, each));
};
const isOver = (draw = last) => draw.token === 0;   // END was drawn: the text is over, so the model stops, like GPT.generate
const startOver = (point) => { written = exampleIds(); readSoFar = example().slice(); drawToken(point); };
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

// Back through a layer, like Linear.backward in Python, for one vector that came in. The blame on what went out is noted on the biases and the weights. Given back is the blame on what came in.
// neurons: what came in were neurons. One that stayed silent comes in as 0: it did nothing, so it gets none, and is passed over.
const backThrough = ({ weight }, noted, came, blamed, neurons = false) => {
  const back = new Float64Array(came.length);
  addRow(noted.bias, 1, blamed);
  for (let c = 0; c < came.length; c++) if (came[c] || !neurons) back[c] = passBack(weight[c], blamed, came[c], noted.weight[c]);
  return back;
};
// how long a blame is, all the tables it is given together: the root of the sum of its squares
const lengthOf = (tables) => Math.sqrt(tables.flat().reduce((sum, row) => sum + timesRow(row, row), 0));

// The same steps as the backward methods in Python, for the whole example. What is found has the shape of the model: a blame for each of its numbers. With it come the loss, the length of all this blame,
// and for each token of the example the chances it leads to and the blame on its scores. looks: the blame on where each head looked, on how well a query matched each token so far, laid out like looksOf().
const blameOf = (model) => {
  const { attention, mlp, unembedding } = model, text = readText(DATA.logits.tokens, model), T = text.length, found = { ...copyOf(model), loss: 0, chances: [], scores: [] };
  for (const row of tablesIn(found).flat()) row.fill(0);
  const onAttended = text.map(({ attended, got, after, scores }, t) => {
    const right = DATA.loss.targets[t], { moved, total, chances } = softmax(scores, 1);
    found.loss += (Math.log(total) - moved[right]) / T;                                       // its surprise at the token that really came
    found.chances[t] = chances;
    found.scores[t] = chances.map((p, j) => (p - (j === right ? 1 : 0)) / T);                 // the loss: the probability, minus 1 for the token that came, shared over the places
    const onAfter = backThrough(unembedding, found.unembedding, after, Float64Array.from(found.scores[t])), onNeurons = backThrough(mlp.out, found.mlp.out, fires(got), onAfter, true);
    return plus(onAfter, backThrough(mlp.hidden, found.mlp.hidden, attended, onNeurons));     // the add sent the vector two ways, straight on and through the neurons, so its blame comes back two ways
  });
  // attention: what each token took leads back to those it looked at
  const on = Object.fromEntries(["query", "key", "value"].map((name) => [name, text.map(({ x }) => new Float64Array(x.length))])), [onQueries, onKeys, onValues] = [on.query, on.key, on.value].map((rows) => rows.map(sharedOut));
  const onMixes = text.map(({ mix }, t) => sharedOut(backThrough(attention.out, found.attention.out, mix, onAttended[t])));
  found.looks = looksOf(text).map((table, h) => table.map((shares, t) => {                    // each head for itself, on its own part of the numbers
    const onMix = onMixes[t][h], root = Math.sqrt(onMix.length), onShares = shares.map((_, s) => timesRow(onMix, text[s].values[h])), average = timesRow(shares, onShares);
    return shares.map((share, s) => {
      const onMatch = share * (onShares[s] - average);                                        // the shares of a token add up to 1: a better match takes from all the others
      addRow(onValues[s][h], share, onMix);
      addRow(onQueries[t][h], onMatch / root, text[s].keys[h]);
      addRow(onKeys[s][h], onMatch / root, text[t].queries[h]);
      return onMatch;
    });
  }));
  text.forEach(({ id, x }, t) => {                                                            // straight back again, and through query, key and value. It all ends in the row of the token and the row of its place
    const back = ["query", "key", "value"].reduce((sum, name) => plus(sum, backThrough(attention[name], found.attention[name], x, on[name][t])), onAttended[t]);
    addRow(found.embedding.table[id], 1, back);
    addRow(found.position.table[t], 1, back);
  });
  found.length = lengthOf(tablesIn(found));
  return found;
};
// The blame on the model on show, with the strongest blame on any of its numbers as `scale`, and `glare`: the blame on a look that is drawn in full light. That is the strongest there is, but where next to
// nothing arrives, as before training, it must not shine: there it is a tenth of the scale. Kept until the other model comes, see putOnShow
let worked = null;
const blame = () => {
  if (worked) return worked;
  worked = blameOf(onShow());
  worked.scale = Math.max(...tablesIn(worked).map(largest));
  worked.glare = Math.max(...worked.looks.map(largest), worked.scale / 10);
  return worked;
};
// how long the blame on each part with numbers to learn is, all its tables together. The numbers say which of the sixteen are its own, see tablesIn()
const blameOnParts = () => Object.fromEntries(Object.entries({ unembedding: [14, 16], mlp: [10, 14], attention: [2, 10], position: [1, 2], embedding: [0, 1] }).map(([id, own]) => [id, lengthOf(tablesIn(blame()).slice(...own))]));
let blamedPart = null;                           // the part whose blame the visitor picked. Before that it is the one that gets the most

// ---- the optimizer: a copy of the model that takes real steps on the example ----

const BLOWN = 1e6;                               // a copy with a loss this high is given up: the steps were too big
let stepSize = 0.1;                              // where the visitor left the slider of the optimizer
let compared = false;                            // and the switch under it: whether a copy that takes the same steps with no cap is shown too
let practice = null;                             // the copy, see learner(). Its twin takes the same steps with no cap, as soon as the two are compared
// One step, like clip_grad_norm and then SGD.step in Python: a blame longer than the cap is shortened to it, and every number moves by the step size times its blame, the other way.
const stepOn = (model, found, size, cap) => {
  const rows = tablesIn(model).flat(), blamed = tablesIn(found).flat(), far = size * Math.min(1, cap / found.length);
  rows.forEach((row, r) => addRow(row, -far, blamed[r]));
};
// A copy that learns: its tables, its blame now, the sizes of the steps it has taken, and at the start and after each of them the loss and the length of the blame.
const learner = (cap) => ({ model: copyOf(onShow()), cap, now: blame(), taken: 0, sizes: [], path: [blame().loss], lengths: [blame().length] });
const isBlown = ({ now }) => !(now.loss < BLOWN);
const startPractice = () => { practice = { ...learner(DATA.optimizer.cap), twin: learner(Infinity) }; };
const takeStep = (one, size) => {
  stepOn(one.model, one.now, size, one.cap);
  one.now = blameOf(one.model);
  one.taken++;
  one.sizes.push(size);
  one.path.push(one.now.loss);
  one.lengths.push(one.now.length);
};
// The loss on the example before and after each of some steps of one size, from the model on show, with the cap or without it. Kept too: for one model the answer is always the same.
// trying() works it out in slices, a step at each yield, for a view that does not want to wait for it.
const lossesAfter = new Map();
const trying = function* (size, steps, cap) {
  const key = size + " " + steps + " " + cap;
  if (!lossesAfter.has(key)) {
    const model = copyOf(onShow()), path = [blame().loss];
    let found = blame();
    for (let n = 1; n <= steps; n++) { stepOn(model, found, size, cap); if (n < steps) { found = blameOf(model); path.push(found.loss); yield; } }
    lossesAfter.set(key, [...path, lossOn(model)]);
  }
  return lossesAfter.get(key);
};
const lossOn = (model) => readText(DATA.logits.tokens, model).reduce((sum, { scores }, t, text) => sum + surpriseAt(scores, DATA.loss.targets[t]) / text.length, 0);      // the loss of a model on the example
const lossAfter = (...asked) => {
  const work = trying(...asked);
  let slice;
  do slice = work.next(); while (!slice.done);
  return slice.value.at(-1);
};

// ---- the neurons: where they lie ----

// What a neuron must get to be at full light: half of the most that any gets on the example. Few come near that.
const fullLight = () => Math.max(...example().map(({ got }) => Math.max(...got))) / 2;
// a row of numbers less their average, and then as long as 1: two such rows, multiplied and added up, say how well they go together
const evened = (row) => {
  const mean = row.reduce((sum, v) => sum + v, 0) / row.length, off = row.map((v) => v - mean), size = Math.hypot(...off) || 1;
  return off.map((v) => v / size);
};

// Which neuron lies where in the pictures: ACROSS in a row, and as many rows. The neurons of a layer have no order, so here those that fire at the same places of the stories lie side by side:
// then a token lights up patches. The places are those of the trained model for both models, so on the switch every neuron stays where it is.
// Found by swapping. Two neurons trade places if both together come to lie among more of their likes, and now and then, ever less often, also if they do not, or it would get stuck.
// The luck is always the same, so the places are too. It is work for a small machine, so it is done in slices, one at each yield: see lightUp() in scene.js.
const ACROSS = 16;
let laid = null;
const laying = (function* () {
  const model = modelOf(MODELS.at(-1) ?? DATA), N = ACROSS * ACROSS, text = [];
  for (const id of encode(DATA.text.start, DATA.tokenizer.tokens).slice(0, model.position.table.length)) if (readText([id], model, text).length % 8 === 0) yield;       // the start of the stories, as much as the model can read at once
  const seen = text.map(({ got }) => fires(got));
  // the likeness of every two neurons: how well what they do goes together over that text
  const does = Array.from({ length: N }, (_, j) => evened(Float64Array.from(seen, (got) => got[j])));
  yield;
  const likes = [];
  for (const a of does) if (likes.push(Float64Array.from(does, (b) => timesRow(a, b))) % 32 === 0) yield;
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
// How well each letter the model wrote at one of these moments fits the text before it, the example first: 1 for the one the trained model finds likeliest there, 0.5 for one half as likely. It is always
// the trained model that judges, so this never changes and is kept. fitting() works it out in slices, a few letters at each yield.
const fits = [];
const fitting = function* (nth) {
  const judge = modelOf(MODELS.at(-1) ?? DATA), text = readText(exampleIds(), judge), found = [];
  for (const id of DATA.training.moments[nth][3]) {
    const { chances } = softmax(text.at(-1).scores, 1);
    found.push(chances[id] / Math.max(...chances));
    text.push(readOn(text, id, judge));
    if (found.length % 6 === 0) yield;
  }
  fits[nth] = found;
};
const fitsAt = (nth) => { if (!fits[nth]) for (const slice of fitting(nth)); return fits[nth]; };
// The shares of attention at each moment, and the tables of what follows what, come as one character for each share or chance. Its place among these, from 0 to 1, is the square root.
const LEVELS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-_";
const rootOf = (letter) => LEVELS.indexOf(letter) / (LEVELS.length - 1), shareOf = (letter) => rootOf(letter) ** 2;

// Puts one of the two models on show. Whatever was worked out from the numbers of the other one, and kept, must go here.
// What the visitor chose stays: the token, the temperature, the step size.
const putOnShow = (model) => {
  Object.assign(DATA, model);
  worked = practice = exampleRead = null;
  silent.clear();
  moment = ownMoment();
  if (active?.id === "training") replayed = true;       // the switch is a way through the run too
  lossesAfter.clear();
  startOver(DATA.next.checks[0][0][0]);
};

// The way across in the charts of the optimizer and of the training run: how wide the picture is, where it starts, and how far it goes. See .run in the stylesheet too.
const AXIS = { wide: 566, from: 44, over: 510 };
// The charts of the optimizer. All have the same width and the same way across, from 0 to 1. What belongs to the steps with no cap lies behind the rest, wide and violet.
const stepsChart = (H, draw) => {
  const { wide: W, from: LEFT } = AXIS, WIDE = AXIS.over, svg = svgNode("svg", { class: "bars curve steps-curve", viewBox: "0 0 " + W + " " + H, role: "img", style: "cursor: auto" }), add = drawOn(svg);      // nothing to point at here
  // two shapes of a kind, the one with no cap and the other. The first in the list lies on top, so it is made last
  const pair = (shape, name, small = {}, large = {}) => [add(shape, { class: name + " is-twin", ...small }), add(shape, { class: name, ...large })].reverse();
  // the size of the letters, larger on a phone. To read it makes the browser work out all styles at once, so it is read again only when the chart has got another width: then it is drawn anew
  let em = 0, last = null;
  new ResizeObserver(() => { em = 0; if (last && svg.isConnected) redraw(...last); }).observe(svg);
  const redraw = (...what) => {
    last = what;
    em ||= parseFloat(getComputedStyle(svg.querySelector(".bar-label")).fontSize);
    svg.classList.toggle("is-compared", what.length > 2);
    draw(em, ...what);
  };
  // the words under the way across: [how far, the words]
  const across = add("g", {}), ticks = (list, foot) => across.replaceChildren(...list.map(([x, text]) => {
    const tick = svgNode("text", { class: "tick", x: LEFT + x * WIDE, y: foot + em + 3, style: "text-anchor: " + (x < 1 ? "middle" : "end") });     // the last one ends at the edge
    tick.textContent = text;
    return tick;
  }));
  // The words beside one or two spots: on the right of each, or on the left where there is no room, or where the line climbs there: climbs(n, x) says whether it does. A little higher than the spot, so that
  // a line which comes in from the left does not run through them. Where two would lie on each other they make room, up and down.
  const say = (tags, spots, words, foot, climbs = () => false) => {
    if (words[0] === words[1] && String(spots[0]) === String(spots[1])) words = [words[0]];      // the same for both: once is enough
    const set = spots.slice(0, words.length).map(([cx, cy], n) => {
      const wide = 12 + 0.61 * em * words[n].length, left = cx + wide > W || climbs(n, cx + wide);
      return { x: cx + (left ? -12 : 12), from: left ? cx - wide : cx, to: left ? cx : cx + wide, y: Math.min(Math.max(cy - (left ? 0.8 : 0.3) * em, 0.9 * em), foot - 0.4 * em), left };
    });
    if (set[1] && set[0].from < set[1].to && set[1].from < set[0].to) {
      const [up, low] = set[0].y <= set[1].y ? set : [set[1], set[0]], short = 1.2 * em - (low.y - up.y);
      if (short > 0) { low.y = Math.min(low.y + short / 2, foot - 0.4 * em); up.y = Math.max(low.y - 1.2 * em, 0.9 * em); low.y = Math.max(low.y, up.y + 1.2 * em); }
    }
    tags.forEach((tag, n) => {
      tag.textContent = set[n] ? words[n] : "";
      if (!set[n]) return;
      tag.setAttribute("x", set[n].x);
      tag.setAttribute("y", set[n].y);
      tag.style.textAnchor = set[n].left ? "end" : "start";
    });
  };
  return { svg, add, pair, ticks, say, draw: redraw };
};
// The loss as a line, up from 0 to top. The dashed line is the loss before any step. A line that climbs out of the box leaves through its top. On each line stands a ring, or behind a dot, with its value in words.
// With stems, one leads from the dashed line to the ring: so far the loss has jumped.
const lossChart = (top, start, stems) => {
  const { from: LEFT, over: WIDE } = AXIS, TOP = 16, TALL = 132, y = (v) => TOP + (1 - (v <= top ? v : top) / top) * TALL, at = (x, v) => (LEFT + x * WIDE).toFixed(1) + " " + y(v).toFixed(1);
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
  // ticks: see stepsChart(). drawn: one line or two, each with its points, [how far across, how high], the point with the ring, and the words there
  const chart = stepsChart(TOP + TALL + (stems ? 24 : 6), (em, ticks, ...drawn) => {
    heights[1].setAttribute("y", Math.min(y(start), y(0) - em));      // in large letters, a number close to the 0 stands a little higher than its line
    chart.ticks(ticks, y(0));
    const spots = drawn.map(({ ring }) => at(...ring).split(" ").map(Number));
    drawn.forEach(({ points }, n) => {
      const [cx, cy] = spots[n], edge = n ? 0 : 7;   // the stem does not run into the ring
      lines[n].setAttribute("d", trace(points));
      rings[n].setAttribute("cx", cx);
      rings[n].setAttribute("cy", cy);
      if (stems) jumps[n].setAttribute("d", Math.abs(cy - y(start)) <= edge ? "" : "M" + cx + " " + y(start) + "V" + (cy + Math.sign(y(start) - cy) * edge));
    });
    // the first point of a line at x or after it lies much higher than its ring
    const climbs = (n, x) => stems && y((drawn[n].points.find(([share]) => LEFT + share * WIDE >= x) ?? [0, 0])[1]) < spots[n][1] - em;
    chart.say(tags, spots, drawn.map(({ words }) => words), y(0), climbs);
  });
  const heights = [0, start].map((v) => {
    chart.add("line", { class: v ? "tick-line is-mark" : "tick-line is-zero", x1: LEFT, x2: LEFT + WIDE, y1: y(v), y2: y(v) });
    return chart.add("text", { class: "tick", x: LEFT - 10, y: y(v) }, v ? v.toFixed(2) : "0");
  });
  const lines = chart.pair("path", "line"), jumps = stems ? chart.pair("path", "jump") : [], rings = chart.pair("circle", "ring", { r: 4 }, { r: 7 }), tags = chart.pair("text", "bar-label");
  return chart;
};
// The blame at each step as a strand of light, as long as it is. The cap lies across them: what sticks out over it is cut off, so that part is dark. With no cap all of it counts. One that is longer than the picture
// is high goes out at its top: there the light fades.
const blameChart = (most, cap) => {
  const { from: LEFT, over: WIDE } = AXIS, TOP = 14, TALL = 84, y = (v) => TOP + (1 - (v <= most ? v : most) / most) * TALL, x = (share) => (LEFT + share * WIDE).toFixed(1);
  // drawn: one row of strands or two, each with its spots, [how far across, how long], and the words at the last of them
  const chart = stepsChart(TOP + TALL + 24, (em, ticks, ...drawn) => {
    chart.ticks(ticks, y(0));
    const strands = (points, from, to) => points.map(([share, v]) => (v > from ? "M" + x(share) + " " + y(from) + "V" + y(Math.min(v, to)).toFixed(1) : "")).join("");
    const [own, twin] = drawn, thin = Math.min(3.5, 0.6 * WIDE * (own.points[1]?.[0] ?? 1));      // where many steps stand close together the strands get thinner
    used[0].setAttribute("d", strands(own.points, 0, cap));
    cut.setAttribute("d", strands(own.points, cap, most));
    used[1].setAttribute("d", twin ? strands(twin.points, 0, most) : "");
    [used[0], cut].forEach((path) => { path.style.strokeWidth = thin; });
    used[1].style.strokeWidth = 2.6 * thin;
    chart.say(tags, drawn.map(({ points }) => [Number(x(points.at(-1)[0])), y(points.at(-1)[1])]), drawn.map(({ words }) => words), y(0));
  });
  const fading = chart.add("linearGradient", { id: "going-out", gradientUnits: "userSpaceOnUse", x1: 0, x2: 0, y1: TOP, y2: TOP + 16 });
  for (const [offset, seen] of [[0, 0], [1, 1]]) fading.append(svgNode("stop", { offset, "stop-color": "#fff", "stop-opacity": seen }));
  const mask = chart.add("mask", { id: "out-at-the-top", maskUnits: "userSpaceOnUse", x: 0, y: 0, width: AXIS.wide, height: TOP + TALL });
  mask.append(svgNode("rect", { width: AXIS.wide, height: TOP + TALL, fill: "url(#going-out)" }));
  chart.add("rect", { class: "under-cap", x: LEFT, y: y(cap), width: WIDE, height: y(0) - y(cap) });
  chart.add("line", { class: "tick-line is-zero", x1: LEFT, x2: LEFT + WIDE, y1: y(0), y2: y(0) });
  const used = chart.pair("path", "strand"), cut = chart.add("path", { class: "strand is-cut" });
  for (const path of [...used, cut]) path.setAttribute("mask", "url(#out-at-the-top)");
  chart.add("line", { class: "cap", x1: LEFT, x2: LEFT + WIDE, y1: y(cap), y2: y(cap) });
  chart.add("text", { class: "tick", x: LEFT - 10, y: y(cap) }, "cap " + cap);
  const tags = chart.pair("text", "bar-label");
  return chart;
};

// A number as light in dark glass: red below zero, blue above, and dark at zero, so that blame stands out where it lands. The square root lets small numbers show beside large ones.
// lightOf gives the colour, and how much light there is of it, from 0 to 1. From `scale` on it is full. inGlass mixes such light with the dark of the glass.
const lightOf = (v, scale) => [v < 0 ? NEG : POS, Math.sqrt(Math.min(1, Math.abs(v) / scale))];
const UNLIT = [24, 22, 40], inGlass = (colour, light) => rgb(UNLIT.map((dark, i) => Math.round(dark + (colour[i] - dark) * light)));
const litColour = (scale) => (v) => inGlass(...lightOf(v, scale));

// Light between tokens: violet when there is little, nearly white when there is much. With a sign it is blame: red below zero, blue above. `much` runs from 0 to 1.
const betweenTokens = (much, blamed) => (blamed ? (much < 0 ? NEG : POS) : [143, 124, 255]).map((v, i) => Math.round(v + ([240, 237, 255][i] - v) * (blamed ? 0.25 : 0.85) * Math.min(1, Math.abs(much))));
// how much light a share of attention is, and how much a blame on it: `most` is the strongest there is
const lightOfShare = (share) => share ** 0.6, lightOfLook = (most) => (v) => Math.sign(v) * Math.sqrt(Math.abs(v) / most);
// The light of where the heads look: a table for each head, see looksOf(). Tables that look the same to the eye become one and the same, so that they are drawn only once: before training all heads look alike.
// known: such tables from before. least: what is taken less than this stays dark, many such arches would make a haze
const lightsOf = (looks, known = [], least = 0) => {
  const lit = [];
  for (const table of looks) {
    const now = table.map((row) => row.map((share) => lightOfShare(Math.max(0, share - least))));
    lit.push([...lit, ...known].find((other) => other.every((row, t) => row.every((light, s) => Math.abs(light - now[t][s]) < 0.02))) ?? now);
  }
  return lit;
};
// some things in one sentence: "a", "a and b", "a, b and c". And some heads by their numbers
const inOneLine = (list) => (list.length < 2 ? list.join("") : list.slice(0, -1).join(", ") + " and " + list.at(-1)), headsBy = (numbers) => (numbers.length < 2 ? "head " : "heads ") + inOneLine(numbers);
// The heads of attention as an arcade: a tier for each, one over the other, all over the same text. In a tier an arch of light goes from each token that another takes something from to that other one: the more
// it takes, the brighter. What a token takes from itself is a small loop. Under the tiers stands the text as a row of buttons. onPoint(t): the pointer is over token t, or over none, -1. onPick(t, dragged): it
// was pressed there, or dragged.
const arcade = (ids, onPoint, onPick) => {
  const T = ids.length, node = block("arcade"), row = tokenRow(ids, (t) => onPick(t));
  // looks: the light of each look of a head, a row for each token, or null for a tier that stays dark. gone: what was to be seen before the looks changed, it goes as the new ones come. turned: how far these have come
  const tiers = Array.from({ length: HEADS }, (_, h) => {
    const name = block("tier-name", "head " + h), canvas = Object.assign(document.createElement("canvas"), { className: "arches", ariaHidden: true });      // what it shows is said in words
    node.append(name, canvas);
    return { name, canvas, ctx: canvas.getContext("2d"), gone: document.createElement("canvas").getContext("2d"), looks: null, drawn: false, turned: 1 };
  });
  row.node.classList.add("looks");
  node.append(row.node);
  let picked = -1, blamed = false, ran = 1, then = 0, frame = 0;         // ran: how far the light has run along the arches of the picked token
  let wide = 0, tall = 0;                                            // the room a tier has, see the ResizeObserver: to ask for it in every frame would make the browser work it out anew
  // the arches that end at token t, as far as the light has run. `mine`: they are those of the picked token, wider and with a glow
  const paint = (on, looks, t, strength, end, mine) => {
    const one = wide / T, body = Math.max(0.6, Math.min(1.2, one / 34));       // body: how thick the light is, for the room a letter has
    on.globalCompositeOperation = "lighter";
    for (let s = 0; s <= t; s++) {
      const light = looks[t][s], much = Math.abs(light) * strength, far = t - s, colour = rgb(betweenTokens(light, blamed));
      if (much < 0.012) continue;
      on.beginPath();
      if (far) on.ellipse((s + t + 1) / 2 * one, tall - 1, far * one / 2, (tall - 5) * (far / (T - 1)) ** 0.42, 0, Math.PI, Math.PI * (1 + end));
      else on.ellipse((t + 0.5) * one, tall - 1, Math.min(6, one * 0.3), 0.2 * tall, 0, Math.PI, Math.PI * (1 + end));
      if (mine || much > 0.25) { on.lineWidth = body * (2 + (mine ? 9 : 5) * much); on.strokeStyle = see(colour, 0.28 * much); on.stroke(); }
      on.lineWidth = 0.6 + body * (mine ? 2.6 : 1.5) * much;
      on.strokeStyle = see(colour, Math.min(1, 0.1 + 0.95 * much));
      on.stroke();
    }
  };
  // an empty canvas for a picture. Light looks soft anyway, so it need not be as fine as a fine screen
  const start = (on) => {
    const fine = Math.min(1.5, devicePixelRatio), [width, height] = [wide, tall].map((v) => Math.round(v * fine));
    if (on.canvas.width !== width || on.canvas.height !== height) Object.assign(on.canvas, { width, height });
    on.setTransform(fine, 0, 0, fine, 0, 0);
    on.clearRect(0, 0, wide, tall);
  };
  // The arches of all tokens in one table of looks, drawn once and kept while a tier shows that table. Heads that look the same have the same picture. painted: how many tokens it has the arches of so far
  const pictures = new Map(), pictureOf = (looks) => {
    if (!pictures.has(looks)) pictures.set(looks, { on: document.createElement("canvas").getContext("2d"), painted: 0 });
    const picture = pictures.get(looks);
    if (picture.wide !== wide || picture.tall !== tall) { start(picture.on); Object.assign(picture, { wide, tall, painted: 0 }); }
    return picture;
  };
  const isPainted = ({ looks }) => !looks || pictures.get(looks)?.painted === T;
  // Paints on at the picture of a tier. While new looks come in, the arches of a few tokens in each frame: all at once would hold up a small machine
  const paintOn = (tier) => {
    const { looks, turned } = tier, picture = looks && pictureOf(looks), slice = Math.max(1, Math.floor(4 / tiers.filter((other) => !isPainted(other)).length));
    if (picture && tiers.find((other) => other.looks === looks) === tier) for (const upTo = turned < 1 ? Math.min(T, picture.painted + slice) : T; picture.painted < upTo; picture.painted++) paint(picture.on, looks, picture.painted, 0.8, 1);
  };
  const draw = (tier) => {
    const { ctx, gone, looks, turned } = tier, picture = looks && pictureOf(looks);
    tier.drawn = true;
    start(ctx);
    ctx.globalCompositeOperation = "lighter";
    ctx.globalAlpha = 1 - turned;
    if (turned < 1) ctx.drawImage(gone.canvas, 0, 0, wide, tall);
    ctx.globalAlpha = turned * (picked < 0 ? 1 : 0.2);                 // bright where no token is picked, else faint behind the arches of that one
    if (picture) ctx.drawImage(picture.on.canvas, 0, 0, wide, tall);
    if (picked >= 0 && !blamed) {                                      // and there they are violet, also those that are white where they are bright
      ctx.globalCompositeOperation = "source-atop";
      ctx.globalAlpha = 0.6;
      ctx.fillStyle = rgb(betweenTokens(0));
      ctx.fillRect(0, 0, wide, tall);
      ctx.globalCompositeOperation = "lighter";
    }
    ctx.globalAlpha = turned;
    if (picked >= 0 && looks) paint(ctx, looks, picked, 1, ran, true);
    ctx.globalAlpha = 1;
  };
  const drawAll = () => { if (wide) { tiers.forEach(paintOn); tiers.forEach(draw); } };
  let small = false, turn = false;                                   // small: this machine is too small to paint and to show the light in the same frame. Then they take turns
  const tick = (time) => {
    const passed = Math.max(0, Math.min(time - then, 50));
    then = time;
    small ||= passed > 25;
    for (const tier of tiers) tier.turned = Math.min(isPainted(tier) ? 1 : 0.9, tier.turned + passed / 320);      // all of it has come only once all of it is painted
    ran = Math.min(1, ran + passed / 620);
    if (!small || tiers.every(isPainted)) drawAll(); else if (wide) tiers.forEach((turn = !turn) ? paintOn : draw);
    frame = node.isConnected && (ran < 1 || tiers.some(({ turned }) => turned < 1)) ? requestAnimationFrame(tick) : 0;
  };
  const go = () => { if (!frame) { then = performance.now(); frame = requestAnimationFrame(tick); } };
  // now: the light of each look, a table for each head, or null for one that is dark: see lightsOf(). token: the picked one, or -1 for none. run: the light runs along its arches, from the tokens it takes from to itself
  const show = (now, token = -1, { run = false, blame = false } = {}) => {
    tiers.forEach((tier, h) => {
      if (tier.drawn && now[h] !== tier.looks && wide && !still) { start(tier.gone); tier.gone.drawImage(tier.canvas, 0, 0, wide, tall); tier.turned = 0; }
      tier.looks = now[h];
    });
    for (const looks of pictures.keys()) if (!now.includes(looks)) pictures.delete(looks);
    picked = token;
    blamed = blame;
    ran = run && !still ? 0 : 1;
    if (ran < 1 || tiers.some(({ turned }) => turned < 1)) go(); else drawAll();
  };
  new ResizeObserver(([{ contentRect }]) => {
    const first = !wide;
    ({ width: wide, height: tall } = contentRect);
    if (first && !still) { for (const tier of tiers) tier.turned = 0; go(); } else drawAll();      // at first the arches come on too
  }).observe(tiers[0].canvas);
  // which token the pointer is over, in all the tiers and in the row under them. Beside them, or on what is said of a head, it is none
  const at = (e) => { const { left, width } = tiers[0].canvas.getBoundingClientRect(), t = Math.floor((e.clientX - left) / width * T); return t < 0 || t >= T || e.target.closest(".tier-name") ? -1 : t; };
  node.addEventListener("click", (e) => { const t = at(e); if (t >= 0 && !e.target.closest("button")) onPick(t); });       // a letter is a button of its own
  let down = -1, pointed = -1;                                       // where a finger came down: until it has crossed to another letter it may be about to scroll the page. And the letter under the pointer
  const point = (t) => { if (t !== pointed) onPoint(pointed = t); };
  node.addEventListener("pointerdown", (e) => { down = at(e); });
  node.addEventListener("pointermove", (e) => {
    const t = at(e);
    if (!e.buttons) return point(t);
    if (t >= 0 && t !== down) { down = -1; onPick(t, true); }
  });
  node.addEventListener("pointerleave", () => point(-1));
  return { node, row, names: tiers.map(({ name }) => name), show };
};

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

// Lines through the moments of the run, from `low` at the foot to `high`. A strand of light stands under the last line at each moment, any other line lies behind it, wide and faint.
// levels: [the words, the value, a class for the words] of a line across, dashed if it has words. to(i) puts the light on the line at a moment.
// With names all the lines are alike but for the colour of the first, and each has its own light. A name, [the words, its line], stands on the left of the line where that is halfway up, or, with a true after it, under its end.
const runChart = (tall, low, high, lines, levels, write, names) => {
  const TOP = 14, H = TOP + tall + 16, values = lines.at(-1), right = AXIS.from + AXIS.over;
  const x = (i) => AXIS.from + AXIS.over * i / (values.length - 1), y = (v) => TOP + (1 - (v - low) / (high - low)) * tall;
  const svg = svgNode("svg", { class: "bars curve", viewBox: "0 0 " + AXIS.wide + " " + H, role: "img" }), add = drawOn(svg), node = block("run-chart", svg);
  for (const [words, v, side = ""] of levels) {
    add("line", { class: words ? "tick-line is-mark " + side : "tick-line", x1: AXIS.from, x2: right, y1: y(v), y2: y(v) });
    add("text", { class: "tick", x: AXIS.from - 6, y: y(v) }, write(v));
    if (!words) continue;
    const label = node.appendChild(document.createElement("span"));        // not in the picture, so that it stays readable on a small screen
    label.textContent = words;
    label.className = side;
    label.style.top = 100 * y(v) / H + "%";
  }
  if (!names) add("path", { class: "strands-up", d: values.map((v, i) => "M" + x(i) + " " + y(v).toFixed(1) + "V" + y(low)).join("") });
  lines.forEach((line, n) => add("path", { class: names ? (n ? "line" : "line is-first") : line === values ? "line" : "line is-behind", d: "M" + line.map((v, i) => x(i) + " " + y(v).toFixed(1)).join("L") }));
  names?.forEach(([name, line, atEnd]) => {
    const half = (low + high) / 2, after = line.findIndex((v) => v >= half), [v0, v1] = [line[after - 1], line[after]];
    const sign = node.appendChild(Object.assign(document.createElement("b"), { textContent: name, className: atEnd ? "is-end" : "" }));
    sign.style.left = 100 * x(atEnd ? line.length - 1 : after - (v1 - half) / (v1 - v0)) / AXIS.wide + "%";
    sign.style.top = 100 * y(atEnd ? line.at(-1) : half) / H + "%";
  });
  const lights = (names ? lines : [values]).map((line) => [line, [["glow", 8], ["core", 3.5]].map(([name, r]) => add("circle", { class: name, r }))]);
  const to = (i) => lights.forEach(([line, light]) => light.forEach((dot) => { dot.setAttribute("cx", x(i)); dot.setAttribute("cy", y(line[i])); }));
  return { node, svg, to };
};

// What follows what, as light in dark glass: a row for each token of `down`, which came last, and a column for each of `across`, which could follow. A ring is as large as the chance in the stories, the light
// in it as large as the chance the model gives. Large means the area, so the square roots, which is how they come, are the radii.
const lightTable = (down, across, truth) => {
  const C = across.length, CELL = 10, EDGE = 14, AIR = 4, MOST = 6.5, FINE = 2;      // AIR: the glass round the lights. FINE: pixels for one unit
  const grid = heatGrid(down.length, C, CELL, CELL, EDGE), add = drawOn(grid.svg), [wide, tall] = [across, down].map((ids) => ids.length * CELL + 2 * AIR);
  const middle = (n) => (n + 0.5) * CELL, spots = truth.map((_, i) => [middle(i % C), middle(Math.floor(i / C))]);
  add("path", { class: "rings", d: truth.map((root, i) => {
    const [x, y] = spots[i], r = MOST * root;
    return hasRing(root) ? "M" + (EDGE + x - r) + " " + y + "a" + r + " " + r + " 0 1 0 " + 2 * r + " 0a" + r + " " + r + " 0 1 0 " + -2 * r + " 0" : "";
  }).join("") });
  across.forEach((id, c) => add("text", { x: EDGE + middle(c), y: -AIR - 6 }, glyph(id)));
  const letters = down.map((id, r) => add("text", { x: EDGE - AIR - 6, y: middle(r) - (glyph(id) === SHOWN[" "] ? 3 : 0) }, glyph(id)));      // the sign for a space hangs low
  // Two pictures of the light: the new one comes on and then the old one goes out. So each moment is drawn once, however long that takes
  const pictures = [0, 1].map(() => Object.assign(document.createElement("canvas"), { width: FINE * wide, height: FINE * tall }));
  let drawn = null;
  const show = (roots) => {
    if (roots === drawn) return;
    drawn = roots;
    const [fresh, old] = pictures.reverse(), ctx = fresh.getContext("2d");
    ctx.setTransform(FINE, 0, 0, FINE, FINE * AIR, FINE * AIR);
    ctx.clearRect(-AIR, -AIR, wide, tall);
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
    letters.forEach((letter, r) => letter.style.setProperty("--known", clamp((filled(roots, truth, r * C, C) - 0.6) / 0.3).toFixed(2)));      // a letter on the left lights up as the rings of its row fill
  };
  return { node: block("known-table", ...pictures, grid.svg), grid, show };
};
// How full the rings of such a table are, from 0 to 1, in all of it or in the `many` cells from one on: how much of the chance in the stories the model gives too. Too small a ring is only a speck: it is not drawn, and does not count.
const hasRing = (root) => root ** 2 >= 0.02;
const filled = (roots, truth, from = 0, many = truth.length) => {
  let lit = 0, all = 0;
  for (let i = from; i < from + many; i++) if (hasRing(truth[i])) { lit += Math.min(roots[i], truth[i]) ** 2; all += truth[i] ** 2; }
  return lit / all;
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
// How far colours reach: to twice the usual size of a number. A few are far larger, and would leave the others without colour. For the vectors that is measured after the MLP, but it is no less than the
// largest number that goes in. For the rows of the places, and all that they are added to, on the vectors that go in
const twiceUsual = (rows) => { const all = rows.flat(); return 2 * Math.sqrt(all.reduce((sum, v) => sum + v * v, 0) / all.length); };
const reach = () => Math.max(DATA.vectors.scale, twiceUsual(DATA.vectors.after)), placeScale = () => twiceUsual(DATA.vectors.table);
// The MLP as a neural network between the two sheets of vectors, from left to right: the column of one token, pulled out of the sheet that comes in; the wall of neurons, each in its place; what the MLP adds;
// and the sum, which goes back into the sheet that goes out. The vector itself goes round the wall, to where it is added, as in GPT.forward. The strands come to the wall from behind and leave it at its front:
// so it is seen at an angle. It is drawn for the width there is, so it must be on the page before the first show().
const network = (ids, onToken, onNeuron) => {
  const C = DATA.vectors.table[0].length, colour = litColour(reach()), FINE = devicePixelRatio > 1 ? 2 : 1, STRANDS = 240;
  const tables = [1, 2].map((nth) => sheet(nth)), sheets = tables.map((table) => heatGrid(C, ids.length, 8, 8, 0, colour, (r, t) => table[t][r]));
  let shown = [[], [], [], []];                    // the numbers of the four strips: the vector, what is added, the vector again, the sum
  const strips = shown.map((_, n) => heatGrid(C, 1, 8, 8, 0, colour, (r) => shown[n][r] ?? 0));
  const frames = sheets.map((grid, n) => {
    const over = grid.frame("hover-cell");
    grid.svg.addEventListener("pointermove", (e) => { const at = grid.cellAt(e); if (at) over(0, at[1], C, 1); else over(); });
    grid.svg.addEventListener("pointerleave", () => over());
    grid.svg.addEventListener("click", (e) => { const at = grid.cellAt(e); if (at) onToken(at[1]); });
    grid.svg.setAttribute("aria-label", "The vectors of the example " + (n ? "after the MLP" : "after attention, before the MLP") + ": one column per token, " + C + " numbers in each. Red is negative, dark is zero, blue is positive.");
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
  const { hidden, out } = onShow().mlp, into = (j) => now.thought.attended.map((v, c) => v * hidden.weight[c][j]), outOf = (j) => out.weight[j].map((w) => w * Math.max(now.thought.got[j], 0));

  // The whole network at work: the strands that come in, the glass of the wall over them, the strands that go out, and the lamps. The strands are nearly all of the work, and look soft anyway. So they are drawn
  // no finer than the page is wide, and only the strongest few of each neuron. The lamps have a finer canvas, just over the wall. And it is done in slices, one for each frame: the light has a way to go
  // before it gets to them. atOnce: without waiting
  let slice = 0;
  const draw = (atOnce) => {
    cancelAnimationFrame(slice);
    if (!laid && !atOnce) return slice = requestAnimationFrame(() => { if (!node.isConnected) return; laying.next(); draw(); });
    const lit = places().map((j, s) => [j, s, glow(j)]).filter(([, , light]) => light > 0), few = Math.max(1, Math.min(4, Math.round(STRANDS / lit.length)));
    const [strands, lamps] = lights[0].firstChild.children, ctx = start(strands), fine = start(lamps, FINE, g.left, g.top);
    const half = (listOf, x, from) => () => lit.forEach(([j, s, light], n) => n % 2 === from && strandsOf(ctx, s, listOf(j), x, few, (share) => (0.1 + 0.4 * light) * share));       // every second neuron
    const steps = [half(into, g.x[0] + g.strip, 0), half(into, g.x[0] + g.strip, 1), () => {
      ctx.fillStyle = "rgba(13, 12, 30, 0.62)";
      onWall(ctx, () => ctx.fillRect(0, 0, ACROSS, ACROSS));
    }, half(outOf, g.x[1], 0), half(outOf, g.x[1], 1), () => onWall(fine, () => places().forEach((j, s) => lampAt(fine, s % ACROSS + 0.5, Math.floor(s / ACROSS) + 0.5, 1, POS, glow(j))))];
    const step = () => { if (!node.isConnected) return; steps.shift()(); if (steps.length) slice = requestAnimationFrame(step); };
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
    frames.forEach((frame) => frame(0, t, C, 1));
    pulled.setAttribute("d", [g.y - 1, g.y + g.tall + 1].map((y) => "M" + (t + 1) * one + " " + y + "H" + g.x[0] + "M" + (g.x[3] + g.strip) + " " + y + "H" + (g.W - (ids.length - t) * one)).join(""));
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
  // thought: what readOn() says about the token. name and letter: how it is called and drawn. t: where it stands in the example
  const show = (token, delay) => {
    now = token;
    const { attended: x, after, got } = now.thought, fires = got.filter((v) => v > 0).length;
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
// How many heads: the whole runs the number was chosen from. For each the same block shared out in as many tiers, the loss it ended at as a light on one scale, and what a step costs. The band on that scale is
// luck: what ends within it of the lowest is not worse. Both come with the data: how far apart runs that differ only in their random start came to lie, and for each run how long a step takes, with 2 heads as 1.
const headsTried = () => {
  const { tried, moments, luck: LUCK } = DATA.training, COST = Object.fromEntries(tried.map(({ heads, cost }) => [heads, cost])), ends = tried.map(({ loss }) => loss.at(-1)), lowest = Math.min(...ends), highest = Math.max(...ends);
  const on = (loss) => (loss - lowest + 0.008) / (highest - lowest + 0.016), cell = (tag, ...nodes) => { const node = document.createElement(tag); node.append(...nodes); return node; };
  const table = Object.assign(cell("table"), { ariaLabel: "The runs by their number of heads" }), [one, ...several] = ends, mine = tried.find(({ heads }) => heads === HEADS), many = tried.at(-1), at = (run, steps) => run.loss[moments.findIndex(([n]) => n === steps)].toFixed(2);
  table.style.setProperty("--from", on(lowest));
  table.style.setProperty("--to", on(lowest + LUCK));
  table.append(cell("tr", cell("th", "heads"), cell("th", "loss at the end"), cell("th", "a step takes", document.createElement("br"), "2 heads = 1")), ...tried.map(({ heads }, n) => {
    const tall = 36 / heads, tiers = svgNode("svg", { viewBox: "-1 -1 58 38", "aria-hidden": true });
    tiers.append(svgNode("path", { d: Array.from({ length: heads }, (_, h) => "M0 " + (h + 1) * tall + ("a7 " + (tall - 1.5) + " 0 0 1 14 0").repeat(4)).join("") }));
    const [light, strand] = ["light", "strand"].map((name) => Object.assign(document.createElement("span"), { className: name })), row = cell("tr", cell("th", tiers, String(heads)),
      cell("td", light, ends[n].toFixed(4)), cell("td", strand, COST[heads] + "×"));
    light.style.setProperty("--at", on(ends[n]));
    strand.style.setProperty("--long", COST[heads] / COST[many.heads]);
    row.firstChild.scope = "row";
    if (heads === HEADS) row.className = "is-chosen";
    return row;
  }));
  const more = moreAbout(
    note("All " + tried.length + " began with the same numbers and read the same text in the same order. They have equally many numbers to learn: with more heads each only gets fewer of them."),
    note("The band is as wide as luck alone: runs with one head, from three random starts, were " + LUCK + " apart after 31,623 steps. So these runs do not say that " + HEADS + " beats 2 or 8."),
    note("The order changes on the way. After 10,000 steps one head was ahead, at " + at(tried[0], 10000) + ", and " + HEADS + " heads were last but one, at " + at(mine, 10000) + ". Only a whole run can tell."),
    note("With " + many.heads + " heads the last of the 128 places has not caught up by the end: its loss is still " + many.last.at(-1).toFixed(2) + ", with " + HEADS + " heads it is " + mine.last.at(-1).toFixed(2) + "."),
    note("There was no run with more than " + many.heads + " heads: a step with " + many.heads + " already takes " + COST[many.heads] + " times as long as with 2, and the loss ended no lower. And 6 heads cannot be made: 64 numbers do not share out evenly among 6."));
  more.firstChild.textContent = "More about these runs";
  return block("tried", caption("How many heads? Tried with " + inOneLine(tried.map(({ heads }) => heads))), table,
    note("More than one head helps: the loss on unseen text ends " + (one - Math.max(...several)).toFixed(2) + " to " + (one - Math.min(...several)).toFixed(2) + " lower. Between 2, 4 and 8 the difference is no larger than luck, the band. But a step with 8 takes " + COST[8] +
      " times as long as with 2. So this model has " + HEADS + ": it ended lowest, if only by as much as luck can do, at well under the cost of 8."), more);
};

// The run in three acts: [the name, the first moment]. Until the model beats one that only knows how common each token is, it may not have looked at the last token at all. And once it beats
// one that knows all about what follows each token, it must have looked further back than that.
const actsOf = (losses, common, floor) => [["first: which tokens are common", 0], ["then: what follows what", losses.findIndex((loss) => loss < common)],
  ["then: it looks back", losses.findIndex((loss) => loss < floor)]].filter(([, from]) => from >= 0);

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
  rows: () => chipGrid(exampleIds().map((id) => DATA.embedding.table[id]), 2, "The rows of the example in the embedding table: ", "numbers", colourScale(placeScale())),
  vectors: (nth) => chipGrid(sheet(nth), 2, "The vectors of the example" + ["", " after attention", " after the MLP"][nth] + ": ", "numbers", colourScale(nth ? reach() : placeScale())),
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
const partLinks = (ids, between = ",") => ids.flatMap((id, i) => {
  const name = document.createElement("span");       // the sign after a name stays on its line
  name.className = "together";
  name.append(partLink(id), i + 1 < ids.length ? between : "");
  return [name, " "];
});

// a link to one of the three pictures of the vectors, see sheet()
const sheetLink = (nth) => actionLink("vectors", () => { onSheet = nth; select("vectors"); });

// where a part sits in the flow: what comes in and what goes out, or who makes and who reads it
const flow = (part, box) => {
  if (["attention", "mlp"].includes(part.id)) return;                       // their drawings show what comes in and what goes out
  if (part.gives) {
    const arrow = document.createElement("div");
    arrow.className = "flow-arrow";
    arrow.setAttribute("aria-hidden", "true");
    // on each side the words, and the picture. The rows that go from the embedding to the position part are no vectors yet, so they have no sheet on the plate
    const data = (id) => [[partLink(id)], CHIP[id]()], [[from, comes], [to, goes]] = {
      embedding: () => [data(part.takes), [["one row per token, on to ", partLink("position")], CHIP.rows()]],
      position: () => [[["one row per token, from the ", partLink("embedding")], CHIP.rows()], [[sheetLink(0)], CHIP.vectors(0)]],
      unembedding: () => [[[sheetLink(2), ", after the MLP"], CHIP.vectors(2)], data(part.gives)],
    }[part.id]?.() ?? [part.takes, part.gives].map(data);
    if (part.id === "position") for (const map of [comes, arrow, goes]) map.classList.add("is-spare");       // on a phone they would push the view down that shows the same sum
    box.append(heading("Comes in: ", ...from), comes, arrow, heading("Goes out: ", ...to), goes);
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
    box.append(caption("One step, and then the next"), block("cycle", heading("", ...partLinks([part.takes, ...part.repeats], " →"))));
  } else if (part.kind === "data") {
    const [maker, ...adders] = PARTS.filter((p) => p.gives === part.id);
    if (maker) box.append(heading("Made by: ", partLink(maker.id)), ...(adders.length ? [heading("Added to by: ", ...partLinks(adders.map(({ id }) => id)))] : []));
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
  const ids = DATA.logits.tokens;
  const pick = (t) => { choose(t); update(); }, row = tokenRow(ids, pick);
  const readout = cellReadout("Point at a bar to read its " + one + ".");
  pointAt(chart, readout, (j) => readout.show(write(table[chosen][j]), " is the " + one + " of " + tokenName(j) + " after " + soFar(chosen)));
  // the same letter with other text before it is another matter
  const others = elsewhere((t) => "→ " + glyph(table[t].indexOf(Math.max(...table[t]))), pick), again = note("");

  const five = document.createElement("ol");       // the five best tokens
  five.className = "top5";
  const line = note("");                           // says what the picked token leads to
  const numbers = numberList(many);

  const update = () => {
    const values = table[chosen], name = tokenName(ids[chosen]);
    const order = ranked(values).slice(0, 5), places = others.mark();
    const best = order[0];
    row.mark(chosen);
    chart.draw(values, top(values));
    chart.label(best, glyph(best));
    chart.svg.setAttribute("aria-label", "The " + many + " after " + soFar(chosen) + ", one bar per token that could follow. The highest is " + tokenName(best) + ".");
    five.replaceChildren(...order.map((j) => meterRow(glyph(j), values[j] / values[best], write(values[j]))));
    line.textContent = "After " + soFar(chosen) + " the highest " + one + " goes to " + tokenName(best) + ": " + write(values[best]) + ".";
    again.textContent = places > 1 ? "The model reads the whole text up to the token. So " + name + ", which stands at " + places + " places here, gets different " + many + " at each of them. The highest goes to:" : "";
    numbers.fill(values.map(write), values.map((_, j) => glyph(j)));
    readout.clear();
  };

  box.append(caption("The start of the training text. Pick a token: the model has read up to there."), row.node,
    caption(about), chart.svg, readout.node, line, caption("The five highest"), five, again, others.node, ...notes.map((words) => note(words)), numbers.node);
  update();
};

let onSheet = 0;                                 // which of the three pictures of the vectors the visitor looks at, see sheet()
let farPlace = null;                             // the place the visitor took in the position part, if it is one the example does not reach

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
      line.textContent = tokenName(id) + " is token " + id + ". These " + cols + " numbers are its row, wherever it stands in a text.";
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

  position(data, box) {
    const ids = exampleIds(), T = ids.length, { table } = data, P = table.length, C = table[0].length, colour = colourScale(placeScale());

    // on the example: the row of the token, the row of its place, and what they make together
    const row = tokenRow(ids, (t) => { choose(t); pick(t); });
    row.node.append(...ids.map((_, t) => Object.assign(document.createElement("span"), { className: "place", textContent: t })));
    const parts = [() => DATA.embedding.table[ids[chosen]], () => table[chosen], () => DATA.vectors.table[chosen]], names = parts.map(() => note(""));
    const strips = parts.map((part) => heatGrid(1, C, 8, 18, 0, colour, (r, c) => part()[c])), added = cellReadout("Point at a strip to read how a number is made."), again = note("");
    const sum = block("sum", ...strips.flatMap(({ svg }, n) => { svg.classList.add("strip"); return [names[n], svg]; }));
    for (const strip of strips) {
      pointAt(strip, added, (r, c) => {
        const [token, spot, both] = parts.map((part) => part()[c]);
        added.show(both, " is number " + (c + 1) + " of " + C + ": " + signed(token) + " from " + tokenName(ids[chosen]) + ", " + signed(spot) + " from place " + chosen);
      });
    }

    // the whole table, and beside it on the same rows how alike the row of each place is to that of one: 1 where they point the same way, 0 where they have nothing in common, -1 where they are opposite
    const rows = onShow().position.table, long = rows.map((r) => Math.sqrt(timesRow(r, r))), alike = rows.map((a, p) => rows.map((b, q) => timesRow(a, b) / (long[p] * long[q])));
    const silk = heatGrid(P, C, 4, 2, 6, colour, (r, c) => table[r][c]), frameRow = silk.frame("picked"), readout = cellReadout("Point at the table to move the light, or at the light to read it.");
    silk.svg.append(svgNode("rect", { class: "used", x: 1, width: 2, height: 2 * T }));
    silk.svg.setAttribute("aria-label", "Heatmap of the position table: " + P + " rows, one per place, and " + C + " numbers in each. Red is negative, grey is zero, blue is positive.");
    const hill = svgNode("svg", { class: "hill", viewBox: "-72 0 144 " + 2 * P, role: "img" }), add = drawOn(hill), sign = document.createElement("b");
    for (const [name, far] of [["more", 68], ["less", -68]]) {
      const light = add("linearGradient", { id: "alike-" + name, gradientUnits: "userSpaceOnUse", x1: 0, x2: far });
      for (const offset of [0, 1]) light.append(svgNode("stop", { class: name, offset }));
    }
    const [more, less, own] = ["is-more", "is-less", "is-own"].map((name) => add("path", { class: name }));
    let place = chosen, shown = rows.map(() => 0), want = shown, then = 0, moving = 0;       // the place that was taken, and the light: now, and where it is going
    const draw = () => {
      const strands = (side) => shown.map((v, q) => (v * side > 0 ? "M0 " + (2 * q + 1) + "H" + (68 * v).toFixed(1) : "")).join("");
      more.setAttribute("d", strands(1));
      less.setAttribute("d", strands(-1));
    };
    const glide = (time) => {
      const share = 1 - Math.exp(-Math.max(0, Math.min(time - then, 50)) / 70);
      then = time;
      shown = shown.map((v, q) => (Math.abs(want[q] - v) < 0.004 ? want[q] : v + (want[q] - v) * share));
      draw();
      moving = hill.isConnected && shown.some((v, q) => v !== want[q]) ? requestAnimationFrame(glide) : 0;
    };
    const look = (p) => {                          // the light goes to a place
      if (want === alike[p]) return;
      want = alike[p];
      frameRow(p, 0, 1, C);
      own.setAttribute("d", "M0 " + (2 * p + 1) + "H68");
      sign.textContent = "place " + p;
      sign.style.top = 100 * (p + 0.5) / P + "%";
      if (still) { shown = want; draw(); } else if (!moving) { then = performance.now(); moving = requestAnimationFrame(glide); }
    };
    const slider = Object.assign(document.createElement("input"), { type: "range", min: 0, max: P - 1, step: 1 }), taken = document.createElement("b"), numbers = numberList("numbers of this place");
    slider.setAttribute("aria-label", "Place");
    slider.addEventListener("input", () => { const p = Number(slider.value); if (p < T) choose(p); pick(p); });
    pointAt(silk, { clear: () => { readout.clear(); look(place); } }, (r, c) => {
      look(r);
      readout.show(table[r][c], " is number " + (c + 1) + " of " + C + " in the row of place " + r);
    }, (r) => { if (r < T) choose(r); pick(r); });
    hill.addEventListener("pointermove", (e) => {
      const { top, height } = hill.getBoundingClientRect(), q = Math.max(0, Math.min(P - 1, Math.floor((e.clientY - top) / height * P)));
      readout.show(want[q], ": how alike the rows of place " + q + " and place " + place + " are", 2);
    });
    hill.addEventListener("pointerleave", readout.clear);

    // a token of the example, or a place that has none
    const pick = (p) => {
      place = p;
      farPlace = p < T ? null : p;
      slider.value = p;
      slider.setAttribute("aria-valuetext", "place " + p);
      taken.textContent = p;
      numbers.fill(table[p]);
      look(p);
      hill.setAttribute("aria-label", "How alike the row of each place is to that of place " + p + ", from 1 for the same to -1 for the opposite." +
        [1, 8, 32].filter((far) => p + far < P).map((far, n) => (n ? ", " : " ") + far + (far > 1 ? " places on: " : " place on: ") + want[p + far].toFixed(2)).join("") + (p + 1 < P ? "." : ""));
      if (p !== chosen) return;
      const name = tokenName(ids[p]), at = ids.flatMap((id, t) => (id === ids[p] ? [t] : []));
      row.mark(p);
      strips.forEach((strip) => strip.paint());
      ["The row of " + name + " in the embedding table", "plus the row of place " + p, "make the vector that goes on"].forEach((words, n) => {
        names[n].textContent = words + ":";
        strips[n].svg.setAttribute("aria-label", words + ", " + C + " numbers as colours.");
      });
      again.textContent = at.length > 1 ? name + " stands at the places " + at.slice(0, -1).join(", ") + " and " + at.at(-1) + ". Its own row is the same each time, the row of the place is not. So the model can tell them apart."
        : name + " stands only here. At any other place it would go on as a different vector.";
      added.clear();
    };

    // for how many places the row most alike is that of a place right beside it
    const beside = alike.filter((all, p) => { const most = Math.max(...all.filter((_, q) => q !== p)); return all[p - 1] === most || all[p + 1] === most; }).length;
    const [across, opposite, same] = [C + " numbers in each row", "opposite", "alike"].map((words) => Object.assign(document.createElement("span"), { textContent: words })), signs = block("silk-signs", across, block("", opposite, same));
    const picture = block("silk", silk.svg, hill, sign), spot = heading("Place: ", taken);
    for (const node of [picture, spot, sum, again]) node.setAttribute("aria-live", "off");       // or every place the pointer crosses would be read out
    const last = alike[P - 1][P - 2], others = Math.min(...alike.slice(2, -2).map((all, n) => all[n + 3]));      // how alike the last place is to the one before it, and the least alike of all other neighbours from place 2 on
    box.append(caption("Pick a token. Under each, its place in the text"), row.node, sum, added.node, again,
      caption("The table: " + P + " rows, one per place"), signs, picture, spot, slider, readout.node,
      note(DATA.trained ? "The light says how alike the other rows are to this one. All were random at first, and nobody told the model that places have an order. Training found it: for " + (beside === P ? "all " : "") + beside + (beside === P ? "" : " of the " + P) + " places, the row most alike is that of a place right beside it."
        : "The light says how alike the other rows are to this one. They are random: the row most alike is that of a place right beside it for only " + beside + " of the " + P + " places, by chance. Nobody tells the model that places have an order. Training will have to find it."),
      ...(DATA.trained ? [note("These rows are how ", partLink("attention"), " finds the tokens just before. Give every place the same row, and those tokens are nothing special to it any more.")] : []),
      moreAbout(block("beyond", scaleLegend(placeScale())), note("How alike two rows are: 1 when they point the same way, 0 when they have nothing in common, −1 when they are opposite. The line on the left marks the places of the example. The table ends after " + P + " rows because the model reads no more than " + P + " tokens at once."),
        ...(DATA.trained ? [note("The last row is the odd one: it is only " + last.toFixed(2) + " alike to the one before it, where from place 2 on all other neighbours reach " + others.toFixed(2) + ". No token ever comes after the last place, so no token ever looks back at it.")] : [])),
      numbers.node, verdict("position", DATA.vectors.table.map((want, t) => [t, want]), ([t, want]) => example()[t].x.every((v, c) => Math.abs(v - want[c]) < 2e-6)));
    const far = farPlace;
    pick(chosen);
    if (far !== null) pick(far);
  },

  vectors(data, box) {
    const ids = data.tokens, T = ids.length, C = data.table[0].length, scale = reach();
    let table;                                       // of the picture on show, see sheet()
    const turn = (nth) => { onSheet = nth; table = sheet(nth); };
    turn(onSheet);

    const row = tokenRow(ids, (t) => pick(t));
    const grid = heatGrid(C, T, 20, 5, 0, colourScale(scale), (r, c) => table[c][r]);
    const pickCol = grid.frame("picked");
    row.node.append(grid.svg);

    const readout = cellReadout();
    const read = (r, c) => readout.show(table[c][r],
      " is number " + (r + 1) + " of " + C + " for " + tokenName(ids[c]) + " at place " + c);
    pointAt(grid, readout, read, (r, t) => pick(t));

    const line = note("");                           // says which token is picked
    const numbers = numberList();

    const pick = (t) => {
      choose(t);
      pickCol(0, t, C, 1);
      row.mark(t);
      const n = ids.filter((id) => id === ids[t]).length;
      line.textContent = tokenName(ids[t]) + " at place " + t + (n > 1 ? " is one of " + n + " here, and each has a different vector: the row of its place makes the difference" +
        (onSheet && DATA.trained ? ", and what stands before it." : ".") : " is the only one here.");
      numbers.fill(table[t]);
    };

    const what = note(""), from = note(""), sizes = [0, 1, 2].map((nth) => sheet(nth).flat().reduce((sum, v) => sum + Math.abs(v), 0) / (T * C));
    const { node: choice, buttons } = actionRow(...["going in", "after attention", "after the MLP"].map((words, nth) => [words, () => {
      turn(nth);
      grid.paint();
      if (!still) grid.svg.animate([{ opacity: 0.2 }, { opacity: 1 }], 300);
      show();
    }]));
    const show = () => {
      buttons.forEach((b, nth) => b.setAttribute("aria-pressed", nth === onSheet));
      grid.svg.setAttribute("aria-label", "The vectors of the first " + T + " tokens of the training text" + ["", ", after attention", ", after the MLP"][onSheet] + ": one column per token, " +
        C + " numbers in each. Red is negative, grey is zero, blue is positive.");
      what.textContent = ["Each column is one token: its row of the embedding table plus the row of its place, with the " + C + " numbers running down.",
        "The same columns, once attention has added to each what it takes from the tokens before it.", "The same columns, once the MLP has added to them too."][onSheet];
      from.textContent = !onSheet ? comeFrom() : DATA.trained ? "The numbers grow on the way: on average they are " + sizes[0].toFixed(2) + " away from 0 going in, " + sizes[1].toFixed(2) + " after attention and " + sizes[2].toFixed(2) + " after the MLP."
        : "Before training, attention and the MLP add next to nothing, so the three pictures look the same.";
      pick(chosen);
      readout.clear();
    };
    choice.classList.add("is-choice");

    box.append(caption("The start of the training text: " + T + " tokens, one vector each."), choice, row.node, block("beyond", scaleLegend(scale)), readout.node, what, from, line, numbers.node);
    show();
  },

  attention(data, box) {
    const ids = exampleIds(), T = ids.length, C = DATA.vectors.table[0].length, D = C / HEADS, read = example(), shares = looksOf(read), lights = lightsOf(shares, [], 0.005), right = DATA.loss.targets;
    const all = [...shares.keys()], off = silent, near = DATA.training.tried.find((run) => run.heads === HEADS).near;      // the heads, those the visitor has switched off, and how much of its attention each gives to the last 8 tokens
    const missing = () => (off.size === HEADS ? "any head" : headsBy([...off].sort())), MISSED = DATA.attention.without;      // MISSED: the loss on unseen text without each of the heads
    const pick = (t, dragged) => { if (t !== chosen) { choose(t); look(t, false, dragged); } };
    const { node: tiers, row, names, show } = arcade(ids, (t) => look(t < 0 ? chosen : t, true), pick);
    tiers.setAttribute("role", "group");
    tiers.setAttribute("aria-label", "Where the " + HEADS + " heads look back in the example. Pick a letter to hear what it takes most from in each");
    // Each head has a switch, and beside it says what the token on show takes most from through that head. Under each letter a light: how sure the model is of the one that comes next, with the heads that are on
    const switches = names.map((name, h) => {
      const b = Object.assign(document.createElement("button"), { type: "button", textContent: "head " + h });
      b.setAttribute("role", "switch");
      b.addEventListener("click", () => { if (!off.delete(h)) off.add(h); turn(); relight("attention"); });
      return b;
    }), most = names.map((name, h) => { const said = document.createElement("span"); name.replaceChildren(switches[h], said); name.setAttribute("aria-atomic", true); return said; });
    const lamps = ids.map(() => Object.assign(document.createElement("span"), { className: "knew" })), sureness = document.createElement("b");
    row.node.append(...lamps);

    // what comes of it: the likeliest next tokens once the model has read the text, and beside them what they are for the same token with nothing before it, or without some of the heads
    const words = note(""), came = note(""), heads = [note(""), note("")], lists = heads.map(() => Object.assign(document.createElement("ol"), { className: "top5" }));
    let at = chosen, now = read;                     // the token whose looks are on show, the picked one or that under the pointer. And the text as the model reads it with the heads that are on
    // The token that a head takes the most from, how much, and its name. Before training all fit alike: then it is the token itself, and what is taken from it is taken from each
    const best = (h) => (DATA.trained ? ranked(shares[h][at])[0] : at), part = (h) => Math.round(shares[h][at][best(h)] * 100) + "%";
    const whom = (h) => (best(h) !== at ? tokenName(ids[best(h)]) : DATA.trained || !at ? "itself" : "each");
    // how each head chooses: its own part of the query, of the key that fits it best, and of the value of that token. A column for each head
    const tops = all.map((h) => Object.assign(document.createElement("b"), { textContent: "head " + h })), trio = ["query", "key", "value"].map((name, n) => {
      const colour = litColour(largest(read.map((one) => one[name])));
      return { name, whose: document.createElement("p"), cells: all.map((h) => {
        const strip = heatGrid(1, D, 5, 10, 0, colour, (r, c) => read[n ? best(h) : at][name][h * D + c]), says = document.createElement("span");
        return { strip, says, node: block("", strip.svg, ...(n ? [says] : [])) };
      }) };
    });
    const goesOn = note("Every token makes all three from its vector, " + C + " numbers each. The heads share them out, " + D + " for each. So every head asks a small question of its own, and finds its own best fit. What the " + HEADS + " bring back stands side by side, " + C + " numbers again.");

    let resting = 0;                                 // the timer of what stands under the drawing: while the pointer crosses the letters it waits, so that the light can follow at once
    const look = (t, passing, dragged) => {
      at = t;
      for (const said of [...names, words, came]) said.setAttribute("aria-live", passing || dragged ? "off" : "polite");       // or every letter the pointer crosses would be read out
      row.mark(t);
      show(lights.map((light, h) => (off.has(h) ? null : light)), t, { run: !passing });
      most.forEach((said, h) => { said.textContent = off.has(h) ? "off" : part(h) + " from " + whom(h); });
      [...row.node.children].slice(0, T).forEach((letter, s) => letter.style.setProperty("--share", s > t ? 0 : lightOfShare(all.reduce((sum, h) => sum + (off.has(h) ? 0 : shares[h][t][s]), 0) / HEADS).toFixed(2)));
      clearTimeout(resting);
      if (passing) resting = setTimeout(below, 90); else if (still || !tiers.isConnected) below(); else resting = setTimeout(below, 30);      // after a press it comes a moment after the light: both at once would hold up a small machine
    };
    const below = () => {
      const t = at, name = tokenName(ids[t]), beside = off.size ? now[t] : readText([ids[t]], onShow())[0], chances = [read[t], beside].map(({ scores }) => softmax(scores, 1).chances), [read_, other] = chances.map((all) => percent(all[right[t]]));
      heads[0].textContent = "after " + soFar(t);
      heads[1].textContent = off.size ? "without " + missing() : "after " + name + " alone";
      lists.forEach((list, n) => list.replaceChildren(...ranked(chances[n]).slice(0, 4).map((j) => meterRow(glyph(j), chances[n][j], percent(chances[n][j])))));
      came.textContent = tokenName(right[t]) + " really came" + (off.size ? ". It got " + read_ + " with all " + HEADS + " heads and " + other + " without " + missing() + "."
        : !t ? ". There was no text before " + name + ", so the two are the same."
        : ". The model gave it " + read_ + " after the text and " + other + " after " + name + " alone.");
      trio.forEach(({ name: what, whose, cells }, n) => {
        whose.textContent = what + ": " + ["what " + name + " is looking for", DATA.trained || !t ? "what fits that best" : "no key fits better yet, this is its own", "what is taken from there"][n];
        cells.forEach(({ strip, says }, h) => {
          strip.paint();
          strip.svg.setAttribute("aria-label", "Head " + h + ": " + D + " numbers of the " + what + " of " + tokenName(ids[n ? best(h) : t]) + " as colours.");
          says.textContent = ["", "of " + (best(h) === t ? "itself" : whom(h)), part(h) + (DATA.trained || !t ? "" : " each")][n];
        });
      });
    };
    // reads the example again with the heads that are on: how sure the model is now, at every letter
    const turn = () => {
      now = off.size ? readText(ids, without(onShow(), off)) : read;
      const sure = now.map(({ scores }, t) => softmax(scores, 1).chances[right[t]]), first = (text) => text.filter(({ scores }, t) => ranked(scores)[0] === right[t]).length;
      lamps.forEach((lamp, t) => lamp.style.setProperty("--sure", Math.sqrt(sure[t]).toFixed(2)));
      sureness.replaceChildren(Math.round(100 * sure.reduce((sum, v) => sum + v, 0) / T) + "%", Object.assign(document.createElement("span"), { textContent: " on average" }));
      switches.forEach((b, h) => { b.setAttribute("aria-checked", !off.has(h)); for (const node of [tops[h], ...trio.map(({ cells }) => cells[h].node)]) node.classList.toggle("is-off", off.has(h)); });
      const close = all.filter((h) => near[h] >= 0.9), wide = all.filter((h) => near[h] < 0.9), whole = (v) => (v < 1 && v > 0.99 ? 99 : Math.round(100 * v)), from = (list, how) => whole(how(...list.map((h) => near[h])));
      words.textContent = !DATA.trained ? (off.size ? "Before any training it makes next to no difference: with or without " + missing() + " the model has no idea which letter comes next." : "Before any training all " + HEADS + " heads look everywhere alike. They do not know yet where to look.")
        : off.size ? "Without " + missing() + " the model's best guess is right at " + first(now) + " of the " + T + " places, with all " + HEADS + " heads at " + first(read) + ". That is this text: over many, it misses head " + ranked(MISSED)[0] + " the most and head " + ranked(MISSED).at(-1) + " the least."
        : close.length && wide.length ? "On unseen text " + headsBy(close) + " stay" + (close.length > 1 ? "" : "s") + " close: " + (from(close, Math.min) === from(close, Math.max) ? "" : from(close, Math.min) + " to ") + from(close, Math.max) + "% of what " + (close.length > 1 ? "they take" : "it takes") +
          " comes from the last 8 tokens. " + headsBy(wide).replace("h", "H") + " look" + (wide.length > 1 ? "" : "s") + " further back too: " + (100 - from(wide, Math.min)) + "% comes from before these."
        : "No two heads look at the same tokens.";
      look(at);
    };

    const guesses = block("two-guesses", ...heads, ...lists), asks = block("asks", ...tops, ...trio.flatMap(({ whose, cells }) => [whose, ...cells.map(({ node }) => node)]));
    for (const node of [guesses, asks, goesOn]) node.setAttribute("aria-live", "off");       // the two sentences say enough
    // on a phone the part is long, and there this can wait
    const choosing = Object.assign(document.createElement("details"), { className: "numbers", open: !narrow.matches });
    choosing.append(Object.assign(document.createElement("summary"), { textContent: "How the heads choose" }), asks, goesOn);
    box.append(
      block("looks-net across", block("looks-ends", heading("Comes in: ", sheetLink(0)), heading("Goes out: ", sheetLink(1))), tiers,
        block("run-key", block("", heading("where each head looks back"), heading("how sure the model is of the next one: ", sureness))),
        caption("Slide along the letters to see what each takes most from. Switch a head off to see what it does for this text."), words),
      block("looks-words under",
        caption("What the model expects next"), guesses, came,
        choosing,
        moreAbout(
          ...(DATA.trained ? [note("Which head matters most depends on the text. On unseen text the loss is " + DATA.training.moments.at(-1)[2].toFixed(2) + " with all " + HEADS + " heads. " + MISSED.map((loss, h) => (h ? "" : "Without ") + "head " + h + " it is " + loss.toFixed(2)).join(", without ") + ".")] : []),
          note("The match is the query times the key, number by number, all " + D + " of a head added up and divided by " + Math.sqrt(D) + ". The matches of a token turn into shares the way scores turn into probabilities, see ", partLink("softmax"), ". What the heads bring back goes through one more table before it is added to the vector."),
          note("No arch comes from the right. In training the next token is the answer the model has to guess, so no token may look at those after it."),
          note("In the drawing each storey is a head, the first on top, as the numbers of a vector run from top to bottom. An arch rises from the token that is looked at and comes down at the one that looks.")),
        verdict("attention", ids.map((_, t) => t), (t) => shares.every((table, h) => table[t].every((v, s) => Math.abs(v - data.shares[h][t][s]) < 1e-5))
          && read[t].attended.every((v, c) => Math.abs(v - DATA.vectors.attended[t][c]) < 2e-6 + 1e-5 * largest([DATA.vectors.attended[t]])))), headsTried());
    turn();
  },

  mlp(data, box) {
    const ids = exampleIds(), T = ids.length, N = data.hidden.bias.length, text = example();
    const row = tokenRow(ids, (t) => pick(t)), fired = text.map(({ got }) => got.filter((v) => v > 0).length);
    let picked = -1, seen = -1;                      // the neuron the visitor took, and the one up close now: that under the pointer, if there is one. -1 is none
    let pushes, best;                                // what each neuron does to the score of the likeliest next token, and which token that is
    const net = network(ids, (t) => pick(t), (j, taken) => {
      if (taken) return look(picked = j === picked ? -1 : j);        // a second click on it lets go
      const next = j < 0 ? picked : j;
      if (next !== seen) look(next, true);
    });

    // the same letter is not the same to the neurons everywhere: a button for each of its places
    const same = note(""), others = elsewhere((t) => fired[t] + " fire", (t) => pick(t));
    const compare = () => {
      const id = ids[chosen], name = tokenName(id), at = ids.flatMap((other, t) => (other === id ? [t] : [])), on = (t, j) => text[t].got[j] > 0, count = (test) => Array.from({ length: N }, (_, j) => j).filter(test).length;
      if (at.length > 1) {
        const any = count((j) => at.some((t) => on(t, j))), all = count((j) => at.every((t) => on(t, j)));
        same.textContent = name + " stands here " + at.length + " times, each time with different text before it. " + (DATA.trained ? "And each time it sets off different neurons: of " + any + " in all, " + (all ? "only " + all + (all === 1 ? " fires" : " fire") : "none fires") + " every time."
          : "It sets off " + any + " neurons in all, and " + all + " of them every time. This model has had no training: which ones fire is chance.");
      } else if (chosen) {
        const alone = readText([id], onShow())[0].got, own = count((j) => alone[j] > 0), both = count((j) => alone[j] > 0 && on(chosen, j));
        same.textContent = "With nothing before it " + name + " would set off " + own + " neurons. Here " + fired[chosen] + " fire: " + (both === own ? "all" : both) + " of those " + own + ", and " + (fired[chosen] - both) + " others.";
      } else same.textContent = "Nothing stands before " + name + ", so here the neurons see that letter alone.";
      others.mark();
    };

    const about = note(""), share = note(""), where = letterTiles(T);
    const list = document.createElement("select");
    list.setAttribute("aria-label", "Neuron");
    list.append(...[-1, ...Array(N).keys()].map((j) => Object.assign(document.createElement("option"), { value: j, textContent: j < 0 ? "all " + N : j })));
    list.addEventListener("change", () => look(picked = Number(list.value)));
    const small = (v) => (v >= 0.1 ? v.toFixed(2) : Number(v.toPrecision(2)).toLocaleString("en-US", { maximumFractionDigits: 9 }));

    // the words about one neuron, or about all of them, and the example with light at the letters where it fires, or how many do
    const look = (j, passing) => {
      one.setAttribute("aria-live", passing ? "off" : "polite");       // or every neuron the pointer crosses would be read out
      seen = j;
      list.value = j;
      net.near(j);
      const firing = fired[chosen], together = pushes.reduce((sum, v) => sum + v, 0), score = " the score of " + tokenName(best) + ", the likeliest next token, by ";
      if (j < 0) {
        const [fewest, most] = [Math.min(...fired), Math.max(...fired)];
        about.textContent = "Pick one here, or click a light in the wall above. Depending on the token, " + fewest + " to " + most + " of them fire:";
        where.show(ids, fired.map((n) => n / most));
        where.node.setAttribute("aria-label", "How many fire at each token: " + ids.map((id, t) => tokenName(id) + " " + fired[t]).join(", "));
        share.textContent = DATA.trained ? "At " + tokenName(ids[chosen]) + " the " + firing + " that fire raise" + score + small(together) + " together. The strongest of them alone: " + small(Math.max(...pushes)) + "."
          : "What they add is next to nothing: this model has had no training.";
        return;
      }
      const got = text.map((token) => token.got[j]), mine = got[chosen], most = Math.max(...got), times = got.filter((v) => v > 0).length;
      about.textContent = "From " + tokenName(ids[chosen]) + " it gets " + (mine < 0 ? "−" : "+") + small(Math.abs(mine)) + (mine > 0 ? ": above 0, so it fires." : ": not above 0, so it stays silent.") +
        (times ? " In this text it fires at " + times + " of the " + T + " tokens:" : " It stays silent for this whole text.");
      where.show(ids, got.map((v) => Math.max(v, 0) / (most > 0 ? most : 1)));
      where.node.setAttribute("aria-label", "Where neuron " + j + " fires: " + (ids.map((id, t) => (got[t] > 0 ? [tokenName(id) + " at place " + t] : [])).flat().join(", ") || "nowhere"));
      share.textContent = mine <= 0 ? "It adds nothing to this vector." : !DATA.trained ? "What it adds is next to nothing: this model has had no training."
        : "It " + (pushes[j] < 0 ? "lowers" : "raises") + score + small(Math.abs(pushes[j])) + ". All " + firing + " that fire raise it by " + small(together) + " together.";
    };
    const pick = (t) => { choose(t); update(); };
    const update = (delay) => {
      const id = ids[chosen], name = tokenName(id), { mlp: { out }, unembedding } = onShow(), { scores, got } = text[chosen];
      best = scores.indexOf(Math.max(...scores));
      pushes = Array.from(got, (v, j) => (v > 0 ? v * out.weight[j].reduce((sum, w, c) => sum + w * unembedding.weight[c][best], 0) : 0));
      row.mark(chosen);
      compare();
      net.show({ thought: text[chosen], name, letter: id > 1 && glyph(id) !== '"' ? '"' + glyph(id) + '"' : name, t: chosen }, delay);
      look(seen);
    };

    const one = block("mlp-one", heading("Neuron ", list), about, where.node, share);
    net.node.append(heading("Comes in: ", sheetLink(1)), heading("Goes out: ", sheetLink(2)));
    box.append(
      block("mlp-net across", block("mlp-pick", caption("Pick a token"), row.node), net.node, scaleLegend(reach(), 2, litColour(reach()))),
      block("mlp-words under",
        note("What comes in is the vector after attention: the letter with what it took from those before it. A blue strand pushes a neuron to fire, a red one holds it back. On the way out, blue adds to a number and red takes from it."),
        block("", same, others.node), one,
        moreAbout(
          note("A strand that comes in is a number of the vector, times one of the " + DATA.vectors.table[0].length + " weights of the neuron. The neuron adds them all up with its bias, and fires if that makes more than 0: the more, the brighter. Only the strongest strands are drawn, and in the block of glass only every fourth number and neuron."),
          note(DATA.trained ? "The neurons of a layer have no order, so here those that fire at the same places in the stories lie side by side: a token lights up patches."
            : "The neurons lie as in the trained model, where those that fire at the same places in the stories are side by side. Before training there are no patches: which ones fire is chance. And they fire so weakly that their light is turned up here.")),
        verdict("MLP", DATA.vectors.after.map((want, t) => [t, want]), ([t, want]) => text[t].after.every((v, c) => Math.abs(v - want[c]) < 3e-6 + 2e-5 * largest([want])))));
    update(500);                                     // the light sets out once the view has come in
  },

  unembedding(data, box) {
    const weight = data.weight, bias = data.bias;
    const C = weight.length, V = bias.length;
    const colour = colourScale(data.scale);
    const ids = exampleIds();
    const vectors = sheet(2), scores = DATA.logits.table;       // it reads the vectors after the MLP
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
    const input = () => tokenName(ids[chosen]) + " at place " + chosen;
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
      " is the score of " + tokenName(c) + " after " + soFar(chosen), 4), true);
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

    box.append(caption("Pick a token: its vector goes in"), row.node,
      caption("Pick the token to score"), picker,
      caption("How that one score is made"),
      inputNote, inputStrip.svg, weightNote, weightStrip.svg, note("gives " + C + " products:"), productStrip.svg, sumNote,
      caption("All the weights: one column per token, " + C + " numbers in each."), mark, grid.svg,
      caption("All " + V + " scores for this input, each under its column."), scoreStrip.svg,
      caption("The biases: one number per token."), biasStrip.svg,
      scaleLegend(data.scale), readout.node,
      note("The legend is for the weights. The vector, the products, the scores and the biases are each coloured on a scale of their own."),
      note(DATA.trained ? "The weights were random at first, and every bias was zero. Training has changed them all in " + stepsBehind(DATA) +
        ". The most common tokens in the stories got a high bias, rare ones a low one: a head start, whatever text goes in."
        : "The weights are random and every bias is zero: this model has had no training."),
      numbers.node);
    update();
  },

  logits(data, box) {
    const V = data.table[0].length, all = data.table.flat(), highest = Math.max(...all);
    barsPerToken(data.table, box, {
      chart: barChart(V, Math.min(...all), highest, (v) => signed(v, highest < 1 ? 3 : 1)), top: () => highest,
      one: "score", many: "scores", write: (v) => signed(v, 4),
      about: "The " + V + " scores that come out, one per token that could follow.",
      notes: ["Each bar is one token that could come next, in the order of the ids. A higher score means the model finds it more likely.",
        DATA.trained ? "Training has pulled these scores apart in " + stepsBehind(DATA) + ". A token that fits the text so far now has a high one, and a token below 0 has next to no chance."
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
      const order = ranked(scores[chosen]);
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
      line.textContent = "At temperature " + temperature + ", " + tokenName(best) + " gets " + percent(chances[best]) + " after " + soFar(chosen) +
        ". If all " + V + " were equal, each would get " + percent(1 / V) + ".";
      readout.clear();
    };

    box.append(caption("Pick a token: the scores after it go in"), row.node,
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
        DATA.trained ? "After " + stepsBehind(DATA) + " of training, the high bars are the tokens that fit the text so far."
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
    levels.append(...data.levels.map(([label, value]) => meterRow(label, value / most, value.toFixed(3))));
    levels.firstChild.className = "is-model";        // the first one is this model

    const update = () => {
      const { chances, token, surprise } = all[chosen];
      row.mark(chosen);
      marks.forEach((mark, t) => mark.classList.toggle("is-picked", t === chosen));
      chart.draw(chances, roundTop(Math.max(...chances)), token);
      chart.label(token, glyph(token));
      chart.svg.setAttribute("aria-label", "The " + V + " probabilities after " + soFar(chosen) + ". The token that really came, " + tokenName(token) + ", got " + percent(chances[token]) + ".");
      curve.draw(given, chosen);
      curve.svg.setAttribute("aria-label", "The curve from probability to surprise: 100% gives 0, and the smaller the probability, the faster the surprise grows. " +
        percent(chances[token]) + " gives " + surprise.toFixed(2) + ".");
      line.textContent = "After " + soFar(chosen) + " really came " + tokenName(token) + ". The model gave it " + percent(chances[token]) + ". Its surprise: " + surprise.toFixed(4) + ".";
      readout.clear();
    };

    box.append(caption("The start of the training text. Pick a token: the model had read up to there and had to guess the next one. Under each, how surprised it was."), row.node, line,
      caption("What it expected: " + V + " probabilities. The light bar is the token that really came."), chart.svg, readout.node,
      caption("From that probability to a surprise: minus its logarithm"), curve.svg, reading.node,
      note("Sure and right costs nothing. The smaller the probability of the right token, the faster the surprise grows. The dashed lines mark a model with no idea: one in " +
        V + " for every token, a surprise of " + noIdea.toFixed(2) + "."),
      heading("The loss is the average of the " + T + " surprises: ", total),
      caption("And on stories it has never seen"), levels,
      note("The example is an easy text: a great many of the stories begin with just these words. So the first of these numbers is measured on unseen text: other stories, kept apart, which the model never trains on. Training has one aim: to bring this number down. The last one, " + data.levels.at(-1)[1].toFixed(3) +
        ", is as low as any model can get that sees only one token. " + (DATA.trained ? "wGPT reads the tokens before it too, and has left that line behind." : "wGPT can read the tokens before it too, so training can bring it lower than that.")),
      ...(temperature === 1 ? [] : [note("The loss is always measured at temperature 1, so nothing here follows the slider in softmax.")]),
      note("In the drawing, the outlined bar is the token that really came. The block of the loss holds a strand for each of the " + T + " surprises, and their average."),
      verdict("loss", data.checks, ([seen, came, want]) =>
        Math.abs(readText(seen, onShow()).reduce((sum, { scores }, t) => sum + surpriseAt(scores, came[t]), 0) / seen.length - want) < 5e-6));
    update();
  },

  backprop(data, box) {
    const ids = DATA.logits.tokens, targets = DATA.loss.targets, T = ids.length, found = blame(), { scores, looks, embedding, position, attention, mlp, unembedding } = found, { weight: weights, bias } = unembedding;
    const V = bias.length, C = weights.length, legend = (scale) => scaleLegend(scale, 4, litColour(scale));      // each picture has a scale of its own: how the parts compare is what the strands say
    const small = (v) => signed(v, 2), write = (v) => signed(v, 5), lowest = (values) => -roundTop(-Math.min(...values)), nameAt = (t) => tokenName(ids[t]);

    // where it all starts: the blame on the scores of one token
    const row = tokenRow(ids, (t) => pick(t)), line = note(""), all = scores.flat();
    const chart = barChart(V, lowest(all), roundTop(Math.max(...all)), small), said = cellReadout("Point at a bar to read its blame.", 5);
    line.classList.add("of-token");
    pointAt(chart, said, (j) => said.show(scores[chosen][j], " is the blame on the score of " + tokenName(j)));

    // How strong all this blame is in each part: strands of light, in the order it reaches them. Each is the button for the picture of its part
    const lengths = blameOnParts(), most = Math.max(...Object.values(lengths)), strands = LEARNED.map((id) => {
      const b = actionLink("", () => { turn(blamedPart = id); follow[id]?.(); }), light = block("strand");
      light.style.width = 100 * lengths[id] / most + "%";
      b.append(PARTS.find((part) => part.id === id).name, block("", light), Object.assign(document.createElement("i"), { textContent: lengths[id].toFixed(2) }));
      return b;
    });
    // each strand comes on as the light in the drawing gets to its part, see draw() in scene.js
    const grow = () => {
      if (still || !row.node.isConnected) return;
      const taken = reached(), longest = Math.max(...taken.map(({ way }) => way));
      for (const { id, way } of taken) strands[LEARNED.indexOf(id)].querySelector(".strand").animate([{ transform: "scaleX(0)" }, { transform: "none" }],
        { duration: BEAM, delay: ROUND * (way / longest) ** (1 / slowly), easing: "ease-out", fill: "backwards" });
    };
    const buttons = actionRow(["Send the blame back again", () => { sendBlame(); grow(); }]).node;

    const follow = {};                               // what a picture does when another token is picked, for those that show which one is
    const PICTURES = {
      // the biases and, column for column under them, the weights
      unembedding() {
        const biases = barChart(V, lowest(bias), roundTop(Math.max(...bias)), small), scale = largest(weights), grid = heatGrid(C, V, 6, 4, 44, litColour(scale), (r, c) => weights[r][c]);
        const read = cellReadout("Point at a bar or a cell to read its blame.", 5), top = bias.indexOf(Math.min(...bias));
        const came = (j) => targets.filter((token) => token === j).length;
        pointAt(biases, read, (j) => read.show(bias[j], " is the blame on the bias of " + tokenName(j) + ". It came " + (came(j) || "no") + (came(j) === 1 ? " time" : " times")));
        pointAt(grid, read, (r, c) => read.show(weights[r][c], " is the blame on weight " + (r + 1) + " of " + C + " for " + tokenName(c)));
        biases.draw(bias);
        biases.label(top, glyph(top));
        biases.svg.setAttribute("aria-label", "The blame on the " + V + " biases. The lowest is " + write(bias[top]) + " for " + tokenName(top) + ".");
        grid.svg.setAttribute("aria-label", "Heatmap of the blame on the unembedding weights: " + V + " columns, one per token, and " + C + " numbers in each. Red is negative, dark is zero, blue is positive.");
        return [caption("The blame on its " + V + " biases. All " + T + " charts like the one above, added up."), biases.svg,
          caption("and on its " + (C * V).toLocaleString("en-US") + " weights, each column under the bias of the same token"), grid.svg, read.node, legend(scale)];
      },
      // its neurons, each in its place and lit by the blame that reached it. That is also the blame on its bias
      mlp() {
        const arrived = mlp.hidden.bias, N = arrived.length, fired = Array.from(arrived, (_, j) => example().filter(({ got }) => got[j] > 0).length), quiet = fired.filter((n) => !n).length;
        const scale = largest([arrived]), top = arrived.map(Math.abs).indexOf(scale), map = neuronMap((j) => lightOf(arrived[j], scale)), heard = cellReadout("Point at a neuron to read its blame.", 5);
        map.grid.svg.setAttribute("aria-label", "The blame on the " + N + " neurons of the MLP, as lights. The strongest is " + write(arrived[top]) + " for neuron " + top + ".");
        pointAt(map.grid, heard, (r, c) => {
          const j = map.neuronAt(r, c);
          if (fired[j]) heard.show(arrived[j], " is the blame on neuron " + j + ". It fired for " + fired[j] + " of the " + T + " tokens");
          else heard.show("0", ": neuron " + j + " stayed silent for all " + T + " tokens, so it gets no blame");
        });
        return [caption("The blame that reached its " + N + " neurons"), block("blamed-neurons", map.node, block("", note("Red: fire more and the loss goes down. Blue: fire less."),
          note("A neuron gets blame only from the tokens that set it off, added up. " + (quiet ? quiet + " of the " + N + " stayed silent for all " + T + ", so " + (quiet === 1 ? "it gets" : "they get") + " none."
            : "Here every neuron fired for at least one of the " + T + ".")),
          note("The " + C + " weights it reads the vector with and the " + C + " it writes with get their blame in the same pass."))), heard.node, legend(scale)];
      },
      // where each head looked, and whether it should have looked there
      attention() {
        // before training no blame gets here: then the arches are only there, all alike and in no colour
        const faint = ids.map((_, t) => Array(t + 1).fill(0.08)), light = lightOfLook(found.glare), lights = looks.map((table) => (DATA.trained ? table.map((row) => row.map(light)) : faint)), words = note("");
        const tell = (t) => {
          const all = looks.flatMap((table, h) => table[t].map((v, s) => [v, h, s])).sort(([a], [b]) => a - b), at = ([v, h, s]) => (s === t ? "itself" : nameAt(s)) + " in head " + h + " (" + write(v) + ")";      // the looks of all its heads, the one it should do more of first
          words.textContent = !DATA.trained ? "Hardly any blame gets here yet. Before training every head takes the same from all the tokens so far, and they have next to nothing to say: looking elsewhere would hardly change a thing."
            : t ? "The loss would go down if " + nameAt(t) + " looked a little more at " + at(all[0]) + " and a little less at " + at(all.at(-1)) + "." : nameAt(t) + " comes first. It can only look at itself, so no look of its own can be blamed.";
        };
        const look = (t, run) => { words.setAttribute("aria-live", run ? "polite" : "off"); under.mark(t); show(lights, DATA.trained ? t : -1, { blame: DATA.trained > 0, run }); tell(t); };
        const { node: tiers, row: under, show } = arcade(ids, (t) => look(t < 0 ? chosen : t), (t) => t !== chosen && pick(t));
        follow.attention = () => look(chosen, true);
        tiers.classList.add("blamed-heads");
        tiers.setAttribute("role", "group");
        tiers.setAttribute("aria-label", "Arches over the example for each of the " + HEADS + " heads, from each token to those that looked at it. Red where more would lower the loss, blue where less would.");
        const inside = ["query", "key", "value", "out"].map((name) => lengthOf([attention[name].weight, [attention[name].bias]]));
        const [looking, saying] = [inside.slice(0, 2), inside.slice(2)].map((two) => Math.hypot(...two)), tiny = Number(looking.toPrecision(1)).toLocaleString("en-US", { maximumFractionDigits: 12 });
        if (!DATA.trained) for (const canvas of tiers.querySelectorAll("canvas")) canvas.style.opacity = 0.25;       // nothing to see here yet: so many faint arches would still shine
        return [caption("The blame on where each head looked." + (DATA.trained ? " Red: look more here and the loss goes down. Blue: look less." : "")), tiers, words,
          note("The tables behind the queries and the keys, which decide where a token looks, get " + (DATA.trained ? looking.toFixed(2) + ". Those behind the values, and what is made of them, get more: "
            : tiny + ". Nearly all the blame here lands behind the values and on what is made of them: ") + saying.toFixed(2) + ".")];
      },
      // a column for each place that had a token, under its letter
      position() {
        const rows = position.table, scale = largest(rows), under = tokenRow(ids, (t) => pick(t)), grid = heatGrid(C, T, 20, 4, 0, litColour(scale), (r, t) => rows[t][r]), told = cellReadout("Point at a cell to read its blame.", 5);
        grid.svg.setAttribute("aria-label", "The blame on the rows of the first " + T + " places: one column per place, " + C + " numbers in each. Red is negative, dark is zero, blue is positive.");
        pointAt(grid, told, (r, t) => told.show(rows[t][r], " is the blame on number " + (r + 1) + " of " + C + " in the row of place " + t + ", where " + nameAt(t) + " stood"), (r, t) => pick(t));
        under.node.classList.add("blamed-row");
        under.node.append(grid.svg);
        follow.position = () => under.mark(chosen);
        const each = rows.map((row) => lengthOf([[row]])), first = each.indexOf(Math.max(...each)), sure = found.chances[first][targets[first]];      // the place with the most, and how good its own guess was
        return [caption("The blame on the rows of the " + T + " places that had a token, each under its letter"), under.node, told.node, legend(scale),
          note("The other " + (rows.length - T) + " places had no token here, so they get none." + (sure < 0.8 ? "" : " Most goes to " + nameAt(first) + ", at place " + first + ", though its own guess was good: it gave " +
            percent(sure) + " to the token that came. But the " + (first === T - 2 ? "token after it looked back at it, and its" : "tokens after it looked back at it, and their") + " blame comes back the same way."))];
      },
      embedding() {
        const rows = embedding.table, scale = largest(rows), used = [...new Set(ids)], table = heatGrid(V, C, 8, 4, 54, litColour(scale), (r, c) => rows[r][c]), told = cellReadout("Point at a cell to read its blame.", 5);
        for (const id of used) table.svg.append(svgNode("rect", { class: "used", x: 48, y: id * 4, width: 3, height: 3 }));
        table.svg.setAttribute("aria-label", "Heatmap of the blame on the embedding table: " + V + " rows, one per token. Only " + used.length + " rows are not zero.");
        pointAt(table, told, (r, c) => used.includes(r) ? told.show(rows[r][c], " is the blame on number " + (c + 1) + " of " + C + " in the row of " + tokenName(r))
          : told.show("0", ": " + tokenName(r) + " is not in the example, so its row gets no blame"));
        return [caption("The blame on its table, one row per token"), table.svg, told.node, legend(scale),
          note("The marks on the left are the " + used.length + " different tokens of the example. The vector went in as the row of the token plus the row of its place, so both rows get the same blame. A token that stands there several times gets that of all its places, added up. The other " +
            (V - used.length) + " rows had no part in the loss, so they get none.")];
      },
    };
    const drawn = {}, stand = block("blamed-part"), turn = (id) => {
      stand.replaceChildren(...drawn[id] ??= PICTURES[id]());
      strands.forEach((b, n) => b.setAttribute("aria-pressed", LEARNED[n] === id));
    };

    const pick = (t) => { choose(t); update(); };
    const worst = targets.reduce((most, token, t) => (scores[t][token] < scores[most][targets[most]] ? t : most), 0);      // where the model was farthest off
    const update = () => {
      const blamed = scores[chosen], token = targets[chosen];
      row.mark(chosen);
      for (const picture of Object.values(follow)) picture();
      chart.draw(blamed);
      chart.label(token, glyph(token));
      chart.svg.setAttribute("aria-label", "The blame on the " + V + " scores after " + soFar(chosen) + ": " + write(blamed[token]) + " for " + tokenName(token) + ", the token that really came, and above zero for all others.");
      line.textContent = "After " + soFar(chosen) + " really came " + tokenName(token) + ". Its score gets " + write(blamed[token]) +
        ". The other " + (V - 1) + " share " + write(-blamed[token]) + ", the likelier ones more. Together they make 0.";
      if (found.chances[chosen][token] > 0.5) line.append(" That is little: the model expected it. The most is after ", actionLink(soFar(worst), () => { pick(worst); row.node.children[worst].focus({ preventScroll: true }); }), ".");       // the link goes, so the keyboard goes on at that token
      said.clear();
    };

    // Python's cases: from each kind of table a few numbers, and the length of the blame on each of the sixteen. Where Python's numbers are all 0 a wrong sum could pass too, so those do not count
    const column = (rows, j) => rows.map((r) => r[j]), { hidden, out } = mlp;
    const mine = { bias: () => bias, weights: (j) => column(weights, j), rows: (r) => embedding.table[r], places: (r) => position.table[r],
      hidden: (j) => column(hidden.weight, j), "hidden bias": () => hidden.bias, out: (j) => out.weight[j], "out bias": () => out.bias,
      ...Object.fromEntries(Object.entries(attention).flatMap(([name, layer]) => [["attention " + name, (j) => column(layer.weight, j)], ["attention " + name + " bias", () => layer.bias]])) };
    const cases = [...data.checks.map(([what, place, want]) => [want, mine[what](place)]), ...tablesIn(found).map((table, n) => [[data.lengths[n]], [lengthOf([table])]])].filter(([want]) => largest([want]));

    const [before, size, after] = data.step;
    if (!still) box.append(buttons);                 // without motion there is nothing to send again
    box.append(caption("The start of the training text. Pick a token to see the blame on its scores."), row.node, line,
      caption("The blame on its " + V + " scores. Red: raise me and the loss goes down. Blue: lower me."), chart.svg, said.node,
      caption("How strong the blame of all " + T + " tokens is in each part. Pick one to see where it lands."), block("blamed-parts", ...strands), stand,
      note("Backprop itself moves nothing. One step of size " + size + " against " + (found.length > DATA.optimizer?.cap ? "this blame, cut down to the cap first," : "all this blame") + " takes the loss on the example from " + before.toFixed(4) + " to " + after.toFixed(4) + ". Taking such steps is the work of the ", partLink("optimizer"), "."),
      moreAbout(note("The number beside a strand is the length of the blame on that part: all its numbers squared, added up, and the root of that. A part with much blame is one where a small change does much to the loss. Lengths do not add up like shares: the five make " + found.length.toFixed(2) + " together."),
        note("In the drawing the blocks of these five parts show the blame instead of what they hold. In a table a strand stands for a small patch, and shows the strongest blame in it. In attention each storey is a head, and an arch is the blame on one look, of all " + T + " tokens. In the MLP every fourth neuron is drawn, and a line is the blame on one weight.")),
      verdict("backprop", cases, ([want, got]) => got.length === want.length && got.every((v, i) => Math.abs(v - want[i]) < 1e-6 + 2e-5 * largest([want]))));
    turn(blamedPart ?? LEARNED.find((id) => lengths[id] === most));
    update();
    requestAnimationFrame(grow);                     // by then the light has set out, see select() in scene.js
  },

  optimizer(data, box) {
    const { cap } = data, ids = DATA.logits.tokens, targets = DATA.loss.targets, T = ids.length, MANY = 100, TAKE_MANY = "Take " + MANY + " steps";
    const start = blame().loss, long = blame().length, over = Math.max(1, long / cap);      // over: how many times longer than the cap the first blame is. 1 if it is not longer
    if (!practice) startPractice();
    const whole = (n) => Math.round(n).toLocaleString("en-US"), stepsOf = ({ taken }) => whole(taken) + (taken === 1 ? " step" : " steps");
    // From 10 on three digits are enough, more would not be exact. That of a copy that has blown up can have twenty: it is only said to be over the limit. In a picture two after the point are enough, and four for the smallest
    const write = (v, digits = v < 0.01 ? 4 : 2) => (v < 0.00005 ? "under 0.0001" : v < 10 ? v.toFixed(digits) : v < BLOWN ? Number(v.toPrecision(3)).toLocaleString("en-US") : "over " + whole(BLOWN));

    // The switch. On, the same steps with no cap join in
    const compare = Object.assign(document.createElement("button"), { type: "button", className: "compare", textContent: "Compare with steps that have no cap" });
    compare.setAttribute("role", "switch");
    const signs = block("compare-signs", ...["with the cap", "with none"].map((words) => Object.assign(document.createElement("span"), { textContent: words })));
    const turn = () => { compare.setAttribute("aria-checked", compared); signs.classList.toggle("is-on", compared); dark.forEach((mark) => { mark.hidden = !compared; }); };
    compare.addEventListener("click", () => { compared = !compared; turn(); say(); go(); });

    // the step size, and what a first step of that size does to the loss
    const reading = document.createElement("b"), first = note(""), why = note("");
    const { slider, ends } = powerSlider("Step size", -2, 2, stepSize, ["small steps", "big steps"], (value) => { stepSize = value; sized(); }, () => relight("optimizer"));
    // A first step with no cap goes as far as one that is `over` times larger with it. So one line of losses is enough: for the steps with no cap it lies so much further left. The sizes run over four powers of ten, EACH in every one
    const EACH = 12, sizes = Array.from({ length: 4 * EACH + 1 + Math.ceil(EACH * Math.log10(over)) }, (_, i) => 10 ** (i / EACH - 2) / over), tried = [], aside = Math.log10(over) / 4;
    const across = (size) => (Math.log10(size) + 2) / 4;
    // These sizes lie far apart. Between two of them the line is a curve that leads on smoothly from those before to those after, in powers of ten like the sizes themselves: it comes within a hair of the losses there
    const bent = (losses) => losses.map(Math.log).flatMap((b, i, all) => (i + 1 === all.length ? [b] : [0, 0.25, 0.5, 0.75].map((t) => {
      const a = all[i - 1] ?? b, c = all[i + 1], d = all[i + 2] ?? c;
      return b + t * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a))) / 2;
    }))).map((v, i) => [i / (16 * EACH), Math.exp(v)]);
    let apart = Number(compared);                  // how far the line of the steps with no cap has moved away from the other, from 0 to 1
    const jump = (n) => lossAfter(n ? stepSize * over ** (apart - 1) : stepSize, 1, n ? Infinity : cap);      // where a first step of the chosen size takes the loss: with the cap, 0, or with none, 1
    const curve = lossChart(Math.ceil(1.75 * start), start, true), named = (loss) => (loss < BLOWN ? write(loss) : "blown up");
    const drawSizes = () => curve.draw([0.01, 0.1, 1, 10, 100].map((size) => [across(size), String(size)]), ...(apart > 0 ? [0, 1] : [0]).map((n) => ({
      points: bent(tried).map(([x, loss]) => [x - n * apart * aside, loss]).filter(([x]) => x > -0.001 && x < 1.001), ring: [across(stepSize), jump(n)], words: named(jump(n)) })));

    // The copies at work: the loss at each step, and under it the blame. seen: how many of its steps the line of each has run so far. It follows the steps that were taken
    const path = lossChart(Math.ceil(1.25 * start), start), strands = blameChart(Math.max(2 * cap, 1.25 * long), cap), status = note(""), length = note("");
    const seen = [practice, practice.twin].map(({ taken }) => taken);
    const drawPaths = () => {
      const both = compared ? [practice, practice.twin] : [practice], wide = Math.max(20, ...both.map((_, n) => seen[n]));
      const rows = (what, digits) => both.map((one, n) => {
        const k = Math.floor(seen[n]), part = seen[n] - k, list = one[what].slice(0, k + 1);      // of a step under way, only as much as the light has come
        if (part) list.push(list[k] + (one[what][k + 1] - list[k]) * part);
        const points = list.map((v, i) => [Math.min(i, seen[n]) / wide, v]);
        return { points, ring: points.at(-1), words: digits(one[what][Math.ceil(seen[n])]) };
      });
      path.draw([], ...rows("path", named));
      strands.draw([[0, "0"], [1, whole(wide) + " steps"]], ...rows("lengths", (v) => write(v)));
    };

    // how sure the copies are of each token that really came: a light under each token of the text
    const row = tokenRow(ids, (t) => { choose(t); expect(); }), expects = note("");
    const lights = (name) => ids.map(() => Object.assign(document.createElement("span"), { className: name })), bright = lights("surprise"), dark = lights("surprise is-twin");
    row.node.append(...bright, ...dark);
    const sure = (one, t) => one.now.chances[t][targets[t]] || 0;      // a copy that has blown up can give numbers that are none
    const expect = () => {
      row.mark(chosen);
      [[practice, bright], [practice.twin, dark]].forEach(([one, marks]) => marks.forEach((mark, t) => mark.style.setProperty("--level", (100 * sure(one, t)).toFixed(1) + "%")));
      expects.textContent = "After " + soFar(chosen) + " really came " + tokenName(targets[chosen]) + ". The copy gives it " + percent(sure(practice, chosen)) +
        (compared ? ", the one with no cap " + percent(sure(practice.twin, chosen)) : "") + ".";
    };

    // the words under the first chart. best and harm: the size a first step is best at, and from which on it does harm, for a step with no cap
    let best = 0, harm = 0;
    const roundUp = (v) => { const digit = 10 ** (Math.floor(Math.log10(v)) - 1); return Number((Math.ceil(v / digit) * digit).toPrecision(2)); };
    const saySizes = () => {
      first.textContent = "A first step of size " + stepSize + " takes the loss from " + start.toFixed(4) + " to " + write(jump(0), 4) +
        (!compared ? "" : over > 1 ? ", and with no cap to " + write(lossAfter(stepSize, 1, Infinity), 4) : ", with the cap and with none") + "." +
        (harm ? " It is best near size " + Number((best * over).toPrecision(1)) + ", and from size " + roundUp(harm * over) + " on it does harm" + (compared && over > 1 ? "; with no cap from size " + roundUp(harm) + " on." : ".") : "");
      why.textContent = !compared ? "A step changes the tables of the model all at once, and on the way to a score one multiplies the next. That is why a step only a little too big does so much harm."
        : over > 1 ? "With no cap a first step goes " + over.toFixed(2) + " times as far, so its line is the same one, moved along."
        : "For a first step the two are the same: the blame is " + long.toFixed(2) + " long, shorter than the cap, so there is nothing to cut.";
      curve.svg.setAttribute("aria-label", "The loss after a first step, by the size of the step, from 0.01 to 100. " + first.textContent);
    };
    // and under the two others: what has become of the copies, and what their blame means for the next step
    const sayPaths = () => {
      const { twin } = practice, now = practice.now.length;
      status.textContent = !practice.taken ? "No step taken yet. The loss on these " + T + " tokens is " + start.toFixed(4) + "." + (compared ? " Try size " + (DATA.trained ? 1 : 3) + " and " + MANY + " steps." : "")
        : "After " + stepsOf(practice) + " the loss " + (isBlown(practice) ? "has blown up: the steps were too big. Start over with a smaller size." : "is " + write(practice.now.loss, 4) + ".") +
          (!compared ? "" : isBlown(twin) ? " With no cap it blew up after " + stepsOf(twin) + "." : " With no cap it is " + write(twin.now.loss, 4) + ".");
      // how the blame with no cap ran away: its last lengths, as far back as each was longer than the one before
      const gone = twin.lengths.findIndex((v) => !(v < BLOWN)), all = twin.lengths.slice(0, gone < 0 ? undefined : gone + 1), from = all.findLastIndex((v, i) => i > 0 && v < all[i - 1]), away = all.slice(Math.max(from, all.length - 4, 0)).map((v) => write(v));
      length.textContent = compared && isBlown(twin) ? "With no cap one step too long made the blame longer, so the next step " + (twin.taken > 1 ? "was" : "would be") + " longer still: " + away.slice(0, -1).join(", ") + " and then " + away.at(-1) + "."
        : isBlown(practice) ? "" : "The blame is " + write(now) + " long now. " + (now > cap ? "The next step cuts it down to " + cap + ": the same direction, only less far." : "That is under the cap, so the next step uses all of it.") +
          (compared && practice.taken ? " With no cap it is " + write(twin.now.length) + " long, and all of it counts." : "");
      path.svg.setAttribute("aria-label", "The loss of the copy after each step. " + status.textContent);
      strands.svg.setAttribute("aria-label", "The length of the blame at each step, and the cap at " + cap + ". " + length.textContent);
    };
    const say = () => { saySizes(); sayPaths(); expect(); };
    const sized = () => {
      reading.textContent = stepSize;
      slider.setAttribute("aria-valuetext", stepSize);
      drawSizes();
      saySizes();
    };

    // Whatever moves here moves in one loop, and in each frame at most one step is worked out: that is what costs. The copy with no cap takes every step after the other one. When it joins in late it has some to catch up on
    let left = 0, running = false, frame = 0, since = 0;      // left: how many steps are still to come in one go
    const workStep = () => {
      const { twin } = practice;
      if (compared && !isBlown(twin) && twin.taken < practice.taken) takeStep(twin, practice.sizes[twin.taken]);
      else if (left > 0 && !isBlown(practice)) { left--; takeStep(practice, stepSize); }
      else return false;
      return true;
    };
    const tick = (time) => {
      frame = 0;
      if (!compare.isConnected) return;              // the visitor has gone to another part, or the other model has come
      const t0 = performance.now(), share = still ? 1 : 1 - Math.exp(-Math.max(0, Math.min(time - since, 50)) / 90);
      since = time;
      let worked = workStep();
      while (still && worked && performance.now() - t0 < 12) worked = workStep();
      if (still && worked) { frame = requestAnimationFrame(tick); return; }      // without motion all is shown at once, when the last step is taken
      if (worked || still) { sayPaths(); expect(); }
      if (running && !worked) {
        running = false;
        left = 0;
        many.textContent = TAKE_MANY;
        aloud("polite");
        sayPaths();
        expect();
        sendBlame();                                 // the drawing follows once the steps are taken
      }
      const to = [practice.taken, practice.twin.taken], was = apart;
      apart = near(apart, Number(compared), share, 0.01);
      seen.forEach((now, n) => { seen[n] = near(now, to[n], share, 0.02); });
      if (apart !== was) drawSizes();
      drawPaths();
      if (worked || running || apart !== Number(compared) || seen.some((now, n) => now !== to[n])) frame = requestAnimationFrame(tick);
    };
    const go = () => { if (!frame) { since = performance.now(); frame = requestAnimationFrame(tick); } };
    const aloud = (how) => [status, length, expects].forEach((node) => node.setAttribute("aria-live", how));      // or every one of many steps would be read out
    const take = (steps) => {
      if (running || isBlown(practice)) return;
      left = steps;
      running = true;
      aloud("off");
      go();
    };
    const { node: buttons, buttons: [, many] } = actionRow(["Take a step", () => take(1)], [TAKE_MANY, () => {
      if (running) { left = 0; return; }             // the button says Stop while the steps are taken
      take(MANY);
      if (running) many.textContent = "Stop";
    }], ["Start over", () => {
      left = 0;
      running = false;
      many.textContent = TAKE_MANY;
      aloud("polite");
      startPractice();
      seen.fill(0);
      sayPaths();
      expect();
      drawPaths();
      relight(...LEARNED);
    }]);

    const byHeart = note("This is learning " + T + " tokens by heart, which is not learning English. For that, every step must read other pieces of the stories" +
      (DATA.trained ? ", as each of the " + stepsBehind(DATA) + " behind this model did" : "") + ". That is the work of the ", partLink("training"), ".");
    const often = blame().unembedding.bias.indexOf(Math.min(...blame().unembedding.bias)), was = onShow().unembedding.bias[often], blamed = blame().unembedding.bias[often], used = blamed / over;
    const more = moreAbout(
      note("How long a blame is: every one of its " + whole(tablesIn(blame()).flat().reduce((sum, r) => sum + r.length, 0)) + " numbers squared, all of that added up, and the root of it. When it is longer than the cap, every number of it is made smaller by the same factor."),
      note("One of these numbers, in a first step of size 1: the bias of " + tokenName(often) + " is " + signed(was, 4) + " and its blame " + signed(blamed, 4) + (over > 1 ? ". The cap makes that " + signed(used, 4) : "") + ". It moves the other way, to " + signed(was - used, 4) + "."),
      note("In training the blame is the average over " + DATA.training.pieces + " pieces of text at once. They do not all point the same way, so it is shorter than that of one text, and steps of size " +
        DATA.training.facts.find(([name]) => name === "step size")[1] + " do well there. The cap is the same. It acts on the few steps that would go too far."),
      note("The dashed lines are the loss before the first of these steps."),
      note("The other parts of the page show the model itself, not this copy. In the drawing, the parts that learn show the copy while the optimizer is chosen, and its own block shows the step size."));

    box.append(heading("Step size: ", reading), slider, ends, block("compare-row", compare, signs),
      caption("The loss after one step, by the size of the step"), curve.svg, first, why,
      caption("Real steps, on a copy of the model: the loss after each"), buttons, path.svg, status,
      caption("How long the blame is after each"), strands.svg, length,
      caption("How sure the copy is of the token that really came after each one"), row.node, expects,
      byHeart, more);

    // What has to be tried out for this view: the line, the size a first step is best at and from which on it does harm, and Python's test cases. A little of it is done in each frame, so that nothing has to
    // wait for it: the line grows as it goes on, and the words come once all of it is known
    const cases = [...data.checks.map((one) => [...one, cap]), ...data.uncapped.map((one) => [...one, Infinity])];
    const work = (function* () {
      for (const size of sizes) { tried.push((yield* trying(size, 1, Infinity)).at(-1)); yield; }
      const [lowest] = bent(tried).reduce((low, point) => (point[1] < low[1] ? point : low)), worse = tried.findIndex((loss, i) => i > 4 * EACH * lowest && loss > start);
      best = 10 ** (4 * lowest - 2) / over;
      let [low, high] = [sizes[worse - 1], sizes[worse]];     // it lies between these two, and they close in on it
      for (let halved = 0; halved < 10; halved++) {
        const middle = Math.sqrt(low * high);
        if ((yield* trying(middle, 1, Infinity)).at(-1) > start) high = middle; else low = middle;
        yield;
      }
      harm = high;
      for (const [size, steps, , cap] of cases) { yield* trying(size, steps, cap); yield; }
    })();
    const allKnown = () => {
      drawSizes();
      saySizes();
      // Steps that make the loss leap up make every rounding larger with it: there the measure grows with the leap
      box.append(verdict("optimizer", cases, ([size, steps, want, cap]) => {
        const { value: losses } = trying(size, steps, cap).next();
        return Math.abs(losses.at(-1) - want) < 5e-6 + 1e-4 * (Math.max(...losses) - start);
      }));
    };
    turn();
    sized();
    say();
    drawPaths();
    if (compared) go();                              // the copy with no cap may have steps to catch up on
    requestAnimationFrame(() => inSlices(work, compare, allKnown, () => still || drawSizes()));
  },

  training(data, box) {
    const [steps, onTraining, onUnseen, wrote] = [0, 1, 2, 3].map((n) => data.moments.map((row) => row[n])), end = steps.length - 1, lowest = Math.min(...onUnseen);
    const levels = DATA.loss.levels.slice(1), [noIdea, common, floor] = levels.map(([, value]) => value);
    const inWords = (n) => n.toLocaleString("en-US"), stepsIn = (n) => inWords(n) + (n === 1 ? " step" : " steps"), whole = (share) => (share < 1 && share > 0.99 ? 99 : Math.round(100 * share)) + "%";      // 100% only for all of it
    const reading = (words = "") => Object.assign(document.createElement("b"), { textContent: words }), mean = (row) => row.reduce((sum, v) => sum + v, 0) / row.length;
    const atOnce = data.pieces * data.piece, inStory = data.tokens / data.stories;       // how many tokens one step reads, and how many a story has
    const acts = actsOf(onUnseen, common, floor), back = acts[2]?.[1] ?? steps.length;      // back: the moment from which it uses the tokens before the last one

    // the screen: how far the training is, and what the model writes then
    const count = reading(), unit = document.createElement("span"), head = block("run-count", count, unit), read = note(""), screen = letterTiles(Math.max(...wrote.map((ids) => ids.length)));

    // What it has learned, first picture: what follows what, as light in rings, and one row of it pulled out. The model reads the text before a token too, so a row is what it expected on average
    const across = data.common, down = across.slice(0, 24), [truth, ...tables] = [data.counted, ...data.follows].map((letters) => Array.from(letters.slice(0, down.length * across.length), rootOf));
    const table = lightTable(down, across, truth), frameRow = table.grid.frame("picked"), rings = tables.map((roots) => filled(roots, truth));
    const bars = document.createElement("ol"), five = Array.from({ length: 5 }, () => {
      const li = meterRow("", 0, ""), [letter, light, value] = li.children, tube = Object.assign(document.createElement("span"), { className: "tube" });
      light.before(tube);
      bars.append(li);
      return { letter, tube, light, value };
    });
    bars.className = "top5 tubes";
    let picked = Math.max(down.indexOf(exampleIds()[chosen]), 0), pulled = picked;       // the row the visitor chose, and the one pulled out now: that under the pointer, if there is one
    const pull = (r = pulled) => {
      pulled = r;
      picker.value = down[r];
      frameRow(r, 0, 1, across.length);
      const at = (roots, c) => roots[r * across.length + c], order = ranked(across.map((_, c) => at(truth, c))).slice(0, five.length);
      const most = Math.max(...[truth, ...tables].flatMap((roots) => order.map((c) => at(roots, c)))), wide = (root) => 100 * (root / most) ** 2 + "%";      // one scale for all moments, so that only the light moves
      five.forEach(({ letter, tube, light, value }, n) => {
        const now = at(tables[moment], order[n]);
        letter.textContent = glyph(across[order[n]]);
        tube.style.width = wide(at(truth, order[n]));
        light.style.width = wide(now);
        value.textContent = now ** 2 < 0.005 ? "<1%" : "~" + Math.round(100 * now ** 2) + "%";      // the chances were rounded on the way here: a percent can be one off, or two
      });
    };
    const pick = (r) => { replayed = true; picked = r; pull(r); }, picker = tokenPicker((id) => pick(down.indexOf(id)), down);
    picker.setAttribute("aria-label", "The token that came last");
    pull();
    pointAt(table.grid, { clear: () => pull(picked) }, (r) => r !== pulled && pull(r), pick);
    const signs = block("known-signs", ...["seen in the stories", "expected by the model"].map((words) => Object.assign(document.createElement("span"), { textContent: words })));
    const knows = block("known", table.node, block("known-side", signs, note("Down: the last token. Across: the next one."), block("known-row", heading("After ", picker), bars)));

    // The second picture: the example as the model of that moment reads it. Where each head looks, and under each letter a light: how sure the model was of the one that came next
    const ids = exampleIds(), T = ids.length, shares = data.example.map(([, heads]) => heads.map((letters) => ids.map((_, t) => Array.from(letters.slice(t * T, t * T + t + 1), shareOf))));
    // Where a head looks as it did a moment before the two moments have one picture, so it need not be drawn again
    const looks = [];
    for (const heads of shares) looks.push(lightsOf(heads, looks.at(-1), 0.012));
    const hold = (t, dragged) => { replayed = true; if (!dragged) held = t === held ? -1 : t; point(dragged ? t : held); }, { node: tiers, row, show: light } = arcade(ids, (t) => point(t < 0 ? held : t), hold);      // a second press lets go
    const lights = ids.map(() => Object.assign(document.createElement("span"), { className: "knew" })), sureness = reading(), said = note("");
    const legend = block("run-key", block("", heading("where each token looks back"), heading("how sure it was of the next one: ", sureness)), said);
    let held = -1, seen = -1;                        // the letter the visitor took, and the one on show now: that under the pointer, if there is one. -1 is all of them
    const letters = [...row.node.querySelectorAll("button")];
    tiers.setAttribute("role", "group");
    tiers.setAttribute("aria-label", "Where the " + HEADS + " heads look back in the example at this moment");
    const point = (t) => {
      seen = t;
      row.mark(t);
      light(looks[moment], t);
      letters.forEach((letter, s) => letter.style.setProperty("--share", mean(shares[moment].map((table) => table[t]?.[s] ?? 0)).toFixed(2)));      // the letters it takes from light up with it
      legend.classList.toggle("is-read", t >= 0);
      said.setAttribute("aria-live", t === held ? "polite" : "off");         // or every letter the pointer crosses would be read out
      if (t >= 0) said.textContent = "After " + soFar(t) + " came " + tokenName(DATA.loss.targets[t]) + ": the model gave it " + percent(data.example[moment][0][t]) + ".";
    };
    row.node.append(...lights);

    // One stage for the two, so that the film shows the one that moves: the rings, until the model begins to look back. Once the visitor has chosen a picture, that one stays
    const pictures = [knows, block("run-film", tiers, legend)], stage = block("run-stage", ...pictures);
    let kept = -1;                                   // the picture the visitor chose, or -1
    const onStage = () => (kept < 0 ? Number(moment >= back) : kept);
    const { node: choice, buttons: views } = actionRow(...["what follows what", "looking back"].map((words, nth) => [words, () => { replayed = true; kept = nth; show(); }]));
    choice.classList.add("is-choice");

    // the time axis: a slider, and all that is known of the moments under it
    const NEAR = 8, nearby = data.looks[0].map((_, h) => data.looks.map((heads) => heads[h].slice(0, NEAR).reduce((sum, v) => sum + v, 0)));      // for each head, at each moment: how much of its attention a token gives to the last eight, itself among them
    const flat = nearby[0][0], turns = nearby.map((line) => line.findIndex((v) => v > 2 * flat)), turn = Math.min(...turns);      // what that is while a head looks everywhere alike. The moment by which each has come down from there, and the first of these
    const slider = Object.assign(document.createElement("input"), { type: "range", min: 0, max: end, step: 1 });
    slider.setAttribute("aria-label", "Moment of the training");
    const loss = runChart(104, lowest, noIdea, [onTraining, onUnseen], [...levels.map(([words, v]) => [words, v, v === floor ? "is-under" : ""]), ["", lowest]], (v) => v.toFixed(2)), [unseen, trainingText, near] = [reading(), reading(), reading()];
    loss.svg.setAttribute("aria-label", "The loss on unseen text falls from " + onUnseen[0].toFixed(2) + " to " + onUnseen[end].toFixed(2) + ", in two falls: to " + onUnseen[turn - 1].toFixed(2) + " by step " + inWords(steps[turn - 1]) +
      ", where it had almost come to a stop, and from there on once more.");
    // the heads come down one after another, and one of them goes on looking farther back than the others
    const far = nearby.reduce((most, line, h) => (line[end] < nearby[most][end] ? h : most), 0), close = nearby.flatMap((_, h) => (h === far ? [] : [h]));
    const atMoment = (i) => { const all = nearby.map((line) => whole(line[i])).sort((a, b) => parseInt(a) - parseInt(b)), [low, high] = [all[0], all.at(-1)]; return low === high ? low : parseInt(low) + " to " + high; };
    const learned = runChart(60, 0, 1, [rings, ...nearby], [["", 1], ["", 0]], whole, [["what follows what", rings], ["looking back", nearby[turns.indexOf(turn)]], ["head " + far, nearby[far], true]]), ringsNow = reading();
    learned.svg.setAttribute("aria-label", "How full the rings are: " + whole(rings[0]) + " before any training, " + whole(rings[back - 1]) + " by step " + inWords(steps[back - 1]) + ", and " + whole(rings[end]) + " at the end. How much attention goes to the last " + NEAR + " tokens: " +
      whole(flat) + " in every head at first. " + nearby.map((line, h) => "Head " + h + ": " + whole(line[turns[h]]) + " by step " + inWords(steps[turns[h]]) + ", " + whole(line[end]) + " at the end.").join(" "));
    const ticks = block("run-ticks", ...steps.flatMap((n, i) => {
      if (!/^(0|10*)$/.test(n) && i < end) return [];        // only 0, 1, 10, 100 and so on, and the last
      const tick = document.createElement("span");
      tick.textContent = inWords(n);
      tick.style.setProperty("--at", i / end);
      tick.classList.toggle("is-last", i === end);
      return [tick];
    }));
    const tracks = block("run-tracks", heading("The loss on unseen text: ", unseen, ", on the training text: ", trainingText), loss.node,
      heading("Rings filled: ", ringsNow, ", attention on the last " + NEAR + " tokens: ", near), learned.node, ticks);
    const names = acts.map(([name]) => Object.assign(document.createElement("span"), { textContent: name }));
    const actRow = block("run-acts", ...names), story = note(""), film = block("run", slider, tracks, actRow);
    actRow.style.gridTemplateColumns = acts.map(([, from], n) => (acts[n + 1]?.[1] ?? steps.length) - from + "fr").join(" ");
    for (const node of [head, read, stage, legend, story, film]) node.setAttribute("aria-live", "off");       // or every moment would be read out while the run is replayed

    // what happens at a moment, told by its numbers
    const [often, next] = DATA.text.alphabet.map(([ch]) => NAMED[ch] || '"' + ch + '"'), rises = onUnseen.flatMap((v, i) => (v > onUnseen[i - 1] ? [i] : []));
    const known = () => onUnseen[moment] - floor < 0.02 * (noIdea - floor), worse = () => rises.length === 1 && rises[0] === moment;      // it knows nearly all that the last token alone can tell; the only moment with a higher loss than the one before
    // beside the table
    const tellRings = (act) => {
      if (!moment) return "No training yet: a little light everywhere, and the rings are nearly empty. It writes noise.";
      if (moment === end) return "The rings are hardly fuller than at step " + inWords(steps[back]) + ", yet the loss has fallen from " + onUnseen[back].toFixed(2) + " to " + onUnseen[end].toFixed(2) + ". What the model expects after a token now depends on the text before it. A row is an average over all its places and cannot show that.";
      if (worse() && tables[moment][0] < tables[moment - 1][0] / 2) return "It is finding out which tokens are common. Only here is the loss higher than a moment before: the column of " + often + " has gone dark again.";
      if (act === 0) return "It is finding out which tokens are common: the columns of " + often + " and " + next + " light up first. Every row is still about the same, whatever token came last.";
      if (act === 1) return known() ? "The rings are nearly full. It knows nearly all that the last token alone can tell, and the loss has almost come to a stop."
        : rings[moment] >= 0.9 ? "The rings are nearly full: it knows nearly all that the last token alone can tell. It has learned what follows what."
        : "Now the last token counts: the rows begin to differ, and the light moves into the rings. The rows at the top, those of the common tokens, come first.";
      return moment < turn ? "The rings are nearly full, yet the loss is now under the line that no model can cross that sees only the last token: it has begun to use those before it."
        : "The loss falls a second time, and the rings get hardly any fuller. What the model learns now is to use the tokens before the last one, and that this table cannot show.";
    };
    // beside the arches
    const tellArches = (act) => {
      const down = turns.flatMap((when, h) => (when === moment ? [h] : [])), of = (i) => inOneLine([...new Set(down.map((h) => whole(nearby[h][i])))]);      // the heads that come down at this moment, and their share for the last tokens
      if (!moment) return "No training yet: each head looks at all the tokens before alike, so all " + HEADS + " make the same even dome, and hardly a light is on.";
      if (moment === end) return "Now " + headsBy(close) + " give at least " + whole(Math.min(...close.map((h) => nearby[h][end]))) + " of their attention to the last " + NEAR + " tokens. Head " + far + " gives " + whole(nearby[far][end]) + ": it looks further back. That is enough to get most short words right and to shape a sentence, not to follow a story.";
      if (down.length) return (moment === turn ? "Here it turns: the arches of " + headsBy(down) + " come down first. " : "Now the arches of " + headsBy(down) + " come down too. ") + "These heads give " + of(moment) + " of their attention to the last " + NEAR + " tokens, " + of(moment - 1) + " a moment ago. " +
        (moment === turn ? "The lights come on, and the loss falls a second time." : "More lights come on.");
      if (act === 0) return "It is finding out which tokens are common, such as " + often + " and " + next + ". Its heads still look everywhere alike." + (worse() ? " Only here is the loss higher than a moment before." : "");
      if (act === 1) return known() ? "It knows nearly all that the last token alone can tell, and the loss has almost come to a stop."
        : "Now the last token counts: it learns what tends to follow each one. Its heads still look at all those before it alike, so it cannot tell which stood where.";
      return moment < turn ? "The loss is now under the line that no model can cross that sees only the last token: it has begun to use those before it. The arches hardly show it yet."
        : headsBy(close)[0].toUpperCase() + headsBy(close).slice(1) + " keep to the last few tokens, so the model knows how a word began: words come out. Head " + far + " goes on looking further back.";
    };

    const paint = () => {
      if (!onStage()) { table.show(tables[moment]); pull(); }
      if (onStage() || kept < 0) point(seen);        // while the run chooses, the arches are ready when their turn comes. Out of sight for good, they need not follow
    };
    const show = () => {
      const now = steps[moment], tokens = now * atOnce, act = acts.findLastIndex(([, from]) => from <= moment), shown = onStage();
      count.textContent = inWords(now);
      unit.textContent = now === 1 ? " step" : " steps";
      read.textContent = now ? inWords(tokens) + " tokens read, about " + inWords(Number((tokens / inStory).toPrecision(2))) + " stories' worth" : "nothing read yet";
      screen.show(wrote[moment], fitsAt(moment));
      screen.node.setAttribute("aria-label", "After " + stepsIn(now) + " it writes: " + wrote[moment].map(glyph).join(""));
      slider.value = moment;
      slider.setAttribute("aria-valuetext", "after " + stepsIn(now) + ", loss " + onUnseen[moment].toFixed(2) + ", " + atMoment(moment) + " of its attention on the last " + NEAR + " tokens");
      film.style.setProperty("--at", moment / end);
      loss.to(moment);
      learned.to(moment);
      if (pictures[1 - shown].contains(document.activeElement)) views[shown].focus({ preventScroll: true });      // that picture goes out of sight: the keyboard goes on at the button of the other
      pictures.forEach((picture, nth) => picture.classList.toggle("is-off", nth !== shown));
      views.forEach((b, nth) => b.setAttribute("aria-pressed", nth === shown));
      table.grid.svg.setAttribute("aria-label", "What follows what " + (now ? "after " + stepsIn(now) : "before any training") + ": a row for each of the " + down.length + " most common tokens, and in it a light for each of " + across.length + " that could follow.");
      if (still) paint(); else requestAnimationFrame(() => requestAnimationFrame(paint));       // the pictures come a frame after all the rest: painting them is as much work again
      data.example[moment][0].forEach((chance, t) => lights[t].style.setProperty("--sure", Math.sqrt(chance).toFixed(2)));
      sureness.textContent = whole(mean(data.example[moment][0])) + " on average";
      unseen.textContent = onUnseen[moment].toFixed(4);
      trainingText.textContent = onTraining[moment].toFixed(4);
      ringsNow.textContent = whole(rings[moment]);
      near.textContent = atMoment(moment);
      names.forEach((name, n) => name.classList.toggle("is-now", n === act));
      story.textContent = (shown ? tellArches : tellRings)(act);
      const other = MODELS.find(({ trained }) => trained === now && trained !== DATA.trained);
      if (other) story.append(" ", actionLink("Show this model in every part", () => {
        turnTo(other);
        choices[MODELS.indexOf(other)].focus({ preventScroll: true });     // this link is gone with the old view: the keyboard goes on at the switch, which says the same
      }));
    };

    // To a moment: on the stairs in the drawing, and here. The drawing goes first: it asks how large it is, and after show() the browser would have to work that out anew
    const go = (to) => { moment = to; replayed = true; run(); show(); };
    // The run is replayed moment by moment. In the drawing a light goes round the loop from each to the next. Where heads come down it takes its time
    const WATCH = "Watch it learn", beat = (to) => (turns.some((when) => to === when || to === when + 1) ? 1100 : 440);      // ms from one moment to the next
    let coming = 0;                                  // the timer of the next moment, 0 when the run stands still
    const halt = () => { if (coming) { clearTimeout(coming); coming = 0; button.textContent = WATCH; } };
    const wait = () => { coming = setTimeout(onward, beat(moment + 1)); };
    const onward = () => {
      if (!film.isConnected) return;                 // the visitor has gone to another part
      if (moment === end) return halt();
      sendBlame(beat(moment + 1));
      go(moment + 1);
      wait();
    };
    const play = () => {
      button.textContent = "Stop";
      if (moment === end) go(0);
      wait();
    };
    const { node: buttons, buttons: [button] } = actionRow([WATCH, () => (coming ? halt() : play())]);
    slider.addEventListener("input", () => { halt(); go(Number(slider.value)); });
    const press = (e) => {                           // everything under the slider can be pressed and dragged too
      const { left, width } = tracks.getBoundingClientRect(), to = Math.round(clamp(((e.clientX - left) / width * AXIS.wide - AXIS.from) / AXIS.over) * end);
      halt();
      replayed = true;
      if (to !== moment) go(to);
    };
    tracks.addEventListener("click", press);
    tracks.addEventListener("pointermove", (e) => { if (e.buttons) press(e); });
    // The first time it is replayed by itself: once half of the charts can be seen, with the arches over them, and the first light has gone round the loop. Not when the visitor is reading a token by then
    if (!still && !replayed && moment === end) {
      const eye = new IntersectionObserver(([{ isIntersecting }]) => {
        if (!isIntersecting) return;
        eye.disconnect();
        setTimeout(() => { if (film.isConnected && !replayed) play(); }, touring() ? ROUND : 600);
      }, { threshold: 0.5 });
      eye.observe(tracks);
    }

    const gap = Math.max(...onUnseen.map((v, i) => Math.abs(v - onTraining[i]))), at = data.places;
    const inTable = down.reduce((sum, id) => sum + (new Map(DATA.text.alphabet).get(DATA.tokenizer.tokens[id]) ?? 0), 0) / data.tokens;      // the share of the stories that its rows make up
    const more = moreAbout(
      note("The table has a row for each of the " + down.length + " most common tokens, the most common first: almost " + Math.ceil(100 * inTable) + " of 100 tokens in the stories are one of these. The larger a ring or a light, the likelier that token comes next. How full the rings are is how much of their whole area is lit. A letter on the left lights up as the rings of its row fill."),
      note("The model reads the text before a token too, so what it expects after it differs from place to place. A row of the table holds the average over all the places of its token in a long stretch of unseen text."),
      note("How much the tokens before help, after " + stepsIn(steps[end]) + ": with one token to go on, the loss on unseen text is " + at[0].toFixed(2) + ", with 5 it is " + at[4].toFixed(2) + ", with " + NEAR + " it is " + at[NEAR - 1].toFixed(2) + ". More than that helps little: " + mean(at.slice(NEAR)).toFixed(2) + " on average."),
      note("The luck it writes with is the same at every moment, so only the model differs. How a letter is drawn is shown in ", partLink("next"), "."),
      note("The loss says how surprised the model is by the token that really comes next. Unseen text is other stories: the model never trains on them. The wide line behind is the loss on the text it does train on. The two are never more than " + gap.toFixed(4) + " apart, so the model is not learning the stories by heart."),
      note("Attention is measured on unseen text too, where at least 15 tokens stand before the one that looks. Before any training it is spread evenly over all the tokens so far. How the number of heads was chosen is told in ", partLink("attention"), "."),
      note("In the drawing, each of the " + steps.length + " moments is a stair, as high as the loss still is above the lowest of the run. The light stands on the one you see here."));
    box.append(block("run-head", head, ...(still ? [] : [buttons])), read,                    // without motion there is nothing to watch: the slider does it all
      heading("What it writes after ", reading('"' + DATA.text.start.slice(0, DATA.text.example) + '"')), screen.node,
      note("The brighter, the better it fits the text before it."),
      block("run-learned", caption("What it has learned"), choice), stage, story, film, more);
    show();
    inSlices((function* () { for (const nth of steps.keys()) if (!fits[nth]) yield* fitting(nth); })(), film);      // how well the letters fit, for all moments ahead: the replay and the slider will ask for it
  },

  next(data, box) {
    const V = DATA.tokenizer.tokens.length, MANY = 50, WRITE = "Write up to " + MANY + " more", most = onShow().position.table.length;      // most: how many tokens the model can read at once
    if (last.temperature !== temperature) {          // softmax was changed since: the same point falls on a ruler with other pieces
      written.pop();
      drawToken(last.point);
    }

    const story = document.createElement("pre");
    story.className = "story";
    story.setAttribute("aria-live", "off");          // or every single token would be read out while the model writes
    const mark = story.appendChild(document.createElement("mark")), signs = [];       // the example lies in the mark. signs: one for each token of the text
    const strip = ruler(V);
    const readout = cellReadout("Point at the ruler to read a piece.");
    const line = note(""), byPlace = DATA.training.places, before = byPlace.slice(0, -1);      // the loss at each place, on unseen text
    const lastPlace = " From here on every token is guessed from the last place, where the model does a little worse: there its loss on unseen text is " + byPlace.at(-1).toFixed(2) + ", at the places before it " + (before.reduce((sum, v) => sum + v, 0) / before.length).toFixed(2) + " on average.";

    const show = () => {
      while (signs.length < written.length) {
        const id = written[signs.length], given = signs.length < DATA.text.example, sign = (given ? mark : story).appendChild(document.createElement("span"));
        sign.className = given ? "" : id < 2 ? "is-new is-special" : "is-new";
        sign.textContent = id < 2 ? glyph(id) : DATA.tokenizer.tokens[id];
        signs.push(sign);
      }
      const gone = Math.max(0, written.length - most);           // how many tokens at the start the model no longer reads
      signs.forEach((sign, i) => { sign.classList.toggle("is-latest", i === signs.length - 1); sign.classList.toggle("is-gone", i < gone); });
      story.scrollTop = story.scrollHeight;
      strip.draw(last);
      strip.svg.setAttribute("aria-label", "The " + V + " probabilities side by side, from 0 to 1. The point fell at " + last.point.toFixed(3) + ", on " + tokenName(last.token) + ".");
      line.textContent = "The point fell at " + last.point.toFixed(3) + ", on " + tokenName(last.token) + ". Its piece takes up " + percent(last.chances[last.token]) +
        " of the ruler. It joins the text" + (isOver() ? " and closes it: the model stops writing here." : ", and the whole model runs again" + (gone ? ", on the last " + most + " tokens. It cannot read more at once: what is grey is out of its sight." + (DATA.trained ? lastPlace : "") : "."));
      readout.clear();
    };
    // What the next draw needs is read ahead, a little in each frame: a text that has outgrown the model has to be read anew for every token
    const readAhead = (done) => inSlices(readingOn(written, readSoFar), story, done);

    let left = 0;                                    // how many tokens are still to come in one go
    const once = (draw) => {
      left = 0;
      draw();
      show();
      if (!still) strip.fall();
      sendArm();
      readAhead();
    };
    const writeOn = () => {
      if (left > 0 && story.isConnected) {           // the visitor may have gone to another part
        const t0 = performance.now();
        do { drawToken(); left = isOver() ? 0 : left - 1; } while (still && left > 0 && performance.now() - t0 < 30);
        if (!still || !left) { show(); sendArm(); }  // without motion the text does not grow before the eyes: it is there at once
        readAhead(() => setTimeout(writeOn, still ? 0 : 90 - (performance.now() - t0)));
      } else {
        left = 0;
        many.textContent = WRITE;
        if (story.isConnected && signs.length < written.length) { show(); sendArm(); }      // stopped before all of it was there
      }
    };
    const { node: buttons, buttons: [, many] } = actionRow(["Draw the next token", () => once(drawToken)], [WRITE, () => {
      if (many.textContent !== WRITE) { left = 0; return; }      // the button says Stop while the model writes, and until it has stopped
      left = MANY;
      many.textContent = "Stop";
      writeOn();
    }], ["Start over", () => once(() => { signs.splice(DATA.text.example).forEach((sign) => sign.remove()); startOver(); })]);

    strip.svg.addEventListener("pointermove", (e) => {
      const j = strip.tokenAt(e);
      readout.show(percent(last.chances[j]), " of the ruler belongs to " + tokenName(j));
    });
    strip.svg.addEventListener("pointerleave", readout.clear);

    box.append(caption("The text so far. After the example, the model writes"), story, buttons,
      caption("The draw: the " + V + " probabilities side by side, and a random point"), strip.svg, readout.node, line,
      note("In the drawing, " + BARS + " bars stand for this ruler: the likeliest tokens and the drawn one, in the same order. The arm fetches the drawn one, even when another bar is fuller."),
      heading("Temperature: " + temperature + ", set in ", partLink("softmax")),
      note("The wider a piece, the more often the point falls on it. A lower temperature makes the widest piece wider still." +
        (DATA.trained && DATA.next.round ? " Always taking that piece would send this model round in circles: after the example it would end up writing the same words over and over, from \"" + DATA.next.round.split(" ").slice(0, 4).join(" ").replace(/\W+$/, "") + "\" on, and never stop." : "")),
      note("Drawing END stops the writing: END closes every story in the training text. " + (DATA.trained ? "After " + stepsBehind(DATA) + " of training, the model draws it almost only where a sentence ends."
        : "This model has had no training, so it writes noise and stops by chance.")),
      ...(DATA.trained ? [note("The model reads what it has written so far, so it knows how a word began. At temperature 1 its short words are nearly all real, its long ones mostly made up, and the sentences make no sense yet. At 0.5 more than nine words in ten are real, as long as it can still see the whole text.")] : []));
    show();
    // Python's test cases: from the same random points it must write the same text. That is work for some frames, so the line comes a little later
    const writing = function* () {
      const texts = [];
      for (const [points] of data.checks) {
        const ids = exampleIds(), text = example().slice();
        for (const point of points) {
          ids.push(under(softmax(scoresAfter(ids, text), 1).chances, point));
          if (ids.at(-1) === 0) break;               // END
          yield;
        }
        texts.push(String(ids.slice(DATA.text.example)));
      }
      return texts;
    };
    inSlices(writing(), story, (texts) => box.append(verdict("model", data.checks, (check) => texts[data.checks.indexOf(check)] === String(check[1]))));
    readAhead();
  },
};
