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

// a grid of coloured cells as one SVG; value(r, c) is the number shown in each cell
const heatGrid = (rows, cols, px, py, gutter, colour, value) => {
  const W = gutter + cols * px, H = rows * py;
  const svg = svgNode("svg", { class: "heat", viewBox: "0 0 " + W + " " + H, role: "img" });
  let paint;
  if (rows * cols > 500) {
    // A big table is one picture, with the lines between the cells drawn over it.
    // One element for each of thousands of cells makes a part slow to open on a small machine.
    const image = svgNode("image", { x: gutter, width: cols * px, height: H, preserveAspectRatio: "none" });
    let lines = "";
    for (let c = 1; c <= cols; c++) lines += "M" + (gutter + c * px - 0.5) + " 0V" + H;
    for (let r = 1; r <= rows; r++) lines += "M" + gutter + " " + (r * py - 0.5) + "H" + W;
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
const scaleLegend = (scale) => {
  const box = document.createElement("div");
  box.className = "scale";
  box.setAttribute("aria-hidden", "true");
  const bar = document.createElement("div");
  bar.style.background = "linear-gradient(90deg, " + [NEG, MID, POS].map(rgb).join(", ") + ")";
  const ends = document.createElement("div");
  for (const text of ["−" + scale.toFixed(2), "0", "+" + scale.toFixed(2)]) {
    const span = document.createElement("span");
    span.textContent = text;
    ends.appendChild(span);
  }
  box.append(bar, ends);
  return box;
};

// the line that names the number under the pointer
const cellReadout = (idle = "Point at a cell to read its number.", digits = 3) => {
  const node = document.createElement("p");
  node.className = "cell-readout";
  node.setAttribute("aria-live", "off");
  const clear = () => { node.textContent = idle; };
  const show = (value, text, shown = digits) => {
    const b = document.createElement("b");
    b.textContent = signed(value, shown);
    node.replaceChildren(b, text);
  };
  clear();
  return { node, show, clear };
};

// the folded list of every number in a vector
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
      li.textContent = (labels ? labels[i] + " " : "") + signed(v, digits);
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
  // the first token that comes back later in the text, else the first token
  const start = Math.max(ids.findIndex((id) => ids.indexOf(id) !== ids.lastIndexOf(id)), 0);
  return { node, mark, start };
};

// thin vertical bars on a common zero line, between lo and hi
const barChart = (count, lo, hi, format) => {
  const GUTTER = 44, PX = 6, TOP = 16, PLOT = 140;
  const W = GUTTER + count * PX, H = TOP + PLOT + 6;
  const y = (v) => TOP + (hi - v) / (hi - lo) * PLOT;
  const svg = svgNode("svg", { class: "bars", viewBox: "0 0 " + W + " " + H, role: "img" });
  for (const v of lo < 0 ? [hi, 0, lo] : [hi, 0]) {
    const text = svgNode("text", { class: "tick", x: GUTTER - 6, y: y(v) });
    text.textContent = v === 0 ? "0" : format(v);
    const line = svgNode("line", { class: v === 0 ? "tick-line is-zero" : "tick-line", x1: GUTTER, x2: W, y1: y(v), y2: y(v) });
    svg.append(line, text);
  }
  const bars = [];
  for (let i = 0; i < count; i++) {
    const bar = svgNode("rect", { class: "bar", x: GUTTER + i * PX + 1, width: PX - 2 });
    bars.push(bar);
    svg.appendChild(bar);
  }
  const outline = svgNode("rect", { class: "hover-cell", x: 0, y: TOP, width: PX, height: PLOT, visibility: "hidden" });
  const tag = svgNode("text", { class: "bar-label", visibility: "hidden" });
  svg.append(outline, tag);
  let shown = [];
  const draw = (values) => {
    shown = values;
    bars.forEach((bar, i) => {
      const v = values[i];
      bar.setAttribute("y", Math.min(y(0), y(v)));
      bar.setAttribute("height", Math.abs(y(0) - y(v)));
      bar.setAttribute("fill", rgb(v >= 0 ? POS : NEG));
    });
  };
  const indexAt = (e) => {
    const box = svg.getBoundingClientRect();
    const i = Math.floor(((e.clientX - box.left) * W / box.width - GUTTER) / PX);
    return i >= 0 && i < count ? i : null;
  };
  const frame = (i) => {
    if (i === undefined) return outline.setAttribute("visibility", "hidden");
    outline.setAttribute("x", GUTTER + i * PX);
    outline.setAttribute("visibility", "visible");
  };
  const label = (i, text) => {
    if (i === undefined) return tag.setAttribute("visibility", "hidden");
    tag.setAttribute("x", GUTTER + i * PX + PX / 2);
    tag.setAttribute("y", (shown[i] >= 0 ? y(shown[i]) : y(0)) - 4);
    tag.textContent = text;
    tag.setAttribute("visibility", "visible");
  };
  return { svg, draw, indexAt, frame, label };
};

// the ids of the example this page follows through every part
const exampleIds = () => DATA.ids.sample.slice(0, DATA.text.example).map((pair) => pair[1]);

let chosen = -1;                                 // which token of the example the visitor last picked, the same in every view

// a heat map of a whole data part: one column per token of the example, too small to read
const chipGrid = (data, rowHeight, prefix, unit) => {
  const T = data.table.length, C = data.table[0].length;
  const grid = heatGrid(C, T, 12, rowHeight, 0, colourScale(data.scale), (r, c) => data.table[c][r]);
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
  vectors: () => chipGrid(DATA.vectors, 2, "The vectors of the example: ", "numbers"),
  logits: () => chipGrid(DATA.logits, 1.5, "The scores for the example: ", "scores"),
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

    let wrong = 0;
    for (const [text, want] of data.checks) {
      const got = encode(text, tokens);
      const same = got.length === want.length && got.every((id, i) => id === want[i]);
      console.assert(same, "tokenizer differs from Python on: " + text);
      if (!same) wrong++;
    }
    const verdict = document.createElement("p");
    verdict.className = wrong ? "count is-bad" : "count";
    const n = data.checks.length;
    verdict.textContent = wrong
      ? "Differs from the Python tokenizer on " + wrong + " of " + n + " test cases."
      : "Matches the Python tokenizer on all " + n + " test cases.";
    box.append(verdict);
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
    const outline = big.frame("hover-cell");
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
      if (t >= 0) chosen = t;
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

    big.svg.addEventListener("pointermove", (e) => {
      const at = big.cellAt(e);
      if (!at) { outline(); return readout.clear(); }
      outline(at[0], at[1]);
      read(at[0], at[1]);
    });
    big.svg.addEventListener("pointerleave", () => { outline(); readout.clear(); });
    big.svg.addEventListener("click", (e) => {
      const at = big.cellAt(e);
      if (!at) return;
      pick(at[0]);
      read(at[0], at[1]);
    });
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
    const t0 = chosen >= 0 ? chosen : row.start;
    pick(ids[t0], t0);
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
    const outline = grid.frame("hover-cell");
    row.node.append(grid.svg);

    const readout = cellReadout();
    const read = (r, c) => readout.show(table[c][r],
      " is number " + (r + 1) + " of " + C + " for " + tokenName(ids[c]) + " (token " + (c + 1) + " of " + T + ")");
    grid.svg.addEventListener("pointermove", (e) => {
      const at = grid.cellAt(e);
      if (!at) { outline(); return readout.clear(); }
      outline(at[0], at[1]);
      read(at[0], at[1]);
    });
    grid.svg.addEventListener("pointerleave", () => { outline(); readout.clear(); });
    grid.svg.addEventListener("click", (e) => {
      const at = grid.cellAt(e);
      if (!at) return;
      pick(at[1]);
      read(at[0], at[1]);
    });

    const line = note("");                           // says which token is picked
    const numbers = numberList();

    const pick = (t) => {
      chosen = t;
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
    pick(chosen >= 0 ? chosen : row.start);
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
      chosen = t;
      scored = best(t);
      update();
      readout.clear();
    });
    if (chosen < 0) chosen = row.start;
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
    const wire = (g, read, clickable) => {
      const outline = g.frame("hover-cell");
      g.svg.addEventListener("pointermove", (e) => {
        const at = g.cellAt(e);
        if (!at) { outline(); return readout.clear(); }
        outline(at[0], at[1]);
        read(at[0], at[1]);
      });
      g.svg.addEventListener("pointerleave", () => { outline(); readout.clear(); });
      if (!clickable) return;
      g.svg.addEventListener("click", (e) => {
        const at = g.cellAt(e);
        if (!at) return;
        scored = at[1];
        update();
        read(at[0], at[1]);
      });
    };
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
    const ids = data.tokens, table = data.table;
    const T = ids.length, V = table[0].length;

    const row = tokenRow(ids, (t) => pick(t));
    const chart = barChart(V, -data.scale, data.scale, (v) => signed(v, 3));
    const readout = cellReadout("Point at a bar to read its score.", 4);
    let picked = 0;

    chart.svg.addEventListener("pointermove", (e) => {
      const j = chart.indexAt(e);
      if (j === null) { chart.frame(); return readout.clear(); }
      chart.frame(j);
      readout.show(table[picked][j], " is the score for " + tokenName(j) + " after " + tokenName(ids[picked]));
    });
    chart.svg.addEventListener("pointerleave", () => { chart.frame(); readout.clear(); });

    const top = document.createElement("ol");        // the five best tokens of the picked row
    top.className = "top5";
    const line = note("");                           // says what the picked token leads to
    const numbers = numberList("scores", 4);

    const pick = (t) => {
      picked = t;
      chosen = t;
      const scores = table[t];
      const order = scores.map((_, j) => j).sort((a, b) => scores[b] - scores[a]).slice(0, 5);
      const best = order[0];
      row.mark(t);
      chart.draw(scores);
      chart.label(best, glyph(best));
      chart.svg.setAttribute("aria-label", "The " + V + " scores after " + tokenName(ids[t]) +
        ", one bar per token that could follow. The highest is " + tokenName(best) + ".");
      top.replaceChildren(...order.map((j) => {
        const li = document.createElement("li");
        const b = document.createElement("b");
        const meter = document.createElement("span");
        const value = document.createElement("i");
        b.textContent = glyph(j);
        meter.className = "meter";
        meter.style.width = (scores[j] > 0 ? scores[j] / scores[best] * 100 : 0) + "%";
        value.textContent = signed(scores[j], 4);
        li.append(b, meter, value);
        return li;
      }));
      const n = ids.filter((id) => id === ids[t]).length;
      line.textContent = "After " + tokenName(ids[t]) + " (token " + (t + 1) + " of " + T + "), the highest score goes to " +
        tokenName(best) + ": " + signed(scores[best], 4) + "." +
        (n > 1 ? " Every " + tokenName(ids[t]) + " in the text gets these same scores: the model looks at one token at a time." : "");
      numbers.fill(scores, scores.map((_, j) => glyph(j)));
      readout.clear();
    };

    box.append(caption("The start of the training text. Pick the token that goes in."), row.node,
      caption("The " + V + " scores that come out, one per token that could follow."), chart.svg, readout.node,
      caption("The five highest"), top,
      note("Each bar is one token that could come next, in the order of the ids. A higher score means the model finds it more likely."),
      note("These scores come from random weights for now. Training will change them."), line, numbers.node);
    pick(chosen >= 0 ? chosen : row.start);
  },
};
