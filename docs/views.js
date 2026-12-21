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

// a grid of coloured cells as one SVG; value(r, c) is the number shown in each cell
const heatGrid = (rows, cols, px, py, gutter, colour, value) => {
  const W = gutter + cols * px, H = rows * py;
  const svg = svgNode("svg", { class: "heat", viewBox: "0 0 " + W + " " + H, role: "img" });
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
  const paint = () => rects.forEach((rect, i) => rect.setAttribute("fill", colour(value(Math.floor(i / cols), i % cols))));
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
  const show = (value, text) => {
    const b = document.createElement("b");
    b.textContent = signed(value, digits);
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
  node.style.gridTemplateColumns = "repeat(" + T + ", 1fr)";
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

const VIEWS = {
  text(data, box) {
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

    const story = document.createElement("pre");
    story.className = "story";
    story.textContent = data.sample;
    box.append(caption("One of the stories"), story);
  },
  tokenizer(data, box) {
    const tokens = data.tokens;
    const field = document.createElement("textarea");
    field.rows = 2;
    field.spellcheck = false;
    field.setAttribute("aria-label", "Text to turn into tokens");
    field.value = "Once upon a time, there was a tiny robot.";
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
    box.append(caption("Type something"), field, row, count);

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
    const row = tileRow();
    for (const [token, id] of data.sample) row.appendChild(tokenTile(token, id));
    box.append(caption("The start of the training text, as the model sees it."), row);

    const tokens = DATA.tokenizer.tokens;             // the vocabulary: each token's position is its id
    const vocab = tileRow();
    tokens.forEach((t, id) => vocab.appendChild(tokenTile(t, id)));
    box.append(caption("The " + tokens.length + " tokens and their ids."), vocab);
  },

  embedding(data, box) {
    const table = data.table;
    const tokens = DATA.tokenizer.tokens;
    const rows = table.length, cols = table[0].length;
    const GUTTER = 30, PX = 8, PY = 5, STRIP = 26;
    const colour = colourScale(data.scale);
    let picked = 0;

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

    const pick = (id) => {
      picked = id;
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

    box.append(caption("Pick a token"), picker,
      caption("The table: " + rows + " rows, one per token. " + cols + " numbers in each."),
      big.svg, scaleLegend(data.scale), readout.node,
      note("These numbers are random for now. Training will change them."),
      caption("Its row, pulled out"), strip.svg, line, numbers.node);
    const a = tokens.indexOf("a");
    pick(a >= 0 ? a : 2);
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
    pick(row.start);
  },

  unembedding(data, box) {
    const weight = data.weight, bias = data.bias;
    const C = weight.length, V = bias.length;
    const colour = colourScale(data.scale);

    const picker = tokenPicker((id) => {
      pick(id);
      readout.clear();
    });
    const mark = document.createElement("div");
    mark.className = "column-mark";
    const letter = document.createElement("span");
    mark.appendChild(letter);

    const grid = heatGrid(C, V, 6, 5, 0, colour, (r, c) => weight[r][c]);
    grid.svg.setAttribute("aria-label", "Heatmap of the unembedding weights: " + V + " columns, one per token, and " +
      C + " numbers in each column. Red is negative, grey is zero, blue is positive.");
    const pickCol = grid.frame("picked");
    const outline = grid.frame("hover-cell");

    const strip = heatGrid(1, V, 6, 14, 0, colour, (r, c) => bias[c]);
    strip.svg.classList.add("strip");
    strip.svg.setAttribute("aria-label", "The " + V + " biases, one per token, as colours.");
    const pickBias = strip.frame("picked");
    const stripOutline = strip.frame("hover-cell");

    const readout = cellReadout();
    const readWeight = (r, c) => readout.show(weight[r][c],
      " is weight " + (r + 1) + " of " + C + " for " + tokenName(c) + " (token " + c + ")");
    const readBias = (c) => readout.show(bias[c], " is the bias for " + tokenName(c) + " (token " + c + ")");

    grid.svg.addEventListener("pointermove", (e) => {
      const at = grid.cellAt(e);
      if (!at) { outline(); return readout.clear(); }
      outline(at[0], at[1]);
      readWeight(at[0], at[1]);
    });
    grid.svg.addEventListener("pointerleave", () => { outline(); readout.clear(); });
    grid.svg.addEventListener("click", (e) => {
      const at = grid.cellAt(e);
      if (!at) return;
      pick(at[1]);
      readWeight(at[0], at[1]);
    });
    strip.svg.addEventListener("pointermove", (e) => {
      const at = strip.cellAt(e);
      if (!at) { stripOutline(); return readout.clear(); }
      stripOutline(0, at[1]);
      readBias(at[1]);
    });
    strip.svg.addEventListener("pointerleave", () => { stripOutline(); readout.clear(); });
    strip.svg.addEventListener("click", (e) => {
      const at = strip.cellAt(e);
      if (!at) return;
      pick(at[1]);
      readBias(at[1]);
    });

    const line = note("");                           // says which token is picked
    const numbers = numberList("weights");

    const pick = (id) => {
      picker.value = id;
      pickCol(0, id, C, 1);
      pickBias(0, id, 1, 1);
      letter.textContent = glyph(id);
      letter.style.left = ((id + 0.5) / V * 100) + "%";
      line.textContent = tokenName(id) + " is token " + id + ". Its column holds " + C +
        " weights, and its bias is " + signed(bias[id]) + ".";
      numbers.fill(weight.map((row) => row[id]));
    };

    box.append(caption("Pick a token"), picker,
      caption("The weights: one column per token, " + C + " numbers in each."), mark, grid.svg,
      caption("The biases: one number per token."), strip.svg,
      scaleLegend(data.scale), readout.node,
      note("To score a token, the model multiplies the current vector by that token's column, number by number, adds it all up, then adds the token's bias."),
      note("These weights are random for now" + (bias.every((b) => b === 0) ? " and every bias is zero" : "") +
        ". Training will change them."),
      line, numbers.node);
    const a = DATA.tokenizer.tokens.indexOf("a");
    pick(a >= 0 ? a : 2);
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

    const line = note("");                           // says what the picked token leads to
    const numbers = numberList("scores", 4);

    const pick = (t) => {
      picked = t;
      const scores = table[t];
      const best = scores.indexOf(Math.max(...scores));
      row.mark(t);
      chart.draw(scores);
      chart.label(best, glyph(best));
      chart.svg.setAttribute("aria-label", "The " + V + " scores after " + tokenName(ids[t]) +
        ", one bar per token that could follow. The highest is " + tokenName(best) + ".");
      const n = ids.filter((id) => id === ids[t]).length;
      line.textContent = "After " + tokenName(ids[t]) + " (token " + (t + 1) + " of " + T + "), the highest score goes to " +
        tokenName(best) + ": " + signed(scores[best], 4) + "." +
        (n > 1 ? " Every " + tokenName(ids[t]) + " in the text gets these same scores: the model looks at one token at a time." : "");
      numbers.fill(scores, scores.map((_, j) => glyph(j)));
      readout.clear();
    };

    box.append(caption("The start of the training text. Pick the token that goes in."), row.node,
      caption("The " + V + " scores that come out, one per token that could follow."), chart.svg, readout.node,
      note("Each bar is one token that could come next, in the order of the ids. A higher score means the model finds it more likely."),
      note("These scores come from random weights for now. Training will change them."), line, numbers.node);
    pick(row.start);
  },
};
