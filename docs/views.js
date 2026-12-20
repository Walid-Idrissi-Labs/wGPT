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
const signed = (v) => {
  const n = Number(v.toFixed(3));                  // so a value that rounds to zero shows as 0.000, with no sign
  return (n < 0 ? "−" : n > 0 ? "+" : "") + Math.abs(n).toFixed(3);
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
const cellReadout = () => {
  const node = document.createElement("p");
  node.className = "cell-readout";
  node.setAttribute("aria-live", "off");
  const clear = () => { node.textContent = "Point at a cell to read its number."; };
  const show = (value, text) => {
    const b = document.createElement("b");
    b.textContent = signed(value);
    node.replaceChildren(b, text);
  };
  clear();
  return { node, show, clear };
};

// the folded list of every number in a vector
const numberList = () => {
  const node = document.createElement("details");
  node.className = "numbers";
  const summary = document.createElement("summary");
  const list = document.createElement("ol");
  node.append(summary, list);
  const fill = (values) => {
    summary.textContent = "Show the " + values.length + " numbers";
    list.replaceChildren(...values.map((v) => {
      const li = document.createElement("li");
      li.textContent = signed(v);
      return li;
    }));
  };
  return { node, fill };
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

    const picker = document.createElement("select");
    picker.setAttribute("aria-label", "Token");
    tokens.forEach((t, id) => {
      const option = document.createElement("option");
      option.value = id;
      option.textContent = (id === 0 ? "END" : id === 1 ? "unknown" : NAMED[t] || t) + " · id " + id;
      picker.appendChild(option);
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
    picker.addEventListener("change", () => {
      pick(Number(picker.value));
      readout.clear();                               // a reading left from another row would mislead
    });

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

    const columns = document.createElement("div");
    columns.className = "columns";
    columns.style.gridTemplateColumns = "repeat(" + T + ", 1fr)";
    const labels = ids.map((id, t) => {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = glyph(id);
      b.setAttribute("aria-label", tokenName(id) + ", token " + (t + 1) + " of " + T);
      b.addEventListener("click", () => pick(t));
      return b;
    });
    const grid = heatGrid(C, T, 20, 5, 0, colour, (r, c) => table[c][r]);
    grid.svg.setAttribute("aria-label", "The vectors of the first " + T + " tokens of the training text: one column per token, " +
      C + " numbers in each. Red is negative, grey is zero, blue is positive.");
    const pickCol = grid.frame("picked");
    const outline = grid.frame("hover-cell");
    columns.append(...labels, grid.svg);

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
      labels.forEach((b, i) => {
        b.className = ids[i] === ids[t] ? (i === t ? "is-same is-picked" : "is-same") : "";
        b.setAttribute("aria-pressed", i === t);
      });
      const n = ids.filter((id) => id === ids[t]).length;
      line.textContent = tokenName(ids[t]) + " is token " + (t + 1) + " of " + T + " in the text. " +
        (n > 1 ? "It appears " + n + " times here, with the same vector each time." : "It appears once here.");
      numbers.fill(table[t]);
    };

    box.append(caption("The start of the training text: " + T + " tokens, one vector each."), columns,
      scaleLegend(data.scale), readout.node,
      note("Each column is one token's row from the embedding table, with its " + C + " numbers running down."),
      note("These numbers are random for now. Training will change them."), line, numbers.node);
    // the first token that comes back later in the text, else the first token
    const repeated = ids.findIndex((id) => ids.indexOf(id) !== ids.lastIndexOf(id));
    pick(Math.max(repeated, 0));
  },
};
