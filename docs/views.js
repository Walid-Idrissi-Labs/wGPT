// What a built part shows in the panel besides its facts. VIEWS[id](data, box) fills box.

const caption = (text) => {
  const p = document.createElement("p");
  p.className = "caption";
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
    const key = document.createElement("p");
    key.className = "key";
    key.textContent = "Brighter means more common (log scale).";
    box.append(caption("The " + counts.length + " characters in the text, most common first."), tiles, key);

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
};
