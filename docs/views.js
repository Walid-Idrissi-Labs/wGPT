// What a built part shows in the panel besides its facts. VIEWS[id](data, box) fills box.

const caption = (text) => {
  const p = document.createElement("p");
  p.className = "caption";
  p.textContent = text;
  return p;
};

const SHOWN = { " ": "␣", "\n": "↵" };            // characters you cannot see, drawn as symbols
const NAMED = { " ": "space", "\n": "new line" };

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
};
