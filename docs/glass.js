// What a built part holds, drawn as light inside its block. The block is dark glass. Strands of light run through it
// the way the text travels, like optical fibres. Each carries one number or one token, and ends in a light at the far face.

// ---- what each part holds ----

const LAMP = [143, 124, 255];                    // the light of a strand that carries a token. A number brings its own colour

// one strand for each number of a table, in the colour the number has in the part's own view
const numbersOf = (rows, cols, scale, value) => {
  const colour = colourScale(scale);
  return { rows, cols, colour: (r, c) => colour(value(r, c)) };
};

// HOLDS[id](data) gives a grid of strands: their colours, and maybe the sign at the end of each. Or it gives words to set into the glass.
const HOLDS = {
  text: (data) => ({ words: data.start.slice(0, data.example).trim().split(/\s+/) }),
  // every token the tokenizer knows. The last row is not full: no sign, no strand
  tokenizer({ tokens }) {
    const cols = 13;
    return { rows: Math.ceil(tokens.length / cols), cols, colour: () => rgb(LAMP),
      sign: (r, c) => (r * cols + c < tokens.length ? glyph(r * cols + c) : "") };
  },
  // the tokens of the example. The higher the id, the brighter, so the same token always has the same light
  ids() {
    const ids = exampleIds(), most = DATA.tokenizer.tokens.length - 1;
    return { rows: 1, cols: ids.length, colour: (r, c) => rgb(LAMP.map((v) => Math.round(v * (0.15 + 0.85 * ids[c] / most)))) };
  },
  // the tables and the grids, the same way round as in their views
  embedding: (data) => numbersOf(data.table.length, data.table[0].length, data.scale, (r, c) => data.table[r][c]),
  vectors: (data) => numbersOf(data.table[0].length, data.table.length, data.scale, (r, c) => data.table[c][r]),
  unembedding: (data) => numbersOf(data.weight.length, data.weight[0].length, data.scale, (r, c) => data.weight[r][c]),
  logits: (data) => numbersOf(data.table[0].length, data.table.length, data.scale, (r, c) => data.table[c][r]),
};

// ---- drawing it ----
// It is drawn once, into two pictures for each block: the strands, and the lights at their ends. After that the browser only moves pictures.
// Sizes are in units of the world, and the camera and the plate are those of scene.js.

const PITCH = 0.16;                              // the least room for one strand
const STRAND = 0.12;                             // how thick a strand is at most
const WALL = 0.14;                               // the clear glass between the surface and what lies inside
const SMOKE = 0.8;                               // the glass is smoky: this deep under the surface, a third of the light is left
const DARK = 1.9;                                // and this deep, there is too little left to draw

// The inside of a block as if it stood at the start of the line. `from` is the way back from the ends to where the light comes in.
function glass(held, thick, height) {
  const wall = Math.min(WALL, thick / 5, height / 5);
  const x = at(0, FRONT, 0)[0], y = at(0, BACK, height)[1];                // the corner of the pictures on the drawing, and their size
  const place = { x, y, width: at(thick, BACK, 0)[0] - x, height: at(thick, FRONT, 0)[1] - y };
  const picture = (fine) => {                    // fine: pixels for one unit of the drawing
    const canvas = document.createElement("canvas");
    canvas.width = Math.ceil(place.width * fine);
    canvas.height = Math.ceil(place.height * fine);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(fine, 0, 0, fine, -x * fine, -y * fine);
    return ctx;
  };
  const fine = devicePixelRatio > 1 ? 3 : 2;
  const strands = picture(fine / 2), ends = picture(fine);                 // the strands look soft anyway, so half as fine will do

  const line = (a, b) => { strands.beginPath(); strands.moveTo(...a); strands.lineTo(...b); strands.stroke(); };
  // writes in a plane inside the block. `right` and `down` are the two directions of that plane
  const write = (ctx, text, spot, right, down, size, colour, align) => {
    ctx.save();
    ctx.transform(...at(...right), ...at(...down), ...at(...spot));
    ctx.scale(size / 20, size / 20);             // browsers draw letters badly at a font size below one pixel
    ctx.font = "600 20px ui-monospace, Menlo, Consolas, monospace";
    ctx.textAlign = align;
    ctx.textBaseline = "middle";
    ctx.fillStyle = colour;
    ctx.fillText(text, 0, 0);
    ctx.restore();
  };

  // the three far edges of the block, seen through it
  strands.strokeStyle = "rgba(198, 190, 255, 0.22)";
  strands.lineWidth = 0.8;
  for (const p of [[thick, BACK, 0], [0, FRONT, 0], [0, BACK, height]]) line(at(0, BACK, 0), at(...p));

  let from;
  if (held.words) {
    // letters that stand in the glass: the same words from the bottom up, brighter towards the top
    const row = DEPTH / (held.words.length + 1);                            // the first row stays free: the next block stands in front of it
    const size = Math.min((thick - 2 * wall) / (0.62 * Math.max(...held.words.map((word) => word.length))), row / 1.2);
    const words = (ctx, z, colour) => held.words.forEach((word, i) =>
      write(ctx, word, [wall, BACK + (i + 1.5) * row, z], [1, 0, 0], [0, 1, 0], size, colour, "left"));
    for (let k = 0; k < 14; k++) {
      const up = k / 14;
      words(strands, wall / 2 + (height - wall) * up, "rgba(143, 124, 255, " + (0.05 + 0.4 * up * up).toFixed(3) + ")");
    }
    words(ends, height - wall / 2, "#f2f0ff");
    from = at(0, 0, -height);
  } else {
    // there is room for a few hundred strands, so a big table gives one number in every few
    const wide = DEPTH - 2 * wall, tall = height - 2 * wall, end = thick - wall;
    const everyRow = Math.ceil(held.rows * PITCH / tall), everyCol = Math.ceil(held.cols * PITCH / wide);
    const rows = Math.ceil(held.rows / everyRow), cols = Math.ceil(held.cols / everyCol);
    const dy = wide / cols, dz = tall / rows, cell = Math.min(dy, dz);
    const all = [];
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const sign = held.sign?.(r, c);
        if (sign !== "") all.push({ sign, colour: held.colour(r * everyRow, c * everyCol), y: FRONT - wall - (c + 0.5) * dy, z: height - wall - (r + 0.5) * dz });
      }
    }
    const [vx, vy, vz] = VIEW;
    all.sort((a, b) => (a.y - b.y) * vy + (a.z - b.z) * vz);                // the far ones first, so nearer ones cover them

    const see = (colour, much) => colour.replace(")", ", " + much.toFixed(3) + ")");      // the same colour, see-through
    const width = Math.min(0.8 * cell, STRAND) * K;
    for (const { colour, y, z } of all) {
      const under = Math.min((FRONT - y) / vy, (height - z) / vz);          // how deep it lies under the near side and the top
      const start = under > DARK ? Math.max(0, thick - DARK * vx) : 0;      // of a deep strand only the last stretch is seen, through the face
      const a = at(start, y, z), b = at(end, y, z), run = strands.createLinearGradient(...a, ...b);
      for (const t of [0, 0.4, 0.8, 1]) {
        const x = start + t * (end - start);
        run.addColorStop(t, see(colour, Math.exp(-Math.min(under, (thick - x) / vx) / SMOKE) * (0.25 + 0.75 * x / end)));   // brighter towards the end
      }
      strands.strokeStyle = run;
      for (const [part, mix] of [[1, "source-over"], [0.35, "lighter"]]) {  // a bright core makes the strand look round
        strands.lineWidth = part * width;
        strands.globalCompositeOperation = mix;
        line(a, b);
      }
    }
    for (const { sign, colour, y, z } of all) {
      if (sign) {
        write(ends, sign, [end, y, z], [0, -1, 0], [0, 0, -1], 0.95 * cell * Math.min(1, 1.6 / sign.length), "#f2f0ff", "center");
        continue;
      }
      ends.save();
      ends.transform(...at(0, -1, 0), ...at(0, 0, -1), ...at(end, y, z));
      ends.globalCompositeOperation = "lighter";
      for (const [part, much] of [[0.42, 1], [0.21, 0.6]]) {                // a dot of light with a brighter middle
        ends.fillStyle = see(colour, much);
        ends.beginPath();
        ends.roundRect(-part * dy, -part * dz, 2 * part * dy, 2 * part * dz, part * cell);
        ends.fill();
      }
      ends.restore();
    }
    from = at(-end, 0, 0);
  }

  // The lights spill a little: the picture over itself, made small and then large again. That is a blur every browser has.
  const { canvas } = ends, small = document.createElement("canvas");
  small.width = Math.ceil(canvas.width / 8);
  small.height = Math.ceil(canvas.height / 8);
  small.getContext("2d").drawImage(canvas, 0, 0, small.width, small.height);
  ends.setTransform(1, 0, 0, 1, 0, 0);
  ends.globalCompositeOperation = "lighter";
  ends.globalAlpha = 0.7;
  ends.drawImage(small, 0, 0, canvas.width, canvas.height);

  return { strands: strands.canvas, ends: canvas, place, from };
}
