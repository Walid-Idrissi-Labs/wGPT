// What a built part holds, drawn as light inside its block. The block is dark glass. Strands of light run through it
// the way the text travels, like optical fibres. Each carries one number or one token, and ends in a light at the far face.

// ---- what each part holds ----

const LAMP = [143, 124, 255];                    // the light of a strand that carries a token. A number brings its own colour

// one strand for each number of a table, in the colour the number has in the part's own view
const numbersOf = (rows, cols, scale, value) => {
  const colour = colourScale(scale);
  return { rows, cols, colour: (r, c) => colour(value(r, c)) };
};
// the same for a table that lies the way it is shown
const numbersIn = (table, scale) => numbersOf(table.length, table[0].length, scale, (r, c) => table[r][c]);

const strongest = (blamed) => blamed.reduce((a, b) => (Math.abs(b) > Math.abs(a) ? b : a), 0);
// The blame on a table, for while backprop is chosen. A strand stands for a patch of the table, tall and wide, and takes
// the strongest blame in it, so that none is lost between the strands.
const blameOn = (table, tall, wide) => {
  const rows = Math.ceil(table.length / tall), cols = Math.ceil(table[0].length / wide), colour = litColour(blame().scale);
  const colours = Array.from({ length: rows }, (_, r) => Array.from({ length: cols }, (_, c) => colour(strongest(
    table.slice(r * tall, (r + 1) * tall).flatMap((row) => [...row.slice(c * wide, (c + 1) * wide)])))));
  return { rows, cols, colour: (r, c) => colours[r][c], marked: true };
};

// A block with numbers to learn shows one of three things, see showing() in scene.js: its own numbers, the blame on them, or the optimizer's copy
// of them. The copy keeps the colours of the own numbers, so a number that has grown past them shows at full colour.
// HOLDS[id](data) gives a grid of strands: their colours, and maybe the sign at the end of each. Or it gives words to set into the glass,
// or a single letter, or the layers of a network and the lines between them, or for one of a row of bars, how far it is filled with light.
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
  embedding: (data, nth, shown) => shown === "blame" ? blameOn(blame().embedding.table, 4, 3) : numbersIn(shown === "copy" ? practice.model.embedding.table : data.table, data.scale),
  position: (data, nth, shown) => shown === "blame" ? blameOn(blame().position.table, 8, 3) : numbersIn(shown === "copy" ? practice.model.position.table : data.table, placeScale()),
  // The heads as storeys, head 0 on top: on the sheets the numbers of a vector run from top to bottom, and each head has its own share of them. In each storey an arch of light goes from every token to those
  // that take something from it. The arches of the picked token are the brightest. A head that the visitor has switched off is dark. For backprop the arches are the blame on these looks, of all tokens alike:
  // red where looking more would lower the loss, blue where looking less would.
  attention(data, nth, shown) {
    const ids = exampleIds();
    if (shown === "blame") { const { looks, glare } = blame(), light = lightOfLook(glare); return { ids, looks: looks.map((table) => table.map((row) => row.map(light))), picked: -1, marked: true }; }
    return { ids, looks: lightsOf(looksOf(shown === "copy" ? readText(ids, practice.model) : example())).map((table, h) => (silent.has(h) ? [] : table)), picked: chosen };
  },
  // nth: which of the sheets, from the left. The first holds the vectors as they go in, the second once attention and the MLP have added to them
  vectors(data, nth) {
    const table = sheet(2 * nth);
    return numbersOf(table[0].length, table.length, reach(), (r, c) => table[c][r]);
  },
  // The network itself, for the picked token. It is drawn to a scale of one to four: every fourth number of the vector that comes in, 64 of the 256 neurons, and
  // every fourth number that goes out, with what the neurons add to it. A line is what one weight passes on: the number or the neuron it starts from, times the weight. A neuron
  // that stays silent has none. For backprop all of it shows blame. A number that comes in has no blame of its own, so it shows the strongest on the weights that read it.
  mlp(data, nth, shown) {
    const numbers = Array.from({ length: 16 }, (_, i) => 4 * i + 1);
    const neurons = Array.from({ length: 64 }, (_, k) => places()[k % 16 * ACROSS + 4 * (k >> 4) + 2]);       // every fourth column of the map in the panel, one after the other
    const between = (first, second) => [neurons.map((j) => numbers.map((c) => first(c, j))), neurons.map((j) => numbers.map((c) => second(j, c)))];
    if (shown === "blame") {
      const { mlp: { hidden, out }, scale } = blame(), light = (v) => lightOf(Math.abs(v) < 0.01 * scale ? 0 : v, scale);      // before training next to nothing gets here, and then it stays dark
      return { layers: [numbers.map((c) => light(strongest(hidden.weight[c]))), neurons.map((j) => light(hidden.bias[j])), numbers.map((c) => light(out.bias[c]))],
        lines: between((c, j) => hidden.weight[c][j], (j, c) => out.weight[j][c]), scale, marked: true };
    }
    const copy = shown === "copy", { hidden, out } = (copy ? practice.model : onShow()).mlp, { attended: x, got, after } = (copy ? readText(exampleIds(), practice.model) : example())[chosen];
    const fires = (j) => Math.max(got[j], 0), most = fullLight(), scale = reach();
    return { layers: [numbers.map((c) => lightOf(x[c], scale)), neurons.map((j) => lightOf(fires(j), most)), numbers.map((c) => lightOf(after[c] - x[c], scale))],
      lines: between((c, j) => (fires(j) ? x[c] * hidden.weight[c][j] : 0), (j, c) => fires(j) * out.weight[j][c]) };
  },
  unembedding: (data, nth, shown) => shown === "blame" ? blameOn(blame().unembedding.weight, 3, 3) : numbersIn(shown === "copy" ? practice.model.unembedding.weight : data.weight, data.scale),
  logits: (data) => numbersOf(data.table[0].length, data.table.length, data.scale, (r, c) => data.table[c][r]),
  // A strand goes in with the colour of a score and comes out as a probability, the brighter the likelier. It stands for three
  // neighbouring tokens: the best of their scores goes in, and what comes out is the probability that it is one of them.
  softmax() {
    const { table, scale } = DATA.logits, score = colourScale(scale);
    const three = (row, r) => row.slice(3 * r, 3 * r + 3);
    const out = probabilities();
    // the brightness is the square root of the probability: that is how the eye takes light, and it lets small ones glow a little
    const glow = (p) => rgb(POS.map((v) => Math.round(v * Math.sqrt(p))));
    return { rows: Math.ceil(table[0].length / 3), cols: table.length,
      colour: (r, c, way) => (way < 0.5 ? score(Math.max(...three(table[c], r))) : glow(three(out[c], r).reduce((a, b) => a + b, 0))) };
  },
  // The likeliest tokens after the picked one, a bar for each, the likeliest in front. Some parts mark one token among them:
  // for the next token it is the one that was drawn, for the loss and backprop the one that really came.
  probabilities(data, nth) {
    const one = active?.id === "next" ? fetched : ["loss", "backprop"].includes(active?.id) ? answer() : null, row = one ? one.chances : probabilities()[chosen];
    const id = (one ? one.bars : ranked(row))[nth];
    return { level: row[id] / Math.max(...row), sign: glyph(id), marked: id === one?.token };
  },
  // The average surprise over the example. A strand for each surprise runs into it: as bright as it is great, full for a model with no idea.
  // For backprop it is marked, because the blame sets out from it.
  loss(data, nth, shown) {
    const surprises = exampleIds().map((_, t) => answer(t).surprise), noIdea = Math.log(DATA.tokenizer.tokens.length);
    return { letter: (surprises.reduce((a, b) => a + b, 0) / surprises.length).toFixed(2), fed: surprises.map((s) => Math.min(1, s / noIdea)), marked: shown === "blame" };
  },
  // the size of a step: the one the visitor chose, or in the training loop the one this run was made with
  optimizer: () => ({ letter: active?.id === "training" ? new Map(DATA.training.facts).get("step size") : String(stepSize) }),
  // The training run as a flight of stairs, one for each moment that was kept. Each is as high as the loss still was above the lowest
  // of the run: 1 for the first, and 0 where it ends.
  training({ moments }) {
    const losses = moments.map(([, , unseen]) => unseen), lowest = Math.min(...losses);
    return { stairs: losses.map((loss) => (loss - lowest) / (losses[0] - lowest)) };
  },
  // the token the arm has put there
  next: () => ({ letter: glyph(fetched.token) }),
};

// ---- drawing it ----
// It is drawn once, into two pictures for each block: the strands, and the lights at their ends. After that the browser only moves pictures.
// Sizes are in units of the world, and the camera and the plate are those of scene.js.

const PITCH = 0.16;                              // the least room for one strand
const STRAND = 0.12;                             // how thick a strand is at most
const WALL = 0.14;                               // the clear glass between the surface and what lies inside
const SMOKE = 0.8;                               // the glass is smoky: this deep under the surface, a third of the light is left
const DARK = 1.9;                                // and this deep, there is too little left to draw

// The inside of a block as if it stood at the start of the line, reaching from `back` to `front` across the plate.
// move(left) says where the picture of the lights stands while the light still has a share of its way to go: 1 at the start, 0 at the end.
function glass(held, box) {
  const { thick, height, back, front } = box;
  const wall = Math.min(WALL, thick / 5, height / 5);
  const x = at(0, front, 0)[0], y = at(0, back, height)[1];                // the corner of the pictures on the drawing, and their size
  const place = { x, y, width: at(thick, back, 0)[0] - x, height: at(thick, front, 0)[1] - y };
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

  // the three far edges of the block, seen through it
  strands.strokeStyle = "rgba(198, 190, 255, 0.22)";
  strands.lineWidth = 0.8;
  for (const p of [[thick, back, 0], [0, front, 0], [0, back, height]]) line(strands, at(0, back, 0), at(...p));

  const draw = held.words ? drawWords : held.letter ? drawLetter : held.stairs ? drawStairs : held.layers ? drawNetwork : held.looks ? drawArches : held.level === undefined ? drawStrands : drawBar;
  const move = draw(held, { ...box, wall, strands, ends });

  // The lights spill a little: the picture over itself, made small and then large again. That is a blur every browser has.
  const { canvas } = ends, small = document.createElement("canvas");
  small.width = Math.ceil(canvas.width / 8);
  small.height = Math.ceil(canvas.height / 8);
  small.getContext("2d").drawImage(canvas, 0, 0, small.width, small.height);
  ends.setTransform(1, 0, 0, 1, 0, 0);
  ends.globalCompositeOperation = "lighter";
  ends.globalAlpha = 0.7;
  ends.drawImage(small, 0, 0, canvas.width, canvas.height);

  return { strands: strands.canvas, ends: canvas, place, move };
}

const see = (colour, much) => colour.replace(")", ", " + much.toFixed(3) + ")");            // the same colour, see-through
const shift = ([dx, dy]) => (left) => "translate(" + (dx * left).toFixed(1) + "," + (dy * left).toFixed(1) + ")";

function line(ctx, a, b) {
  ctx.beginPath();
  ctx.moveTo(...a);
  ctx.lineTo(...b);
  ctx.stroke();
}

// a strand: a line with a bright core, which makes it look round
function strand(ctx, a, b, thickness, colour) {
  ctx.save();
  ctx.strokeStyle = colour;
  for (const [part, mix] of [[1, "source-over"], [0.35, "lighter"]]) {
    ctx.lineWidth = part * thickness * K;
    ctx.globalCompositeOperation = mix;
    line(ctx, a, b);
  }
  ctx.restore();
}

// a dot of light with a brighter middle, wide and tall. `right` and `down` are the two directions of the plane it lies in
function dot(ctx, spot, right, down, wide, tall, colour) {
  ctx.save();
  ctx.transform(...at(...right), ...at(...down), ...at(...spot));
  ctx.globalCompositeOperation = "lighter";
  for (const [part, much] of [[0.5, 1], [0.25, 0.6]]) {
    ctx.fillStyle = see(colour, much);
    ctx.beginPath();
    ctx.roundRect(-part * wide, -part * tall, 2 * part * wide, 2 * part * tall, part * Math.min(wide, tall));
    ctx.fill();
  }
  ctx.restore();
}

// letters in such a plane
function write(ctx, text, spot, right, down, size, colour, align) {
  ctx.save();
  ctx.transform(...at(...right), ...at(...down), ...at(...spot));
  ctx.scale(size / 20, size / 20);               // browsers draw letters badly at a font size below one pixel
  ctx.font = "600 20px ui-monospace, Menlo, Consolas, monospace";
  ctx.textAlign = align;
  ctx.textBaseline = "middle";
  ctx.fillStyle = colour;
  ctx.fillText(text, 0, 0);
  ctx.restore();
}

// gives letters depth: the same picture again and again through the glass, from 0 to 1, brighter and brighter
function deepen(times, layer) {
  for (let k = 0; k < times; k++) layer(k / times, "rgba(143, 124, 255, " + (0.05 + 0.4 * (k / times) ** 2).toFixed(3) + ")");
}

// Letters that stand in the glass: the same words from the bottom up. Their light rises.
function drawWords({ words }, { thick, height, back, front, wall, strands, ends }) {
  const row = (front - back) / (words.length + 1);                          // the first row stays free: the next block stands in front of it
  const size = Math.min((thick - 2 * wall) / (0.62 * Math.max(...words.map((word) => word.length))), row / 1.2);
  const layer = (ctx, z, colour) => words.forEach((word, i) =>
    write(ctx, word, [wall, back + (i + 1.5) * row, z], [1, 0, 0], [0, 1, 0], size, colour, "left"));
  deepen(14, (up, colour) => layer(strands, wall / 2 + (height - wall) * up, colour));
  layer(ends, height - wall / 2, "#f2f0ff");
  return shift(at(0, 0, -height));
}

// A letter or a number, from the back of the block to the side that faces us. Its light comes forward.
// If it says what it is made of, a strand for each of those numbers runs in from the back, in three rows.
function drawLetter({ letter, fed = [] }, { thick, height, back, front, wall, strands, ends }) {
  const size = Math.min(1.35 * (height - 2 * wall), (thick - 2 * wall) / (0.6 * letter.length)), from = back + wall, to = front - wall;
  const cols = Math.ceil(fed.length / 3);
  fed.forEach((level, i) => {
    const x = wall + (i % cols + 0.5) * (thick - 2 * wall) / cols, z = height - wall - (Math.floor(i / cols) + 0.5) * (height - 2 * wall) / 3;
    const a = at(x, from, z), b = at(x, to, z), run = strands.createLinearGradient(...a, ...b);
    run.addColorStop(0, see(rgb(POS), 0.1));
    run.addColorStop(1, see(rgb(POS), 0.15 + 0.6 * level));                 // brighter towards the number
    strand(strands, a, b, 0.05, run);
  });
  const layer = (ctx, y, colour) => write(ctx, letter, [thick / 2, y, height / 2], [1, 0, 0], [0, 0, -1], size, colour, "center");
  deepen(12, (along, colour) => layer(strands, from + (to - from) * along, colour));
  layer(ends, to, "#f2f0ff");
  return shift(at(0, from - to, 0));
}

// Strands along the way of the text. Their light comes in at the back and runs to the far face.
function drawStrands(held, { thick, height, back, front, wall, strands, ends }) {
  // there is room for a few hundred strands, so a big table gives one number in every few
  const wide = front - back - 2 * wall, tall = height - 2 * wall, end = thick - wall;
  const everyRow = Math.ceil(held.rows * PITCH / tall), everyCol = Math.ceil(held.cols * PITCH / wide);
  const rows = Math.ceil(held.rows / everyRow), cols = Math.ceil(held.cols / everyCol);
  const dy = wide / cols, dz = tall / rows, cell = Math.min(dy, dz);
  const all = [];
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const sign = held.sign?.(r, c);
      const colour = (way) => held.colour(r * everyRow, c * everyCol, way);  // way: how far along the strand, from 0 to 1
      if (sign !== "") all.push({ sign, colour, y: front - wall - (c + 0.5) * dy, z: height - wall - (r + 0.5) * dz });
    }
  }
  const [vx, vy, vz] = VIEW;
  all.sort((a, b) => (a.y - b.y) * vy + (a.z - b.z) * vz);                  // the far ones first, so nearer ones cover them

  for (const { colour, y, z } of all) {
    const under = Math.min((front - y) / vy, (height - z) / vz);            // how deep it lies under the near side and the top
    const start = under > DARK ? Math.max(0, thick - DARK * vx) : 0;        // of a deep strand only the last stretch is seen, through the face
    const a = at(start, y, z), b = at(end, y, z), run = strands.createLinearGradient(...a, ...b);
    for (const t of [0, 0.4, 0.8, 1]) {
      const x = start + t * (end - start);
      run.addColorStop(t, see(colour(x / end), Math.exp(-Math.min(under, (thick - x) / vx) / SMOKE) * (0.25 + 0.75 * x / end)));   // brighter towards the end
    }
    strand(strands, a, b, Math.min(0.8 * cell, STRAND), run);
  }
  for (const { sign, colour, y, z } of all) {
    if (sign) write(ends, sign, [end, y, z], [0, -1, 0], [0, 0, -1], 0.95 * cell * Math.min(1, 1.6 / sign.length), "#f2f0ff", "center");
    else dot(ends, [end, y, z], [0, -1, 0], [0, 0, -1], 0.84 * dy, 0.84 * dz, colour(1));
  }
  return shift(at(-end, 0, 0));
}

// The heads of attention as an arcade of four storeys at the face, and along its foot the text, see HOLDS.attention. The text comes in along the floors. On each an arch rises from every token that another takes
// something from, and comes down at that other one, a little nearer to the face. The farther apart the two stand, the higher the arch: so a head that looks far back can be told from afar. Those without light
// can be seen faintly: a token may look at any token before it, and never ahead.
function drawArches({ ids, looks, picked, marked }, { thick, height, back, front, wall, strands, ends }) {
  const one = (front - back - 2 * wall) / ids.length, FOOT = 0.5, x0 = thick - 0.62, x1 = thick - 0.24, y = (t) => front - wall - (t + 0.5) * one;
  const storey = (height - 0.2 - FOOT) / looks.length, over = storey - 0.14, floor = (h) => FOOT + (looks.length - 1 - h) * storey;
  const arch = (ctx, s, t) => {
    const top = 4 / 3 * (0.12 + (over - 0.12) * ((t - s) / (ids.length - 1)) ** 0.68), lean = 0.12 * (x1 - x0);       // a curve gets three quarters of the way to the points that pull it up
    ctx.beginPath();
    ctx.moveTo(...at(x0, y(s), 0));
    ctx.bezierCurveTo(...at(x0 + lean, y(s), top), ...at(x1 - lean, y(t), top), ...at(x1, y(t), 0));
    ctx.stroke();
  };
  // Draws a storey on the floor of each of these heads. Where it is the same for several it is drawn once, on the ground, and that picture is set on each floor
  const build = (ctx, heads, draw) => {
    const { a: fine, f: down } = ctx.getTransform(), up = (h) => at(0, 0, floor(h))[1];
    ctx.save();
    if (heads.length > 1) {
      const free = Math.floor(fine * -at(0, 0, height - storey)[1]), once = Object.assign(document.createElement("canvas"), { width: ctx.canvas.width, height: ctx.canvas.height - free }).getContext("2d");      // free: a storey on the ground leaves so much room above it
      once.setTransform(fine, 0, 0, fine, ctx.getTransform().e, down - free);
      draw(once);
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.globalCompositeOperation = "lighter";
      for (const h of heads) ctx.drawImage(once.canvas, 0, free + fine * up(h));
    } else {
      ctx.translate(0, up(heads[0]));
      draw(ctx);
    }
    ctx.restore();
  };
  sleeping("arches", strands, () => {
    darken(strands, { thick, height, back, front }, 1);
    build(strands, [...looks.keys()], (on) => {
      on.lineWidth = 0.6;
      on.strokeStyle = "rgba(184, 176, 255, 0.06)";
      ids.forEach((_, t) => { for (let s = 0; s <= t; s++) arch(on, s, t); });
      on.strokeStyle = "rgba(143, 124, 255, 0.24)";
      ids.forEach((_, t) => line(on, at(wall, y(t), 0), at(x0, y(t), 0)));
      on.strokeStyle = "rgba(198, 190, 255, 0.35)";
      line(on, at(x1, front - wall, 0), at(x1, back + wall, 0));
    });
  });
  for (const table of new Set(looks)) build(ends, [...looks.keys()].filter((h) => looks[h] === table), (on) => {
    on.globalCompositeOperation = "lighter";
    // Those of the picked token last, white and with a glow, over the others, which stay violet. What is hardly looked at stays dark: it would only make a haze
    const lit = table.flatMap((row, t) => row.map((light, s) => [light, s, t])).filter(([light, , t]) => Math.abs(light) > (t === picked ? 0.05 : 0.12)).sort((a, b) => (a[2] === picked) - (b[2] === picked) || Math.abs(a[0]) - Math.abs(b[0]));
    for (const [light, s, t] of lit) {
      const mine = t === picked, much = Math.abs(light) * (mine || picked < 0 ? 1 : 0.6), colour = rgb(betweenTokens(mine ? 1 : picked < 0 ? light : 0.3 * light, marked));
      for (const [wide, seen] of [...(mine ? [[6 * much, 0.3]] : []), [0.5 + (mine ? 1.7 : 1.3) * much, 1]]) {
        on.lineWidth = wide;
        on.strokeStyle = see(colour, seen * much);
        arch(on, s, t);
      }
    }
  });
  ids.forEach((id, t) => write(ends, glyph(id), [thick, y(t), 0.24], [0, -1, 0], [0, 0, -1], 1.5 * one, t === picked ? "#fff" : "rgba(214, 208, 255, 0.75)", "center"));
  return () => "";                                                          // the light stands still, and is seen as far as it has come: see sweep() in scene.js
}

// What a network or the arches look like without any light is always the same, so it is drawn once and kept.
const asleep = {};
function sleeping(name, ctx, draw) {
  const { canvas } = ctx;
  if (!asleep[name]) { draw(); asleep[name] = canvas; return; }
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(asleep[name], 0, 0, canvas.width, canvas.height);
}
// The middle of their glass is dark, so that the light stands out. wide: how wide the dark is for its height
function darken(ctx, { thick, height, back, front }, wide) {
  const tall = 0.62 * height * K, dark = ctx.createRadialGradient(0, 0, 0.35 * tall, 0, 0, tall);
  dark.addColorStop(0, "rgba(7, 7, 14, 0.85)");
  dark.addColorStop(1, "rgba(7, 7, 14, 0)");
  ctx.save();
  ctx.translate(...at(thick / 2, (back + front) / 2, height / 2));
  ctx.scale(wide, 1);
  ctx.beginPath();
  ctx.arc(0, 0, tall, 0, 2 * Math.PI);
  ctx.fillStyle = dark;
  ctx.fill();
  ctx.restore();
}

// The network as it is: a narrow layer of nodes for the numbers that come in, a layer of four times as many neurons, and a narrow one for the numbers that go out. Every node is
// joined to every one of the next layer. The first picture is the network asleep. The second lies over it and holds what is awake: the nodes with light, and the lines that carry some.
function drawNetwork({ layers, lines, scale }, { thick, height, back, front, strands, ends }) {
  const RISE = 0.335, DEEP = 0.66, NODE = 4.2, columns = [2, 4, 2];            // from one node to the next, up and across, and how large one is
  const spots = layers.map((nodes, n) => nodes.map((_, i) => {
    const rows = nodes.length / columns[n];
    return at([0.4, thick / 2, thick - 0.4][n], (back + front) / 2 + ((columns[n] - 1) / 2 - Math.floor(i / rows)) * DEEP, height / 2 + ((rows - 1) / 2 - i % rows) * RISE);
  }));
  const join = (ctx, n, k, i) => line(ctx, n ? spots[1][k] : spots[0][i], n ? spots[2][i] : spots[1][k]);      // neuron k and number i, before the neurons or behind them
  const disc = (ctx, [x, y], r, colour) => { ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); ctx.fillStyle = colour; ctx.fill(); };
  const ring = (ctx, colour) => { ctx.lineWidth = 0.9; ctx.strokeStyle = colour; ctx.stroke(); };

  sleeping("network", strands, () => {
    darken(strands, { thick, height, back, front }, thick / height);
    strands.lineWidth = 0.6;
    strands.strokeStyle = "rgba(184, 176, 255, 0.1)";
    lines.forEach((side, n) => side.forEach((row, k) => row.forEach((_, i) => join(strands, n, k, i))));
    for (const spot of spots.flat()) { disc(strands, spot, NODE, "#0d0c1f"); ring(strands, "rgba(184, 176, 255, 0.6)"); }
  });

  // Of the lines on each side only the strongest are lit, and the strongest of them last, over the others. Full light has the very strongest, or blame of the size of `scale`
  const LIT = 250;
  lines.forEach((side, n) => {
    const all = side.flatMap((row, k) => row.map((v, i) => [v, k, i])).sort((a, b) => Math.abs(b[0]) - Math.abs(a[0])), most = scale ?? all[0][0];
    for (const [v, k, i] of all.slice(0, LIT).filter(([v]) => Math.abs(v) > (scale ? 0.01 * scale : 0)).reverse()) {
      const light = Math.abs(v / most);
      ends.lineWidth = 0.6 + 0.9 * light;
      ends.strokeStyle = see(rgb(v < 0 ? NEG : POS), 0.2 + 0.8 * light);
      join(ends, n, k, i);
    }
  });
  ends.save();
  ends.globalCompositeOperation = "destination-out";                        // no line runs over a node
  for (const spot of spots.flat()) disc(ends, spot, NODE, "#000");
  ends.restore();
  layers.forEach((nodes, n) => nodes.forEach(([colour, light], i) => {
    if (!light) return;
    disc(ends, spots[n][i], NODE, inGlass(colour, 0.2 + 0.7 * light));
    ring(ends, "#dcd8ff");
    disc(ends, spots[n][i], (0.25 + 0.3 * light) * NODE, see("rgb(255, 255, 255)", 0.8 * light));
  }));
  return () => "";                                                          // the light stands still, and is seen as far as it has come: see sweep() in scene.js
}

// A bar with light standing in it up to a level, and the sign on top of the light. The light rises from the foot.
function drawBar({ level, sign }, { thick, height, back, front, wall, strands, ends }) {
  const SIGN = 0.36;                             // the room for the sign above the highest light
  const top = wall + level * (height - 2 * wall - SIGN), middle = (back + front) / 2;
  for (const y of [-1, 0, 1].map((i) => middle + i * (front - back - 2 * wall) / 3)) {
    for (const x of [-1, 0, 1].map((i) => thick / 2 + i * (thick - 2 * wall) / 3)) {
      const foot = at(x, y, wall), light = ends.createLinearGradient(...foot, ...at(x, y, top));
      strand(strands, foot, at(x, y, height - wall), 0.05, "rgba(143, 124, 255, 0.2)");     // unlit, all the way up
      light.addColorStop(0, see(rgb(POS), 0.15));
      light.addColorStop(1, see(rgb(POS), 0.5));
      strand(ends, foot, at(x, y, top), 0.07, light);
    }
  }
  write(ends, sign, [thick - wall, middle, top + SIGN / 2], [0, -1, 0], [0, 0, -1], 0.34 * Math.min(1, 1.6 / sign.length), "#f2f0ff", "center");
  const foot = at(thick / 2, middle, wall)[1];
  return (left) => "matrix(1 0 0 " + (1 - left).toFixed(3) + " 0 " + (left * foot).toFixed(1) + ")";
}

const SOLE = 0.22;                               // how high the lowest stair is, so that there is a stair to see at the end of the run
const stairTop = (share, height) => SOLE + share * (height - SOLE);

// Stairs from left to right, and in each a strand of light as long as the stair is high. The light rises from the foot.
function drawStairs({ stairs }, { thick, height, back, front, strands, ends }) {
  const wide = thick / stairs.length, foot = 0.07, middle = (back + front) / 2;
  stairs.forEach((share, i) => {
    const x = (i + 0.5) * wide, top = stairTop(share, height) - foot, a = at(x, middle, foot), b = at(x, middle, top);
    strand(strands, a, b, 0.05, "rgba(143, 124, 255, 0.3)");               // unlit, for the moments still to come
    const light = ends.createLinearGradient(...a, ...b);
    light.addColorStop(0, see(rgb(POS), 0.15));
    light.addColorStop(1, see(rgb(POS), 0.75));
    strand(ends, a, b, 0.11, light);
    dot(ends, [x, middle, top], [1, 0, 0], [0, 1, 0], 0.8 * wide, 0.8 * wide, rgb(POS));
  });
  // on the way the picture is flattened onto the line along the feet, which slopes on the screen
  const [x0, y0] = at(0, middle, foot), slope = at(1, 0, 0)[1] / at(1, 0, 0)[0];
  return (left) => "matrix(1 " + (left * slope).toFixed(4) + " 0 " + (1 - left).toFixed(3) + " 0 " + (left * (y0 - slope * x0)).toFixed(1) + ")";
}
