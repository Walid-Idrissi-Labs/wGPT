// Draws the pipeline as an isometric figure in plain SVG, and handles hover and selection.
// World axes: x runs along the pipeline, y across the plate, z up.

const SVG_NS = "http://www.w3.org/2000/svg";
const fig = document.getElementById("fig");
const toggle = document.getElementById("toggle");
const stage = document.querySelector(".stage");
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
const BUILT = typeof DATA === "undefined" ? {} : DATA;   // the page still works without data.js

for (const [id] of LINE) console.assert(PARTS.some((p) => p.id === id), "unknown part on the plate: " + id);

// ---- camera: world -> screen ------------------------------------------------

const AZIMUTH = 64, ELEVATION = 26;            // degrees: how far round to the side, how far above
const K = 40;                                  // drawing units per world unit
const rad = (deg) => deg * Math.PI / 180;
const sinA = Math.sin(rad(AZIMUTH)), cosA = Math.cos(rad(AZIMUTH));
const sinE = Math.sin(rad(ELEVATION)), cosE = Math.cos(rad(ELEVATION));
const sx = (x, y) => (x * sinA - y * cosA) * K;
const sy = (x, y, z) => ((x * cosA + y * sinA) * sinE - z * cosE) * K;
const at = (x, y, z) => [sx(x, y), sy(x, y, z)];
const pt = (x, y, z) => at(x, y, z).map((n) => n.toFixed(1)).join(",");
const VIEW = [cosA * cosE, sinA * cosE, sinE];   // the direction we look from, as a step in the world

// ---- layout -----------------------------------------------------------------

const DEPTH = 5;                               // how far a slice reaches across the plate
const BACK = 0.8, FRONT = BACK + DEPTH;        // where the slices start and end across the plate
const PLATE_DEPTH = FRONT + 2.8;               // room in front for the two paths that run back
const MARGIN = 1.6;                            // plate sticking out past each end
const GAP_CLOSED = 0.1, GAP_OPEN = 1.5;
const ROOM = 1.1;                              // more gap after a slice whose face is to be seen whole, so the next slice does not hide it
const thickness = LINE.reduce((sum, [, t]) => sum + t, 0);
const lengthAt = (gap) => thickness + gap * (LINE.length - 1);
const LENGTH = lengthAt(GAP_OPEN);             // the plate is as long as the opened pipeline

// Where each slice starts and ends along the plate. open: 0 = pushed together, 1 = taken apart.
// room says, for each slice, how far the gap after it has widened: from 0 to 1.
function positions(open, room) {
  const gap = GAP_CLOSED + (GAP_OPEN - GAP_CLOSED) * open;
  const more = room.map((r) => r * ROOM * open);
  const less = more.reduce((sum, m) => sum + m, 0) / (LINE.length - 1);   // taken back from every gap, so the pipeline keeps its length
  let x = (LENGTH - lengthAt(gap)) / 2;        // keep the machine centred on the plate
  return LINE.map(([, t], i) => { const x0 = x; x += t + gap + more[i] - less; return [x0, x0 + t]; });
}
const middle = (pos, id) => { const [a, b] = pos[LINE.findIndex(([p]) => p === id)]; return (a + b) / 2; };

// ---- drawing ----------------------------------------------------------------

function el(name, attrs, parent) {
  const node = document.createElementNS(SVG_NS, name);
  for (const key in attrs) node.setAttribute(key, attrs[key]);
  parent?.appendChild(node);
  return node;
}
const setPoints = (polygon, points) => polygon.setAttribute("points", points.map((p) => pt(...p)).join(" "));

// A box shows three faces: top, front (the edge facing us) and side (the big downstream face).
const makeBox = (parent) => ["top", "front", "side"].map((face) => el("polygon", { class: face }, parent));
function setBox([top, front, side], x0, x1, y0, y1, z0, z1) {
  setPoints(top, [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]]);
  setPoints(front, [[x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1]]);
  setPoints(side, [[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]]);
}

// One clickable piece of a part.
const instance = (id, built = BUILT[id]) => el("g", { class: built ? "inst is-built" : "inst", "data-part": id }, fig);
const redraw = [];                             // each entry redraws one piece for the current positions

// The plate everything lies on.
setBox(makeBox(el("g", { class: "plate" }, fig)), -MARGIN, LENGTH + MARGIN, 0, PLATE_DEPTH, -0.35, 0);

// A flat path on the plate with arrowheads along it, from x = from(pos) to x = to(pos).
function track(id, [y0, y1], from, to, outline) {
  const g = instance(id);
  const path = el("polygon", { class: "flat" }, g);
  const heads = [1, 2, 3, 4].map(() => el("polygon", { class: "head" }, g));
  redraw.push((pos) => {
    const a = from(pos), b = to(pos), y = (y0 + y1) / 2;
    setPoints(path, outline(a, b, pos).map(([px, py]) => [px, py, 0]));
    heads.forEach((head, i) => {
      const x = a + (b - a) * (i + 1) / 5, dir = Math.sign(b - a);
      setPoints(head, [[x + 0.3 * dir, y, 0], [x - 0.12 * dir, y - 0.16, 0], [x - 0.12 * dir, y + 0.16, 0]]);
    });
  });
  return g;
}

// A light that runs along a path: a short dash, and a wider one that glows round it.
const runner = (g) => ["glow", "core"].map((name) => el("path", { class: "courier " + name, pathLength: 100 }, g));
const routeOf = (points) => "M" + points.map(([x, y]) => pt(x, y, 0)).join("L");
// Puts it somewhere on its way: share runs from 0 to 1, and at 1 it is gone. long: the length of the dash, in hundredths of the way.
function runTo(paths, share, long = 3) {
  for (const path of paths) {
    path.style.visibility = share < 1 ? "visible" : "hidden";
    path.style.strokeDasharray = long + " 200";
    path.setAttribute("stroke-dashoffset", (-(100 - long) * share).toFixed(2));
  }
}

// Two paths run back along the front of the plate.
// The near one carries the new token back to the text: the loop that writes.
const LOOP = [FRONT + 0.6, FRONT + 0.9];
const loop = track("next", LOOP, (pos) => middle(pos, "next"), (pos) => middle(pos, "text"), (a, b) => [
  [b - 0.15, FRONT], [b - 0.15, LOOP[1]], [a + 0.15, LOOP[1]], [a + 0.15, FRONT],
  [a - 0.15, FRONT], [a - 0.15, LOOP[0]], [b + 0.15, LOOP[0]], [b + 0.15, FRONT],
]);
const courier = runner(loop);                  // the light that takes a drawn token back to the text
redraw.push((pos) => {
  const a = middle(pos, "next"), b = middle(pos, "text"), y = (LOOP[0] + LOOP[1]) / 2;
  for (const path of courier) path.setAttribute("d", routeOf([[a, FRONT], [a, y], [b, y], [b, FRONT]]));
});

// The far one carries the blame back during training: the loop that learns.
const RAIL = [FRONT + 1.6, FRONT + 1.9];
const LOSS = 2.3;                              // the block of the loss stands this far past the probabilities, so that it does not hide their front bar
// At each part with numbers to learn a branch leaves the path, once backprop is built. It reaches the part near the face its numbers come out of.
// The last branch is that of the training loop: it leads to the text, where the next pieces go in.
const branches = [...(BUILT.backprop ? LEARNED : []), ...(BUILT.training ? ["text"] : [])].map((id) => ({ id, at: LINE.findIndex(([part]) => part === id) }));
const turnOff = (pos, { at }) => pos[at][1] - 0.15;
// those the light takes for the chosen part: to what it learns, and to what it reads, if that has one
const reached = () => branches.filter(({ id }) => active?.learns && (LEARNED.includes(id) || id === active.takes));
const railStart = (pos) => middle(pos, "probabilities") + LOSS - 0.6;
const rail = track("backprop", RAIL, railStart, (pos) => middle(pos, "embedding") + 0.7, (a, b, pos) => [
  [b, RAIL[1]], [b, RAIL[0]],
  ...branches.filter(({ id }) => LEARNED.includes(id)).map((branch) => turnOff(pos, branch)).sort((x1, x2) => x1 - x2)
    .flatMap((x) => [[x - 0.12, RAIL[0]], [x - 0.12, FRONT], [x + 0.12, FRONT], [x + 0.12, RAIL[0]]]),
  [a, RAIL[0]], [a, RAIL[1]],
]);
// Past the optimizer it is the training loop's. There it closes the circle, up to the text.
const closing = track("training", RAIL, (pos) => middle(pos, "embedding") - 0.7, (pos) => middle(pos, "text") + 0.6, (a, b) => [
  [a, RAIL[1]], [b - 0.12, RAIL[1]], [b - 0.12, FRONT], [b + 0.12, FRONT], [b + 0.12, RAIL[0]], [a, RAIL[0]],
]);
for (const branch of branches) {               // each gets a light of its own. They leave the loss together, and part where the first one turns off
  const path = branch.id === "text" ? closing : rail;
  branch.trail = el("path", { class: "trail", pathLength: 100 });          // the path stays lit where the light has been
  path.insertBefore(branch.trail, path.querySelector(".head"));
  branch.light = runner(path);
  redraw.push((pos) => {
    const a = railStart(pos), x = turnOff(pos, branch), y = (RAIL[0] + RAIL[1]) / 2;
    branch.way = a - x + y - FRONT;            // how long its way is
    for (const path of [branch.trail, ...branch.light]) path.setAttribute("d", routeOf([[a, y], [x, y], [x, FRONT]]));
  });
}

// Makes a box of a built part a block of glass: what the part holds goes inside, and the edges of the glass over it.
// A part can stand as a row of boxes, counted from the front, or several times on the line, counted from the left: nth says which one this is.
// Glass that is not cut as a box brings its own edges.
const lamps = [];                              // what is inside each block of glass. `move` is there once its light has been drawn
function fill(slice, id, box, nth, cut) {
  const { thick, height, back, front } = box;
  const [strands, ends] = ["strands", "ends"].map((name) => el("image", { class: name }, slice));
  const edges = (...points) => "M" + points.map((p) => pt(...p)).join("L");
  const near = [thick, front, height], left = [0, front, height], right = [thick, back, height], foot = [thick, front, 0];
  const rim = el("path", { class: "rim", d: cut?.map((face) => edges(...face, face[0])).join("") ?? edges(left, near, right) + edges(near, foot)
    + edges(left, [0, front, 0], foot, [thick, back, 0], right, [0, back, height], left) }, slice);
  const make = (shown) => {                    // draws what the block holds: two pictures, and how they lie and move
    const held = HOLDS[id](BUILT[id], nth, shown), { move, place, ...pictures } = glass(held, box);
    return { marked: !!held.marked, move, place, blobs: [pictures.strands, pictures.ends].map((canvas) => new Promise((done) => canvas.toBlob(done))) };
  };
  // A block with numbers to learn can show them, or the blame on them. These pictures are the big ones, too much work for a small
  // machine while something moves. So they are kept: once for each model where they do not depend on the picked token, the blame in advance, see lightUp().
  // What the neurons do and where attention looks changes with the token, so of these two only the latest is kept. The optimizer's copy changes with every step: it is drawn each time.
  const learned = LEARNED.includes(id), kept = !learned ? [] : ["mlp", "attention"].includes(id) ? ["blame"] : ["own", "blame"], drawn = {}, keptNow = () => drawn[DATA.trained] ??= {};
  let latest = [];                             // the latest one, after what it is of: the model, the token, and for attention the heads that are switched off
  const ownNow = () => { const of = [DATA.trained, chosen, id === "attention" ? [...silent] : ""].join(" "); if (latest[0] !== of) latest = [of, make("own")]; return latest[1]; };
  const lamp = { id, strands, ends, move: null, lit: null, light() {       // lit: the model its light is for, by its steps of training
    const shown = showing(), { marked, move, place, blobs } = kept.includes(shown) ? keptNow()[shown] ??= make(shown) : learned && shown === "own" ? ownNow() : make(shown), there = lamp.move === move;
    lamp.move = move;
    lamp.lit = DATA.trained;
    // marked: what the chosen part works on. For backprop, the optimizer and the training loop, that is every block with numbers to learn
    for (const node of [strands, ends, rim]) node.classList.toggle("is-marked", marked || (learned && !!active?.learns));
    if (there) return;                         // the picture it kept is the one on show
    [strands, ends].forEach(async (image, i) => {
      const blob = await blobs[i];
      if (lamp.move !== move) return;                                      // it shows something else by now
      for (const key in place) image.setAttribute(key, place[key]);
      URL.revokeObjectURL(image.getAttribute("href"));                     // the picture it replaces, if there was one
      image.setAttribute("href", URL.createObjectURL(blob));
    });
  }, prepare() {                               // draws one that is still missing, and says whether there was any
    const missing = kept.find((shown) => !keptNow()[shown]);
    if (missing) keptNow()[missing] = make(missing);
    return !!missing;
  } };
  lamps.push(lamp);
}
const light = (id) => lamps.forEach((lamp) => { if (lamp.id === id) lamp.light(); });
// What the blocks with numbers to learn show: the blame on them for backprop, the optimizer's copy once it has taken a step, or else their own numbers.
const showing = () => (active?.id === "backprop" ? "blame" : active?.id === "optimizer" && practice?.taken ? "copy" : "own");
// The light goes on in one part after another, once the page is up or the other model is on show: all at once would keep a small machine busy
// for too long.
let lighting = 0;                              // the timer of the next one
function lightUp() {
  clearTimeout(lighting);
  const waiting = lamps.filter((lamp) => lamp.lit !== DATA.trained);
  // the chosen part goes first, with what it reads and writes. The MLP goes last while it is not known where its neurons lie: that is worked out here, a slice at a time
  const next = waiting.find((lamp) => inView.includes(lamp.id)) ?? waiting.find((lamp) => laid || lamp.id !== "mlp") ?? waiting[0];
  if (next?.id === "mlp" && !laid) laying.next();
  else if (next) light(next.id);
  else if (!lamps.some((lamp) => lamp.prepare())) return;                  // last, what some blocks will show later
  lighting = setTimeout(lightUp, 30);
}
// Draws the light of some parts again, because what they hold has changed. It waits a moment: so the panel can follow the click first, and of several clicks in a row only the last
// one counts. Those in view get to see the new light come in. The others wait until it has.
function relight(...ids) {
  const changed = lamps.filter((lamp) => ids.includes(lamp.id) && lamp.move);    // without light yet, a part will get the new one anyway
  if (!changed.length) return;
  for (const lamp of changed) lamp.lit = null;
  clearTimeout(lighting);
  lighting = setTimeout(() => {
    const now = lamps.filter((lamp) => lamp.lit === null && lamp.move && (inView.includes(lamp.id) || active?.learns?.includes(lamp.id)));
    now.forEach((lamp) => lamp.light());
    shine(...now.map(({ id }) => id));
    lighting = setTimeout(lightUp, beam < 1 ? BEAM + 100 : 200);
  }, 100);
}
function shine(...ids) {
  ids = ids.filter((id) => inView.includes(id));
  if (!ids.length) return;
  running = ids;
  beam = 0;
  run();
}

// Sends a light once along the path back to the text. While one is on its way, it goes on.
function lap() {
  if (still || round < 1) return;
  round = 0;
  run();
}

// Sends the blame from the loss back to every part with numbers to learn. For backprop they are dark until it reaches them, see draw().
// For the optimizer they show their new numbers once it does. For the training loop, which sends it round again and again, they stay as they are.
function sendBlame(ms = ROUND) {
  if (still) return LEARNED.forEach(light);
  for (const branch of reached()) branch.ready = active.id === "training";
  haste = ROUND / ms;
  blamed = 0;
  if (inView.includes("loss")) shine("loss");  // not for the training loop: there the light is already on its way through every part, see select()
  run();
}

// Sends the arm for the token that was drawn last. A busy arm finishes first, and then goes for the newest one.
function sendArm() {
  if (fetching < 1 || !last) return;           // without data nothing was drawn
  fetched = last;
  if (still || !target) {                      // no motion wanted, or no arm to see: the token is there at once
    ["probabilities", "next"].forEach(light);
    shine("probabilities", "next");
    if (!isOver(fetched)) lap();
    return;
  }
  light("probabilities");                      // at once, not by relight(): the arm must not set out before it has something to fetch
  shine("probabilities");
  fetching = 0;
  run();
}

// The slices standing on the plate, back to front so nearer ones cover farther ones.
const placed = {};                             // how many slices of each part stand on the plate so far
const pictured = [];                           // the slices with something inside that the next slice can hide
const toCome = [];                             // the slices of a built part that are still to come: they do not light up with it
LINE.forEach(([id, thick, height], i) => {
  placed[id] = (placed[id] || 0) + 1;
  // a part that appears several times can say that only its first sheets exist yet
  const built = BUILT[id] && placed[id] <= (BUILT[id].sheets ?? Infinity);
  const g = instance(id, built);
  if (BUILT[id] && !built) toCome.push(g);
  const bars = id === "probabilities" ? BARS : 1;              // probabilities stand as a row of bars, a few of the highest
  const y0 = id === "next" ? FRONT - 0.8 : BACK;               // the new token is a single tile
  const step = (FRONT - y0) / bars, inset = bars > 1 ? 0.2 : 0;
  const slice = el("g", {}, g);                // drawn once, as if it stood at the start of the line. After that it only moves
  const holds = built && HOLDS[id];
  for (let b = 0; b < bars; b++) {             // the far ones first
    const back = y0 + b * step + inset, front = y0 + (b + 1) * step - inset;
    setBox(makeBox(slice), 0, thick, back, front, 0, height);
    if (holds) fill(slice, id, { thick, height, back, front }, bars > 1 ? bars - 1 - b : placed[id] - 1);
  }
  if (holds && i < LINE.length - 1) pictured.push(i);
  redraw.push((pos) => slice.setAttribute("transform", "translate(" + pt(pos[i][0], 0, 0) + ")"));
});
// The light runs through the arches of attention and the network of the MLP as through the model: from left to right, or for blame from right to left. left: the share of the way it still has to go, below 0 for blame
const sweep = {};
for (const lamp of lamps.filter(({ id }) => ["attention", "mlp"].includes(id))) {
  const seen = el("rect", { y: -400, height: 800 }, el("clipPath", { id: "swept-" + lamp.id }, lamp.ends.parentNode)), [, thick] = LINE.find(([id]) => id === lamp.id), [x0, x1] = [sx(0, FRONT), sx(thick, BACK)];
  lamp.ends.setAttribute("clip-path", "url(#swept-" + lamp.id + ")");
  sweep[lamp.id] = (left) => {
    const wide = (x1 - x0) * (1 - Math.abs(left));
    seen.setAttribute("x", left < 0 ? x1 - wide : x0);
    seen.setAttribute("width", wide);
  };
  sweep[lamp.id](0);                           // all of it, also where nothing moves
}

// A block standing on the far path, level with one of the slices. Drawn once, like a slice, and then only moved.
function stand(id, level, half, height, past = 0) {
  const slice = el("g", {}, instance(id)), box = { thick: 2 * half, height, back: FRONT + 1.35, front: FRONT + 2.15 };
  setBox(makeBox(slice), 0, box.thick, box.back, box.front, 0, height);
  if (BUILT[id] && HOLDS[id]) fill(slice, id, box, 0);
  redraw.push((pos) => slice.setAttribute("transform", "translate(" + pt(middle(pos, level) + past - half, 0, 0) + ")"));
}
stand("optimizer", "embedding", 0.7, 1.0);
stand("loss", "probabilities", 0.6, 0.8, LOSS);

// The training run is a flight of stairs on the same path, where it goes on from the optimizer to the text: see HOLDS.training.
// A light on them stands on the moment the visitor looks at, and the stairs behind it are lit.
const HOP = 0.45;                              // how high it jumps onto the stair it is going to. Before that it slides
if (!BUILT.training) stand("training", "embedding", 2, 1, -3.6);
else {
  const box = { thick: 4, height: 2, back: FRONT + 1.35, front: FRONT + 2.15 }, { thick, height, back, front } = box;
  const slice = el("g", {}, instance("training")), { stairs } = HOLDS.training(BUILT.training);
  const wide = thick / stairs.length, half = (back + front) / 2, tops = stairs.map((share) => stairTop(share, height));
  const treads = tops.map((z, i) => [[i * wide, back, z], [(i + 1) * wide, back, z], [(i + 1) * wide, front, z], [i * wide, front, z]]);
  const profile = [[0, front, 0], ...treads.flatMap(([, , right, left]) => [left, right]), [thick, front, 0]];
  treads.forEach((tread, i) => {               // the far ones first
    const [, far, near] = tread, down = ([x, y, z]) => [x, y, Math.min(z, tops[i + 1] ?? 0)];
    setPoints(el("polygon", { class: "side" }, slice), [far, near, down(near), down(far)]);
    setPoints(el("polygon", { class: "top" }, slice), tread);
  });
  setPoints(el("polygon", { class: "front" }, slice), profile);
  fill(slice, "training", box, 0, [profile, ...treads]);
  // the lights are only seen as far as the walker has come
  const left = sx(0, front), seen = el("rect", { x: left, y: sy(0, back, height) - 40, height: 400 }, el("clipPath", { id: "walked" }, slice));
  lamps.at(-1).ends.setAttribute("clip-path", "url(#walked)");
  const walker = el("g", { class: "walker" }, slice);
  for (const [name, r] of [["glow", 9], ["core", 4]]) el("circle", { class: name, r }, walker);
  redraw.push((pos) => {
    slice.setAttribute("transform", "translate(" + pt(middle(pos, "embedding") - 1.6 - thick, 0, 0) + ")");
    const i = Math.min(Math.floor(walked), stairs.length - 2), step = walked - i, hop = Math.abs(moment - walked) < 1 ? 4 * HOP * step * (1 - step) : 0;
    walker.setAttribute("transform", "translate(" + pt((walked + 0.5) * wide, half, tops[i] + (tops[i + 1] - tops[i]) * step + hop) + ")");
    seen.setAttribute("width", sx((walked + 1) * wide, half) - left);
  });
}

// The arm that fetches the drawn token, see arm.js. It stands between the bars and the last cube, so it is only there when they are apart.
const RAISED = 16 / K / cosE;                  // how far the stylesheet lifts the cube while its part is chosen
if (BUILT.next) {
  const g = instance("next"), move = makeArm(g), [bars, cube] = ["probabilities", "next"].map((id) => LINE.findIndex(([part]) => part === id));
  redraw.push((pos) => {
    const nth = fetched.bars.indexOf(fetched.token);                       // its bar, counted from the front
    move({ way: fetching, share: follow, letter: glyph(fetched.token), foot: [(pos[bars][1] + pos[cube][0]) / 2, BACK + 1.4],
      bar: [middle(pos, "probabilities"), FRONT - (nth + 0.5) * DEPTH / BARS, LINE[bars][2]],
      cube: [middle(pos, "next"), FRONT - 0.4, LINE[cube][2] + (active?.id === "next" ? RAISED : 0)] });
    g.style.opacity = clamp(3 * open - 2);
    g.style.visibility = open > 2 / 3 ? "" : "hidden";
  });
}

// ---- camera: which part of the drawing is on screen ---------------------------

const CLOSE = 3.4;                             // how many times nearer the camera comes at most: small parts need it, for large ones there is less room
const narrow = matchMedia("(max-width: 820px)");   // there the drawing keeps its size and scrolls sideways instead, see centre()

// The eight corners of a box in the world.
const corners = (x0, x1, y0, y1, z0, z1) => [x0, x1].flatMap((x) => [y0, y1].flatMap((y) => [z0, z1].map((z) => [x, y, z])));
// The smallest window on the drawing that holds these points, with some air round them: [left, top, width, height].
function around(points, air) {
  const xs = points.map(([x, y]) => sx(x, y)), ys = points.map((p) => sy(...p));
  const left = Math.min(...xs) - air, top = Math.min(...ys) - air;
  return [left, top, Math.max(...xs) + air - left, Math.max(...ys) + air - top];
}
const WHOLE = around(corners(-MARGIN, LENGTH + MARGIN, 0, PLATE_DEPTH, -0.35, Math.max(...LINE.map(([, , h]) => h))), 24);

// The training loop is first seen whole, while the light goes round it once. Then the camera comes near, to the stairs.
const touring = () => active?.id === "training" && haste === 1 && blamed < ROUND;

// The window the camera should show: the whole plate, or the chosen part from near, as it will stand once nothing moves.
function aim() {
  if (narrow.matches) return WHOLE;
  const shape = stage.clientWidth / stage.clientHeight;
  // the same middle, in the shape of the stage, and at least this wide
  const grow = ([left, top, w, h], least) => {
    const wide = Math.max(w, h * shape, least);
    return [left + (w - wide) / 2, top + (h - wide / shape) / 2, wide, wide / shape];
  };
  const whole = grow(WHOLE, 0);
  if (touring()) return whole;
  const spots = LINE.map((slice, i) => i).filter((i) => active && LINE[i][0] === active.id);
  const pos = positions(target, roomy), bars = LINE.findIndex(([id]) => id === "probabilities");
  const upClose = () => [corners(...pos[spots[0]], BACK, FRONT, 0, LINE[spots[0]][2]), 34];                 // they are tall, and what is in them is small: as near as can be
  // Some parts are seen together with what they work on: the corners of what must be in view, and the air round it.
  const scene = {
    next: () => [corners(pos[bars][0], pos[bars + 1][1], BACK, LOOP[1], 0, 3.1), 28],                  // with room for the arm over them
    loss: () => [corners(pos[bars][0], middle(pos, "probabilities") + LOSS + 0.6, BACK, FRONT + 2.15, 0, 2.6), 28],
    attention: upClose, mlp: upClose,
    training: () => [corners(pos[0][0], middle(pos, "embedding") + 0.7, FRONT - 2, FRONT + 2.15, 0, 2), 28],      // from the text to the optimizer
  }[active?.id];
  if (!scene && !spots.length) return whole;   // nothing is chosen, or the part is not a block on the line
  const seen = spots.filter((i) => pictured.includes(i));                    // its built slices, when it has some
  const box = grow(around(...(scene ? scene() : [(seen.length ? seen : spots).flatMap((i) => corners(...pos[i], BACK, FRONT, 0, LINE[i][2])), 70])), whole[2] / CLOSE);
  if (box[2] >= whole[2]) return whole;
  // not past the edges of the whole view: at the ends of the plate the part is off the middle, with no empty space beside it
  box[0] = Math.min(Math.max(box[0], whole[0]), whole[0] + whole[2] - box[2]);
  box[1] = Math.min(Math.max(box[1], whole[1]), whole[1] + whole[3] - box[3]);
  return box;
}

// ---- moving: opening and closing, the gaps, the camera -------------------------

let active = null;                             // the chosen part, or null for the whole pipeline
let open = 0, target = 0, frame = 0;
const room = LINE.map(() => 0);                // how far the gap after each slice has widened so far, from 0 to 1
let roomy = room.slice();                      // how far it should be: 1 after the faces that are to be seen whole
let aimed = aim();                             // the window the camera is going to
const camera = aimed.slice();                  // the window on screen now

const BEAM = 900;                              // ms the light takes to run through the chosen block
let beam = 1;                                  // how far it has come: 0 where it enters, 1 at the face
let running = [];                              // the parts whose light is on its way
const ROUND = 2400;                            // ms a light takes along a path that runs back
let round = 1;                                 // how far the one to the text has come
const slowly = 1.7;                            // the power that lets such a light set out slowly, so that it can be seen leaving
let blamed = ROUND + BEAM;                     // ms since the blame left the loss. By then it has reached the last part and lit it
let haste = 1;                                 // how many times faster than that its clock runs, see sendBlame()
let walked = moment;   // where the light on the stairs of the training run stands, on its way to the moment on view
const FETCH = 2200;                            // ms the arm takes to fetch a token
let fetching = 1;                              // how far it has come
let fetched = last;   // the draw it does this for: what the bars, the arm and the cube show
let follow = 1;                                // the share of its way the arm covers in this frame
let inView = [];                               // the chosen part, and for an operation also what it reads and what it writes

function draw() {
  const pos = positions(open, room);
  redraw.forEach((piece) => piece(pos));
  // the blame: how far it has come along the path, and when it reaches each branch's end
  const taken = reached(), longest = Math.max(...taken.map(({ way }) => way)), gone = longest * Math.min(1, blamed / ROUND) ** slowly;
  for (const branch of branches) {
    const on = taken.includes(branch), share = on ? gone / branch.way : 1;
    if (on) branch.due = ROUND * (branch.way / longest) ** (1 / slowly);
    // In a hurry the path stays lit from one lap to the next, and the light grows longer: later in the run, more steps go into one lap
    runTo(branch.light, share, Math.min(90, 130 / branch.way * (haste > 1 ? 1 + moment : 1)));
    branch.trail.style.strokeDasharray = (on ? 100 * Math.min(1, haste > 1 ? 1 : share) : 0) + " 200";
  }
  for (const { id, strands, ends, move } of lamps) {
    if (!move) continue;
    const branch = taken.find((b) => b.id === id), dark = active?.id === "backprop";
    const came = !branch ? beam : haste > 1 ? 1 : clamp((blamed - branch.due) / BEAM);     // how far the light in this block has come. In a hurry it stays as it is
    // the way it still has to go: it slows down towards the end. Blame comes from the other side, where the numbers go out.
    // For the optimizer the old numbers stay as they are until the blame is there
    const left = branch ? (dark || came ? -((1 - came) ** 2) : 0) : running.includes(id) ? (1 - came) ** 2 : 0;
    // how far the block has gone dark: the old token goes out once the arm has the new one, and where backprop sends blame nothing shows before it
    const out = branch ? Number(dark && came === 0) : id === "next" && fetching < PUT ? clamp((fetching - TAKE) / 0.1) : 0;
    ends.setAttribute("transform", move(left));
    sweep[id]?.(left);
    ends.style.transition = left || out ? "none" : "";                     // on the way its brightness follows this clock. After that it settles softly
    ends.style.opacity = out ? 1 - out : left ? Math.min(1, came * 5) : "";
    strands.style.opacity = out ? 1 - out : "";
  }
  runTo(courier, round ** slowly);
  fig.setAttribute("viewBox", camera.map((n) => n.toFixed(1)).join(" "));
}

const GLIDE = 110;                             // ms in which a move covers about two thirds of what is left of it
let then = 0;                                  // when the last frame was drawn
const near = (now, want, share, small = 0.002) => Math.abs(want - now) < small ? want : now + (want - now) * share;
const settled = () => open === target && room.every((now, i) => now === roomy[i]);     // the parts stand where they should
function tick(time) {
  // the share of the way left that this frame covers: by the clock, so a fast screen does not make a fast move
  const passed = Math.max(0, Math.min(time - then, 50)), share = 1 - Math.exp(-passed / GLIDE);
  beam = Math.min(1, beam + passed / BEAM);
  round = Math.min(1, round + passed / ROUND);
  const toured = touring();
  blamed = Math.min(ROUND + BEAM, blamed + passed * haste);
  if (toured && !touring()) run();             // the light is round: the camera comes near
  walked = near(walked, moment, share);
  // What a block shows on arrival is drawn then. For backprop a little earlier, while the block is still dark: its picture is big
  const early = active?.id === "backprop" ? 300 : 0;
  for (const branch of branches) {
    if (branch.ready === false && blamed >= branch.due - early && (laid || branch.id !== "mlp")) { branch.ready = true; light(branch.id); }      // where the neurons lie may not be known yet: then lightUp() gives them their light
  }
  follow = 1 - Math.exp(-passed / 45);
  const was = fetching, passes = (moment) => was < moment && fetching >= moment;
  fetching = Math.min(1, fetching + passed / FETCH * (fetched === last ? 1 : 2.4));   // it hurries while newer tokens are waiting
  if (passes(0.6)) light("next");              // the new token is made ready while the cube is dark
  if (passes(PUT)) {
    shine("next");
    if (!isOver(fetched)) lap();               // the light goes back to the text when the model runs again
  }
  if (passes(1) && fetched !== last) sendArm();
  then = time;
  const unsettled = !settled();
  open = near(open, target, share);
  room.forEach((now, i) => { room[i] = near(now, roomy[i], share); });
  camera.forEach((now, i) => { camera[i] = near(now, aimed[i], share, 0.2); });
  draw();
  const there = beam === 1 && round === 1 && blamed === ROUND + BEAM && walked === moment && fetching === 1 && settled() && camera.every((now, i) => now === aimed[i]);
  frame = there ? 0 : requestAnimationFrame(tick);
  stage.classList.toggle("is-moving", !there);   // the stylesheet keeps its costly effects for when nothing moves
  if (unsettled && settled()) centre();        // on a narrow screen, once the parts have stopped moving
}
// Starts the move towards what is wanted, or jumps there when the visitor asked for no motion.
function run() {
  aimed = aim();
  stage.classList.toggle("is-near", aimed[2] < WHOLE[2] - 1 || aimed[3] < WHOLE[3] - 1);   // the drawing runs past the edges of its box
  if (narrow.matches) aimed.forEach((want, i) => { camera[i] = want; });   // no camera there, and the drawing's height follows its window
  if (!still) {
    if (!frame) { then = performance.now(); frame = requestAnimationFrame(tick); stage.classList.add("is-moving"); }
    return;
  }
  beam = 1;
  walked = moment;
  open = target;
  roomy.forEach((want, i) => { room[i] = want; });
  aimed.forEach((want, i) => { camera[i] = want; });
  draw();
}
function setOpen(want) {
  target = want ? 1 : 0;
  toggle.textContent = want ? "Close it up" : "Take it apart";
  run();
}
toggle.addEventListener("click", () => setOpen(target === 0));
addEventListener("resize", () => {             // the stage has a new shape, so the camera needs a new window
  run();
  requestAnimationFrame(centre);               // a phone turned on its side: once the drawing has its new window, the chosen part comes back to the middle
});

// ---- hover, selection, panel ------------------------------------------------

const number = (part) => String(PARTS.indexOf(part) + 1).padStart(2, "0");
const find = (id) => PARTS.find((p) => p.id === id);
const pieces = () => fig.querySelectorAll(".inst");

function say(part) {                           // the one-line readout under the figure
  document.getElementById("readout").textContent = part ? number(part) + "  " + part.name + " · " + part.line : "";
}

function hover(id) {
  for (const node of pieces()) node.classList.toggle("is-hover", !!id && node.dataset.part === id);
  say(find(id) || active);
}

// On a narrow screen the drawing is wider than its box. This brings the chosen part to the middle of the box.
function centre() {
  if (!active) return;
  // a block rather than a long path. For backprop, which is only a path, the first block it leads to
  const block = (id) => fig.querySelector('.inst[data-part="' + id + '"]:not(:has(.flat))');
  const piece = block(active.id) || block(active.learns?.[0]) || fig.querySelector(".inst.is-active");
  const a = piece.getBoundingClientRect(), b = stage.getBoundingClientRect();
  stage.scrollBy({ left: a.left + a.width / 2 - b.left - b.width / 2, behavior: still ? "auto" : "smooth" });
}

// The slices that are to be seen whole with a part: its own, and of what it reads the last one before it, of what it writes the first one after it. Vectors stand on both sides of the MLP.
// Where another part adds to them on the way to that sheet, it is not this part's: so attention has none, the MLP stands between them.
function seenWith({ id, takes, gives }) {
  const slices = (part) => pictured.filter((i) => LINE[i][0] === part), own = slices(id), next = slices(gives).filter((i) => i > own[0]).slice(0, 1);
  return [...own, ...slices(takes).filter((i) => !(i > own[0])).slice(-1), ...next.filter((i) => !LINE.slice(own[0] + 1, i).some(([part]) => find(part).gives === gives))];
}

// How much of a part is built. The plate shows the finished model, where some parts stand several times, and maybe not all of them exist yet
function howBuilt({ id }) {
  if (!BUILT[id]) return "Not built yet";
  const { sheets } = BUILT[id], all = placed[id];
  return sheets < all ? "Built: the first " + (sheets > 1 ? sheets + " " : "") + "of its " + all + " blocks" : "Built";
}

// What is shown for a part comes in piece by piece, each a little after the one before.
function arrive(panel, view) {
  if (still) return;
  [...panel.children, ...view.children].filter((node) => node !== view).forEach((node, i) => node.animate(
    [{ opacity: 0, transform: "translateY(12px)" }, { opacity: 1, transform: "none" }],
    { duration: 380, delay: Math.min(i, 12) * 40, easing: "cubic-bezier(0.2, 0.7, 0.2, 1)", fill: "backwards" }));
}

// When the other model comes, a view is built anew in the same place. What the visitor typed, picked in a list, unfolded or scrolled sideways
// in it stays, and its bars glide to their new values, as they do when another token is picked.
// To be called before the view is built anew. What it gives back is to be called after.
function carryOver(view) {
  const left = () => Object.entries({ textarea: "value", select: "value", details: "open", ".columns": "scrollLeft" })
    .flatMap(([what, how]) => [...view.querySelectorAll(what)].map((node) => [node, how]));
  const bars = () => [...view.querySelectorAll(".bar, .meter, .piece")];
  const were = left().map(([node, how]) => node[how]);
  const stood = bars().map((node) => { const { x, y, width, height, fill } = getComputedStyle(node); return { x, y, width, height, fill }; });
  return () => {
    left().forEach(([node, how], i) => {
      if (node[how] === were[i]) return;
      node[how] = were[i];
      for (const event of ["input", "change"]) node.dispatchEvent(new Event(event));       // the view follows its controls
    });
    if (!still) bars().forEach((node, i) => node.animate([stood[i], {}], { duration: 350, easing: "cubic-bezier(0.2, 0.7, 0.2, 1)" }));
  };
}

// turned: the other model was just put on show, see turnTo(). The part stays the same then, and so does the visitor's place on the page.
function select(id, turned = false) {
  const before = active;
  active = find(id) || null;
  const moved = active !== before, fresh = moved || turned;
  inView = active ? [active.id, active.takes, active.gives] : [];
  if (moved && silent.size) {                  // the visitor leaves attention with some of its heads switched off: they come on again
    silent.clear();
    light("attention");
  }
  if (fresh) {                                 // light sets out through the part that was just chosen. With another model, or for a step of training, through all of them
    running = turned || active?.id === "training" ? lamps.map((lamp) => lamp.id) : [active?.id];
    beam = 0;
    if (before?.id === "next" || turned) {     // the arm may still have been busy
      fetching = 1;
      fetched = last;
      light("next");
    }
    // for these parts the bars show other tokens
    if (moved && before?.id === "next" || [before?.id, active?.id].some((id) => ["loss", "backprop"].includes(id))) light("probabilities");
    if (before?.learns || ["optimizer", "training"].includes(active?.id)) {      // the blocks with numbers to learn show something else now, or get their mark. See showing()
      blamed = ROUND + BEAM;
      if (!turned) LEARNED.filter((id) => lamps.some((lamp) => lamp.id === id && lamp.move)).forEach(light);      // one without light yet gets it when its turn comes, see lightUp()
    }
    if ([before?.id, active?.id].includes("backprop")) light("loss");      // there the blame sets out
    if ([before?.id, active?.id].includes("training")) light("optimizer");      // there it shows the step size of the run, see HOLDS.optimizer
    for (const lamp of lamps) if (lamp.lit === null && lamp.move && inView.includes(lamp.id)) lamp.light();      // put off by relight(), and in view now
  }
  fig.classList.toggle("has-active", !!active);
  for (const node of pieces()) {
    const chosen = !!active && node.dataset.part === active.id, waits = toCome.includes(node);
    node.classList.toggle("is-active", chosen && !waits);
    node.classList.toggle("is-later", chosen && waits);
  }
  wheel.go(ENTRIES.indexOf(active));
  // the address says which model and which part. The path stays the same, so it works from file:// too
  history.replaceState(null, "", (BUILT.trained === 0 ? "?before" : location.pathname) + "#" + (active ? active.id : ""));

  const panel = document.getElementById("panel"), within = panel.contains(document.activeElement);      // the keyboard is on something in the panel
  document.getElementById("panel-kind").textContent = active ? number(active) + " · " + active.kind : "overview";
  document.getElementById("panel-name").textContent = active ? active.name : "The pipeline";
  document.getElementById("panel-about").replaceChildren(...(active ? [active.about]
    : ["wGPT is a small language model, built from scratch: it reads a text and guesses what comes next. Each block is one of its parts, in the order the text passes through them. A built part is a block of glass, and the light inside it is what it really holds: words, tokens, numbers, neurons, or where each token looks back to (a sample, when there are too many to draw). The dark ones are still to come. Pick any part to see what it does.", ...whichModel()]));
  const data = active && BUILT[active.id];
  const flowBox = document.getElementById("panel-flow");       // what comes into the part and what goes out
  flowBox.replaceChildren();
  if (data) flow(active, flowBox);
  const status = document.getElementById("panel-status");
  status.textContent = active ? howBuilt(active) : "";
  status.classList.toggle("is-built", !!data);
  const code = document.getElementById("panel-code");
  code.hidden = !data;
  if (data) code.href = data.code;

  const facts = document.getElementById("panel-facts");
  facts.replaceChildren();
  for (const [label, value] of data?.facts || []) {
    const pair = document.createElement("div");   // keeps each label above its own value in the grid
    const dt = document.createElement("dt");
    const dd = document.createElement("dd");
    dt.textContent = label;
    dd.textContent = value;
    pair.append(dt, dd);
    facts.append(pair);
  }
  const view = document.getElementById("panel-view"), carry = turned && carryOver(view);
  view.replaceChildren();
  if (data) VIEWS[active.id]?.(data, view);
  if (turned) carry(); else arrive(panel, view);
  if (within && (!panel.contains(document.activeElement) || document.activeElement.hidden)) document.getElementById("panel-name").focus({ preventScroll: true });      // it has gone, so the keyboard goes on from the new name

  say(active);
  const seen = active ? seenWith(active) : [];
  roomy = LINE.map((_, i) => (seen.includes(i) ? 1 : 0));
  if (active && !turned) setOpen(true); else run();
  if (fresh && active?.id === "next") sendArm();
  if ((fresh && active?.id === "backprop" || moved && active?.id === "training") && branches.length) sendBlame();
  if (moved) scrollTo({ top: 0, behavior: still ? "auto" : "smooth" });   // a new part is read from its start
  if (!turned) centre();
}

// ---- the switch: the model before any training, or after ----------------------

const choices = MODELS.map((model) => {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = nameOf(model);
  button.addEventListener("click", () => turnTo(model));
  return button;
});
document.getElementById("switch").append(...choices);
const markChoice = () => choices.forEach((button, i) => button.setAttribute("aria-pressed", MODELS[i].trained === DATA.trained));

// The page shows the other model in the same place: the same part, with all that the visitor chose, at the same scroll.
function turnTo(model) {
  if (model.trained === DATA.trained) return;
  const top = scrollY;
  putOnShow(model);
  markChoice();
  select(active?.id, true);
  scrollTo({ top, behavior: "instant" });      // while the view was built anew the page was shorter for a moment, and the browser may have moved it
  lightUp();
}

const ENTRIES = [null, ...PARTS];              // what each name on the wheel stands for; the first is the whole pipeline
const wheel = makeWheel(document.getElementById("wheel"), ["the pipeline", ...PARTS.map((p) => p.name)],
  (i) => { if (ENTRIES[i] !== active) select(ENTRIES[i]?.id); }, document.querySelector(".side"));
wheel.items.forEach((item, i) => item.classList.toggle("is-built", i > 0 && !!BUILT[ENTRIES[i].id]));

document.getElementById("home").addEventListener("click", (e) => {
  e.preventDefault();
  select(null);
});

fig.addEventListener("pointerover", (e) => hover(e.target.closest(".inst")?.dataset.part));
fig.addEventListener("pointerleave", () => hover(null));
fig.addEventListener("click", (e) => {
  const id = e.target.closest(".inst")?.dataset.part;
  select(id === active?.id ? null : id);
});

addEventListener("hashchange", () => select(location.hash.slice(1)));     // the visitor changed the part in the address of the open page

document.addEventListener("keydown", (e) => {
  if (e.target.closest?.("input, textarea, select")) return;   // in a form control the arrow keys belong to the control
  if (e.key === "Escape") return select(null);
  const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
  if (!step) return;
  e.preventDefault();
  wheel.go(wheel.index() + step);
});

// ---- start ------------------------------------------------------------------

draw();
markChoice();
select(location.hash.slice(1));                // a link can point straight at a part
setOpen(true);
lightUp();
