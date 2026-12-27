// The arm between the probabilities and the next token. It fetches the token that was drawn from its bar and puts it in the last cube.
// It turns round its foot, bends in two joints, and its hand always points down.
// Sizes are in units of the world, and the camera and the plate are those of scene.js.

const PIECE = 2.15;                              // how long each of its two long pieces is
const SHOULDER = 0.85;                           // how high the first joint stands
const HAND = 0.45;                               // from the last joint down to the letter in the hand
const HOVER = 0.28;                              // how high over a block the letter changes hands
const TAKE = 0.38, PUT = 0.82;                   // on a way that runs from 0 to 1: when it has the letter, and when it lets go

const clamp = (n) => Math.max(0, Math.min(1, n));

// The hand: [the direction it reaches in, how far out, how high, how far it is turned, how firm its grip is]
const SIDE = -Math.PI / 2;                       // turned like the signs in the bars. 0 is turned like the letter in the cube
const REST = [0.3, 2.6, 1.9, SIDE / 2, 0.5];     // to the right, out of the way of both

// Where the hand should be, for a point of its way.
function handAt(way, foot, bar, cube) {
  const over = ([x, y, z], up, turn, grip) =>
    [(Math.atan2(y - foot[1], x - foot[0]) + 2 * Math.PI) % (2 * Math.PI), Math.hypot(x - foot[0], y - foot[1]), z + up, turn, grip];
  const stops = [
    [0, REST],
    [0.26, over(bar, 0.5, SIDE, 0)], [0.33, over(bar, HOVER, SIDE, 0)], [TAKE, over(bar, HOVER, SIDE, 1)], [0.45, over(bar, 0.5, SIDE / 2, 1)],
    [0.72, over(cube, 0.8, 0, 1)], [0.79, over(cube, HOVER, 0, 1)], [PUT, over(cube, HOVER, 0, 0)], [0.88, over(cube, 0.8, 0, 0)],
    [1, REST],
  ];
  const i = Math.max(1, stops.findIndex(([when]) => when >= way)), [t0, from] = stops[i - 1], [t1, to] = stops[i];
  const t = (way - t0) / (t1 - t0), share = t * t * (3 - 2 * t);           // it sets out softly and stops softly
  return from.map((n, k) => n + (to[k] - n) * share);
}

// Draws the arm and gives back the function that moves it.
function makeArm(parent) {
  const g = el("g", { class: "arm" }, parent);
  const block = makeBox(g);
  // A tube of dark glass with a strand of light in it: three lines, each thinner than the one under it. Without any length it is a joint.
  const tube = (wide, light) => {
    const lines = [["edge", wide], ["glass", wide - 1.6], ["core", light]].map(([name, width]) => el("path", { class: name, "stroke-width": width }, g));
    return (a, b = a) => lines.forEach((line) => line.setAttribute("d", "M" + pt(...a) + "L" + pt(...b)));
  };
  const column = tube(11, 1.6), upper = tube(9, 1.6), shoulder = tube(14, 4), fore = tube(7.5, 1.4), elbow = tube(11, 3);
  const claw = el("path", { class: "claw" }, g), wrist = tube(7, 2);
  const token = el("text", { "text-anchor": "middle", dy: "0.35em" }, g);
  let hand = null;                               // where the hand is now. It follows where it should be, so it never jumps

  // way: how far it has come. foot, bar and cube: where it stands, and the tops of the two blocks. share: how much of the way to go this frame covers
  return ({ way, foot: [x, y], bar, cube, letter, share }) => {
    const want = handAt(way, [x, y], bar, cube);
    hand = hand ? hand.map((now, i) => near(now, want[i], share)) : want;
    const [angle, reach, z, turn, grip] = hand;

    // the two pieces are equally long, so the elbow stands over the middle of the line from the shoulder to the wrist
    const out = (far, height) => [x + far * Math.cos(angle), y + far * Math.sin(angle), height];
    const up = z + HAND - SHOULDER, line = Math.min(Math.hypot(reach, up), 2 * PIECE);
    const lean = Math.atan2(up, reach) + Math.acos(line / (2 * PIECE));
    const top = [x, y, SHOULDER], bend = out(PIECE * Math.cos(lean), SHOULDER + PIECE * Math.sin(lean)), end = out(reach, z + HAND);
    setBox(block, x - 0.3, x + 0.3, y - 0.3, y + 0.3, 0, 0.3);
    column([x, y, 0.3], top);
    upper(top, bend);
    shoulder(top);
    fore(bend, end);
    elbow(bend);
    wrist(end);
    const right = [Math.cos(turn), Math.sin(turn)], wide = 0.4 - 0.1 * grip;
    claw.setAttribute("d", "M" + [[-0.75, -0.2], [-1, 0.1], [-0.35, 0.36], [0.35, 0.36], [1, 0.1], [0.75, -0.2]]
      .map(([side, height]) => pt(end[0] + side * wide * right[0], end[1] + side * wide * right[1], z + height)).join("L"));

    // The letter rises out of the bar, goes along in the hand, and sinks into the cube.
    const risen = clamp((way - 0.26) / (TAKE - 0.26)), sunk = clamp((way - PUT) / 0.05);
    const spot = way < TAKE ? at(bar[0], bar[1], bar[2] + HOVER - 0.55 * (1 - risen)) : at(end[0], end[1], z - 0.6 * sunk);
    const size = 0.56 * Math.min(1, 1.7 / letter.length) / 20;               // its font is 20 units high, see write() in glass.js
    token.textContent = letter;
    token.style.opacity = way < TAKE ? risen : 1 - sunk;
    token.setAttribute("transform", "matrix(" + [...at(size * right[0], size * right[1], 0), ...at(0, 0, -size), ...spot].map((n) => n.toFixed(3)).join(" ") + ")");
  };
}
