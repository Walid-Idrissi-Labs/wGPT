// The wheel of names on the left. The names sit on a circle, one of them rests in the middle,
// and scrolling, dragging, clicking or the arrow keys bring another one there.

// A scroll gesture moves one name, or a few when it is a hard one. magnet() returns a function
// that is fed every scroll event and answers -1, 0 or +1. After the fingers lift, a touchpad keeps
// sending smaller and smaller events; those must not count, or one flick would run through the list.
function magnet() {
  const QUIET = 140;                           // ms without events: the gesture is over
  const HOLD = 300;                            // ms a step blocks the start of the next gesture
  const PUSH = 24;                             // px of scrolling that make the first step
  const HARD = 90;                             // px in a single event: a hard scroll
  const RUN = 110;                             // ms between steps while the scroll stays hard
  const MOST = 4;                              // steps one gesture can make at most
  let last = -Infinity, before = 0, held = -Infinity, next = -Infinity, armed = false, moved = 0, made = 0;
  return (delta, now) => {
    const size = Math.abs(delta), gap = now - last;
    const rising = size > before * 1.5 + 4;    // what is left of a gesture only shrinks, so a jump up is a new push
    last = now;
    before = size;
    if (gap > QUIET || (rising && now >= held)) {              // a new gesture begins
      if (gap > QUIET) moved = 0;
      armed = true;
      made = 0;
    }
    let step = 0;
    if (armed && now >= held) {                                // its first step, after a small push
      moved += delta;
      if (Math.abs(moved) >= PUSH) step = Math.sign(moved);
    } else if (made > 0 && made < MOST && size >= HARD && now >= next) {
      step = Math.sign(delta);                                 // a hard scroll carries on for a few names
    }
    if (!step) return 0;
    armed = false;
    moved = 0;
    made++;
    held = now + HOLD;
    next = now + RUN;
    return step;
  };
}

// root holds the names. onChange(index) is called when another name comes to rest in the middle.
// Scrolling anywhere over area turns the wheel.
function makeWheel(root, labels, onChange, area = root) {
  const ROW = 42;                              // px from one name to the next
  const TILT = 6 * Math.PI / 180;              // angle from one name to the next, on the circle
  const RADIUS = ROW / TILT;
  const CURVE = 0.6;                           // how far the circle pulls the far names to the left: 1 is a true circle
  const still = matchMedia("(prefers-reduced-motion: reduce)");
  const flat = matchMedia("(max-width: 820px)");   // on a narrow screen the names lie in a row that scrolls sideways
  let at = 0, target = 0, frame = 0, then = 0, drag = null, dragged = false;

  const items = labels.map((label, i) => {
    const item = document.createElement("div");
    item.id = "wheel-" + i;
    item.setAttribute("role", "option");
    item.textContent = label;
    item.addEventListener("click", () => { if (!dragged) go(i); });
    root.appendChild(item);
    return item;
  });

  // put every name on the circle, for the position the wheel is at
  function place() {
    items.forEach((item, i) => {
      if (flat.matches) return item.removeAttribute("style");
      const far = Math.abs(i - at);
      const angle = Math.max(-Math.PI / 2, Math.min(Math.PI / 2, (i - at) * TILT));
      const x = -RADIUS * (1 - Math.cos(angle)) * CURVE, y = RADIUS * Math.sin(angle);
      item.style.transform = "translate(" + x.toFixed(2) + "px, calc(" + y.toFixed(2) + "px - 50%)) rotate(" + (angle * 180 / Math.PI).toFixed(3) + "deg)";
      item.style.opacity = Math.max(0.05, 1 - far * 0.24);
      item.style.filter = still.matches ? "none" : "blur(" + (far * 1.4).toFixed(2) + "px)";
      item.style.setProperty("--near", Math.max(0, 1 - far).toFixed(3));   // 1 on the middle name, 0 from its neighbours on
    });
  }

  // glide towards the target, at the same pace whatever the frame rate
  function tick(now) {
    at += (target - at) * (1 - Math.exp(-Math.max(0, Math.min(now - then, 50)) / 200));
    then = now;
    if (still.matches || Math.abs(target - at) < 0.001) at = target;
    place();
    frame = at === target ? 0 : requestAnimationFrame(tick);
  }

  function mark() {
    items.forEach((item, i) => item.setAttribute("aria-selected", i === target));
    root.setAttribute("aria-activedescendant", "wheel-" + target);
    if (flat.matches) items[target].scrollIntoView({ inline: "center", block: "nearest" });
  }

  function go(index) {
    const next = Math.max(0, Math.min(labels.length - 1, index));
    if (next === target) return;
    target = next;
    mark();
    if (!frame) { then = performance.now(); frame = requestAnimationFrame(tick); }
    onChange(target);
  }

  const pull = magnet();
  area.addEventListener("wheel", (e) => {
    if (flat.matches) return;                  // the row of names scrolls by itself
    e.preventDefault();                        // the page stays put while the wheel turns
    go(target + pull(e.deltaMode === 1 ? e.deltaY * 24 : e.deltaY, performance.now()));
  }, { passive: false });

  // dragging moves by whole names too
  root.addEventListener("pointerdown", (e) => {
    dragged = false;
    if (!flat.matches) drag = { y: e.clientY, from: target, id: e.pointerId };
  });
  root.addEventListener("pointermove", (e) => {
    if (!drag) return;
    if (!dragged && Math.abs(e.clientY - drag.y) > 4) {
      dragged = true;
      root.setPointerCapture(drag.id);         // only once it is a real drag, so a plain click still reaches the name
      root.classList.add("is-dragging");
    }
    if (dragged) go(drag.from + Math.round((drag.y - e.clientY) / ROW));
  });
  const drop = () => { drag = null; root.classList.remove("is-dragging"); };
  root.addEventListener("pointerup", drop);
  root.addEventListener("pointercancel", drop);

  root.addEventListener("keydown", (e) => {
    const step = { ArrowUp: -1, ArrowLeft: -1, ArrowDown: 1, ArrowRight: 1 }[e.key];
    if (!step) return;
    e.preventDefault();
    e.stopPropagation();                       // the page listens for the arrows too; one step is enough
    go(target + step);
  });

  flat.addEventListener("change", () => { place(); mark(); });
  place();
  mark();
  return { items, go, index: () => target };
}
