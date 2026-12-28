// Run with: node --test
const test = require("node:test");
const assert = require("node:assert");
const { classify, HandTracker } = require("../gestures.js");
const { ParticleField } = require("../particles.js");

// Builds a simple upright hand. `curled` folds the fingers and `pinched` joins thumb and index.
function makeHand({ curled = [], pinched = false, x = 300, y = 300, size = 100 } = {}) {
  const p = Array(21);
  const at = (dx, dy) => ({ x: x + dx * size, y: y + dy * size });
  p[0] = at(0, 0);
  [[-0.3, -0.2], [-0.5, -0.5], [-0.7, -0.7], [-0.9, -0.9]].forEach((v, i) => (p[1 + i] = at(...v)));
  [-0.3, 0, 0.2, 0.4].forEach((dx, finger) => {
    const base = 5 + finger * 4;
    const tip = curled.includes(finger) ? -0.7 : -1.8;
    [-1, -1.3, (tip - 1.3) / 2, tip].forEach((dy, i) => (p[base + i] = at(dx, dy)));
  });
  if (pinched) { p[8] = at(-0.4, -1.5); p[4] = at(-0.45, -1.4); }
  return p;
}
const open = () => makeHand();
const fist = () => makeHand({ curled: [0, 1, 2, 3] });

test("recognizes each gesture", () => {
  assert.equal(classify(open()), "open");
  assert.equal(classify(fist()), "fist");
  assert.equal(classify(makeHand({ pinched: true })), "pinch");
  assert.equal(classify(makeHand({ curled: [2, 3] })), "move");
});

test("works at any distance from the camera", () => {
  for (const size of [30, 100, 300]) assert.equal(classify(makeHand({ pinched: true, size })), "pinch");
});

test("ignores a single bad frame", () => {
  const t = new HandTracker();
  for (let i = 0; i < 5; i++) t.update(open(), i * 33);
  t.update(fist(), 170);
  t.update(open(), 200);
  assert.equal(t.gesture, "open");
});

test("bursts once when a fist opens", () => {
  const t = new HandTracker();
  let time = 0;
  for (let i = 0; i < 5; i++) t.update(fist(), (time += 33));
  assert.equal(t.takeBurst(), false);
  for (let i = 0; i < 5; i++) t.update(open(), (time += 33));
  assert.equal(t.takeBurst(), true);
  assert.equal(t.takeBurst(), false);
});

function averageDistance(field, x, y) {
  let sum = 0;
  for (let i = 0; i < field.count; i++) sum += Math.hypot(field.x[i] - x, field.y[i] - y);
  return sum / field.count;
}

test("pinch gathers particles and an open palm clears them", () => {
  const hand = (gesture) => [{ x: 400, y: 300, vx: 0, vy: 0, gesture }];
  const field = new ParticleField(500);
  field.resize(800, 600);
  for (let i = 0; i < 240; i++) field.step(1 / 60, i / 60, hand("pinch"));
  assert.ok(averageDistance(field, 400, 300) < 60);
  for (let i = 0; i < 60; i++) field.step(1 / 60, i / 60, hand("open"));
  assert.ok(averageDistance(field, 400, 300) > 150);
  assert.ok(field.x.every(Number.isFinite));
});
