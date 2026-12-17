// Run node stroll/test-guide.cjs [seeds...] after packing the walking graphs.
const assert = require("node:assert/strict");
const path = require("node:path");

global.window = global;
global.document = {
  createElement() { return { remove() {} }; },
  head: {
    appendChild(script) {
      document.currentScript = script;
      try {
        require(path.resolve(__dirname, "../build", script.src));
      } finally {
        document.currentScript = null;
      }
      script.onload();
    },
  },
};
require("./feet.js");
require("./festival.js");
require("./guide.js");

const wrap = x => Math.atan2(Math.sin(x), Math.cos(x));

async function test(seed) {
  const feet = await Footpaths.load(seed);
  const guide = LanternGuide.create(feet);
  const { targets } = Festival.create(feet.marks);
  const start = targets.find(t => t.kind === "Landing");
  const order = feet.marks.graph.best.route.map(n =>
    targets.find(t => t.district === feet.marks.graph.nodes[n] && t.kind !== "Water"));
  const stops = [...order, ...targets.filter(t => !order.includes(t)), start];
  assert.ok(!guide.active && !guide.start(-1));
  // The caller may omit the camera pose even at an already reached counter.
  assert.ok(guide.start(start.idx));
  for (let i = 0; i < 120 && guide.active; i++) {
    const pose = guide.step(1 / 60);
    assert.ok(Number.isFinite(pose.yaw) && Number.isFinite(pose.pitch));
    assert.ok(!pose.moving);
  }
  assert.ok(!guide.active);
  let steps = 0, frames = 0, turns = 0;
  let yaw = Math.PI * 3, pitch = .3;
  let expected, cursor;
  // Reject direct position changes, skipped route nodes and non-neighbour moves.
  feet.reset = () => assert.fail("Guide tried to teleport");
  const move = feet.move.bind(feet);
  feet.move = (dx, dy, dt) => {
    const before = feet.index;
    assert.ok(Math.hypot(dx, dy) <= 1.00000001);
    move(dx, dy, dt);
    if (before !== feet.index) {
      assert.equal(feet.index, expected[++cursor]);
      assert.ok(feet.links.subarray(4 * before, 4 * before + 4).includes(feet.index));
      steps++;
    }
  };

  function begin(target) {
    expected = feet.path(target.idx);
    cursor = 0;
    const before = feet.position.slice();
    assert.ok(guide.start(target.idx, yaw, pitch));
    assert.ok(guide.active && guide.goal === target.idx);
    assert.deepEqual(feet.position, before);
    assert.ok(!guide.step(0, 80).moving);
  }

  function frame(dt, speed) {
    const before = feet.position.slice();
    const state = guide.step(dt, speed);
    const angle = Math.abs(state.yaw - yaw);
    assert.ok(angle <= 2.8 * dt + .0021);
    assert.ok(Math.abs(state.pitch - pitch) <= 1.6 * dt + .0021);
    assert.ok(Math.hypot(feet.position[0] - before[0], feet.position[1] - before[1]) <= speed * dt + 1e-6);
    assert.equal(state.active, guide.active);
    assert.equal(state.arrived, !guide.active);
    assert.equal(state.moving, feet.position[0] !== before[0] || feet.position[1] !== before[1]);
    if (angle > .001 && !state.moving) turns++;
    yaw = state.yaw;
    pitch = state.pitch;
    frames++;
  }

  for (const target of stops) {
    // Start very close to the corner of the containing stance.
    move(.49999, -.49999, .04);
    begin(target);
    const startFrame = frames;
    while (guide.active) {
      const dt = [1/30, 1/60, 1/120, .072, .01][frames % 5];
      frame(dt, frames % 240 > 140 ? 145 : 80);
      assert.ok(frames - startFrame < 12000, "Guide stalled at " + target.name);
    }
    assert.equal(feet.index, target.idx);
    assert.equal(cursor, expected.length - 1);
    const [x, y] = feet.point(target.idx);
    assert.ok(Math.hypot(feet.position[0] - x, feet.position[1] - y) < 1e-6);
    assert.ok(Math.abs(wrap(yaw - Math.atan2(...target.look))) < 1e-6);
    assert.ok(!guide.step(1/60, 80).arrived);
  }

  begin(order[1]);
  for (let i = 0; i < 60; i++) frame(1/60, 43);
  guide.stop();
  const paused = feet.position.slice();
  assert.ok(!guide.step(.1, 145).moving);
  assert.deepEqual(feet.position, paused);
  begin(order[2]);
  for (let i = 0; i < 70; i++) frame(1/60, 145);
  begin(start);
  const old = frames;
  while (guide.active) {
    frame(1/60, 80);
    assert.ok(frames - old < 1600, "Guide stalled on return");
  }
  assert.equal(feet.index, start.idx);
  console.log(seed, { targets: targets.length, steps, frames, turningInPlace: turns });
}

(async () => {
  const seeds = process.argv.slice(2).map(Number);
  for (const seed of seeds.length ? seeds : [2, 6, 8, 12, 42, 211]) await test(seed);
})().catch(e => {
  console.error(e);
  process.exitCode = 1;
});
