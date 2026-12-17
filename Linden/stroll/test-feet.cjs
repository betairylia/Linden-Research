// From Linden run node stroll/test-feet.cjs [seed ...]. Requires Node 20+.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const build = path.join(__dirname, "../build");

// Run the same classic scripts and the same gzip decoder as the browser.
global.window = global;
global.document = {
  createElement() { return { remove() {} }; },
  head: {
    appendChild(script) {
      document.currentScript = script;
      try {
        const source = fs.readFileSync(path.join(build, script.src), "utf8");
        vm.runInThisContext(source, { filename: script.src });
      } finally {
        document.currentScript = null;
      }
      script.onload();
    },
  },
};
require("./feet.js");

function checkGraph(w) {
  const { marks, p, links } = w;
  assert.equal(p.length, 3 * marks.graph.stances);
  let count = 0;
  for (let i = 0; i < p.length / 3; i++) {
    for (let dir = 0; dir < 4; dir++) {
      const j = links[4 * i + dir];
      if (j === -1) continue;
      const dx = p[3 * j] - p[3 * i], dy = p[3 * j + 1] - p[3 * i + 1];
      if (dx !== (dir === 0 ? -1 : dir === 1 ? 1 : 0) ||
          dy !== (dir === 2 ? -1 : dir === 3 ? 1 : 0) ||
          Math.abs(p[3 * j + 2] - p[3 * i + 2]) > 2 ||
          links[4 * j + (dir ^ 1)] !== i) {
        throw new Error("Invalid audited edge " + i + " to " + j);
      }
      count++;
    }
  }
  assert.equal(count, 2 * marks.graph.edges);
  for (const mark of marks.places) {
    const [x, y, z] = mark.stand;
    assert.deepEqual(w.point(mark.idx), [x + 0.5, y + 0.5, z + 1]);
  }
}

function checkWalls(w) {
  const { links, position } = w;
  let slide = false, corner = false;
  for (let i = 0; i < links.length / 4 && !(slide && corner); i++) {
    if (links[4 * i + 1] !== -1) continue;
    const north = links[4 * i + 3];
    if (!slide && north >= 0 && links[4 * north + 1] === -1) {
      w.reset(i);
      const [x, y] = position;
      w.move(100, 0, 0.3);
      assert.equal(w.index, i);
      assert.ok(position[0] < x + 0.5);
      w.move(1, 1, 0.04);
      assert.equal(w.index, north);
      assert.ok(position[0] < x + 0.5 && Math.abs(position[1] - y - 1) < 1e-6);
      slide = true;
    }
    if (!corner && north < 0) {
      w.reset(i);
      w.move(30, 30, 0.4);
      assert.equal(w.index, i);
      corner = true;
    }
  }
  assert.ok(slide && corner);
}

// Verify motion around cell corners, including exact diagonals and subpixel
// offsets. Each small move must follow zero, one or two actual graph edges.
function checkCorners(w) {
  const { p, links, position } = w;
  for (let id = 0; id < p.length / 3; id += 251) {
    for (let i = 0; i < 4; i++) {
      const x = i & 1, y = 2 + (i >> 1);
      w.reset(id);
      w.move(x ? .47 : -.47, y === 3 ? .47 : -.47, .02);
      w.move(x ? .08 : -.08, y === 3 ? .08 : -.08, .004);
      const a = links[4 * id + x], b = links[4 * id + y];
      assert.ok(w.index === id || w.index === a || w.index === b ||
                (a >= 0 && w.index === links[4 * a + y]) ||
                (b >= 0 && w.index === links[4 * b + x]));
      assert.equal(Math.floor(position[0]), p[3 * w.index]);
      assert.equal(Math.floor(position[1]), p[3 * w.index + 1]);
    }
  }
}

// Travel the best complete tour through the same move() API as manual input.
// Mix small and large frame displacements, including uneven stair ascents.
function walk(w, stops) {
  const pos = w.position;
  const order = w.marks.graph.best.route.map(i => stops[i]);
  w.reset(order[0]);
  let steps = 0, stairs = 0;
  for (const target of order.slice(1)) {
    const route = w.path(target);
    assert.equal(route[0], w.index);
    assert.equal(route.at(-1), target);
    for (let j = 1; j < route.length; j++) {
      const [x, y, z] = w.point(route[j]);
      if (z !== w.point(w.index)[2]) stairs++;
      const dx = x - pos[0], dy = y - pos[1];
      const frames = 1 + (j % 4);
      for (let f = 0; f < frames; f++) {
        w.move(dx / frames, dy / frames, 1 / (30 * frames));
        const base = 3 * w.index;
        assert.equal(Math.floor(pos[0]), w.p[base]);
        assert.equal(Math.floor(pos[1]), w.p[base + 1]);
        assert.ok(Math.abs(pos[2] - w.p[base + 2] - 1) <= 2);
        assert.ok(w.index === route[j - 1] || w.index === route[j]);
      }
      assert.equal(w.index, route[j]);
      assert.equal(w.distance(target), route.length - 1 - j);
      if (j % 97 === 0) assert.deepEqual(w.path(target), route.slice(j));
      steps++;
    }
    assert.deepEqual(w.path(target), [target]);
    w.move(0, 0, 1);
    assert.ok(Math.abs(pos[2] - w.point(target)[2]) < 1e-6);
  }
  assert.equal(steps, w.marks.graph.best.steps);
  assert.ok(stairs > 0);
  return { steps, stairs };
}

async function test(seed) {
  const begin = performance.now();
  const w = await window.Footpaths.load(seed);
  const loadMs = Math.round(performance.now() - begin);
  assert.deepEqual(w.marks, JSON.parse(fs.readFileSync(path.join(build, "marks-" + seed + ".json"))));
  const { graph, places } = w.marks;
  const stops = graph.nodes.map(id => places.find(m => m.main && m.district === id).idx);
  assert.equal(w.index, stops[0]);
  assert.deepEqual(w.position, w.point(stops[0]));
  assert.equal(w.distance(-1), -1);
  assert.deepEqual(w.path(graph.stances), []);
  checkGraph(w);
  checkWalls(w);
  checkCorners(w);
  const start = performance.now();
  for (const [j, target] of stops.entries()) {
    for (const [i, source] of stops.entries()) {
      w.reset(source);
      assert.equal(w.distance(target), graph.distances[i][j]);
      assert.equal(w.path(target).length, graph.distances[i][j] + 1);
    }
  }
  const bfsMs = Math.round((performance.now() - start) / stops.length);
  console.log(seed, { loadMs, bfsMs, stances: graph.stances, ...walk(w, stops) });
}

(async () => {
  const seeds = process.argv.slice(2).map(Number);
  for (const seed of seeds.length ? seeds : [2, 6, 8, 12, 42, 211]) await test(seed);
})().catch(e => {
  console.error(e);
  process.exitCode = 1;
});
