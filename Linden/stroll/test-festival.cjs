// From Linden, node stroll/test-festival.cjs [seed ...]. Optional --audio uses
// Playwright's Chromium or set CHROMIUM_PATH to a local Chromium executable.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

global.window = global;
require("./festival.js");

const permutations = list => list.length
  ? list.flatMap(head => permutations(list.filter(x => x !== head)).map(tail => [head, ...tail]))
  : [[]];
const orders = permutations(["Mint", "Scriptorium", "Hothouse"]);
const marksFor = seed => JSON.parse(fs.readFileSync(path.join(__dirname, "../build/marks-" + seed + ".json")));

function test(marks, order, song) {
  const game = Festival.create(marks);
  const get = kind => game.targets.find(t => t.kind === kind);
  const play = (kind, success = true) => {
    const feedback = game.use(get(kind));
    assert.equal(feedback.success, success);
    assert.ok(feedback.title && feedback.text && feedback.text.length <= 60);
    const loaded = Festival.create(marks);
    loaded.restore(JSON.parse(JSON.stringify(game.save())));
    assert.deepEqual(loaded.status(), game.status());
    assert.deepEqual(loaded.targets, game.targets);
    assert.deepEqual(loaded.goal(), game.goal());
    loaded.dispose();
    return feedback;
  };

  assert.equal(game.goal(), get("Landing"));
  assert.equal(new Set(game.targets.map(t => t.idx)).size, game.targets.length);
  for (const t of game.targets) {
    const mark = marks.places.find(p => p.idx === t.idx);
    assert.equal(mark.district, t.district);
    assert.ok(t.kind === "Water" ? mark.item === "Water" : mark.main);
    assert.ok(t.name && t.title);
  }
  for (const kind of [...order, "Belfry", "Water"]) play(kind, false);
  play("Landing");
  assert.equal(game.status().intro, true);
  const firstDistrict = marks.graph.nodes[marks.graph.best.route[1]];
  assert.equal(game.goal().district, firstDistrict);
  // Choosing a different destination must update the HUD without changing the quest.
  const recommended = game.goal();
  assert.match(game.status(get("Scriptorium")).title, /书楼/);
  assert.match(game.status(get("Mint")).title, /铸坊/);
  assert.match(game.status(get("Water")).hint, /取露/);
  assert.match(game.status(get("Belfry")).hint, /查看钟座/);
  const stall = game.targets.find(t => !t.main);
  assert.ok(game.status(stall).hint.includes(stall.title));
  assert.equal(game.goal(), recommended);
  play("Belfry", false);
  for (const [i, kind] of order.entries()) {
    if (kind === "Mint") {
      play(kind);
      assert.equal(game.goal(), get(kind));
      game.update(.37, false, false);
      play(kind);
      game.update(.68, false, false);
      play(kind);
      assert.deepEqual(game.save().beats, [.37, .68]);
    } else if (kind === "Scriptorium") {
      play(kind);
      game.update(song ? 4.2 : 8.2, false, false);
      assert.ok(get(kind).title.includes(song ? "星雨" : "归帆"));
      play(kind);
      assert.equal(game.save().score, song);
    } else {
      play(kind, false);
      assert.equal(game.goal(), get("Water"));
      play("Water");
      assert.equal(game.goal(), get(kind));
      play(kind);
    }
    const before = game.save();
    play(kind);
    assert.deepEqual(game.save(), before);
    assert.equal(game.status().count, i + 1);
    if (i < 2) play("Belfry", false);
  }
  assert.equal(game.goal(), get("Belfry"));
  assert.equal(play("Belfry").finale, true);
  assert.equal(game.goal(), null);
  assert.equal(game.status().complete, true);
  assert.match(game.status(get("Mint")).hint, /试敲音锤/);
  assert.match(game.status(get("Belfry")).hint, /重奏夜钟/);
  const side = game.targets.filter(t => !t.main);
  for (const [i, target] of side.entries()) {
    game.use(target);
    game.use(target);
    assert.equal(game.status().extra, i + 1);
  }
  assert.equal(play("Belfry").finale, false);
  assert.equal(game.goal(), null);
  game.restore({ ...game.save(), seed: -1 });
  assert.equal(game.goal(), get("Landing"));
  game.restore({ version: 1, seed: marks.graph.seed, intro: true, complete: true, score: 12, taps: -1, stamps: [{}] });
  assert.equal(game.status().complete, false);
  assert.equal(game.status().count + game.status().extra, 0);
  game.dispose();
}

async function audio(marks) {
  const browser = await require("playwright").chromium.launch({
    headless: true, executablePath: process.env.CHROMIUM_PATH || undefined,
  });
  try {
    const tab = await browser.newPage();
    await tab.addScriptTag({ path: path.join(__dirname, "festival.js") });
    const levels = await tab.evaluate(async marks => {
      // Render the score in memory. Never request a sound device.
      const sampleRate = 44100;
      const ctx = new OfflineAudioContext(1, sampleRate * 14, sampleRate);
      const Native = window.AudioContext;
      window.AudioContext = function () {
        return new Proxy(ctx, {
          get(context, key) {
            if (key === "state") return "running";
            if (key === "close") return () => Promise.resolve();
            const value = context[key];
            return typeof value === "function" ? value.bind(context) : value;
          },
        });
      };
      const game = Festival.create(marks);
      if (!game.audio(true)) throw Error("Audio setup failed");
      const task = name => game.use(game.targets.find(t => t.kind === name));
      game.update(.1, true, true);
      task("Landing");
      const stages = [
        [.8, () => task("Mint")], [1.2, () => task("Mint")], [1.75, () => task("Mint")],
        [2.6, () => task("Scriptorium")], [3.4, () => task("Scriptorium")],
        [4, () => task("Water")], [4.9, () => task("Hothouse")],
        [5.76, () => game.use(game.targets.find(t => !t.main))], [6.4, () => task("Belfry")],
      ];
      let last = 0;
      for (const [time, act] of stages) ctx.suspend(time).then(() => {
        game.update(time - last, false, false);
        last = time;
        act();
        ctx.resume();
      });
      const buffer = (await ctx.startRendering()).getChannelData(0);
      game.audio(false);
      game.dispose();
      window.AudioContext = Native;
      let peak = 0;
      const rms = [];
      for (let i = 0; i < buffer.length; i += sampleRate) {
        let power = 0;
        for (const x of buffer.subarray(i, i + sampleRate)) {
          power += x * x;
          peak = Math.max(peak, Math.abs(x));
        }
        rms.push(Math.sqrt(power / sampleRate));
      }
      return { peak, rms };
    }, marks);
    assert.ok(levels.rms.every(x => x > .0001 && x < .35));
    assert.ok(levels.peak < 1);
    console.log("Offline Web Audio peak", levels.peak.toFixed(3), "RMS", levels.rms.map(x => x.toFixed(3)).join(" "));
  } finally {
    await browser.close();
  }
}

(async () => {
  const args = process.argv.slice(2);
  const seeds = args.filter(a => a !== "--audio").map(Number);
  if (!seeds.length) seeds.push(2, 6, 8, 12, 42, 211);
  for (const seed of seeds) {
    const marks = marksFor(seed);
    for (const order of orders) for (const song of [0, 1]) test(marks, order, song);
    console.log(seed, "all six orders × both scores passed");
  }
  if (args.includes("--audio")) await audio(marksFor(seeds[0]));
})().catch(e => {
  console.error(e);
  process.exitCode = 1;
});
