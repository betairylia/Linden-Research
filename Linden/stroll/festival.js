// Night of Chimes. The host handles proximity, E presses, rendering and storage.
(function (host) {
  "use strict";

  const errands = ["Mint", "Scriptorium", "Hothouse"];
  const songs = [
    { name: "归帆", notes: [74, 71, 69, 66, 64, 62] },
    { name: "星雨", notes: [69, 74, 76, 78, 76, 71] },
  ];
  const pageSeconds = 4;
  const main = {
    Landing: ["船埠", "tickets"],
    Mint: ["铸坊", "Anvil"],
    Scriptorium: ["书楼", "Desk"],
    Hothouse: ["温室花圃", "Garden"],
    Belfry: ["钟塔", "Chime"],
  };
  // Each optional district has one stamp at its public counter. The stamp's
  // pitch joins the coda in the order in which the player visited the stalls.
  const stalls = {
    Inn: ["客栈", "喝一杯热茶", "杯底浮出一只小船。掌柜把茶盏倒扣，在船票上印了个圆月。", 78],
    Heart: ["市心", "挑一缕丝线", "你挑了湖蓝的那缕。店主替你把船票的缺口补成一道浪。", 74],
    Stage: ["戏台", "掀开展柜的红绸", "下面藏着一只木刻的小手。你按了按，它在票上拍了个巴掌印。", 81],
    Observatory: ["星台", "临摹星图", "你照着桌上的航图点了七颗星。赶夜船的人把它们叫作归家的梯子。", 86],
    Exchange: ["商会", "兑换旧票根", "票商从抽屉深处翻出一枚旧钢印。上面那艘船还只有一片帆。", 71],
    Chapel: ["礼堂", "翻开祈愿簿", "每年都有人写下同一句话。愿最后一艘船，也赶得上热汤。", 76],
    Post: ["邮局", "给自己寄封信", "你在信上写下今天的风向。邮差一笑，给信封和船票各盖了一只飞鱼。", 83],
    Quay: ["码头", "翻看进港簿", "这一页记着十二袋面粉和一篮会唱歌的梨。你把梨印带走了。", 69],
    Orchard: ["果园", "接住落果", "一颗梨落在掌心，轻轻哼了一声。你用梨梗在票边印了一颗星。", 81],
    Apiary: ["蜂场", "尝一匙花蜜", "卖蜜人用一小片蜂巢蘸了蘸蜜，票上多了六角形的金窗。", 83],
    Bakery: ["面包房", "掰开热面包", "面包里有一颗糖做的船锚。趁它还没融化，你在票上留了个印。", 78],
    Tailor: ["裁缝铺", "试戴丝带", "裁缝剪下丝带的两个角，把一对燕尾缝在船票边上。", 74],
  };
  const homes = [
    ["藤下小院", "在长椅歇脚", "有人在椅背刻了只打盹的猫。你把它拓在船票上。", 71],
    ["南风小院", "听听椅下的风", "长椅下系着一串小贝壳。你挑最响的那枚在票上压下一道螺旋。", 76],
    ["灯下小院", "翻看椅上的画册", "最后一页画着一扇亮灯的窗。你也在票上添了一扇。", 81],
  ];

  function targetsFor(marks) {
    let house = 0;
    const targets = marks.places.filter(p => p.main).map(p => {
      const kind = marks.buildings[p.district];
      const station = main[kind];
      const stall = kind === "House" ? homes[house++ % homes.length] : stalls[kind];
      if (station ? station[1] !== p.item : !stall) {
        throw new Error("未知节庆工位 " + kind + "/" + p.item);
      }
      return { ...p, kind, main: !!station, name: (station || stall)[0], stall, done: false };
    });
    const garden = targets.find(t => t.kind === "Hothouse");
    const distance = p => Math.hypot(...p.stand.map((v, i) => v - garden.stand[i]));
    const water = marks.places.filter(p => p.district === garden.district && p.item === "Water")
      .sort((a, b) => distance(a) - distance(b))[0];
    if (!water) throw new Error("温室缺少水台");
    targets.push({ ...water, kind: "Water", name: "温室水台", main: true, done: false });
    return targets;
  }

  function create(marks) {
    const targets = targetsFor(marks);
    const at = Object.fromEntries(targets.filter(t => t.main).map(t => [t.kind, t]));
    const byId = new Map(targets.map(t => [t.idx, t]));
    const order = marks.graph.best.route.map(i => marks.buildings[marks.graph.nodes[i]])
      .filter(kind => errands.includes(kind));
    const sound = soundtrack();
    let state;
    let tapClock = 0;
    let pageClock = 0;
    let playedPages = 0;
    const count = () => errands.filter(k => at[k].done).length;
    const page = () => songs[state.page];

    function refresh() {
      const { intro, taps, score, dew, flower, complete, stamps } = state;
      for (const t of targets) {
        if (t.main) continue;
        t.done = stamps.includes(t.idx);
        t.title = t.done ? "回看票印" : t.stall[1];
      }
      at.Landing.done = intro;
      at.Landing.title = intro ? "翻看船票" : "领取夜钟委托";
      at.Mint.done = taps === 3;
      at.Mint.title = ["落第一锤", "敲第二锤", "最后一锤", "试敲音锤"][taps];
      at.Scriptorium.done = score !== null;
      at.Scriptorium.title = score !== null ? "重听《" + songs[score].name + "》" :
        state.reading ? "抄下《" + page().name + "》" : "试听两页乐谱";
      at.Water.done = dew;
      at.Water.title = dew ? "拨动水面" : "用小瓶取露";
      at.Hothouse.done = flower;
      at.Hothouse.title = flower ? "闻闻花香" : dew ? "滴露催花" : "查看花苞";
      at.Belfry.done = complete;
      at.Belfry.title = complete ? "重奏夜钟" : count() === 3 ? "敲响夜钟" : "查看钟座";
      if (!intro) {
        for (const t of targets) if (t.main && t !== at.Landing) t.title = "打听夜钟节";
      }
    }

    function goal() {
      if (!state.intro) return at.Landing;
      if (state.complete) return null;
      const kind = state.active || order.find(k => !at[k].done) || "Belfry";
      return kind === "Hothouse" && !state.dew ? at.Water : at[kind];
    }

    function status(pin = null) {
      const next = pin || goal();
      const { intro, complete, stamps, taps, reading } = state;
      // A visit on the map can be a detour. Keep the underlying quest intact.
      if (pin && (!pin.main || pin.done || (!intro && pin !== at.Landing) ||
          (pin === at.Belfry && count() < 3))) {
        return {
          title: "地图 · " + pin.name, hint: "走近后按 E " + pin.title + "。按 M 可跟随委托。",
          intro, count: count(), complete, extra: stamps.length,
        };
      }
      const [title, hint] = {
        Landing: ["末班船的委托", "到船埠票台按 E，领取三张委托。"],
        Mint: ["铸坊 · 打制音锤", taps ? "按 E 再敲" + (3 - taps) + "次，夜钟会记住你的节奏。" :
          "在铁砧前按三次 E，自由打拍。"],
        Scriptorium: ["书楼 · 抄一页谱", reading ? "每四秒换一页，按 E 抄下《" + page().name + "》。" :
          "在书桌前按 E 试听，再按 E 抄下喜欢的曲子。"],
        Water: ["温室 · 取一瓶露", "到水台按 E 取露，再去花圃。"],
        Hothouse: ["温室 · 摘月见花", "在花圃前按 E，把露水滴在花苞上。"],
        Belfry: ["钟塔 · 送出船讯", "到大钟前按 E，给末班船引路。"],
        End: ["夜钟守望人", "末班船已靠岸。还能收集票印，回钟塔重奏。"],
      }[next ? next.kind : "End"];
      return { title, hint, intro, count: count(), complete, extra: stamps.length };
    }

    function reply(title, text, success = true, finale = false) {
      refresh();
      return { title, text, success, finale };
    }

    function use(target) {
      const t = byId.get(target && target.idx);
      if (!t) return reply("附近无人", "走近摊位再试试。", false);
      if (!t.main) {
        const [, , story, note] = t.stall;
        if (!t.done) state.stamps.push(t.idx);
        sound.stamp(note);
        const full = state.stamps.length === targets.length - Object.keys(at).length;
        return reply(t.done ? t.name : full ? "集齐票印 · 满城和声" : t.name + " · 获得票印", story);
      }
      if (t.kind === "Landing") {
        if (state.complete) return reply("船埠留条", "船长写道，隔着雾都能认出你的拍子。明年再见！");
        if (state.intro) return reply("三张委托", "音锤定节拍，乐谱定曲调，月见花把钟声送进雾里。三处先去哪儿都行。");
        state.intro = true;
        sound.ticket();
        return reply("夜钟节 · 雾里的末班船", "末班船找不到岸了！请去铸坊打音锤、书楼抄谱、温室摘花，再上钟塔引路。先去哪儿都行。");
      }
      if (!state.intro) return reply("船埠在等你", "听说今晚的钟还没人敲，快去船埠票台问问。", false);
      if (t.kind === "Belfry") {
        if (count() < 3) {
          const missing = ["音锤", "乐谱", "月见花"].filter((_, i) => !at[errands[i]].done);
          return reply("钟声未起", "钟座还缺" + missing.join("、") + "。集齐三件，就能给雾里的船引路。", false);
        }
        const first = !state.complete;
        state.complete = true;
        const song = songs[state.score];
        sound.bells(song.notes, state.beats, state.stamps.map(id => byId.get(id).stall[3]));
        return reply(first ? "获得称号 · 夜钟守望人" : "重奏《" + song.name + "》",
          first ? "花瓣随《" + song.name + "》飞进雾里。远处传来一声长笛，末班船靠岸了！票印越多，重奏时的和声越丰富。" :
            "你的拍子又在枝头响起。" + (state.stamps.length ? "船票上的每一枚印记，都回了一声。" : "去街上收集票印，就有人为你和声。"),
          true, first);
      }
      const kind = t.kind === "Water" ? "Hothouse" : t.kind;
      if (!at[kind].done) state.active = kind;
      switch (t.kind) {
        case "Mint":
          if (t.done) {
            sound.hammer(2);
            return reply("掌心的音锤", "轻敲一下，锤柄里还留着你打下的三拍。");
          }
          if (state.taps) state.beats[state.taps - 1] = Math.max(.24, Math.min(.96, tapClock));
          tapClock = 0;
          sound.hammer(state.taps++);
          if (state.taps < 3) return reply("铁砧 · " + state.taps + " / 3",
            state.taps === 1 ? "铜片弯成了一弯月。按 E 落第二锤，快慢由你。" : "月牙咬住了锤柄。再按一次 E 把节拍封进去。");
          state.active = null;
          return reply("获得音锤", "三拍都留在了锤心里。敲钟的时候，它会照着你的快慢再响一遍。");
        case "Scriptorium":
          if (t.done) {
            sound.phrase(songs[state.score].notes);
            return reply("墨迹已干", "你用手指划过谱上的小点。《" + songs[state.score].name + "》又轻轻响了起来。");
          }
          if (!state.reading) {
            state.reading = true;
            pageClock = 0;
            playedPages = 1;
            sound.phrase(page().notes);
            return reply("风在翻谱", "《归帆》低回，《星雨》轻快。每四秒换一页，按 E 抄下眼前这页。");
          }
          state.score = state.page;
          state.reading = false;
          state.active = null;
          sound.ink();
          return reply("获得乐谱 · " + page().name, "墨点跳上五线谱。钟声会唱你选的这首曲子。");
        case "Water":
          sound.dew();
          if (t.done) return reply("水台", state.flower ? "水面上只剩一圈圈月光。" : "瓶子已经满了。去温室花圃按 E 催花吧。");
          state.dew = true;
          return reply("一瓶月露", "瓶里亮起一小轮月亮。去花圃按 E，把露水滴进花心。");
        case "Hothouse":
          if (!state.dew) return reply("花苞还在睡", "先去温室水台按 E 取一瓶月露，再回来催花。", false);
          sound.bloom();
          if (t.done) return reply("月见花", "靠近花心，能听到海浪拍在船舷上的声音。");
          state.flower = true;
          state.active = null;
          return reply("获得月见花", "一滴月露落下，花瓣一层层舒展开。你摘下最亮的一朵。");
      }
    }

    function update(dt, moving, sprint) {
      if (!(dt > 0) || !Number.isFinite(dt)) return;
      tapClock += dt;
      if (state.reading) {
        pageClock += dt;
        if (pageClock >= pageSeconds) {
          state.page = (state.page + Math.floor(pageClock / pageSeconds)) % songs.length;
          pageClock %= pageSeconds;
          refresh();
          // Wind keeps turning the pages. Do not play previews indefinitely if
          // the player wanders off before taking a copy.
          if (state.active === "Scriptorium" && playedPages++ < 4) sound.phrase(page().notes);
        }
      }
      sound.update(dt, moving, sprint);
    }

    function save() {
      return { ...state, stamps: [...state.stamps], beats: [...state.beats] };
    }

    function restore(data) {
      const seed = marks.graph.seed;
      const src = data && data.version === 1 && data.seed === seed ? data : {};
      const intro = src.intro === true;
      const dew = intro && src.dew === true;
      const score = intro && (src.score === 0 || src.score === 1) ? src.score : null;
      const stamps = Array.isArray(src.stamps) ? src.stamps.filter(idx => byId.get(idx)?.main === false) : [];
      state = {
        version: 1, seed, intro, score, dew,
        taps: intro && [1, 2, 3].includes(src.taps) ? src.taps : 0,
        beats: [0, 1].map(i => {
          const value = src.beats?.[i];
          return value >= .24 && value <= .96 && Number.isFinite(value) ? value : .55;
        }),
        flower: dew && src.flower === true,
        reading: intro && score === null && src.reading === true,
        page: score ?? (src.page === 1 ? 1 : 0),
        stamps: Array.from(new Set(stamps)),
        complete: false,
      };
      refresh();
      state.complete = count() === 3 && src.complete === true;
      state.active = intro && errands.includes(src.active) && !at[src.active].done ? src.active : null;
      pageClock = playedPages = 0;
      tapClock = .55;
      refresh();
    }

    restore(null);
    return { targets, goal, status, use, update, audio: sound.enable, dispose: sound.dispose, save, restore };
  }

  // All voices share D major. Generate the sound bank lazily on a user gesture.
  function soundtrack() {
    let voice = null;
    function enable(on) {
      if (!on) return dispose();
      const Context = host.AudioContext || host.webkitAudioContext;
      if (!Context) return false;
      try {
        if (!voice) voice = instruments(new Context());
        voice.resume();
        return true;
      } catch (_) {
        return dispose();
      }
    }
    function dispose() {
      voice?.close();
      voice = null;
      return false;
    }
    const result = { enable, dispose };
    for (const action of ["update", "phrase", "ticket", "ink", "hammer", "dew", "bloom", "bells", "stamp"]) {
      result[action] = (...args) => voice?.[action](...args);
    }
    return result;
  }

  function instruments(ctx) {
    const master = ctx.createGain();
    master.gain.value = .71;
    master.connect(ctx.destination);

    // Low-passed echoes between the crowns. Keep footfalls on the dry bus.
    const air = ctx.createGain();
    const delay = ctx.createDelay();
    const damp = ctx.createBiquadFilter();
    damp.frequency.value = 2600;
    const reflection = ctx.createGain();
    reflection.gain.value = .19;
    delay.delayTime.value = .34;
    air.connect(master);
    air.connect(delay);
    delay.connect(damp);
    damp.connect(reflection);
    reflection.connect(delay);
    reflection.connect(master);

    const buffer = ctx.createBuffer(1, ctx.sampleRate * 4, ctx.sampleRate);
    const samples = buffer.getChannelData(0);
    for (let i = 0; i < samples.length; i++) samples[i] = Math.random() * 2 - 1;

    function noiseBand(frequency) {
      const src = ctx.createBufferSource();
      const filter = ctx.createBiquadFilter();
      filter.type = "bandpass";
      filter.frequency.value = frequency;
      filter.Q.value = .78;
      src.buffer = buffer;
      src.connect(filter);
      return { src, filter };
    }

    // Distant leaf wash and a slower swell under the bridges.
    for (const [hz, amount, rate] of [[410, .052, .067], [2700, .009, .119]]) {
      const { src, filter } = noiseBand(hz);
      const wind = ctx.createGain();
      const depth = ctx.createGain();
      const swell = ctx.createOscillator();
      wind.gain.value = amount;
      depth.gain.value = amount * .55;
      swell.frequency.value = rate;
      swell.connect(depth);
      depth.connect(wind.gain);
      filter.connect(wind);
      wind.connect(master);
      src.loop = true;
      src.start();
      swell.start();
    }

    function envelope(input, bus, start, volume, attack, length) {
      const env = ctx.createGain();
      env.gain.setValueAtTime(0, start);
      env.gain.linearRampToValueAtTime(volume, start + attack);
      env.gain.exponentialRampToValueAtTime(.00003, start + length);
      input.connect(env);
      env.connect(bus);
    }

    function hiss(t, hz, volume, length, attack = .005) {
      const { src, filter } = noiseBand(hz);
      envelope(filter, master, t, volume, attack, length);
      src.start(t, Math.random() * 2);
      src.stop(t + length);
    }

    function tone(t, hz, volume, length, attack = .007, to = hz, bus = air) {
      const osc = ctx.createOscillator();
      osc.frequency.setValueAtTime(hz, t);
      if (hz !== to) osc.frequency.exponentialRampToValueAtTime(to, t + length);
      envelope(osc, bus, t, volume, attack, length);
      osc.start(t);
      osc.stop(t + length);
    }

    const hz = midi => 440 * 2 ** ((midi - 69) / 12);
    function pluck(t, midi, volume) {
      const f = hz(midi);
      tone(t, f, volume, 2.4);
      tone(t, f * 2.003, volume * .37, 1.2);
      tone(t, f * 3.02, volume * .14, .32);
    }

    function bell(t, midi, level, decay) {
      const f = hz(midi);
      for (const [ratio, strength, tail] of [
        [.5, .43, .84], [1, 1, 1], [1.004, .34, .72], [1.193, .16, .34],
        [1.5, .25, .54], [2.006, .44, .72], [2.76, .13, .33], [4.08, .09, .2],
      ]) tone(t, f * ratio, level * strength, decay * tail);
      hiss(t, 2800, level * .6, .09);
    }

    function line(t, notes, step, level) {
      notes.forEach((n, i) => pluck(t + i * step, n, level));
    }

    // One bar of broken chords per breath, with a pickup on alternate bars.
    const bars = [
      [50, 57, 66, 69, 76], [47, 54, 62, 71, 69],
      [43, 50, 59, 66, 64], [45, 52, 62, 64, 57],
      [50, 57, 64, 66, 69], [42, 49, 57, 64, 66],
      [43, 50, 59, 71, 74], [45, 52, 61, 69, 64],
    ];
    let nextBar = .12;
    let bar = 0;
    let foot = 0;
    let side = 1;
    let lastRinging = -10;
    function update(dt, walking, sprint) {
      const now = ctx.currentTime;
      if (ctx.state !== "running") return;
      if (now + .1 >= nextBar) {
        const start = Math.max(now, nextBar);
        const notes = bars[bar];
        tone(start, hz(notes[0]), .033, 5.5, .64);
        tone(start, hz(notes[1]) * 1.002, .02, 5.2, .92);
        pluck(start, notes[2], .043);
        pluck(start + 1.2, notes[3], .032);
        if (bar % 2) pluck(start + 1.8, notes[4], .029);
        if (bar === 2 || bar === 6) {
          tone(start + 2, 1730, .007, .33, .04, 2500);
          tone(start + 2.32, 2380, .006, .21, .03, 1840);
        }
        nextBar = start + 3.6;
        bar = (bar + 1) % bars.length;
      }
      if (!walking) {
        foot = 0;
      } else if ((foot -= dt) <= 0) {
        side = -side;
        const weight = sprint ? 1.3 : 1;
        const pitch = 151 + side * 12 + Math.random() * 10;
        tone(now, pitch, .051 * weight, .18, .008, 69, master);
        tone(now + .045, pitch * 2.1, .016 * weight, .08, .004, 220, master);
        hiss(now, 660, .062 * weight, .12);
        hiss(now + .054, 2240, .026 * weight, .1);
        foot = sprint ? .24 : .36;
      }
    }

    function phrase(notes) {
      const t = ctx.currentTime;
      line(t, notes, .36, .095);
      nextBar = t + 3.1;
    }

    function bells(notes, beats, stamps) {
      const t = ctx.currentTime;
      if (t - lastRinging < 3) return bell(t, 74, .035, 1.8);
      lastRinging = t;
      const last = t + beats[0] + beats[1];
      bell(t, 50, .16, 6);
      bell(t + beats[0], 57, .13, 5.5);
      bell(last, 62, .15, 5);
      line(last + .6, notes, .36, .13);
      line(last + 2.86, stamps, .16, .073);
      const home = last + 3.2 + stamps.length * .16;
      // The returning ferry answers the last note with a low wooden whistle.
      for (const n of [50, 57, 62]) tone(home, hz(n) * .986, .071, 3.8, .7, hz(n) * 1.028);
      bell(home + 1.6, 74, .056, 4.5);
      nextBar = home + 3;
      bar = 0;
    }

    return {
      resume() { if (ctx.state !== "running") ctx.resume().catch(() => {}); },
      close() { ctx.close().catch(() => {}); },
      update, phrase, bells,
      ticket() {
        const t = ctx.currentTime;
        hiss(t, 3300, .057, .3, .08);
        line(t + .1, [62, 69, 71, 74], .17, .08);
      },
      stamp(n) {
        const t = ctx.currentTime;
        tone(t, 191, .084, .13, .003, 82);
        hiss(t, 873, .1, .1);
        line(t + .09, [n - 12, n], .1, .093);
      },
      hammer(i) {
        const t = ctx.currentTime;
        const n = [50, 57, 62][i];
        tone(t, 178, .093, .16, .004, 65);
        hiss(t, 4200, .16, .09);
        bell(t, n + 12, .11, 1.85);
      },
      ink() {
        const t = ctx.currentTime;
        for (const d of [0, .12, .32]) hiss(t + d, 4300, .042, .18, .056);
        pluck(t + .47, 81, .06);
      },
      dew() {
        const t = ctx.currentTime;
        for (const d of [0, .17, .25, .51]) tone(t + d, 504 + d * 720, .051, .21, .008, 1300);
        hiss(t, 2600, .041, .79, .16);
      },
      bloom() {
        const t = ctx.currentTime;
        hiss(t, 1500, .037, 1.8, .53);
        line(t, [66, 69, 74, 81, 86], .14, .061);
        tone(t + .3, hz(74), .051, 2.8, .44);
      },
    };
  }

  host.Festival = Object.freeze({ create });
})(window);
