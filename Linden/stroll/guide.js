// Walk the audited route one stance at a time. The camera can look around a
// bend before the walker reaches it, but the feet never take a shortcut.
window.LanternGuide = (() => {
  "use strict";
  const clamp = (x, low, high) => Math.max(low, Math.min(high, x));
  const turn = a => Math.atan2(Math.sin(a), Math.cos(a));

  function ease(value, delta, rate, dt) {
    const change = delta * -Math.expm1(-9 * dt);
    return value + clamp(change, -rate * dt, rate * dt);
  }

  // Aim at the working face of each fixture, above the base of its socket.
  function counterPitch(mark) {
    if (!mark?.socket) return -.18;
    const height = { Anvil: 9, Water: 7, Desk: 11, Bench: 7, Showcase: 12, Garden: 13 };
    const [x, y] = mark.socket;
    const distance = Math.hypot(x - mark.stand[0], y - mark.stand[1]);
    return Math.atan2((height[mark.item] ?? 15) - 15.25, distance);
  }

  function create(feet) {
    let route = [], next = 0, goal = -1;
    let yaw, pitch = -.2, counterYaw, arrivalPitch, preview = 20;
    const active = () => route.length > 0;

    function stop() {
      route = [];
      goal = -1;
    }

    // The host can supply a manual camera pose whenever the player resumes.
    function start(toId, initialYaw, initialPitch) {
      stop();
      const ids = feet.path(toId);
      if (!ids.length) return false;
      route = ids.map(id => feet.point(id));
      goal = toId;
      next = 0; // Rejoin the centre of the current cell after manual motion.
      preview = 20;
      const target = feet.marks.places.find(p => p.idx === goal);
      counterYaw = target?.look ? Math.atan2(target.look[0], target.look[1]) : null;
      arrivalPitch = counterPitch(target);
      if (Number.isFinite(initialYaw)) yaw = initialYaw;
      if (Number.isFinite(initialPitch)) pitch = initialPitch;
      if (yaw === undefined) yaw = bearing(0, 22).yaw;
      return true;
    }

    // Average a stretch of the path to ignore alternating X/Y steps. Interpolate
    // the ends as the walker moves so a single stair cannot kick the camera.
    function pointAt(s) {
      const t = clamp(s, 0, route.length - 1);
      const i = Math.floor(t), a = route[i], b = route[i + 1] || a;
      return a.map((v, k) => v + (b[k] - v) * (t - i));
    }

    function sample(s) {
      const prev = pointAt(s - 4), current = pointAt(s), next = pointAt(s + 4);
      return current.map((v, k) => (prev[k] + 2 * v + next[k]) * .25);
    }

    function bearing(s, span) {
      const a = sample(s - 4), b = sample(s + span);
      const dx = b[0] - a[0], dy = b[1] - a[1];
      const run = Math.hypot(dx, dy);
      if (run < .001) return { yaw: counterYaw ?? yaw ?? 0, pitch: arrivalPitch };
      const slope = Math.atan2(b[2] - a[2], run);
      return { yaw: Math.atan2(dx, dy), pitch: clamp(.83 * slope - .078, -.68, .45) };
    }

    function advance(dt, speed) {
      const [x, y] = feet.position;
      const dst = route[next];
      const part = dst ? Math.hypot(dst[0] - x, dst[1] - y) : 0;
      const remaining = dst ? route.length - next - 1 + part : 0;
      const progress = Math.max(0, route.length - 1 - remaining);
      // Avoid a jump in the line of sight when the player toggles sprint.
      preview = ease(preview, clamp(speed * .25, 16, 34) - preview, 42, dt);
      const view = bearing(progress, preview);
      const onSpot = remaining < 1e-7;
      const aim = onSpot ? counterYaw ?? yaw : view.yaw;
      yaw = ease(yaw, turn(aim - yaw), 2.8, dt);
      pitch = ease(pitch, (onSpot ? arrivalPitch : view.pitch) - pitch, 1.6, dt);

      // When facing backwards, turn in place before walking. Slow at sharp
      // corners and near the counter, without getting stuck just short of it.
      const alignment = clamp(1.55 - Math.abs(turn(aim - yaw)), 0, 1);
      const pace = speed * alignment * clamp(Math.sqrt(remaining / 20), .22, 1);
      let budget = pace * dt;
      let time = dt;
      while (next < route.length) {
        const p = route[next];
        const dx = p[0] - feet.position[0], dy = p[1] - feet.position[1];
        const distance = Math.hypot(dx, dy);
        if (distance > 1e-8) {
          if (budget <= 0) break;
          const amount = Math.min(distance, budget);
          const duration = amount / pace;
          feet.move(dx * (amount / distance), dy * (amount / distance), duration);
          time -= duration;
          budget -= amount;
          if (amount < distance) break;
        }
        next++;
      }
      // Let the same vertical filter settle while turning on steps.
      if (time > 0) feet.move(0, 0, time);
      if (onSpot && next === route.length && feet.index === goal &&
          Math.abs(turn(aim - yaw)) < .002 && Math.abs(pitch - arrivalPitch) < .002) {
        yaw += turn(aim - yaw);
        pitch = arrivalPitch;
        route = [];
      }
    }

    function step(dt, speed = 80) {
      const running = active();
      const [x, y] = feet.position;
      if (running && dt > 0 && Number.isFinite(dt) && Number.isFinite(speed)) {
        const count = Math.ceil(dt * 60);
        for (let i = 0; i < count && active(); i++) {
          advance(dt / count, Math.max(0, speed));
        }
      }
      return {
        active: active(), arrived: running && !active(), yaw: yaw ?? 0, pitch,
        moving: x !== feet.position[0] || y !== feet.position[1]
      };
    }

    return { start, stop, step, get active() { return active(); }, get goal() { return goal; } };
  }
  return { create };
})();
