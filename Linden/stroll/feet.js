// Walking uses the audited graph. Two decks at the same x,y have different ids.
(() => {
  "use strict";

  function readScript(src) {
    return new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = src;
      script.onload = () => {
        script.remove();
        if (script.footpack) resolve(script.footpack);
        else reject(new Error("Missing walking data in " + src));
      };
      script.onerror = () => {
        script.remove();
        reject(new Error("Cannot load " + src));
      };
      document.head.appendChild(script);
    });
  }

  async function load(seed, directory = "trails/") {
    seed = Number(seed);
    if (!Number.isSafeInteger(seed) || seed < 0) throw new RangeError("Invalid city number");
    const encoded = await readScript(directory + "feet-" + seed + ".js");
    const binary = atob(encoded);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < bytes.length; i++) bytes[i] = binary.charCodeAt(i);
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
    const raw = await new Response(stream).arrayBuffer();
    const n = new DataView(raw).getUint32(0, true);
    const data = new Uint16Array(raw, 4, n * 5);
    const marks = JSON.parse(new TextDecoder().decode(new Uint8Array(raw, 4 + n * 10)));
    if (marks.graph.seed !== seed || marks.graph.stances !== n) throw new Error("Wrong walking data");

    const p = new Uint16Array(3 * n);
    const links = new Int32Array(4 * n).fill(-1);
    for (let i = 0, x = 0, y = 0, z = 0; i < n; i++) {
      p[3 * i] = x = (x + data[i]) & 65535;
      p[3 * i + 1] = y = (y + data[n + i]) & 65535;
      p[3 * i + 2] = z = (z + data[2 * n + i]) & 65535;
      const east = data[3 * n + i], north = data[4 * n + i];
      if (east) {
        links[4 * i + 1] = i + east;
        links[4 * (i + east)] = i;
      }
      if (north) {
        links[4 * i + 3] = i + north;
        links[4 * (i + north) + 2] = i;
      }
    }
    return new Walker(marks, p, links);
  }

  class Walker {
    constructor(marks, p, links) {
      this.marks = marks;
      this.p = p;
      this.links = links;
      this.position = [0, 0, 0];
      this.goal = -1;
      const entry = marks.places.find(m => m.main && m.district === marks.graph.nodes[0]);
      this.reset(entry.idx);
    }

    valid(id) {
      return Number.isInteger(id) && id >= 0 && id < this.p.length / 3;
    }

    point(id) {
      if (!this.valid(id)) throw new RangeError("Invalid stance " + id);
      const i = id * 3;
      return [this.p[i] + 0.5, this.p[i + 1] + 0.5, this.p[i + 2] + 1];
    }

    reset(id) {
      const point = this.point(id);
      this.index = id;
      for (let i = 0; i < 3; i++) this.position[i] = point[i];
    }

    // A substep crosses at most one boundary on each axis. If the first is
    // solid, keep the tangential displacement for sliding along the wall.
    axis(axis, delta) {
      const x = this.position[axis] + delta;
      const low = this.p[3 * this.index + axis];
      if (x < low || x >= low + 1) {
        const dir = axis * 2 + (x < low ? 0 : 1);
        const next = this.links[4 * this.index + dir];
        if (next < 0) {
          this.position[axis] = x < low ? low + 1e-7 : low + 1 - 1e-7;
          return;
        }
        this.index = next;
      }
      this.position[axis] = x;
    }

    move(dx, dy, dt) {
      if (!Number.isFinite(dx) || !Number.isFinite(dy) || !Number.isFinite(dt) || dt < 0) return;
      const count = Math.max(1, Math.ceil(Math.max(Math.abs(dx), Math.abs(dy)) * 4));
      dx /= count;
      dy /= count;
      const blend = -Math.expm1(-dt * 22 / count);
      const pos = this.position;
      for (let i = 0; i < count; i++) {
        // Visit corners in travel order. A diagonal requires two valid links.
        const col = this.index * 3;
        const tx = dx ? (this.p[col] + (dx > 0 ? 1 : 0) - pos[0]) / dx : Infinity;
        const ty = dy ? (this.p[col + 1] + (dy > 0 ? 1 : 0) - pos[1]) / dy : Infinity;
        if (tx <= ty) {
          this.axis(0, dx);
          this.axis(1, dy);
        } else {
          this.axis(1, dy);
          this.axis(0, dx);
        }
        // Filter steps in time, even when idle. Bound lag to one legal step
        // so the eye remains inside the tested headroom on steep descents.
        const floor = this.p[3 * this.index + 2] + 1;
        const z = pos[2] + (floor - pos[2]) * blend;
        pos[2] = Math.min(floor + 2, Math.max(floor - 2, z));
      }
    }

    // Flood from the destination on this undirected graph. A moving player
    // can query the same target indefinitely for a single traversal cost.
    distance(toId) {
      if (!this.valid(toId)) return -1;
      if (this.goal !== toId) {
        const n = this.p.length / 3;
        const d = this.depth ??= new Int32Array(n);
        // Reuse the queue as a cache of chosen directions after the flood.
        const q = this.guide ??= new Int32Array(n);
        const links = this.links;
        d.fill(-1);
        q[0] = toId;
        d[toId] = 0;
        for (let head = 0, tail = 1; head < tail; head++) {
          const id = q[head];
          for (let k = 4 * id; k < 4 * id + 4; k++) {
            const next = links[k];
            if (next >= 0 && d[next] < 0) {
              d[next] = d[id] + 1;
              q[tail++] = next;
            }
          }
        }
        this.guide.fill(-1);
        this.goal = toId;
      }
      return this.depth[this.index];
    }

    path(toId) {
      const length = this.distance(toId);
      if (length < 0) return [];
      const ids = new Array(length + 1);
      ids[0] = this.index;
      for (let i = 0; i < length; i++) {
        const id = ids[i];
        // Keep the same lights as the player walks. Where several shortest
        // routes meet, prefer open ground, then a straight continuation.
        if (this.guide[id] < 0) {
          let best = -1;
          for (let k = 4 * id; k < 4 * id + 4; k++) {
            const next = this.links[k];
            if (next < 0 || this.depth[next] !== length - i - 1) continue;
            const j = 4 * next;
            const open = this.links[j] >= 0 && this.links[j + 1] >= 0 &&
                         this.links[j + 2] >= 0 && this.links[j + 3] >= 0;
            const straight = i > 0 && this.links[k ^ 1] === ids[i - 1];
            const score = (open ? 2 : 0) + (straight ? 1 : 0);
            if (score > best) {
              this.guide[id] = next;
              best = score;
            }
          }
        }
        ids[i + 1] = this.guide[id];
      }
      return ids;
    }
  }

  window.Footpaths = { load };
})();
