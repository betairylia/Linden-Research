//! CPU ray tracer adapted from Cantilune. Input is either a dense volume or
//! a sparse LND2 district, with one or more artist palettes.
//! Output is RGB8 in row-major order. No external Rust dependencies.
mod light;
mod rigid;
use light::Studio;
use std::{
    env, fs,
    ops::{Add, Mul, Sub},
    thread,
};
type V = Vec3;
#[derive(Clone, Copy, Default, PartialEq)]
struct Vec3(f32, f32, f32);
impl Add for V {
    type Output = V;
    fn add(self, b: V) -> V {
        Vec3(self.0 + b.0, self.1 + b.1, self.2 + b.2)
    }
}
impl Sub for V {
    type Output = V;
    fn sub(self, b: V) -> V {
        Vec3(self.0 - b.0, self.1 - b.1, self.2 - b.2)
    }
}
impl Mul<f32> for V {
    type Output = V;
    fn mul(self, b: f32) -> V {
        Vec3(self.0 * b, self.1 * b, self.2 * b)
    }
}
impl Mul<V> for V {
    type Output = V;
    fn mul(self, b: V) -> V {
        Vec3(self.0 * b.0, self.1 * b.1, self.2 * b.2)
    }
}
impl Vec3 {
    fn dot(self, b: V) -> f32 {
        self.0 * b.0 + self.1 * b.1 + self.2 * b.2
    }
    fn unit(self) -> V {
        self * (1. / self.dot(self).sqrt())
    }
    fn cross(self, b: V) -> V {
        Vec3(
            self.1 * b.2 - self.2 * b.1,
            self.2 * b.0 - self.0 * b.2,
            self.0 * b.1 - self.1 * b.0,
        )
    }
    fn rgb(self) -> [u8; 3] {
        fn encode(v: f32) -> u8 {
            let v = if v > 0.8 {
                1. - 0.2 * (-5. * (v - 0.8)).exp()
            } else {
                v
            };
            (v.sqrt() * 255.99) as u8
        }
        [encode(self.0), encode(self.1), encode(self.2)]
    }
}
struct Noise(u32);
impl Noise {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        (self.0 >> 8) as f32 / 16777216.
    }
    fn sphere(&mut self) -> V {
        loop {
            let p = Vec3(
                self.next() * 2. - 1.,
                self.next() * 2. - 1.,
                self.next() * 2. - 1.,
            );
            let d = p.dot(p);
            if d < 1. && d > 0.0001 {
                return p * (1. / d.sqrt());
            }
        }
    }
}

struct Scene {
    data: Vec<u8>,
    packed: Vec<u16>,
    color: Vec<V>,
    center: V,
    span: f32,
    size: usize,
    clay: bool,
    portrait: bool,
    identify: bool,
    studio: Option<Studio>,
    actors: Vec<rigid::Actor>,
    time: f32,
    bricks: Vec<u32>,
    distance: f32,
}
fn number(b: &[u8], p: usize) -> usize {
    u32::from_le_bytes(b[p..p + 4].try_into().unwrap()) as usize
}
fn short(b: &[u8], p: usize) -> u16 {
    u16::from_le_bytes([b[p], b[p + 1]])
}

impl Scene {
    fn district(b: &[u8], right: V, up: V, dir: V, ratio: f32, clay: bool) -> Self {
        let size = number(b, 4);
        let banks = number(b, 8);
        let count = number(b, 12);
        assert!((32..=4096).contains(&size) && size % 32 == 0);
        assert!((1..=256).contains(&banks));
        let start = 16 + banks * 1024;
        assert_eq!(b.len(), start + count * 1028);
        let mut color = Vec::with_capacity(banks * 256);
        for entry in b[16..start].chunks_exact(4) {
            let v = Vec3(entry[0] as f32, entry[1] as f32, entry[2] as f32) * (1. / 255.);
            color.push(v * v);
        }
        let m = size / 8;
        let mut bricks = vec![0; m.pow(3)];
        let mut packed = Vec::with_capacity(count * 512);
        let mut lo = [1e8f32; 3];
        let mut hi = [-1e8f32; 3];
        for (j, record) in b[start..].chunks_exact(1028).enumerate() {
            let key = number(record, 0);
            assert_eq!(bricks[key], 0);
            bricks[key] = (j + 1) as u32;
            let o = Vec3(
                (key / m / m * 8) as f32 + 4.,
                (key / m % m * 8) as f32 + 4.,
                (key % m * 8) as f32 + 4.,
            );
            for (k, axis) in [right, up, dir].iter().enumerate() {
                let h = (axis.0.abs() + axis.1.abs() + axis.2.abs()) * 4.;
                lo[k] = lo[k].min(o.dot(*axis) - h);
                hi[k] = hi[k].max(o.dot(*axis) + h);
            }
            packed.extend(record[4..].chunks_exact(2).map(|x| short(x, 0)));
        }
        if count == 0 {
            lo = [0.; 3];
            hi = [size as f32; 3];
        }
        let span = ((hi[0] - lo[0]) / ratio).max(hi[1] - lo[1]) * 1.084 + 2.;
        let center = (right * (lo[0] + hi[0]) + up * (lo[1] + hi[1]) + dir * (lo[2] + hi[2])) * 0.5;
        Self {
            data: Vec::new(),
            packed,
            color,
            center,
            span,
            size,
            clay,
            portrait: false,
            identify: false,
            studio: None,
            actors: Vec::new(),
            time: 0.,
            bricks,
            distance: (size as f32 * 1.56).max(610.),
        }
    }

    fn load(file: &str, right: V, up: V, dir: V, ratio: f32, clay: bool) -> Scene {
        let mut b = fs::read(file).unwrap();
        if b.starts_with(b"LND2") {
            return Self::district(&b, right, up, dir, ratio, clay);
        }
        let size = number(&b, 0);
        assert_eq!(b.len(), 4 + 1024 + size.pow(3));
        let data = b.split_off(4 + 1024);
        let mut color = vec![V::default(); 256];
        for (c, raw) in color.iter_mut().zip(b[4..].chunks_exact(4)) {
            let v = Vec3(raw[0] as f32, raw[1] as f32, raw[2] as f32) * (1. / 255.);
            *c = v * v;
        }
        let mut lo = [1e8f32; 3];
        let mut hi = [-1e8f32; 3];
        for (i, row) in data.chunks_exact(size).enumerate() {
            let Some(low) = row.iter().position(|&k| k != 0) else {
                continue;
            };
            let high = row.iter().rposition(|&k| k != 0).unwrap();
            for z in [low, high] {
                let v = Vec3(
                    (i / size) as f32 + 0.5,
                    (i % size) as f32 + 0.5,
                    z as f32 + 0.5,
                );
                for (k, axis) in [right, up, dir].iter().enumerate() {
                    lo[k] = lo[k].min(v.dot(*axis));
                    hi[k] = hi[k].max(v.dot(*axis));
                }
            }
        }
        let span = ((hi[0] - lo[0]) / ratio).max(hi[1] - lo[1]) * 1.105 + 2.;
        let center = (right * (lo[0] + hi[0]) + up * (lo[1] + hi[1]) + dir * (lo[2] + hi[2])) * 0.5;
        Scene {
            data,
            packed: Vec::new(),
            distance: 610.,
            color,
            center,
            span,
            size,
            clay,
            portrait: false,
            identify: false,
            studio: None,
            actors: Vec::new(),
            time: 0.,
            bricks: Vec::new(),
        }
    }

    // For long camera moves, visit empty 8^3 bricks in one step. A partly
    // occupied brick always falls back to the original per-voxel traversal.
    fn index(&mut self) {
        if self.data.is_empty() {
            return;
        }
        let m = self.size / 8;
        assert_eq!(self.size, m * 8);
        self.bricks.resize(m.pow(3), 0);
        for (i, row) in self.data.chunks_exact(8).enumerate() {
            if row.iter().any(|x| *x != 0) {
                let j = i / m;
                self.bricks[(j / self.size / 8 * m + j % self.size / 8) * m + i % m] = 1;
            }
        }
    }

    // A frame replaces a sparse set of voxels in a static volume. Restore
    // its previous values before applying the next pose. Bricks visited by
    // an actor stay enabled, so ray traversal cannot miss a thin moving part.
    fn pose(&mut self, bytes: &[u8], undo: &mut Vec<(usize, u16)>) {
        if self.data.is_empty() {
            for (i, old) in undo.drain(..).rev() {
                self.packed[i] = old;
            }
            let m = self.size / 8;
            for e in bytes.chunks_exact(8) {
                let (x, y, z) = (
                    short(e, 0) as usize,
                    short(e, 2) as usize,
                    short(e, 4) as usize,
                );
                assert!(x < self.size && y < self.size && z < self.size);
                let k = ((x / 8) * m + y / 8) * m + z / 8;
                if self.bricks[k] == 0 {
                    self.bricks[k] = 1 + (self.packed.len() / 512) as u32;
                    self.packed.resize(self.packed.len() + 512, 0);
                }
                let i =
                    ((self.bricks[k] - 1) as usize) * 512 + (x & 7) * 64 + (y & 7) * 8 + (z & 7);
                undo.push((i, self.packed[i]));
                self.packed[i] = short(e, 6);
            }
            return;
        }
        for (i, old) in undo.drain(..).rev() {
            self.data[i] = old as u8;
        }
        let m = self.size / 8;
        for entry in bytes.chunks_exact(5) {
            let i = number(entry, 0);
            undo.push((i, self.data[i] as u16));
            self.data[i] = entry[4];
            if !self.bricks.is_empty() {
                let x = i / self.size / self.size;
                let y = i / self.size % self.size;
                let z = i % self.size;
                self.bricks[((x / 8) * m + y / 8) * m + z / 8] = 1;
            }
        }
    }

    fn trace(&self, o: V, d: V, limit: f32) -> Option<(u16, f32, V)> {
        self.hit(o, d, limit, 255)
    }
    fn local_hit(&self, o: V, d: V, limit: f32, last: u8) -> Option<(u16, f32, V)> {
        // A signed -0 at yaw zero must not step sideways through the first
        // voxel. A finite far distance also avoids 0 * infinity at boundaries.
        let rec = |x: f32| if x.abs() < 1e-12 { 1e25 } else { x.recip() };
        let inv = Vec3(rec(d.0), rec(d.1), rec(d.2));
        let a = o * inv * (-1.);
        let edge = self.size as f32;
        let b = (Vec3(edge, edge, edge) - o) * inv;
        let t0 = a.0.min(b.0).max(a.1.min(b.1)).max(a.2.min(b.2)).max(0.);
        let t1 = a.0.max(b.0).min(a.1.max(b.1)).min(a.2.max(b.2)).min(limit);
        if t1 <= t0 {
            return None;
        }
        let p = o + d * (t0 + 0.00025);
        let (mut x, mut y, mut z) = (p.0.floor() as i32, p.1.floor() as i32, p.2.floor() as i32);
        // The entry point is inside the slab by construction. Long rays
        // can round an exact high boundary to size instead of size - 1.
        if t0 > 0. {
            let last = self.size as i32 - 1;
            x = x.clamp(0, last);
            y = y.clamp(0, last);
            z = z.clamp(0, last);
        }
        let (sx, sy, sz) = (
            if d.0 < 0. { -1 } else { 1 },
            if d.1 < 0. { -1 } else { 1 },
            if d.2 < 0. { -1 } else { 1 },
        );
        let mut tx = ((x + sx.max(0)) as f32 - o.0) * inv.0;
        let mut ty = ((y + sy.max(0)) as f32 - o.1) * inv.1;
        let mut tz = ((z + sz.max(0)) as f32 - o.2) * inv.2;
        let mut t = t0;
        let mut side = 2;
        let len = self.size as i32;
        let m = len / 8;
        while t <= t1 && (x as u32).max(y as u32).max(z as u32) < len as u32 {
            let brick = if self.bricks.is_empty() {
                1
            } else {
                self.bricks[(((x >> 3) * m + (y >> 3)) * m + (z >> 3)) as usize]
            };
            if brick == 0 {
                let end = |p: i32, s: i32| (p & !7) + if s > 0 { 8 } else { 0 };
                let (ix, iy, iz) = (end(x, sx), end(y, sy), end(z, sz));
                let ux = (ix as f32 - o.0) * inv.0;
                let uy = (iy as f32 - o.1) * inv.1;
                let uz = (iz as f32 - o.2) * inv.2;
                t = ux.min(uy).min(uz);
                if t > t1 {
                    return None;
                }
                let q = o + d * (t + 0.00018);
                let (mut i, mut j, mut k) =
                    (q.0.floor() as i32, q.1.floor() as i32, q.2.floor() as i32);
                // Force the winning face so even a grazing ray advances.
                if ux < uy && ux < uz {
                    i = ix + sx.min(0);
                    side = 0
                } else if uy < uz {
                    j = iy + sy.min(0);
                    side = 1
                } else {
                    k = iz + sz.min(0);
                    side = 2
                }
                // An adjacent face within a rounding error cannot take us
                // back through the boundary of the previous brick.
                let advance = |x: i32, i: i32, s: i32| if s > 0 { i.max(x) } else { i.min(x) };
                (x, y, z) = (advance(x, i, sx), advance(y, j, sy), advance(z, k, sz));
                tx = ((x + sx.max(0)) as f32 - o.0) * inv.0;
                ty = ((y + sy.max(0)) as f32 - o.1) * inv.1;
                tz = ((z + sz.max(0)) as f32 - o.2) * inv.2;
                continue;
            }
            let c = if self.data.is_empty() {
                let b = (brick as usize - 1) * 512;
                self.packed[b + (((x & 7) * 64 + (y & 7) * 8 + (z & 7)) as usize)]
            } else {
                self.data[((x * len + y) * len + z) as usize] as u16
            };
            if c != 0 && c as u8 <= last {
                let normal = match side {
                    0 => Vec3(-sx as f32, 0., 0.),
                    1 => Vec3(0., -sy as f32, 0.),
                    _ => Vec3(0., 0., -sz as f32),
                };
                return Some((c, t, normal));
            }
            if tx < ty && tx < tz {
                t = tx;
                tx += inv.0.abs();
                x += sx;
                side = 0;
            } else if ty < tz {
                t = ty;
                ty += inv.1.abs();
                y += sy;
                side = 1;
            } else {
                t = tz;
                tz += inv.2.abs();
                z += sz;
                side = 2;
            }
        }
        None
    }

    fn shade(&self, origin: V, dir: V, noise: &mut Noise, bg: V, flare: &mut f32) -> V {
        let Some((paint, t, n, owner)) = self.closest(origin, dir, 2. * self.distance, 255) else {
            return bg;
        };
        let id = paint as u8;
        // A long ray accumulates a few ulps per grid crossing. Start the
        // secondary ray on the actual (integral) voxel plane to avoid acne.
        let hit = origin + dir * t;
        let (mut face, local) = owner.map_or((hit, n), |item| item.convert(hit, n));
        if local.0 != 0. {
            face.0 = face.0.round();
        }
        if local.1 != 0. {
            face.1 = face.1.round();
        }
        if local.2 != 0. {
            face.2 = face.2.round();
        }
        let p = owner.map_or(face, |item| item.point(face)) + n * 0.002;
        if let Some(studio) = &self.studio {
            if (128..=132).contains(&id) {
                *flare += light::watt(id);
            }
            return studio.shade(self, paint, p, n, dir, t, noise, owner);
        }
        let color = if self.clay {
            Vec3(0.765, 0.715, 0.64)
        } else {
            self.color[paint as usize]
        };
        let sun = (Vec3(-0.62, -0.55, 0.93) + noise.sphere() * 0.145).unit();
        let r = (n + noise.sphere()).unit();
        let sky = Vec3(0.47, 0.56, 0.71) * (0.88 + 0.22 * n.2);
        let ambient = if let Some((other, dist, _)) = self.trace(p, r, 74.) {
            let contact = 1. / (1. + dist * 0.061);
            let bounce = if self.clay {
                Vec3(0.068, 0.052, 0.04)
            } else if (128..=132).contains(&(other as u8)) {
                self.color[other as usize] * 1.75
            } else {
                self.color[other as usize] * 0.19
            };
            sky * (1. - contact * 0.95) + bounce * contact
        } else {
            sky
        };
        let facing = n.dot(sun).max(0.);
        let lit = if facing > 0. && self.trace(p, sun, self.distance.max(750.)).is_none() {
            facing
        } else {
            0.
        };
        let light = ambient + Vec3(1.24, 1.02, 0.74) * lit;
        let mut c = color * light;
        if !self.clay && (128..=132).contains(&id) {
            c = c + color * 1.40;
        }
        if !self.clay && (103..=107).contains(&id) {
            let glint = n.dot((sun - dir).unit()).max(0.).powi(8);
            c = c + Vec3(0.68, 0.47, 0.18) * (glint * lit + 0.085);
        }
        if self.portrait {
            // The bank and ripples are real voxels. Only the reflection normal
            // undulates; sample the actual building facing the water.
            if (190..=199).contains(&id) && n.2 > 0. {
                let wave = (0.19 * p.0 - 0.61 * p.1 + 1.77 * self.time).sin() * 0.037
                    + (0.061 * p.0 + 1.71 * p.1 - 2.75 * self.time).sin() * 0.016;
                let water = (Vec3(0.013 * (p.0 * 0.29 + p.1 * 0.4 + self.time).sin(), wave, 1.)
                    + noise.sphere() * 0.018)
                    .unit();
                let reflected = dir - water * (2. * dir.dot(water));
                let reflection = if let Some((other, distance, surface)) =
                    self.trace(p, reflected, 690.)
                {
                    let light = surface.dot(sun).max(0.);
                    let illum = if (128..=132).contains(&(other as u8)) {
                        2.22
                    } else {
                        0.34 + light * 0.72
                    };
                    let fog = (distance * 0.0008).min(0.41);
                    self.color[other as usize] * (illum * (1. - fog)) + Vec3(0.37, 0.57, 0.64) * fog
                } else {
                    Vec3(0.42, 0.63, 0.82)
                };
                let amount = 0.066 + 0.56 * (1. - dir.dot(water).abs()).powi(4);
                c = c * (1. - amount) + reflection * amount;
            } else {
                let rim = (-0.6 * n.0 + 0.39 * n.1 + 0.45 * n.2).max(0.);
                c = c + color * (0.074 + rim * 0.145) * Vec3(0.73, 0.92, 1.18);
                if (160..=179).contains(&id) || (1..=9).contains(&id) {
                    // Additional sky fill on the downward faces of leaf blades.
                    let sky_fill = (-n.2).max(0.) * 0.15 + lit * 0.045;
                    c = c + color * sky_fill;
                }
            }
        }
        let haze = if self.span < 0. {
            (1. - (-0.00067 * (t - 8.).max(0.)).exp()).min(0.68)
        } else {
            ((t - (self.distance - 55.)) * 0.00026).clamp(0., 0.095)
        };
        c * (1. - haze) + Vec3(0.46, 0.57, 0.67) * haze
    }
}

fn axes(yaw: f32, pitch: f32) -> (V, V, V) {
    let (yaw, pitch) = (yaw.to_radians(), pitch.to_radians());
    let dir = Vec3(
        -yaw.sin() * pitch.cos(),
        yaw.cos() * pitch.cos(),
        -pitch.sin(),
    );
    let right = Vec3(yaw.cos(), yaw.sin(), 0.);
    let up = right.cross(dir);
    (right, up, dir)
}
fn main() {
    let a: Vec<_> = env::args().collect();
    let width: usize = a[3].parse().unwrap();
    let height: usize = a[4].parse().unwrap();
    let lens = axes(a[5].parse().unwrap(), a[6].parse().unwrap());
    let (right, up, dir) = lens;
    let samples: usize = a[7].parse().unwrap();
    let clay = a.get(8).is_some_and(|s| s == "clay");
    let materials = a.get(8).is_some_and(|s| s == "materials");
    let mut camera = Scene::load(&a[1], right, up, dir, width as f32 / height as f32, clay);
    camera.portrait = a.get(8).is_some_and(|s| s == "portrait");
    camera.identify = a.get(8).is_some_and(|s| s == "identity");
    if let Some(mood) = a.get(8) {
        if matches!(mood.as_str(), "sun" | "dusk" | "blue" | "night") {
            camera.studio = Some(Studio::new(&camera, mood));
        }
    }
    if a.get(9).is_some_and(|s| s == "--track") {
        use std::io::{BufReader, Read, Write};
        let mut file = fs::File::create(&a[2]).unwrap();
        let frames = fs::read_to_string(&a[10]).unwrap();
        if let Some(marker) = a.iter().position(|s| s == "--actors") {
            for path in &a[marker + 1..] {
                let actor = rigid::Actor::load(path, &camera, &a[8]);
                camera.actors.push(actor);
            }
        }
        let mut motion = a
            .get(11)
            .filter(|name| name.as_str() != "--actors")
            .map(|name| BufReader::new(fs::File::open(name).unwrap()));
        let mut backup = Vec::new();
        let mut packet = Vec::new();
        if env::var("LINDEN_REFERENCE").is_err() {
            camera.index();
        }
        for row in frames.lines() {
            if let Some(stream) = motion.as_mut() {
                let mut head = [0u8; 4];
                stream.read_exact(&mut head).unwrap();
                let count = number(&head, 0);
                assert!(count <= camera.size.pow(3));
                let stride = if camera.data.is_empty() { 8 } else { 5 };
                packet.resize(count * stride, 0);
                stream.read_exact(&mut packet).unwrap();
                camera.pose(&packet, &mut backup);
            }
            let q: Vec<f32> = row.split_whitespace().map(|s| s.parse().unwrap()).collect();
            assert!(
                (camera.actors.is_empty() && q.len() == 6)
                    || q.len() == 7 + 12 * camera.actors.len()
            );
            for (i, actor) in camera.actors.iter_mut().enumerate() {
                actor.place(&q[7 + i * 12..]);
            }
            camera.time = *q.get(6).unwrap_or(&0.);
            camera.center = Vec3(q[2], q[3], q[4]);
            camera.span = q[5];
            let bytes = draw(&camera, width, height, axes(q[0], q[1]), samples, materials);
            file.write_all(&bytes).unwrap();
        }
        if let Some(mut rest) = motion {
            assert_eq!(rest.read(&mut [0u8; 1]).unwrap(), 0);
        }
        return;
    }
    // Ablations can share a fixed world-space frame. Cropping each image
    // separately would make a translation look like a change in scale.
    if a.len() >= 13 {
        let values: Vec<f32> = a[9..13].iter().map(|s| s.parse().unwrap()).collect();
        camera.center = Vec3(values[0], values[1], values[2]);
        camera.span = values[3];
    }
    fs::write(
        &a[2],
        draw(&camera, width, height, lens, samples, materials),
    )
    .unwrap();
}
fn draw(
    scene: &Scene,
    width: usize,
    height: usize,
    lens: (V, V, V),
    samples: usize,
    materials: bool,
) -> Vec<u8> {
    let (right, up, dir) = lens;
    let clay = scene.clay;
    // A positive span denotes an orthographic height in voxels. A negative
    // one gives the vertical field of view in degrees from the camera itself.
    let pinhole = scene.span < 0.;
    let extent = if pinhole {
        2. * (-scene.span.to_radians() * 0.5).tan()
    } else {
        scene.span
    };
    let scale = extent / height as f32;
    let ray = |u: f32, v: f32| {
        if pinhole {
            (scene.center, (dir + right * u + up * v).unit())
        } else {
            (
                scene.center - dir * scene.distance + right * u + up * v,
                dir,
            )
        }
    };
    let mut bytes = vec![0u8; width * height * 3];
    let mut mask = vec![0u8; width * height];
    let workers = env::var("LINDEN_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(12)
        .clamp(1, 32);
    let band = height.div_ceil(workers * 4);
    thread::scope(|s| {
        for (i, (rows, light)) in bytes
            .chunks_mut(band * width * 3)
            .zip(mask.chunks_mut(band * width))
            .enumerate()
        {
            s.spawn(move || {
                for (j, pixel) in rows.chunks_exact_mut(3).enumerate() {
                    let (x, y) = (j % width, i * band + j / width);
                    if materials || scene.identify {
                        // Two observations on precisely the same ray, before
                        // and after climbing plants have grown. No shading.
                        let u = (x as f32 + 0.5 - width as f32 * 0.5) * scale;
                        let v = (height as f32 * 0.5 - y as f32 - 0.5) * scale;
                        let (origin, d) = ray(u, v);
                        let hit = scene.trace(origin, d, 2. * scene.distance);
                        let id = hit.map_or(0, |h| h.0 as u8);
                        if scene.identify {
                            pixel.copy_from_slice(&[
                                id,
                                hit.map_or(0, |h| (h.0 >> 8) as u8),
                                hit.map_or(0, |h| h.1.round() as u8),
                            ]);
                            continue;
                        }
                        let behind = if id >= 235 {
                            scene
                                .hit(origin, d, 2. * scene.distance, 234)
                                .map_or(0, |h| h.0 as u8)
                        } else {
                            id
                        };
                        pixel.copy_from_slice(&[id, behind, 0]);
                        continue;
                    }
                    let mut noise = Noise(((y * width + x + 1) as u32).wrapping_mul(2654435761));
                    let fade = y as f32 / height as f32;
                    let bg = if clay {
                        Vec3(0.24, 0.325, 0.37) * (1. - fade) + Vec3(0.537, 0.551, 0.55) * fade
                    } else {
                        Vec3(0.644, 0.795, 0.872) * (1. - fade) + Vec3(0.996, 0.928, 0.797) * fade
                    };
                    let jx = noise.next();
                    let jy = noise.next();
                    let mut sum = V::default();
                    let mut power = 0.;
                    for sample in 0..samples {
                        let u = (x as f32 + (jx + 0.7548777 * sample as f32).fract()
                            - width as f32 * 0.5)
                            * scale;
                        let v = (height as f32 * 0.5
                            - y as f32
                            - (jy + 0.5698403 * sample as f32).fract())
                            * scale;
                        let (o, d) = ray(u, v);
                        let sky = scene
                            .studio
                            .as_ref()
                            .map_or(bg, |light| light.background(fade, d, pinhole));
                        sum = sum + scene.shade(o, d, &mut noise, sky, &mut power);
                    }
                    light[j] = (power * 255. / samples as f32).round() as u8;
                    pixel.copy_from_slice(&(sum * (1. / samples as f32)).rgb());
                }
            });
        }
    });
    if let Some(s) = &scene.studio {
        if s.amber > 0. && std::env::var("LINDEN_CRISP").is_err() {
            light::bloom(&mut bytes, &mask, width, height, 0.18 + s.night * 0.82);
        }
    }
    bytes
}
