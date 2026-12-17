//! Small CPU voxel renderer for the single-model .vox files in out/.
//! Output is RGB8 in row-major order. No external Rust dependencies.
use std::{
    env, fs,
    ops::{Add, Mul, Sub},
    thread,
};
type V = Vec3;
#[derive(Clone, Copy, Default)]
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
    color: [V; 256],
    center: V,
    span: f32,
}
fn number(b: &[u8], p: usize) -> usize {
    u32::from_le_bytes(b[p..p + 4].try_into().unwrap()) as usize
}

impl Scene {
    fn load(file: &str, right: V, up: V, dir: V, ratio: f32) -> Scene {
        let b = fs::read(file).unwrap();
        assert_eq!(&b[..4], b"VOX ");
        let mut scene = Scene {
            data: vec![0; 256 * 256 * 256],
            color: [V::default(); 256],
            center: V::default(),
            span: 0.,
        };
        let mut lo = [1e8f32; 3];
        let mut hi = [-1e8f32; 3];
        let mut i = 20;
        while i < b.len() {
            let n = number(&b, i + 4);
            let base = i + 12;
            match &b[i..i + 4] {
                b"XYZI" => {
                    for p in b[base + 4..base + n].chunks_exact(4) {
                        let v = Vec3(p[0] as f32 + 0.5, p[1] as f32 + 0.5, p[2] as f32 + 0.5);
                        scene.data[p[0] as usize + 256 * p[1] as usize + 65536 * p[2] as usize] =
                            p[3];
                        for (k, axis) in [right, up, dir].iter().enumerate() {
                            lo[k] = lo[k].min(v.dot(*axis));
                            hi[k] = hi[k].max(v.dot(*axis));
                        }
                    }
                }
                b"RGBA" => {
                    for k in 1..256 {
                        let c = &b[base + 4 * (k - 1)..];
                        let s = Vec3(c[0] as f32, c[1] as f32, c[2] as f32) * (1. / 255.);
                        scene.color[k] = s * s;
                    }
                }
                _ => (),
            }
            i = base + n;
        }
        scene.span = ((hi[0] - lo[0]) / ratio).max(hi[1] - lo[1]) * 1.10 + 2.;
        scene.center =
            (right * (lo[0] + hi[0]) + up * (lo[1] + hi[1]) + dir * (lo[2] + hi[2])) * 0.5;
        scene
    }

    fn trace(&self, o: V, d: V, limit: f32) -> Option<(u8, f32, V)> {
        let inv = Vec3(d.0.recip(), d.1.recip(), d.2.recip());
        let a = o * inv * (-1.);
        let b = (Vec3(256., 256., 256.) - o) * inv;
        let t0 = a.0.min(b.0).max(a.1.min(b.1)).max(a.2.min(b.2)).max(0.);
        let t1 = a.0.max(b.0).min(a.1.max(b.1)).min(a.2.max(b.2)).min(limit);
        if t1 <= t0 {
            return None;
        }
        let p = o + d * (t0 + 0.0001);
        let (mut x, mut y, mut z) = (p.0.floor() as i32, p.1.floor() as i32, p.2.floor() as i32);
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
        while t <= t1 && (x | y | z) as u32 <= 255 {
            let c = self.data[(x + 256 * y + 65536 * z) as usize];
            if c != 0 {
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

    fn shade(&self, origin: V, dir: V, noise: &mut Noise, bg: V) -> V {
        let Some((id, t, n)) = self.trace(origin, dir, 1000.) else {
            return bg;
        };
        let p = origin + dir * t + n * 0.002;
        let color = self.color[id as usize];
        let sun = (Vec3(-0.52, -0.62, 0.83) + noise.sphere() * 0.115).unit();
        let mut ambient = Vec3(0.52, 0.60, 0.77) * (0.85 + n.2 * 0.18);
        let r = (n + noise.sphere()).unit();
        let mut bounce = V::default();
        if let Some((other, dist, _)) = self.trace(p, r, 24.) {
            let strength = 1. / (1. + dist * 0.18);
            ambient = ambient * (1. - 0.83 * strength);
            let gain = if (128..=132).contains(&other) {
                1.7
            } else {
                0.25
            };
            bounce = self.color[other as usize] * (gain * strength);
        }
        let facing = n.dot(sun);
        let lit = if facing > 0. && self.trace(p, sun, 400.).is_none() {
            facing
        } else {
            0.
        };
        let light = ambient + bounce + Vec3(1.12, 0.96, 0.72) * lit;
        let mut c = color * light;
        if (128..=132).contains(&id) {
            c = c + color * 1.22;
        }
        if (103..=107).contains(&id) {
            let glint = n.dot((sun - dir).unit()).max(0.).powi(10);
            c = c + Vec3(0.7, 0.47, 0.14) * (glint * lit + 0.055);
        }
        let haze = ((t - 420.) * 0.00035).clamp(0., 0.095);
        c * (1. - haze) + Vec3(0.50, 0.60, 0.73) * haze
    }
}

fn main() {
    let a: Vec<_> = env::args().collect();
    let width: usize = a[3].parse().unwrap();
    let height: usize = a[4].parse().unwrap();
    let yaw: f32 = a[5].parse::<f32>().unwrap().to_radians();
    let pitch: f32 = a[6].parse::<f32>().unwrap().to_radians();
    let samples: usize = a[7].parse().unwrap();
    let night = std::path::Path::new(&a[1])
        .file_stem()
        .unwrap()
        .to_string_lossy()
        .starts_with("luna");
    let dir = Vec3(
        -yaw.sin() * pitch.cos(),
        yaw.cos() * pitch.cos(),
        -pitch.sin(),
    );
    let right = Vec3(yaw.cos(), yaw.sin(), 0.);
    let up = right.cross(dir);
    let scene = &Scene::load(&a[1], right, up, dir, width as f32 / height as f32);
    let scale = scene.span / height as f32;
    let mut bytes = vec![0u8; width * height * 3];
    let workers = thread::available_parallelism().unwrap().get().min(10);
    let band = height.div_ceil(workers * 4);
    thread::scope(|s| {
        for (i, rows) in bytes.chunks_mut(band * width * 3).enumerate() {
            s.spawn(move || {
                for (j, pixel) in rows.chunks_exact_mut(3).enumerate() {
                    let (x, y) = (j % width, i * band + j / width);
                    let mut noise = Noise(((y * width + x + 1) as u32).wrapping_mul(2654435761));
                    let fade = y as f32 / height as f32;
                    let bg = if night {
                        let mut star =
                            Noise(((y / 34 * 555 + x / 34 + 1) as u32).wrapping_mul(8278733));
                        let dx = (x % 34) as f32 - 3. - 28. * star.next();
                        let dy = (y % 34) as f32 - 3. - 28. * star.next();
                        let light = if star.next() < 0.28 {
                            (-1.3 * (dx * dx + dy * dy)).exp() * 0.52
                        } else {
                            0.
                        };
                        Vec3(0.006, 0.009, 0.044) * (1. - fade)
                            + Vec3(0.102, 0.135, 0.255) * fade
                            + Vec3(1., 0.9, 0.75) * light
                    } else {
                        Vec3(0.66, 0.80, 0.89) * (1. - fade) + Vec3(0.992, 0.907, 0.758) * fade
                    };
                    let mut sum = V::default();
                    for _ in 0..samples {
                        let u = (x as f32 + noise.next() - width as f32 * 0.5) * scale;
                        let v = (height as f32 * 0.5 - y as f32 - noise.next()) * scale;
                        let o = scene.center - dir * 460. + right * u + up * v;
                        sum = sum + scene.shade(o, dir, &mut noise, bg);
                    }
                    pixel.copy_from_slice(&(sum * (1. / samples as f32)).rgb());
                }
            });
        }
    });
    fs::write(&a[2], bytes).unwrap();
}
