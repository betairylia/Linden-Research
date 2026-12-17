//! Alternate lighting for occupied districts. The geometry stays unchanged.
//!
//! Each luminous cluster contributes through real visibility to a voxel
//! face. Store the warm irradiance lazily so a street camera can reuse it
//! on the following frames. Moving actors receive that static light field.
//! Only the blocks within reach of a window or lantern need storage.

use super::{Noise, Scene, Vec3, V};
use std::sync::atomic::{AtomicU16, Ordering};

const REACH: f32 = 48.;
const MISSING: u16 = u16::MAX;

pub fn watt(id: u8) -> f32 {
    [0.18, 0.36, 0.68, 0.9, 1.][(id - 128) as usize]
}

/// Blur a scalar plane horizontally and write its transpose.
fn pass(a: &[f32], b: &mut [f32], w: usize, h: usize, r: usize) {
    let weight = (2 * r + 1) as f32;
    for y in 0..h {
        let row = &a[y * w..(y + 1) * w];
        let mut sum = row[..(r + 1).min(w)].iter().sum::<f32>();
        for x in 0..w {
            b[x * h + y] = sum / weight;
            if x >= r {
                sum -= row[x - r];
            }
            if x + r + 1 < w {
                sum += row[x + r + 1];
            }
        }
    }
}

/// Optical spread only from visible luminous material. Its separate mask
/// avoids a halo on white walls and the sky.
pub fn bloom(out: &mut [u8], mask: &[u8], width: usize, height: usize, strength: f32) {
    let step = if height < 650 { 1usize } else { 2 };
    let w = width.div_ceil(step);
    let h = height.div_ceil(step);
    let mut source = vec![0.; w * h];
    let mut layer = vec![0.; w * h];
    let mut result = vec![0.; w * h];
    for (i, &v) in mask.iter().enumerate() {
        if v != 0 {
            source[i / width / step * w + i % width / step] +=
                v as f32 / (255. * (step * step) as f32);
        }
    }
    for (radius, amount) in [(0.0043, 0.27), (0.015, 0.33), (0.049, 0.42)] {
        let r = ((h as f32 * radius).round() as usize).max(1);
        for _ in 0..3 {
            pass(&source, &mut layer, w, h, r);
            pass(&layer, &mut source, h, w, r);
        }
        for (j, &v) in source.iter().enumerate() {
            result[j] += amount * v;
        }
    }
    for (i, pixel) in out.chunks_exact_mut(3).enumerate() {
        let (x, y) = (i % width, i / width);
        let (u, v) = (x / step, y / step);
        let (s, t) = (
            (u + usize::from(x % step != 0)).min(w - 1),
            (v + usize::from(y % step != 0)).min(h - 1),
        );
        let a = (result[u + v * w] + result[s + v * w] + result[u + t * w] + result[s + t * w])
            * 0.25
            * strength;
        if a < 0.0006 {
            continue;
        }
        for (v, scale) in pixel.iter_mut().zip([1.28, 0.53, 0.121]) {
            let before = *v as f32 / 255.;
            let after = 1. - (1. - before * before) * (-a * scale).exp();
            *v = (255. * after.sqrt()).round() as u8;
        }
    }
}

struct Source {
    center: V,
    points: [V; 4],
    energy: f32,
}

struct Nearby {
    ids: Vec<u32>,
    light: Vec<AtomicU16>,
}

pub struct Studio {
    lamps: Vec<Source>,
    slots: Vec<u32>,
    groups: Vec<Nearby>,
    pub sun: V,
    pub skylight: V,
    pub key: V,
    pub horizon: V,
    pub zenith: V,
    pub paper: V,
    pub sky_glow: V,
    pub air: V,
    pub amber: f32,
    pub exposure: f32,
    pub arc: f32,
    pub night: f32,
}

impl Studio {
    pub fn new(scene: &Scene, name: &str) -> Self {
        let mut s = Self {
            lamps: vec![],
            slots: vec![0; scene.packed.len() / 512],
            groups: vec![],
            sun: Vec3(-0.59, -0.47, 0.72),
            skylight: Vec3(0.48, 0.56, 0.74),
            key: Vec3(1.55, 1.18, 0.73),
            horizon: Vec3(1.03, 0.87, 0.66),
            zenith: Vec3(0.39, 0.73, 0.93),
            paper: Vec3(0.99, 0.91, 0.74),
            sky_glow: Vec3(1.0, 0.68, 0.29),
            air: Vec3(0.40, 0.54, 0.71),
            amber: 0.58,
            exposure: 1.,
            arc: 0.154,
            night: 0.,
        };
        if name == "dusk" {
            s.sun = Vec3(-0.85, 0.51, 0.34);
            s.skylight = Vec3(0.32, 0.365, 0.64);
            s.key = Vec3(1.84, 0.82, 0.36);
            s.horizon = Vec3(1.21, 0.53, 0.29);
            s.zenith = Vec3(0.125, 0.23, 0.54);
            s.paper = Vec3(0.59, 0.42, 0.48);
            s.sky_glow = Vec3(1.45, 0.58, 0.19);
            s.air = Vec3(0.4, 0.335, 0.57);
            s.arc = 0.095;
            s.amber = 1.44;
            s.night = 0.55;
        }
        if name == "blue" {
            s.sun = Vec3(0.35, 0.75, 0.73);
            s.skylight = Vec3(0.129, 0.23, 0.48);
            s.key = Vec3(0.36, 0.58, 1.12);
            s.horizon = Vec3(0.22, 0.375, 0.58);
            s.zenith = Vec3(0.028, 0.067, 0.195);
            s.paper = Vec3(0.24, 0.23, 0.375);
            s.sky_glow = Vec3(0.18, 0.195, 0.35);
            s.air = Vec3(0.155, 0.207, 0.43);
            s.arc = 0.114;
            s.amber = 2.31;
            s.night = 0.83;
        }
        if name == "night" {
            s.sun = Vec3(0.56, 0.91, 0.54);
            s.skylight = Vec3(0.065, 0.109, 0.239);
            s.key = Vec3(0.31, 0.481, 0.96);
            s.horizon = Vec3(0.067, 0.15, 0.257);
            s.zenith = Vec3(0.009, 0.019, 0.082);
            s.paper = Vec3(0.029, 0.051, 0.133);
            s.sky_glow = Vec3(0.091, 0.16, 0.28);
            s.air = Vec3(0.06, 0.1, 0.244);
            s.arc = 0.08;
            s.amber = 2.85;
            s.night = 1.;
        }
        s.sun = s.sun.unit();
        if let Ok(v) = std::env::var("LINDEN_EXPOSURE") {
            s.exposure = v.parse::<f32>().unwrap().clamp(0.01, 5.);
        }
        if let Ok(v) = std::env::var("LINDEN_SUN") {
            let a: Vec<f32> = v.split(',').map(|v| v.parse().unwrap()).collect();
            assert_eq!(a.len(), 3);
            s.sun = Vec3(a[0], a[1], a[2]).unit();
        }
        if std::env::var("LINDEN_UNLIT").is_ok() {
            s.amber = 0.;
        }
        if s.amber > 0. {
            s.build(scene);
        }
        s
    }

    fn build(&mut self, scene: &Scene) {
        // In dense input mode there is no district cache.
        if scene.packed.is_empty() {
            return;
        }
        let m = scene.size / 8;
        let mut lit = Vec::new();
        for (key, &number) in scene.bricks.iter().enumerate() {
            if number == 0 {
                continue;
            }
            let lo = (number as usize - 1) * 512;
            let bx = key / m / m;
            let by = key / m % m;
            let bz = key % m;
            lit.clear();
            let mut power = 0.;
            for (i, &v) in scene.packed[lo..lo + 512].iter().enumerate() {
                if (128..=132).contains(&(v as u8)) {
                    power += watt(v as u8);
                    lit.push(Vec3(
                        (bx * 8 + i / 64) as f32 + 0.5,
                        (by * 8 + i / 8 % 8) as f32 + 0.5,
                        (bz * 8 + i % 8) as f32 + 0.5,
                    ));
                }
            }
            if lit.is_empty() {
                continue;
            }
            let count = lit.len();
            let center = lit.iter().copied().fold(V::default(), |a, b| a + b) * (1. / count as f32);
            let points = std::array::from_fn(|i| lit[(2 * i + 1) * count / 8]);
            let lamp = self.lamps.len() as u32;
            self.lamps.push(Source {
                center,
                points,
                energy: 5.62 * (count as f32).powf(0.687) * power / count as f32,
            });
            let range = |x: usize| x.saturating_sub(7)..=(x + 7).min(m - 1);
            for i in range(bx) {
                for j in range(by) {
                    for k in range(bz) {
                        let n = scene.bricks[(i * m + j) * m + k];
                        if n == 0 {
                            continue;
                        }
                        let v = Vec3((i * 8 + 4) as f32, (j * 8 + 4) as f32, (k * 8 + 4) as f32)
                            - center;
                        if v.dot(v) > (REACH + 7.).powi(2) {
                            continue;
                        }
                        let slot = &mut self.slots[n as usize - 1];
                        if *slot == 0 {
                            self.groups.push(Nearby {
                                ids: vec![],
                                light: (0..512 * 6).map(|_| AtomicU16::new(MISSING)).collect(),
                            });
                            *slot = self.groups.len() as u32;
                        }
                        self.groups[*slot as usize - 1].ids.push(lamp);
                    }
                }
            }
        }
    }

    pub fn sample(&self, scene: &Scene, face: V, n: V) -> f32 {
        if self.groups.is_empty() {
            return 0.;
        }
        let q = face - n * 0.25;
        let (x, y, z) = (q.0 as usize, q.1 as usize, q.2 as usize);
        if x.max(y).max(z) >= scene.size {
            return 0.;
        }
        let m = scene.size / 8;
        let number = scene.bricks[(x / 8 * m + y / 8) * m + z / 8];
        if number == 0 || number as usize > self.slots.len() {
            return 0.;
        }
        let bank = self.slots[number as usize - 1];
        if bank == 0 {
            return 0.;
        }
        let group = &self.groups[bank as usize - 1];
        let side = if n.0 != 0. {
            0
        } else if n.1 != 0. {
            2
        } else {
            4
        };
        let axis = side + ((n.0 + n.1 + n.2) > 0.) as usize;
        let key = ((x % 8) * 64 + (y % 8) * 8 + z % 8) * 6 + axis;
        let cell = &group.light[key];
        let old = cell.load(Ordering::Relaxed);
        if old != MISSING {
            return old as f32 / 2048.;
        }
        let p = Vec3(x as f32 + 0.5, y as f32 + 0.5, z as f32 + 0.5) + n * 0.508;
        let mut sum = 0.;
        for &lamp in &group.ids {
            let src = &self.lamps[lamp as usize];
            let d = src.center - p;
            let d2 = d.dot(d);
            let front = n.dot(d);
            if d2 > REACH * REACH || front < -4. {
                continue;
            }
            let f = (1. - d2 / (REACH * REACH)).max(0.);
            let scale = src.energy * f * f / (d2 + 23.);
            if scale < 0.00041 {
                continue;
            }
            let mut energy = 0.;
            for &sample in &src.points {
                let dir = sample - p;
                let l2 = dir.dot(dir);
                if l2 < 0.01 {
                    continue;
                }
                let inv = 1. / l2.sqrt();
                let facing = n.dot(dir) * inv;
                if facing < 0. {
                    continue;
                }
                // This cache follows one rigid body. Moving silhouettes are
                // handled by the direct light and ambient visibility rays.
                let light = scene.local_hit(p, dir * inv, 1. / inv + 0.05, 255);
                let visibility = match light {
                    Some((v, _, _)) if (128..=132).contains(&(v as u8)) => 1.,
                    Some((_, t, _)) => {
                        if t * inv > 0.83 {
                            0.18
                        } else {
                            0.025
                        }
                    }
                    None => 1.,
                };
                energy += visibility * (0.19 + 0.81 * facing);
            }
            let indirect = 0.047 * (0.85 + 0.15 * front / (1. + d2).sqrt());
            sum += scale * (energy * 0.25 + indirect);
        }
        let result = (sum * 2048.).round().min(65534.) as u16;
        cell.store(result, Ordering::Relaxed);
        result as f32 / 2048.
    }

    pub fn background(&self, v: f32, dir: V, walk: bool) -> V {
        let pitch = if walk { dir.2 } else { (0.64 - v) * 1.12 };
        let sky = (pitch * 1.87).clamp(0., 1.).powf(0.60);
        let land = (-pitch * 2.6).clamp(0., 1.);
        let glow = (dir.dot(self.sun).max(0.)).powi(18);
        (self.horizon * (1. - land - sky)
            + self.zenith * sky
            + self.paper * land
            + self.sky_glow * (glow * 1.35))
            * self.exposure
    }

    pub fn shade(
        &self,
        scene: &Scene,
        paint: u16,
        p: V,
        n: V,
        dir: V,
        t: f32,
        noise: &mut Noise,
        owner: Option<&super::rigid::Actor>,
    ) -> V {
        let id = paint as u8;
        let light = (128..=132).contains(&id);
        let leaf =
            (170..=189).contains(&id) || (210..=219).contains(&id) || (239..=255).contains(&id);
        let metal = (103..=107).contains(&id);
        let silk = (120..=127).contains(&id) || (133..=139).contains(&id);
        let albedo = scene.color[paint as usize];
        let sun = (self.sun + noise.sphere() * self.arc).unit();
        let r = (n + noise.sphere()).unit();
        let sky = self.skylight * (0.81 + 0.31 * n.2);
        let ambient = if let Some((other, d, _)) = scene.trace(p, r, 112.) {
            let closeness = 1. / (1. + d * 0.043);
            let pigment = scene.color[other as usize];
            let bounce =
                pigment * (self.skylight * 0.31 + Vec3(0.103, 0.061, 0.043) * (1. - self.night));
            sky * (1. - 0.92 * closeness) + bounce * closeness
        } else {
            sky
        };
        let facing = n.dot(sun);
        let backlit = (leaf || silk) && facing < 0.;
        let direct = if (facing > 0. || backlit)
            && scene
                .trace(
                    if backlit { p + sun * 1.88 } else { p },
                    sun,
                    scene.distance,
                )
                .is_none()
        {
            if backlit {
                -facing * 0.55
            } else {
                facing
            }
        } else {
            0.
        };
        let energy = if light {
            0.
        } else {
            scene.lamp(owner, p, n) * self.amber
        };
        let radial = Vec3(1.18, 0.527, 0.159) * energy;
        let skyfill = self.skylight * (if leaf { 0.21 } else { 0.095 });
        let mut c = albedo * (ambient + self.key * direct + skyfill + radial);
        if silk {
            // Thin cloth transmits light through folds and softens the
            // contrast between individual stair faces in oblique panels.
            let through = self.skylight * 0.75 + self.key * 0.19;
            c = c * 0.61 + albedo * (through * 0.63 + radial * 0.39);
        }
        if light {
            c = c
                + albedo * (0.68 + watt(id) * (0.38 + self.amber * 0.86))
                + Vec3(0.021, 0.013, 0.002);
        }
        if metal {
            let highlight = n.dot((sun - dir).unit()).max(0.).powi(9);
            c = c + Vec3(0.75, 0.54, 0.18) * (direct * highlight + 0.035 + energy * 0.103);
        }
        if leaf {
            c = c + albedo
                * Vec3(0.6, 1., 0.31)
                * ((1. - n.dot(dir).abs()) * 0.063 + direct * 0.11);
        }
        if (190..=199).contains(&id) && n.2 > 0. {
            let wave = (p.0 * 0.23 + p.1 * 0.45 + scene.time * 1.09).sin() * 0.022
                + (p.1 * 1.4 - p.0 * 0.26 - scene.time * 1.85).sin() * 0.018;
            let water = (V::default()
                + Vec3(
                    0.013 * (p.0 * 0.41 + p.1 * 0.48 + scene.time * 0.77).sin(),
                    wave,
                    1.,
                )
                + noise.sphere() * 0.013)
                .unit();
            let reflected = dir - water * (2. * dir.dot(water));
            let glint = reflected.dot(sun).max(0.).powi(256);
            let mirror = if let Some((other, dist, normal, body)) =
                scene.closest(p, reflected, 1024., 255)
            {
                let facing = normal.dot(self.sun).max(0.);
                let glow = if (128..=132).contains(&(other as u8)) {
                    2.95 * self.amber
                } else {
                    0.034 * scene.lamp(body, p + reflected * dist, normal) * self.amber
                };
                let fog = (dist * 0.00074).min(0.52);
                let light = (self.skylight * 0.76
                    + self.key * facing * 0.62
                    + Vec3(glow, glow * 0.88, glow * 0.51))
                    * (1. - fog);
                scene.color[other as usize] * light + self.air * fog
            } else {
                self.horizon * 0.83
            };
            let f = 0.124 + 0.66 * (1. - dir.dot(water).abs()).powi(4);
            c = c * (1. - f) + mirror * f + self.key * glint * 0.83;
        }
        let depth = if scene.span < 0. {
            t - 9.
        } else {
            t - scene.distance + scene.span * 0.36
        };
        let strength = if scene.span < 0. { 0.00068 } else { 0.00023 };
        let haze =
            (1. - (-depth.max(0.) * strength).exp()).min(if scene.span < 0. { 0.69 } else { 0.21 });
        (c * (1. - haze) + self.air * haze) * self.exposure
    }
}
