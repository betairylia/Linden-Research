//! Offline surface baking for Night of Chimes. The input is the same LND2
//! as the print renderer. Produce independent tiles and contiguous quads so
//! the GPU never needs the entire sparse volume, even in the largest city.
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

const BLOCK: usize = 128;
const S: usize = 4096 / BLOCK;
const PITCH: usize = 1028;
const SUN: usize = 7168;
const SOURCE: usize = 256;
type Point = [usize; 3];

fn number(bytes: &[u8]) -> usize {
    u32::from_le_bytes(bytes[..4].try_into().unwrap()) as usize
}
fn word(bytes: &[u8]) -> u16 {
    u16::from_le_bytes([bytes[0], bytes[1]])
}
fn point(k: usize, n: usize) -> Point {
    [k / n / n, k / n % n, k % n]
}
fn cell([x, y, z]: Point, n: usize) -> usize {
    (x * n + y) * n + z
}
fn emissive(id: u16) -> bool {
    matches!(id & 255, 128..=132)
}
fn solar([x, y, z]: Point) -> usize {
    (x + (z * 6 >> 3)) * SUN + y + (z * 5 >> 3)
}

struct Lighting {
    sun: Vec<u16>,
    ceiling: Vec<u16>,
    lamps: Vec<u8>,
}

impl Lighting {
    fn new() -> Self {
        Self {
            sun: vec![0; SUN * SUN],
            ceiling: vec![0; 4096 * 4096],
            lamps: vec![0; SOURCE.pow(3)],
        }
    }
    fn add(&mut self, origin: Point, row: &[u8]) {
        let [x, y, z] = origin;
        for i in 0..8 {
            for j in 0..8 {
                let yz = (i * 8 + j) * 16;
                let mut h = 0;
                let mut count = 0u8;
                for k in 0..8 {
                    let a = word(&row[yz + 2 * k..]);
                    if a == 0 {
                        continue;
                    }
                    if emissive(a) {
                        count += 1;
                    }
                    h = (z + k) as u16;
                    let v = &mut self.sun[solar([x + i, y + j, z + k])];
                    *v = (*v).max(h);
                }
                let top = &mut self.ceiling[(x + i) * 4096 + y + j];
                *top = (*top).max(h);
                if count > 0 {
                    let a = &mut self.lamps[cell([x / 16, y / 16, z / 16], SOURCE)];
                    *a = a.saturating_add(count);
                }
            }
        }
    }
    // Keep a soft local pool of amber light around window and lantern clusters.
    fn spread(&mut self) {
        let mut pool = vec![0u8; self.lamps.len()];
        for (n, &power) in self.lamps.iter().enumerate() {
            if power == 0 {
                continue;
            }
            let [x, y, z] = point(n, SOURCE).map(|v| v as i32);
            for i in -3..=3 {
                for j in -3..=3 {
                    for k in -3..=3 {
                        let p = [x + i, y + j, z + k];
                        if p.iter().any(|&v| v < 0 || v >= SOURCE as i32) {
                            continue;
                        }
                        let f = (power as f32).sqrt().min(12.) * 0.25 + 4.8;
                        let val = (f - ((i * i + j * j + k * k) as f32).sqrt() * 2.).round() as u8;
                        let a = &mut pool[cell(p.map(|v| v as usize), SOURCE)];
                        *a = (*a).max(val.min(7));
                    }
                }
            }
        }
        self.lamps = pool;
    }
    fn at(&self, p: Point, b: usize) -> u32 {
        let [x, y, z] = p;
        let h = self.ceiling[x * 4096 + y] as usize;
        let open = if h < z + b + 2 {
            3
        } else if h < z + 20 {
            2
        } else if h < z + 70 {
            1
        } else {
            0
        };
        let lit = (self.sun[solar(p)] as usize <= z + 2 * b + 1) as u32;
        let amber = self.lamps[cell(p.map(|v| v / 16), SOURCE)] as u32;
        (open << 24) | (amber << 21) | (lit << 20)
    }
}

// The padded border deliberately exposes the end caps. Adjacent tiles
// may use different simplifications without leaving a slit into the void.
struct Cube {
    n: usize,
    a: Vec<u16>,
}
impl Cube {
    fn new(n: usize) -> Self {
        Self {
            n,
            a: vec![0; (n + 2).pow(3)],
        }
    }
    fn set(&mut self, p: Point, m: u16) {
        self.a[cell(p.map(|v| v + 1), self.n + 2)] = m
    }
    fn half(&self) -> Self {
        let n = self.n / 2;
        let s = self.n + 2;
        let mut next = Cube::new(n);
        for x in 0..n {
            for y in 0..n {
                let mut i = cell([2 * x + 1, 2 * y + 1, 1], s);
                let mut dest = cell([x + 1, y + 1, 1], n + 2);
                for _ in 0..n {
                    let vals = [
                        self.a[i],
                        self.a[i + 1],
                        self.a[i + s],
                        self.a[i + s + 1],
                        self.a[i + s * s],
                        self.a[i + s * s + 1],
                        self.a[i + s * s + s],
                        self.a[i + s * s + s + 1],
                    ];
                    next.a[dest] = coarse(&vals);
                    dest += 1;
                    i += 2;
                }
            }
        }
        next
    }
}

// Keep the emissive setting and the silhouette of filigree at distance.
#[inline]
fn coarse(vals: &[u16]) -> u16 {
    let mut best = 0;
    let mut last = 0;
    for &v in vals {
        if v == 0 {
            continue;
        }
        if emissive(v) {
            return v;
        }
        if last == v || best == 0 {
            best = v
        }
        last = v;
    }
    best
}

#[inline]
fn shade(a: &[u16], i: usize, u: usize, v: usize) -> u32 {
    let mut bits = 0;
    let l = (a[i - u] != 0) as u32;
    let r = (a[i + u] != 0) as u32;
    let b = (a[i - v] != 0) as u32;
    let t = (a[i + v] != 0) as u32;
    for (j, (x, y, k)) in [
        (l, b, i - u - v),
        (r, b, i + u - v),
        (l, t, i - u + v),
        (r, t, i + u + v),
    ]
    .into_iter()
    .enumerate()
    {
        let count = if x + y == 2 {
            3
        } else {
            x + y + (a[k] != 0) as u32
        };
        bits |= count << (2 * j);
    }
    bits
}

fn quads(cube: &Cube, origin: Point, lights: &Lighting, moving: bool) -> Vec<u64> {
    let n = cube.n;
    let b = BLOCK / n;
    let s = n + 2;
    let mut marks = vec![0u32; n * n];
    let a = &cube.a;
    let mut result = Vec::new();
    for face in 0..6 {
        let d = face / 2;
        let u = (d + 1) % 3;
        let v = (d + 2) % 3;
        let step = [s * s, s, 1];
        let normal = step[d];
        let out = if face % 2 == 0 {
            0usize.wrapping_sub(normal)
        } else {
            normal
        };
        let slice = s * s + s + 1;
        let mut pt = [0; 3];
        for z in 0..n {
            pt[d] = z;
            let plane = slice + z * normal;
            let mut any = false;
            for y in 0..n {
                pt[v] = y;
                let mut i = plane + y * step[v];
                for x in 0..n {
                    let id = a[i];
                    let j = i.wrapping_add(out);
                    i += step[u];
                    if id == 0 || a[j] != 0 {
                        continue;
                    }
                    pt[u] = x;
                    let xyz = std::array::from_fn(|k| origin[k] + pt[k] * b + b / 2);
                    let lighting = if moving {
                        3 << 24 | 1 << 20
                    } else {
                        lights.at(xyz, b)
                    };
                    let ao = if emissive(id) {
                        0
                    } else {
                        shade(a, j, step[u], step[v])
                    };
                    marks[y * n + x] = id as u32 | (ao << 12) | lighting;
                    any = true;
                }
            }
            if !any {
                continue;
            }
            for y in 0..n {
                let mut x = 0;
                while x < n {
                    let i = y * n + x;
                    let val = marks[i];
                    if val == 0 {
                        x += 1;
                        continue;
                    }
                    let mut w = 1;
                    while x + w < n && marks[i + w] == val {
                        w += 1
                    }
                    let mut h = 1;
                    while y + h < n && marks[i + n * h..i + n * h + w].iter().all(|&v| v == val) {
                        h += 1
                    }
                    for dy in 0..h {
                        marks[i + n * dy..i + n * dy + w].fill(0)
                    }
                    pt[u] = x;
                    pt[v] = y;
                    let lo = pt[0]
                        | pt[1] << 7
                        | pt[2] << 14
                        | face << 21
                        | (w - 1) << 24
                        | (((val >> 20) & 1) as usize) << 31;
                    let hi = h - 1 | ((val & 0xfffff) as usize) << 7 | (val as usize >> 21) << 27;
                    result.push(lo as u64 | (hi as u64) << 32);
                    x += w;
                }
            }
        }
    }
    result
}

fn run(seed: &str) {
    let start = Instant::now();
    let f = |ext: &str| format!("build/trails/mesh-{seed}.{ext}");
    let limits = fs::read(f("levels")).unwrap();
    let mut src = fs::read(format!("build/promenade-{seed}.lnd")).unwrap();
    assert_eq!(&src[..4], b"LND2");
    assert_eq!(number(&src[4..]), 4096);
    let skip = 16 + 1024 * number(&src[8..]);
    assert!(skip <= 16 + 16 * 1024);
    let mut light = Lighting::new();
    let mut groups = vec![vec![]; S.pow(3)];
    let mut wheel = std::collections::BTreeMap::new();
    let mut ids = std::collections::HashMap::new();
    let gear = fs::read(format!("build/rotors/{seed}.bin")).unwrap();
    for v in gear.chunks_exact(10) {
        let p = [word(v), word(&v[2..]), word(&v[4..])].map(|v| v as usize);
        let brick = cell(p.map(|v| v / 8), 512);
        let j = cell(p.map(|v| v % 8), 8);
        let code = word(&v[6..]);
        wheel
            .entry(cell(p.map(|v| v / BLOCK), S))
            .or_insert_with(Vec::new)
            .push((p, code));
        ids.entry(brick)
            .or_insert_with(Vec::new)
            .push((j, code, word(&v[8..])));
    }
    for (i, row) in src[skip..].chunks_exact_mut(PITCH).enumerate() {
        let k = number(row);
        let p = point(k, 512).map(|v| v * 8);
        if let Some(list) = ids.remove(&k) {
            for (j, before, after) in list {
                let offset = 4 + 2 * j;
                assert_eq!(word(&row[offset..]), before);
                row[offset..offset + 2].copy_from_slice(&after.to_le_bytes());
            }
        }
        let tile = cell(p.map(|v| v / BLOCK), S);
        groups[tile].push((p.map(|v| v % BLOCK), skip + i * PITCH + 4));
        light.add(p, &row[4..]);
    }
    assert!(ids.is_empty());
    light.spread();
    let mut jobs = Vec::new();
    for (k, group) in groups.iter().enumerate() {
        if !group.is_empty() {
            jobs.push(k)
        }
    }
    let still = jobs.len();
    jobs.extend(wheel.keys());
    println!(
        "{seed} {:?} lighting done, {} tiles",
        start.elapsed(),
        jobs.len()
    );
    let total = AtomicUsize::new(0);
    let next = AtomicUsize::new(0);
    let mut out = BufWriter::new(File::create(f("raw")).unwrap());
    let (tx, rx) = std::sync::mpsc::sync_channel(20);
    std::thread::scope(|scope| {
        for _ in 0..6 {
            let writer = tx.clone();
            let (jobs, groups, wheel, limits, src, light, next, total) =
                (&jobs, &groups, &wheel, &limits, &src, &light, &next, &total);
            scope.spawn(move || loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= jobs.len() {
                    break;
                }
                let k = jobs[i];
                let origin = point(k, S).map(|v| v * BLOCK);
                let moving = i >= still;
                let floor = if moving { 0 } else { limits[k] };
                let mut cube = Cube::new(BLOCK);
                if moving {
                    for &(p, code) in &wheel[&k] {
                        cube.set(p.map(|v| v % BLOCK), code)
                    }
                } else {
                    for &(p, a) in &groups[k] {
                        for x in 0..8 {
                            for y in 0..8 {
                                let offset = a + (x * 8 + y) * 16;
                                let j = cell([p[0] + x + 1, p[1] + y + 1, p[2] + 1], BLOCK + 2);
                                for z in 0..8 {
                                    cube.a[j + z] = word(&src[offset + z * 2..])
                                }
                            }
                        }
                    }
                }
                for level in 0..=3 {
                    if level >= floor {
                        let rects = quads(&cube, origin, light, moving);
                        if !rects.is_empty() {
                            total.fetch_add(rects.len(), Ordering::Relaxed);
                            writer
                                .send((k as u32, level as u32, moving as u32, rects))
                                .unwrap();
                        }
                    }
                    if level < 3 {
                        cube = cube.half()
                    }
                }
            });
        }
        drop(tx);
        for (k, level, part, rects) in rx {
            for v in [k, level, part, rects.len() as u32] {
                out.write_all(&v.to_le_bytes()).unwrap()
            }
            // Contiguous little-endian words. No padding or pointer data.
            for val in rects {
                out.write_all(&val.to_le_bytes()).unwrap()
            }
        }
    });
    out.flush().unwrap();
    println!("{} quads in {:?}", total.into_inner(), start.elapsed());
}
fn main() {
    for seed in std::env::args().skip(1) {
        run(&seed)
    }
}
