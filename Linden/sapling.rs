//! An independent, bounded stochastic branching grammar and a search over it.
//! Only the scoring function can see the target. The derivation, proposal
//! kernel and lateral growth directions are the same for every target.
use std::f32::consts::TAU;
use std::{
    env, fs,
    ops::{Add, Mul},
};

const GRID: usize = 96;
const TIP: usize = 9;
const SLOTS: usize = 1 << (TIP + 1);
const STEP: [f32; TIP + 1] = [73., 50., 43., 39., 34., 29., 24., 20., 16., 13.];

#[derive(Default, Clone, Copy)]
struct V(f32, f32, f32);
impl Mul<f32> for V {
    type Output = Self;
    fn mul(self, r: f32) -> Self {
        V(self.0 * r, self.1 * r, self.2 * r)
    }
}
impl Add for V {
    type Output = Self;
    fn add(self, r: Self) -> Self {
        V(self.0 + r.0, self.1 + r.1, self.2 + r.2)
    }
}
impl V {
    fn unit(self) -> V {
        self * (1.
            / (self.0 * self.0 + self.1 * self.1 + self.2 * self.2)
                .sqrt()
                .max(0.00001))
    }
    fn cross(self, r: V) -> V {
        V(
            self.1 * r.2 - self.2 * r.1,
            self.2 * r.0 - self.0 * r.2,
            self.0 * r.1 - self.1 * r.0,
        )
    }
    fn array(self) -> [f32; 3] {
        [self.0, self.1, self.2]
    }
}
const UP: V = V(0., 0., 1.);
struct Random(u64);
impl Random {
    fn bits(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn pick(&mut self, k: usize) -> usize {
        ((self.bits() as u128 * k as u128) >> 64) as usize
    }
    fn uniform(&mut self) -> f64 {
        ((self.bits() >> 11) as f64 + 0.5) * (1. / 9007199254740992.)
    }
}

// Eight independent uniform 16-bit choices per potential production.
// Dormant choices remain part of the state even when an ancestor stops.
#[derive(Clone, Copy, Default)]
struct Gene(u128);
impl Gene {
    fn sample(rng: &mut Random) -> Self {
        Self((rng.bits() as u128) << 64 | rng.bits() as u128)
    }
    fn at(self, channel: usize) -> f32 {
        ((self.0 >> (channel * 16)) as u16) as f32 * (1. / 65536.)
    }
    fn step(&mut self, rng: &mut Random) {
        let shift = rng.pick(8) * 16;
        let old = (self.0 >> shift) as u16;
        let range = [128, 720, 3600, 16128][rng.pick(4)];
        let sign = if rng.bits() & 1 == 0 { 1 } else { -1 };
        let v = old.wrapping_add_signed(sign * (rng.pick(range) as i16 + 1));
        self.0 = (self.0 & !(65535u128 << shift)) | ((v as u128) << shift);
    }
}
type Genome = Vec<Gene>;

#[derive(Default, Clone, Copy)]
struct Node {
    slot: usize,
    parent: usize,
    level: usize,
    p: V,
    axis: V,
    side: V,
    radius: f32,
}

fn grow(g: &Genome, tree: &mut Vec<Node>) {
    tree.clear();
    let seed = g[0];
    let (s, c) = (seed.at(0) * TAU).sin_cos();
    let root = V(
        192. + (seed.at(1) - 0.5) * 238.,
        192. + (seed.at(2) - 0.5) * 238.,
        12.,
    );
    let axis = V(
        (seed.at(3) - 0.5) * 0.59 + (192. - root.0) * 0.0047,
        (seed.at(4) - 0.5) * 0.59 + (192. - root.1) * 0.0047,
        1.,
    )
    .unit();
    tree.push(Node {
        p: root,
        axis,
        side: V(c, s, 0.),
        ..Node::default()
    });
    let reach = 0.756 + seed.at(5) * 0.331;
    let wind = V((seed.at(6) - 0.5) * 0.091, (seed.at(7) - 0.5) * 0.091, 0.);
    tree.push(Node {
        slot: 1,
        parent: 0,
        p: root + axis * (STEP[0] * (0.69 + g[1].at(0) * 0.68)),
        axis,
        side: V(c, s, 0.),
        ..Node::default()
    });
    let mut k = 1;
    while k < tree.len() {
        let n = tree[k];
        let gene = g[n.slot];
        let level = n.level;
        let stop = level == TIP || (level >= 6 && gene.at(2) < 0.087);
        if stop {
            // Suppressed terminal buds can be bare or carry only a small tuft.
            tree[k].radius = if gene.at(5) < 0.063 {
                0.
            } else {
                6.5 + (gene.at(4) + gene.at(7)) * 8.3
            };
            k += 1;
            continue;
        }
        let forks = level <= 2 || gene.at(1) < 0.803;
        let (s, c) = (2.39996 + (gene.at(3) - 0.5) * 2.31).sin_cos();
        let u = n.axis.cross(n.side).unit();
        let v = u.cross(n.axis);
        let radial = u * s + v * c;
        for child in 0..1 + usize::from(forks) {
            let index = n.slot * 2 + child;
            let bud = g[index];
            let lateral = child == 1;
            let (s, c) = ((bud.at(3) - 0.5) * 1.03).sin_cos();
            let turn = radial * c + n.axis.cross(radial) * s;
            let angle = if lateral {
                -0.42 - 0.72 * bud.at(6)
            } else {
                0.08 + 0.49 * bud.at(6)
            };
            let (s, c) = angle.sin_cos();
            let upward = 0.086 + 0.075 * bud.at(2) + 0.121 * (1. - n.axis.2).max(0.);
            let tangent = (n.axis * c + turn * s + UP * upward + wind).unit();
            let length = STEP[level + 1]
                * reach
                * (0.74 + bud.at(0) * 0.59)
                * if lateral { 0.91 } else { 1. };
            let p = n.p + tangent * length;
            tree.push(Node {
                slot: index,
                parent: k,
                p,
                axis: tangent,
                side: turn,
                radius: 0.,
                level: level + 1,
            });
        }
        k += 1;
    }
}

// A sphere projection on a four-voxel pitch. This shape is only an inexpensive
// prediction of what the finished terminal sprays will look like from above.
type Bitmap = [u128; GRID];
fn fits(tree: &[Node]) -> bool {
    tree.iter().all(|n| {
        let reach = n.radius * 1.47 + 5.;
        let d = (n.p.0 - 192.)
            .abs()
            .max((n.p.1 - 192.).abs())
            .max((n.p.2 - 192.).abs());
        d + reach < 191.
    })
}

// Both observers look at the *same* connected production. Only silhouettes
// appear in the objective. No inverse projection inserts voxels into the scene.
struct Observers {
    plan: Bitmap,
    front: Bitmap,
    wood: f64,
    habit: f64,
}

fn project(out: &mut Bitmap, x: f32, y: f32, radius: f32) {
    let x = x * 0.25 - 0.5;
    let y = y * 0.25 - 0.5;
    let r = radius * 0.25;
    let j0 = (x - r).ceil() as usize;
    let j1 = ((x + r).floor() as isize + 1).clamp(0, GRID as isize) as usize;
    if j0 >= j1 {
        return;
    }
    for (a, line) in out[j0..j1].iter_mut().enumerate() {
        let reach = (r * r - ((j0 + a) as f32 - x).powi(2)).max(0.).sqrt();
        let l = ((y - reach).ceil() as usize).min(GRID);
        let h = ((y + reach).floor() as isize + 1).clamp(0, GRID as isize) as usize;
        if h > l {
            *line |= (1u128 << h) - (1u128 << l);
        }
    }
}

fn measure(tree: &[Node], obs: &Observers) -> f64 {
    if !fits(tree) {
        return f64::INFINITY;
    }
    let mut projected = [0u128; GRID];
    let mut wood = [0u128; GRID];
    let mut elevation = [0u128; GRID];
    for n in tree {
        if obs.wood > 0. && n.level <= 6 {
            // Approximate only the older limbs here. Reweigh and draw every
            // joint, the actual root flares and fine leaflets independently.
            let r = [16.5, 12.4, 9.7, 7.3, 5.1, 3.4, 2.5][n.level];
            let previous = tree[n.parent].p;
            for p in [n.p, (previous + n.p) * 0.5] {
                project(&mut wood, p.0, p.1, r);
            }
        }
        if n.radius <= 0. {
            continue;
        }
        project(&mut projected, n.p.0, n.p.1, n.radius);
        if obs.habit > 0. {
            project(&mut elevation, n.p.0, n.p.2, n.radius * 0.94);
        }
    }
    let mut top = 0;
    let mut through = 0;
    let mut side = 0;
    for i in 0..GRID {
        top += (projected[i] ^ obs.plan[i]).count_ones();
        through += (wood[i] & !obs.plan[i]).count_ones();
        side += (elevation[i] ^ obs.front[i]).count_ones();
    }
    top as f64 + obs.wood * through as f64 + obs.habit * side as f64
}

fn alter(g: &mut Genome, slot: usize, mode: usize, rng: &mut Random) {
    if mode < 5 {
        g[slot].step(rng)
    } else if mode < 9 || slot == 0 {
        g[slot] = Gene::sample(rng)
    } else {
        let mut l = slot;
        let mut h = slot + 1;
        while l < SLOTS {
            for gene in &mut g[l..h] {
                *gene = Gene::sample(rng);
            }
            l *= 2;
            h *= 2;
        }
    }
}

fn emit(label: &str, tree: &[Node], score: f64) {
    println!("tree {} {} {:.6}", label, tree.len(), score);
    for n in tree {
        let [x, y, z] = n.p.array();
        println!(
            "{} {} {:.5} {:.5} {:.5} {:.5}",
            n.slot, n.parent, x, y, z, n.radius
        );
    }
}

fn main() {
    let args: Vec<_> = env::args().collect();
    let mask = fs::read(&args[1]).unwrap();
    assert_eq!(mask.len(), GRID * GRID);
    let mut goal = [0u128; GRID];
    let mut side = [0u128; GRID];
    for i in 0..GRID * GRID {
        if mask[i] & 2 != 0 {
            side[i / GRID] |= 1 << (i % GRID);
        }
        if mask[i] & 1 != 0 {
            goal[i / GRID] |= 1u128 << (i % GRID);
        }
    }
    let seed = args[2].parse::<u64>().unwrap();
    let steps = args[3].parse::<usize>().unwrap();
    let temp = args[4].parse::<f64>().unwrap();
    let method = &args[5];
    let wood = args[6].parse::<f64>().unwrap();
    let habit = args[7].parse::<f64>().unwrap();
    let observer = Observers {
        plan: goal,
        front: side,
        wood,
        habit,
    };
    let mut rng = Random(seed);
    let mut g = (0..SLOTS)
        .map(|_| Gene::sample(&mut rng))
        .collect::<Genome>();
    let mut trial = g.clone();
    let mut tree = Vec::with_capacity(SLOTS);
    let mut next = Vec::with_capacity(SLOTS);
    grow(&g, &mut tree);
    let mut draws = 1;
    while !fits(&tree) {
        for gene in &mut g {
            *gene = Gene::sample(&mut rng)
        }
        grow(&g, &mut tree);
        draws += 1;
        assert!(draws < 100000);
    }
    let mut score = measure(&tree, &observer);
    let mut inside = 0;
    emit("start", &tree, score);
    let mut best = tree.clone();
    let mut low = score;
    let mut changes = 0;
    let mut jumps = 0;
    let mut jumped = 0;
    let mut improved = 0;
    let mut valid = 0;
    println!("trace 0 {} {} {}", score, low, tree.len());
    for t in 1..=steps {
        let progress = t as f64 / steps as f64;
        // A fixed address distribution visits large old branches often. It
        // remains symmetric if an ancestor makes the chosen address dormant.
        let fixed = method != "tips" && rng.uniform() < 0.37;
        if method == "sample" {
            for gene in &mut trial {
                *gene = Gene::sample(&mut rng);
            }
        } else {
            trial.copy_from_slice(&g);
            let slot = if fixed {
                let level = rng.pick(TIP);
                let lower = 1 << level;
                if level == 0 {
                    rng.pick(2)
                } else {
                    lower + rng.pick(lower)
                }
            } else {
                tree[rng.pick(tree.len())].slot
            };
            let mode = rng.pick(10);
            alter(&mut trial, slot, mode, &mut rng);
        }
        grow(&trial, &mut next);
        let value = measure(&next, &observer);
        if value.is_finite() {
            inside += 1;
        }
        let jump = tree.len() != next.len();
        jumps += i32::from(jump);
        valid += i32::from((score - value).abs() > 1e-6);
        // Proposals on the uniform tape are symmetric except for the number
        // of eligible addresses. The edited address is active in both trees.
        let hastings = if fixed {
            0.
        } else {
            (tree.len() as f64 / next.len() as f64).ln()
        };
        let temperature = if method == "cool" {
            temp * (27. / temp).powf((1. - progress / 0.71).max(0.))
        } else {
            temp
        };
        let u = rng.uniform().ln();
        let accept = match method.as_str() {
            "sample" => value.is_finite(),
            "climb" => value <= score,
            "tips" | "mh" | "cool" => (score - value) / temperature + hastings > u,
            _ => panic!("unknown rule"),
        };
        if accept {
            changes += 1;
            if jump {
                jumped += 1;
            }
            if value < low {
                low = value;
                best.clone_from(&next);
                improved += 1;
            }
            score = value;
            std::mem::swap(&mut g, &mut trial);
            std::mem::swap(&mut tree, &mut next);
        }
        if t % 500 == 0 || t == steps {
            println!("trace {} {} {} {}", t, score, low, tree.len());
        }
    }
    println!(
        "stats {} {} {} {} {} {} {}",
        changes, jumps, jumped, improved, valid, draws, inside
    );
    emit("end", &tree, score);
    emit("best", &best, low);
}
