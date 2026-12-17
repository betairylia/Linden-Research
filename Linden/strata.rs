//! Sample a bedded and jointed cliff on the visible side of each geological column.
//! The drawing grid is independent of bedding thickness or joint spacing.
use std::{collections::VecDeque, slice};

#[derive(Clone, Copy)]
struct Layer {
    index: u32,
    seam: f32,
    strength: f32,
}

fn blend(mut v: u32) -> u32 {
    v ^= v >> 16;
    v = v.wrapping_mul(0x7feb352d);
    v ^= v >> 15;
    v = v.wrapping_mul(0x846ca68b);
    v ^ (v >> 16)
}

fn unit(v: u32) -> f32 {
    (blend(v) >> 8) as f32 * (1.0 / 16777216.0)
}

fn layer(position: f32, spacing: f32, seed: u32) -> Layer {
    let u = position / spacing;
    let mut frac = u - u.floor();
    let mut i = (u.floor() as i32 as u32).wrapping_add(seed);
    let split = |k| (unit(k) - 0.5) * 0.67;
    let mut low = split(i);
    let mut high = 1.0 + split(i.wrapping_add(1));
    if frac < low {
        i = i.wrapping_sub(1);
        high = low + 1.0;
        low = split(i);
        frac += 1.;
    } else if frac >= high {
        i = i.wrapping_add(1);
        low = high - 1.;
        high = 1. + split(i.wrapping_add(1));
        frac -= 1.;
    }
    Layer {
        index: i,
        seam: spacing * (frac - low).min(high - frac),
        strength: unit(i ^ 0x893b21d1),
    }
}

fn bell(x: f32) -> f32 {
    let t = (1. - x * x).max(0.);
    t * t
}

#[repr(C)]
struct Column {
    height: f32, // nominal top
    margin: f32, // horizontal distance inside the coastline
    base: f32,   // how much to respect a root or foundation
    across: f32, // coordinates perpendicular to joint families
    strike: f32,
    dip: f32,       // vertical phase of sedimentary layers
    surf: f32,      // wave exposure
    noise: f32,     // small-scale fault warping
    passage: f32,   // horizontal distance to the boat track
    span: f32,      // half-width of the opening above water
    ceiling: f32,   // cave crown above the sea
    influence: f32, // lengthwise mask
}

#[repr(C)]
struct Parameters {
    seed: u32,
    tide: f32,
    beds: f32,
    along: f32,
    across: f32,
    shear_a: f32,
    shear_b: f32,
    relief: f32,
    scour: f32,
    tunnel: f32,
    simultaneous: f32,
}

fn carve(out: &mut [u8], c: &Column, p: &Parameters) {
    if c.margin < -50. || c.height < 0. {
        return;
    }
    let crust = (1. - c.base) * p.relief;
    let fracture = blend(p.seed);
    let bed_seed = fracture ^ 0xac74b1e1;
    let maximum = ((c.height + 14.0).ceil() as usize).min(out.len());
    let cutoff = (c.height - 13.).floor() as usize;
    let smooth = c.margin >= 41. && !(c.passage < c.span + 17. && c.influence > 0.);
    for (k, ink) in out.iter_mut().enumerate().take(maximum) {
        if smooth && k < cutoff {
            *ink = 144;
            continue;
        }
        let z = k as f32;
        let level = z - p.tide;
        let a = layer(c.across - z * p.shear_a, p.along, fracture);
        let b = layer(c.strike - z * p.shear_b, p.across, fracture ^ 0x1ada3f79);
        let h = layer(z - c.dip, p.beds, bed_seed);
        let cell = blend(a.index).wrapping_add(blend(b.index ^ 0x3c504012));
        let face = unit(cell ^ h.index) - 0.5;
        let strength = 0.71 * h.strength + 0.29 * unit(cell);
        let joint = a.seam.min(b.seam);
        let chip = 0.24 * c.noise + 0.86 * face;
        let seam = bell(joint * 0.48) * (6.2 - 2.6 * strength)
            + bell(h.seam * 0.59) * (2.65 + 1.4 * a.strength);
        let top =
            c.height + crust * ((unit(cell) - 0.5) * 9.7 + 2.9 * face - 2.67 * bell(joint * 0.54));
        if z > top {
            continue;
        }
        let sea_cut = p.scour
            * c.surf
            * (1.62 - strength)
            * (17.3 * bell((level - 7.4) / 18.) + 3.5 * bell((level - 22.) / 33.));
        let apron = 14. * (-level / 12.).clamp(0., 1.) + 7. * bell((level + 6.) / 14.);
        let face_offset = crust * (face * 14.8 + (strength - 0.47) * 9.4 - seam + chip);
        let rim = c.margin + apron + face_offset - sea_cut * (1. - c.base);
        // The surf rounds the bottom of a cliff. Fractures remain visible above it.
        let rim_loss = 6. * bell((top - z) / 11.) + (z / (top + 2.)) * 3.4;
        if rim < rim_loss {
            continue;
        }
        if c.passage < c.span + 17. && c.influence > 0. && p.tunnel > 0. {
            let u = c.passage / c.span.max(2.);
            let v = ((level - 4.) / c.ceiling.max(2.)).max(0.);
            let cut = 1. - u * u - v * v + 0.09 * (1. - strength) + 0.046 * chip + 0.018 * seam;
            if cut * p.tunnel > 1. - c.influence * p.tunnel {
                continue;
            }
        }
        let tone = (142.45 + strength * 3.8 + face * 1.45
            - 1.5 * bell(joint / 1.62)
            - 1.4 * bell(h.seam / 1.41)
            - 1.32 * bell((level - 1.) / 8.)
            + 0.21 * c.noise)
            .clamp(140., 148.);
        *ink = tone.round() as u8;
    }
}

/// Restore detached shore fragments to the first available ledge. An
/// isolated cave flake cannot hang in the air after its support disappears.
fn settle(
    volume: &mut [u8],
    ny: usize,
    nz: usize,
    simultaneous: bool,
    record: &mut [[u64; 2]],
) -> [u64; 4] {
    let mut queue = VecDeque::new();
    for p in (0..volume.len()).step_by(nz) {
        if volume[p] >= 128 {
            volume[p] -= 128;
            queue.push_back(p);
        }
    }
    let stride = ny * nz;
    let volume_len = volume.len();
    let neighbours = |k: usize| {
        let z = k % nz;
        let y = k % stride;
        [
            if k >= stride { k - stride } else { k },
            if k + stride < volume_len {
                k + stride
            } else {
                k
            },
            if y >= nz { k - nz } else { k },
            if y + nz < stride { k + nz } else { k },
            if z > 0 { k - 1 } else { k },
            if z + 1 < nz { k + 1 } else { k },
        ]
    };
    while let Some(k) = queue.pop_front() {
        for j in neighbours(k) {
            if volume[j] >= 128 {
                volume[j] -= 128;
                queue.push_back(j);
            }
        }
    }
    let mut components = Vec::new();
    for at in 0..volume.len() {
        if volume[at] < 128 {
            continue;
        }
        let mut group = Vec::new();
        group.push((at, volume[at] - 128));
        volume[at] = 0;
        queue.push_back(at);
        let mut bottom = at % nz;
        while let Some(k) = queue.pop_front() {
            for j in neighbours(k) {
                if volume[j] >= 128 {
                    bottom = bottom.min(j % nz);
                    group.push((j, volume[j] - 128));
                    volume[j] = 0;
                    queue.push_back(j);
                }
            }
        }
        components.push((bottom, group));
    }
    let mut totals = [components.len() as u64, 0, 0, 0];
    let mut sequence = 0;
    let mut offset = 0;
    let mut place = |cells: &mut [u8], group: &[(usize, u8)], d: usize| {
        sequence += 1;
        let n = group.len() as u64;
        totals[1] += n;
        totals[2] = totals[2].max(n);
        for &(i, c) in group {
            if cells[i - d] != 0 {
                totals[3] += 1;
                continue;
            }
            cells[i - d] = c;
            if let Some(entry) = record.get_mut(offset) {
                *entry = [(i - d) as u64, sequence];
            }
            offset += 1;
        }
    };
    if simultaneous {
        // All free clasts translate together. Once one has landed,
        // another immediately above it can land at the very same step.
        // Solve that closure before lowering the remaining groups.
        let mut d = 0;
        while !components.is_empty() {
            let old = components.len();
            components.retain(|(height, group)| {
                if *height == d || group.iter().any(|&(i, _)| volume[i - d - 1] != 0) {
                    place(volume, group, d);
                    false
                } else {
                    true
                }
            });
            if components.len() == old {
                d += 1;
            }
        }
    } else {
        // Retained control. A lower clast's overhang can settle into
        // the original position of a second, not-yet-processed clast.
        components.sort_by_key(|q| q.0);
        for (height, group) in components {
            let mut d = 0;
            while d < height && group.iter().all(|&(i, _)| volume[i - d - 1] == 0) {
                d += 1;
            }
            place(volume, &group, d);
        }
    }
    for c in volume.iter_mut() {
        if *c > 0 {
            *c += 128;
        }
    }
    totals
}

#[no_mangle]
pub unsafe extern "C" fn geology(
    out: *mut u8,
    nx: usize,
    ny: usize,
    nz: usize,
    columns: *const f32,
    parameters: *const f32,
    result: *mut u64,
    record: *mut [u64; 2],
    capacity: usize,
) {
    let volume = slice::from_raw_parts_mut(out, nx * ny * nz);
    let field = slice::from_raw_parts(columns as *const Column, nx * ny);
    let settings = &*(parameters as *const Parameters);
    for (p, c) in volume.chunks_exact_mut(nz).zip(field) {
        carve(p, c, settings);
    }
    let log = slice::from_raw_parts_mut(record, capacity);
    let summary = settle(volume, ny, nz, settings.simultaneous > 0., log);
    slice::from_raw_parts_mut(result, 4).copy_from_slice(&summary);
}
