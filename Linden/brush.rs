//! Small C ABI for tight loops on C-contiguous arrays[x, y, z].
//! All input dimensions and lifetimes are checked in linden/volume.py.

use std::slice;

mod strata;

type Point = [f32; 3];
fn diff(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: Point, b: Point) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn edge_gap(from: Point, delta: Point, inv: f32) -> f32 {
    let t = (dot(from, delta) * inv).clamp(0., 1.);
    let d = diff(from, [delta[0] * t, delta[1] * t, delta[2] * t]);
    dot(d, d)
}

/// Rasterize an open or folded sheet by distance to its actual triangles.
/// A chart has no preferred projection. In particular the same triangle
/// may go from almost horizontal to vertical with no change of tool.
#[no_mangle]
pub unsafe extern "C" fn cloth(
    data: *mut u8,
    nx: usize,
    ny: usize,
    nz: usize,
    points: *const f32,
    seams: *const u8,
    rows: usize,
    cols: usize,
    r: f32,
) {
    let vol = slice::from_raw_parts_mut(data, nx * ny * nz);
    let p = slice::from_raw_parts(points.cast::<Point>(), rows * cols);
    let ink = slice::from_raw_parts(seams, rows * cols);
    let shape = [nx, ny, nz];
    for i in 1..rows {
        for j in 1..cols {
            let k = i * cols + j;
            let o = k - cols - 1;
            for mid in [o + 1, k - 1] {
                let (a, b, c) = (p[o], p[mid], p[k]);
                let (u, v, w) = (diff(b, a), diff(c, a), diff(c, b));
                let (aa, ab, bb) = (dot(u, u), dot(u, v), dot(v, v));
                let inv = (aa * bb - ab * ab).recip();
                let (au, av, aw) = (
                    aa.max(1.0e-14).recip(),
                    bb.max(1.0e-14).recip(),
                    dot(w, w).max(1.0e-14).recip(),
                );
                let bounds = |d: usize| {
                    let lo = (a[d].min(b[d]).min(c[d]) - r).ceil() as usize;
                    let hi = ((a[d].max(b[d]).max(c[d]) + r).floor() as i32 + 1).max(0) as usize;
                    lo..hi.min(shape[d])
                };
                for x in bounds(0) {
                    for y in bounds(1) {
                        for z in bounds(2) {
                            let at = [x as f32, y as f32, z as f32];
                            let d = diff(at, a);
                            let (l, h) = (dot(d, u), dot(d, v));
                            let s = (l * bb - h * ab) * inv;
                            let t = (h * aa - l * ab) * inv;
                            let distance = if s >= 0. && t >= 0. && s + t <= 1. {
                                dot(d, d) - s * l - t * h
                            } else {
                                edge_gap(d, u, au).min(edge_gap(d, v, av)).min(edge_gap(
                                    diff(at, b),
                                    w,
                                    aw,
                                ))
                            };
                            if distance <= r * r {
                                let id = (x * ny + y) * nz + z;
                                vol[id] = ink[mid];
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Stamp aligned ellipsoids in order. One row is x, y, z, rx, ry, rz, ink.
/// Negative ink means "only on air". A zero ink carves.
#[no_mangle]
pub unsafe extern "C" fn paint(data: *mut u8, n: usize, strokes: *const f32, count: usize) {
    paint_box(data, n, n, n, strokes, count)
}

/// A bridge can be long in one direction and shallow in the other two.
#[no_mangle]
pub unsafe extern "C" fn paint_box(
    data: *mut u8,
    nx: usize,
    ny: usize,
    nz: usize,
    strokes: *const f32,
    count: usize,
) {
    let vol = slice::from_raw_parts_mut(data, nx * ny * nz);
    let brushes = slice::from_raw_parts(strokes, count * 7);
    runs(brushes, nx, ny, nz, |x, y, start, end, ink, empty| {
        let o = (x * ny + y) * nz;
        let row = &mut vol[o + start..o + end];
        if empty {
            for v in row {
                if *v == 0 {
                    *v = ink
                }
            }
        } else {
            row.fill(ink)
        }
    })
}

/// Mark the tiles potentially touched by each ellipsoid. The caller provides
/// storage for exactly those tiles before calling paint_world.
#[no_mangle]
pub unsafe extern "C" fn brush_tiles(mask: *mut u8, n: usize, strokes: *const f32, count: usize) {
    let m = n / 32;
    let used = slice::from_raw_parts_mut(mask, m * m * m);
    for b in slice::from_raw_parts(strokes, count * 7).chunks_exact(7) {
        let range = |k: usize| {
            let r = b[k + 3].max(0.51) + 1.;
            let lo = (b[k] - r).floor() as usize;
            let hi = (b[k] + r).ceil() as usize;
            lo / 32..=(hi / 32).min(m - 1)
        };
        for x in range(0) {
            for y in range(1) {
                for z in range(2) {
                    used[(x * m + y) * m + z] = 1;
                }
            }
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn paint_world(
    tiles: *const *mut u16,
    n: usize,
    strokes: *const f32,
    count: usize,
    bank: u16,
) {
    let m = n / 32;
    let rows = slice::from_raw_parts(tiles, m.pow(3));
    let brushes = slice::from_raw_parts(strokes, count * 7);
    runs(brushes, n, n, n, |x, y, start, end, ink, empty| {
        let key = ((x / 32) * m + y / 32) * m;
        let block = ((x % 32) * 32 + y % 32) * 32;
        let code = if ink == 0 {
            0
        } else {
            (bank << 8) + ink as u16
        };
        let mut z = start;
        while z < end {
            let p = rows[key + z / 32];
            let next = end.min((z / 32 + 1) * 32);
            assert!(!p.is_null());
            let row = slice::from_raw_parts_mut(p.add(block + z % 32), next - z);
            if empty {
                for v in row {
                    if *v == 0 {
                        *v = code
                    }
                }
            } else {
                row.fill(code)
            }
            z = next;
        }
    })
}

fn runs(
    brushes: &[f32],
    nx: usize,
    ny: usize,
    nz: usize,
    mut visit: impl FnMut(usize, usize, usize, usize, u8, bool),
) {
    for b in brushes.chunks_exact(7) {
        let (cx, cy, cz) = (b[0], b[1], b[2]);
        let (rx, ry, rz) = (b[3].max(0.51), b[4].max(0.51), b[5].max(0.51));
        let ink = b[6].abs() as u8;
        let empty = b[6] < 0.;
        for x in (cx - rx).ceil() as usize..=((cx + rx).floor() as usize).min(nx - 1) {
            let q = 1. - ((x as f32 - cx) / rx).powi(2);
            if q < 0. {
                continue;
            }
            let dy = ry * q.sqrt();
            for y in (cy - dy).ceil() as usize..=((cy + dy).floor() as usize).min(ny - 1) {
                let t = q - ((y as f32 - cy) / ry).powi(2);
                if t < 0. {
                    continue;
                }
                let dz = rz * t.sqrt();
                let start = (cz - dz).ceil() as usize;
                let end = (((cz + dz).floor() as i32 + 1).max(0) as usize).min(nz);
                if start >= end {
                    continue;
                }
                visit(x, y, start, end, ink, empty)
            }
        }
    }
}

/// Label the 6-connected components. Return component areas in label order.
/// The flood stays sparse for the thin walls and branches of a cutaway.
#[no_mangle]
pub unsafe extern "C" fn components(data: *const u8, n: usize, labels: *mut u32) -> u32 {
    let len = n.pow(3);
    let vol = slice::from_raw_parts(data, len);
    let id = slice::from_raw_parts_mut(labels, len);
    let mut flood = Vec::<usize>::new();
    let mut label = 0u32;
    for start in 0..len {
        if vol[start] == 0 || id[start] != 0 {
            continue;
        }
        label += 1;
        id[start] = label;
        flood.push(start);
        while let Some(i) = flood.pop() {
            let mut push = |a: usize| {
                if vol[a] != 0 && id[a] == 0 {
                    id[a] = label;
                    flood.push(a);
                }
            };
            let z = i % n;
            let y = i / n % n;
            if z > 0 {
                push(i - 1)
            }
            if z + 1 < n {
                push(i + 1)
            }
            if y > 0 {
                push(i - n)
            }
            if y + 1 < n {
                push(i + n)
            }
            if i >= n * n {
                push(i - n * n)
            }
            if i + n * n < len {
                push(i + n * n)
            }
        }
    }
    label
}

/// Flood the actual volume with an upright capsule's conservative cylinder.
/// Every sample under the disk must have a foothold. Raising the whole disk
/// onto its highest support gives room for stair risers at either foot.
/// Output pairs are (flat voxel address, parent queue index) in BFS order.
#[no_mangle]
pub unsafe extern "C" fn footsteps(
    data: *const u8,
    n: usize,
    ink: *const u8,
    start: usize,
    radius: usize,
    height: usize,
    step: usize,
    drop: usize,
    output: *mut u64,
    capacity: usize,
) -> usize {
    let solid = slice::from_raw_parts(data, n.pow(3));
    let floor = slice::from_raw_parts(ink, 256);
    let queue = slice::from_raw_parts_mut(output.cast::<[u64; 2]>(), capacity);
    travel(
        |i| solid[i],
        n,
        floor,
        start,
        radius,
        height,
        step,
        drop,
        queue,
    )
}

/// The Python caller owns the 32 cubed tiles until this call returns.
/// A zero address denotes an empty tile. High palette bytes never change
/// the meaning of floor and obstruction materials.
#[no_mangle]
pub unsafe extern "C" fn streets(
    tiles: *const *const u16,
    n: usize,
    ink: *const u8,
    start: usize,
    radius: usize,
    height: usize,
    step: usize,
    drop: usize,
    output: *mut u64,
    capacity: usize,
) -> usize {
    let m = n / 32;
    let table = slice::from_raw_parts(tiles, m.pow(3));
    let floor = slice::from_raw_parts(ink, 256);
    let queue = slice::from_raw_parts_mut(output.cast::<[u64; 2]>(), capacity);
    let sample = |i: usize| {
        let (x, y, z) = (i / n / n, i / n % n, i % n);
        let tile = table[((x / 32) * m + y / 32) * m + z / 32];
        if tile.is_null() {
            0
        } else {
            *tile.add((x % 32) * 1024 + (y % 32) * 32 + z % 32) as u8
        }
    };
    travel(sample, n, floor, start, radius, height, step, drop, queue)
}

/// Connected regions in a sparse city or a vehicle. Each column is one
/// word of 32 bits. One flood step consumes a complete vertical run and
/// sends its interval to the four sideways neighbours. The empty border
/// in the table prevents wrapping at world faces.
#[no_mangle]
pub unsafe extern "C" fn regions(
    tiles: *const *const u16,
    n: usize,
    filter: *const u8,
    output: *mut u64,
    capacity: usize,
) -> usize {
    let m = n / 32;
    let pitch = m + 2;
    let table = slice::from_raw_parts(tiles, m.pow(3));
    let permit = slice::from_raw_parts(filter, 256);
    let result = slice::from_raw_parts_mut(output.cast::<[u64; 6]>(), capacity);
    let mut offset = vec![0usize; pitch.pow(3)];
    let mut columns = vec![0u32; 1024];
    let mut active = vec![];
    for (i, &p) in table.iter().enumerate() {
        if p.is_null() {
            continue;
        }
        let block = ((i / m / m + 1) * pitch + i / m % m + 1) * pitch + i % m + 1;
        offset[block] = columns.len();
        active.push(block);
        for cells in slice::from_raw_parts(p, 32768).chunks_exact(32) {
            let mut mask = 0;
            for (k, &v) in cells.iter().enumerate() {
                mask |= (permit[v as u8 as usize] as u32) << k;
            }
            columns.push(mask);
        }
    }
    let mut flood = Vec::new();
    let mut count = 0;
    let base = |b: usize| (b % pitch - 1) * 32;
    for block in active {
        for i in 0..1024 {
            let addr = offset[block] + i;
            while columns[addr] != 0 {
                let start = columns[addr].trailing_zeros();
                let mut size = 0;
                let (mut lo, mut hi) = (n, 0);
                flood.push((block, i, 1u32 << start));
                while let Some((b, j, mask)) = flood.pop() {
                    let cell = offset[b] + j;
                    while columns[cell] & mask != 0 {
                        let bits = columns[cell];
                        let k = (bits & mask).trailing_zeros();
                        let bottom = k + 1 - (bits << (31 - k)).leading_ones();
                        let top = k + (bits >> k).trailing_ones();
                        let strip = ((1u64 << top) - (1u64 << bottom)) as u32;
                        columns[cell] &= !strip;
                        lo = lo.min(base(b) + bottom as usize);
                        hi = hi.max(base(b) + top as usize - 1);
                        size += u64::from(top - bottom);
                        let mut check = |q: usize, r: usize, h: u32| {
                            let hit = columns[offset[q] + r] & h;
                            if hit != 0 {
                                flood.push((q, r, hit));
                            }
                        };
                        if j < 32 {
                            check(b - pitch * pitch, j + 992, strip);
                        } else {
                            check(b, j - 32, strip);
                        }
                        if j >= 992 {
                            check(b + pitch * pitch, j - 992, strip);
                        } else {
                            check(b, j + 32, strip);
                        }
                        if j % 32 == 0 {
                            check(b - pitch, j + 31, strip);
                        } else {
                            check(b, j - 1, strip);
                        }
                        if j % 32 == 31 {
                            check(b + pitch, j - 31, strip);
                        } else {
                            check(b, j + 1, strip);
                        }
                        if bottom == 0 {
                            check(b - 1, j, 1 << 31);
                        }
                        if top == 32 {
                            check(b + 1, j, 1);
                        }
                    }
                }
                if count < capacity {
                    let x = base(block / pitch / pitch) + i / 32;
                    let y = base(block / pitch) + i % 32;
                    let z = base(block) + start as usize;
                    result[count] = [size, x as u64, y as u64, z as u64, lo as u64, hi as u64];
                }
                count += 1;
            }
        }
    }
    count
}

fn travel(
    solid: impl Fn(usize) -> u8,
    n: usize,
    floor: &[u8],
    start: usize,
    radius: usize,
    height: usize,
    step: usize,
    drop: usize,
    queue: &mut [[u64; 2]],
) -> usize {
    use std::collections::HashSet;
    let size = n.pow(3);
    let capacity = queue.len();
    if start >= size || radius == 0 || radius * 2 + 1 >= n || capacity == 0 {
        return 0;
    }
    let r = radius as isize;
    let mut footprint = Vec::new();
    for x in -r..=r {
        for y in -r..=r {
            if x * x + y * y <= r * r {
                footprint.push((x * n as isize + y) * n as isize);
            }
        }
    }
    let settle = |at: usize| -> Option<usize> {
        let (x, y, z) = (at / n / n, at / n % n, at % n);
        if x < radius
            || x + radius >= n
            || y < radius
            || y + radius >= n
            || z < drop + step
            || z + step + height >= n
        {
            return None;
        }
        let high = at + step;
        let mut bottom = high;
        let mut top = at - step - drop;
        for &i in &footprint {
            let mut f = high;
            while solid(f.wrapping_add_signed(i)) == 0 {
                if f <= (at - step - drop).max(top.saturating_sub(drop)) {
                    return None;
                }
                f -= 1;
            }
            if floor[solid(f.wrapping_add_signed(i)) as usize] == 0 {
                return None;
            }
            bottom = bottom.min(f);
            top = top.max(f);
            if bottom + drop < top {
                return None;
            }
        }
        if top < at - step {
            return None;
        }
        // The head also has to clear the upper end of a step when descending.
        for &i in &footprint {
            let a = high.wrapping_add_signed(i);
            let b = top.max(at).wrapping_add_signed(i) + height;
            if b > a && (a + 1..=b).any(|v| solid(v) != 0) {
                return None;
            }
        }
        Some(top)
    };
    let Some(first) = settle(start) else { return 0 };
    let mut seen = HashSet::from([first]);
    queue[0] = [first as u64, 0];
    let mut len = 1;
    let mut k = 0;
    while k < len {
        let i = queue[k][0] as usize;
        for adjacent in [i.wrapping_sub(n * n), i + n * n, i.wrapping_sub(n), i + n] {
            if adjacent >= size || seen.contains(&adjacent) {
                continue;
            }
            if let Some(next) = settle(adjacent) {
                if !seen.insert(next) {
                    continue;
                }
                // Check clearance through the vertical part of an upward step.
                if next > adjacent
                    && footprint.iter().any(|&j| {
                        let c = i.wrapping_add_signed(j) + height;
                        (c + 1..=c + next - adjacent).any(|v| solid(v) != 0)
                    })
                {
                    seen.remove(&next);
                    continue;
                }
                if len == capacity {
                    return capacity + 1;
                }
                queue[len] = [next as u64, k as u64];
                len += 1;
            }
        }
        k += 1;
    }
    len
}
