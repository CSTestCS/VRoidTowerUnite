//! Stacked surfaces (skin under a sleeve under a jacket).
//!
//! VRoid keeps layers well under a millimetre apart, so as soon as joints bend, or a game
//! rounds something, the inner one pokes through. Inner surface that is always covered by a
//! layer moving with it can't be seen anyway, so it is removed instead of being allowed to clip.
use crate::render::{self, Scene, View, texel};
use crate::vrm::{Alpha, Vrm};
use glam::{DVec3, IVec3};
use image::RgbaImage;
use std::collections::{HashMap, HashSet};

/// How far out a covering layer may be, in cm.
const REACH: f64 = 2.5;
/// How far the inner layer may already stick out where layers cross, in cm.
const CROSSED: f64 = 0.8;
/// Covered surface this close to a hem or opening is kept, in cm: a little under tight
/// clothes, more under loose ones because one can look further in.
fn margin(gap: f64) -> f64 {
    1.2 + 3.0 * gap.max(0.0)
}
/// Side of the cells used to look up openings; nothing looks further than one cell.
const OPEN_CELL: f64 = 1.2 + 3.0 * REACH;
/// Share of the overlap in which one piece has to be the inner one to count as "under" the other.
const DOMINANT: f64 = 0.85;
/// Share of the skin weights that two layers need in common to count as moving together.
/// Layers that clip often share only about half: that mismatch is what pulls them apart.
const TOGETHER: f64 = 0.4;
/// Covered surface that has to stay is tucked in until it is this far below the cover, in cm.
const CLEARANCE: f64 = 0.5;
const SPACING: f64 = 0.7;
const CELL: f64 = 2.0;

pub struct Surface<'a> {
    pub pos: &'a [DVec3],
    pub normal: &'a [DVec3],
    pub uv: &'a [[f32; 2]],
    pub weights: &'a [Vec<(usize, f64)>],
    /// Source material per vertex.
    pub mat: &'a [usize],
    pub tris: &'a [[u32; 3]],
    /// Vertices to leave alone (the face and everything on the head).
    pub keep: &'a [bool],
    /// Per source material: made see-through by the user, so it hides nothing.
    pub clear: &'a [bool],
}

pub struct Layers {
    /// Per triangle: always hidden, safe to drop.
    pub hidden: Vec<bool>,
    /// Per vertex: how to move it so that it keeps clear of the layer above. Zero for anything visible.
    pub tuck: Vec<DVec3>,
    /// Per vertex: lies directly under or over another layer.
    pub stacked: Vec<bool>,
    /// Per vertex: still does once the hidden surface is gone.
    pub touching: Vec<bool>,
}

struct Sample {
    tri: usize,
    pos: DVec3,
    /// Covering triangle and its distance along the normal (negative: this layer sticks out).
    hits: Vec<(usize, f64)>,
    /// See-through layers right next to it.
    veils: Vec<usize>,
}

fn cell(p: DVec3) -> IVec3 {
    (p / CELL).floor().as_ivec3()
}

/// Connected pieces: triangles sharing corner positions and a material.
fn pieces(m: &Surface) -> Vec<usize> {
    let mut parent: Vec<usize> = Vec::new();
    let mut at: HashMap<([i64; 3], usize), usize> = HashMap::new();
    fn root(p: &mut [usize], mut i: usize) -> usize {
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    let ids: Vec<[usize; 3]> = m
        .tris
        .iter()
        .map(|t| {
            t.map(|i| {
                let i = i as usize;
                *at.entry(((m.pos[i] * 1e3).to_array().map(|c| c.round() as i64), m.mat[i])).or_insert_with(|| {
                    parent.push(parent.len());
                    parent.len() - 1
                })
            })
        })
        .collect();
    for t in &ids {
        for k in [1, 2] {
            let (a, b) = (root(&mut parent, t[0]), root(&mut parent, t[k]));
            parent[b] = a;
        }
    }
    ids.iter().map(|t| root(&mut parent, t[0])).collect()
}

/// Weights shared by point `a` of triangle `s` and point `b` of triangle `t`.
fn shared(m: &Surface, s: &[u32; 3], a: DVec3, t: &[u32; 3], b: DVec3) -> f64 {
    let mix = |t: &[u32; 3], w: DVec3| {
        let mut out: Vec<(usize, f64)> = Vec::with_capacity(8);
        for k in 0..3 {
            for &(bone, x) in &m.weights[t[k] as usize] {
                match out.iter_mut().find(|o| o.0 == bone) {
                    Some(o) => o.1 += x * w[k],
                    None => out.push((bone, x * w[k])),
                }
            }
        }
        out
    };
    let q = mix(t, b);
    mix(s, a).iter().map(|x| q.iter().find(|y| y.0 == x.0).map_or(0.0, |y| y.1.min(x.1))).sum()
}

/// Closest point of a triangle, with its barycentric coordinates.
fn closest(c: &[DVec3; 3], p: DVec3) -> (DVec3, DVec3) {
    let f = (c[1] - c[0]).cross(c[2] - c[0]);
    let l = f.length_squared().max(1e-18);
    let v = DVec3::new((c[2] - c[1]).cross(p - c[1]).dot(f), (c[0] - c[2]).cross(p - c[2]).dot(f), (c[1] - c[0]).cross(p - c[0]).dot(f)) / l;
    if v.min_element() >= 0.0 {
        return (c[0] * v.x + c[1] * v.y + c[2] * v.z, v);
    }
    let mut best = (f64::MAX, DVec3::ZERO, DVec3::X);
    for k in 0..3 {
        let (a, b) = (c[k], c[(k + 1) % 3]);
        let t = ((p - a).dot(b - a) / (b - a).length_squared().max(1e-18)).clamp(0.0, 1.0);
        let q = a.lerp(b, t);
        if q.distance_squared(p) < best.0 {
            let mut v = DVec3::ZERO;
            v[k] = 1.0 - t;
            v[(k + 1) % 3] = t;
            best = (q.distance_squared(p), q, v);
        }
    }
    (best.1, best.2)
}

/// Small copies of the avatar's textures, good enough to tell solid from cut out. One extra
/// solid entry at the end stands for "no material".
/// Materials marked in `clear` come out invisible.
pub fn masks(vrm: &Vrm, clear: &[bool]) -> (Vec<RgbaImage>, Vec<f32>) {
    let blank = RgbaImage::from_pixel(1, 1, image::Rgba([255; 4]));
    let images: Vec<RgbaImage> = vrm
        .materials
        .iter()
        .map(|x| match x.base_image.and_then(|i| vrm.images[i].as_ref()) {
            Some(i) if x.alpha != Alpha::Opaque => image::imageops::thumbnail(i, 512.min(i.width()), 512.min(i.height())),
            _ => blank.clone(),
        })
        .chain([blank.clone()])
        .collect();
    let cutoff: Vec<f32> = vrm.materials.iter().enumerate().map(|(i, x)| if clear.get(i) == Some(&true) { 2.0 } else if x.alpha == Alpha::Blend { 0.05 } else { x.cutoff.min(0.99) }).chain([0.0]).collect();
    (images, cutoff)
}

/// Looks at the avatar from all around, with and without the hidden parts. Where leaving
/// something out opens a view deeper into the model (rather than onto the layer that covers
/// it), it is needed after all.
fn reveal(vrm: &Vrm, m: &Surface, piece: &[usize], hidden: &mut [bool]) {
    let (images, cutoff) = masks(vrm, m.clear);
    let mat_of = |t: &[u32; 3]| m.mat[t[0] as usize].min(vrm.materials.len());
    let all: Vec<usize> = m.tris.iter().map(mat_of).collect();
    let kept_ids: Vec<usize> = (0..m.tris.len()).filter(|&t| !hidden[t]).collect();
    let kept: Vec<[u32; 3]> = kept_ids.iter().map(|&t| m.tris[t]).collect();
    let kept_mat: Vec<usize> = kept.iter().map(mat_of).collect();
    let (lo, hi) = render::bounds(m.pos);
    let gone: &[bool] = hidden;
    let look = |(yaw, pitch): (f64, f64)| -> Vec<usize> {
        let v = View { rot: render::view_rot(yaw, pitch), center: (lo + hi) / 2.0, px_per_cm: 900.0 / (hi - lo).length(), w: 900, h: 900 };
        let depth = |t: &[u32; 3], b: DVec3| (0..3).map(|k| v.rot.row(2).dot(m.pos[t[k] as usize]) * b[k]).sum::<f64>();
        let mut front = vec![(usize::MAX, 0.0); v.w * v.h];
        let full = Scene { pos: m.pos, uv: m.uv, tris: m.tris, mat: &all, textures: &images, cutoff: &cutoff };
        render::rasterise(&full, &v, |_| false, |px, t, _, b| front[px] = (t, depth(&m.tris[t], b)));
        let mut behind = vec![f64::MIN; v.w * v.h];
        let rest = Scene { pos: m.pos, uv: m.uv, tris: &kept, mat: &kept_mat, textures: &images, cutoff: &cutoff };
        render::rasterise(&rest, &v, |_| false, |px, t, _, b| behind[px] = depth(&kept[t], b));
        (0..front.len()).filter(|&i| front[i].0 != usize::MAX && gone[front[i].0] && behind[i] < front[i].1 - 1.5).map(|i| front[i].0).collect()
    };
    let views: Vec<(f64, f64)> =
        [-65f64, -30.0, 0.0, 30.0, 65.0].iter().flat_map(|p| (0..12).map(move |y| ((y as f64 * 30.0 + p / 2.0).to_radians(), p.to_radians()))).collect();
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(8);
    let needed: HashSet<usize> = std::thread::scope(|sc| {
        let jobs: Vec<_> = views
            .chunks(views.len().div_ceil(threads))
            .map(|vs| {
                let look = &look;
                sc.spawn(move || vs.iter().flat_map(|v| look(*v)).collect::<HashSet<_>>())
            })
            .collect();
        jobs.into_iter().flat_map(|j| j.join().unwrap()).collect()
    });
    // Bring back a little around it too, for the angles in between.
    let mid = |t: usize| m.tris[t].iter().map(|&i| m.pos[i as usize]).sum::<DVec3>() / 3.0;
    let back: Vec<usize> = (0..m.tris.len())
        .filter(|&t| hidden[t] && needed.iter().any(|&n| piece[n] == piece[t] && mid(n).distance_squared(mid(t)) < 4.0))
        .collect();
    back.into_iter().for_each(|t| hidden[t] = false);
}

pub fn find(vrm: &Vrm, m: &Surface) -> Layers {
    let n = m.tris.len();
    let piece = pieces(m);
    let corners = |t: usize| m.tris[t].map(|i| m.pos[i as usize]);
    let mut grid: HashMap<IVec3, Vec<usize>> = HashMap::new();
    let skip: Vec<bool> = m.tris.iter().map(|t| t.iter().any(|&i| m.keep[i as usize])).collect();
    for t in (0..n).filter(|&t| !skip[t]) {
        let q = corners(t);
        let (lo, hi) = (cell(q[0].min(q[1]).min(q[2]) - REACH), cell(q[0].max(q[1]).max(q[2]) + REACH));
        // Nonsense coordinates in a damaged file would fill memory; such triangles just cover nothing.
        if !q.iter().all(|p| p.is_finite()) || (hi - lo).max_element() > 200 {
            continue;
        }
        for x in lo.x..=hi.x {
            for y in lo.y..=hi.y {
                for z in lo.z..=hi.z {
                    grid.entry(IVec3::new(x, y, z)).or_default().push(t);
                }
            }
        }
    }
    let solid = |t: usize, w: DVec3| {
        let tri = m.tris[t].map(|i| i as usize);
        let Some(mat) = vrm.materials.get(m.mat[tri[0]]) else { return true };
        let limit = match mat.alpha {
            Alpha::Opaque => return true,
            Alpha::Blend => return false,
            Alpha::Mask => mat.cutoff,
        };
        let Some(img) = mat.base_image.and_then(|i| vrm.images[i].as_ref()) else { return true };
        let uv = [0, 1].map(|k| (0..3).map(|c| m.uv[tri[c]][k] * w[c] as f32).sum::<f32>());
        texel(img, uv)[3] as f32 / 255.0 * mat.color[3] >= limit
    };
    let bary = |c: &[DVec3; 3], f: DVec3, h: DVec3| {
        DVec3::new((c[2] - c[1]).cross(h - c[1]).dot(f), (c[0] - c[2]).cross(h - c[2]).dot(f), (c[1] - c[0]).cross(h - c[0]).dot(f)) / f.length_squared()
    };
    let clear = |t: usize| m.clear.get(m.mat[m.tris[t][0] as usize]) == Some(&true);
    let look = |t: usize, out: &mut Vec<Sample>| {
        let tri = m.tris[t].map(|i| i as usize);
        let q = corners(t);
        let edge = q[0].distance(q[1]).max(q[1].distance(q[2])).max(q[2].distance(q[0]));
        let steps = ((edge / SPACING).ceil() as usize).clamp(1, 12);
        for a in 0..=steps {
            for b in 0..=steps - a {
                let w = DVec3::new(a as f64, b as f64, (steps - a - b) as f64) / steps as f64;
                let w = w * 0.98 + DVec3::splat(0.02 / 3.0);
                let p = q[0] * w.x + q[1] * w.y + q[2] * w.z;
                let nrm = (m.normal[tri[0]] * w.x + m.normal[tri[1]] * w.y + m.normal[tri[2]] * w.z).normalize_or_zero();
                let (mut hits, mut veils) = (Vec::new(), Vec::new());
                let around = grid.get(&cell(p)).map_or(&[][..], |v| v);
                for &o in around.iter().filter(|&&o| piece[o] != piece[t]) {
                    let c = corners(o);
                    let f = (c[1] - c[0]).cross(c[2] - c[0]);
                    let (len, d) = (f.length(), f.dot(nrm));
                    if d <= 0.3 * len || len < 1e-9 {
                        continue;
                    }
                    let s = (c[0] - p).dot(f) / d;
                    if !(-CROSSED..=REACH).contains(&s) {
                        continue;
                    }
                    let h = p + nrm * s;
                    let v = bary(&c, f, h);
                    if v.min_element() >= -1e-3 && solid(o, v) && shared(m, &m.tris[t], w, &m.tris[o], v) >= TOGETHER {
                        if !clear(o) {
                            hits.push((o, s));
                        } else if s.abs() < 1.0 {
                            veils.push(o);
                        }
                    }
                }
                if hits.is_empty() {
                    // In creases the cloth can be right there without the normal ever meeting it.
                    let mut best = CROSSED;
                    for &o in around.iter().filter(|&&o| piece[o] != piece[t]) {
                        let c = corners(o);
                        let f = (c[1] - c[0]).cross(c[2] - c[0]);
                        let len = f.length();
                        if f.dot(nrm) <= 0.0 || len < 1e-9 || (c[0] - p).dot(f).abs() > best * len {
                            continue;
                        }
                        let (q, v) = closest(&c, p);
                        let gap = q.distance(p);
                        let up = (q - p).dot(f);
                        // Straight above or below the cloth, not beside its hem.
                        if gap < best && !clear(o) && up.abs() >= 0.6 * gap * len && solid(o, v) && shared(m, &m.tris[t], w, &m.tris[o], v) >= TOGETHER {
                            best = gap;
                            hits = vec![(o, if up < 0.0 { -gap } else { gap })];
                        }
                    }
                }
                out.push(Sample { tri: t, pos: p, hits, veils });
            }
        }
    };
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(8);
    let all: Vec<usize> = (0..n).filter(|&t| !skip[t]).collect();
    let samples: Vec<Sample> = std::thread::scope(|sc| {
        let jobs: Vec<_> = all
            .chunks(all.len().div_ceil(threads).max(1))
            .map(|ts| {
                let look = &look;
                sc.spawn(move || {
                    let mut out = Vec::new();
                    ts.iter().for_each(|&t| look(t, &mut out));
                    out
                })
            })
            .collect();
        jobs.into_iter().flat_map(|j| j.join().unwrap()).collect()
    });

    // Which piece is under which? Votes from both sides, so the answer can't be "each other".
    let mut votes: HashMap<(usize, usize), f64> = HashMap::new();
    for s in &samples {
        for &(o, d) in &s.hits {
            let (a, b) = (piece[s.tri], piece[o]);
            *votes.entry(if d > 0.0 { (a, b) } else { (b, a) }).or_default() += 1.0;
        }
    }
    let under = |a: usize, b: usize| {
        let (x, y) = (votes.get(&(a, b)).copied().unwrap_or(0.0), votes.get(&(b, a)).copied().unwrap_or(0.0));
        x > 0.0 && x / (x + y) >= DOMINANT
    };

    let mut stacked = vec![false; m.pos.len()];
    for s in &samples {
        for &(o, d) in &s.hits {
            if d.abs() < 1.0 {
                m.tris[s.tri].iter().chain(&m.tris[o]).for_each(|&i| stacked[i as usize] = true);
            }
        }
    }

    for s in &samples {
        for &o in &s.veils {
            m.tris[s.tri].iter().chain(&m.tris[o]).for_each(|&i| stacked[i as usize] = true);
        }
    }

    // Hidden: every point is covered, and so is everything within the margin around it.
    let covers: Vec<Vec<(usize, f64)>> =
        samples.iter().map(|s| s.hits.iter().filter(|h| under(piece[s.tri], piece[h.0])).copied().collect()).collect();
    let mut open: HashMap<(usize, IVec3), Vec<DVec3>> = HashMap::new();
    for (s, c) in samples.iter().zip(&covers) {
        if c.is_empty() {
            open.entry((piece[s.tri], (s.pos / OPEN_CELL).floor().as_ivec3())).or_default().push(s.pos);
        }
    }
    let mut hidden: Vec<bool> = skip.iter().map(|s| !s).collect();
    for (s, c) in samples.iter().zip(&covers) {
        if !hidden[s.tri] {
            continue;
        }
        let k = (s.pos / OPEN_CELL).floor().as_ivec3();
        let reach = margin(c.iter().map(|h| h.1).fold(REACH, f64::min)).powi(2);
        let near_open = || {
            (0..27).any(|i| {
                let k = k + IVec3::new(i % 3 - 1, i / 3 % 3 - 1, i / 9 - 1);
                open.get(&(piece[s.tri], k)).is_some_and(|v| v.iter().any(|p| p.distance_squared(s.pos) < reach))
            })
        };
        if c.is_empty() || near_open() {
            hidden[s.tri] = false;
        }
    }
    // Something that stays has to do the covering.
    loop {
        let bare: Vec<usize> = samples.iter().zip(&covers).filter(|(s, c)| hidden[s.tri] && c.iter().all(|h| hidden[h.0])).map(|x| x.0.tri).collect();
        if bare.is_empty() {
            break;
        }
        bare.into_iter().for_each(|t| hidden[t] = false);
    }
    if hidden.contains(&true) {
        reveal(vrm, m, &piece, &mut hidden);
    }
    // Tuck in what is covered but stays, unless something else that stays lies right below it.
    let at = |t: usize, i: u32| (piece[t], (m.pos[i as usize] * 1e3).to_array().map(|c| c.round() as i64));
    let mut depth: HashMap<(usize, [i64; 3]), f64> = HashMap::new();
    let mut fixed: HashSet<(usize, [i64; 3])> = HashSet::new();
    for (s, c) in samples.iter().zip(&covers).filter(|x| !hidden[x.0.tri]) {
        let gap = c.iter().filter(|h| !hidden[h.0]).map(|h| h.1).fold(f64::MAX, f64::min);
        for &i in &m.tris[s.tri] {
            if gap == f64::MAX {
                fixed.insert(at(s.tri, i));
            } else {
                let d = depth.entry(at(s.tri, i)).or_default();
                *d = d.max(CLEARANCE - gap);
            }
        }
        for h in c {
            fixed.extend(m.tris[h.0].iter().map(|&i| at(h.0, i)));
        }
    }
    let mut tuck = vec![DVec3::ZERO; m.pos.len()];
    for t in (0..n).filter(|&t| !hidden[t]) {
        for &i in &m.tris[t] {
            if let Some(d) = depth.get(&at(t, i)).filter(|_| !fixed.contains(&at(t, i))) {
                tuck[i as usize] = -m.normal[i as usize] * *d;
            }
        }
    }
    let mut touching = vec![false; m.pos.len()];
    for s in samples.iter().filter(|s| !hidden[s.tri]) {
        for &(o, d) in &s.hits {
            if d.abs() < 1.0 && !hidden[o] {
                m.tris[s.tri].iter().chain(&m.tris[o]).for_each(|&i| touching[i as usize] = true);
            }
        }
    }
    for s in samples.iter().filter(|s| !hidden[s.tri]) {
        for &o in s.veils.iter().filter(|o| !hidden[**o]) {
            m.tris[s.tri].iter().chain(&m.tris[o]).for_each(|&i| touching[i as usize] = true);
        }
    }
    Layers { hidden, tuck, stacked, touching }
}
