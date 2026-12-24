//! Rounds off areas that VRoid models with few, large triangles.
//!
//! VRoid's flat toon shading hides them, but under Tower's lighting the hands, neck and
//! shoulders look faceted. Edges are split and the new points put on the curve that the
//! surface directions at both ends describe, so every original point stays where it is.
use crate::convert::Mesh;
use glam::DVec3;
use std::collections::{HashMap, HashSet};

/// Edges are worth splitting if they are longer than this (cm) and bend more than this (cosine).
const MIN_EDGE: f64 = 0.45;
const MIN_BEND: f64 = 0.9925; // 7 degrees
/// Directions further apart than this belong to a hard edge, such as a fingernail's.
const CREASE: f64 = 0.5;

/// Same place, same number, whatever the texture or material.
struct Weld {
    id: Vec<usize>,
    normal: Vec<DVec3>,
    /// Has a hard edge running through it.
    sharp: Vec<bool>,
}

fn weld(m: &Mesh, tris: &[[u32; 3]]) -> Weld {
    let mut at: HashMap<[i64; 3], usize> = HashMap::new();
    let id: Vec<usize> = m
        .pos
        .iter()
        .map(|p| {
            let n = at.len();
            *at.entry((*p * 1e3).to_array().map(|c| c.round() as i64)).or_insert(n)
        })
        .collect();
    let mut normal = vec![DVec3::ZERO; at.len()];
    for t in tris {
        let q = t.map(|i| m.pos[i as usize]);
        let f = (q[1] - q[0]).cross(q[2] - q[0]).normalize_or_zero();
        for k in 0..3 {
            let (a, b) = (q[(k + 1) % 3] - q[k], q[(k + 2) % 3] - q[k]);
            if a.length_squared() > 1e-12 && b.length_squared() > 1e-12 {
                normal[id[t[k] as usize]] += f * a.angle_between(b);
            }
        }
    }
    normal.iter_mut().for_each(|n| *n = n.normalize_or_zero());
    let mut sharp = vec![false; normal.len()];
    for &i in tris.iter().flatten() {
        let w = id[i as usize];
        sharp[w] |= normal[w].dot(m.normal[i as usize]) < CREASE;
    }
    Weld { id, normal, sharp }
}

fn key(a: usize, b: usize) -> (usize, usize) {
    (a.min(b), a.max(b))
}

/// Splits edges in two passes and evens out the shading. `area` says how much a vertex belongs
/// to the parts to smooth (0 to 1), `still` vertices border something that must not be pushed
/// into. `back` marks triangles that will get a second side. Adds at most `room` vertices,
/// counting those second sides, and returns how many it added.
pub fn refine(m: &mut Mesh, tris: &mut Vec<[u32; 3]>, back: &mut Vec<bool>, still: &mut Vec<bool>, area: impl Fn(&Mesh, usize) -> f64, room: usize) -> usize {
    let mut added = 0;
    for _ in 0..2 {
        let w = weld(m, tris);
        // Vertices each edge would cost, and how badly it needs splitting.
        let mut edges: HashMap<(usize, usize), (HashSet<(u32, u32, bool)>, f64)> = HashMap::new();
        for (t, b) in tris.iter().zip(back.iter()) {
            for k in 0..3 {
                let (i, j) = (t[k], t[(k + 1) % 3]);
                let (a, c) = (w.id[i as usize], w.id[j as usize]);
                let e = edges.entry(key(a, c)).or_insert_with(|| (HashSet::new(), 0.0));
                e.0.insert((i.min(j), i.max(j), false));
                if *b {
                    e.0.insert((i.min(j), i.max(j), true));
                }
                let (i, j) = (i as usize, j as usize);
                let len = m.pos[i].distance(m.pos[j]);
                let bend = w.normal[a].dot(w.normal[c]);
                if a != c && len > MIN_EDGE && bend < MIN_BEND && !(still[i] && still[j]) && !(w.sharp[a] && w.sharp[c]) && area(m, i).min(area(m, j)) > 0.3 {
                    e.1 = f64::max(e.1, len * bend.clamp(-1.0, 1.0).acos());
                }
            }
        }
        let mut want: Vec<_> = edges.into_iter().filter(|e| e.1.1 > 0.0).map(|(k, (v, need))| (need, k, v.len())).collect();
        want.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut split = HashSet::new();
        for (_, e, cost) in want {
            if added + cost <= room {
                added += cost;
                split.insert(e);
            }
        }
        if split.is_empty() {
            break;
        }
        // One new vertex per pair of old ones; both sides of a texture seam get the same place.
        let mut made: HashMap<(u32, u32), u32> = HashMap::new();
        let mut middle = |m: &mut Mesh, still: &mut Vec<bool>, i: u32, j: u32| -> u32 {
            let (i, j) = (i.min(j), i.max(j));
            *made.entry((i, j)).or_insert_with(|| {
                let (a, b) = (i as usize, j as usize);
                let d = m.pos[b] - m.pos[a];
                let (na, nb) = (w.id[a], w.id[b]);
                // A curve leaving each end at right angles to the surface direction there.
                let lift = |n: usize| if w.sharp[n] { DVec3::ZERO } else { w.normal[n] * d.dot(w.normal[n]) / 8.0 };
                let bow = if still[a] || still[b] { DVec3::ZERO } else { (lift(nb) - lift(na)).clamp_length_max(d.length() * 0.12) };
                m.pos.push((m.pos[a] + m.pos[b]) / 2.0 + bow);
                m.normal.push((m.normal[a] + m.normal[b]).try_normalize().unwrap_or(m.normal[a]));
                m.uv.push([0, 1].map(|k| (m.uv[a][k] + m.uv[b][k]) / 2.0));
                m.weights.push(average(&m.weights[a], &m.weights[b]));
                m.mat.push(m.mat[a]);
                m.src.push(m.src[a]);
                still.push(still[a] && still[b]);
                m.pos.len() as u32 - 1
            })
        };
        let (mut out, mut out_back) = (Vec::with_capacity(tris.len() * 2), Vec::with_capacity(tris.len() * 2));
        for (t, b) in tris.iter().zip(back.iter()) {
            let cut = [0, 1, 2].map(|k| split.contains(&key(w.id[t[k] as usize], w.id[t[(k + 1) % 3] as usize])));
            let mut mid = [u32::MAX; 3];
            for k in 0..3 {
                if cut[k] {
                    mid[k] = middle(m, still, t[k], t[(k + 1) % 3]);
                }
            }
            let mut new: Vec<[u32; 3]> = match cut.iter().filter(|c| **c).count() {
                0 => vec![*t],
                1 => {
                    let k = cut.iter().position(|c| *c).unwrap();
                    let (a, b, c) = (t[k], t[(k + 1) % 3], t[(k + 2) % 3]);
                    vec![[a, mid[k], c], [mid[k], b, c]]
                }
                2 => {
                    // `c` is the corner between the two cuts.
                    let k = cut.iter().position(|c| !*c).unwrap();
                    let (a, b, c) = (t[k], t[(k + 1) % 3], t[(k + 2) % 3]);
                    let (p, q) = (mid[(k + 1) % 3], mid[(k + 2) % 3]);
                    let len = |i: u32, j: u32| m.pos[i as usize].distance_squared(m.pos[j as usize]);
                    let rest = if len(a, p) < len(b, q) { [[a, b, p], [a, p, q]] } else { [[a, b, q], [b, p, q]] };
                    vec![[q, p, c], rest[0], rest[1]]
                }
                _ => vec![[t[0], mid[0], mid[2]], [mid[0], t[1], mid[1]], [mid[2], mid[1], t[2]], mid],
            };
            out_back.extend(std::iter::repeat_n(*b, new.len()));
            out.append(&mut new);
        }
        (*tris, *back) = (out, out_back);
    }

    // Shading follows the finished shape, averaged with its surroundings a little.
    let w = weld(m, tris);
    let links: HashSet<(usize, usize)> = tris
        .iter()
        .flat_map(|t| [0, 1, 2].map(|k| key(w.id[t[k] as usize], w.id[t[(k + 1) % 3] as usize])))
        .filter(|&(a, b)| a != b && !w.sharp[a] && !w.sharp[b] && w.normal[a].dot(w.normal[b]) > CREASE)
        .collect();
    let mut soft = w.normal.clone();
    for _ in 0..2 {
        let mut sum: Vec<DVec3> = soft.iter().map(|n| *n * 2.0).collect();
        for &(a, b) in &links {
            sum[a] += soft[b] * 0.5;
            sum[b] += soft[a] * 0.5;
        }
        soft = sum.iter().zip(&soft).map(|(s, old)| s.normalize_or(*old)).collect();
    }
    let used: HashSet<u32> = tris.iter().flatten().copied().collect();
    for i in used.into_iter().map(|i| i as usize) {
        let s = area(m, i);
        if s > 0.0 && !w.sharp[w.id[i]] {
            m.normal[i] = m.normal[i].lerp(soft[w.id[i]], s).try_normalize().unwrap_or(m.normal[i]);
        }
    }
    added
}

fn average(a: &[(usize, f64)], b: &[(usize, f64)]) -> Vec<(usize, f64)> {
    let mut out: Vec<(usize, f64)> = a.iter().map(|x| (x.0, x.1 / 2.0)).collect();
    for x in b {
        match out.iter_mut().find(|o| o.0 == x.0) {
            Some(o) => o.1 += x.1 / 2.0,
            None => out.push((x.0, x.1 / 2.0)),
        }
    }
    out.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    out.truncate(8);
    let sum: f64 = out.iter().map(|x| x.1).sum();
    out.iter_mut().for_each(|x| x.1 /= sum);
    out
}
