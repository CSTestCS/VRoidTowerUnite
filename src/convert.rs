//! The whole pipeline: VRM bytes in, Tower-ready model out.
use crate::layers::{self, Surface};
use crate::render::{self, Scene, View};
use crate::rig::{self, Bone};
use crate::smooth;
use crate::texture::{self, Arrangement, OutMaterial, Place, SeeThrough, UvMesh};
use crate::vrm::{self, Alpha, Vrm};
use anyhow::{Result, bail};
use glam::{DMat3, DVec3};
use std::collections::{BTreeSet, HashMap, HashSet};

/// Limits from https://www.towerunite.com/guides/wk_rules.html#model-limits
pub const TOWER_MAX_VERTS: usize = 30_000;
pub const TOWER_MAX_MATERIALS: usize = 10;

#[derive(Clone, PartialEq)]
pub struct Options {
    /// As Tower counts them. Kept a little below 30,000 because that count is an estimate.
    pub max_verts: usize,
    /// Bring the avatar within `max_verts`. Otherwise it stays as it is, however large.
    pub reduce: bool,
    /// Round off hands, neck and shoulders with vertices the budget has left.
    pub smooth: bool,
    pub max_texture: u32,
    pub backfaces: bool,
    /// Remove surface that is always covered by another layer, so it can't clip through.
    pub remove_hidden: bool,
    /// Remove the inside of the mouth: Tower can't open it.
    pub remove_mouth: bool,
    /// Which materials to remove, keep apart or put together.
    pub arrange: Arrangement,
    /// Which materials to make see-through.
    pub see_through: SeeThrough,
    pub normal_maps: bool,
    pub flip_green: bool,
    pub forearm_twist: bool,
    pub keep_springs: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            max_verts: 28_500,
            reduce: true,
            smooth: true,
            max_texture: 1024,
            backfaces: true,
            remove_hidden: true,
            remove_mouth: true,
            arrange: Arrangement::new(),
            see_through: SeeThrough::new(),
            normal_maps: true,
            flip_green: true,
            forearm_twist: false,
            keep_springs: false,
        }
    }
}

#[derive(Default, Clone)]
pub struct Mesh {
    pub pos: Vec<DVec3>,
    pub normal: Vec<DVec3>,
    pub uv: Vec<[f32; 2]>,
    /// (bone, weight), heaviest first, summing to 1.
    pub weights: Vec<Vec<(usize, f64)>>,
    pub mat: Vec<usize>,
    /// Material in the avatar; only vertices that share it are ever merged.
    pub src: Vec<usize>,
    pub tris: Vec<[u32; 3]>,
}

pub struct Model {
    pub title: String,
    pub author: String,
    pub vrm_version: &'static str,
    pub license_notes: Vec<String>,
    pub bones: Vec<Bone>,
    pub mesh: Mesh,
    pub materials: Vec<OutMaterial>,
    pub notes: Vec<String>,
    pub source_verts: usize,
    /// Vertices Tower will count: more than the file has, see `tower_count`.
    pub tower_verts: usize,
    /// Vertices added to round things off.
    pub smoothed: usize,
    pub source_tris: usize,
    pub simplified: bool,
    /// Only hair lost some vertices, to make room for smoother hands and shoulders.
    pub thinned: bool,
    /// Triangles removed because another layer always covers them.
    pub hidden_tris: usize,
    /// Vertices saved by merging doubles.
    pub doubles: usize,
    pub mouth_removed: bool,
    pub spring_bones: usize,
    pub springs_kept: usize,
    pub length_error: f64,
    pub height_cm: f64,
}

impl Mesh {
    /// Merges identical vertices and drops unused ones.
    fn compact(&mut self) {
        let mut seen: HashMap<Vec<u64>, u32> = HashMap::new();
        let mut out = Mesh::default();
        for t in &self.tris {
            let t = t.map(|i| {
                let i = i as usize;
                let mut key: Vec<u64> = self.pos[i].to_array().map(|v| (v * 1e5).round() as i64 as u64).to_vec();
                key.extend(self.normal[i].to_array().map(|v| (v * 1e4).round() as i64 as u64));
                key.extend(self.uv[i].map(|v| v.to_bits() as u64));
                key.push(self.mat[i] as u64);
                key.push(self.src[i] as u64);
                key.extend(self.weights[i].iter().flat_map(|w| [w.0 as u64, (w.1 * 1e5).round() as u64]));
                *seen.entry(key).or_insert_with(|| {
                    out.pos.push(self.pos[i]);
                    out.normal.push(self.normal[i]);
                    out.uv.push(self.uv[i]);
                    out.weights.push(self.weights[i].clone());
                    out.mat.push(self.mat[i]);
                    out.src.push(self.src[i]);
                    out.pos.len() as u32 - 1
                })
            });
            if t[0] != t[1] && t[1] != t[2] && t[0] != t[2] {
                out.tris.push(t);
            }
        }
        *self = out;
    }

    /// Joins vertices in the same place that belong to the same material and the same spot of
    /// its texture, and move the same way. They only differ in shading direction, which is
    /// averaged, except on `hair`: there the side facing away from `head` is the one people see,
    /// and blending in the inner side would draw a dark edge along every strand. Vertices of different materials never meet here, however close they are, and
    /// neither do the two sides of a texture seam: one vertex can't be in two spots.
    pub fn merge_doubles(&mut self, hair: &[bool], head: DVec3) {
        let mut sets: HashMap<Vec<i64>, Vec<u32>> = HashMap::new();
        let mut seen = HashSet::new();
        for &v in self.tris.iter().flatten().filter(|v| seen.insert(**v)) {
            let i = v as usize;
            let mut key: Vec<i64> = self.pos[i].to_array().map(|x| (x * 500.0).round() as i64).to_vec();
            key.extend(self.uv[i].map(|x| (x as f64 * 8192.0).round() as i64));
            key.extend([self.src[i] as i64, self.mat[i] as i64]);
            let mut w: Vec<[i64; 2]> = self.weights[i].iter().map(|w| [w.0 as i64, (w.1 * 100.0).round() as i64]).filter(|w| w[1] > 0).collect();
            w.sort();
            key.extend(w.iter().flatten());
            sets.entry(key).or_default().push(v);
        }
        let mut to: HashMap<u32, u32> = HashMap::new();
        for s in sets.values().filter(|s| s.len() > 1) {
            let n: DVec3 = s.iter().map(|&i| self.normal[i as usize]).sum();
            // Back to back: two sides of one sheet, which need opposite directions.
            if n.length() < 0.02 * s.len() as f64 {
                continue;
            }
            let first = s[0] as usize;
            let out = self.pos[first] - head;
            self.normal[first] = if hair[first] {
                s.iter().map(|&i| self.normal[i as usize]).max_by(|a, b| a.dot(out).total_cmp(&b.dot(out))).unwrap()
            } else {
                n.normalize()
            };
            to.extend(s[1..].iter().map(|&i| (i, s[0])));
        }
        self.tris.iter_mut().flatten().for_each(|i| *i = to.get(i).copied().unwrap_or(*i));
        self.tris.retain(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2]);
    }

    pub fn tri_mat(&self) -> Vec<usize> {
        self.tris.iter().map(|t| self.mat[t[0] as usize]).collect()
    }
}

/// Hair is thinned to this share of its vertices before anything else is touched.
const HAIR_FLOOR: f64 = 0.6;
/// Share of the hair that may go to make room for rounder hands and shoulders.
const HAIR_FOR_SMOOTH: f64 = 0.15;
/// The most vertices to spend on those.
const MOST_SMOOTHED: usize = 4000;

fn used(tris: &[[u32; 3]]) -> usize {
    tris.iter().flatten().collect::<HashSet<_>>().len()
}

/// Vertices after Unreal has built the mesh. A vertex holds one set of texture directions, so it
/// gets split where the triangles around it are mirrored on the texture or only meet in that
/// point. This is an estimate: Tower doesn't document its importer.
pub fn tower_count(m: &Mesh, tris: &[[u32; 3]]) -> usize {
    let mirrored = |t: &[u32; 3]| {
        let u = t.map(|i| m.uv[i as usize].map(|c| c as f64));
        (u[1][0] - u[0][0]) * (u[2][1] - u[0][1]) - (u[1][1] - u[0][1]) * (u[2][0] - u[0][0]) < 0.0
    };
    // Corners are joined when their triangles share an edge at that vertex.
    let mut parent: Vec<u32> = (0..tris.len() as u32 * 3).collect();
    fn root(p: &mut [u32], mut i: u32) -> u32 {
        while p[i as usize] != i {
            p[i as usize] = p[p[i as usize] as usize];
            i = p[i as usize];
        }
        i
    }
    let mut spokes: HashMap<(u32, u32, bool), u32> = HashMap::with_capacity(tris.len() * 4);
    let mut n = parent.len();
    for (ti, t) in tris.iter().enumerate() {
        let side = mirrored(t);
        for k in 0..3 {
            let corner = (ti * 3 + k) as u32;
            for o in [1, 2] {
                let first = *spokes.entry((t[k], t[(k + o) % 3], side)).or_insert(corner);
                let (a, b) = (root(&mut parent, first), root(&mut parent, corner));
                if a != b {
                    parent[b as usize] = a;
                    n -= 1;
                }
            }
        }
    }
    n
}

/// VRoid's names; other exporters tend to stick to them or to plain English.
fn is_hair(name: &str) -> bool {
    name.to_ascii_lowercase().contains("hair")
}
fn is_mouth(name: &str) -> bool {
    name.to_ascii_lowercase().contains("facemouth")
}

/// Materials that end up on the model, so the ones there are to arrange.
pub fn used_materials(v: &Vrm, opt: &Options) -> BTreeSet<usize> {
    v.prims.iter().filter(|p| !p.indices.is_empty()).filter_map(|p| p.material).filter(|&i| !(opt.remove_mouth && is_mouth(&v.materials[i].name))).collect()
}

/// Whether one can look into the mouth from outside.
fn mouth_open(v: &Vrm, m: &Mesh, src_mat: &[usize], inside: &[bool]) -> bool {
    let (images, cutoff) = crate::layers::masks(v, &[]);
    let mat: Vec<usize> = m.tris.iter().map(|t| src_mat[t[0] as usize].min(v.materials.len())).collect();
    let s = Scene { pos: &m.pos, uv: &m.uv, tris: &m.tris, mat: &mat, textures: &images, cutoff: &cutoff };
    let spots: Vec<DVec3> = m.tris.iter().zip(inside).filter(|x| *x.1).flat_map(|x| x.0.map(|i| m.pos[i as usize])).collect();
    let (lo, hi) = render::bounds(&spots);
    let px = 20.0;
    [-0.9f64, -0.45, 0.0, 0.45, 0.9].iter().any(|yaw| {
        [-0.4, 0.0, 0.4].iter().any(|pitch| {
            let view = View { rot: render::view_rot(*yaw, *pitch), center: (lo + hi) / 2.0, px_per_cm: px, w: 400, h: 400 };
            let mut seen = 0;
            let mut front = vec![false; view.w * view.h];
            render::rasterise(&s, &view, |_| false, |i, t, _, _| front[i] = inside[t]);
            front.iter().for_each(|f| seen += *f as usize);
            seen as f64 / (px * px) > 0.4 // cm2: more than a sliver between the lips
        })
    })
}

/// Collapses edges until `target` vertices are left, or as few as possible without moving
/// `locked` ones: None if that isn't enough. Surviving vertices are untouched originals, so
/// their weights and UVs stay exact.
fn reduce(m: &Mesh, tris: &[[u32; 3]], locked: &[bool], target: usize) -> Option<Vec<[u32; 3]>> {
    let pos: Vec<f32> = m.pos.iter().flat_map(|p| p.as_vec3().to_array()).collect();
    let attr: Vec<f32> = m
        .normal
        .iter()
        .zip(&m.uv)
        .flat_map(|(n, uv)| [n.x as f32, n.y as f32, n.z as f32, uv[0], uv[1]])
        .collect();
    let idx: Vec<u32> = tris.iter().flatten().copied().collect();
    let bytes: Vec<u8> = pos.iter().flat_map(|f| f.to_le_bytes()).collect();
    let data = meshopt::VertexDataAdapter::new(&bytes, 12, 0).expect("12-byte stride");
    // Vertices don't track triangles exactly, so search for the largest triangle count that fits.
    let (mut lo, mut hi) = (0, tris.len());
    let mut best = None;
    for _ in 0..9 {
        let mid = (lo + hi) / 2;
        let t: Vec<[u32; 3]> =
            meshopt::simplify_with_attributes_and_locks(&idx, &data, &attr, &[0.3, 0.3, 0.3, 0.6, 0.6], 20, locked, mid * 3, 1.0, meshopt::SimplifyOptions::None, None)
                .chunks_exact(3)
                .map(|t| [t[0], t[1], t[2]])
                .collect();
        if used(&t) <= target {
            best = Some(t);
            lo = mid;
        } else {
            hi = mid;
        }
    }
    best
}

/// Reduces everything. `locked` vertices (the face) stay if at all possible, and `fine` ones
/// (close to another layer, or where missing vertices show) while the rest can absorb the
/// reduction. None if the mesh is in too many small pieces to get there.
fn simplify(m: &Mesh, tris: &[[u32; 3]], locked: &[bool], fine: &[bool], target: usize) -> Option<Vec<[u32; 3]>> {
    let spare = |t: &[[u32; 3]]| t.iter().flatten().filter(|&&i| !fine[i as usize]).collect::<HashSet<_>>().len();
    let strict: Vec<bool> = locked.iter().zip(fine).map(|(a, b)| *a || *b).collect();
    reduce(m, tris, &strict, target)
        .filter(|t| spare(t) * 2 >= spare(tris))
        .or_else(|| reduce(m, tris, locked, target))
        .or_else(|| reduce(m, tris, &vec![false; locked.len()], target))
}

/// How much a vertex belongs to the areas that VRoid gives too few triangles for the light in
/// Tower: hands, neck, collarbone and the top of the shoulders. 0 to 1.
fn rough_areas(v: &Vrm, fit: &rig::Fit) -> impl Fn(&Mesh, usize) -> f64 + use<> {
    let at = |n: &str| fit.index(n).map(|i| fit.bones[i].pos);
    let hand: Vec<bool> = fit.bones.iter().map(|b| ["hand_", "thumb_", "index_", "middle_", "ring_", "pinky_"].iter().any(|p| b.name.starts_with(p))).collect();
    let neck = fit.index("neck_01");
    let shoulder: Vec<bool> = fit.bones.iter().map(|b| ["clavicle_", "upperarm_", "spine_03"].iter().any(|p| b.name.starts_with(p))).collect();
    let (l, r) = (at("upperarm_l").unwrap(), at("upperarm_r").unwrap());
    let arm = at("lowerarm_l").unwrap().distance(l);
    let level = (l.z + r.z) / 2.0;
    // Clothes have their own shape there; gloves follow the hand.
    let named = v.materials.iter().any(|m| m.name.contains("SKIN"));
    let skin: Vec<bool> = v.materials.iter().map(|m| !named || m.name.contains("SKIN")).collect();
    let hair: Vec<bool> = v.materials.iter().map(|m| is_hair(&m.name)).collect();
    let ramp = |x: f64| x.clamp(0.0, 1.0);
    move |m, i| {
        let (p, src) = (m.pos[i], m.src[i]);
        if hair.get(src) == Some(&true) {
            return 0.0;
        }
        let sum = |set: &[bool]| m.weights[i].iter().filter(|w| set[w.0]).map(|w| w.1).sum::<f64>();
        let hands = ramp(sum(&hand) * 2.0);
        if skin.get(src) == Some(&false) {
            return hands;
        }
        let out = (p.x - l.x).max(r.x - p.x).max(0.0);
        let near = ramp((p.z - level) / (arm * 0.2) + 1.6) * ramp(2.0 - out / (arm * 0.3));
        let necks = m.weights[i].iter().filter(|w| Some(w.0) == neck).map(|w| w.1).sum::<f64>();
        hands.max(ramp(necks * 2.0)).max(ramp(sum(&shoulder) * 2.0) * near)
    }
}

/// Triangles of two-sided materials whose back can actually be seen from somewhere.
fn visible_backs(m: &Mesh, tris: &[[u32; 3]], double: &[bool], mats: &[OutMaterial]) -> Vec<bool> {
    let tri_mat: Vec<usize> = tris.iter().map(|t| m.mat[t[0] as usize]).collect();
    let textures: Vec<&OutMaterial> = mats.iter().collect();
    let images: Vec<image::RgbaImage> = textures.iter().map(|t| image::imageops::thumbnail(&t.diffuse, 256.min(t.diffuse.width()), 256.min(t.diffuse.height()))).collect();
    let cutoff: Vec<f32> = mats.iter().map(|m| m.cutoff).collect();
    let s = Scene { pos: &m.pos, uv: &m.uv, tris, mat: &tri_mat, textures: &images, cutoff: &cutoff };
    // Once more without what the user made see-through: backs can be seen through those.
    let solid: Vec<f32> = mats.iter().map(|m| if m.faded { 2.0 } else { m.cutoff }).collect();
    let behind = (solid != cutoff).then_some(Scene { cutoff: &solid, ..s });
    let (lo, hi) = render::bounds(&m.pos);
    let views: Vec<(f64, f64)> = [-80f64, -50.0, -20.0, 10.0, 45.0, 80.0]
        .iter()
        .flat_map(|p| (0..8).map(move |y| ((y as f64 * 45.0 + p).to_radians(), p.to_radians())))
        .collect();
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(8);
    let mut hits = vec![0u32; tris.len()];
    std::thread::scope(|sc| {
        let jobs: Vec<_> = views
            .chunks(views.len().div_ceil(threads))
            .map(|vs| {
                let (s, behind) = (&s, &behind);
                sc.spawn(move || {
                    let mut h = vec![0u32; s.tris.len()];
                    for (yaw, pitch) in vs {
                        let v = View {
                            rot: render::view_rot(*yaw, *pitch),
                            center: (lo + hi) / 2.0,
                            px_per_cm: 700.0 / (hi - lo).length(),
                            w: 700,
                            h: 700,
                        };
                        for s in [Some(s), behind.as_ref()].into_iter().flatten() {
                            render::rasterise(s, &v, |t| double[t], |_, t, back, _| h[t] += back as u32);
                        }
                    }
                    h
                })
            })
            .collect();
        for j in jobs {
            for (a, b) in hits.iter_mut().zip(j.join().unwrap()) {
                *a += b;
            }
        }
    });
    hits.iter().map(|&h| h >= 2).collect()
}

pub fn convert(data: &[u8], opt: &Options) -> Result<Model> {
    build(&vrm::load(data)?, opt)
}

pub fn build(v: &Vrm, opt: &Options) -> Result<Model> {
    let mut fit = rig::fit(v, opt.forearm_twist, opt.keep_springs)?;
    let mut notes = std::mem::take(&mut fit.notes);

    let mouth = |i: Option<usize>| i.is_some_and(|i| is_mouth(&v.materials[i].name));
    let mut m = Mesh::default();
    let mut locked_pos: HashSet<[i64; 3]> = HashSet::new();
    let key = |p: DVec3| (p * 1e4).to_array().map(|c| c.round() as i64);
    let mut src_mat = Vec::new();
    let hair_named = v.materials.iter().any(|m| is_hair(&m.name));
    let head = fit.index("head");
    let mut hair_pos: HashSet<[i64; 3]> = HashSet::new();
    let twist = ["l", "r"].map(|s| {
        let i = |n: &str| fit.index(&format!("{n}_{s}"));
        (i("lowerarm").unwrap(), i("lowerarm_twist_01"), i("lowerarm_twist_02"), i("hand").unwrap())
    });
    let gone = |i: Option<usize>| i.is_some_and(|i| opt.arrange.get(&i) == Some(&Place::Remove));
    let (mut source_verts, mut source_tris) = (0, 0);
    for p in &v.prims {
        source_verts += p.indices.iter().collect::<HashSet<_>>().len();
        source_tris += p.indices.len() / 3;
        // Before anything else looks at the avatar, so what was underneath is there in full.
        if gone(p.material) {
            continue;
        }
        let base = m.pos.len() as u32;
        for i in 0..p.pos.len() {
            let mut w = fit.fold(&p.influences[i]);
            let (pos, n) = fit.pose(p.pos[i], p.normal[i], &w);
            for (arm, t1, t2, hand) in twist {
                if let (Some(t1), Some(t2), Some(k)) = (t1, t2, w.iter().position(|x| x.0 == arm)) {
                    let (a, b) = (fit.bones[arm].pos, fit.bones[hand].pos);
                    let t = ((pos - a).dot(b - a) / (b - a).length_squared()).clamp(0.0, 1.0);
                    let full = w.remove(k).1;
                    w.extend([(t1, full * (1.0 - t)), (t2, full * t)].into_iter().filter(|x| x.1 > 1e-6));
                }
            }
            if p.has_morphs {
                locked_pos.insert(key(pos));
            }
            // Without VRoid's names, hair is what swings from the head.
            let hair = match p.material {
                Some(i) if hair_named => is_hair(&v.materials[i].name),
                _ => !p.has_morphs && w.iter().any(|x| Some(x.0) == head && x.1 > 0.5) && p.influences[i].iter().any(|x| x.1 > 0.5 && v.spring_nodes.contains(&x.0)),
            };
            if hair {
                hair_pos.insert(key(pos));
            }
            m.pos.push(pos);
            m.normal.push(n);
            m.uv.push(p.uv[i]);
            m.weights.push(w);
            src_mat.push(p.material.unwrap_or(usize::MAX));
        }
        m.tris.extend(p.indices.chunks_exact(3).map(|t| [t[0] + base, t[1] + base, t[2] + base]));
    }
    if m.tris.is_empty() && source_tris > 0 {
        bail!("every part of the avatar has been removed; bring some back under Materials");
    }

    m.tris = texture::cull_transparent(v, &UvMesh { uv: &mut m.uv, vert_mat: &src_mat, tris: &m.tris });
    if m.tris.is_empty() {
        bail!("nothing in this avatar is visible (all textures are transparent)");
    }
    let mut mouth_removed = false;
    let inside: Vec<bool> = m.tris.iter().map(|t| mouth(Some(src_mat[t[0] as usize]).filter(|i| *i < v.materials.len()))).collect();
    if opt.remove_mouth && inside.contains(&true) && !inside.iter().all(|x| *x) {
        if mouth_open(v, &m, &src_mat, &inside) {
            notes.push("The inside of the mouth was kept: this avatar's neutral face has its mouth open.".into());
        } else {
            let mut inside = inside.iter();
            m.tris.retain(|_| !inside.next().unwrap());
            mouth_removed = true;
        }
    }
    // Hair is one big stack of strands that all move with the head: nothing to gain there.
    let keep: Vec<bool> = m.pos.iter().zip(&m.weights).map(|(p, w)| locked_pos.contains(&key(*p)) || w.iter().any(|x| Some(x.0) == head && x.1 > 0.5)).collect();
    let clear: Vec<bool> = (0..v.materials.len()).map(|i| opt.see_through.contains_key(&i)).collect();
    let found = layers::find(v, &Surface { pos: &m.pos, normal: &m.normal, uv: &m.uv, weights: &m.weights, mat: &src_mat, tris: &m.tris, keep: &keep, clear: &clear });
    let mut hidden_tris = 0;
    if opt.remove_hidden {
        hidden_tris = found.hidden.iter().filter(|x| **x).count();
        let mut hidden = found.hidden.iter();
        m.tris.retain(|_| !hidden.next().unwrap());
        m.pos.iter_mut().zip(&found.tuck).for_each(|(p, t)| *p += *t);
    }
    let stacked_pos: HashSet<[i64; 3]> = m.pos.iter().zip(&found.stacked).filter(|x| *x.1).map(|x| key(*x.0)).collect();
    let touching = if opt.remove_hidden { &found.touching } else { &found.stacked };
    let touching_pos: HashSet<[i64; 3]> = m.pos.iter().zip(touching).filter(|x| *x.1).map(|x| key(*x.0)).collect();
    let (materials, mat) = texture::build(
        v,
        UvMesh { uv: &mut m.uv, vert_mat: &src_mat, tris: &m.tris },
        TOWER_MAX_MATERIALS,
        opt.max_texture,
        opt.normal_maps,
        opt.flip_green,
        &opt.arrange,
        &opt.see_through,
        &mut notes,
    )?;
    m.src = src_mat.clone();
    // Remember sidedness per vertex through compaction by packing it into the material id.
    m.mat = mat.iter().zip(&src_mat).map(|(m, s)| m * 2 + v.materials.get(*s).is_some_and(|x| x.double_sided) as usize).collect();
    m.compact();
    let double: Vec<bool> = m.mat.iter().map(|x| x % 2 == 1).collect();
    m.mat.iter_mut().for_each(|x| *x /= 2);

    // Stand on the floor.
    let floor = render::bounds(&m.pos).0.z;
    m.pos.iter_mut().for_each(|p| p.z -= floor);
    fit.shift_up(-floor);
    let near = |set: &HashSet<[i64; 3]>| -> Vec<bool> { m.pos.iter().map(|p| set.contains(&key(*p + DVec3::Z * floor))).collect() };
    let (locked, stacked, hair) = (near(&locked_pos), near(&stacked_pos), near(&hair_pos));
    let mut still = near(&touching_pos);
    still.iter_mut().zip(&locked).for_each(|(s, l)| *s |= l);
    let area = rough_areas(v, &fit);
    let fine: Vec<bool> = (0..m.pos.len()).map(|i| stacked[i] || (!hair[i] && area(&m, i) > 0.5)).collect();

    // Fit the budget, counting the back faces that will be added.
    let max = opt.max_verts.clamp(1000, TOWER_MAX_VERTS);
    let backs = |m: &Mesh, tris: &[[u32; 3]]| -> Vec<bool> {
        if !opt.backfaces {
            return vec![false; tris.len()];
        }
        let d: Vec<bool> = tris.iter().map(|t| double[t[0] as usize]).collect();
        visible_backs(m, tris, &d, &materials)
    };
    let count = |m: &Mesh, tris: &[[u32; 3]], b: &[bool]| {
        let back: Vec<[u32; 3]> = tris.iter().zip(b).filter(|x| *x.1).map(|x| *x.0).collect();
        tower_count(m, tris) + tower_count(m, &back)
    };
    let mut back = backs(&m, &m.tris);
    let mut n = count(&m, &m.tris, &back);
    // What rounding things off would take, so that hair can make room for it.
    let want = if opt.smooth {
        let (mut m, mut tris, mut back, mut still) = (m.clone(), m.tris.clone(), back.clone(), still.clone());
        smooth::refine(&mut m, &mut tris, &mut back, &mut still, &area, MOST_SMOOTHED)
    } else {
        0
    };
    // First, doubles: that leaves the shape exactly as it is.
    let mut doubles = 0;
    if opt.reduce && n + want > max {
        let before = used(&m.tris);
        m.merge_doubles(&hair, head.map_or(DVec3::ZERO, |h| fit.bones[h].pos + DVec3::Z * 8.0));
        doubles = before - used(&m.tris);
        back = backs(&m, &m.tris);
        n = count(&m, &m.tris, &back);
    }
    // Then hair, where a missing vertex is hardest to notice, and only then everything else.
    let mut tris = m.tris.clone();
    let simplified = opt.reduce && n > max;
    let hairs = m.tris.iter().flatten().filter(|&&i| hair[i as usize]).collect::<HashSet<_>>().len() as f64;
    let not_hair: Vec<bool> = hair.iter().map(|h| !h).collect();
    let mut thinned = false;
    if opt.reduce && !simplified && n + want > max {
        let target = (used(&tris) + max).saturating_sub(n + want).max(used(&tris) - (hairs * HAIR_FOR_SMOOTH) as usize);
        if let Some(t) = reduce(&m, &m.tris, &not_hair, target) {
            thinned = used(&t) < used(&tris);
            tris = t;
            back = backs(&m, &tris);
            n = count(&m, &tris, &back);
        }
    }
    for _ in 0..8 {
        if n <= max || !opt.reduce {
            break;
        }
        // Shrink fronts in proportion; the visible backs shrink along with them.
        let target = (used(&tris) as f64 * (max as f64 / n as f64) * 0.995) as usize;
        let least = used(&m.tris) - (hairs * (1.0 - HAIR_FLOOR)) as usize;
        let t = reduce(&m, &m.tris, &not_hair, target.max(least)).unwrap_or_else(|| m.tris.clone());
        let Some(t) = (if used(&t) <= target { Some(t) } else { simplify(&m, &t, &locked, &fine, target) }) else {
            notes.push("This avatar can't be simplified any further. Remove parts of it, or turn off the inner sides of cloth and hair.".into());
            break;
        };
        tris = t;
        back = backs(&m, &tris);
        n = count(&m, &tris, &back);
    }
    if opt.reduce && n > max && back.contains(&true) {
        back.fill(false);
        n = count(&m, &tris, &back);
        notes.push("Back faces were left out: there was no room for them in the vertex budget.".into());
    }
    let mut smoothed = 0;
    if opt.smooth {
        // The count can end up a little higher than the number of new vertices.
        let room = if opt.reduce { max.saturating_sub(n) } else { TOWER_MAX_VERTS.saturating_sub(n) } * 9 / 10;
        smoothed = smooth::refine(&mut m, &mut tris, &mut back, &mut still, &area, room.min(MOST_SMOOTHED));
    }
    // Flipped copies, nudged inwards a hair so front and back never flicker.
    let mut flipped: HashMap<u32, u32> = HashMap::new();
    let mut extra = Vec::new();
    for (t, _) in tris.iter().zip(&back).filter(|x| *x.1) {
        let mut f = t.map(|i| {
            *flipped.entry(i).or_insert_with(|| {
                let i = i as usize;
                m.pos.push(m.pos[i] - m.normal[i] * 0.01);
                m.normal.push(-m.normal[i]);
                m.uv.push(m.uv[i]);
                m.weights.push(m.weights[i].clone());
                m.mat.push(m.mat[i]);
                m.src.push(m.src[i]);
                m.pos.len() as u32 - 1
            })
        });
        f.swap(1, 2);
        extra.push(f);
    }
    tris.extend(extra);
    m.tris = tris;
    m.compact();
    let tower_verts = tower_count(&m, &m.tris);

    let mut see_through: Vec<String> = v
        .materials
        .iter()
        .enumerate()
        .filter(|(i, x)| (x.alpha == Alpha::Blend || clear[*i]) && materials.iter().any(|o| o.mode == "Translucent" && o.source_ids.contains(i)))
        .map(|(_, x)| texture::short_name(&x.name))
        .collect();
    see_through.dedup();
    if !see_through.is_empty() {
        notes.push(format!("See-through parts ({}) need the Translucent mode, which Tower draws without shading. Where several overlap, it may draw them in the wrong order.", see_through.join(", ")));
    }
    let springs_kept = fit.bones.iter().filter(|b| b.name.starts_with("spring_")).count();
    let (lo, hi) = render::bounds(&m.pos);
    Ok(Model {
        title: v.title.clone(),
        author: v.author.clone(),
        vrm_version: v.version,
        license_notes: v.license_notes.clone(),
        length_error: fit.max_length_error(),
        bones: fit.bones,
        mesh: m,
        materials,
        notes,
        source_verts,
        source_tris,
        tower_verts,
        smoothed,
        thinned,
        simplified,
        hidden_tris,
        doubles,
        mouth_removed,
        spring_bones: v.spring_nodes.len(),
        springs_kept,
        height_cm: hi.z - lo.z,
    })
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Pose {
    TPose,
    Relaxed,
    Walk,
    Sit,
    Wave,
}
pub const POSES: [(Pose, &str); 5] =
    [(Pose::TPose, "T-pose"), (Pose::Relaxed, "Relaxed"), (Pose::Walk, "Walk"), (Pose::Sit, "Sit"), (Pose::Wave, "Wave")];

impl Model {
    /// What to tell the user when Tower would refuse this model.
    pub fn over_limit(&self) -> String {
        format!("This avatar would have about {} vertices in Tower, {} over the limit of {TOWER_MAX_VERTS}.", self.tower_verts, self.tower_verts.saturating_sub(TOWER_MAX_VERTS))
    }

    /// Skins the finished model with a simple test pose: what you see is the exported rig at work.
    pub fn posed(&self, pose: Pose, time: f64) -> (Vec<DVec3>, Vec<DVec3>) {
        let mut rot = vec![DMat3::IDENTITY; self.bones.len()];
        let mut pos = vec![DVec3::ZERO; self.bones.len()];
        let deg = |x: f64| x.to_radians();
        for (i, b) in self.bones.iter().enumerate() {
            let (base, s) = match b.name.rsplit_once('_') {
                Some((n, "l")) => (n, 1.0),
                Some((n, "r")) => (n, -1.0),
                _ => (b.name.as_str(), 0.0),
            };
            // +X rotation swings a hanging limb forward (towards -Y is negative Y => positive X turn is backwards).
            let (rx, ry) = (|a: f64| DMat3::from_rotation_x(deg(a)), |a: f64| DMat3::from_rotation_y(deg(a)));
            let swing = (time * std::f64::consts::TAU).sin() * s;
            let arms_down = |a: f64| ry(a * s);
            let q = match (pose, base) {
                (Pose::TPose, _) => DMat3::IDENTITY,
                (Pose::Walk, "upperarm") => rx(swing * 25.0) * arms_down(72.0),
                (Pose::Walk, "thigh") => rx(-swing * 28.0),
                (Pose::Walk, "calf") => rx(12.0 + 22.0 * (1.0 - (time * std::f64::consts::TAU + 0.8).sin() * s)),
                (Pose::Sit, "thigh") => rx(-85.0),
                (Pose::Sit, "calf") => rx(80.0),
                (Pose::Sit, "upperarm") => rx(-25.0) * arms_down(70.0),
                (Pose::Wave, "upperarm") if s < 0.0 => ry(35.0),
                (Pose::Wave, "lowerarm") if s < 0.0 => ry(50.0 + 20.0 * (time * std::f64::consts::TAU).sin()),
                (_, "upperarm") => arms_down(70.0),
                (_, "lowerarm") => DMat3::from_rotation_z(deg(-12.0 * s)),
                (_, b) if b.starts_with("index") || b.starts_with("middle") || b.starts_with("ring") || b.starts_with("pinky") => ry(14.0 * s),
                _ => DMat3::IDENTITY,
            };
            match b.parent {
                None => (rot[i], pos[i]) = (q, b.pos),
                Some(p) => {
                    rot[i] = rot[p] * q;
                    pos[i] = pos[p] + rot[p] * (b.pos - self.bones[p].pos);
                }
            }
        }
        let m = &self.mesh;
        (0..m.pos.len())
            .map(|i| {
                let (mut p, mut n) = (DVec3::ZERO, DVec3::ZERO);
                for &(b, w) in &m.weights[i] {
                    p += (pos[b] + rot[b] * (m.pos[i] - self.bones[b].pos)) * w;
                    n += rot[b] * m.normal[i] * w;
                }
                (p, n)
            })
            .unzip()
    }
}
