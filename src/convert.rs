//! The whole pipeline: VRM bytes in, Tower-ready model out.
use crate::layers::{self, Surface};
use crate::render::{self, Scene, View};
use crate::rig::{self, Bone};
use crate::texture::{self, Arrangement, OutMaterial, UvMesh};
use crate::vrm::{self, Alpha, Vrm};
use anyhow::{Result, bail};
use glam::{DMat3, DVec3};
use std::collections::{BTreeSet, HashMap, HashSet};

/// Limits from https://www.towerunite.com/guides/wk_rules.html#model-limits
pub const TOWER_MAX_VERTS: usize = 30_000;
pub const TOWER_MAX_MATERIALS: usize = 10;

#[derive(Clone, PartialEq)]
pub struct Options {
    /// Kept below 30,000 because Tower's importer splits a few extra vertices itself.
    pub max_verts: usize,
    pub max_texture: u32,
    pub backfaces: bool,
    /// Remove surface that is always covered by another layer, so it can't clip through.
    pub remove_hidden: bool,
    /// Remove the inside of the mouth: Tower can't open it.
    pub remove_mouth: bool,
    /// Which materials to keep apart or put together.
    pub arrange: Arrangement,
    pub normal_maps: bool,
    pub flip_green: bool,
    pub forearm_twist: bool,
    pub keep_springs: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            max_verts: 28_500,
            max_texture: 1024,
            backfaces: true,
            remove_hidden: true,
            remove_mouth: true,
            arrange: Arrangement::new(),
            normal_maps: true,
            flip_green: true,
            forearm_twist: false,
            keep_springs: false,
        }
    }
}

#[derive(Default)]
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
    pub source_tris: usize,
    pub simplified: bool,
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

fn used(tris: &[[u32; 3]]) -> usize {
    tris.iter().flatten().collect::<HashSet<_>>().len()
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
    let (images, cutoff) = crate::layers::masks(v);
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

/// Reduces everything. `locked` vertices (the face) stay if at all possible, and `stacked` ones
/// (close to another layer) while the rest can absorb the reduction.
fn simplify(m: &Mesh, tris: &[[u32; 3]], locked: &[bool], stacked: &[bool], target: usize) -> Vec<[u32; 3]> {
    let spare = |t: &[[u32; 3]]| t.iter().flatten().filter(|&&i| !stacked[i as usize]).collect::<HashSet<_>>().len();
    let strict: Vec<bool> = locked.iter().zip(stacked).map(|(a, b)| *a || *b).collect();
    reduce(m, tris, &strict, target)
        .filter(|t| spare(t) * 2 >= spare(tris))
        .or_else(|| reduce(m, tris, locked, target))
        .or_else(|| reduce(m, tris, &vec![false; locked.len()], target))
        .unwrap_or_else(|| {
            // Topology wouldn't give in (thousands of tiny pieces): cluster vertices instead.
            let bytes: Vec<u8> = m.pos.iter().flat_map(|p| p.as_vec3().to_array()).flat_map(f32::to_le_bytes).collect();
            let data = meshopt::VertexDataAdapter::new(&bytes, 12, 0).expect("12-byte stride");
            let idx: Vec<u32> = tris.iter().flatten().copied().collect();
            let mut n = tris.len();
            loop {
                n = n * 3 / 4;
                let t: Vec<[u32; 3]> = meshopt::simplify_sloppy(&idx, &data, n * 3, 1.0, None).chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect();
                if used(&t) <= target || n < 64 {
                    return t;
                }
            }
        })
}

/// Triangles of two-sided materials whose back can actually be seen from somewhere.
fn visible_backs(m: &Mesh, tris: &[[u32; 3]], double: &[bool], mats: &[OutMaterial]) -> Vec<bool> {
    let tri_mat: Vec<usize> = tris.iter().map(|t| m.mat[t[0] as usize]).collect();
    let textures: Vec<&OutMaterial> = mats.iter().collect();
    let images: Vec<image::RgbaImage> = textures.iter().map(|t| image::imageops::thumbnail(&t.diffuse, 256.min(t.diffuse.width()), 256.min(t.diffuse.height()))).collect();
    let cutoff: Vec<f32> = mats.iter().map(|m| m.cutoff).collect();
    let s = Scene { pos: &m.pos, uv: &m.uv, tris, mat: &tri_mat, textures: &images, cutoff: &cutoff };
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
                let s = &s;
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
                        render::rasterise(s, &v, |t| double[t], |_, t, back, _| h[t] += back as u32);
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
    for p in &v.prims {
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
    let (source_verts, source_tris) = (used(&m.tris), m.tris.len());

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
    let found = layers::find(v, &Surface { pos: &m.pos, normal: &m.normal, uv: &m.uv, weights: &m.weights, mat: &src_mat, tris: &m.tris, keep: &keep });
    let mut hidden_tris = 0;
    if opt.remove_hidden {
        hidden_tris = found.hidden.iter().filter(|x| **x).count();
        let mut hidden = found.hidden.iter();
        m.tris.retain(|_| !hidden.next().unwrap());
        m.pos.iter_mut().zip(&found.tuck).for_each(|(p, t)| *p += *t);
    }
    let stacked_pos: HashSet<[i64; 3]> = m.pos.iter().zip(&found.stacked).filter(|x| *x.1).map(|x| key(*x.0)).collect();
    let (materials, mat) = texture::build(
        v,
        UvMesh { uv: &mut m.uv, vert_mat: &src_mat, tris: &m.tris },
        TOWER_MAX_MATERIALS,
        opt.max_texture,
        opt.normal_maps,
        opt.flip_green,
        &opt.arrange,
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

    // Fit the budget, counting the back faces that will be added.
    let max = opt.max_verts.clamp(1000, TOWER_MAX_VERTS);
    let backs = |m: &Mesh, tris: &[[u32; 3]]| -> Vec<bool> {
        if !opt.backfaces {
            return vec![false; tris.len()];
        }
        let d: Vec<bool> = tris.iter().map(|t| double[t[0] as usize]).collect();
        visible_backs(m, tris, &d, &materials)
    };
    let count = |tris: &[[u32; 3]], b: &[bool]| {
        let back: Vec<[u32; 3]> = tris.iter().zip(b).filter(|x| *x.1).map(|x| *x.0).collect();
        used(tris) + used(&back)
    };
    let mut back = backs(&m, &m.tris);
    let mut n = count(&m.tris, &back);
    // First, doubles: that leaves the shape exactly as it is.
    let mut doubles = 0;
    if n > max {
        m.merge_doubles(&hair, head.map_or(DVec3::ZERO, |h| fit.bones[h].pos + DVec3::Z * 8.0));
        back = backs(&m, &m.tris);
        doubles = n - count(&m.tris, &back);
        n -= doubles;
    }
    // Then hair, where a missing vertex is hardest to notice, and only then everything else.
    let mut tris = m.tris.clone();
    let simplified = n > max;
    let is_hair = |tris: &[[u32; 3]]| tris.iter().flatten().filter(|&&i| hair[i as usize]).collect::<HashSet<_>>().len();
    let not_hair: Vec<bool> = hair.iter().map(|h| !h).collect();
    for _ in 0..8 {
        if n <= max {
            break;
        }
        // Shrink fronts in proportion; the visible backs shrink along with them.
        let target = (used(&tris) as f64 * (max as f64 / n as f64) * 0.995) as usize;
        let least = used(&m.tris) - (is_hair(&m.tris) as f64 * (1.0 - HAIR_FLOOR)) as usize;
        let thinned = reduce(&m, &m.tris, &not_hair, target.max(least)).unwrap_or_else(|| m.tris.clone());
        tris = if used(&thinned) <= target { thinned } else { simplify(&m, &thinned, &locked, &stacked, target) };
        back = backs(&m, &tris);
        n = count(&tris, &back);
    }
    if count(&tris, &back) > max {
        back.fill(false);
        notes.push("Back faces were left out: there was no room for them in the vertex budget.".into());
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
    if m.pos.len() > TOWER_MAX_VERTS {
        bail!("could not get this avatar below Tower's {TOWER_MAX_VERTS} vertex limit ({} left)", m.pos.len());
    }

    let see_through: Vec<&str> = v
        .materials
        .iter()
        .filter(|x| x.alpha == Alpha::Blend && materials.iter().any(|o| o.mode == "Translucent" && o.sources.contains(&x.name)))
        .map(|x| x.name.as_str())
        .collect();
    if !see_through.is_empty() {
        notes.push(format!("See-through parts ({}) need the Translucent mode, which Tower draws without shading.", see_through.join(", ")));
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
