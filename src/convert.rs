//! The whole pipeline: VRM bytes in, Tower-ready model out.
use crate::layers::{self, Surface};
use crate::render::{self, Scene, View};
use crate::rig::{self, Bone};
use crate::texture::{self, OutMaterial, UvMesh};
use crate::vrm::{self, Alpha, Vrm};
use anyhow::{Result, bail};
use glam::{DMat3, DVec3};
use std::collections::{HashMap, HashSet};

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
                key.extend(self.weights[i].iter().flat_map(|w| [w.0 as u64, (w.1 * 1e5).round() as u64]));
                *seen.entry(key).or_insert_with(|| {
                    out.pos.push(self.pos[i]);
                    out.normal.push(self.normal[i]);
                    out.uv.push(self.uv[i]);
                    out.weights.push(self.weights[i].clone());
                    out.mat.push(self.mat[i]);
                    out.pos.len() as u32 - 1
                })
            });
            if t[0] != t[1] && t[1] != t[2] && t[0] != t[2] {
                out.tris.push(t);
            }
        }
        *self = out;
    }

    fn used(&self, tris: &[[u32; 3]]) -> usize {
        tris.iter().flatten().collect::<HashSet<_>>().len()
    }

    pub fn tri_mat(&self) -> Vec<usize> {
        self.tris.iter().map(|t| self.mat[t[0] as usize]).collect()
    }
}

/// Collapses edges until the vertex budget is met. Surviving vertices are untouched
/// originals, so their weights and UVs stay exact. `locked` vertices never move, and
/// `stacked` ones (close to another layer) only when the rest can't absorb the reduction.
fn simplify(m: &Mesh, locked: &[bool], stacked: &[bool], target_verts: usize) -> Vec<[u32; 3]> {
    let pos: Vec<f32> = m.pos.iter().flat_map(|p| p.as_vec3().to_array()).collect();
    let attr: Vec<f32> = m
        .normal
        .iter()
        .zip(&m.uv)
        .flat_map(|(n, uv)| [n.x as f32, n.y as f32, n.z as f32, uv[0], uv[1]])
        .collect();
    let idx: Vec<u32> = m.tris.iter().flatten().copied().collect();
    let bytes: Vec<u8> = pos.iter().flat_map(|f| f.to_le_bytes()).collect();
    let data = meshopt::VertexDataAdapter::new(&bytes, 12, 0).expect("12-byte stride");
    let run = |lock: &[bool], tris: usize| -> Vec<[u32; 3]> {
        meshopt::simplify_with_attributes_and_locks(
            &idx,
            &data,
            &attr,
            &[0.3, 0.3, 0.3, 0.6, 0.6],
            20,
            lock,
            tris * 3,
            1.0,
            meshopt::SimplifyOptions::None,
            None,
        )
        .chunks_exact(3)
        .map(|t| [t[0], t[1], t[2]])
        .collect()
    };
    // Vertices don't track triangles exactly, so search for the largest triangle count that fits.
    let search = |lock: &[bool]| {
        let (mut lo, mut hi) = (0, m.tris.len());
        let mut best: Option<Vec<[u32; 3]>> = None;
        for _ in 0..9 {
            let mid = (lo + hi) / 2;
            let t = run(lock, mid);
            if m.used(&t) <= target_verts {
                best = Some(t);
                lo = mid;
            } else {
                hi = mid;
            }
        }
        best
    };
    let spare = |t: &[[u32; 3]]| t.iter().flatten().filter(|&&i| !stacked[i as usize]).collect::<HashSet<_>>().len();
    let strict: Vec<bool> = locked.iter().zip(stacked).map(|(a, b)| *a || *b).collect();
    search(&strict)
        .filter(|t| spare(t) * 2 >= spare(&m.tris))
        .or_else(|| search(locked))
        .or_else(|| search(&vec![false; locked.len()]))
        .unwrap_or_else(|| {
            // Topology wouldn't give in (thousands of tiny pieces): cluster vertices instead.
            let mut n = m.tris.len();
            loop {
                n = n * 3 / 4;
                let t: Vec<[u32; 3]> = meshopt::simplify_sloppy(&idx, &data, n * 3, 1.0, None)
                    .chunks_exact(3)
                    .map(|t| [t[0], t[1], t[2]])
                    .collect();
                if m.used(&t) <= target_verts || n < 64 {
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

    let mut m = Mesh::default();
    let mut locked_pos: HashSet<[i64; 3]> = HashSet::new();
    let key = |p: DVec3| (p * 1e4).to_array().map(|c| c.round() as i64);
    let mut src_mat = Vec::new();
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
            m.pos.push(pos);
            m.normal.push(n);
            m.uv.push(p.uv[i]);
            m.weights.push(w);
            src_mat.push(p.material.unwrap_or(usize::MAX));
        }
        m.tris.extend(p.indices.chunks_exact(3).map(|t| [t[0] + base, t[1] + base, t[2] + base]));
    }
    let (source_verts, source_tris) = (m.used(&m.tris), m.tris.len());

    m.tris = texture::cull_transparent(v, &UvMesh { uv: &mut m.uv, vert_mat: &src_mat, tris: &m.tris });
    if m.tris.is_empty() {
        bail!("nothing in this avatar is visible (all textures are transparent)");
    }
    // Hair is one big stack of strands that all move with the head: nothing to gain there.
    let head = fit.index("head");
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
    )?;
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
    let (locked, stacked) = (near(&locked_pos), near(&stacked_pos));

    // Fit the budget, counting the back faces that will be added.
    let backs = |tris: &[[u32; 3]]| -> Vec<bool> {
        if !opt.backfaces {
            return vec![false; tris.len()];
        }
        let d: Vec<bool> = tris.iter().map(|t| double[t[0] as usize]).collect();
        visible_backs(&m, tris, &d, &materials)
    };
    let count = |tris: &[[u32; 3]], b: &[bool]| {
        let back: Vec<[u32; 3]> = tris.iter().zip(b).filter(|x| *x.1).map(|x| *x.0).collect();
        m.used(tris) + m.used(&back)
    };
    let max = opt.max_verts.clamp(1000, TOWER_MAX_VERTS);
    let mut tris = m.tris.clone();
    let mut back = backs(&tris);
    let mut simplified = false;
    for _ in 0..8 {
        let n = count(&tris, &back);
        if n <= max {
            break;
        }
        simplified = true;
        // Shrink fronts in proportion; the visible backs shrink along with them.
        let target = (m.used(&tris) as f64 * (max as f64 / n as f64) * 0.995) as usize;
        tris = simplify(&m, &locked, &stacked, target);
        back = backs(&tris);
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
