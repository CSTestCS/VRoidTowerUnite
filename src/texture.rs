//! Turns VRM materials into at most N Tower materials, each with one square,
//! power-of-two diffuse map (and optional normal map).
use crate::vrm::{Alpha, Material, Vrm};
use anyhow::{Result, bail};
use image::{Rgba, RgbaImage, imageops};
use std::collections::{BTreeMap, BTreeSet, HashMap};

pub struct OutMaterial {
    pub name: String,
    /// The Transparency mode to pick in Tower's metadata editor.
    pub mode: &'static str,
    /// The user made something in it see-through.
    pub faded: bool,
    pub cutoff: f32,
    pub diffuse: RgbaImage,
    pub normal: Option<RgbaImage>,
    pub sources: Vec<String>,
    /// The same as indices into the avatar's materials.
    pub source_ids: Vec<usize>,
}

/// Where the user wants a VRM material to go. Materials without an entry are arranged automatically.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum Place {
    /// A Tower material of its own.
    Own,
    /// Together with everything else in this group (0 = A) and nothing more.
    Group(u8),
    /// Not on the finished avatar at all.
    Remove,
}
pub type Arrangement = BTreeMap<usize, Place>;

/// How see-through the user wants a VRM material to be, in percent. No entry: as it is.
pub type SeeThrough = BTreeMap<usize, u8>;
/// Beyond this there is hardly anything left to see; removing the part is the better choice.
pub const MAX_SEE_THROUGH: u8 = 90;

pub fn group_name(g: u8) -> String {
    format!("Group {}", (b'A' + g % 26) as char)
}

/// VRM materials that are the same to Tower, and so always travel together.
pub struct Part {
    pub name: String,
    pub ids: Vec<usize>,
}

fn look(m: &Material) -> (Option<usize>, Option<usize>, [u32; 4], Alpha) {
    (m.base_image, m.normal_image, m.color.map(f32::to_bits), m.alpha)
}

/// The rows to choose from, given which materials are in use. Exporters like to write the same
/// material many times; those count once.
pub fn parts(vrm: &Vrm, used: &BTreeSet<usize>) -> Vec<Part> {
    let mut out: Vec<Part> = Vec::new();
    for &i in used.iter().filter(|i| **i < vrm.materials.len()) {
        let m = &vrm.materials[i];
        match out.iter_mut().find(|p| p.name == m.name && look(&vrm.materials[p.ids[0]]) == look(m)) {
            Some(p) => p.ids.push(i),
            None => out.push(Part { name: m.name.clone(), ids: vec![i] }),
        }
    }
    out
}

/// Tower materials an arrangement needs at the very least.
pub fn slots(vrm: &Vrm, used: &BTreeSet<usize>, a: &Arrangement, see: &SeeThrough) -> usize {
    let mut parts = parts(vrm, used);
    parts.retain(|p| a.get(&p.ids[0]) != Some(&Place::Remove));
    let own = parts.iter().filter(|p| a.get(&p.ids[0]) == Some(&Place::Own)).count();
    let groups: BTreeSet<_> = parts.iter().filter_map(|p| a.get(&p.ids[0]).filter(|x| **x != Place::Own)).collect();
    // What is made see-through can't share with solid parts unless the user groups them.
    let auto = |clear| parts.iter().any(|p| !a.contains_key(&p.ids[0]) && see.contains_key(&p.ids[0]) == clear);
    own + groups.len() + auto(true) as usize + auto(false) as usize
}

/// One distinct look; several VRM materials can share it.
struct Unit {
    mat: usize,
    names: Vec<String>,
    ids: Vec<usize>,
    place: Option<Place>,
    class: Alpha,
    /// Its texture's alpha means nothing.
    solid: bool,
    /// See-through by this factor because the user wants it to be.
    fade: Option<f32>,
    normal: Option<usize>,
    lo: [f32; 2],
    hi: [f32; 2],
}

/// The part of the geometry the material step needs; UVs are rewritten in place.
pub struct UvMesh<'a> {
    pub uv: &'a mut [[f32; 2]],
    pub vert_mat: &'a [usize],
    pub tris: &'a [[u32; 3]],
}

/// Visits the alpha of every texel a triangle touches; stops when `f` returns true.
fn any_texel(img: &RgbaImage, uv: [[f32; 2]; 3], mut f: impl FnMut(u8) -> bool) -> bool {
    let (w, h) = (img.width() as f32, img.height() as f32);
    let p = uv.map(|u| [u[0] * w, u[1] * h]);
    let lo = [0, 1].map(|k| p.iter().map(|q| q[k]).fold(f32::MAX, f32::min).floor() as i64);
    let hi = [0, 1].map(|k| p.iter().map(|q| q[k]).fold(f32::MIN, f32::max).ceil() as i64);
    if (hi[0].saturating_sub(lo[0])).max(1).saturating_mul(hi[1].saturating_sub(lo[1]).max(1)) > 40_000_000 {
        return true; // absurdly tiled: assume visible
    }
    let edge = |a: [f32; 2], b: [f32; 2], x: f32, y: f32| (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]);
    let sign = edge(p[0], p[1], p[2][0], p[2][1]).signum();
    // One texel of slack so thin triangles and bilinear filtering are covered.
    let slack = |a: [f32; 2], b: [f32; 2]| (b[0] - a[0]).abs() + (b[1] - a[1]).abs();
    let s = [slack(p[0], p[1]), slack(p[1], p[2]), slack(p[2], p[0])];
    for y in lo[1]..=hi[1] {
        for x in lo[0]..=hi[0] {
            let (fx, fy) = (x as f32 + 0.5, y as f32 + 0.5);
            let e = [edge(p[0], p[1], fx, fy), edge(p[1], p[2], fx, fy), edge(p[2], p[0], fx, fy)];
            if (0..3).all(|k| e[k] * sign >= -s[k]) {
                let px = img.get_pixel(x.rem_euclid(w as i64) as u32, y.rem_euclid(h as i64) as u32);
                if f(px[3]) {
                    return true;
                }
            }
        }
    }
    false
}

/// Drops triangles whose texture is fully transparent (VRoid hides covered skin this way).
pub fn cull_transparent(vrm: &Vrm, m: &UvMesh) -> Vec<[u32; 3]> {
    m.tris
        .iter()
        .filter(|t| {
            let Some(mat) = vrm.materials.get(m.vert_mat[t[0] as usize]) else { return true };
            let Some(img) = mat.base_image.and_then(|i| vrm.images[i].as_ref()) else { return true };
            let limit = match mat.alpha {
                Alpha::Opaque => return true,
                Alpha::Mask => mat.cutoff.min(0.5),
                Alpha::Blend => 0.08,
            } / mat.color[3].max(0.01);
            any_texel(img, t.map(|i| m.uv[i as usize]), |a| a as f32 >= limit * 255.0)
        })
        .copied()
        .collect()
}

fn to_linear(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}
fn to_srgb(c: f32) -> f32 {
    if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

/// The material's texture with its colour tint baked in.
fn baked(vrm: &Vrm, u: &Unit) -> RgbaImage {
    let m = vrm.materials.get(u.mat);
    let color = m.map_or([1.0; 4], |m| m.color);
    let src = m.and_then(|m| m.base_image).and_then(|i| vrm.images[i].as_ref());
    let mut img = src.cloned().unwrap_or_else(|| RgbaImage::from_pixel(16, 16, Rgba([255; 4])));
    let lut: Vec<[u8; 256]> = (0..3)
        .map(|k| {
            std::array::from_fn(|v| {
                if color[k] >= 0.999 { v as u8 } else { (to_srgb(to_linear(v as f32 / 255.0) * color[k].max(0.0)) * 255.0).round() as u8 }
            })
        })
        .collect();
    for p in img.pixels_mut() {
        (0..3).for_each(|k| p[k] = lut[k][p[k] as usize]);
        let a = if u.solid { 255.0 } else { p[3] as f32 * color[3].clamp(0.0, 1.0) };
        p[3] = (a * u.fade.unwrap_or(1.0)) as u8;
    }
    img
}

fn is_flat(img: &RgbaImage) -> bool {
    img.pixels().all(|p| p[0].abs_diff(128) < 4 && p[1].abs_diff(128) < 4 && p[2] > 250)
}

fn square(img: RgbaImage, max: u32) -> RgbaImage {
    let s = img.width().max(img.height()).next_power_of_two();
    // Rounding 1100 up to 2048 only wastes memory.
    let s = if s as f32 > img.width().max(img.height()) as f32 * 1.5 { s / 2 } else { s }.clamp(4, max);
    if img.dimensions() == (s, s) { img } else { imageops::resize(&img, s, s, imageops::FilterType::CatmullRom) }
}

fn clean(name: &str) -> String {
    // "F00_000_Hair_00_HAIR_01 (Instance)" -> "F00_000_Hair_00_HAIR_01"
    let n: String = name
        .trim_end_matches("(Instance)")
        .trim()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
        .collect();
    let n = n.trim_matches('_').to_string();
    if n.is_empty() { "Material".into() } else { n.chars().take(48).collect() }
}

/// VRoid's "N00_010_01_Onepiece_00_CLOTH_03 (Instance)" as "Onepiece CLOTH 03".
pub fn short_name(name: &str) -> String {
    let all: Vec<&str> = name.trim_end_matches("(Instance)").trim().split('_').filter(|s| !s.is_empty()).collect();
    let code = |s: &str| s.trim_start_matches(['N', 'F', 'M']).chars().all(|c| c.is_ascii_digit());
    let start = all.iter().position(|s| !code(s)).unwrap_or(0);
    let out = all[start..].iter().filter(|s| **s != "00").copied().collect::<Vec<_>>().join(" ");
    if out.is_empty() { name.to_string() } else { out }
}

/// Returns the new materials and, per vertex, the index of its new material.
pub fn build(
    vrm: &Vrm,
    mesh: UvMesh,
    max_materials: usize,
    max_size: u32,
    normals: bool,
    flip_green: bool,
    arrange: &Arrangement,
    see: &SeeThrough,
    notes: &mut Vec<String>,
) -> Result<(Vec<OutMaterial>, Vec<usize>)> {
    // 1. Collapse materials that look identical once shaders are out of the picture.
    let mut units: Vec<Unit> = Vec::new();
    let mut unit_of: HashMap<usize, usize> = HashMap::new();
    let mut by_key = HashMap::new();
    let mut flat: HashMap<usize, bool> = HashMap::new();
    let mut hist: HashMap<usize, [u64; 3]> = HashMap::new();
    for t in mesh.tris {
        let m = mesh.vert_mat[t[0] as usize];
        if let Some(mat) = vrm.materials.get(m)
            && mat.alpha == Alpha::Blend
        {
            // Is this really see-through, or just an anti-aliased cutout?
            let h = hist.entry(m).or_default();
            if let Some(img) = mat.base_image.and_then(|i| vrm.images[i].as_ref()) {
                any_texel(img, t.map(|i| mesh.uv[i as usize]), |a| {
                    let a = a as f32 / 255.0 * mat.color[3];
                    h[if a < 0.08 { 0 } else if a < 0.6 { 1 } else { 2 }] += 1;
                    false
                });
            } else {
                h[if mat.color[3] < 0.6 { 1 } else { 2 }] += 1;
            }
        }
        if unit_of.contains_key(&m) {
            continue;
        }
        let mat = vrm.materials.get(m);
        if let Some(i) = mat.and_then(|m| m.base_image)
            && vrm.images[i].is_none()
        {
            bail!("texture for material '{}' could not be decoded", mat.unwrap().name);
        }
        let normal = mat.and_then(|m| m.normal_image).filter(|_| normals).filter(|i| {
            !*flat.entry(*i).or_insert_with(|| vrm.images[*i].as_ref().is_none_or(is_flat))
        });
        let class = mat.map_or(Alpha::Opaque, |m| m.alpha);
        let key = (mat.and_then(|m| m.base_image), normal, mat.map_or([0; 4], |m| m.color.map(f32::to_bits)), class, see.get(&m), arrange.get(&m).map(|p| (*p, mat.map(|m| m.name.as_str()))));
        let name = mat.map_or("Material".to_string(), |m| m.name.clone());
        let u = *by_key.entry(key).or_insert_with(|| {
            units.push(Unit { mat: m, names: vec![], ids: vec![], place: arrange.get(&m).copied(), class, solid: false, fade: see.get(&m).map(|p| 1.0 - (*p).min(MAX_SEE_THROUGH) as f32 / 100.0), normal, lo: [f32::MAX; 2], hi: [f32::MIN; 2] });
            units.len() - 1
        });
        units[u].names.push(name);
        units[u].ids.push(m);
        unit_of.insert(m, u);
    }
    // Translucent disables shading and sorts badly in Tower, so only truly see-through
    // materials keep it; eyebrows, lashes and so on become Masked.
    for u in &mut units {
        if u.class == Alpha::Blend {
            let h = hist.get(&u.mat).copied().unwrap_or_default();
            if h[1] <= h[2] * 2 {
                u.class = Alpha::Mask;
            }
        }
        u.solid = u.class == Alpha::Opaque;
        if u.fade.is_some() {
            u.class = Alpha::Blend;
        }
    }
    for t in mesh.tris {
        let u = &mut units[unit_of[&mesh.vert_mat[t[0] as usize]]];
        for i in t {
            for k in 0..2 {
                u.lo[k] = u.lo[k].min(mesh.uv[*i as usize][k]);
                u.hi[k] = u.hi[k].max(mesh.uv[*i as usize][k]);
            }
        }
    }

    // 2. Group units into atlases until the count fits. Cheapest (fewest texels) first.
    let texels = |u: &Unit| -> f32 {
        let (w, h) = vrm.materials.get(u.mat).and_then(|m| m.base_image).and_then(|i| vrm.images[i].as_ref()).map_or((16, 16), |i| i.dimensions());
        ((u.hi[0] - u.lo[0]) * w as f32).max(1.0) * ((u.hi[1] - u.lo[1]) * h as f32).max(1.0)
    };
    // Solid parts can share a Masked atlas (their alpha is just 1); see-through ones can't.
    let mut groups: Vec<Vec<usize>> = Vec::new();
    // What the user asked for comes first; the rest shares what is left.
    let mut chosen: BTreeMap<u8, Vec<usize>> = BTreeMap::new();
    for (i, u) in units.iter().enumerate() {
        match u.place {
            Some(Place::Own) => groups.push(vec![i]),
            Some(Place::Group(g)) => chosen.entry(g).or_default().push(i),
            // Removed parts have no triangles, so they never get here.
            Some(Place::Remove) | None => {}
        }
    }
    let group_of: Vec<u8> = chosen.keys().copied().collect();
    let first_group = groups.len();
    groups.extend(chosen.into_values());
    let auto: Vec<usize> = (0..units.len()).filter(|&i| units[i].place.is_none()).collect();
    let kinds = [true, false].iter().filter(|c| auto.iter().any(|&i| units[i].fade.is_some() == **c)).count();
    if groups.len() + kinds > max_materials {
        bail!("this arrangement needs more than Tower's {max_materials} materials; put some parts together in a group");
    }
    let room = max_materials - groups.len();
    let is_blend = |u: usize| units[u].class == Alpha::Blend;
    if auto.len() > room && room == 1 {
        groups.push(auto.clone());
    }
    let auto = if auto.len() > room && room == 1 { vec![] } else { auto };
    let mut excess = auto.len().saturating_sub(room);
    // Normally solid parts are merged first. With parts made see-through, go by size alone, or
    // those would take up all the room.
    let faded = auto.iter().any(|&i| units[i].fade.is_some());
    let mut shared: BTreeSet<usize> = BTreeSet::new();
    if faded && excess > 0 {
        let mut c = auto.clone();
        c.sort_by(|a, b| texels(&units[*a]).total_cmp(&texels(&units[*b])));
        for i in c {
            if excess > 0 {
                // The first of its kind only opens an atlas.
                excess -= shared.iter().any(|&j| is_blend(j) == is_blend(i)) as usize;
                shared.insert(i);
            }
        }
    }
    for blend in [false, true] {
        let mut c: Vec<usize> = auto.iter().copied().filter(|&i| is_blend(i) == blend).collect();
        c.sort_by(|a, b| texels(&units[*a]).total_cmp(&texels(&units[*b])));
        let k = if faded {
            c.iter().filter(|i| shared.contains(i)).count()
        } else if excess > 0 {
            (excess + 1).min(c.len())
        } else {
            0
        };
        if k > 1 {
            excess = excess.saturating_sub(k - 1);
            groups.push(c.drain(..k).collect());
        }
        groups.extend(c.into_iter().map(|u| vec![u]));
    }
    // One material has one transparency mode. Shading everything as see-through would look far
    // worse than a hard edge on the see-through part.
    for g in &groups {
        if let Some(&clear) = g.iter().find(|&&u| units[u].fade.is_some()) {
            // Asked for, so here the see-through part wins.
            if g.iter().any(|&u| units[u].class != Alpha::Blend) {
                notes.push(format!("{} is see-through, so everything grouped with it is drawn without shading too. Put it on its own to avoid that.", short_name(&units[clear].names[0])));
            }
            continue;
        }
        if g.iter().any(|&u| units[u].class == Alpha::Blend) && g.iter().any(|&u| units[u].class != Alpha::Blend) {
            for &u in g.iter().filter(|&&u| units[u].class == Alpha::Blend) {
                notes.push(format!("{} is see-through but shares a material with solid parts, so it gets hard edges. Put it on its own to keep it see-through.", clean(&units[u].names[0])));
            }
            for &u in g {
                if units[u].class == Alpha::Blend {
                    units[u].class = Alpha::Mask;
                }
            }
        }
    }

    // 3. Bake.
    let mut out: Vec<OutMaterial> = Vec::new();
    let mut place: HashMap<usize, (usize, Option<[f32; 4]>)> = HashMap::new(); // unit -> (material, uv scale/offset)
    for (gi, g) in groups.iter().enumerate() {
        let class = g.iter().map(|&u| units[u].class).max().unwrap();
        let mode = match class {
            Alpha::Opaque => "None",
            Alpha::Mask => "Masked",
            Alpha::Blend => "Translucent",
        };
        let letter = gi.checked_sub(first_group).and_then(|i| group_of.get(i));
        let mut name = match letter {
            Some(l) => group_name(*l).replace(' ', "_"),
            None if g.len() == 1 => clean(&units[g[0]].names[0]),
            None => format!("Atlas_{mode}"),
        };
        let base = name.clone();
        let mut n = 2;
        while out.iter().any(|m| m.name.eq_ignore_ascii_case(&name)) {
            name = format!("{base}_{n}");
            n += 1;
        }
        let get_normal = |u: &Unit| u.normal.and_then(|i| vrm.images[i].clone());
        let (diffuse, normal);
        if g.len() == 1 {
            let u = &units[g[0]];
            diffuse = square(baked(vrm, u), max_size);
            normal = get_normal(u).map(|n| square(n, max_size));
            place.insert(g[0], (out.len(), None));
        } else {
            // Power-of-two cells, largest first, laid out along a Z-curve: packs without gaps.
            let mut cells: Vec<(usize, u32)> = g
                .iter()
                .map(|&ui| {
                    let u = &units[ui];
                    let (w, h) = vrm.materials.get(u.mat).and_then(|m| m.base_image).and_then(|i| vrm.images[i].as_ref()).map_or((16, 16), |i| i.dimensions());
                    let shrink = (max_size as f32 / w.max(h) as f32).min(1.0);
                    let px = ((u.hi[0] - u.lo[0]) * w as f32).max((u.hi[1] - u.lo[1]) * h as f32) * shrink;
                    (ui, ((px * 0.75).max(16.0) as u32).next_power_of_two().min(max_size))
                })
                .collect();
            cells.sort_by_key(|c| std::cmp::Reverse(c.1));
            let area = |c: &[(usize, u32)]| c.iter().map(|c| (c.1 as u64).pow(2)).sum::<u64>();
            let limit = (max_size * 2).min(4096).max(max_size);
            while area(&cells) > (limit as u64).pow(2) {
                let big = cells[0].1;
                cells.iter_mut().filter(|c| c.1 == big).for_each(|c| c.1 /= 2);
            }
            let size = ((area(&cells) as f64).sqrt().ceil() as u32).next_power_of_two();
            let mut cursor = 0u64;
            let mut d = RgbaImage::from_pixel(size, size, Rgba([0, 0, 0, if class == Alpha::Opaque { 255 } else { 0 }]));
            let mut nm = g.iter().any(|&u| units[u].normal.is_some()).then(|| RgbaImage::from_pixel(size, size, Rgba([128, 128, 255, 255])));
            for &(ui, cell) in &cells {
                let u = &units[ui];
                let bits = |mut v: u64| {
                    let mut r = 0;
                    let mut b = 0;
                    while v > 0 {
                        r |= ((v & 1) as u32) << b;
                        v >>= 2;
                        b += 1;
                    }
                    r
                };
                let (cx, cy) = (bits(cursor), bits(cursor >> 1));
                cursor += (cell as u64).pow(2);
                let pad = (cell / 32).max(1) as f32;
                let inner = cell as f32 - 2.0 * pad;
                let ext = [0, 1].map(|k| (u.hi[k] - u.lo[k]).max(1e-4));
                // The padding samples beyond the used UV area, so filtering never bleeds.
                let blit = |src: &RgbaImage, dst: &mut RgbaImage| {
                    let step = [ext[0] / inner * src.width() as f32, ext[1] / inner * src.height() as f32];
                    let taps = step.map(|s| (s.ceil() as i32).clamp(1, 8));
                    for y in 0..cell {
                        for x in 0..cell {
                            let mut acc = [0f32; 4];
                            for ty in 0..taps[1] {
                                for tx in 0..taps[0] {
                                    let fx = x as f32 + (tx as f32 + 0.5) / taps[0] as f32 - pad;
                                    let fy = y as f32 + (ty as f32 + 0.5) / taps[1] as f32 - pad;
                                    let p = crate::render::texel(src, [u.lo[0] + fx / inner * ext[0], u.lo[1] + fy / inner * ext[1]]);
                                    (0..4).for_each(|k| acc[k] += p[k] as f32);
                                }
                            }
                            let n = (taps[0] * taps[1]) as f32;
                            dst.put_pixel(cx + x, cy + y, Rgba(acc.map(|v| (v / n).round() as u8)));
                        }
                    }
                };
                blit(&baked(vrm, u), &mut d);
                if let (Some(nm), Some(src)) = (nm.as_mut(), get_normal(u)) {
                    blit(&src, nm);
                }
                let s = [0, 1].map(|k| inner / size as f32 / ext[k]);
                let o = [cx, cy].map(|c| (c as f32 + pad) / size as f32);
                place.insert(ui, (out.len(), Some([s[0], s[1], o[0] - u.lo[0] * s[0], o[1] - u.lo[1] * s[1]])));
            }
            (diffuse, normal) = (d, nm);
        }
        let normal = normal.map(|mut n| {
            for p in n.pixels_mut() {
                p[3] = 255;
                if flip_green {
                    p[1] = 255 - p[1];
                }
            }
            n
        });
        out.push(OutMaterial {
            name,
            mode,
            faded: g.iter().any(|&u| units[u].fade.is_some()),
            cutoff: match class {
                Alpha::Opaque => 0.0,
                Alpha::Mask => 0.333, // Unreal's default clip value
                Alpha::Blend => 0.08 * g.iter().filter_map(|&u| units[u].fade).fold(1.0, f32::min),
            },
            diffuse,
            normal,
            sources: g.iter().flat_map(|&u| units[u].names.clone()).collect(),
            source_ids: g.iter().flat_map(|&u| units[u].ids.clone()).collect(),
        });
    }
    let mut vert_out = vec![0; mesh.uv.len()];
    for (i, uv) in mesh.uv.iter_mut().enumerate() {
        // Vertices only used by culled triangles have no unit; they are dropped later.
        let Some((m, xf)) = unit_of.get(&mesh.vert_mat[i]).and_then(|u| place.get(u)) else { continue };
        vert_out[i] = *m;
        if let Some([sx, sy, ox, oy]) = xf {
            *uv = [uv[0] * sx + ox, uv[1] * sy + oy];
        }
    }
    Ok((out, vert_out))
}
