//! Minimal glTF-binary / VRM reader: just enough to get geometry, skinning,
//! materials and the humanoid / spring bone tables out of VRM 0.x and 1.0 files.
use anyhow::{Context, Result, anyhow, bail};
use glam::{DMat4, DQuat, DVec3};
use serde_json::Value;
use std::collections::{HashMap, HashSet};

pub struct Node {
    pub name: String,
    pub parent: Option<usize>,
    pub children: Vec<usize>,
    pub mesh: Option<usize>,
    pub skin: Option<usize>,
    pub global: DMat4,
}

pub struct Prim {
    pub material: Option<usize>,
    pub node: usize,
    pub pos: Vec<DVec3>,
    pub normal: Vec<DVec3>,
    pub uv: Vec<[f32; 2]>,
    /// (node index, weight) influences per vertex.
    pub influences: Vec<Vec<(usize, f64)>>,
    pub indices: Vec<u32>,
    /// Has blend shapes: in practice this is the face.
    pub has_morphs: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub enum Alpha {
    Opaque,
    Mask,
    Blend,
}

pub struct Material {
    pub name: String,
    pub base_image: Option<usize>,
    pub normal_image: Option<usize>,
    pub color: [f32; 4],
    pub alpha: Alpha,
    pub cutoff: f32,
    pub double_sided: bool,
}

pub struct Vrm {
    pub title: String,
    pub author: String,
    pub version: &'static str,
    /// License restrictions the user should know about before uploading anything.
    pub license_notes: Vec<String>,
    pub nodes: Vec<Node>,
    /// VRM humanoid bone name -> node. Thumb names are normalised to the 0.x scheme.
    pub humanoid: HashMap<String, usize>,
    pub spring_nodes: HashSet<usize>,
    pub prims: Vec<Prim>,
    pub materials: Vec<Material>,
    pub images: Vec<Option<image::RgbaImage>>,
}

fn idx(v: &Value) -> Option<usize> {
    v.as_u64().map(|x| x as usize)
}
fn arr<'a>(v: &'a Value, key: &str) -> &'a [Value] {
    v[key].as_array().map(|a| a.as_slice()).unwrap_or(&[])
}
fn floats<const N: usize>(v: &Value, default: [f64; N]) -> [f64; N] {
    let mut out = default;
    if let Some(a) = v.as_array() {
        for (o, x) in out.iter_mut().zip(a) {
            *o = x.as_f64().unwrap_or(*o);
        }
    }
    out
}

struct Reader<'a> {
    json: &'a Value,
    bin: &'a [u8],
}

impl Reader<'_> {
    fn view(&self, i: usize) -> Result<(&[u8], usize)> {
        let v = self.json["bufferViews"].get(i).context("bufferView index out of range")?;
        if idx(&v["buffer"]).unwrap_or(0) != 0 {
            bail!("file refers to an external buffer; please re-export it as a single .vrm");
        }
        let off = idx(&v["byteOffset"]).unwrap_or(0);
        let len = idx(&v["byteLength"]).context("bufferView without length")?;
        let end = off.checked_add(len).context("bad bufferView")?;
        let data = self.bin.get(off..end).context("bufferView exceeds file size (truncated file?)")?;
        Ok((data, idx(&v["byteStride"]).unwrap_or(0)))
    }

    /// Reads any accessor as rows of f64, honouring normalisation, strides and sparse data.
    fn accessor(&self, i: usize) -> Result<Vec<[f64; 16]>> {
        let a = self.json["accessors"].get(i).context("accessor index out of range")?;
        let count = idx(&a["count"]).context("accessor without count")?;
        let comps = match a["type"].as_str().unwrap_or("") {
            "SCALAR" => 1,
            "VEC2" => 2,
            "VEC3" => 3,
            "VEC4" => 4,
            "MAT4" => 16,
            t => bail!("unsupported accessor type {t:?}"),
        };
        let ctype = a["componentType"].as_u64().unwrap_or(0);
        let norm = a["normalized"].as_bool().unwrap_or(false);
        if count > self.bin.len() && a["bufferView"].is_u64() {
            bail!("accessor count is larger than the file");
        }
        let mut out = vec![[0.0; 16]; count];
        if let Some(bv) = idx(&a["bufferView"]) {
            let (data, stride) = self.view(bv)?;
            let start = idx(&a["byteOffset"]).unwrap_or(0);
            Self::rows(data, start, stride, comps, ctype, norm, |r, c, v| out[r][c] = v, count)?;
        }
        let sp = &a["sparse"];
        if let Some(n) = idx(&sp["count"]) {
            let (si, sv) = (&sp["indices"], &sp["values"]);
            let mut which = vec![0usize; n.min(count)];
            let n = which.len();
            let (d, _) = self.view(idx(&si["bufferView"]).context("sparse indices")?)?;
            let ct = si["componentType"].as_u64().unwrap_or(0);
            let off = idx(&si["byteOffset"]).unwrap_or(0);
            Self::rows(d, off, 0, 1, ct, false, |r, _, v| which[r] = v as usize, n)?;
            if which.iter().any(|&w| w >= count) {
                bail!("sparse accessor index out of range");
            }
            let (d, _) = self.view(idx(&sv["bufferView"]).context("sparse values")?)?;
            let off = idx(&sv["byteOffset"]).unwrap_or(0);
            Self::rows(d, off, 0, comps, ctype, norm, |r, c, v| out[which[r]][c] = v, n)?;
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn rows(
        data: &[u8],
        start: usize,
        stride: usize,
        comps: usize,
        ctype: u64,
        norm: bool,
        mut put: impl FnMut(usize, usize, f64),
        count: usize,
    ) -> Result<()> {
        let size = match ctype {
            5120 | 5121 => 1,
            5122 | 5123 => 2,
            5125 | 5126 => 4,
            t => bail!("unsupported component type {t}"),
        };
        let stride = if stride == 0 { size * comps } else { stride };
        for r in 0..count {
            let row = data
                .get(start + r * stride..)
                .and_then(|d| d.get(..size * comps))
                .context("accessor exceeds its bufferView (truncated file?)")?;
            for c in 0..comps {
                let b = &row[c * size..];
                let (v, max) = match ctype {
                    5120 => (b[0] as i8 as f64, 127.0),
                    5121 => (b[0] as f64, 255.0),
                    5122 => (i16::from_le_bytes([b[0], b[1]]) as f64, 32767.0),
                    5123 => (u16::from_le_bytes([b[0], b[1]]) as f64, 65535.0),
                    5125 => (u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64, 1.0),
                    _ => (f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64, 1.0),
                };
                put(r, c, if norm { (v / max).max(-1.0) } else { v });
            }
        }
        Ok(())
    }
}

pub fn load(data: &[u8]) -> Result<Vrm> {
    if data.len() < 20 || &data[..4] != b"glTF" {
        bail!("this is not a .vrm file (missing glTF header)");
    }
    let u32_at = |o: usize| -> Option<usize> {
        data.get(o..o + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)
    };
    let (mut json, mut bin): (Option<Value>, &[u8]) = (None, &[]);
    let mut o = 12;
    while let (Some(len), Some(kind)) = (u32_at(o), u32_at(o + 4)) {
        let chunk = data.get(o + 8..o + 8 + len).context("file is truncated")?;
        match kind {
            0x4E4F534A => json = Some(serde_json::from_slice(chunk).context("bad JSON in file")?),
            0x004E4942 if bin.is_empty() => bin = chunk,
            _ => {}
        }
        o += 8 + len.next_multiple_of(4);
    }
    let json = json.context("file has no glTF JSON chunk")?;
    for e in arr(&json, "extensionsRequired").iter().filter_map(|e| e.as_str()) {
        if matches!(e, "KHR_draco_mesh_compression" | "EXT_meshopt_compression" | "KHR_texture_basisu") {
            bail!("this file is compressed with {e}; please export an uncompressed VRM from VRoid Studio");
        }
    }
    let r = Reader { json: &json, bin };

    let nodes = read_nodes(&json)?;
    let ext = &json["extensions"];
    let v0 = &ext["VRM"];
    let v1 = &ext["VRMC_vrm"];
    let mut humanoid = HashMap::new();
    let version = if v1.is_object() {
        for (name, b) in v1["humanoid"]["humanBones"].as_object().context("VRM has no humanoid bones")? {
            // VRM 1.0 renamed the thumb joints: Metacarpal/Proximal/Distal.
            let name = name.replace("ThumbProximal", "ThumbIntermediate").replace("ThumbMetacarpal", "ThumbProximal");
            if let Some(n) = idx(&b["node"]) {
                humanoid.insert(name, n);
            }
        }
        "1.0"
    } else if v0.is_object() {
        for b in arr(&v0["humanoid"], "humanBones") {
            if let (Some(name), Some(n)) = (b["bone"].as_str(), idx(&b["node"])) {
                humanoid.insert(name.to_string(), n);
            }
        }
        "0.x"
    } else {
        bail!("this is a plain glTF model without VRM avatar data; export it as .vrm from VRoid Studio");
    };
    humanoid.retain(|_, n| *n < nodes.len());

    // Spring bones: 0.x lists chain roots, 1.0 lists every joint.
    let mut spring_nodes = HashSet::new();
    let mut stack: Vec<usize> = arr(&v0["secondaryAnimation"], "boneGroups")
        .iter()
        .flat_map(|g| arr(g, "bones").iter().filter_map(idx))
        .collect();
    while let Some(n) = stack.pop() {
        if n < nodes.len() && spring_nodes.insert(n) {
            stack.extend(&nodes[n].children);
        }
    }
    for s in arr(&ext["VRMC_springBone"], "springs") {
        spring_nodes.extend(arr(s, "joints").iter().filter_map(|j| idx(&j["node"])).filter(|n| *n < nodes.len()));
    }

    let images = arr(&json, "images")
        .iter()
        .map(|im| {
            let (bytes, _) = r.view(idx(&im["bufferView"])?).ok()?;
            Some(image::load_from_memory(bytes).ok()?.to_rgba8())
        })
        .collect::<Vec<_>>();
    let tex_image = |t: &Value| -> Option<usize> {
        let t = json["textures"].get(idx(&t["index"])?)?;
        idx(&t["source"]).or_else(|| idx(&t["extensions"]["EXT_texture_webp"]["source"]))
    };
    let mut materials = Vec::new();
    let mut uv_xf = Vec::new();
    let mut uv_set = Vec::new();
    for (i, m) in arr(&json, "materials").iter().enumerate() {
        let pbr = &m["pbrMetallicRoughness"];
        let base = &pbr["baseColorTexture"];
        let mut cutoff = m["alphaCutoff"].as_f64();
        if let Some(p) = v0["materialProperties"].get(i) {
            cutoff = p["floatProperties"]["_Cutoff"].as_f64().or(cutoff);
        }
        let xf = &base["extensions"]["KHR_texture_transform"];
        uv_xf.push((
            floats(&xf["offset"], [0.0, 0.0]),
            floats(&xf["scale"], [1.0, 1.0]),
            xf["rotation"].as_f64().unwrap_or(0.0),
        ));
        uv_set.push(idx(&xf["texCoord"]).or_else(|| idx(&base["texCoord"])).unwrap_or(0));
        materials.push(Material {
            name: m["name"].as_str().unwrap_or("Material").to_string(),
            base_image: tex_image(base),
            normal_image: tex_image(&m["normalTexture"]),
            color: floats(&pbr["baseColorFactor"], [1.0; 4]).map(|c| c as f32),
            alpha: match m["alphaMode"].as_str() {
                Some("MASK") => Alpha::Mask,
                Some("BLEND") => Alpha::Blend,
                _ => Alpha::Opaque,
            },
            cutoff: cutoff.unwrap_or(0.5) as f32,
            double_sided: m["doubleSided"].as_bool().unwrap_or(false),
        });
    }

    // Morphs of the neutral expression: ((node, mesh), target) -> weight. VRoid's plain mesh is
    // not quite its neutral face; the expression is.
    let mut neutral: Vec<(Option<usize>, Option<usize>, usize, f64)> = Vec::new();
    for b in arr(&v1["expressions"]["preset"]["neutral"], "morphTargetBinds") {
        if let (Some(n), Some(i)) = (idx(&b["node"]), idx(&b["index"])) {
            neutral.push((Some(n), None, i, b["weight"].as_f64().unwrap_or(0.0)));
        }
    }
    for g in arr(&v0["blendShapeMaster"], "blendShapeGroups").iter().filter(|g| g["presetName"].as_str().is_some_and(|p| p.eq_ignore_ascii_case("neutral"))) {
        for b in arr(g, "binds") {
            if let (Some(m), Some(i)) = (idx(&b["mesh"]), idx(&b["index"])) {
                neutral.push((None, Some(m), i, b["weight"].as_f64().unwrap_or(0.0) / 100.0));
            }
        }
    }

    let mut prims = Vec::new();
    for (ni, node) in nodes.iter().enumerate() {
        let Some(mi) = node.mesh else { continue };
        let mesh = json["meshes"].get(mi).context("mesh index out of range")?;
        let mut morphs: Vec<(usize, f64)> = neutral.iter().filter(|b| b.0.is_none_or(|n| n == ni) && b.1.is_none_or(|m| m == mi)).map(|b| (b.2, b.3)).collect();
        if morphs.is_empty() {
            // No neutral expression: the pose the file itself starts in.
            let start = if arr(&json["nodes"][ni], "weights").is_empty() { arr(mesh, "weights") } else { arr(&json["nodes"][ni], "weights") };
            morphs = start.iter().enumerate().map(|(i, w)| (i, w.as_f64().unwrap_or(0.0))).collect();
        }
        morphs.retain(|m| m.1.abs() > 1e-6);
        let skin = match node.skin {
            Some(s) => {
                let s = json["skins"].get(s).context("skin index out of range")?;
                let joints: Vec<usize> = arr(s, "joints").iter().filter_map(idx).collect();
                if joints.iter().any(|&j| j >= nodes.len()) {
                    bail!("skin refers to a missing bone");
                }
                let ibm: Vec<DMat4> = match idx(&s["inverseBindMatrices"]) {
                    Some(a) => r.accessor(a)?.iter().map(DMat4::from_cols_array).collect(),
                    None => vec![DMat4::IDENTITY; joints.len()],
                };
                if ibm.len() < joints.len() {
                    bail!("skin has too few bind matrices");
                }
                Some((joints, ibm))
            }
            None => None,
        };
        // VRoid stores one shared vertex buffer per mesh: cache accessors across primitives.
        let mut cache: HashMap<usize, Vec<[f64; 16]>> = HashMap::new();
        for p in arr(mesh, "primitives") {
            if p["mode"].as_u64().unwrap_or(4) != 4 {
                continue;
            }
            let at = &p["attributes"];
            let mat = idx(&p["material"]).filter(|m| *m < materials.len());
            let uv_name = format!("TEXCOORD_{}", mat.map_or(0, |m| uv_set[m]));
            for k in ["POSITION", "NORMAL", &uv_name, "JOINTS_0", "WEIGHTS_0", "JOINTS_1", "WEIGHTS_1"] {
                if let Some(a) = idx(&at[k])
                    && let std::collections::hash_map::Entry::Vacant(e) = cache.entry(a)
                {
                    e.insert(r.accessor(a)?);
                }
            }
            let targets = arr(p, "targets");
            for (t, _) in &morphs {
                for a in ["POSITION", "NORMAL"].iter().filter_map(|k| idx(&targets.get(*t)?[*k])) {
                    if let std::collections::hash_map::Entry::Vacant(e) = cache.entry(a) {
                        e.insert(r.accessor(a)?);
                    }
                }
            }
            let morph = |k: &str, i: usize| -> DVec3 {
                let part = |(t, w): &(usize, f64)| Some(DVec3::from_slice(&cache.get(&idx(&targets.get(*t)?[k])?)?.get(i)?[..3]) * *w);
                morphs.iter().filter_map(part).sum()
            };
            let get = |k: &str| idx(&at[k]).and_then(|a| cache.get(&a));
            let pos = get("POSITION").context("mesh without positions")?;
            let all: Vec<u32> = match idx(&p["indices"]) {
                Some(a) => r.accessor(a)?.iter().map(|v| v[0] as u32).collect(),
                None => (0..pos.len() as u32).collect(),
            };
            let mut remap: HashMap<u32, u32> = HashMap::new();
            let mut used = Vec::new();
            let mut indices = Vec::with_capacity(all.len());
            for t in all.chunks_exact(3) {
                for &i in t {
                    if i as usize >= pos.len() {
                        bail!("mesh index out of range");
                    }
                    indices.push(*remap.entry(i).or_insert_with(|| {
                        used.push(i as usize);
                        used.len() as u32 - 1
                    }));
                }
            }
            let mut out = Prim {
                material: mat,
                node: ni,
                pos: vec![],
                normal: vec![],
                uv: vec![],
                influences: vec![],
                indices,
                has_morphs: !arr(p, "targets").is_empty(),
            };
            let (normals, uvs) = (get("NORMAL"), get(&uv_name));
            for &i in &used {
                let p0 = DVec3::from_slice(&pos[i]) + morph("POSITION", i);
                let n0 = normals.and_then(|n| n.get(i)).map_or(DVec3::ZERO, |n| DVec3::from_slice(n) + morph("NORMAL", i));
                let mut inf: Vec<(usize, f64)> = Vec::new();
                let mut m = DMat4::ZERO;
                if let Some((joints, ibm)) = &skin {
                    for s in ["0", "1"] {
                        let (j, w) = (get(&format!("JOINTS_{s}")), get(&format!("WEIGHTS_{s}")));
                        let (Some(j), Some(w)) = (j.and_then(|j| j.get(i)), w.and_then(|w| w.get(i))) else { continue };
                        for c in 0..4 {
                            if w[c] > 0.0 {
                                let ji = j[c] as usize;
                                let n = *joints.get(ji).context("vertex refers to a missing joint")?;
                                inf.push((n, w[c]));
                                m += nodes[n].global * ibm[ji] * w[c];
                            }
                        }
                    }
                }
                let total: f64 = inf.iter().map(|x| x.1).sum();
                if total > 1e-6 {
                    inf.iter_mut().for_each(|x| x.1 /= total);
                    m *= 1.0 / total;
                } else {
                    inf = vec![(ni, 1.0)];
                    m = node.global;
                }
                out.pos.push(m.transform_point3(p0));
                out.normal.push(m.transform_vector3(n0).normalize_or_zero());
                let mut uv = uvs.and_then(|u| u.get(i)).map_or([0.0; 2], |u| [u[0], u[1]]);
                if let Some(m) = mat {
                    let (o, s, rot) = uv_xf[m];
                    let (sn, cs) = rot.sin_cos();
                    let (x, y) = (uv[0] * s[0], uv[1] * s[1]);
                    uv = [cs * x + sn * y + o[0], -sn * x + cs * y + o[1]];
                }
                out.uv.push(uv.map(|c| if c.is_finite() { c as f32 } else { 0.0 }));
                out.influences.push(inf);
            }
            if out.pos.iter().any(|p| !p.is_finite()) {
                bail!("mesh contains invalid vertex positions");
            }
            if normals.is_none() {
                out.normal = smooth_normals(&out.pos, &out.indices);
            }
            prims.push(out);
        }
    }
    if prims.is_empty() {
        bail!("the file contains no meshes");
    }

    let meta = if v1.is_object() { &v1["meta"] } else { &v0["meta"] };
    let s = |k: &str| meta[k].as_str().unwrap_or("").trim().to_string();
    Ok(Vrm {
        title: if v1.is_object() { s("name") } else { s("title") },
        author: match meta["authors"].as_array() {
            Some(a) => a.iter().filter_map(|x| x.as_str()).collect::<Vec<_>>().join(", "),
            None => s("author"),
        },
        version,
        license_notes: license_notes(meta),
        nodes,
        humanoid,
        spring_nodes,
        prims,
        materials,
        images,
    })
}

fn license_notes(meta: &Value) -> Vec<String> {
    let mut out = Vec::new();
    let is = |k: &str, vals: &[&str]| meta[k].as_str().is_some_and(|v| vals.contains(&v));
    if is("allowedUserName", &["OnlyAuthor", "ExplicitlyLicensedPerson"])
        || is("avatarPermission", &["onlyAuthor", "onlySeparatelyLicensedPerson"])
    {
        out.push("The avatar's license only lets its author (or people they licensed) use it.".into());
    }
    let url = meta["otherPermissionUrl"].as_str().unwrap_or("");
    if is("modification", &["prohibited"]) || url.contains("modification=disallow") {
        out.push("The avatar's license does not allow modification.".into());
    }
    if is("licenseName", &["Redistribution_Prohibited"])
        || meta["allowRedistribution"].as_bool() == Some(false)
        || url.contains("redistribution=disallow")
    {
        out.push("The avatar's license does not allow redistribution, which a public Workshop upload may count as.".into());
    }
    out
}

fn read_nodes(json: &Value) -> Result<Vec<Node>> {
    let raw = arr(json, "nodes");
    let mut nodes: Vec<Node> = raw
        .iter()
        .map(|n| Node {
            name: n["name"].as_str().unwrap_or("").to_string(),
            parent: None,
            children: arr(n, "children").iter().filter_map(idx).collect(),
            mesh: idx(&n["mesh"]),
            skin: idx(&n["skin"]),
            global: DMat4::IDENTITY,
        })
        .collect();
    for i in 0..nodes.len() {
        for c in nodes[i].children.clone() {
            let child = nodes.get_mut(c).ok_or_else(|| anyhow!("node index out of range"))?;
            if child.parent.replace(i).is_some() {
                bail!("node {c} has two parents");
            }
        }
    }
    let local: Vec<DMat4> = raw
        .iter()
        .map(|n| {
            if n["matrix"].is_array() {
                return DMat4::from_cols_array(&floats(&n["matrix"], DMat4::IDENTITY.to_cols_array()));
            }
            let q = DQuat::from_array(floats(&n["rotation"], [0.0, 0.0, 0.0, 1.0]));
            DMat4::from_scale_rotation_translation(
                floats(&n["scale"], [1.0; 3]).into(),
                if q.length_squared() > 1e-9 { q.normalize() } else { DQuat::IDENTITY },
                floats(&n["translation"], [0.0; 3]).into(),
            )
        })
        .collect();
    let mut stack: Vec<(usize, DMat4)> =
        (0..nodes.len()).filter(|&i| nodes[i].parent.is_none()).map(|i| (i, DMat4::IDENTITY)).collect();
    let mut seen = 0;
    while let Some((i, m)) = stack.pop() {
        seen += 1;
        nodes[i].global = m * local[i];
        let g = nodes[i].global;
        stack.extend(nodes[i].children.iter().map(|&c| (c, g)));
    }
    if seen != nodes.len() {
        bail!("node hierarchy contains a loop");
    }
    Ok(nodes)
}

fn smooth_normals(pos: &[DVec3], indices: &[u32]) -> Vec<DVec3> {
    let mut n = vec![DVec3::ZERO; pos.len()];
    for t in indices.chunks_exact(3) {
        let [a, b, c] = [t[0], t[1], t[2]].map(|i| i as usize);
        let f = (pos[b] - pos[a]).cross(pos[c] - pos[a]);
        for i in [a, b, c] {
            n[i] += f;
        }
    }
    n.iter().map(|v| v.normalize_or(DVec3::Y)).collect()
}
