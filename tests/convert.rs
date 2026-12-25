//! End-to-end tests on a synthetic avatar, so no third-party model has to live in the repo.
use glam::DVec3;
use serde_json::{Value, json};
use vroid2tower::convert::{Mesh, Model, Options, POSES, convert, tower_count};
use vroid2tower::texture::{self, Place};
use vroid2tower::{dae, rig_data::BONES};

struct Spec {
    v1: bool,
    /// Grid resolution of the torso sheet: drives the vertex count.
    grid: usize,
    materials: usize,
    chest: bool,
    arm_droop: f64,
    /// Turns the bone markers into the inside of a mouth of this size, and gives the mesh a
    /// neutral expression that moves everything 5 cm sideways.
    mouth: Option<f64>,
}

impl Default for Spec {
    fn default() -> Self {
        Spec { v1: true, grid: 6, materials: 2, chest: true, arm_droop: 0.0, mouth: None }
    }
}

const FINGERS: [&str; 5] = ["Thumb", "Index", "Middle", "Ring", "Little"];

/// A VRM 1.0-style avatar facing +Z (left = +X), or the same one turned around for VRM 0.x.
fn avatar(s: &Spec) -> Vec<u8> {
    let mut names: Vec<(String, Option<usize>, DVec3)> = vec![];
    let mut add = |n: &str, p: Option<usize>, at: [f64; 3]| {
        names.push((n.to_string(), p, DVec3::from(at)));
        names.len() - 1
    };
    let hips = add("hips", None, [0.0, 0.9, 0.0]);
    let mut spine = add("spine", Some(hips), [0.0, 1.0, 0.0]);
    if s.chest {
        spine = add("chest", Some(spine), [0.0, 1.1, 0.0]);
        spine = add("upperChest", Some(spine), [0.0, 1.2, 0.0]);
    }
    let neck = add("neck", Some(spine), [0.0, 1.35, 0.0]);
    let head = add("head", Some(neck), [0.0, 1.43, 0.0]);
    let hair = add("Hair_Sec", Some(head), [0.0, 1.5, -0.1]);
    add("Hair_Sec_end", Some(hair), [0.0, 1.2, -0.12]);
    for (side, x) in [("left", 1.0), ("right", -1.0)] {
        let n = |b: &str| format!("{side}{b}");
        let up = add(&n("UpperLeg"), Some(hips), [0.08 * x, 0.85, 0.0]);
        let lo = add(&n("LowerLeg"), Some(up), [0.08 * x, 0.45, 0.01]);
        let ft = add(&n("Foot"), Some(lo), [0.08 * x, 0.08, -0.02]);
        add(&n("Toes"), Some(ft), [0.08 * x, 0.02, 0.09]);
        let sh = add(&n("Shoulder"), Some(spine), [0.03 * x, 1.3, 0.0]);
        let (sn, cs) = s.arm_droop.to_radians().sin_cos();
        let arm = |d: f64, z: f64| [(0.12 + d * cs) * x, 1.3 - d * sn, z];
        let ua = add(&n("UpperArm"), Some(sh), arm(0.0, 0.0));
        let la = add(&n("LowerArm"), Some(ua), arm(0.23, 0.0));
        let ha = add(&n("Hand"), Some(la), arm(0.45, 0.0));
        for (i, f) in FINGERS.iter().enumerate() {
            let z = 0.03 - 0.015 * i as f64;
            // VRM 1.0 renamed the thumb segments.
            let segs = if *f == "Thumb" && s.v1 { ["Metacarpal", "Proximal", "Distal"] } else { ["Proximal", "Intermediate", "Distal"] };
            let mut p = ha;
            for (k, g) in segs.iter().enumerate() {
                p = add(&n(&format!("{f}{g}")), Some(p), arm(0.52 + 0.025 * k as f64, z));
            }
        }
    }
    if !s.v1 {
        names.iter_mut().for_each(|n| n.2 = DVec3::new(-n.2.x, n.2.y, -n.2.z));
    }

    // Geometry: a small tetrahedron on every bone, plus a sheet that spans spine and head.
    let (mut pos, mut joint, mut uv, mut tris) = (vec![], vec![], vec![], vec![]);
    let flip = if s.v1 { 1.0 } else { -1.0 };
    for (i, (_, _, p)) in names.iter().enumerate() {
        let b = pos.len() as u32;
        for d in [[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, 0.0, 0.01]] {
            pos.push(*p + DVec3::from(d) * s.mouth.map_or(1.0, |m| m * 100.0));
            joint.push(i);
            uv.push([0.2 + d[0] as f32 * 10.0, 0.2 + d[1] as f32 * 10.0]);
        }
        tris.extend([[b, b + 2, b + 1], [b, b + 1, b + 3], [b, b + 3, b + 2], [b + 1, b + 2, b + 3]]);
    }
    let bone_tris = tris.len();
    let base = pos.len() as u32;
    let g = s.grid;
    for y in 0..=g {
        for x in 0..=g {
            let (u, v) = (x as f64 / g as f64, y as f64 / g as f64);
            let bump = (u * 9.0).sin() * (v * 7.0).cos() * 0.01;
            pos.push(DVec3::new((u - 0.5) * 0.3 * flip, 1.0 + v * 0.6, (0.1 + bump) * flip));
            joint.push(if v < 0.6 { spine } else { hair });
            uv.push([u as f32, v as f32]);
        }
    }
    for y in 0..g as u32 {
        for x in 0..g as u32 {
            let a = base + y * (g as u32 + 1) + x;
            let b = a + g as u32 + 1;
            tris.extend([[a, a + 1, b + 1], [a, b + 1, b]]);
        }
    }

    let mut bin: Vec<u8> = vec![];
    let mut views: Vec<Value> = vec![];
    let mut accs: Vec<Value> = vec![];
    let mut push = |data: Vec<u8>, count: usize, ct: u32, ty: &str| {
        views.push(json!({"buffer": 0, "byteOffset": bin.len(), "byteLength": data.len()}));
        bin.extend(data);
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        accs.push(json!({"bufferView": views.len() - 1, "componentType": ct, "count": count, "type": ty}));
        accs.len() - 1
    };
    let f32s = |v: &[f64]| v.iter().flat_map(|x| (*x as f32).to_le_bytes()).collect::<Vec<u8>>();
    let n = pos.len();
    let ap = push(f32s(&pos.iter().flat_map(|p| p.to_array()).collect::<Vec<_>>()), n, 5126, "VEC3");
    let au = push(uv.iter().flatten().flat_map(|x| x.to_le_bytes()).collect(), n, 5126, "VEC2");
    let aj = push(joint.iter().flat_map(|j| [*j as u16, 0, 0, 0]).flat_map(|x| x.to_le_bytes()).collect(), n, 5123, "VEC4");
    // Not normalised on purpose: the converter has to fix that.
    let aw = push(f32s(&[0.5, 0.0, 0.0, 0.0].repeat(n)), n, 5126, "VEC4");
    let ibm: Vec<f64> = names.iter().flat_map(|n| glam::DMat4::from_translation(-n.2).to_cols_array()).collect();
    let ab = push(f32s(&ibm), names.len(), 5126, "MAT4");
    let shift = push(f32s(&[0.05 * flip, 0.0, 0.0].repeat(n)), n, 5126, "VEC3");
    let mut prims = vec![];
    let sheet = &tris[bone_tris..];
    let per = sheet.len().div_ceil(s.materials - 1).max(1);
    for (m, t) in std::iter::once(&tris[..bone_tris]).chain(sheet.chunks(per)).enumerate() {
        let ai = push(t.iter().flatten().flat_map(|i| i.to_le_bytes()).collect(), t.len() * 3, 5125, "SCALAR");
        prims.push(json!({"attributes": {"POSITION": ap, "TEXCOORD_0": au, "JOINTS_0": aj, "WEIGHTS_0": aw}, "indices": ai, "material": m, "targets": if s.mouth.is_some() { json!([{"POSITION": aw}, {"POSITION": shift}]) } else { json!([]) }}));
    }
    // Image: left 95% opaque, right edge fully transparent.
    let img = image::RgbaImage::from_fn(64, 64, |x, y| image::Rgba([x as u8 * 4, y as u8 * 4, 90, if x < 40 { 255 } else { 0 }]));
    let mut png = std::io::Cursor::new(vec![]);
    img.write_to(&mut png, image::ImageFormat::Png).unwrap();
    push(png.into_inner(), 0, 5121, "SCALAR");
    accs.pop();
    let img_view = views.len() - 1;

    let world: Vec<DVec3> = names.iter().map(|n| n.2).collect();
    let mut nodes: Vec<Value> = names
        .iter()
        .enumerate()
        .map(|(i, (n, p, w))| {
            let kids: Vec<usize> = (0..names.len()).filter(|&c| names[c].1 == Some(i)).collect();
            let mut o = json!({"name": n, "translation": (*w - p.map_or(DVec3::ZERO, |p| world[p])).to_array()});
            if !kids.is_empty() {
                o["children"] = json!(kids);
            }
            o
        })
        .collect();
    nodes.push(json!({"name": "mesh", "mesh": 0, "skin": 0}));
    let human: Vec<(usize, &str)> = names.iter().enumerate().filter(|n| !n.1.0.contains("_Sec")).map(|(i, n)| (i, n.0.as_str())).collect();
    let ext = if s.v1 {
        let bones: serde_json::Map<String, Value> = human.iter().map(|(i, n)| (n.to_string(), json!({"node": i}))).collect();
        json!({"VRMC_vrm": {"specVersion": "1.0", "humanoid": {"humanBones": bones}, "meta": {"name": "Test", "authors": ["A", "B"], "modification": "prohibited"}},
               "VRMC_springBone": {"springs": [{"joints": [{"node": hair}, {"node": hair + 1}]}]}})
    } else {
        let bones: Vec<Value> = human.iter().map(|(i, n)| json!({"bone": n, "node": i})).collect();
        json!({"VRM": {"humanoid": {"humanBones": bones}, "meta": {"title": "Test", "author": "A"}, "secondaryAnimation": {"boneGroups": [{"bones": [hair]}]}}})
    };
    let mats: Vec<Value> = (0..s.materials)
        .map(|i| json!({"name": format!("Mat {i} (Instance)"), "alphaMode": if i == 0 { "OPAQUE" } else { "MASK" }, "doubleSided": i > 0,
            "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "baseColorFactor": [1.0, 1.0 - i as f64 * 0.03, 1.0, 1.0]}}))
        .collect();
    let (mut ext, mut mats) = (ext, mats);
    if s.mouth.is_some() {
        mats[0]["name"] = json!("N00_000_00_FaceMouth_00_FACE (Instance)");
        if s.v1 {
            ext["VRMC_vrm"]["expressions"] = json!({"preset": {"neutral": {"morphTargetBinds": [{"node": names.len(), "index": 1, "weight": 1.0}]}}});
        } else {
            ext["VRM"]["blendShapeMaster"] = json!({"blendShapeGroups": [{"presetName": "neutral", "binds": [{"mesh": 0, "index": 1, "weight": 100}]}]});
        }
    }
    let doc = json!({"asset": {"version": "2.0"}, "nodes": nodes, "meshes": [{"primitives": prims}],
        "skins": [{"joints": (0..names.len()).collect::<Vec<_>>(), "inverseBindMatrices": ab}],
        "materials": mats, "textures": [{"source": 0}], "images": [{"bufferView": img_view, "mimeType": "image/png"}],
        "bufferViews": views, "accessors": accs, "buffers": [{"byteLength": bin.len()}], "extensions": ext});
    let mut js = serde_json::to_vec(&doc).unwrap();
    while js.len() % 4 != 0 {
        js.push(b' ');
    }
    let mut out = b"glTF".to_vec();
    out.extend([2u32, (28 + js.len() + bin.len()) as u32, js.len() as u32, 0x4E4F534A].iter().flat_map(|x| x.to_le_bytes()));
    out.extend(js);
    out.extend([bin.len() as u32, 0x004E4942].iter().flat_map(|x| x.to_le_bytes()));
    out.extend(bin);
    out
}

fn bone<'a>(m: &'a Model, n: &str) -> &'a vroid2tower::rig::Bone {
    m.bones.iter().find(|b| b.name == n).unwrap_or_else(|| panic!("no bone {n}"))
}

/// Everything Tower's documentation asks for.
fn check(m: &Model) {
    assert!(m.mesh.pos.len() <= m.tower_verts && m.tower_verts <= 30_000, "{} vertices", m.tower_verts);
    assert!(m.materials.len() <= 10);
    assert_eq!(m.bones.iter().filter(|b| b.parent.is_none()).count(), 1);
    assert_eq!(m.bones[0].name, "root");
    for b in m.bones.iter().filter(|b| !b.name.starts_with("spring_")) {
        let t = BONES.iter().find(|t| t.0 == b.name).expect("official bone name");
        assert_eq!(b.parent.map_or("", |p| m.bones[p].name.as_str()), t.1, "parent of {}", b.name);
        assert!((b.rot.y_axis - DVec3::from(t.3[1])).length() < 1e-6, "{} was rotated", b.name);
    }
    for w in &m.mesh.weights {
        assert!((w.iter().map(|x| x.1).sum::<f64>() - 1.0).abs() < 1e-6);
        assert!(w.len() <= 8);
    }
    assert!(m.mesh.pos.iter().map(|p| p.z).fold(f64::MAX, f64::min).abs() < 0.02, "stands on the floor");
    assert!(m.length_error < 1e-6, "proportions changed by {}", m.length_error);
    for t in &m.materials {
        assert!(t.diffuse.width().is_power_of_two() && t.diffuse.width() == t.diffuse.height());
        assert!(t.name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'));
    }
    let left = bone(m, "hand_l").pos;
    assert!(left.x > 0.0, "left is +X");
    assert!(bone(m, "ball_l").pos.y < bone(m, "foot_l").pos.y, "faces -Y");
}

#[test]
fn both_vrm_versions_give_the_same_model() {
    let a = convert(&avatar(&Spec::default()), &Options::default()).unwrap();
    let b = convert(&avatar(&Spec { v1: false, ..Default::default() }), &Options::default()).unwrap();
    check(&a);
    check(&b);
    assert_eq!((a.vrm_version, b.vrm_version), ("1.0", "0.x"));
    assert_eq!(a.bones.len(), b.bones.len());
    for (x, y) in a.bones.iter().zip(&b.bones) {
        assert_eq!(x.name, y.name);
        assert!(x.pos.distance(y.pos) < 1e-3, "{}: {} vs {}", x.name, x.pos, y.pos);
    }
    assert_eq!(a.license_notes.len(), 1, "modification=prohibited is reported");
}

#[test]
fn a_pose_is_straightened_without_stretching() {
    let m = convert(&avatar(&Spec { arm_droop: 40.0, ..Default::default() }), &Options::default()).unwrap();
    check(&m);
    let (u, h) = (bone(&m, "upperarm_l").pos, bone(&m, "hand_l").pos);
    assert!((u.z - h.z).abs() < 0.5, "arm is level: {u} {h}");
    assert!((bone(&m, "lowerarm_l").pos.distance(u) - 23.0).abs() < 1e-3);
}

#[test]
fn too_many_vertices_are_simplified_close_to_the_budget() {
    let o = Options { max_verts: 20_000, ..Default::default() };
    let m = convert(&avatar(&Spec { grid: 230, ..Default::default() }), &o).unwrap();
    check(&m);
    assert!(m.simplified);
    assert!((14_000..=20_000).contains(&m.mesh.pos.len()), "{} vertices", m.mesh.pos.len());
}

#[test]
fn too_many_materials_are_atlased() {
    let m = convert(&avatar(&Spec { materials: 25, grid: 30, ..Default::default() }), &Options::default()).unwrap();
    check(&m);
    assert_eq!(m.materials.len(), 10);
    let atlas = m.materials.iter().position(|t| t.name.starts_with("Atlas")).unwrap();
    for (uv, mat) in m.mesh.uv.iter().zip(&m.mesh.mat) {
        assert!(*mat != atlas || uv.iter().all(|c| (0.0..=1.0).contains(c)));
    }
}

#[test]
fn transparent_triangles_are_dropped() {
    let m = convert(&avatar(&Spec { grid: 40, ..Default::default() }), &Options { backfaces: false, smooth: false, ..Default::default() }).unwrap();
    // Everything right of x=40/64 of the sheet is invisible.
    let kept = m.mesh.tris.len() as f64 / m.source_tris as f64;
    assert!((0.6..0.8).contains(&kept), "{kept}");
}

#[test]
fn springs_fold_into_the_head_or_stay_when_asked() {
    let file = avatar(&Spec::default());
    let head_weight = |m: &Model| {
        let h = m.bones.iter().position(|b| b.name == "head").unwrap();
        m.mesh.weights.iter().flatten().filter(|w| w.0 == h).count()
    };
    let a = convert(&file, &Options::default()).unwrap();
    let b = convert(&file, &Options { keep_springs: true, ..Default::default() }).unwrap();
    check(&b);
    assert_eq!((a.springs_kept, b.springs_kept), (0, 1));
    assert!(head_weight(&a) > head_weight(&b));
    assert_eq!(b.bones.last().unwrap().parent.map(|p| b.bones[p].name.as_str()), Some("head"));
}

#[test]
fn missing_optional_bones_are_filled_in() {
    let m = convert(&avatar(&Spec { chest: false, ..Default::default() }), &Options::default()).unwrap();
    check(&m);
    let z = |n: &str| bone(&m, n).pos.z;
    assert!(z("pelvis") < z("spine_01") && z("spine_01") < z("spine_02") && z("spine_02") < z("spine_03") && z("spine_03") < z("neck_01"));
}

#[test]
fn twist_bones_share_the_forearm() {
    let m = convert(&avatar(&Spec::default()), &Options { forearm_twist: true, ..Default::default() }).unwrap();
    check(&m);
    let i = |n: &str| m.bones.iter().position(|b| b.name == n).unwrap();
    let used = |n: &str| m.mesh.weights.iter().flatten().any(|w| w.0 == i(n));
    assert!(used("lowerarm_twist_01_l") && !used("lowerarm_l"));
}

#[test]
fn export_writes_consistent_files() {
    let m = convert(&avatar(&Spec::default()), &Options::default()).unwrap();
    let dir = std::env::temp_dir().join(format!("v2t-test-{}", std::process::id()));
    let p = dae::export(&m, &dir, "My: avatar/..").unwrap();
    assert_eq!(p.file_name().unwrap(), "My__avatar.dae");
    let text = std::fs::read_to_string(&p).unwrap();
    for t in &m.materials {
        assert!(p.with_file_name(format!("{}_Diffuse.png", t.name)).exists());
        assert!(text.contains(&format!("<init_from>{}_Diffuse.png</init_from>", t.name)));
    }
    assert!(!text.contains("NaN") && !text.contains("inf "));
    std::fs::remove_dir_all(dir).unwrap();
    for (pose, _) in POSES {
        assert!(m.posed(pose, 0.3).0.iter().all(|p| p.is_finite()));
    }
}

#[test]
fn broken_files_give_errors_not_crashes() {
    let good = avatar(&Spec::default());
    let o = Options::default();
    assert!(convert(b"", &o).is_err());
    assert!(convert(b"PK\x03\x04 definitely not a vrm file", &o).is_err());
    for cut in [15, 40, good.len() / 3, good.len() - 50] {
        assert!(convert(&good[..cut], &o).is_err(), "cut at {cut}");
    }
    // Corrupt bytes may or may not be noticed, but must never panic.
    for i in 0..60 {
        let mut f = good.clone();
        let at = 20 + (i * 7919) % (f.len() - 20);
        f[at] ^= 0x5A;
        let _ = convert(&f, &o);
    }
}

/// Two flat 40 x 40 cm sheets facing -Y: skin, and cloth in front of its left 28 cm.
/// `gap` gives the distance between them; returns what `layers::find` makes of it.
fn skin_under_cloth(gap: impl Fn(f64, f64) -> f64, cloth_bone: usize) -> (Vec<DVec3>, Vec<[u32; 3]>, usize, vroid2tower::layers::Layers) {
    let vrm = vroid2tower::vrm::load(&avatar(&Spec::default())).unwrap();
    let (mut pos, mut mat, mut weights, mut tris) = (vec![], vec![], vec![], vec![]);
    let mut skin_tris = 0;
    for (layer, columns) in [(0, 40), (1, 28)] {
        let base = pos.len() as u32;
        for z in 0..=40 {
            for x in 0..=columns {
                let (x, z) = (x as f64, z as f64);
                pos.push(DVec3::new(x, if layer == 0 { 0.0 } else { -gap(x, z) }, z));
                mat.push(layer * 1000); // 0 is opaque, and so is one that does not exist
                weights.push(vec![(if layer == 0 { 1 } else { cloth_bone }, 1.0)]);
            }
        }
        let w = columns as u32 + 1;
        for z in 0..40 {
            for x in 0..columns as u32 {
                let a = base + z * w + x;
                tris.extend([[a, a + 1, a + w + 1], [a, a + w + 1, a + w]]);
            }
        }
        if layer == 0 {
            skin_tris = tris.len();
        }
    }
    let n = pos.len();
    let s = vroid2tower::layers::Surface { pos: &pos, normal: &vec![-DVec3::Y; n], uv: &vec![[0.2, 0.2]; n], weights: &weights, mat: &mat, tris: &tris, keep: &vec![false; n], clear: &[] };
    let l = vroid2tower::layers::find(&vrm, &s);
    (pos, tris, skin_tris, l)
}

#[test]
fn covered_skin_is_removed_but_not_at_hems() {
    // 0.7 mm apart, and skin already poking out 0.5 mm in one spot, like in real VRoid avatars.
    let gap = |x: f64, z: f64| if (x - 12.0).abs() < 2.0 && (z - 20.0).abs() < 2.0 { -0.05 } else { 0.07 };
    let (pos, tris, skin, l) = skin_under_cloth(gap, 1);
    assert!(l.hidden[skin..].iter().all(|h| !h), "cloth stays");
    let right = |t: &[u32; 3]| t.iter().map(|&i| pos[i as usize].x).fold(0.0, f64::max);
    for (t, h) in tris[..skin].iter().zip(&l.hidden) {
        let (x, z) = (right(t), pos[t[0] as usize].z);
        assert!(!h || x <= 27.0, "skin at the hem has to stay, x={x}");
        assert!(*h || !(6.0..=25.0).contains(&x) || !(6.0..33.0).contains(&z), "covered skin left at {x}, {z}");
    }
    for t in &tris[..skin] {
        for &i in t.iter().filter(|&&i| pos[i as usize].x > 28.5) {
            assert_eq!(l.tuck[i as usize], DVec3::ZERO, "visible skin must not move");
            // The triangles up to x = 29 still touch the cloth's edge.
            assert!(!l.stacked[i as usize] || pos[i as usize].x < 29.5);
        }
    }
    assert!((0..pos.len()).any(|i| l.tuck[i].y > 0.3), "covered skin that stays is tucked in");
}

#[test]
fn skin_stays_under_cloth_that_moves_separately() {
    let (_, _, _, l) = skin_under_cloth(|_, _| 0.07, 2);
    assert!(l.hidden.iter().all(|h| !h));
    assert!(l.tuck.iter().all(|t| *t == DVec3::ZERO));
}

fn arranged(places: &[(usize, Place)]) -> anyhow::Result<Model> {
    let o = Options { arrange: places.iter().copied().collect(), ..Default::default() };
    convert(&avatar(&Spec { materials: 25, grid: 30, ..Default::default() }), &o)
}

#[test]
fn materials_are_arranged_as_asked() {
    use Place::*;
    let m = arranged(&[(3, Own), (4, Group(0)), (5, Group(0)), (6, Group(2)), (7, Group(2)), (8, Group(2))]).unwrap();
    check(&m);
    let with = |i: usize| m.materials.iter().find(|t| t.source_ids.contains(&i)).unwrap().source_ids.clone();
    assert_eq!(with(3), [3]);
    assert_eq!(with(4), [4, 5]);
    assert_eq!(with(6), [6, 7, 8]);
    assert!(m.materials.iter().any(|t| t.name == "Group_A") && m.materials.iter().any(|t| t.name == "Group_C"));
    // Every triangle still belongs to the output material its source went to.
    for (src, mat) in m.mesh.src.iter().zip(&m.mesh.mat) {
        assert!(m.materials[*mat].source_ids.contains(src));
    }
}

#[test]
fn arrangements_never_exceed_the_limit() {
    let own = |n: usize| (1..=n).map(|i| (i, Place::Own)).collect::<Vec<_>>();
    let m = arranged(&own(9)).unwrap();
    check(&m);
    assert_eq!(m.materials.len(), 10);
    assert!(arranged(&own(10)).is_err_and(|e| e.to_string().contains("more than Tower's 10")));
}

fn mesh(rows: &[([f64; 3], [f64; 3], [f32; 2], usize, usize)]) -> Mesh {
    // position, normal, uv, source material, bone; one far-off corner pair per vertex makes it a triangle
    let mut m = Mesh::default();
    for (k, (p, n, uv, src, bone)) in rows.iter().enumerate() {
        for c in 0..3 {
            m.pos.push(DVec3::from(*p) + DVec3::new(0.0, c as f64 * (k + 1) as f64, (c * c) as f64));
            m.normal.push(DVec3::from(*n));
            m.uv.push(*uv);
            m.src.push(*src);
            m.mat.push(0);
            m.weights.push(vec![(*bone, 1.0)]);
        }
        let b = k as u32 * 3;
        m.tris.push([b, b + 1, b + 2]);
    }
    m
}

#[test]
fn only_true_doubles_are_merged() {
    let (x, y) = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
    let o = [0.0; 3];
    let joined = |b, hair| {
        let mut m = mesh(&[(o, x, [0.1, 0.1], 1, 0), b]);
        m.merge_doubles(&[hair; 6], DVec3::new(0.0, -5.0, 0.0));
        (m.tris[0][0] == m.tris[1][0]).then(|| m.normal[0])
    };
    let n = joined((o, y, [0.1, 0.1], 1, 0), false).expect("same spot, same material");
    assert!((n - DVec3::new(1.0, 1.0, 0.0).normalize()).length() < 1e-9);
    assert_eq!(joined((o, y, [0.1, 0.1], 1, 0), true), Some(DVec3::Y), "hair keeps its outer side's shading");
    assert!(joined((o, y, [0.1, 0.1], 2, 0), false).is_none(), "another material, even in the same atlas");
    assert!(joined((o, y, [0.3, 0.1], 1, 0), false).is_none(), "texture seam");
    assert!(joined((o, y, [0.1, 0.1], 1, 1), false).is_none(), "moves with another bone");
    assert!(joined(([0.05, 0.0, 0.0], y, [0.1, 0.1], 1, 0), false).is_none(), "half a millimetre apart");
    assert!(joined((o, [-1.0, 0.0, 0.0], [0.1, 0.1], 1, 0), false).is_none(), "two sides of a sheet");
}

#[test]
fn face_is_neutral_and_closed_mouths_are_emptied() {
    for v1 in [true, false] {
        let middle = |mouth| {
            let m = convert(&avatar(&Spec { v1, mouth, ..Default::default() }), &Options { smooth: false, ..Default::default() }).unwrap();
            let sheet: Vec<f64> = (0..m.mesh.pos.len()).filter(|&i| m.mesh.src[i] == 1).map(|i| m.mesh.pos[i].x).collect();
            (sheet.iter().sum::<f64>() / sheet.len() as f64, m)
        };
        let (plain, _) = middle(None);
        let (closed, m) = middle(Some(0.0005));
        assert!((closed - plain - 5.0).abs() < 0.01, "neutral expression applied: {plain} -> {closed}");
        assert!(m.mouth_removed && !m.mesh.src.contains(&0));
        let (_, m) = middle(Some(0.03));
        assert!(!m.mouth_removed && m.mesh.src.contains(&0), "an open mouth would leave a hole");
        assert!(m.notes.iter().any(|n| n.contains("mouth")));
    }
}

#[test]
fn removed_materials_are_gone_and_count_for_nothing() {
    let all = arranged(&[]).unwrap();
    let m = arranged(&[(3, Place::Remove), (4, Place::Remove)]).unwrap();
    check(&m);
    assert!(all.mesh.src.contains(&3) && !m.mesh.src.contains(&3) && !m.mesh.src.contains(&4));
    assert!(m.materials.iter().all(|t| !t.source_ids.contains(&3)));
    assert!(m.mesh.src.contains(&5) && m.source_verts == all.source_verts);
    // Nine of the ten are taken and one part is removed: the rest still fits.
    let mut a: Vec<_> = (1..=9).map(|i| (i, Place::Own)).collect();
    a.push((10, Place::Remove));
    assert_eq!(arranged(&a).unwrap().materials.len(), 10);
    let e = arranged(&(0..25).map(|i| (i, Place::Remove)).collect::<Vec<_>>()).err().unwrap();
    assert!(e.to_string().contains("every part"), "{e}");
}

#[test]
fn models_over_the_limit_are_reported_instead_of_exported() {
    let o = Options { reduce: false, ..Default::default() };
    let m = convert(&avatar(&Spec { grid: 230, ..Default::default() }), &o).unwrap();
    assert!(m.tower_verts > 30_000 && !m.simplified && m.doubles == 0);
    let dir = std::env::temp_dir().join(format!("v2t-over-{}", std::process::id()));
    let e = dae::export(&m, &dir, "x").unwrap_err().to_string();
    assert!(e.contains(&m.tower_verts.to_string()), "{e}");
    assert!(!dir.exists(), "nothing is written");
}

#[test]
fn vertices_are_counted_like_unreal_does() {
    // Two triangles that share an edge, with matching and with mirrored texture directions.
    let quad = |uv: [f32; 2]| Mesh { uv: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], uv], ..Default::default() };
    let edge = [[0, 1, 2], [2, 1, 3]];
    assert_eq!(tower_count(&quad([1.0, 1.0]), &edge), 4);
    assert_eq!(tower_count(&quad([0.1, 0.1]), &edge), 6);
    // Only touching in one vertex: that one is split.
    let m = Mesh { uv: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [2.0, 0.0], [0.0, 2.0]], ..Default::default() };
    assert_eq!(tower_count(&m, &[[0, 1, 2], [0, 3, 4]]), 6);
}

/// A tube of `n` sides along X, with a texture seam.
fn tube(n: usize) -> Mesh {
    let mut m = Mesh::default();
    for x in 0..5 {
        for i in 0..=n {
            let a = (i % n) as f64 / n as f64 * std::f64::consts::TAU;
            let d = DVec3::new(0.0, a.cos(), a.sin());
            m.pos.push(d * 2.0 + DVec3::X * x as f64 * 1.5);
            m.normal.push(d);
            m.uv.push([x as f32, i as f32]);
            m.weights.push(vec![(x, 1.0)]);
            m.mat.push(0);
            m.src.push(0);
        }
    }
    let w = n as u32 + 1;
    for x in 0..4 {
        for i in 0..n as u32 {
            let a = x * w + i;
            m.tris.extend([[a, a + 1, a + w], [a + 1, a + w + 1, a + w]]);
        }
    }
    m
}

#[test]
fn smoothing_rounds_off_without_gaps_or_moving_anything() {
    let run = |room: usize, frozen: bool| {
        let mut m = tube(8);
        let before = m.pos.clone();
        let mut tris = m.tris.clone();
        let (mut back, mut still) = (vec![false; tris.len()], vec![frozen; before.len()]);
        let added = vroid2tower::smooth::refine(&mut m, &mut tris, &mut back, &mut still, |_, _| 1.0, room);
        assert_eq!(m.pos[..before.len()], before, "original points stay");
        assert_eq!(m.pos.len(), before.len() + added);
        assert!(added <= room && back.len() == tris.len());
        (m, tris, added)
    };
    // The middle of each side is 7.6% too low; on the curve it is almost right.
    let worst = |m: &Mesh, tris: &[[u32; 3]]| {
        tris.iter().flat_map(|t| [(0, 1), (1, 2), (2, 0)].map(|(a, b)| (m.pos[t[a] as usize] + m.pos[t[b] as usize]) / 2.0)).map(|p| (1.0 - (p.y * p.y + p.z * p.z).sqrt() / 2.0).abs()).fold(0.0, f64::max)
    };
    assert!(worst(&tube(8), &tube(8).tris) > 0.07);
    for room in [10_000, 60, 7, 0] {
        let (m, tris, added) = run(room, false);
        if room == 10_000 {
            assert!(added > 100 && worst(&m, &tris) < 0.03, "{added} {}", worst(&m, &tris));
        }
        // Watertight: apart from the two open ends, each edge has a neighbour in the same place.
        let k = |i: u32| (m.pos[i as usize] * 1e4).to_array().map(|c| c.round() as i64);
        let edges: std::collections::HashSet<_> = tris.iter().flat_map(|t| [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])]).map(|(a, b)| (k(a), k(b))).collect();
        let end = |p: [i64; 3]| p[0] == 0 || p[0] == 60_000;
        assert!(edges.iter().all(|&(a, b)| edges.contains(&(b, a)) || (end(a) && end(b))), "gap with room {room}");
        assert!(m.weights.iter().all(|w| (w.iter().map(|x| x.1).sum::<f64>() - 1.0).abs() < 1e-9));
    }
    assert_eq!(run(10_000, true).2, 0, "nothing is pushed into a layer above");
}

/// Material 0 is a set of small shapes on the bones; 1 to 24 are strips of a sheet.
fn see_through(places: &[(usize, Place)], see: &[(usize, u8)]) -> anyhow::Result<Model> {
    let o = Options { arrange: places.iter().copied().collect(), see_through: see.iter().copied().collect(), ..Default::default() };
    convert(&avatar(&Spec { materials: 25, grid: 30, ..Default::default() }), &o)
}

#[test]
fn chosen_transparency_ends_up_in_the_texture() {
    let with = |m: &Model, i: usize| m.materials.iter().position(|t| t.source_ids.contains(&i)).unwrap();
    // Alpha of the texture where the model uses it.
    let alpha = |m: &Model, i: usize| {
        let t = &m.materials[with(m, i)].diffuse;
        let uv = (0..m.mesh.pos.len()).filter(|&v| m.mesh.src[v] == i).map(|v| m.mesh.uv[v]);
        uv.map(|uv| vroid2tower::render::texel(t, uv)[3]).max().unwrap()
    };
    let m = see_through(&[(3, Place::Own)], &[(3, 60), (5, 25)]).unwrap();
    check(&m);
    for (i, percent) in [(3, 60), (5, 25)] {
        assert_eq!(m.materials[with(&m, i)].mode, "Translucent");
        assert!((alpha(&m, i) as f64 - 255.0 * (100 - percent) as f64 / 100.0).abs() < 3.0, "{i}: {}", alpha(&m, i));
    }
    // Solid parts are never pulled along, and stay solid.
    for i in [1, 2, 4, 6] {
        assert_ne!(m.materials[with(&m, i)].mode, "Translucent");
        assert!(alpha(&m, i) > 250);
    }
    // Unless the user asks for that.
    let m = see_through(&[(3, Place::Group(0)), (4, Place::Group(0))], &[(3, 60)]).unwrap();
    assert_eq!((with(&m, 3), m.materials[with(&m, 3)].mode), (with(&m, 4), "Translucent"));
    assert!(alpha(&m, 4) > 250 && alpha(&m, 3) < 110);
    assert!(m.notes.iter().any(|n| n.contains("without shading too")));
}

#[test]
fn see_through_parts_count_towards_the_material_limit() {
    let own: Vec<_> = (1..=9).map(|i| (i, Place::Own)).collect();
    let used = (0..25).collect();
    let vrm = vroid2tower::vrm::load(&avatar(&Spec { materials: 25, grid: 30, ..Default::default() })).unwrap();
    for (see, slots) in [(vec![(3, 50)], 10), (vec![(12, 50)], 11)] {
        assert_eq!(texture::slots(&vrm, &used, &own.iter().copied().collect(), &see.iter().copied().collect()), slots);
        assert_eq!(see_through(&own, &see).is_ok(), slots <= 10);
    }
    for places in [&own[..8], &[]] {
        check(&see_through(places, &[(12, 50), (13, 20)]).unwrap());
    }
}

#[test]
fn skin_stays_under_see_through_cloth() {
    let vrm = vroid2tower::vrm::load(&avatar(&Spec::default())).unwrap();
    let (mut pos, mut mat, mut tris) = (vec![], vec![], vec![]);
    for layer in 0..2u32 {
        for i in 0..441u32 {
            pos.push(DVec3::new((i % 21) as f64, layer as f64 * -0.07, (i / 21) as f64));
            mat.push(layer as usize);
            if i % 21 < 20 && i / 21 < 20 {
                let a = layer * 441 + i;
                tris.extend([[a, a + 1, a + 22], [a, a + 22, a + 21]]);
            }
        }
    }
    let n = pos.len();
    let run = |clear: &[bool]| vroid2tower::layers::find(&vrm, &vroid2tower::layers::Surface { pos: &pos, normal: &vec![-DVec3::Y; n], uv: &vec![[0.2, 0.2]; n], weights: &vec![vec![(1, 1.0)]; n], mat: &mat, tris: &tris, keep: &vec![false; n], clear });
    assert!(run(&[false, false]).hidden.contains(&true));
    let l = run(&[false, true]);
    assert!(!l.hidden.contains(&true) && l.tuck.iter().all(|t| *t == DVec3::ZERO));
    assert!(l.touching.iter().all(|t| *t), "but nothing may be pushed through it");
}

#[test]
fn preview_blends_what_is_see_through() {
    // A red sheet behind a half see-through green one, seen from the front.
    let quad = |y: f64| [[-5.0, y, 0.0], [5.0, y, 0.0], [5.0, y, 10.0], [-5.0, y, 10.0]].map(DVec3::from);
    let pos: Vec<DVec3> = quad(1.0).into_iter().chain(quad(-1.0)).collect();
    let tex = [[200, 0, 0, 255], [0, 200, 0, 128]].map(|c| image::RgbaImage::from_pixel(1, 1, image::Rgba(c)));
    let s = vroid2tower::render::Scene { pos: &pos, uv: &[[0.5; 2]; 8], tris: &[[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], mat: &[0, 0, 1, 1], textures: &tex, cutoff: &[0.0, 0.05] };
    let see = |clear: &[bool]| *vroid2tower::render::shade(&s, &[-DVec3::Y; 8], clear, |_| false, 0.0, 0.0, 1.0, 40, 40).get_pixel(20, 20);
    let c = see(&[false, true]);
    assert!((80..110).contains(&c[0]) && (95..105).contains(&c[1]) && c[3] == 255, "{c:?}");
    assert_eq!(see(&[false, false])[0], 0);
}
