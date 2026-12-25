//! Writes the output folder: COLLADA model laid out the way Blender's exporter does it
//! (which is what Tower's importer is built around), textures, and import instructions.
use crate::convert::Model;
use crate::convert::TOWER_MAX_VERTS;
use anyhow::{Context, Result, ensure};
use glam::{DMat3, DVec3};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

fn matrix(rot: DMat3, t: DVec3) -> String {
    let r = rot.transpose(); // rows
    let row = |v: DVec3, w: f64| format!("{} {} {} {}", v.x as f32, v.y as f32, v.z as f32, w as f32);
    format!("{} {} {} 0 0 0 1", row(r.x_axis, t.x), row(r.y_axis, t.y), row(r.z_axis, t.z))
}

fn source(out: &mut String, id: &str, params: &str, stride: usize, values: impl Iterator<Item = f32>) {
    let v: Vec<String> = values.map(|f| (if f == 0.0 { 0.0 } else { f }).to_string()).collect();
    let _ = write!(
        out,
        "        <source id=\"{id}\">\n          <float_array id=\"{id}-array\" count=\"{}\">{}</float_array>\n          <technique_common>\n            <accessor source=\"#{id}-array\" count=\"{}\" stride=\"{stride}\">\n",
        v.len(),
        v.join(" "),
        v.len() / stride
    );
    for p in params.split(' ') {
        let (n, t) = p.split_once(':').unwrap_or((p, "float"));
        let _ = writeln!(out, "              <param name=\"{n}\" type=\"{t}\"/>");
    }
    out.push_str("            </accessor>\n          </technique_common>\n        </source>\n");
}

pub fn to_dae(m: &Model) -> String {
    let mesh = &m.mesh;
    let mut o = String::with_capacity(8 << 20);
    o.push_str("<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<COLLADA xmlns=\"http://www.collada.org/2005/11/COLLADASchema\" version=\"1.4.1\" xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\">\n");
    let _ = write!(
        o,
        "  <asset>\n    <contributor>\n      <authoring_tool>VRoid to Tower Unite {}</authoring_tool>\n    </contributor>\n    <created>2024-01-01T00:00:00</created>\n    <modified>2024-01-01T00:00:00</modified>\n    <unit name=\"centimeter\" meter=\"0.01\"/>\n    <up_axis>Z_UP</up_axis>\n  </asset>\n",
        env!("CARGO_PKG_VERSION")
    );
    o.push_str("  <library_effects>\n");
    for t in &m.materials {
        let n = &t.name;
        let _ = write!(
            o,
            "    <effect id=\"{n}-effect\">\n      <profile_COMMON>\n        <newparam sid=\"{n}_Diffuse-surface\">\n          <surface type=\"2D\">\n            <init_from>{n}_Diffuse</init_from>\n          </surface>\n        </newparam>\n        <newparam sid=\"{n}_Diffuse-sampler\">\n          <sampler2D>\n            <source>{n}_Diffuse-surface</source>\n          </sampler2D>\n        </newparam>\n        <technique sid=\"common\">\n          <lambert>\n            <emission>\n              <color sid=\"emission\">0 0 0 1</color>\n            </emission>\n            <diffuse>\n              <texture texture=\"{n}_Diffuse-sampler\" texcoord=\"UVMap\"/>\n            </diffuse>\n            <index_of_refraction>\n              <float sid=\"ior\">1.5</float>\n            </index_of_refraction>\n          </lambert>\n        </technique>\n      </profile_COMMON>\n    </effect>\n"
        );
    }
    o.push_str("  </library_effects>\n  <library_images>\n");
    for t in &m.materials {
        let n = &t.name;
        let _ = write!(o, "    <image id=\"{n}_Diffuse\" name=\"{n}_Diffuse\">\n      <init_from>{n}_Diffuse.png</init_from>\n    </image>\n");
    }
    o.push_str("  </library_images>\n  <library_materials>\n");
    for t in &m.materials {
        let n = &t.name;
        let _ = write!(o, "    <material id=\"{n}-material\" name=\"{n}\">\n      <instance_effect url=\"#{n}-effect\"/>\n    </material>\n");
    }
    o.push_str("  </library_materials>\n  <library_geometries>\n    <geometry id=\"Avatar-mesh\" name=\"Avatar\">\n      <mesh>\n");
    source(&mut o, "Avatar-mesh-positions", "X Y Z", 3, mesh.pos.iter().flat_map(|p| p.as_vec3().to_array()));
    source(&mut o, "Avatar-mesh-normals", "X Y Z", 3, mesh.normal.iter().flat_map(|p| p.as_vec3().to_array()));
    // glTF counts V from the top of the image, COLLADA from the bottom.
    source(&mut o, "Avatar-mesh-map-0", "S T", 2, mesh.uv.iter().flat_map(|u| [u[0], 1.0 - u[1]]));
    o.push_str("        <vertices id=\"Avatar-mesh-vertices\">\n          <input semantic=\"POSITION\" source=\"#Avatar-mesh-positions\"/>\n        </vertices>\n");
    let tri_mat = mesh.tri_mat();
    for (mi, t) in m.materials.iter().enumerate() {
        let tris: Vec<&[u32; 3]> = mesh.tris.iter().zip(&tri_mat).filter(|x| *x.1 == mi).map(|x| x.0).collect();
        if tris.is_empty() {
            continue;
        }
        let _ = write!(
            o,
            "        <triangles material=\"{}-material\" count=\"{}\">\n          <input semantic=\"VERTEX\" source=\"#Avatar-mesh-vertices\" offset=\"0\"/>\n          <input semantic=\"NORMAL\" source=\"#Avatar-mesh-normals\" offset=\"1\"/>\n          <input semantic=\"TEXCOORD\" source=\"#Avatar-mesh-map-0\" offset=\"2\" set=\"0\"/>\n          <p>",
            t.name,
            tris.len()
        );
        let p: Vec<String> = tris.iter().flat_map(|t| t.iter().map(|i| format!("{i} {i} {i}"))).collect();
        o.push_str(&p.join(" "));
        o.push_str("</p>\n        </triangles>\n");
    }
    o.push_str("      </mesh>\n    </geometry>\n  </library_geometries>\n");

    // Skin: only bones that carry weight are listed as joints; the node tree below has them all.
    let mut joint: BTreeMap<usize, usize> = mesh.weights.iter().flatten().map(|w| (w.0, 0)).collect();
    joint.values_mut().enumerate().for_each(|(i, v)| *v = i);
    let names: Vec<&str> = joint.keys().map(|b| m.bones[*b].name.as_str()).collect();
    let _ = write!(
        o,
        "  <library_controllers>\n    <controller id=\"Armature_Avatar-skin\" name=\"Armature\">\n      <skin source=\"#Avatar-mesh\">\n        <bind_shape_matrix>1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</bind_shape_matrix>\n        <source id=\"Armature_Avatar-skin-joints\">\n          <Name_array id=\"Armature_Avatar-skin-joints-array\" count=\"{0}\">{1}</Name_array>\n          <technique_common>\n            <accessor source=\"#Armature_Avatar-skin-joints-array\" count=\"{0}\" stride=\"1\">\n              <param name=\"JOINT\" type=\"name\"/>\n            </accessor>\n          </technique_common>\n        </source>\n",
        names.len(),
        names.join(" ")
    );
    let binds: Vec<f32> = joint
        .keys()
        .flat_map(|b| {
            let b = &m.bones[*b];
            let inv = b.rot.transpose();
            matrix(inv, -(inv * b.pos)).split(' ').map(|v| v.parse::<f32>().unwrap()).collect::<Vec<_>>()
        })
        .collect();
    source(&mut o, "Armature_Avatar-skin-bind_poses", "TRANSFORM:float4x4", 16, binds.into_iter());
    source(&mut o, "Armature_Avatar-skin-weights", "WEIGHT", 1, mesh.weights.iter().flatten().map(|w| w.1 as f32));
    let counts: Vec<String> = mesh.weights.iter().map(|w| w.len().to_string()).collect();
    let mut k = 0;
    let v: Vec<String> = mesh
        .weights
        .iter()
        .flatten()
        .map(|w| {
            k += 1;
            format!("{} {}", joint[&w.0], k - 1)
        })
        .collect();
    let _ = write!(
        o,
        "        <joints>\n          <input semantic=\"JOINT\" source=\"#Armature_Avatar-skin-joints\"/>\n          <input semantic=\"INV_BIND_MATRIX\" source=\"#Armature_Avatar-skin-bind_poses\"/>\n        </joints>\n        <vertex_weights count=\"{}\">\n          <input semantic=\"JOINT\" source=\"#Armature_Avatar-skin-joints\" offset=\"0\"/>\n          <input semantic=\"WEIGHT\" source=\"#Armature_Avatar-skin-weights\" offset=\"1\"/>\n          <vcount>{}</vcount>\n          <v>{}</v>\n        </vertex_weights>\n      </skin>\n    </controller>\n  </library_controllers>\n",
        mesh.weights.len(),
        counts.join(" "),
        v.join(" ")
    );

    o.push_str("  <library_visual_scenes>\n    <visual_scene id=\"Scene\" name=\"Scene\">\n      <node id=\"Armature\" name=\"Armature\" type=\"NODE\">\n        <matrix sid=\"transform\">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>\n");
    joint_node(&mut o, m, 0, 8);
    o.push_str("        <node id=\"Avatar\" name=\"Avatar\" type=\"NODE\">\n          <matrix sid=\"transform\">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>\n          <instance_controller url=\"#Armature_Avatar-skin\">\n            <skeleton>#Armature_root</skeleton>\n            <bind_material>\n              <technique_common>\n");
    for t in &m.materials {
        let n = &t.name;
        let _ = write!(o, "                <instance_material symbol=\"{n}-material\" target=\"#{n}-material\">\n                  <bind_vertex_input semantic=\"UVMap\" input_semantic=\"TEXCOORD\" input_set=\"0\"/>\n                </instance_material>\n");
    }
    o.push_str("              </technique_common>\n            </bind_material>\n          </instance_controller>\n        </node>\n      </node>\n    </visual_scene>\n  </library_visual_scenes>\n  <scene>\n    <instance_visual_scene url=\"#Scene\"/>\n  </scene>\n</COLLADA>\n");
    o
}

fn joint_node(o: &mut String, m: &Model, i: usize, indent: usize) {
    let b = &m.bones[i];
    let (pr, pp) = b.parent.map_or((DMat3::IDENTITY, DVec3::ZERO), |p| (m.bones[p].rot, m.bones[p].pos));
    let inv = pr.transpose();
    let pad = " ".repeat(indent);
    let _ = write!(
        o,
        "{pad}<node id=\"Armature_{0}\" name=\"{0}\" sid=\"{0}\" type=\"JOINT\">\n{pad}  <matrix sid=\"transform\">{1}</matrix>\n",
        b.name,
        matrix(inv * b.rot, inv * (b.pos - pp))
    );
    let kids: Vec<usize> = (0..m.bones.len()).filter(|&c| m.bones[c].parent == Some(i)).collect();
    for &c in &kids {
        joint_node(o, m, c, indent + 2);
    }
    // Same hint Blender writes, so the bones look right if the file is opened there.
    let tip = kids
        .iter()
        .map(|&c| m.bones[c].pos - b.pos)
        .filter(|d| d.length() > 0.5)
        .max_by(|a, c| a.normalize().dot(b.rot.y_axis).total_cmp(&c.normalize().dot(b.rot.y_axis)))
        .map_or(3.0, |d| d.dot(b.rot.y_axis).max(1.0));
    let t = b.rot.y_axis * tip;
    let _ = write!(
        o,
        "{pad}  <extra>\n{pad}    <technique profile=\"blender\">\n{pad}      <tip_x sid=\"tip_x\" type=\"float\">{}</tip_x>\n{pad}      <tip_y sid=\"tip_y\" type=\"float\">{}</tip_y>\n{pad}      <tip_z sid=\"tip_z\" type=\"float\">{}</tip_z>\n{pad}    </technique>\n{pad}  </extra>\n{pad}</node>\n",
        t.x as f32, t.y as f32, t.z as f32
    );
}

pub fn safe_name(s: &str) -> String {
    let n: String = s.trim().chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' { c } else { '_' }).collect();
    let n = n.trim_matches('_');
    if n.is_empty() { "Avatar".into() } else { n.chars().take(60).collect() }
}

pub fn instructions(m: &Model, name: &str) -> String {
    let mut o = format!(
        "{name} - Tower Unite player model\n\nIMPORT\n1. Start Tower Unite. In the main menu choose Workshop Editor > Player Model/Item Creation.\n2. Open the \"My Imports\" tab, pick \"Player Model\" in the dropdown and click Import.\n3. Select {name}.dae in this folder. Keep the .png files next to it.\n4. In the metadata editor set each material's Transparency as listed below.\n   Turning on \"Toon Shader\" and lowering Specular gets closest to the VRoid look.\n5. Use the animation preview in the bottom right to check the result, then upload from \"My Imports\".\n\nMATERIAL SETTINGS\n"
    );
    for t in &m.materials {
        let _ = writeln!(o, "  {:<34} Transparency: {:<12} (from {})", t.name, t.mode, t.sources.join(", "));
    }
    if m.materials.iter().any(|t| t.mode == "Translucent") {
        o.push_str("  How see-through a Translucent material is comes from its texture. With any other mode it\n  looks solid or disappears.\n");
    }
    let _ = write!(
        o,
        "\nMODEL\n  Vertices {} / 30000 (about, as Tower counts them; {} in the file), triangles {}, materials {} / 10, height {:.0} cm\n",
        m.tower_verts,
        m.mesh.pos.len(),
        m.mesh.tris.len(),
        m.materials.len(),
        m.height_cm
    );
    if m.spring_bones > 0 && m.springs_kept == 0 {
        o.push_str("  Spring bones: Tower's importer does not accept extra bones, so hair, skirts etc. move with\n  the body part they are attached to instead of swinging.\n");
    }
    if m.springs_kept > 0 {
        let _ = writeln!(o, "  EXPERIMENTAL: {} spring bones were kept as extra bones. Tower may refuse this file.", m.springs_kept);
    }
    for n in m.notes.iter().chain(&m.license_notes) {
        let _ = writeln!(o, "  Note: {n}");
    }
    o
}

/// Writes everything into `parent/<name>/` and returns the path of the .dae.
pub fn export(m: &Model, parent: &Path, name: &str) -> Result<PathBuf> {
    ensure!(m.tower_verts <= TOWER_MAX_VERTS, "{}", m.over_limit());
    let name = safe_name(name);
    let dir = parent.join(&name);
    std::fs::create_dir_all(&dir).with_context(|| format!("can't create {}", dir.display()))?;
    for t in &m.materials {
        let save = |img: &image::RgbaImage, kind: &str, alpha: bool| -> Result<()> {
            let p = dir.join(format!("{}_{kind}.png", t.name));
            let img = image::DynamicImage::ImageRgba8(img.clone());
            if alpha { img.save(&p) } else { img.to_rgb8().save(&p) }.with_context(|| format!("can't write {}", p.display()))
        };
        save(&t.diffuse, "Diffuse", t.mode != "None")?;
        if let Some(n) = &t.normal {
            save(n, "Normal", false)?;
        }
    }
    let path = dir.join(format!("{name}.dae"));
    std::fs::write(&path, to_dae(m)).with_context(|| format!("can't write {}", path.display()))?;
    std::fs::write(dir.join("HOW TO IMPORT.txt"), instructions(m, &name).replace('\n', "\r\n"))?;
    Ok(path)
}
