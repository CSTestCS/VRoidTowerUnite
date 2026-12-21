//! Fits the official Tower Unite v3 skeleton to a VRM avatar.
//!
//! Joint *positions* come from the avatar, so every bone length (= the avatar's
//! proportions) is preserved. Joint *rotations* are the official ones, because the
//! in-game animations are authored against them. Where a limb points in a slightly
//! different direction than Tower's T-pose, the avatar is posed (not stretched) to match.
use crate::rig_data::BONES;
use crate::vrm::Vrm;
use anyhow::{Result, bail};
use glam::{DMat3, DQuat, DVec3};
use std::collections::HashMap;

pub struct Bone {
    pub name: String,
    pub parent: Option<usize>,
    /// World rest transform in Tower space (cm, Z up, facing -Y).
    pub rot: DMat3,
    pub pos: DVec3,
}

pub struct Fit {
    pub bones: Vec<Bone>,
    /// VRM node -> index of the output bone that drives it.
    pub owner: Vec<usize>,
    /// Per output bone: joint position before posing, and the posing rotation.
    src: Vec<DVec3>,
    delta: Vec<DMat3>,
    axes: DMat3,
    pub notes: Vec<String>,
}

const SCALE: f64 = 100.0; // metres -> centimetres

fn vrm_name(tower: &str) -> Option<String> {
    let (base, side) = match tower.rsplit_once('_') {
        Some((b, "l")) => (b, "left"),
        Some((b, "r")) => (b, "right"),
        _ => {
            return Some(match tower {
                "pelvis" => "hips".into(),
                "neck_01" => "neck".into(),
                "head" => "head".into(),
                _ => return None, // the spine is mapped separately
            });
        }
    };
    let part = match base {
        "thigh" => "UpperLeg".to_string(),
        "calf" => "LowerLeg".into(),
        "foot" => "Foot".into(),
        "ball" => "Toes".into(),
        "clavicle" => "Shoulder".into(),
        "upperarm" => "UpperArm".into(),
        "lowerarm" => "LowerArm".into(),
        "hand" => "Hand".into(),
        _ => {
            let (finger, n) = base.split_once("_0")?;
            let finger = match finger {
                "index" => "Index",
                "middle" => "Middle",
                "ring" => "Ring",
                "pinky" => "Little",
                "thumb" => "Thumb",
                _ => return None,
            };
            let n = match n {
                "1" => "Proximal",
                "2" => "Intermediate",
                "3" => "Distal",
                _ => return None,
            };
            format!("{finger}{n}")
        }
    };
    Some(format!("{side}{part}"))
}

/// The joint a limb bone points at, used for matching directions.
fn aim_child(name: &str) -> Option<String> {
    let (base, side) = name.rsplit_once('_')?;
    let c = match base {
        "thigh" => "calf",
        "calf" => "foot",
        "upperarm" => "lowerarm",
        "lowerarm" => "hand",
        "hand" => "middle_01",
        _ => {
            let (finger, n) = base.split_once("_0")?;
            return match n {
                "1" => Some(format!("{finger}_02_{side}")),
                "2" => Some(format!("{finger}_03_{side}")),
                _ => None,
            };
        }
    };
    Some(format!("{c}_{side}"))
}

pub fn fit(vrm: &Vrm, twist: bool, keep_springs: bool) -> Result<Fit> {
    let h = &vrm.humanoid;
    let node_pos = |n: usize| vrm.nodes[n].global.w_axis.truncate();
    let mut notes = Vec::new();
    for need in ["hips", "spine", "head"] {
        if !h.contains_key(need) {
            bail!("the avatar has no '{need}' bone, so it can't be fitted to Tower's skeleton");
        }
    }
    for limb in ["UpperLeg", "LowerLeg", "Foot", "UpperArm", "LowerArm", "Hand"] {
        for side in ["left", "right"] {
            if !h.contains_key(&format!("{side}{limb}")) {
                bail!("the avatar has no '{side}{limb}' bone, so it can't be fitted to Tower's skeleton");
            }
        }
    }

    // VRM 0.x faces -Z, VRM 1.0 faces +Z. Trust the skeleton rather than the version number.
    let x = node_pos(h["leftUpperArm"]).x - node_pos(h["rightUpperArm"]).x;
    let axes = if x > 0.0 {
        DMat3::from_cols(DVec3::X, DVec3::Z, -DVec3::Y) // (x, y, z) -> (x, -z, y)
    } else {
        DMat3::from_cols(-DVec3::X, DVec3::Z, DVec3::Y) // (x, y, z) -> (-x, z, y)
    };
    let at = |n: usize| axes * node_pos(n) * SCALE;

    let tpl: HashMap<&str, usize> = BONES.iter().enumerate().map(|(i, b)| (b.0, i)).collect();
    let tpl_pos = |n: &str| DVec3::from(BONES[tpl[n]].2);

    // Which VRM node each Tower bone follows.
    let mut map: HashMap<String, usize> = HashMap::new();
    for b in BONES {
        if let Some(n) = vrm_name(b.0).and_then(|v| h.get(&v)) {
            map.insert(b.0.into(), *n);
        }
    }
    let torso: Vec<usize> = ["spine", "chest", "upperChest"].iter().filter_map(|n| h.get(*n).copied()).collect();
    let slots: &[&str] = match torso.len() {
        3 => &["spine_01", "spine_02", "spine_03"],
        2 => &["spine_01", "spine_03"],
        _ => &["spine_03"],
    };
    if torso.len() < 3 {
        notes.push("The avatar has fewer spine bones than Tower's rig; the missing ones were interpolated.".into());
    }
    for (s, n) in slots.iter().zip(&torso) {
        map.insert(s.to_string(), *n);
    }

    // Source joint positions, filling in anything VRM treats as optional.
    let mut src: HashMap<String, DVec3> = map.iter().map(|(k, n)| (k.clone(), at(*n))).collect();
    let scale = src["pelvis"].z.abs().max(1.0) / tpl_pos("pelvis").z;
    let (pelvis, chest, head) = (src["pelvis"], src["spine_03"], src["head"]);
    let s1 = *src.entry("spine_01".into()).or_insert(pelvis.lerp(chest, 0.33));
    src.entry("spine_02".into()).or_insert(s1.lerp(chest, 0.5));
    src.entry("neck_01".into()).or_insert(chest.lerp(head, 0.65));
    for s in ["l", "r"] {
        let k = |n: &str| format!("{n}_{s}");
        let arm = src[&k("upperarm")];
        src.entry(k("clavicle")).or_insert(DVec3::new(arm.x * 0.3, arm.y, arm.z));
        let foot = src[&k("foot")];
        let off = (tpl_pos(&k("ball")) - tpl_pos(&k("foot"))) * scale;
        src.entry(k("ball")).or_insert(DVec3::new(foot.x + off.x, foot.y + off.y, foot.z.min(1.0)));
    }

    let mut f = Fit { bones: vec![], owner: vec![], src: vec![], delta: vec![], axes, notes };
    let mut index: HashMap<String, usize> = HashMap::new();
    for (name, parent, tp, rot) in BONES {
        let side = name.rsplit_once('_').map_or("", |x| x.1);
        let is_twist = name.contains("_twist_");
        let helper = name.starts_with("ik_") || name.starts_with("gun_") || *name == "root" || is_twist;
        if is_twist && !(twist && name.starts_with("lowerarm")) {
            continue;
        }
        let pi = match *parent {
            "" => None,
            p => match index.get(p) {
                Some(i) => Some(*i),
                None => continue, // a finger this avatar doesn't have
            },
        };
        let rot = DMat3::from_cols(rot[0].into(), rot[1].into(), rot[2].into());
        let tp = DVec3::from(*tp);
        let (srcp, pos, delta);
        if helper {
            let posed = |n: &str| f.bones[index[&format!("{n}_{side}")]].pos;
            pos = if name.starts_with("ik_knee") {
                let k = posed("calf");
                DVec3::new(k.x, tp.y * scale, k.z)
            } else if name.starts_with("ik_elbow") {
                let k = posed("lowerarm");
                DVec3::new(k.x, tp.y * scale, k.z)
            } else if name.starts_with("ik_foot_") && *name != "ik_foot_root" {
                posed("foot")
            } else if name.starts_with("gun_") {
                let ratio = match (src.get(&format!("middle_01_{side}")), src.get(&format!("hand_{side}"))) {
                    (Some(m), Some(h)) => {
                        m.distance(*h) / tpl_pos(&format!("middle_01_{side}")).distance(tpl_pos(&format!("hand_{side}")))
                    }
                    _ => scale,
                };
                posed("hand") + (tp - tpl_pos(&format!("hand_{side}"))) * ratio
            } else if name.starts_with("lowerarm_twist_01") {
                posed("lowerarm")
            } else if is_twist {
                // twist_02 sits at the wrist
                let p = index[&format!("lowerarm_{side}")];
                let hand = format!("hand_{side}");
                f.bones[p].pos + f.delta[p] * (src[&hand] - f.src[p])
            } else {
                DVec3::ZERO
            };
            srcp = pos;
            delta = DMat3::IDENTITY;
        } else {
            let Some(s) = src.get(*name) else { continue };
            srcp = *s;
            let p = pi.unwrap();
            let is_first = f.bones[p].name == "root";
            pos = if is_first { srcp } else { f.bones[p].pos + f.delta[p] * (srcp - f.src[p]) };
            let inherited = if is_first { DMat3::IDENTITY } else { f.delta[p] };
            let base = name.trim_end_matches("_l").trim_end_matches("_r");
            delta = match base {
                // Torso, shoulders and feet keep the avatar's own orientation: soles stay flat on the floor.
                "pelvis" | "spine_01" | "spine_02" | "spine_03" | "neck_01" | "head" | "clavicle" | "foot" | "ball" => {
                    DMat3::IDENTITY
                }
                _ => {
                    let (from, to) = match aim_child(name) {
                        Some(c) if src.contains_key(&c) => (src[&c] - srcp, tpl_pos(&c) - tp),
                        Some(_) => (DVec3::ZERO, DVec3::ZERO),
                        // Finger tips: aim with the tip node if the avatar has one.
                        None => {
                            let tip = map.get(*name).and_then(|n| vrm.nodes[*n].children.first());
                            (tip.map_or(DVec3::ZERO, |t| at(*t) - srcp), rot.y_axis)
                        }
                    };
                    match ((inherited * from).try_normalize(), to.try_normalize()) {
                        (Some(a), Some(b)) => DMat3::from_quat(DQuat::from_rotation_arc(a, b)) * inherited,
                        _ => inherited,
                    }
                }
            };
        }
        index.insert(name.to_string(), f.bones.len());
        f.bones.push(Bone { name: name.to_string(), parent: pi, rot, pos });
        f.src.push(srcp);
        f.delta.push(delta);
    }

    // Everything that isn't a humanoid bone (hair, skirt, accessories...) follows the humanoid
    // bone it hangs from.
    let by_node: HashMap<usize, usize> = map.iter().filter_map(|(k, n)| Some((*n, *index.get(k)?))).collect();
    let pelvis = index["pelvis"];
    let mut owner = vec![usize::MAX; vrm.nodes.len()];
    let mut order: Vec<usize> = (0..vrm.nodes.len()).filter(|&i| vrm.nodes[i].parent.is_none()).collect();
    let mut i = 0;
    while i < order.len() {
        let n = order[i];
        i += 1;
        order.extend(&vrm.nodes[n].children);
        let up = vrm.nodes[n].parent.map_or(pelvis, |p| owner[p]);
        owner[n] = match by_node.get(&n) {
            Some(b) => *b,
            None if keep_springs && vrm.spring_nodes.contains(&n) && !vrm.nodes[n].children.is_empty() => {
                let s = at(n);
                let pos = f.bones[up].pos + f.delta[up] * (s - f.src[up]);
                let dir = f.delta[up] * (at(vrm.nodes[n].children[0]) - s);
                let rot = dir.try_normalize().map_or(DMat3::IDENTITY, |d| {
                    DMat3::from_quat(DQuat::from_rotation_arc(DVec3::Y, d))
                });
                f.bones.push(Bone { name: format!("spring_{n:03}"), parent: Some(up), rot, pos });
                f.src.push(s);
                f.delta.push(f.delta[up]);
                f.bones.len() - 1
            }
            None => up,
        };
    }
    f.owner = owner;
    Ok(f)
}

impl Fit {
    pub fn index(&self, name: &str) -> Option<usize> {
        self.bones.iter().position(|b| b.name == name)
    }

    /// Folds VRM influences onto output bones. The total weight is unchanged.
    pub fn fold(&self, inf: &[(usize, f64)]) -> Vec<(usize, f64)> {
        let mut out: Vec<(usize, f64)> = Vec::with_capacity(4);
        for &(n, w) in inf {
            let b = self.owner[n];
            match out.iter_mut().find(|x| x.0 == b) {
                Some(x) => x.1 += w,
                None => out.push((b, w)),
            }
        }
        out.sort_by(|a, b| b.1.total_cmp(&a.1));
        out
    }

    /// Avatar-space position/normal (metres) -> posed Tower-space (cm).
    pub fn pose(&self, p: DVec3, n: DVec3, w: &[(usize, f64)]) -> (DVec3, DVec3) {
        let (p, n) = (self.axes * p * SCALE, self.axes * n);
        let (mut op, mut on) = (DVec3::ZERO, DVec3::ZERO);
        for &(b, w) in w {
            op += (self.bones[b].pos + self.delta[b] * (p - self.src[b])) * w;
            on += self.delta[b] * n * w;
        }
        (op, on.normalize_or(DVec3::Z))
    }

    /// Moves the avatar vertically so its soles sit on Tower's floor.
    pub fn shift_up(&mut self, dz: f64) {
        for b in &mut self.bones {
            if b.name != "root" && b.name != "ik_foot_root" {
                b.pos.z += dz;
            }
        }
    }

    /// Largest relative change in any humanoid bone length: 0 when proportions are preserved.
    pub fn max_length_error(&self) -> f64 {
        self.bones
            .iter()
            .enumerate()
            .filter_map(|(i, b)| {
                let p = b.parent?;
                if self.bones[p].name == "root" || b.name.starts_with("ik_") || b.name.starts_with("gun") || b.name.contains("twist") {
                    return None;
                }
                let (a, c) = (self.src[i].distance(self.src[p]), b.pos.distance(self.bones[p].pos));
                (a > 1e-6).then(|| (a - c).abs() / a)
            })
            .fold(0.0, f64::max)
    }
}
