//! Command line version, for scripts and batch conversion.
use vroid2tower::texture::{self, Place};
use vroid2tower::{convert::{self, Options, POSES}, dae, render, vrm};

const USAGE: &str = "usage: vroid2tower-cli <avatar.vrm> [output folder] [options]
  --name NAME          name of the exported model
  --max-verts N        vertex budget (default 28500, Tower's limit is 30000)
  --no-reduce          never simplify; stops with the vertex count if that is over the limit
  --no-smooth          don't round off hands, neck and shoulders
  --remove NAME,...    leave out these materials and everything made of them (can be repeated)
  --texture-size N     largest texture (default 1024)
  --no-backfaces       don't add back faces for two-sided cloth/hair
  --keep-hidden        keep skin that is covered by clothes exactly as it is (may clip through)
  --keep-mouth         keep the inside of the mouth
  --own NAME           give the material whose name contains NAME a Tower material of its own
  --group NAME,NAME... put these materials together, apart from the others (both can be repeated)
  --see-through NAME=PERCENT   make a material see-through, 1 to 90 (can be repeated)
  --list-materials     show the names of the avatar's materials and stop
  --no-normal-maps     don't export normal maps
  --opengl-normals     keep the green channel of normal maps as it is
  --forearm-twist      split forearm weights over Tower's twist bones
  --experimental-spring-bones   keep spring bones as extra bones (Tower may refuse the file)
  --preview FILE.png   also draw a contact sheet of test poses";

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e:#}");
        std::process::exit(1);
    }
}

fn run() -> anyhow::Result<()> {
    let mut o = Options::default();
    let (mut files, mut name, mut preview) = (vec![], None, None);
    let (mut places, mut groups, mut list) = (vec![], 0, false);
    let mut see = vec![];
    let mut a = std::env::args().skip(1);
    while let Some(x) = a.next() {
        let mut val = || a.next().ok_or_else(|| anyhow::anyhow!("{x} needs a value"));
        match x.as_str() {
            "--name" => name = Some(val()?),
            "--max-verts" => o.max_verts = val()?.parse()?,
            "--texture-size" => {
                o.max_texture = val()?.parse()?;
                anyhow::ensure!(o.max_texture.is_power_of_two() && (64..=8192).contains(&o.max_texture), "--texture-size must be a power of two from 64 to 8192");
            }
            "--no-backfaces" => o.backfaces = false,
            "--no-reduce" => o.reduce = false,
            "--no-smooth" => o.smooth = false,
            "--remove" => places.extend(val()?.split(',').map(|n| (Place::Remove, n.to_string()))),
            "--keep-hidden" => o.remove_hidden = false,
            "--keep-mouth" => o.remove_mouth = false,
            "--own" => places.push((Place::Own, val()?)),
            "--group" => {
                let names = val()?;
                places.extend(names.split(',').map(|n| (Place::Group(groups), n.to_string())));
                groups += 1;
            }
            "--see-through" => {
                let x = val()?;
                let p = x.rsplit_once('=').and_then(|(n, p)| Some((n.to_string(), p.trim_end_matches('%').parse::<u8>().ok()?)));
                let (n, p) = p.filter(|p| (1..=texture::MAX_SEE_THROUGH).contains(&p.1)).ok_or_else(|| anyhow::anyhow!("--see-through needs NAME=PERCENT with 1 to {}", texture::MAX_SEE_THROUGH))?;
                see.push((n, p));
            }
            "--list-materials" => list = true,
            "--no-normal-maps" => o.normal_maps = false,
            "--opengl-normals" => o.flip_green = false,
            "--forearm-twist" => o.forearm_twist = true,
            "--experimental-spring-bones" => o.keep_springs = true,
            "--preview" => preview = Some(val()?),
            "-h" | "--help" => return Ok(println!("{USAGE}")),
            f if f.starts_with("--") => anyhow::bail!("unknown option {f}\n{USAGE}"),
            _ => files.push(x),
        }
    }
    anyhow::ensure!((1..=2).contains(&files.len()), "{USAGE}");
    let input = std::path::Path::new(&files[0]);
    let v = vrm::load(&std::fs::read(input)?)?;
    let parts = texture::parts(&v, &convert::used_materials(&v, &o));
    if list {
        parts.iter().for_each(|p| println!("{}", p.name));
        return Ok(());
    }
    let find = |name: &str| -> anyhow::Result<Vec<usize>> {
        let found: Vec<_> = parts.iter().filter(|p| p.name.to_lowercase().contains(&name.trim().to_lowercase())).collect();
        anyhow::ensure!(!found.is_empty() && !name.trim().is_empty(), "no material is called '{name}'; see --list-materials");
        Ok(found.iter().flat_map(|p| p.ids.clone()).collect())
    };
    for (place, name) in places {
        o.arrange.extend(find(&name)?.into_iter().map(|i| (i, place)));
    }
    for (name, percent) in see {
        o.see_through.extend(find(&name)?.into_iter().map(|i| (i, percent)));
    }
    let m = convert::build(&v, &o)?;
    let stem = input.file_stem().unwrap_or_default().to_string_lossy();
    let name = name.unwrap_or_else(|| if m.title.is_ascii() && !m.title.is_empty() { m.title.clone() } else { stem.into_owned() });
    let out = files.get(1).map_or_else(|| input.parent().unwrap_or(".".as_ref()).to_path_buf(), Into::into);
    let path = dae::export(&m, &out, &name).map_err(|e| if m.tower_verts > convert::TOWER_MAX_VERTS { anyhow::anyhow!("{e} Nothing was exported. Try --remove or --no-backfaces, or leave out --no-reduce.") } else { e })?;
    if let Some(p) = preview {
        let mut sheet = image::RgbaImage::from_pixel(460 * 5, 1240, image::Rgba([60, 64, 72, 255]));
        let tri_mat = m.mesh.tri_mat();
        let tex: Vec<_> = m.materials.iter().map(|t| t.diffuse.clone()).collect();
        let clear: Vec<_> = m.materials.iter().map(|t| t.mode == "Translucent").collect();
        let cut: Vec<_> = m.materials.iter().map(|t| t.cutoff).collect();
        for (i, (pose, _)) in POSES.iter().enumerate() {
            let (pos, nrm) = m.posed(*pose, 0.2);
            let s = render::Scene { pos: &pos, uv: &m.mesh.uv, tris: &m.mesh.tris, mat: &tri_mat, textures: &tex, cutoff: &cut };
            for (row, yaw, pitch, zoom) in [(0, 0.35, 0.05, 1.0), (1, 2.6, -0.3, if i == 0 { 4.5 } else { 1.0 })] {
                let yaw = if row == 1 && i == 0 { 0.2 } else { yaw };
                let pitch = if row == 1 && i == 0 { 0.0 } else { pitch };
                let im = render::shade(&s, &nrm, &clear, |_| false, yaw, pitch, zoom, 460, 620);
                image::imageops::overlay(&mut sheet, &im, 460 * i as i64, 620 * row);
            }
        }
        sheet.save(p)?;
    }
    println!("{}", dae::instructions(&m, &name));
    println!("source: {} vertices, {} triangles; {} covered triangles removed; mouth inside removed: {}; doubles merged: {}; hair thinned: {}; simplified: {}; vertices added to smooth: {}; bone length error: {:.5}%", m.source_verts, m.source_tris, m.hidden_tris, m.mouth_removed, m.doubles, m.thinned, m.simplified, m.smoothed, m.length_error * 100.0);
    println!("wrote {}", path.display());
    Ok(())
}
