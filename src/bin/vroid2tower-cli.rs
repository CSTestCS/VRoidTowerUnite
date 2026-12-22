//! Command line version, for scripts and batch conversion.
use vroid2tower::{convert::{self, Options, POSES}, dae, render};

const USAGE: &str = "usage: vroid2tower-cli <avatar.vrm> [output folder] [options]
  --name NAME          name of the exported model
  --max-verts N        vertex budget (default 28500, Tower's limit is 30000)
  --texture-size N     largest texture (default 1024)
  --no-backfaces       don't add back faces for two-sided cloth/hair
  --keep-hidden        keep skin that is covered by clothes exactly as it is (may clip through)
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
            "--keep-hidden" => o.remove_hidden = false,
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
    let m = convert::convert(&std::fs::read(input)?, &o)?;
    let stem = input.file_stem().unwrap_or_default().to_string_lossy();
    let name = name.unwrap_or_else(|| if m.title.is_ascii() && !m.title.is_empty() { m.title.clone() } else { stem.into_owned() });
    let out = files.get(1).map_or_else(|| input.parent().unwrap_or(".".as_ref()).to_path_buf(), Into::into);
    let path = dae::export(&m, &out, &name)?;
    if let Some(p) = preview {
        let mut sheet = image::RgbaImage::from_pixel(460 * 5, 1240, image::Rgba([60, 64, 72, 255]));
        let tri_mat = m.mesh.tri_mat();
        let tex: Vec<_> = m.materials.iter().map(|t| t.diffuse.clone()).collect();
        let cut: Vec<_> = m.materials.iter().map(|t| t.cutoff).collect();
        for (i, (pose, _)) in POSES.iter().enumerate() {
            let (pos, nrm) = m.posed(*pose, 0.2);
            let s = render::Scene { pos: &pos, uv: &m.mesh.uv, tris: &m.mesh.tris, mat: &tri_mat, textures: &tex, cutoff: &cut };
            for (row, yaw, pitch, zoom) in [(0, 0.35, 0.05, 1.0), (1, 2.6, -0.3, if i == 0 { 4.5 } else { 1.0 })] {
                let yaw = if row == 1 && i == 0 { 0.2 } else { yaw };
                let pitch = if row == 1 && i == 0 { 0.0 } else { pitch };
                let im = render::shade(&s, &nrm, yaw, pitch, zoom, 460, 620);
                image::imageops::overlay(&mut sheet, &im, 460 * i as i64, 620 * row);
            }
        }
        sheet.save(p)?;
    }
    println!("{}", dae::instructions(&m, &name));
    println!("source: {} vertices, {} triangles; {} covered triangles removed; simplified: {}; bone length error: {:.5}%", m.source_verts, m.source_tris, m.hidden_tris, m.simplified, m.length_error * 100.0);
    println!("wrote {}", path.display());
    Ok(())
}
