//! Small software rasteriser. It draws the preview exactly like Tower does
//! (one-sided, alpha-tested) and finds which back faces are visible from outside.
use glam::{DMat3, DVec2, DVec3};
use image::{Rgba, RgbaImage};

#[derive(Clone, Copy)]
pub struct Scene<'a> {
    pub pos: &'a [DVec3],
    pub uv: &'a [[f32; 2]],
    pub tris: &'a [[u32; 3]],
    /// Per triangle: texture index.
    pub mat: &'a [usize],
    pub textures: &'a [RgbaImage],
    /// Per texture: alpha below this is not drawn (0 = solid).
    pub cutoff: &'a [f32],
}

pub struct View {
    /// Rows: right, up, towards the viewer.
    pub rot: DMat3,
    pub center: DVec3,
    pub px_per_cm: f64,
    pub w: usize,
    pub h: usize,
}

pub fn view_rot(yaw: f64, pitch: f64) -> DMat3 {
    // yaw 0 looks at the avatar's front (it faces -Y)
    let back = DVec3::new(yaw.sin() * pitch.cos(), -yaw.cos() * pitch.cos(), pitch.sin());
    let right = DVec3::new(yaw.cos(), yaw.sin(), 0.0);
    DMat3::from_cols(right, back.cross(right), back).transpose()
}

pub fn texel(img: &RgbaImage, uv: [f32; 2]) -> Rgba<u8> {
    let (w, h) = img.dimensions();
    let f = |c: f32, n: u32| (((c - c.floor()) * n as f32) as u32).min(n - 1);
    *img.get_pixel(f(uv[0], w), f(uv[1], h))
}

/// Calls `hit(pixel, triangle, is_back, barycentrics, depth)` for every surface under each pixel.
fn scan(s: &Scene, v: &View, draw: impl Fn(usize, bool) -> bool, mut hit: impl FnMut(usize, usize, bool, DVec3, f64)) {
    let proj: Vec<DVec3> = s
        .pos
        .iter()
        .map(|p| {
            let q = v.rot * (*p - v.center) * v.px_per_cm;
            DVec3::new(q.x + v.w as f64 / 2.0, v.h as f64 / 2.0 - q.y, q.z)
        })
        .collect();
    for (ti, t) in s.tris.iter().enumerate() {
        let [a, b, c] = t.map(|i| proj[i as usize]);
        let e = |p: DVec3, q: DVec3, x: f64, y: f64| (q.x - p.x) * (y - p.y) - (q.y - p.y) * (x - p.x);
        let area = e(a, b, c.x, c.y);
        // Counter-clockwise is front; screen y points down, so front has negative area.
        let back = area > 0.0;
        if area.abs() < 1e-9 || !draw(ti, back) {
            continue;
        }
        let lo = |f: fn(DVec3) -> f64| f(a).min(f(b)).min(f(c)).floor().max(0.0) as usize;
        let hi = |f: fn(DVec3) -> f64, m: usize| (f(a).max(f(b)).max(f(c)).ceil().max(0.0) as usize).min(m);
        for y in lo(|p| p.y)..hi(|p| p.y, v.h) {
            for x in lo(|p| p.x)..hi(|p| p.x, v.w) {
                let (fx, fy) = (x as f64 + 0.5, y as f64 + 0.5);
                let w = DVec3::new(e(b, c, fx, fy), e(c, a, fx, fy), e(a, b, fx, fy)) / area;
                if w.min_element() >= 0.0 {
                    hit(y * v.w + x, ti, back, w, w.x * a.z + w.y * b.z + w.z * c.z);
                }
            }
        }
    }
}

fn cut_out(s: &Scene, t: usize, w: DVec3) -> bool {
    let cut = s.cutoff[s.mat[t]];
    cut > 0.0 && (texel(&s.textures[s.mat[t]], uv_at(s, &s.tris[t], w))[3] as f32) < cut * 255.0
}

/// Calls `hit(pixel, triangle, is_back, barycentrics)` for the front-most surface of each pixel.
pub fn rasterise(s: &Scene, v: &View, draw_back: impl Fn(usize) -> bool, hit: impl FnMut(usize, usize, bool, DVec3)) {
    front(s, v, |t, back| !back || draw_back(t), hit);
}

/// The same with a free choice of what to draw; returns the depth of each pixel.
fn front(s: &Scene, v: &View, draw: impl Fn(usize, bool) -> bool, mut hit: impl FnMut(usize, usize, bool, DVec3)) -> Vec<f64> {
    let mut depth = vec![f64::NEG_INFINITY; v.w * v.h];
    let mut best = vec![(u32::MAX, false, DVec3::ZERO); v.w * v.h];
    scan(s, v, draw, |i, t, back, w, z| {
        if z > depth[i] && !cut_out(s, t, w) {
            depth[i] = z;
            best[i] = (t as u32, back, w);
        }
    });
    for (i, (t, back, w)) in best.into_iter().enumerate() {
        if t != u32::MAX {
            hit(i, t as usize, back, w);
        }
    }
    depth
}

pub fn uv_at(s: &Scene, t: &[u32; 3], w: DVec3) -> [f32; 2] {
    let u = |i: u32| DVec2::new(s.uv[i as usize][0] as f64, s.uv[i as usize][1] as f64);
    let r = u(t[0]) * w.x + u(t[1]) * w.y + u(t[2]) * w.z;
    [r.x as f32, r.y as f32]
}

pub fn bounds(pos: &[DVec3]) -> (DVec3, DVec3) {
    pos.iter().fold((DVec3::splat(1e9), DVec3::splat(-1e9)), |(l, h), p| (l.min(*p), h.max(*p)))
}

/// Shaded picture on a transparent background, 2x supersampled.
/// `clear` lists textures to blend by their alpha, without shading, like Tower's Translucent
/// mode. `mark` tints triangles, to point something out.
pub fn shade(s: &Scene, normals: &[DVec3], clear: &[bool], mark: impl Fn(usize) -> bool, yaw: f64, pitch: f64, zoom: f64, w: usize, h: usize) -> RgbaImage {
    let (lo, hi) = bounds(s.pos);
    let size = hi - lo;
    let fit = (h as f64 / size.z.max(1.0)).min(w as f64 / size.x.max(size.y).max(1.0));
    let mut center = (lo + hi) / 2.0;
    if zoom > 1.5 {
        center.z = hi.z - size.z * 0.5 / zoom; // zooming in frames the head
    }
    let v = View { rot: view_rot(yaw, pitch), center, px_per_cm: fit * 0.94 * zoom * 2.0, w: w * 2, h: h * 2 };
    let mut big = vec![[0f32; 4]; v.w * v.h];
    let light = (v.rot.transpose() * DVec3::new(-0.4, 0.5, 0.8)).normalize();
    let color = |t: usize, b: DVec3| {
        let tri = &s.tris[t];
        let c = texel(&s.textures[s.mat[t]], uv_at(s, tri, b));
        let n = normals[tri[0] as usize] * b.x + normals[tri[1] as usize] * b.y + normals[tri[2] as usize] * b.z;
        let l = if clear[s.mat[t]] { 1.0 } else { (0.78 + 0.22 * n.normalize_or_zero().dot(light)) as f32 };
        let mut c = [c[0] as f32 * l, c[1] as f32 * l, c[2] as f32 * l, c[3] as f32];
        if mark(t) {
            c = [c[0] * 0.35 + 165.0 * l, c[1] * 0.35 + 60.0 * l, c[2] * 0.35 + 140.0 * l, c[3].max(130.0)];
        }
        c
    };
    let depth = front(s, &v, |t, back| !back && !clear[s.mat[t]], |i, t, _, b| {
        let c = color(t, b);
        big[i] = [c[0], c[1], c[2], 255.0];
    });
    // See-through surfaces on top, farthest first.
    let mut veils: Vec<(usize, f64, [f32; 4])> = Vec::new();
    if clear.contains(&true) {
        scan(s, &v, |t, back| !back && clear[s.mat[t]], |i, t, _, b, z| {
            if z > depth[i] && !cut_out(s, t, b) {
                veils.push((i, z, color(t, b)));
            }
        });
    }
    veils.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
    for (i, _, c) in veils {
        // Colours in `big` are already multiplied by their alpha.
        let a = c[3] / 255.0;
        (0..3).for_each(|k| big[i][k] = big[i][k] * (1.0 - a) + c[k] * a);
        big[i][3] = big[i][3] * (1.0 - a) + 255.0 * a;
    }
    RgbaImage::from_fn(w as u32, h as u32, |x, y| {
        let mut a = [0f32; 4];
        for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            let p = big[(y as usize * 2 + dy) * v.w + x as usize * 2 + dx];
            (0..4).for_each(|k| a[k] += p[k]);
        }
        let n = (a[3] / 255.0).max(1.0);
        Rgba([(a[0] / n) as u8, (a[1] / n) as u8, (a[2] / n) as u8, (a[3] / 4.0) as u8])
    })
}
