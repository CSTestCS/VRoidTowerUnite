#![windows_subsystem = "windows"]
//! Desktop app: drop a .vrm, check the preview, export.
use eframe::egui::{self, Color32, RichText};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};
use vroid2tower::convert::{self, Model, Options, POSES, Pose, TOWER_MAX_MATERIALS, TOWER_MAX_VERTS};
use vroid2tower::texture::{self, Arrangement, Part, Place, SeeThrough};
use vroid2tower::{dae, render, vrm};

const WARN: Color32 = Color32::from_rgb(235, 180, 80);
const BAD: Color32 = Color32::from_rgb(240, 110, 100);
const GOOD: Color32 = Color32::from_rgb(120, 205, 130);

struct Ready {
    model: Model,
    textures: Vec<image::RgbaImage>,
    cutoff: Vec<f32>,
    clear: Vec<bool>,
    tri_mat: Vec<usize>,
}

#[derive(Clone, Copy, PartialEq)]
struct Shot {
    pose: Pose,
    time: f64,
    yaw: f64,
    pitch: f64,
    zoom: f64,
    size: [usize; 2],
    model: u64,
    /// Row of the material list to point out.
    mark: Option<usize>,
}

enum Msg {
    Loaded(PathBuf, Result<Arc<vrm::Vrm>, String>),
    Converted(u64, Result<Arc<Ready>, String>),
    Frame(Shot, image::RgbaImage),
    Exported(Result<PathBuf, String>),
}

struct App {
    tx: Sender<Msg>,
    rx: Receiver<Msg>,
    ctx: egui::Context,
    vrm: Option<Arc<vrm::Vrm>>,
    ready: Option<Arc<Ready>>,
    name: String,
    parts: Arc<Vec<Part>>,
    /// Small pictures of the avatar's textures, by material.
    thumbs: Vec<Option<egui::TextureHandle>>,
    options: Options,
    converted_with: Options,
    /// Bumped for every conversion so late results of old ones are ignored.
    job: u64,
    busy: Option<&'static str>,
    error: Option<String>,
    exported: Option<PathBuf>,
    last_dir: Option<PathBuf>,
    shot: Shot,
    playing: bool,
    drawn: Option<Shot>,
    drawing: bool,
    picture: Option<egui::TextureHandle>,
}

/// Runs work off the UI thread; a crash becomes an error message instead of a dead window.
fn background<T>(f: impl FnOnce() -> anyhow::Result<T>) -> Result<T, String> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(r) => r.map_err(|e| format!("{e:#}")),
        Err(_) => Err("Something in this file tripped up the converter. Try re-exporting it from VRoid Studio.".into()),
    }
}

impl App {
    fn new(cc: &eframe::CreationContext) -> Self {
        cc.egui_ctx.set_theme(egui::Theme::Dark);
        cc.egui_ctx.all_styles_mut(|s| {
            s.spacing.item_spacing = egui::vec2(8.0, 7.0);
            s.spacing.button_padding = egui::vec2(10.0, 5.0);
        });
        let (tx, rx) = channel();
        let mut app = App {
            tx,
            rx,
            ctx: cc.egui_ctx.clone(),
            vrm: None,
            ready: None,
            name: String::new(),
            parts: Arc::default(),
            thumbs: vec![],
            options: Options::default(),
            converted_with: Options::default(),
            job: 0,
            busy: None,
            error: None,
            exported: None,
            last_dir: None,
            shot: Shot { pose: Pose::Relaxed, time: 0.2, yaw: 0.35, pitch: 0.05, zoom: 1.0, size: [10, 10], model: 0, mark: None },
            playing: false,
            drawn: None,
            drawing: false,
            picture: None,
        };
        // Dropping a file on the .exe icon passes it as an argument.
        if let Some(p) = std::env::args_os().nth(1) {
            app.load(p.into());
        }
        app
    }

    fn spawn(&self, f: impl FnOnce() -> Msg + Send + 'static) {
        let (tx, ctx) = (self.tx.clone(), self.ctx.clone());
        std::thread::spawn(move || {
            let _ = tx.send(f());
            ctx.request_repaint();
        });
    }

    fn load(&mut self, path: PathBuf) {
        self.busy = Some("Reading avatar...");
        self.error = None;
        self.exported = None;
        self.last_dir = path.parent().map(Into::into);
        self.spawn(move || {
            let r = background(|| Ok(Arc::new(vrm::load(&std::fs::read(&path)?)?)));
            Msg::Loaded(path, r)
        });
    }

    fn convert(&mut self) {
        let Some(v) = self.vrm.clone() else { return };
        self.job += 1;
        self.busy = Some("Converting...");
        self.error = None;
        self.exported = None;
        self.converted_with = self.options.clone();
        self.parts = Arc::new(texture::parts(&v, &convert::used_materials(&v, &self.options)));
        let (job, opt) = (self.job, self.options.clone());
        self.spawn(move || {
            Msg::Converted(
                job,
                background(|| {
                    let model = convert::build(&v, &opt)?;
                    Ok(Arc::new(Ready {
                        textures: model.materials.iter().map(|m| m.diffuse.clone()).collect(),
                        cutoff: model.materials.iter().map(|m| m.cutoff).collect(),
                        clear: model.materials.iter().map(|m| m.mode == "Translucent").collect(),
                        tri_mat: model.mesh.tri_mat(),
                        model,
                    }))
                }),
            )
        });
    }

    fn receive(&mut self) {
        while let Ok(m) = self.rx.try_recv() {
            match m {
                Msg::Loaded(path, Ok(v)) => {
                    let stem = path.file_stem().unwrap_or_default().to_string_lossy().into_owned();
                    self.name = dae::safe_name(if v.title.is_empty() || !v.title.is_ascii() { &stem } else { &v.title });
                    // Loading a new version of the same avatar keeps the material choices.
                    let names = |v: &vrm::Vrm| v.materials.iter().map(|m| m.name.clone()).collect::<Vec<_>>();
                    if self.vrm.as_ref().is_none_or(|old| names(old) != names(&v)) {
                        self.options.arrange = Arrangement::new();
                        self.options.see_through = SeeThrough::new();
                    }
                    self.thumbs = v.materials.iter().map(|m| self.thumb(&v, m)).collect();
                    self.vrm = Some(v);
                    self.convert();
                }
                Msg::Converted(job, r) if job == self.job => {
                    self.busy = None;
                    match r {
                        Ok(r) => {
                            self.ready = Some(r);
                            self.shot.model = job;
                        }
                        Err(e) => {
                            self.ready = None;
                            self.error = Some(e);
                        }
                    }
                }
                Msg::Converted(..) => {}
                Msg::Loaded(_, Err(e)) => {
                    self.busy = None;
                    self.error = Some(e);
                }
                Msg::Frame(shot, img) => {
                    self.drawing = false;
                    self.drawn = Some(shot);
                    let size = [img.width() as usize, img.height() as usize];
                    let img = egui::ColorImage::from_rgba_unmultiplied(size, img.as_raw());
                    self.picture = Some(self.ctx.load_texture("preview", img, egui::TextureOptions::LINEAR));
                }
                Msg::Exported(r) => {
                    self.busy = None;
                    match r {
                        Ok(p) => self.exported = Some(p),
                        Err(e) => self.error = Some(e),
                    }
                }
            }
        }
    }

    fn draw_preview(&mut self) {
        let Some(r) = self.ready.clone() else { return };
        if self.drawing || self.drawn == Some(self.shot) {
            return;
        }
        self.drawing = true;
        let s = self.shot;
        let marked = s.mark.and_then(|i| self.parts.get(i)).map_or(vec![], |p| p.ids.clone());
        self.spawn(move || {
            let (pos, nrm) = r.model.posed(s.pose, s.time);
            let scene = render::Scene {
                pos: &pos,
                uv: &r.model.mesh.uv,
                tris: &r.model.mesh.tris,
                mat: &r.tri_mat,
                textures: &r.textures,
                cutoff: &r.cutoff,
            };
            Msg::Frame(s, render::shade(&scene, &nrm, &r.clear, |t| marked.contains(&r.model.mesh.src[r.model.mesh.tris[t][0] as usize]), s.yaw, s.pitch, s.zoom, s.size[0], s.size[1]))
        });
    }

    fn browse(&mut self) {
        let mut d = rfd::FileDialog::new().add_filter("VRM avatar", &["vrm"]);
        if let Some(p) = &self.last_dir {
            d = d.set_directory(p);
        }
        if let Some(p) = d.pick_file() {
            self.load(p);
        }
    }

    fn export(&mut self) {
        let Some(r) = self.ready.clone() else { return };
        let mut d = rfd::FileDialog::new().set_title("Choose where to put the exported folder");
        if let Some(p) = &self.last_dir {
            d = d.set_directory(p);
        }
        if let Some(dir) = d.pick_folder() {
            self.busy = Some("Writing files...");
            self.exported = None;
            self.error = None;
            let name = self.name.clone();
            self.spawn(move || Msg::Exported(background(|| dae::export(&r.model, &dir, &name))));
        }
    }

    fn thumb(&self, v: &vrm::Vrm, m: &vrm::Material) -> Option<egui::TextureHandle> {
        let mut t = image::imageops::thumbnail(v.images[m.base_image?].as_ref()?, 56, 56);
        for p in t.pixels_mut() {
            (0..3).for_each(|k| p[k] = (p[k] as f32 * m.color[k].clamp(0.0, 1.0).powf(1.0 / 2.2)) as u8);
        }
        let img = egui::ColorImage::from_rgba_unmultiplied([56, 56], t.as_raw());
        Some(self.ctx.load_texture("thumb", img, egui::TextureOptions::LINEAR))
    }

    /// Lets the user decide which parts to keep, and which of them share a Tower material.
    fn arrange(&mut self, ui: &mut egui::Ui) {
        let Some(v) = self.vrm.clone() else { return };
        let parts = self.parts.clone();
        let used = convert::used_materials(&v, &self.options);
        ui.label(RichText::new(format!("Tower allows {TOWER_MAX_MATERIALS} materials, and effects like glow or shine apply to a whole one. Keep a part on its own, or group parts that should look alike. The rest is arranged automatically. Untick a part to remove it from the avatar. The percentage makes it see-through: drag it, or click to type. Point at a row to see the part.")).weak());
        if ui.add_enabled(!(self.options.arrange.is_empty() && self.options.see_through.is_empty()), egui::Button::new("Reset")).clicked() {
            self.options.arrange.clear();
            self.options.see_through.clear();
        }
        let mut mark = None;
        for (i, p) in parts.iter().enumerate() {
            let now = self.options.arrange.get(&p.ids[0]).copied();
            let shared = self.ready.as_ref().and_then(|r| r.model.materials.iter().find(|m| m.source_ids.contains(&p.ids[0]))).is_some_and(|m| parts.iter().filter(|q| m.source_ids.contains(&q.ids[0])).count() > 1);
            let label = |c: Option<Place>| match c {
                None if now.is_some() => "Auto".to_string(),
                None => format!("Auto ({})", if shared { "shared" } else { "alone" }),
                Some(Place::Own) => "On its own".into(),
                Some(Place::Group(g)) => texture::group_name(g),
                Some(Place::Remove) => "Removed".into(),
            };
            let taken: std::collections::BTreeSet<u8> = self.options.arrange.values().filter_map(|c| if let Place::Group(g) = c { Some(*g) } else { None }).collect();
            let next = (0..TOWER_MAX_MATERIALS as u8).find(|g| !taken.contains(g));
            let mut choices = vec![None, Some(Place::Own)];
            choices.extend(taken.iter().copied().chain(next).map(|g| Some(Place::Group(g))));
            // The arrangement with this part put somewhere else, if that is still within the limit.
            let with = |c: Option<Place>| {
                let mut a = self.options.arrange.clone();
                for id in &p.ids {
                    match c {
                        Some(c) => a.insert(*id, c),
                        None => a.remove(id),
                    };
                }
                let fits = texture::slots(&v, &used, &a, &self.options.see_through) <= TOWER_MAX_MATERIALS;
                (a, fits)
            };
            let full = format!("All {TOWER_MAX_MATERIALS} materials are taken. Free one by grouping parts.");
            let mut chosen = None;
            let mut see = self.options.see_through.get(&p.ids[0]).copied().unwrap_or(0);
            let was = see;
            // See-through parts can't share with solid ones, so this can take one more material.
            let see_fits = see > 0 || {
                let mut s = self.options.see_through.clone();
                s.extend(p.ids.iter().map(|i| (*i, 50)));
                texture::slots(&v, &used, &self.options.arrange, &s) <= TOWER_MAX_MATERIALS
            };
            let row = ui.horizontal(|ui| {
                ui.set_min_height(28.0);
                let removed = now == Some(Place::Remove);
                let (a, fits) = with(if removed { None } else { Some(Place::Remove) });
                let mut keep = !removed;
                if ui.add_enabled(fits, egui::Checkbox::without_text(&mut keep)).on_hover_text(if removed { "Bring back" } else { "Remove from the avatar" }).on_disabled_hover_text(&full).clicked() {
                    chosen = Some(a);
                }
                match self.thumbs.get(p.ids[0]).and_then(|t| t.as_ref()) {
                    Some(t) => ui.add(egui::Image::new(t).fit_to_exact_size(egui::vec2(28.0, 28.0))),
                    None => ui.allocate_response(egui::vec2(28.0, 28.0), egui::Sense::hover()),
                };
                ui.allocate_ui_with_layout(egui::vec2(116.0, 28.0), egui::Layout::left_to_right(egui::Align::Center), |ui| {
                    ui.set_min_width(116.0);
                    let name = RichText::new(texture::short_name(&p.name));
                    ui.add(egui::Label::new(if removed { name.strikethrough().weak() } else { name }).truncate()).on_hover_text(&p.name);
                });
                if removed {
                    ui.label(RichText::new(label(now)).weak());
                    return;
                }
                ui.add_enabled_ui(see_fits, |ui| {
                    ui.add_sized([48.0, 24.0], egui::DragValue::new(&mut see).range(0..=texture::MAX_SEE_THROUGH).suffix("%").speed(0.5).update_while_editing(false))
                        .on_hover_text("How see-through this part is. Saved in its texture; choose Translucent for it in Tower. Tower draws such parts without shading.")
                        .on_disabled_hover_text(&full);
                });
                egui::ComboBox::from_id_salt(("place", i)).width(104.0).selected_text(label(now)).show_ui(ui, |ui| {
                    for c in choices {
                        let (a, fits) = with(c);
                        let r = ui.add_enabled(fits, egui::Button::selectable(c == now, label(c))).on_disabled_hover_text(&full);
                        if r.clicked() {
                            chosen = Some(a);
                            ui.close();
                        }
                    }
                });
            });
            if see != was {
                for id in &p.ids {
                    match see {
                        0 => self.options.see_through.remove(id),
                        _ => self.options.see_through.insert(*id, see),
                    };
                }
            }
            if let Some(a) = chosen {
                self.options.arrange = a;
            }
            if row.response.contains_pointer() {
                mark = Some(i);
            }
        }
        self.shot.mark = mark;
    }

    fn sidebar(&mut self, ui: &mut egui::Ui) {
        ui.add_space(8.0);
        ui.heading("VRoid to Tower Unite");
        ui.add_space(4.0);
        let idle = self.busy.is_none();
        if ui.add_enabled(idle, egui::Button::new("Open avatar (.vrm)...").min_size(egui::vec2(ui.available_width(), 32.0))).clicked() {
            self.browse();
        }
        if let Some(r) = self.ready.clone() {
            let m = &r.model;
            ui.separator();
            let by = if m.author.is_empty() { String::new() } else { format!(" by {}", m.author) };
            ui.label(format!("{}{by} (VRM {})", if m.title.is_empty() { "Untitled avatar" } else { &m.title }, m.vrm_version));
            egui::Grid::new("stats").num_columns(2).show(ui, |ui| {
                let mut row = |k: &str, v: String| {
                    ui.label(RichText::new(k).weak());
                    let over = k == "Vertices" && m.tower_verts > TOWER_MAX_VERTS;
                    ui.label(if over { RichText::new(v).color(BAD) } else { RichText::new(v) });
                    ui.end_row();
                };
                row("Vertices", format!("{} of {TOWER_MAX_VERTS} (was {})", m.tower_verts, m.source_verts));
                row("Materials", format!("{} of {TOWER_MAX_MATERIALS}", m.materials.len()));
                row("Height", format!("{:.0} cm", m.height_cm));
                row("Proportions", if m.length_error < 1e-4 { "unchanged".into() } else { format!("{:.2}% off", m.length_error * 100.0) });
            });
            if m.simplified {
                ui.colored_label(WARN, "The avatar was over Tower's vertex limit, so its mesh was simplified, starting with the hair. The face is kept intact where possible.");
            }
            for n in &m.license_notes {
                ui.colored_label(WARN, n);
            }
            for n in &m.notes {
                ui.label(RichText::new(n).weak());
            }
            if m.spring_bones > 0 && m.springs_kept == 0 {
                ui.label(RichText::new("Hair and skirts follow the body but don't swing: Tower doesn't accept extra bones.").weak());
            }
        }
        ui.separator();
        self.shot.mark = None;
        if self.vrm.is_some() {
            ui.collapsing("Materials", |ui| self.arrange(ui));
        }
        ui.collapsing("Options", |ui| {
            let o = &mut self.options;
            ui.checkbox(&mut o.reduce, "Reduce vertices if there are too many").on_hover_text("Merges doubles, then thins hair, then simplifies the rest. Turn off to keep every detail and make room by removing parts instead.");
            ui.add_enabled(o.reduce, egui::Slider::new(&mut o.max_verts, 5000..=TOWER_MAX_VERTS).step_by(500.0).text("vertices"))
                .on_hover_text("The avatar is only simplified if it has more than this. The number is an estimate of what Tower will count, so leave some room below 30000.");
            egui::ComboBox::from_id_salt("tex").selected_text(format!("{} px", o.max_texture)).show_ui(ui, |ui| {
                for s in [512, 1024, 2048] {
                    ui.selectable_value(&mut o.max_texture, s, format!("{s} px{}", if s == 1024 { " (recommended)" } else { "" }));
                }
            }).response.on_hover_text("Largest texture. Tower's limit is 40 MB for the whole model.");
            ui.checkbox(&mut o.smooth, "Smooth hands, neck and shoulders").on_hover_text("VRoid models these with few, large triangles, which shows under Tower's lighting. Rounds them off using vertices that are left over.");
            ui.checkbox(&mut o.backfaces, "Add inner sides to cloth and hair").on_hover_text("Tower draws surfaces from one side only. Without this you can see through skirts and hair from behind.");
            ui.checkbox(&mut o.remove_hidden, "Remove surface hidden under clothes").on_hover_text("VRoid stacks skin and clothes less than a millimetre apart, so covered skin can poke through when the avatar moves. Skin near openings and hems is kept, tucked in slightly.");
            ui.checkbox(&mut o.remove_mouth, "Remove the inside of the mouth").on_hover_text("Tower avatars can't open their mouth, so it is never seen. It is kept if the avatar's neutral face has an open mouth.");
            ui.checkbox(&mut o.normal_maps, "Export normal maps");
            ui.add_enabled(o.normal_maps, egui::Checkbox::new(&mut o.flip_green, "Unreal-style normal maps")).on_hover_text("Turn off if bumps look inverted in Tower.");
            ui.checkbox(&mut o.forearm_twist, "Use forearm twist bones").on_hover_text("Reduces pinching at the wrist, but changes the original forearm weights.");
            ui.checkbox(&mut o.keep_springs, "Keep spring bones (experimental)").on_hover_text("Exports hair and skirt bones as extra bones. Tower's guide says extra bones aren't supported, so the import will probably fail. Only useful if a game update adds support.");
        });
        if self.ready.is_some() || self.vrm.is_some() {
            ui.horizontal(|ui| {
                ui.label("Name");
                ui.add(egui::TextEdit::singleline(&mut self.name).desired_width(f32::INFINITY));
            });
            if let Some(m) = self.ready.as_ref().map(|r| &r.model)
                && m.tower_verts > TOWER_MAX_VERTS
            {
                ui.colored_label(BAD, format!("{} To export it, untick parts you don't need under Materials{}, or turn off \"Add inner sides\" under Options.", m.over_limit(), if self.options.reduce { "" } else { ", let the app reduce vertices" }));
            }
            let b = egui::Button::new(RichText::new("Export for Tower Unite...").strong().color(Color32::WHITE)).fill(Color32::from_rgb(92, 72, 190)).min_size(egui::vec2(ui.available_width(), 36.0));
            if ui.add_enabled(idle && self.ready.as_ref().is_some_and(|r| r.model.tower_verts <= TOWER_MAX_VERTS) && !self.name.trim().is_empty(), b).clicked() {
                self.export();
            }
        }
        if let Some(b) = self.busy {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(b);
            });
        }
        if let Some(e) = &self.error {
            ui.colored_label(BAD, e);
        }
        if let Some(p) = self.exported.clone() {
            ui.colored_label(GOOD, format!("Saved {}", p.file_name().unwrap_or_default().to_string_lossy()));
            if ui.button("Open folder").clicked() {
                let dir = p.parent().unwrap_or(&p);
                let cmd = if cfg!(windows) { "explorer" } else { "xdg-open" };
                let _ = std::process::Command::new(cmd).arg(dir).spawn();
            }
            ui.label("Next, in Tower Unite: Workshop Editor > Player Model/Item Creation > My Imports > Player Model > Import, then pick that .dae file.");
            if let Some(r) = &self.ready {
                ui.label("Then set each material's Transparency:");
                egui::Grid::new("mats").num_columns(2).striped(true).show(ui, |ui| {
                    for m in &r.model.materials {
                        ui.label(m.mode);
                        ui.add(egui::Label::new(RichText::new(&m.name).small()).extend());
                        ui.end_row();
                    }
                });
                ui.label(RichText::new("This list is also in HOW TO IMPORT.txt.").weak());
            }
        }
        ui.add_space(8.0);
    }

    fn preview(&mut self, ui: &mut egui::Ui) {
        if self.ready.is_none() {
            ui.centered_and_justified(|ui| {
                ui.label(RichText::new(if self.busy.is_some() { "" } else { "Drop a .vrm file here" }).size(22.0).weak());
            });
            return;
        }
        ui.horizontal_wrapped(|ui| {
            for (p, n) in POSES {
                ui.selectable_value(&mut self.shot.pose, p, n);
            }
            if matches!(self.shot.pose, Pose::Walk | Pose::Wave) {
                ui.checkbox(&mut self.playing, "Play");
            }
            ui.label(RichText::new("Drag to turn, scroll to zoom").weak());
        });
        let (rect, r) = ui.allocate_exact_size(ui.available_size(), egui::Sense::drag());
        let px = ui.ctx().pixels_per_point();
        self.shot.size = [rect.width(), rect.height()].map(|v| ((v * px) as usize).clamp(16, 1600));
        let d = r.drag_delta();
        self.shot.yaw -= d.x as f64 * 0.01;
        self.shot.pitch = (self.shot.pitch + d.y as f64 * 0.01).clamp(-1.4, 1.4);
        if r.hovered() {
            let s = ui.input(|i| i.smooth_scroll_delta.y) as f64;
            self.shot.zoom = (self.shot.zoom * (s * 0.004).exp()).clamp(0.6, 8.0);
        }
        if self.playing && matches!(self.shot.pose, Pose::Walk | Pose::Wave) {
            self.shot.time = ui.input(|i| i.time) % 1.0;
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(33));
        }
        if let Some(t) = &self.picture {
            ui.painter().image(t.id(), rect, egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)), Color32::WHITE);
        }
        self.draw_preview();
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _: &mut eframe::Frame) {
        self.receive();
        let dropped = ui.input(|i| i.raw.dropped_files.first().map(|f| f.path().to_path_buf()));
        if let Some(p) = dropped
            && self.busy.is_none()
        {
            self.load(p);
        }
        egui::Panel::left("side").exact_size(400.0).resizable(false).show(ui, |ui| {
            egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| self.sidebar(ui));
        });
        egui::CentralPanel::default().show(ui, |ui| self.preview(ui));
        // Reconvert once a slider is let go.
        if self.busy.is_none() && self.vrm.is_some() && self.options != self.converted_with && !ui.input(|i| i.pointer.any_down()) {
            self.convert();
        }
    }
}

fn main() -> eframe::Result {
    let icon = eframe::icon_data::from_png_bytes(include_bytes!("../assets/icon.png")).expect("bundled icon");
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1090.0, 760.0]).with_min_inner_size([760.0, 520.0]).with_icon(icon).with_drag_and_drop(true),
        ..Default::default()
    };
    eframe::run_native("VRoid to Tower Unite", options, Box::new(|cc| Ok(Box::new(App::new(cc)))))
}
