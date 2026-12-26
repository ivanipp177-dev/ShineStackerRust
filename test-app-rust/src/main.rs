//! Минимальное окно-стенд для ShineStackerRust на egui:
//! выбор папки стека (`stack.json` + raw-кадры), стекинг в фоновом
//! потоке с прогрессом по фазам библиотеки, кнопка «Отмена»
//! (AtomicBool библиотеки), результат — в главном окне.
//!
//! В отличие от WPF-варианта (`test-app/`) приложение линкуется
//! напрямую к rlib библиотеки и не проверяет DLL/ABI — для этого
//! служат WPF-приложение и ctypes-прогон (см. docs/NATIVE_DLL.md).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant};

use eframe::egui;
use shine_stacker_rust::{
    stack_borrowed, AlignParams, ChannelOrder, Error, ImageF32, Phase, Progress, PyramidParams,
    StackParams,
};

// ---------------------------------------------------------------------------
// Форматы кадров стека (как в stack.json сэмплов)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FrameFormat {
    Gray8,
    Bgr24,
    Bgr32,
    Rgb24,
}

impl FrameFormat {
    fn bpp(self) -> usize {
        match self {
            FrameFormat::Gray8 => 1,
            FrameFormat::Bgr24 | FrameFormat::Rgb24 => 3,
            FrameFormat::Bgr32 => 4,
        }
    }

    fn label(self) -> &'static str {
        match self {
            FrameFormat::Gray8 => "Gray8",
            FrameFormat::Bgr24 => "Bgr24",
            FrameFormat::Bgr32 => "Bgr32",
            FrameFormat::Rgb24 => "Rgb24",
        }
    }

    fn from_name(name: &str) -> Result<Self, String> {
        match name {
            "Gray8" => Ok(FrameFormat::Gray8),
            "Bgr24" => Ok(FrameFormat::Bgr24),
            "Bgr32" => Ok(FrameFormat::Bgr32),
            "Rgb24" => Ok(FrameFormat::Rgb24),
            other => Err(format!("Неподдерживаемый формат в stack.json: {other}")),
        }
    }

    /// Веса gray-конверсии в порядке следования каналов в файле.
    fn gray_weights(self) -> [f32; 3] {
        if self == FrameFormat::Rgb24 {
            [0.299, 0.587, 0.114] // R, G, B
        } else {
            [0.114, 0.587, 0.299] // B, G, R
        }
    }
}

#[derive(Debug, Clone)]
struct StackInfo {
    width: u32,
    height: u32,
    format: FrameFormat,
    frames: Vec<PathBuf>,
}

// ---------------------------------------------------------------------------
// Минимальный разбор stack.json (без serde: известны только нужные поля)
// ---------------------------------------------------------------------------

fn extract_string_after(rest: &str) -> Option<String> {
    let colon = rest.find(':')?;
    let rest = &rest[colon + 1..];
    let start = rest.find('"')?;
    let mut out = String::new();
    let mut escaped = false;
    for c in rest[start + 1..].chars() {
        if escaped {
            out.push(c);
            escaped = false;
        } else if c == '\\' {
            escaped = true;
        } else if c == '"' {
            return Some(out);
        } else {
            out.push(c);
        }
    }
    None
}

fn extract_string(text: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\"");
    let pos = text.find(&pat)? + pat.len();
    extract_string_after(&text[pos..])
}

fn extract_number(text: &str, key: &str) -> Option<u32> {
    let pat = format!("\"{key}\"");
    let pos = text.find(&pat)? + pat.len();
    let rest = &text[pos..];
    let colon = rest.find(':')?;
    let rest = rest[colon + 1..].trim_start();
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

fn extract_file_names(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut offset = 0;
    while let Some(pos) = text[offset..].find("\"FileName\"") {
        let start = offset + pos + "\"FileName\"".len();
        if let Some(name) = extract_string_after(&text[start..]) {
            out.push(name);
        }
        offset = start;
    }
    out
}

fn load_stack(folder: &Path) -> Result<StackInfo, String> {
    let mut jsons: Vec<PathBuf> = std::fs::read_dir(folder)
        .map_err(|e| format!("Не открыть папку {}: {e}", folder.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.extension()
                .map(|x| x.eq_ignore_ascii_case("json"))
                .unwrap_or(false)
        })
        .collect();
    jsons.sort_by_key(|p| {
        p.file_name()
            .map(|n| n != "stack.json")
            .unwrap_or(true)
    });
    let json_path = jsons.into_iter().next().ok_or_else(|| {
        "В папке нет stack.json. Ожидается стек формата samples (Width/Height/Frames)."
            .to_string()
    })?;
    let text = std::fs::read_to_string(&json_path)
        .map_err(|e| format!("Не прочитать {}: {e}", json_path.display()))?;

    let width = extract_number(&text, "Width").ok_or("В stack.json нет Width")?;
    let height = extract_number(&text, "Height").ok_or("В stack.json нет Height")?;
    if width == 0 || height == 0 {
        return Err("Нулевые размеры в stack.json".into());
    }
    let format_text = extract_string(&text, "Format").unwrap_or_else(|| "Bgr32".to_string());
    let format = FrameFormat::from_name(&format_text)?;

    let names = extract_file_names(&text);
    if names.is_empty() {
        return Err("В stack.json нет Frames[].FileName".into());
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|v| v.checked_mul(format.bpp()))
        .ok_or("Размер кадра переполняет usize")?;
    let mut frames = Vec::with_capacity(names.len());
    for name in &names {
        let path = folder.join(name);
        let len = std::fs::metadata(&path)
            .map_err(|e| format!("Нет кадра {name}: {e}"))?
            .len();
        if len != expected as u64 {
            return Err(format!(
                "{name}: размер {len} не равен ожидаемому {expected} ({width}×{height}×{})",
                format.bpp()
            ));
        }
        frames.push(path);
    }
    Ok(StackInfo {
        width,
        height,
        format,
        frames,
    })
}

fn total_mb(info: &StackInfo) -> u64 {
    info.frames
        .iter()
        .filter_map(|p| std::fs::metadata(p).ok().map(|m| m.len()))
        .sum::<u64>()
        / (1024 * 1024)
}

// ---------------------------------------------------------------------------
// Потоковая конверсия кадров: файл читается заново на каждом этапе,
// всё множество кадров в памяти приложение не держит.
// ---------------------------------------------------------------------------

fn read_frame(path: &Path, format: FrameFormat, width: u32, height: u32) -> Result<Vec<u8>, Error> {
    let bytes = std::fs::read(path).map_err(|_| Error::InvalidParameter("cannot read frame file"))?;
    let expected = width as usize * height as usize * format.bpp();
    if bytes.len() != expected {
        return Err(Error::InvalidParameter("frame size mismatch"));
    }
    Ok(bytes)
}

fn frame_to_gray(path: &Path, format: FrameFormat, width: u32, height: u32) -> Result<Vec<f32>, Error> {
    let bytes = read_frame(path, format, width, height)?;
    let weights = format.gray_weights();
    let mut gray = Vec::with_capacity(width as usize * height as usize);
    match format {
        FrameFormat::Gray8 => gray.extend(bytes.iter().map(|&v| v as f32)),
        _ => {
            for px in bytes.chunks_exact(format.bpp()) {
                gray.push(
                    weights[0] * px[0] as f32
                        + weights[1] * px[1] as f32
                        + weights[2] * px[2] as f32,
                );
            }
        }
    }
    Ok(gray)
}

/// Внутреннее представление библиотеки — 3 канала BGR f32.
fn frame_to_bgr(path: &Path, format: FrameFormat, width: u32, height: u32) -> Result<ImageF32, Error> {
    let bytes = read_frame(path, format, width, height)?;
    let mut data = Vec::with_capacity(width as usize * height as usize * 3);
    match format {
        FrameFormat::Gray8 => {
            for &v in &bytes {
                let f = v as f32;
                data.extend_from_slice(&[f, f, f]);
            }
        }
        FrameFormat::Rgb24 => {
            for px in bytes.chunks_exact(3) {
                data.extend_from_slice(&[px[2] as f32, px[1] as f32, px[0] as f32]);
            }
        }
        _ => {
            for px in bytes.chunks_exact(format.bpp()) {
                data.extend_from_slice(&[px[0] as f32, px[1] as f32, px[2] as f32]);
            }
        }
    }
    Ok(ImageF32 {
        width,
        height,
        channels: 3,
        data,
    })
}

// ---------------------------------------------------------------------------
// Рабочий поток
// ---------------------------------------------------------------------------

enum WorkerMsg {
    Progress { fraction: f32, label: String },
    Done {
        image: ImageF32,
        frames_used: usize,
        reference_index: usize,
        align_ms: u64,
        fusion_ms: u64,
        elapsed_secs: f64,
    },
    Failed(String),
    Cancelled,
}

fn phase_band(p: Progress) -> (f32, String) {
    let (name, lo, hi) = match p.phase {
        Phase::Aligning => ("Выравнивание", 0.0f32, 35.0f32),
        Phase::BuildingPyramids => ("Пирамиды", 35.0, 55.0),
        Phase::FusingBase => ("Слияние базы", 55.0, 65.0),
        Phase::FusingLevels => ("Слияние уровней", 65.0, 90.0),
        Phase::Collapsing => ("Сборка результата", 90.0, 100.0),
    };
    let pct = if p.total == 0 {
        0.0
    } else {
        p.current as f32 * 100.0 / p.total as f32
    };
    let fraction = (lo + (hi - lo) * pct / 100.0) / 100.0;
    (fraction, format!("{name}: {}/{} ({pct:.0}%)…", p.current, p.total))
}

fn run_stack(info: StackInfo, cancel: Arc<AtomicBool>, tx: Sender<WorkerMsg>) {
    let started = Instant::now();
    let params = StackParams {
        align_enabled: true,
        align: AlignParams {
            channel_order: ChannelOrder::Bgr,
            ..Default::default()
        },
        pyramid: PyramidParams {
            channel_order: ChannelOrder::Bgr,
            ..Default::default()
        },
    };

    let paths_gray = info.frames.clone();
    let paths_color = info.frames.clone();
    let (width, height, format) = (info.width, info.height, info.format);
    let get_gray = move |i: usize| frame_to_gray(&paths_gray[i], format, width, height);
    let get_image = move |i: usize| frame_to_bgr(&paths_color[i], format, width, height);

    let tx_progress = tx.clone();
    let progress = move |p: Progress| {
        let (fraction, label) = phase_band(p);
        let _ = tx_progress.send(WorkerMsg::Progress { fraction, label });
    };

    let result = stack_borrowed(
        info.frames.len(),
        info.width,
        info.height,
        get_gray,
        get_image,
        &params,
        Some(&cancel),
        Some(&progress),
    );
    match result {
        Ok(res) => {
            let _ = tx.send(WorkerMsg::Done {
                image: res.image,
                frames_used: res.frames_used,
                reference_index: res.reference_index,
                align_ms: res.align_ms,
                fusion_ms: res.fusion_ms,
                elapsed_secs: started.elapsed().as_secs_f64(),
            });
        }
        Err(Error::Cancelled) => {
            let _ = tx.send(WorkerMsg::Cancelled);
        }
        Err(e) => {
            let _ = tx.send(WorkerMsg::Failed(e.to_string()));
        }
    }
}

fn image_to_color(image: &ImageF32) -> egui::ColorImage {
    fn conv(v: f32) -> u8 {
        v.round().clamp(0.0, 255.0) as u8
    }
    let mut rgba = Vec::with_capacity(image.width as usize * image.height as usize * 4);
    if image.channels == 3 {
        // Внутренний порядок библиотеки — BGR, egui ждёт RGBA.
        for px in image.data.chunks_exact(3) {
            rgba.extend_from_slice(&[conv(px[2]), conv(px[1]), conv(px[0]), 255]);
        }
    } else {
        for &v in &image.data {
            let g = conv(v);
            rgba.extend_from_slice(&[g, g, g, 255]);
        }
    }
    egui::ColorImage::from_rgba_unmultiplied(
        [image.width as usize, image.height as usize],
        &rgba,
    )
}

// ---------------------------------------------------------------------------
// Окно
// ---------------------------------------------------------------------------

struct TestApp {
    folder_text: String,
    info: Option<StackInfo>,
    info_text: String,
    status: String,
    status_error: bool,
    busy: bool,
    progress: f32,
    cancel: Arc<AtomicBool>,
    rx: Option<Receiver<WorkerMsg>>,
    result: Option<egui::TextureHandle>,
    texture_seq: u32,
}

impl TestApp {
    fn new() -> Self {
        Self {
            folder_text: "Папка с кадрами не выбрана".to_string(),
            info: None,
            info_text: "Выберите папку со стеком (stack.json + raw-кадры).".to_string(),
            status: "Готово к работе.".to_string(),
            status_error: false,
            busy: false,
            progress: 0.0,
            cancel: Arc::new(AtomicBool::new(false)),
            rx: None,
            result: None,
            texture_seq: 0,
        }
    }

    fn set_status(&mut self, text: impl Into<String>, error: bool) {
        self.status = text.into();
        self.status_error = error;
    }

    fn start_stacking(&mut self) {
        let Some(info) = self.info.clone() else {
            return;
        };
        self.cancel.store(false, Ordering::SeqCst);
        self.busy = true;
        self.progress = 0.0;
        self.result = None;
        self.set_status("Стекинг запущен…", false);
        let (tx, rx) = channel();
        self.rx = Some(rx);
        let cancel = self.cancel.clone();
        std::thread::spawn(move || run_stack(info, cancel, tx));
    }

    fn poll_messages(&mut self, ctx: &egui::Context) {
        let mut msgs = Vec::new();
        if let Some(rx) = &self.rx {
            while let Ok(msg) = rx.try_recv() {
                msgs.push(msg);
            }
        }
        for msg in msgs {
            match msg {
                WorkerMsg::Progress { fraction, label } => {
                    self.progress = fraction;
                    self.set_status(label, false);
                }
                WorkerMsg::Done {
                    image,
                    frames_used,
                    reference_index,
                    align_ms,
                    fusion_ms,
                    elapsed_secs,
                } => {
                    self.busy = false;
                    self.rx = None;
                    self.progress = 1.0;
                    self.texture_seq += 1;
                    let name = format!("result-{}", self.texture_seq);
                    self.result = Some(ctx.load_texture(name, image_to_color(&image), egui::TextureOptions::LINEAR));
                    self.set_status(
                        format!(
                            "Готово за {elapsed_secs:.1} с: использовано кадров {frames_used}, \
                             опорный кадр {}; align {align_ms} мс, fusion {fusion_ms} мс.",
                            reference_index + 1
                        ),
                        false,
                    );
                }
                WorkerMsg::Failed(e) => {
                    self.busy = false;
                    self.rx = None;
                    self.set_status(format!("Ошибка стекинга: {e}"), true);
                }
                WorkerMsg::Cancelled => {
                    self.busy = false;
                    self.rx = None;
                    self.set_status("Стекинг отменён пользователем.", true);
                }
            }
        }
        if self.busy {
            ctx.request_repaint_after(Duration::from_millis(80));
        }
    }
}

impl eframe::App for TestApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_messages(ctx);
        let texture_info = self.result.as_ref().map(|t| (t.id(), t.size_vec2()));

        egui::CentralPanel::default().show(ctx, |ui| {
            ui.heading("ShineStackerRust — тестовое приложение (Rust/egui)");
            ui.label(
                "Библиотека линкуется напрямую (rlib); DLL-вариант — в WPF-приложении test-app/.",
            );

            ui.horizontal(|ui| {
                let folder_btn = ui.add_enabled(!self.busy, egui::Button::new("Выбрать папку…"));
                if folder_btn.clicked() {
                    if let Some(path) = rfd::FileDialog::new()
                        .set_title("Папка со стеком (stack.json + raw-кадры)")
                        .pick_folder()
                    {
                        self.folder_text = path.display().to_string();
                        match load_stack(&path) {
                            Ok(info) => {
                                self.info_text = format!(
                                    "Стек: {}×{}, формат {}, кадров: {}, объём исходников: ~{} МБ. \
                                     На время стекинга файлы перечитываются потоками по одному кадру.",
                                    info.width,
                                    info.height,
                                    info.format.label(),
                                    info.frames.len(),
                                    total_mb(&info)
                                );
                                self.info = Some(info);
                                self.result = None;
                                self.progress = 0.0;
                                self.set_status(
                                    "Папка загружена. Нажмите «Запустить стекинг».",
                                    false,
                                );
                            }
                            Err(e) => {
                                self.info = None;
                                self.info_text = "Ошибка загрузки стека.".to_string();
                                self.set_status(e, true);
                            }
                        }
                    }
                }
                ui.label(&self.folder_text);
            });
            ui.label(&self.info_text);
            ui.separator();

            ui.horizontal(|ui| {
                let can_stack = !self.busy
                    && self
                        .info
                        .as_ref()
                        .map(|i| i.frames.len() >= 2)
                        .unwrap_or(false);
                if ui
                    .add_enabled(can_stack, egui::Button::new("Запустить стекинг"))
                    .clicked()
                {
                    self.start_stacking();
                }
                if ui
                    .add_enabled(self.busy, egui::Button::new("Отмена"))
                    .clicked()
                {
                    self.cancel.store(true, Ordering::SeqCst);
                    self.set_status("Отмена запрошена…", false);
                }
            });

            ui.add(egui::ProgressBar::new(self.progress).show_percentage());
            if self.status_error {
                ui.colored_label(egui::Color32::RED, &self.status);
            } else {
                ui.label(&self.status);
            }
            ui.separator();

            egui::ScrollArea::both().show(ui, |ui| {
                if let Some((id, size)) = texture_info {
                    let avail = ui.available_width().max(1.0);
                    let scale = avail / size.x;
                    let rect_size = egui::Vec2::new(avail, size.y * scale);
                    let (rect, _) = ui.allocate_exact_size(rect_size, egui::Sense::hover());
                    ui.painter().image(
                        id,
                        rect,
                        egui::Rect::from_min_max(egui::Pos2::ZERO, egui::Pos2::new(1.0, 1.0)),
                        egui::Color32::WHITE,
                    );
                } else {
                    ui.label("Результат появится здесь после стекинга.");
                }
            });
        });
    }
}

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1150.0, 780.0])
            .with_title("ShineStackerRust — тест (Rust/egui)"),
        ..Default::default()
    };
    eframe::run_native(
        "ShineStackerRust Test (Rust/egui)",
        options,
        Box::new(|_cc| Ok(Box::new(TestApp::new()))),
    )
}
