//! Laplacian pyramid focus fusion.
//!
//! Provenance: Rust rewrite of the pyramid algorithm in upstream
//! Shine Stacker `src/shinestacker/algorithms/pyramid.py` at release
//! `v1.18.2` (commit `28863f7f7a4c2b645d13c6aff29bd1fce1510779`),
//! distributed under LGPL-3.0. See `PROVENANCE.md` / `LICENSE`.
//! Modifications: idiomatic Rust rewrite on owned buffers, explicit
//! channel-order parameter (upstream/OpenCV uses BGR internally),
//! cancellation + progress hooks, no halo-reduction/tile modes yet.
//!
//! Behaviour intentionally mirrors upstream defaults:
//! generating kernel `[0.25-g/2, 0.25, g, 0.25, 0.25-g/2]` with `g = 0.4`,
//! `BORDER_REFLECT101` boundaries, energy `convolve(gray^2)` per level,
//! coarsest level fused by entropy+deviation winners, alpha premultiply
//! when a 4th channel is present, final `clip(abs(x), 0, max)` collapse.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::error::Error;
use crate::image::ImageF32;

/// Which channel order the first three channels use. Upstream (OpenCV)
/// works in BGR; .NET callers typically hold RGB/RGBA, so the order is an
/// explicit parameter instead of a silent assumption.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChannelOrder {
    /// Channels are Blue, Green, Red (upstream/OpenCV convention).
    Bgr,
    /// Channels are Red, Green, Blue (typical .NET-side convention).
    Rgb,
}

impl ChannelOrder {
    /// Grayscale weights for channels [0, 1, 2] (OpenCV BGR2GRAY family).
    fn gray_weights(self) -> [f32; 3] {
        match self {
            ChannelOrder::Bgr => [0.114, 0.587, 0.299],
            ChannelOrder::Rgb => [0.299, 0.587, 0.114],
        }
    }
}

/// Parameters of the pyramid fusion, mirroring upstream `pyramid_params`.
#[derive(Debug, Clone)]
pub struct PyramidParams {
    /// Pyramid building stops below this size (`min_size`, default 32).
    pub min_size: u32,
    /// Generating-kernel parameter `g` (default 0.4).
    pub gen_kernel: f32,
    /// Kernel/window size. Only 5 is supported (upstream 5-tap kernel).
    pub kernel_size: u32,
    /// Order of the first three channels (energy computation).
    pub channel_order: ChannelOrder,
    /// Maximum sample value (255 for 8-bit, 65535 for 16-bit).
    pub max_pixel_value: f32,
    /// Premultiply RGB by alpha for 4-channel input (upstream behaviour).
    pub premultiply_alpha: bool,
}

impl Default for PyramidParams {
    fn default() -> Self {
        Self {
            min_size: 32,
            gen_kernel: 0.4,
            kernel_size: 5,
            channel_order: ChannelOrder::Bgr,
            max_pixel_value: 65535.0,
            premultiply_alpha: true,
        }
    }
}

/// Coarse progress phases reported to the optional progress callback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Aligning,
    BuildingPyramids,
    FusingBase,
    FusingLevels,
    Collapsing,
}

/// One progress report: `current` of `total` steps within `phase`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Progress {
    pub phase: Phase,
    pub current: usize,
    pub total: usize,
}

fn check_cancel(cancel: Option<&AtomicBool>) -> Result<(), Error> {
    match cancel {
        Some(flag) if flag.load(Ordering::Relaxed) => Err(Error::Cancelled),
        _ => Ok(()),
    }
}

fn report(progress: Option<&(dyn Fn(Progress))>, current: usize, total: usize, phase: Phase) {
    if let Some(cb) = progress {
        cb(Progress {
            phase,
            current,
            total,
        });
    }
}

/// OpenCV `BORDER_REFLECT101` index mapping: `-1 -> 1`, `n -> n-2`, etc.
pub(crate) fn reflect101(index: i64, size: i64) -> usize {
    if size <= 1 {
        return 0;
    }
    let period = 2 * size - 2;
    let m = index.rem_euclid(period);
    if m < size {
        m as usize
    } else {
        (period - m) as usize
    }
}

/// 5-tap generating kernel derived from `gen_kernel`.
fn gen_kernel_1d(gen_kernel: f32) -> [f32; 5] {
    [
        0.25 - gen_kernel / 2.0,
        0.25,
        gen_kernel,
        0.25,
        0.25 - gen_kernel / 2.0,
    ]
}

/// Separable convolution with `BORDER_REFLECT101` (all channels).
fn convolve(img: &ImageF32, kernel: [f32; 5]) -> ImageF32 {
    gaussian_blur_generic(img, &kernel)
}

/// Gaussian blur (generating kernel) followed by 2x downsampling.
fn reduce_layer(img: &ImageF32, kernel: [f32; 5]) -> ImageF32 {
    let blurred = convolve(img, kernel);
    let (w, h, ch) = (
        blurred.width_usize(),
        blurred.height_usize(),
        blurred.channels as usize,
    );
    let (ow, oh) = ((w + 1) / 2, (h + 1) / 2);
    let mut data = vec![0.0f32; ow * oh * ch];
    for y in 0..oh {
        for x in 0..ow {
            for c in 0..ch {
                data[(y * ow + x) * ch + c] = blurred.data[(2 * y * w + 2 * x) * ch + c];
            }
        }
    }
    ImageF32 {
        width: ow as u32,
        height: oh as u32,
        channels: img.channels,
        data,
    }
}

/// 2x upsampling (zero insertion) followed by blur with factor 4.
fn expand_layer(img: &ImageF32, kernel: [f32; 5]) -> ImageF32 {
    let (w, h, ch) = (
        img.width_usize(),
        img.height_usize(),
        img.channels as usize,
    );
    let (ow, oh) = (2 * w, 2 * h);
    let mut up = vec![0.0f32; ow * oh * ch];
    for y in 0..h {
        for x in 0..w {
            for c in 0..ch {
                up[(2 * y * ow + 2 * x) * ch + c] = img.data[(y * w + x) * ch + c];
            }
        }
    }
    let up_img = ImageF32 {
        width: ow as u32,
        height: oh as u32,
        channels: img.channels,
        data: up,
    };
    let mut blurred = convolve(&up_img, kernel);
    for v in &mut blurred.data {
        *v *= 4.0;
    }
    blurred
}

fn crop(img: &ImageF32, width: usize, height: usize) -> ImageF32 {
    if img.width_usize() == width && img.height_usize() == height {
        return img.clone();
    }
    let ch = img.channels as usize;
    let mut data = vec![0.0f32; width * height * ch];
    for y in 0..height {
        for x in 0..width {
            for c in 0..ch {
                data[(y * width + x) * ch + c] = img.data[(y * img.width_usize() + x) * ch + c];
            }
        }
    }
    ImageF32 {
        width: width as u32,
        height: height as u32,
        channels: img.channels,
        data,
    }
}

/// Grayscale conversion of the first three channels (single channel copies).
fn gray_image(img: &ImageF32, order: ChannelOrder) -> Vec<f32> {
    let (w, h, ch) = (
        img.width_usize(),
        img.height_usize(),
        img.channels as usize,
    );
    let mut gray = vec![0.0f32; w * h];
    if ch == 1 {
        for i in 0..w * h {
            gray[i] = img.data[i];
        }
        return gray;
    }
    let [w0, w1, w2] = order.gray_weights();
    for i in 0..w * h {
        let base = i * ch;
        gray[i] = w0 * img.data[base] + w1 * img.data[base + 1] + w2 * img.data[base + 2];
    }
    gray
}

/// Separable box sum (no normalization), `BORDER_REFLECT101`, f64 accumulators.
fn window_sum(values: &[f32], width: usize, height: usize, size: usize) -> Vec<f64> {
    let radius = (size / 2) as i64;
    let mut tmp = vec![0.0f64; width * height];
    for y in 0..height {
        for x in 0..width {
            let mut acc = 0.0f64;
            for k in 0..size as i64 {
                let sx = reflect101(x as i64 + k - radius, width as i64);
                acc += values[y * width + sx] as f64;
            }
            tmp[y * width + x] = acc;
        }
    }
    let mut out = vec![0.0f64; width * height];
    for y in 0..height {
        for x in 0..width {
            let mut acc = 0.0f64;
            for k in 0..size as i64 {
                let sy = reflect101(y as i64 + k - radius, height as i64);
                acc += tmp[sy * width + x];
            }
            out[y * width + x] = acc;
        }
    }
    out
}

/// Entropy focus map of a quantized grayscale base image (upstream
/// `entropy`): `-window_sum(level * log(count(level) / N))`.
fn entropy_map(quantized: &[u32], width: usize, height: usize, window: usize) -> Vec<f32> {
    let n = quantized.len() as f64;
    let mut counts: HashMap<u32, usize> = HashMap::new();
    for &v in quantized {
        *counts.entry(v).or_insert(0) += 1;
    }
    let weights: Vec<f32> = quantized
        .iter()
        .map(|&v| {
            let count = counts[&v] as f64;
            (v as f64 * (count / n).ln()) as f32
        })
        .collect();
    window_sum(&weights, width, height, window)
        .iter()
        .map(|&v| (-v) as f32)
        .collect()
}

/// Local variance focus map (upstream `deviation`).
fn deviation_map(quantized: &[u32], width: usize, height: usize, window: usize) -> Vec<f32> {
    let gray: Vec<f32> = quantized.iter().map(|&v| v as f32).collect();
    let area = (window * window) as f64;
    let sum = window_sum(&gray, width, height, window);
    let squares: Vec<f32> = gray.iter().map(|&v| v * v).collect();
    let sum_sq = window_sum(&squares, width, height, window);
    (0..gray.len())
        .map(|i| {
            let mean = sum[i] / area;
            let mean_sq = sum_sq[i] / area;
            (mean_sq - mean * mean).max(0.0) as f32
        })
        .collect()
}

/// Fuse coarsest Gaussian levels by entropy + deviation winners (/2),
/// mirroring upstream `get_fused_base`. Base images are first converted
/// to grayscale and quantized to the input dtype range (truncation),
/// exactly like the upstream `astype(dtype)` step.
fn get_fused_base(
    bases: &[&ImageF32],
    params: &PyramidParams,
) -> ImageF32 {
    let first = bases[0];
    let (w, h, ch) = (
        first.width_usize(),
        first.height_usize(),
        first.channels as usize,
    );
    let max = params.max_pixel_value;
    let window = params.kernel_size as usize;

    let mut entropies: Vec<Vec<f32>> = Vec::with_capacity(bases.len());
    let mut deviations: Vec<Vec<f32>> = Vec::with_capacity(bases.len());
    for base in bases {
        let gray = gray_image(base, params.channel_order);
        let quantized: Vec<u32> = gray
            .iter()
            .map(|&v| v.clamp(0.0, max) as u32) // truncation, like astype(uint)
            .collect();
        entropies.push(entropy_map(&quantized, w, h, window));
        deviations.push(deviation_map(&quantized, w, h, window));
    }

    let mut data = vec![0.0f32; w * h * ch];
    for pixel in 0..w * h {
        let mut best_e = 0usize;
        let mut best_d = 0usize;
        for layer in 1..bases.len() {
            if entropies[layer][pixel] > entropies[best_e][pixel] {
                best_e = layer;
            }
            if deviations[layer][pixel] > deviations[best_d][pixel] {
                best_d = layer;
            }
        }
        for c in 0..ch {
            let idx = pixel * ch + c;
            data[idx] = (bases[best_e].data[idx] + bases[best_d].data[idx]) / 2.0;
        }
    }
    ImageF32 {
        width: first.width,
        height: first.height,
        channels: first.channels,
        data,
    }
}

/// Fuse one Laplacian level by per-pixel energy `convolve(gray^2)` winner.
/// Energies are reduced on the fly (only the running argmax is kept), so a
/// level with N frames costs one energy plane, not N.
fn fuse_laplacian_level(levels: &[&ImageF32], kernel: [f32; 5], order: ChannelOrder) -> ImageF32 {
    let first = levels[0];
    let (w, h, ch) = (
        first.width_usize(),
        first.height_usize(),
        first.channels as usize,
    );
    let mut best_energy = vec![f32::NEG_INFINITY; w * h];
    let mut best_layer = vec![0u32; w * h];
    for (layer_idx, level_img) in levels.iter().enumerate() {
        let gray = gray_image(level_img, order);
        let squared = ImageF32 {
            width: level_img.width,
            height: level_img.height,
            channels: 1,
            data: gray.iter().map(|&v| v * v).collect(),
        };
        let energy = convolve(&squared, kernel).data;
        for pixel in 0..w * h {
            if energy[pixel] > best_energy[pixel] {
                best_energy[pixel] = energy[pixel];
                best_layer[pixel] = layer_idx as u32;
            }
        }
    }
    let mut data = vec![0.0f32; w * h * ch];
    for pixel in 0..w * h {
        let src = levels[best_layer[pixel] as usize];
        for c in 0..ch {
            let idx = pixel * ch + c;
            data[idx] = src.data[idx];
        }
    }
    ImageF32 {
        width: first.width,
        height: first.height,
        channels: first.channels,
        data,
    }
}

/// Number of pyramid reductions requested from the image size:
/// `int(log2(min(w, h) / min_size))`, clamped at 0.
fn requested_levels(width: u32, height: u32, min_size: u32) -> usize {
    let min_dim = width.min(height) as f64;
    let min_size = min_size.max(1) as f64;
    if min_dim <= min_size {
        0
    } else {
        (min_dim / min_size).log2().floor() as usize
    }
}

/// Gaussian pyramid, then Laplacian pyramid in coarse-to-fine order:
/// `lap[levels]` is the coarsest Gaussian, `lap[i]` the detail at level i.
fn laplacian_pyramid(img: &ImageF32, levels: usize, kernel: [f32; 5]) -> Vec<ImageF32> {
    let mut gauss: Vec<ImageF32> = vec![img.clone()];
    for _ in 0..levels {
        let next = reduce_layer(gauss.last().expect("gauss non-empty"), kernel);
        if next.width.min(next.height) < 4 {
            break;
        }
        gauss.push(next);
    }
    let last = gauss.len() - 1;
    let mut lap: Vec<ImageF32> = Vec::with_capacity(gauss.len());
    for i in 0..last {
        let expanded = crop(
            &expand_layer(&gauss[i + 1], kernel),
            gauss[i].width_usize(),
            gauss[i].height_usize(),
        );
        let data: Vec<f32> = gauss[i]
            .data
            .iter()
            .zip(&expanded.data)
            .map(|(g, e)| g - e)
            .collect();
        lap.push(ImageF32 {
            width: gauss[i].width,
            height: gauss[i].height,
            channels: gauss[i].channels,
            data,
        });
    }
    lap.push(gauss[last].clone());
    lap
}

fn premultiply_alpha(img: &ImageF32, max_pixel_value: f32) -> ImageF32 {
    if img.channels != 4 {
        return img.clone();
    }
    let mut data = img.data.clone();
    for px in data.chunks_exact_mut(4) {
        let a_norm = px[3] / max_pixel_value;
        px[0] *= a_norm;
        px[1] *= a_norm;
        px[2] *= a_norm;
    }
    ImageF32 {
        data,
        ..img.clone()
    }
}

fn unpremultiply_alpha(img: &ImageF32, max_pixel_value: f32) -> ImageF32 {
    if img.channels != 4 {
        return img.clone();
    }
    let mut data = img.data.clone();
    let floor = 2.0f32 / 255.0; // upstream constant, dtype-independent
    for px in data.chunks_exact_mut(4) {
        let a = px[3].clamp(0.0, max_pixel_value);
        let a_norm = a / max_pixel_value;
        for c in 0..3 {
            px[c] = if a_norm > floor {
                (px[c] / a_norm.max(floor)).clamp(0.0, max_pixel_value)
            } else {
                0.0
            };
        }
        px[3] = a;
    }
    ImageF32 {
        data,
        ..img.clone()
    }
}

/// Focus-stack already-aligned frames by Laplacian pyramid fusion.
///
/// All frames must share dimensions and channel count (1, 3 or 4).
/// `cancel`, when given, is polled between frames/levels; `progress`,
/// when given, receives coarse phase reports. Neither is required.
pub fn pyramid_fusion(
    frames: &[ImageF32],
    params: &PyramidParams,
    cancel: Option<&AtomicBool>,
    progress: Option<&(dyn Fn(Progress))>,
) -> Result<ImageF32, Error> {
    if frames.is_empty() {
        return Err(Error::EmptyInput);
    }
    if params.kernel_size != 5 {
        return Err(Error::InvalidParameter(
            "kernel_size must be 5 in this port",
        ));
    }
    if !params.gen_kernel.is_finite() || params.max_pixel_value <= 0.0 {
        return Err(Error::InvalidParameter("gen_kernel/max_pixel_value"));
    }
    let first = &frames[0];
    match first.channels {
        1 | 3 | 4 => {}
        ch => return Err(Error::UnsupportedChannels(ch)),
    }
    for (i, frame) in frames.iter().enumerate().skip(1) {
        if frame.width != first.width
            || frame.height != first.height
            || frame.channels != first.channels
        {
            return Err(Error::DimensionMismatch { index: i });
        }
    }
    let kernel = gen_kernel_1d(params.gen_kernel);
    let do_alpha = params.premultiply_alpha && first.channels == 4;

    // 1) Laplacian pyramids.
    let levels = requested_levels(first.width, first.height, params.min_size);
    let mut all_laplacians: Vec<Vec<ImageF32>> = Vec::with_capacity(frames.len());
    for (i, frame) in frames.iter().enumerate() {
        check_cancel(cancel)?;
        let work;
        let src = if do_alpha {
            work = premultiply_alpha(frame, params.max_pixel_value);
            &work
        } else {
            frame
        };
        all_laplacians.push(laplacian_pyramid(src, levels, kernel));
        report(
            progress,
            i + 1,
            frames.len(),
            Phase::BuildingPyramids,
        );
    }

    let n_levels = all_laplacians[0].len() - 1; // coarse index
    let get = |frame_idx: usize, level: usize| &all_laplacians[frame_idx][level];

    // 2) Fuse coarsest Gaussian base by entropy/deviation.
    check_cancel(cancel)?;
    report(progress, 1, 1, Phase::FusingBase);
    let bases: Vec<&ImageF32> = (0..frames.len()).map(|i| get(i, n_levels)).collect();
    let fused_base = get_fused_base(&bases, params);

    // 3) Fuse detail levels, coarse to fine.
    let mut fused_levels: Vec<Option<ImageF32>> = (0..=n_levels).map(|_| None).collect();
    fused_levels[n_levels] = Some(fused_base);
    for (step, level) in (0..n_levels).rev().enumerate() {
        check_cancel(cancel)?;
        let level_imgs: Vec<&ImageF32> = (0..frames.len()).map(|i| get(i, level)).collect();
        fused_levels[level] = Some(fuse_laplacian_level(
            &level_imgs,
            kernel,
            params.channel_order,
        ));
        report(progress, step + 1, n_levels, Phase::FusingLevels);
    }

    // 4) Collapse the fused pyramid.
    let mut img = fused_levels[n_levels].take().expect("base fused");
    for (step, level) in (0..n_levels).rev().enumerate() {
        check_cancel(cancel)?;
        let expanded = crop(
            &expand_layer(&img, kernel),
            get(0, level).width_usize(),
            get(0, level).height_usize(),
        );
        let detail = fused_levels[level].as_ref().expect("level fused");
        img = ImageF32 {
            width: expanded.width,
            height: expanded.height,
            channels: expanded.channels,
            data: expanded
                .data
                .iter()
                .zip(&detail.data)
                .map(|(e, d)| e + d)
                .collect(),
        };
        report(progress, step + 1, n_levels, Phase::Collapsing);
    }

    // Upstream finish: clip(abs(x), 0, max), then undo alpha premultiply.
    for v in &mut img.data {
        *v = v.abs().clamp(0.0, params.max_pixel_value);
    }
    if do_alpha {
        img = unpremultiply_alpha(&img, params.max_pixel_value);
    }
    Ok(img)
}

/// Separable Gaussian blur with an arbitrary 1-D kernel (REFLECT101).
/// Rows are processed in parallel with scoped threads (std only, capped
/// at 8 threads; small images stay single-threaded).
pub(crate) fn gaussian_blur_generic(img: &ImageF32, kernel: &[f32]) -> ImageF32 {
    let (w, h, ch) = (
        img.width_usize(),
        img.height_usize(),
        img.channels as usize,
    );
    let r = (kernel.len() / 2) as i64;
    let row_len = w * ch;
    let threads = if h < 128 {
        1
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(8)
            .min(h)
    };
    let mut tmp = vec![0.0f32; img.data.len()];
    let mut out = vec![0.0f32; img.data.len()];
    if threads <= 1 {
        for y in 0..h {
            for x in 0..w {
                for c in 0..ch {
                    let mut acc = 0.0f32;
                    for (k, &kv) in kernel.iter().enumerate() {
                        let sx = reflect101(x as i64 + k as i64 - r, w as i64);
                        acc += kv * img.data[(y * w + sx) * ch + c];
                    }
                    tmp[(y * w + x) * ch + c] = acc;
                }
            }
        }
        for y in 0..h {
            for x in 0..w {
                for c in 0..ch {
                    let mut acc = 0.0f32;
                    for (k, &kv) in kernel.iter().enumerate() {
                        let sy = reflect101(y as i64 + k as i64 - r, h as i64);
                        acc += kv * tmp[(sy * w + x) * ch + c];
                    }
                    out[(y * w + x) * ch + c] = acc;
                }
            }
        }
    } else {
        let rows_per_chunk = (h + threads - 1) / threads;
        // Horizontal pass: output rows are independent.
        {
            let chunks: Vec<&mut [f32]> =
                tmp.chunks_mut(row_len * rows_per_chunk).collect();
            std::thread::scope(|scope| {
                for (ci, chunk) in chunks.into_iter().enumerate() {
                    let src = &img.data;
                    scope.spawn(move || {
                        let y_start = ci * rows_per_chunk;
                        for (ly, row) in chunk.chunks_mut(row_len).enumerate() {
                            let y = y_start + ly;
                            for x in 0..w {
                                for c in 0..ch {
                                    let mut acc = 0.0f32;
                                    for (k, &kv) in kernel.iter().enumerate() {
                                        let sx =
                                            reflect101(x as i64 + k as i64 - r, w as i64);
                                        acc += kv * src[(y * w + sx) * ch + c];
                                    }
                                    row[x * ch + c] = acc;
                                }
                            }
                        }
                    });
                }
            });
        }
        // Vertical pass: output rows are independent (tmp is read-only).
        {
            let chunks: Vec<&mut [f32]> =
                out.chunks_mut(row_len * rows_per_chunk).collect();
            std::thread::scope(|scope| {
                for (ci, chunk) in chunks.into_iter().enumerate() {
                    let src = &tmp;
                    scope.spawn(move || {
                        let y_start = ci * rows_per_chunk;
                        for (ly, row) in chunk.chunks_mut(row_len).enumerate() {
                            let y = y_start + ly;
                            for x in 0..w {
                                for c in 0..ch {
                                    let mut acc = 0.0f32;
                                    for (k, &kv) in kernel.iter().enumerate() {
                                        let sy =
                                            reflect101(y as i64 + k as i64 - r, h as i64);
                                        acc += kv * src[(sy * w + x) * ch + c];
                                    }
                                    row[x * ch + c] = acc;
                                }
                            }
                        }
                    });
                }
            });
        }
    }
    ImageF32 {
        width: img.width,
        height: img.height,
        channels: img.channels,
        data: out,
    }
}

/// OpenCV-style Gaussian kernel for `GaussianBlur` with ksize (0,0):
/// radius = ceil(3*sigma), weights exp(-t^2/(2 sigma^2)), normalised.
fn gaussian_kernel_auto(sigma: f32) -> Vec<f32> {
    let radius = (3.0 * sigma).ceil() as i64;
    let mut kernel = Vec::with_capacity((2 * radius + 1) as usize);
    let mut sum = 0.0f32;
    for i in -radius..=radius {
        let t = i as f32;
        let v = (-(t * t) / (2.0 * sigma * sigma)).exp();
        kernel.push(v);
        sum += v;
    }
    for v in &mut kernel {
        *v /= sum;
    }
    kernel
}

/// Sharp halo scores for one frame's Laplacian pyramid (coarse-to-fine
/// storage in this module: index 0 is the finest detail level):
/// level 0 by energy, levels >= 1 by halo support (sqrt of finest
/// energy, cumulatively reduced, Gaussian-smoothed sigma=8 for level>0).
fn halo_scores(
    lap: &[ImageF32],
    params: &PyramidParams,
    kernel: [f32; 5],
) -> Vec<Vec<f32>> {
    let finest = &lap[0];
    let gray = gray_image(finest, params.channel_order);
    let squared = ImageF32 {
        width: finest.width,
        height: finest.height,
        channels: 1,
        data: gray.iter().map(|&v| v * v).collect(),
    };
    let energy0 = convolve(&squared, kernel).data;
    let mut scores: Vec<Vec<f32>> = Vec::with_capacity(lap.len());
    scores.push(energy0.clone());
    // Unblurred cumulative support; blur is applied per level on top of
    // the reduced support (not fed back), matching Sharp's Score().
    let mut support_raw = ImageF32 {
        width: finest.width,
        height: finest.height,
        channels: 1,
        data: energy0.iter().map(|&v| v.max(0.0).sqrt()).collect(),
    };
    let blur_kernel = gaussian_kernel_auto(8.0);
    for level in 1..lap.len() {
        let reduced = crop(
            &reduce_layer(&support_raw, kernel),
            lap[level].width_usize(),
            lap[level].height_usize(),
        );
        support_raw = reduced.clone();
        if level > 0 {
            scores.push(gaussian_blur_generic(&reduced, &blur_kernel).data);
        } else {
            scores.push(reduced.data);
        }
    }
    scores
}

/// Streaming pyramid fusion with Sharp's halo-support semantics.
///
/// Frames are consumed one at a time: only the fused pyramid, the best
/// score planes and the current frame's pyramid are resident. This is
/// the memory improvement over [`pyramid_fusion`] (which stores every
/// frame's pyramid), and matches `ShineStacker.Sharp`'s PyramidFuser
/// level selection: finest by energy, coarser levels by halo support.
fn streaming_core<F>(
    mut next_frame: F,
    expected_count: usize,
    params: &PyramidParams,
    cancel: Option<&AtomicBool>,
    progress: Option<&(dyn Fn(Progress))>,
) -> Result<ImageF32, Error>
where
    F: FnMut() -> Option<Result<ImageF32, Error>>,
{
    if params.kernel_size != 5 {
        return Err(Error::InvalidParameter(
            "kernel_size must be 5 in this port",
        ));
    }
    if !params.gen_kernel.is_finite() || params.max_pixel_value <= 0.0 {
        return Err(Error::InvalidParameter("gen_kernel/max_pixel_value"));
    }
    let kernel = gen_kernel_1d(params.gen_kernel);
    let mut fused: Option<Vec<ImageF32>> = None;
    let mut best: Option<Vec<Vec<f32>>> = None;
    let mut dims: Option<(u32, u32, u8)> = None;
    let mut levels = 0usize;
    let mut count = 0usize;

    while let Some(frame_res) = next_frame() {
        let frame = frame_res?;
        check_cancel(cancel)?;
        count += 1;
        match dims {
            None => {
                match frame.channels {
                    1 | 3 | 4 => {}
                    ch => return Err(Error::UnsupportedChannels(ch)),
                }
                dims = Some((frame.width, frame.height, frame.channels));
                levels = requested_levels(frame.width, frame.height, params.min_size).max(1);
            }
            Some((w, h, ch)) => {
                if frame.width != w || frame.height != h || frame.channels != ch {
                    return Err(Error::DimensionMismatch { index: count - 1 });
                }
            }
        }
        let lap = laplacian_pyramid(&frame, levels, kernel);
        let scores = halo_scores(&lap, params, kernel);
        match (&mut fused, &mut best) {
            (None, None) => {
                fused = Some(lap);
                best = Some(scores);
            }
            (Some(fused_levels), Some(best_scores)) => {
                for level in 0..fused_levels.len().min(lap.len()) {
                    let ch = fused_levels[level].channels as usize;
                    let target = &mut fused_levels[level].data;
                    let best_plane = &mut best_scores[level];
                    let score = &scores[level];
                    let src = &lap[level].data;
                    for i in 0..best_plane.len() {
                        if score[i] > best_plane[i] {
                            best_plane[i] = score[i];
                            for c in 0..ch {
                                target[i * ch + c] = src[i * ch + c];
                            }
                        }
                    }
                }
            }
            _ => unreachable!(),
        }
        report(
            progress,
            count,
            expected_count.max(count),
            Phase::BuildingPyramids,
        );
    }
    if count == 0 {
        return Err(Error::EmptyInput);
    }
    let mut fused_levels = fused.expect("at least one frame");
    let n_levels = fused_levels.len() - 1;
    let mut img = fused_levels.pop().expect("base level");
    for level in (0..n_levels).rev() {
        check_cancel(cancel)?;
        let expanded = crop(
            &expand_layer(&img, kernel),
            fused_levels[level].width_usize(),
            fused_levels[level].height_usize(),
        );
        img = ImageF32 {
            width: expanded.width,
            height: expanded.height,
            channels: expanded.channels,
            data: expanded
                .data
                .iter()
                .zip(&fused_levels[level].data)
                .map(|(e, d)| e + d)
                .collect(),
        };
        report(
            progress,
            n_levels - level,
            n_levels.max(1),
            Phase::Collapsing,
        );
    }
    for v in &mut img.data {
        *v = v.abs().clamp(0.0, params.max_pixel_value);
    }
    Ok(img)
}


/// Streaming fusion over an iterator of owned frames.
pub fn pyramid_fusion_streaming_iter<I>(
    frames: I,
    expected_count: usize,
    params: &PyramidParams,
    cancel: Option<&AtomicBool>,
    progress: Option<&(dyn Fn(Progress))>,
) -> Result<ImageF32, Error>
where
    I: Iterator<Item = ImageF32>,
{
    let mut it = frames;
    streaming_core(
        move || it.next().map(Ok),
        expected_count,
        params,
        cancel,
        progress,
    )
}

/// Streaming fusion driven by a factory: `factory(index)` produces the
/// (already selected) frame for `indices[position]` on demand — used by
/// the borrowed-buffer pipeline so frames are converted/warped lazily
/// inside the fusion loop and never materialised all at once.
pub fn pyramid_fusion_streaming_factory<F>(
    indices: &[usize],
    mut factory: F,
    params: &PyramidParams,
    cancel: Option<&AtomicBool>,
    progress: Option<&(dyn Fn(Progress))>,
) -> Result<ImageF32, Error>
where
    F: FnMut(usize) -> Result<ImageF32, Error>,
{
    let mut pos = 0usize;
    streaming_core(
        move || {
            if pos >= indices.len() {
                None
            } else {
                let idx = indices[pos];
                pos += 1;
                Some(factory(idx))
            }
        },
        indices.len(),
        params,
        cancel,
        progress,
    )
}

/// Streaming fusion over a slice of frames (each frame is cloned into
/// the iterator — use [`pyramid_fusion_streaming_iter`] to avoid that).
pub fn pyramid_fusion_streaming(
    frames: &[ImageF32],
    params: &PyramidParams,
    cancel: Option<&AtomicBool>,
    progress: Option<&(dyn Fn(Progress))>,
) -> Result<ImageF32, Error> {
    pyramid_fusion_streaming_iter(
        frames.iter().cloned(),
        frames.len(),
        params,
        cancel,
        progress,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reflect101_edges() {
        assert_eq!(reflect101(-1, 5), 1);
        assert_eq!(reflect101(-2, 5), 2);
        assert_eq!(reflect101(5, 5), 3);
        assert_eq!(reflect101(6, 5), 2);
        assert_eq!(reflect101(3, 5), 3);
        assert_eq!(reflect101(7, 1), 0);
        assert_eq!(reflect101(-3, 2), 1);
    }

    #[test]
    fn requested_levels_values() {
        assert_eq!(requested_levels(64, 64, 32), 1);
        assert_eq!(requested_levels(63, 64, 32), 0);
        assert_eq!(requested_levels(1024, 768, 32), 4);
        assert_eq!(requested_levels(16, 16, 32), 0);
    }
}
