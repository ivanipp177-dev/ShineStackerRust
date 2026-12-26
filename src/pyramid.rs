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
    // Fast paths covering the near-range indices every blur tap produces
    // (same mapping as the general period fold below, just without the
    // modulo in the common case).
    if index >= 0 && index < size {
        return index as usize;
    }
    if index < 0 && index >= -(size - 1) {
        return (-index) as usize;
    }
    if index >= size && index <= 2 * size - 2 {
        return (2 * size - 2 - index) as usize;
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

fn blur_threads(h: usize) -> usize {
    if h < 128 {
        1
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(8)
            .min(h)
    }
}

/// Gaussian blur (generating kernel) followed by 2x downsampling.
/// Fused form: horizontal pass computes only even columns, vertical
/// pass only even rows - the kept values are bit-identical to blurring
/// the whole image and decimating (same tap order per output value).
pub(crate) fn reduce_layer(img: &ImageF32, kernel: [f32; 5]) -> ImageF32 {
    let (w, h, ch) = (
        img.width_usize(),
        img.height_usize(),
        img.channels as usize,
    );
    let (ow, oh) = ((w + 1) / 2, (h + 1) / 2);
    let r = (kernel.len() / 2) as i64;
    let threads = blur_threads(h);
    // Horizontal pass into tmp (only even columns are ever read).
    let mut tmp = vec![0.0f32; img.data.len()];
    let h_pass = |src: &[f32], dst_row: &mut [f32], y: usize| {
        for x in (0..w).step_by(2) {
            for c in 0..ch {
                let mut acc = 0.0f32;
                for (k, &kv) in kernel.iter().enumerate() {
                    let sx = reflect101(x as i64 + k as i64 - r, w as i64);
                    acc += kv * src[(y * w + sx) * ch + c];
                }
                dst_row[x * ch + c] = acc;
            }
        }
    };
    if threads <= 1 {
        for y in 0..h {
            let (head, _) = tmp.split_at_mut((y + 1) * w * ch);
            h_pass(&img.data, &mut head[y * w * ch..], y);
        }
    } else {
        let rows_per_chunk = (h + threads - 1) / threads;
        let chunks: Vec<&mut [f32]> = tmp.chunks_mut(w * ch * rows_per_chunk).collect();
        std::thread::scope(|scope| {
            for (ci, chunk) in chunks.into_iter().enumerate() {
                let src = &img.data;
                let h_pass = &h_pass;
                scope.spawn(move || {
                    let y_start = ci * rows_per_chunk;
                    for (ly, row) in chunk.chunks_mut(w * ch).enumerate() {
                        h_pass(src, row, y_start + ly);
                    }
                });
            }
        });
    }
    // Vertical pass: only even rows, only even columns of tmp.
    let mut data = vec![0.0f32; ow * oh * ch];
    let v_pass = |src: &[f32], dst_row: &mut [f32], oy: usize| {
        let y = 2 * oy;
        for x in 0..ow {
            for c in 0..ch {
                let mut acc = 0.0f32;
                for (k, &kv) in kernel.iter().enumerate() {
                    let sy = reflect101(y as i64 + k as i64 - r, h as i64);
                    acc += kv * src[(sy * w + 2 * x) * ch + c];
                }
                dst_row[x * ch + c] = acc;
            }
        }
    };
    let vthreads = blur_threads(oh);
    if vthreads <= 1 {
        for oy in 0..oh {
            let (head, _) = data.split_at_mut((oy + 1) * ow * ch);
            v_pass(&tmp, &mut head[oy * ow * ch..], oy);
        }
    } else {
        let rows_per_chunk = (oh + vthreads - 1) / vthreads;
        let chunks: Vec<&mut [f32]> = data.chunks_mut(ow * ch * rows_per_chunk).collect();
        std::thread::scope(|scope| {
            for (ci, chunk) in chunks.into_iter().enumerate() {
                let src = &tmp;
                let v_pass = &v_pass;
                scope.spawn(move || {
                    let oy_start = ci * rows_per_chunk;
                    for (ly, row) in chunk.chunks_mut(ow * ch).enumerate() {
                        v_pass(src, row, oy_start + ly);
                    }
                });
            }
        });
    }
    ImageF32 {
        width: ow as u32,
        height: oh as u32,
        channels: img.channels,
        data,
    }
}

/// 2x upsampling (zero insertion) followed by blur with factor 4.
/// Computed directly on the source grid: taps landing on inserted
/// zeros contribute exactly 0.0 and are skipped (same non-zero tap
/// order per output value as the upsampled blur, so results are
/// bit-identical); the factor 4 is applied per output element.
pub(crate) fn expand_layer(img: &ImageF32, kernel: [f32; 5]) -> ImageF32 {
    let (w, h, ch) = (
        img.width_usize(),
        img.height_usize(),
        img.channels as usize,
    );
    let (ow, oh) = (2 * w, 2 * h);
    let r = (kernel.len() / 2) as i64;
    // Horizontal pass over source rows into tmp (h rows x ow cols);
    // odd rows of the virtual upsampled image blur to exactly 0 and
    // are never materialised.
    let mut tmp = vec![0.0f32; h * ow * ch];
    let h_pass = |src: &[f32], dst_row: &mut [f32], y: usize| {
        for x in 0..ow {
            for c in 0..ch {
                let mut acc = 0.0f32;
                for (k, &kv) in kernel.iter().enumerate() {
                    let sx = reflect101(x as i64 + k as i64 - r, ow as i64);
                    if sx % 2 == 0 {
                        acc += kv * src[(y * w + sx / 2) * ch + c];
                    }
                }
                dst_row[x * ch + c] = acc;
            }
        }
    };
    let hthreads = blur_threads(h);
    if hthreads <= 1 {
        for y in 0..h {
            let (head, _) = tmp.split_at_mut((y + 1) * ow * ch);
            h_pass(&img.data, &mut head[y * ow * ch..], y);
        }
    } else {
        let rows_per_chunk = (h + hthreads - 1) / hthreads;
        let chunks: Vec<&mut [f32]> = tmp.chunks_mut(ow * ch * rows_per_chunk).collect();
        std::thread::scope(|scope| {
            for (ci, chunk) in chunks.into_iter().enumerate() {
                let src = &img.data;
                let h_pass = &h_pass;
                scope.spawn(move || {
                    let y_start = ci * rows_per_chunk;
                    for (ly, row) in chunk.chunks_mut(ow * ch).enumerate() {
                        h_pass(src, row, y_start + ly);
                    }
                });
            }
        });
    }
    // Vertical pass to the expanded size, factor 4 per element.
    let mut data = vec![0.0f32; ow * oh * ch];
    let v_pass = |src: &[f32], dst_row: &mut [f32], oy: usize| {
        for x in 0..ow {
            for c in 0..ch {
                let mut acc = 0.0f32;
                for (k, &kv) in kernel.iter().enumerate() {
                    let sy = reflect101(oy as i64 + k as i64 - r, oh as i64);
                    if sy % 2 == 0 {
                        acc += kv * src[((sy / 2) * ow + x) * ch + c];
                    }
                }
                dst_row[x * ch + c] = acc * 4.0;
            }
        }
    };
    let vthreads = blur_threads(oh);
    if vthreads <= 1 {
        for oy in 0..oh {
            let (head, _) = data.split_at_mut((oy + 1) * ow * ch);
            v_pass(&tmp, &mut head[oy * ow * ch..], oy);
        }
    } else {
        let rows_per_chunk = (oh + vthreads - 1) / vthreads;
        let chunks: Vec<&mut [f32]> = data.chunks_mut(ow * ch * rows_per_chunk).collect();
        std::thread::scope(|scope| {
            for (ci, chunk) in chunks.into_iter().enumerate() {
                let src = &tmp;
                let v_pass = &v_pass;
                scope.spawn(move || {
                    let oy_start = ci * rows_per_chunk;
                    for (ly, row) in chunk.chunks_mut(ow * ch).enumerate() {
                        v_pass(src, row, oy_start + ly);
                    }
                });
            }
        });
    }
    ImageF32 {
        width: ow as u32,
        height: oh as u32,
        channels: img.channels,
        data,
    }
}

pub(crate) fn crop(img: &ImageF32, width: usize, height: usize) -> ImageF32 {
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
pub(crate) fn gray_image(img: &ImageF32, order: ChannelOrder) -> Vec<f32> {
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

/// `base - expand(upper)` cropped to base dims, fused: expanded values
/// are computed only inside the base rectangle and subtracted on write
/// (bit-identical to expand + crop + subtract).
pub(crate) fn expand_subtract(upper: &ImageF32, base: &ImageF32, kernel: [f32; 5]) -> ImageF32 {
    let (w, h, ch) = (
        upper.width_usize(),
        upper.height_usize(),
        upper.channels as usize,
    );
    let (bw, bh) = (base.width_usize(), base.height_usize());
    let (ow, oh) = (2 * w, 2 * h);
    let r = (kernel.len() / 2) as i64;
    // Horizontal pass over upper rows into tmp (h rows x bw cols).
    let mut tmp = vec![0.0f32; h * bw * ch];
    let h_pass = |src: &[f32], dst_row: &mut [f32], y: usize| {
        for x in 0..bw {
            for c in 0..ch {
                let mut acc = 0.0f32;
                for (k, &kv) in kernel.iter().enumerate() {
                    let sx = reflect101(x as i64 + k as i64 - r, ow as i64);
                    if sx % 2 == 0 {
                        acc += kv * src[(y * w + sx / 2) * ch + c];
                    }
                }
                dst_row[x * ch + c] = acc;
            }
        }
    };
    let hthreads = blur_threads(h);
    if hthreads <= 1 {
        for y in 0..h {
            let (head, _) = tmp.split_at_mut((y + 1) * bw * ch);
            h_pass(&upper.data, &mut head[y * bw * ch..], y);
        }
    } else {
        let rows_per_chunk = (h + hthreads - 1) / hthreads;
        let chunks: Vec<&mut [f32]> = tmp.chunks_mut(bw * ch * rows_per_chunk).collect();
        std::thread::scope(|scope| {
            for (ci, chunk) in chunks.into_iter().enumerate() {
                let src = &upper.data;
                let h_pass = &h_pass;
                scope.spawn(move || {
                    let y_start = ci * rows_per_chunk;
                    for (ly, row) in chunk.chunks_mut(bw * ch).enumerate() {
                        h_pass(src, row, y_start + ly);
                    }
                });
            }
        });
    }
    // Vertical pass with subtraction on write.
    let mut data = vec![0.0f32; bw * bh * ch];
    let v_pass = |src: &[f32], dst_row: &mut [f32], base_row: &[f32], oy: usize| {
        for x in 0..bw {
            for c in 0..ch {
                let mut acc = 0.0f32;
                for (k, &kv) in kernel.iter().enumerate() {
                    let sy = reflect101(oy as i64 + k as i64 - r, oh as i64);
                    if sy % 2 == 0 {
                        acc += kv * src[((sy / 2) * bw + x) * ch + c];
                    }
                }
                dst_row[x * ch + c] = base_row[x * ch + c] - acc * 4.0;
            }
        }
    };
    let vthreads = blur_threads(bh);
    if vthreads <= 1 {
        for oy in 0..bh {
            let (head, _) = data.split_at_mut((oy + 1) * bw * ch);
            v_pass(
                &tmp,
                &mut head[oy * bw * ch..],
                &base.data[oy * bw * ch..(oy + 1) * bw * ch],
                oy,
            );
        }
    } else {
        let rows_per_chunk = (bh + vthreads - 1) / vthreads;
        let pairs: Vec<(&mut [f32], &[f32])> = data
            .chunks_mut(bw * ch * rows_per_chunk)
            .zip(base.data.chunks(bw * ch * rows_per_chunk))
            .collect();
        std::thread::scope(|scope| {
            for (ci, (dchunk, bchunk)) in pairs.into_iter().enumerate() {
                let src = &tmp;
                let v_pass = &v_pass;
                scope.spawn(move || {
                    let oy_start = ci * rows_per_chunk;
                    for (ly, (drow, brow)) in dchunk
                        .chunks_mut(bw * ch)
                        .zip(bchunk.chunks(bw * ch))
                        .enumerate()
                    {
                        v_pass(src, drow, brow, oy_start + ly);
                    }
                });
            }
        });
    }
    ImageF32 {
        width: base.width,
        height: base.height,
        channels: upper.channels,
        data,
    }
}

/// Gaussian pyramid, then Laplacian pyramid in coarse-to-fine order:
/// `lap[levels]` is the coarsest Gaussian, `lap[i]` the detail at level i.
/// Takes ownership of the level-0 image (streaming callers pass their
/// converted frame straight in instead of cloning it).
fn laplacian_pyramid(img: ImageF32, levels: usize, kernel: [f32; 5]) -> Vec<ImageF32> {
    let mut gauss: Vec<ImageF32> = vec![img];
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
        lap.push(expand_subtract(&gauss[i + 1], &gauss[i], kernel));
    }
    lap.push(gauss[last].clone());
    lap
}

pub(crate) fn premultiply_alpha(img: &ImageF32, max_pixel_value: f32) -> ImageF32 {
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

pub(crate) fn unpremultiply_alpha(img: &ImageF32, max_pixel_value: f32) -> ImageF32 {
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
        all_laplacians.push(laplacian_pyramid(src.clone(), levels, kernel));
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

/// Blur values only where `coverage == 0.0` (warp replicate-blur fill).
///
/// The horizontal pass is computed only for the column intervals that can
/// influence an uncovered pixel (per-row runs of uncovered pixels,
/// expanded by the kernel radius and merged over the vertical window);
/// the vertical pass only at uncovered pixels. Accumulation order per
/// output value matches [`gaussian_blur_generic`], so the returned
/// values at uncovered pixels are bit-identical to a full-frame blur.
pub(crate) fn gaussian_blur_uncovered(
    src: &[f32],
    width: usize,
    height: usize,
    channels: usize,
    kernel: &[f32],
    coverage: &[f32],
) -> Vec<f32> {
    let (w, h, ch) = (width, height, channels);
    let npix = w * h;
    let mut out = vec![0.0f32; src.len()];
    if src.len() != npix * ch || coverage.len() != npix || kernel.is_empty() || w == 0 || h == 0 {
        return out;
    }
    let r = (kernel.len() / 2) as i64;
    // Uncovered runs per row: inclusive [x0, x1] ranges.
    let mut runs: Vec<Vec<(u32, u32)>> = vec![Vec::new(); h];
    let mut any = false;
    for y in 0..h {
        let mut x = 0usize;
        while x < w {
            if coverage[y * w + x] == 0.0 {
                let x0 = x;
                while x < w && coverage[y * w + x] == 0.0 {
                    x += 1;
                }
                runs[y].push((x0 as u32, (x - 1) as u32));
                any = true;
            } else {
                x += 1;
            }
        }
    }
    if !any {
        return out;
    }
    let threads = if h < 128 {
        1
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(8)
            .min(h)
    };
    let row_len = w * ch;
    // Horizontal pass into tmp: only rows/intervals that can reach an
    // uncovered pixel through the vertical pass.
    let mut tmp = vec![0.0f32; src.len()];
    let h_row = |src: &[f32], tmp_row: &mut [f32], y: usize, runs: &[Vec<(u32, u32)>]| {
        let mut intervals: Vec<(i64, i64)> = Vec::new();
        for yy in (y as i64 - r)..=(y as i64 + r) {
            if yy < 0 || yy >= h as i64 {
                continue;
            }
            for &(x0, x1) in &runs[yy as usize] {
                intervals.push((
                    (x0 as i64 - r).max(0),
                    (x1 as i64 + r).min(w as i64 - 1),
                ));
            }
        }
        if intervals.is_empty() {
            return;
        }
        intervals.sort_unstable();
        let mut merged: Vec<(i64, i64)> = Vec::with_capacity(intervals.len());
        for iv in intervals {
            match merged.last_mut() {
                Some(last) if iv.0 <= last.1 + 1 => {
                    if iv.1 > last.1 {
                        last.1 = iv.1;
                    }
                }
                _ => merged.push(iv),
            }
        }
        for &(xa, xb) in &merged {
            for x in xa..=xb {
                for c in 0..ch {
                    let mut acc = 0.0f32;
                    for (k, &kv) in kernel.iter().enumerate() {
                        let sx = reflect101(x + k as i64 - r, w as i64);
                        acc += kv * src[(y * w + sx) * ch + c];
                    }
                    tmp_row[x as usize * ch + c] = acc;
                }
            }
        }
    };
    if threads <= 1 {
        for y in 0..h {
            let (head, tail) = tmp.split_at_mut((y + 1) * row_len);
            h_row(src, &mut head[y * row_len..], y, &runs);
            let _ = tail;
        }
    } else {
        let rows_per_chunk = (h + threads - 1) / threads;
        let chunks: Vec<&mut [f32]> = tmp.chunks_mut(row_len * rows_per_chunk).collect();
        std::thread::scope(|scope| {
            for (ci, chunk) in chunks.into_iter().enumerate() {
                let src = &src;
                let runs = &runs;
                scope.spawn(move || {
                    let y_start = ci * rows_per_chunk;
                    for (ly, row) in chunk.chunks_mut(row_len).enumerate() {
                        h_row(src, row, y_start + ly, runs);
                    }
                });
            }
        });
    }
    // Vertical pass only at uncovered pixels.
    let compute_pixel = |tmp: &[f32], px: usize| -> (usize, usize) {
        ((px % w), (px / w))
    };
    if threads <= 1 {
        for px in 0..npix {
            if coverage[px] != 0.0 {
                continue;
            }
            let (x, y) = compute_pixel(&tmp, px);
            for c in 0..ch {
                let mut acc = 0.0f32;
                for (k, &kv) in kernel.iter().enumerate() {
                    let sy = reflect101(y as i64 + k as i64 - r, h as i64);
                    acc += kv * tmp[(sy * w + x) * ch + c];
                }
                out[px * ch + c] = acc;
            }
        }
    } else {
        let per = (npix + threads - 1) / threads;
        let pairs: Vec<(&mut [f32], &[f32])> = out
            .chunks_mut(per * ch)
            .zip(coverage.chunks(per))
            .collect();
        std::thread::scope(|scope| {
            for (ci, (ochunk, covchunk)) in pairs.into_iter().enumerate() {
                let tmp = &tmp;
                scope.spawn(move || {
                    let start = ci * per;
                    for (off, &cov) in covchunk.iter().enumerate() {
                        if cov != 0.0 {
                            continue;
                        }
                        let px = start + off;
                        let (x, y) = (px % w, px / w);
                        for c in 0..ch {
                            let mut acc = 0.0f32;
                            for (k, &kv) in kernel.iter().enumerate() {
                                let sy = reflect101(y as i64 + k as i64 - r, h as i64);
                                acc += kv * tmp[(sy * w + x) * ch + c];
                            }
                            ochunk[off * ch + c] = acc;
                        }
                    }
                });
            }
        });
    }
    out
}

/// OpenCV-style Gaussian kernel for `GaussianBlur` with ksize (0,0):
/// radius = ceil(3*sigma), weights exp(-t^2/(2 sigma^2)), normalised.
pub(crate) fn gaussian_kernel_auto(sigma: f32) -> Vec<f32> {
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
    // Squared gray plane fused in one pass (same weights and summation
    // order as gray_image, then squared).
    let squared = {
        let fch = finest.channels as usize;
        let npix = finest.width_usize() * finest.height_usize();
        let mut sq = vec![0.0f32; npix];
        if fch == 1 {
            for i in 0..npix {
                let v = finest.data[i];
                sq[i] = v * v;
            }
        } else {
            let [w0, w1, w2] = params.channel_order.gray_weights();
            for i in 0..npix {
                let base = i * fch;
                let g =
                    w0 * finest.data[base] + w1 * finest.data[base + 1] + w2 * finest.data[base + 2];
                sq[i] = g * g;
            }
        }
        ImageF32 {
            width: finest.width,
            height: finest.height,
            channels: 1,
            data: sq,
        }
    };
    let energy0 = convolve(&squared, kernel).data;
    let mut scores: Vec<Vec<f32>> = Vec::with_capacity(lap.len());
    // Unblurred cumulative support; blur is applied per level on top of
    // the reduced support (not fed back), matching Sharp's Score().
    let mut support_raw = ImageF32 {
        width: finest.width,
        height: finest.height,
        channels: 1,
        data: energy0.iter().map(|&v| v.max(0.0).sqrt()).collect(),
    };
    scores.push(energy0);
    let blur_kernel = gaussian_kernel_auto(8.0);
    for level in 1..lap.len() {
        let reduced = crop(
            &reduce_layer(&support_raw, kernel),
            lap[level].width_usize(),
            lap[level].height_usize(),
        );
        // Loop levels are all > 0: score is the sigma=8 blur of the
        // reduced support; the unblurred reduction feeds the next level.
        let score = gaussian_blur_generic(&reduced, &blur_kernel).data;
        support_raw = reduced;
        scores.push(score);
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
        let lap = laplacian_pyramid(frame, levels, kernel);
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
    fn expand_subtract_matches_naive() {
        let mut state = 0xABCD_EF01u64;
        let mut next = move || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 40) & 0xff) as f32
        };
        let kernel = gen_kernel_1d(0.4);
        // Serial path: base 25x21, upper 13x11 (expand 26x22, crop to base).
        let base = ImageF32 {
            width: 25,
            height: 21,
            channels: 3,
            data: (0..25 * 21 * 3).map(|_| next()).collect(),
        };
        let upper = ImageF32 {
            width: 13,
            height: 11,
            channels: 3,
            data: (0..13 * 11 * 3).map(|_| next()).collect(),
        };
        let expanded = expand_layer(&upper, kernel);
        let mut reference = vec![0.0f32; 25 * 21 * 3];
        for y in 0..21 {
            for x in 0..25 {
                for c in 0..3 {
                    reference[(y * 25 + x) * 3 + c] =
                        base.data[(y * 25 + x) * 3 + c] - expanded.data[(y * 26 + x) * 3 + c];
                }
            }
        }
        assert_eq!(expand_subtract(&upper, &base, kernel).data, reference);
        // Parallel path: upper 17x140 -> expanded 34x280, base 33x279.
        let base2 = ImageF32 {
            width: 33,
            height: 279,
            channels: 3,
            data: (0..33 * 279 * 3).map(|_| next()).collect(),
        };
        let upper2 = ImageF32 {
            width: 17,
            height: 140,
            channels: 3,
            data: (0..17 * 140 * 3).map(|_| next()).collect(),
        };
        let expanded2 = expand_layer(&upper2, kernel);
        let mut reference2 = vec![0.0f32; 33 * 279 * 3];
        for y in 0..279 {
            for x in 0..33 {
                for c in 0..3 {
                    reference2[(y * 33 + x) * 3 + c] =
                        base2.data[(y * 33 + x) * 3 + c] - expanded2.data[(y * 34 + x) * 3 + c];
                }
            }
        }
        assert_eq!(expand_subtract(&upper2, &base2, kernel).data, reference2);
    }

    #[test]
    fn reduce_expand_match_naive() {
        // Deterministic pseudo-random odd-size 37x23x3 image.
        let (w, h, ch) = (37usize, 23usize, 3usize);
        let mut state = 0x2545_F491u64;
        let mut next = move || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 40) & 0xff) as f32
        };
        let data: Vec<f32> = (0..w * h * ch).map(|_| next()).collect();
        let img = ImageF32 {
            width: w as u32,
            height: h as u32,
            channels: ch as u8,
            data: data.clone(),
        };
        let kernel = gen_kernel_1d(0.4);
        // reduce == decimate(convolve(img)), bit-exact.
        let blurred = convolve(&img, kernel);
        let (ow, oh) = ((w + 1) / 2, (h + 1) / 2);
        let mut reference = vec![0.0f32; ow * oh * ch];
        for y in 0..oh {
            for x in 0..ow {
                for c in 0..ch {
                    reference[(y * ow + x) * ch + c] = blurred.data[(2 * y * w + 2 * x) * ch + c];
                }
            }
        }
        let reduced = reduce_layer(&img, kernel);
        assert_eq!(reduced.data, reference);
        assert_eq!((reduced.width_usize(), reduced.height_usize()), (ow, oh));
        // expand == 4 * convolve(zero-upsampled(img)), bit-exact.
        let small = ImageF32 {
            width: 13,
            height: 11,
            channels: 3,
            data: (0..13 * 11 * 3).map(|_| next()).collect(),
        };
        let (sw2, sh2) = (26usize, 22usize);
        let mut up = vec![0.0f32; sw2 * sh2 * 3];
        for y in 0..11 {
            for x in 0..13 {
                for c in 0..3 {
                    up[(2 * y * sw2 + 2 * x) * 3 + c] = small.data[(y * 13 + x) * 3 + c];
                }
            }
        }
        let up_img = ImageF32 {
            width: sw2 as u32,
            height: sh2 as u32,
            channels: 3,
            data: up,
        };
        let mut reference2 = convolve(&up_img, kernel).data;
        for v in &mut reference2 {
            *v *= 4.0;
        }
        let expanded = expand_layer(&small, kernel);
        assert_eq!(expanded.data, reference2);
        assert_eq!((expanded.width_usize(), expanded.height_usize()), (sw2, sh2));
        // Parallel paths (h >= 128).
        let (tw, th) = (31usize, 150usize);
        let tall = ImageF32 {
            width: tw as u32,
            height: th as u32,
            channels: 3,
            data: (0..tw * th * 3).map(|_| next()).collect(),
        };
        let blurred_t = convolve(&tall, kernel);
        let (trow, troh) = ((tw + 1) / 2, (th + 1) / 2);
        let mut reference3 = vec![0.0f32; trow * troh * 3];
        for y in 0..troh {
            for x in 0..trow {
                for c in 0..3 {
                    reference3[(y * trow + x) * 3 + c] =
                        blurred_t.data[(2 * y * tw + 2 * x) * 3 + c];
                }
            }
        }
        assert_eq!(reduce_layer(&tall, kernel).data, reference3);
        let small_t = ImageF32 {
            width: 17,
            height: 140,
            channels: 3,
            data: (0..17 * 140 * 3).map(|_| next()).collect(),
        };
        let mut up2 = vec![0.0f32; 34 * 280 * 3];
        for y in 0..140 {
            for x in 0..17 {
                for c in 0..3 {
                    up2[(2 * y * 34 + 2 * x) * 3 + c] = small_t.data[(y * 17 + x) * 3 + c];
                }
            }
        }
        let mut reference4 = convolve(
            &ImageF32 {
                width: 34,
                height: 280,
                channels: 3,
                data: up2,
            },
            kernel,
        )
        .data;
        for v in &mut reference4 {
            *v *= 4.0;
        }
        assert_eq!(expand_layer(&small_t, kernel).data, reference4);
    }

    #[test]
    fn uncovered_blur_matches_full_blur() {
        // Deterministic pseudo-random 41x31x3 image.
        let (w, h, ch) = (41usize, 31usize, 3usize);
        let mut state = 0x1234_5678u64;
        let mut next = move || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 40) & 0xff) as f32
        };
        let data: Vec<f32> = (0..w * h * ch).map(|_| next()).collect();
        let img = ImageF32 {
            width: w as u32,
            height: h as u32,
            channels: ch as u8,
            data: data.clone(),
        };
        let kernel = [0.02f32, 0.06, 0.12, 0.2, 0.2, 0.2, 0.12, 0.06, 0.02];
        let mut coverage = vec![1.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                if x < 5 || x >= w - 3 || y >= h - 4 || y < 2 || (x + y) % 7 == 0 {
                    coverage[y * w + x] = 0.0;
                }
            }
        }
        let full = gaussian_blur_generic(&img, &kernel);
        let masked = gaussian_blur_uncovered(&data, w, h, ch, &kernel, &coverage);
        for i in 0..w * h {
            if coverage[i] == 0.0 {
                for c in 0..ch {
                    assert_eq!(masked[i * ch + c], full.data[i * ch + c], "pixel {i} ch {c}");
                }
            }
        }
        // No uncovered pixels -> no work, all-zero output.
        let none = gaussian_blur_uncovered(&data, w, h, ch, &kernel, &vec![1.0f32; w * h]);
        assert!(none.iter().all(|&v| v == 0.0));
        // All uncovered -> identical to full blur everywhere.
        let all = gaussian_blur_uncovered(&data, w, h, ch, &kernel, &vec![0.0f32; w * h]);
        assert_eq!(all, full.data);
        // Parallel path (h >= 128): narrow tall image.
        let (w2, h2) = (20usize, 140usize);
        let data2: Vec<f32> = (0..w2 * h2 * ch).map(|_| next()).collect();
        let img2 = ImageF32 {
            width: w2 as u32,
            height: h2 as u32,
            channels: ch as u8,
            data: data2.clone(),
        };
        let mut cov2 = vec![1.0f32; w2 * h2];
        for y in 0..h2 {
            for x in 0..w2 {
                if x < 3 || y % 9 == 0 {
                    cov2[y * w2 + x] = 0.0;
                }
            }
        }
        let full2 = gaussian_blur_generic(&img2, &kernel);
        let masked2 = gaussian_blur_uncovered(&data2, w2, h2, ch, &kernel, &cov2);
        for i in 0..w2 * h2 {
            if cov2[i] == 0.0 {
                for c in 0..ch {
                    assert_eq!(
                        masked2[i * ch + c],
                        full2.data[i * ch + c],
                        "parallel pixel {i} ch {c}"
                    );
                }
            }
        }
    }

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
