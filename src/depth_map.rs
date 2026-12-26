//! Depth-map focus stacking.
//!
//! Provenance: Rust rewrite of the depth-map algorithm in upstream
//! Shine Stacker `src/shinestacker/algorithms/depth_map.py` at release
//! `v1.18.2` (commit `28863f7f7a4c2b645d13c6aff29bd1fce1510779`),
//! distributed under LGPL-3.0. See `PROVENANCE.md` / `LICENSE`.
//!
//! Algorithm (upstream defaults): per-frame grayscale focus energy
//! (`laplacian` of a Gaussian-blurred gray plane, absolute value), an
//! optional bilateral smoothing of the energy map, per-pixel weights
//! across frames (`max` map: hard argmax split evenly on ties, or a
//! temperature softmax; `average` map: energy share), then a weighted
//! Laplacian-pyramid blend with OpenCV `pyrDown`/`pyrUp` kernels
//! (`[1,4,6,4,1]/16`), normalised by the accumulated weight pyramid.
//!
//! Deviations from upstream, by design: frames are consumed through a
//! factory and energy/weight statistics are recomputed per pass
//! (upstream may keep all energy maps in RAM or spill them to disk), so
//! resident memory stays O(few planes + fused pyramid) for any stack
//! length. OpenCV-specific kernels reproduced here were verified
//! against OpenCV 4.11 impulse responses (GaussianBlur ksize 3/5/7
//! fixed kernels, Laplacian ksize 1/3/5, Sobel, pyrDown/pyrUp);
//! bilateral filtering follows OpenCV's model (reflect101 border,
//! radius `d/2`, min 1) but is not bit-identical to OpenCV's
//! fixed-point paths. Samples stay in the caller's numeric range
//! (upstream normalises to 0..1 internally and rescales at the end;
//! the blend is scale-equivariant, energies/weights are unchanged
//! except where absolute thresholds apply — see `DepthMapParams`).

use std::sync::atomic::{AtomicBool, Ordering};

use crate::error::Error;
use crate::image::ImageF32;
use crate::pyramid::{
    crop, expand_layer, expand_subtract, gaussian_blur_generic, gaussian_kernel_auto,
    gray_image, premultiply_alpha, reduce_layer, reflect101, unpremultiply_alpha,
    ChannelOrder, Phase, Progress,
};

/// OpenCV pyrDown/pyrUp separable kernel (`[1,4,6,4,1]/16`).
const PYR_KERNEL: [f32; 5] = [0.0625, 0.25, 0.375, 0.25, 0.0625];

/// Per-pixel focus energy measure (upstream `energy` options).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DepthEnergy {
    /// `|Laplacian(GaussianBlur(gray, blur_size), kernel_size)|` (default).
    Laplacian,
    /// `|Sobelx| + |Sobely|` with ksize 3.
    Sobel,
    /// Nayar & Nakagawa modified Laplacian: `|2I - I(x-1) - I(x+1)| + same in y`.
    ModifiedLaplacian,
    /// Local 5x5 variance `E[x^2] - E[x]^2` (clamped at 0).
    Variance,
    /// `gx^2 + gy^2` (Sobel ksize 3), zeroed at or below the threshold 5.
    Tenengrad,
}

/// How per-frame energies become per-pixel blend weights (upstream `map_type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DepthMapKind {
    /// Energy share: `w_i = E_i / sum(E)`; zero total energy splits evenly.
    Average,
    /// Argmax split evenly on ties; with `temperature >= 1e-4` a softmax
    /// `exp((E_i - max E)/T) / sum` instead (upstream default is the hard form).
    Max,
}

/// Parameters of the depth-map fusion, mirroring upstream `depth_map_params`.
#[derive(Debug, Clone)]
pub struct DepthMapParams {
    pub energy: DepthEnergy,
    pub map_type: DepthMapKind,
    /// Laplacian aperture (1, 3 or 5); only used by `DepthEnergy::Laplacian`
    /// but validated for all energies, like upstream.
    pub kernel_size: u32,
    /// Gaussian blur size before the Laplacian (positive odd); unused by
    /// other energies but validated like upstream.
    pub blur_size: u32,
    /// Optional weight sharpening exponent: weights are raised to this
    /// power and renormalised (upstream skips both steps at 1.0).
    pub weight_power: f32,
    /// Number of pyramid levels for the weighted blend (default 5).
    pub pyramid_levels: u32,
    /// Bilateral diameter for energy smoothing; 0 disables (default 1,
    /// which is nearly an identity filter on energy scales).
    pub energy_smooth_size: u32,
    pub energy_sigma_color: f32,
    pub energy_sigma_space: f32,
    /// Optional extra Gaussian blur of the energy map (sigma in pixels);
    /// 0 disables. Upstream default 0.
    pub energy_gauss_sigma: f32,
    /// Gaussian ksize smoothing the weight maps before pyramiding;
    /// 0 disables, 1 is identity (upstream default). Even values are
    /// rounded up to odd, like upstream.
    pub pyramid_smooth_size: u32,
    /// Softmax temperature for `DepthMapKind::Max`; below 1e-4 the hard
    /// argmax form is used regardless of this value.
    pub temperature: f32,
    /// Order of the first three channels (grayscale energy).
    pub channel_order: ChannelOrder,
    /// Maximum sample value (255 for 8-bit, 65535 for 16-bit).
    pub max_pixel_value: f32,
}

impl Default for DepthMapParams {
    fn default() -> Self {
        Self {
            energy: DepthEnergy::Laplacian,
            map_type: DepthMapKind::Max,
            kernel_size: 5,
            blur_size: 5,
            weight_power: 1.0,
            pyramid_levels: 5,
            energy_smooth_size: 1,
            energy_sigma_color: 0.8,
            energy_sigma_space: 2.0,
            energy_gauss_sigma: 0.0,
            pyramid_smooth_size: 1,
            temperature: 0.0,
            channel_order: ChannelOrder::Bgr,
            max_pixel_value: 65535.0,
        }
    }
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

fn validate(params: &DepthMapParams) -> Result<(), Error> {
    if params.kernel_size == 0 || params.kernel_size % 2 == 0 {
        return Err(Error::InvalidParameter(
            "depth_map kernel_size must be positive and odd",
        ));
    }
    if params.blur_size == 0 || params.blur_size % 2 == 0 {
        return Err(Error::InvalidParameter(
            "depth_map blur_size must be positive and odd",
        ));
    }
    if params.energy == DepthEnergy::Laplacian && !matches!(params.kernel_size, 1 | 3 | 5) {
        return Err(Error::InvalidParameter(
            "depth_map laplacian kernel_size must be 1, 3 or 5",
        ));
    }
    if params.pyramid_levels == 0 || params.pyramid_levels > 32 {
        return Err(Error::InvalidParameter(
            "depth_map pyramid_levels must be 1..=32",
        ));
    }
    if !params.weight_power.is_finite() || params.weight_power <= 0.0 {
        return Err(Error::InvalidParameter("depth_map weight_power must be > 0"));
    }
    if !params.temperature.is_finite() || params.temperature < 0.0 {
        return Err(Error::InvalidParameter(
            "depth_map temperature must be >= 0",
        ));
    }
    if !params.energy_sigma_color.is_finite()
        || params.energy_sigma_color < 0.0
        || !params.energy_sigma_space.is_finite()
        || params.energy_sigma_space < 0.0
        || !params.energy_gauss_sigma.is_finite()
        || params.energy_gauss_sigma < 0.0
    {
        return Err(Error::InvalidParameter(
            "depth_map sigmas must be finite and >= 0",
        ));
    }
    if !params.max_pixel_value.is_finite() || params.max_pixel_value <= 0.0 {
        return Err(Error::InvalidParameter(
            "depth_map max_pixel_value must be > 0",
        ));
    }
    Ok(())
}

fn plane_threads(h: usize) -> usize {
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

/// Compute one output plane row-band by row-band (rows are independent).
fn plane_rows<F>(width: usize, height: usize, f: &F) -> Vec<f32>
where
    F: Fn(usize, &mut [f32]) + Sync,
{
    let mut out = vec![0.0f32; width * height];
    let threads = plane_threads(height);
    if threads <= 1 {
        for y in 0..height {
            let (head, _) = out.split_at_mut((y + 1) * width);
            f(y, &mut head[y * width..]);
        }
    } else {
        let rows_per_chunk = (height + threads - 1) / threads;
        let chunks: Vec<&mut [f32]> = out.chunks_mut(width * rows_per_chunk).collect();
        std::thread::scope(|scope| {
            for (ci, chunk) in chunks.into_iter().enumerate() {
                let f = f;
                scope.spawn(move || {
                    let y_start = ci * rows_per_chunk;
                    for (ly, row) in chunk.chunks_mut(width).enumerate() {
                        f(y_start + ly, row);
                    }
                });
            }
        });
    }
    out
}

/// OpenCV `GaussianBlur` 1-D kernel for an odd ksize with sigma=0.
/// ksize 3/5/7 are OpenCV's exact fixed kernels (verified by impulse
/// response); larger sizes use the sigma-from-ksize formula
/// `0.3*((ksize-1)*0.5 - 1) + 0.8` with exp sampling.
fn gaussian_kernel_ksize(ksize: u32) -> Vec<f32> {
    match ksize {
        0 | 1 => vec![1.0],
        3 => vec![0.25, 0.5, 0.25],
        5 => vec![0.0625, 0.25, 0.375, 0.25, 0.0625],
        7 => vec![
            0.03125, 0.109375, 0.21875, 0.28125, 0.21875, 0.109375, 0.03125,
        ],
        _ => {
            let sigma = 0.3 * ((ksize as f32 - 1.0) * 0.5 - 1.0) + 0.8;
            let r = (ksize / 2) as i32;
            let mut kernel: Vec<f32> = (-r..=r)
                .map(|i| {
                    let t = i as f32;
                    (-(t * t) / (2.0 * sigma * sigma)).exp()
                })
                .collect();
            let sum: f32 = kernel.iter().sum();
            for v in &mut kernel {
                *v /= sum;
            }
            kernel
        }
    }
}

/// Separable Gaussian/box blur of a single plane (reflect101).
fn blur_plane(values: &[f32], width: u32, height: u32, kernel: &[f32]) -> Vec<f32> {
    if kernel.len() <= 1 {
        return values.to_vec();
    }
    let img = ImageF32 {
        width,
        height,
        channels: 1,
        data: values.to_vec(),
    };
    gaussian_blur_generic(&img, kernel).data
}

/// OpenCV Laplacian kernels (correlation form, flat row-major), verified
/// against OpenCV 4.11 impulse responses.
fn laplacian_kernel(ksize: u32) -> &'static [f32] {
    match ksize {
        1 => &[0.0, 1.0, 0.0, 1.0, -4.0, 1.0, 0.0, 1.0, 0.0],
        3 => &[0.0, 2.0, 0.0, 2.0, -8.0, 2.0, 0.0, 2.0, 0.0],
        _ => &[
            2.0, 4.0, 4.0, 4.0, 2.0, //
            4.0, 0.0, -8.0, 0.0, 4.0, //
            4.0, -8.0, -24.0, -8.0, 4.0, //
            4.0, 0.0, -8.0, 0.0, 4.0, //
            2.0, 4.0, 4.0, 4.0, 2.0,
        ],
    }
}

fn conv2d_plane(gray: &[f32], width: usize, height: usize, kernel: &[f32], k: usize) -> Vec<f32> {
    let r = (k / 2) as i64;
    plane_rows(width, height, &|y, out_row| {
        for x in 0..width {
            let mut acc = 0.0f32;
            for ky in 0..k {
                let sy = reflect101(y as i64 + ky as i64 - r, height as i64);
                let row = &gray[sy * width..(sy + 1) * width];
                for kx in 0..k {
                    let kv = kernel[ky * k + kx];
                    if kv != 0.0 {
                        let sx = reflect101(x as i64 + kx as i64 - r, width as i64);
                        acc += kv * row[sx];
                    }
                }
            }
            out_row[x] = acc;
        }
    })
}

/// Sobel gradients (ksize 3, correlation form) of a gray plane.
fn sobel_gradients(gray: &[f32], width: usize, height: usize) -> (Vec<f32>, Vec<f32>) {
    let gx = plane_rows(width, height, &|y, out_row| {
        let yu = reflect101(y as i64 - 1, height as i64);
        let yd = reflect101(y as i64 + 1, height as i64);
        for x in 0..width {
            let xl = reflect101(x as i64 - 1, width as i64);
            let xr = reflect101(x as i64 + 1, width as i64);
            let tl = gray[yu * width + xl];
            let tr = gray[yu * width + xr];
            let ml = gray[y * width + xl];
            let mr = gray[y * width + xr];
            let bl = gray[yd * width + xl];
            let br = gray[yd * width + xr];
            out_row[x] = -tl + tr - 2.0 * ml + 2.0 * mr - bl + br;
        }
    });
    let gy = plane_rows(width, height, &|y, out_row| {
        let yu = reflect101(y as i64 - 1, height as i64);
        let yd = reflect101(y as i64 + 1, height as i64);
        for x in 0..width {
            let xl = reflect101(x as i64 - 1, width as i64);
            let xr = reflect101(x as i64 + 1, width as i64);
            let tl = gray[yu * width + xl];
            let tm = gray[yu * width + x];
            let tr = gray[yu * width + xr];
            let bl = gray[yd * width + xl];
            let bm = gray[yd * width + x];
            let br = gray[yd * width + xr];
            out_row[x] = -tl - 2.0 * tm - tr + bl + 2.0 * bm + br;
        }
    });
    (gx, gy)
}

/// Modified Laplacian energy (`|2I - I(x-1) - I(x+1)| + same in y`).
fn modified_laplacian_energy(gray: &[f32], width: usize, height: usize) -> Vec<f32> {
    plane_rows(width, height, &|y, out_row| {
        let yu = reflect101(y as i64 - 1, height as i64);
        let yd = reflect101(y as i64 + 1, height as i64);
        for x in 0..width {
            let xl = reflect101(x as i64 - 1, width as i64);
            let xr = reflect101(x as i64 + 1, width as i64);
            let c = gray[y * width + x];
            let d2x = gray[y * width + xl] - 2.0 * c + gray[y * width + xr];
            let d2y = gray[yu * width + x] - 2.0 * c + gray[yd * width + x];
            out_row[x] = d2x.abs() + d2y.abs();
        }
    })
}

/// Bilateral smoothing of an energy plane (OpenCV model: reflect101,
/// radius `d/2` with minimum 1). Not bit-identical to OpenCV.
fn bilateral_plane(
    values: &[f32],
    width: usize,
    height: usize,
    d: u32,
    sigma_color: f32,
    sigma_space: f32,
) -> Vec<f32> {
    if d == 0 {
        return values.to_vec();
    }
    let radius = ((d / 2).max(1)) as i64;
    // Spatial weights depend only on the offset — compute them once
    // (same values the per-pixel form would produce).
    let mut taps: Vec<(i64, i64, f32)> = Vec::new();
    for dy in -radius..=radius {
        for dx in -radius..=radius {
            let space_w = if sigma_space > 0.0 {
                let dist2 = (dx * dx + dy * dy) as f32;
                (-dist2 / (2.0 * sigma_space * sigma_space)).exp()
            } else {
                1.0
            };
            taps.push((dx, dy, space_w));
        }
    }
    plane_rows(width, height, &|y, out_row| {
        for x in 0..width {
            let c = values[y * width + x];
            let mut wsum = 0.0f32;
            let mut acc = 0.0f32;
            for &(dx, dy, space_w) in &taps {
                let sy = reflect101(y as i64 + dy, height as i64);
                let sx = reflect101(x as i64 + dx, width as i64);
                let v = values[sy * width + sx];
                let color_w = if sigma_color > 0.0 {
                    let diff = v - c;
                    (-(diff * diff) / (2.0 * sigma_color * sigma_color)).exp()
                } else if v == c {
                    1.0
                } else {
                    0.0
                };
                let w = color_w * space_w;
                acc += w * v;
                wsum += w;
            }
            out_row[x] = if wsum > 0.0 { acc / wsum } else { c };
        }
    })
}

/// Focus energy map of one frame (grayscale from the first 3 channels).
fn energy_map(frame: &ImageF32, params: &DepthMapParams) -> Vec<f32> {
    let (w, h) = (frame.width_usize(), frame.height_usize());
    let gray = gray_image(frame, params.channel_order);
    let mut energy = match params.energy {
        DepthEnergy::Laplacian => {
            let blurred = blur_plane(&gray, frame.width, frame.height,
                                     &gaussian_kernel_ksize(params.blur_size));
            let k = params.kernel_size as usize;
            let lap = conv2d_plane(&blurred, w, h, laplacian_kernel(params.kernel_size), k);
            lap.iter().map(|v| v.abs()).collect()
        }
        DepthEnergy::Sobel => {
            let (gx, gy) = sobel_gradients(&gray, w, h);
            gx.iter().zip(&gy).map(|(a, b)| a.abs() + b.abs()).collect()
        }
        DepthEnergy::ModifiedLaplacian => modified_laplacian_energy(&gray, w, h),
        DepthEnergy::Variance => {
            let uniform = [0.2f32; 5];
            let mean = blur_plane(&gray, frame.width, frame.height, &uniform);
            let squares: Vec<f32> = gray.iter().map(|&v| v * v).collect();
            let mean_sq = blur_plane(&squares, frame.width, frame.height, &uniform);
            mean.iter()
                .zip(&mean_sq)
                .map(|(m, ms)| (ms - m * m).max(0.0))
                .collect()
        }
        DepthEnergy::Tenengrad => {
            let (gx, gy) = sobel_gradients(&gray, w, h);
            gx.iter()
                .zip(&gy)
                .map(|(a, b)| {
                    let v = a * a + b * b;
                    if v > 5.0 { v } else { 0.0 }
                })
                .collect()
        }
    };
    if params.energy_gauss_sigma > 0.0 {
        let kernel = gaussian_kernel_auto(params.energy_gauss_sigma);
        energy = blur_plane(&energy, frame.width, frame.height, &kernel);
    }
    if params.energy_smooth_size > 0 {
        energy = bilateral_plane(
            &energy,
            w,
            h,
            params.energy_smooth_size,
            params.energy_sigma_color,
            params.energy_sigma_space,
        );
    }
    energy
}

/// Per-pixel cross-frame statistics gathered before the blend pass.
struct WeightStats {
    sum_e: Vec<f32>,
    max_e: Vec<f32>,
    count_max: Vec<f32>,
    sum_rel: Vec<f32>,
    sum_pow: Vec<f32>,
}

impl WeightStats {
    fn weight(&self, e: f32, pixel: usize, params: &DepthMapParams, n_frames: usize) -> f32 {
        match params.map_type {
            DepthMapKind::Average => {
                let sum = self.sum_e[pixel];
                if sum != 0.0 {
                    e / sum
                } else {
                    1.0 / n_frames as f32
                }
            }
            DepthMapKind::Max => {
                if params.temperature < 1e-4 {
                    if e == self.max_e[pixel] {
                        1.0 / self.count_max[pixel].max(1.0)
                    } else {
                        0.0
                    }
                } else {
                    let rel = ((e - self.max_e[pixel]) / params.temperature).exp();
                    let sum = self.sum_rel[pixel];
                    rel / if sum == 0.0 { 1.0 } else { sum }
                }
            }
        }
    }
}

fn validate_frame(frame: &ImageF32, dims: &Option<(u32, u32, u8)>, index: usize) -> Result<(), Error> {
    match *dims {
        None => match frame.channels {
            1 | 3 | 4 => Ok(()),
            ch => Err(Error::UnsupportedChannels(ch)),
        },
        Some((w, h, ch)) => {
            if frame.width != w || frame.height != h || frame.channels != ch {
                Err(Error::DimensionMismatch { index })
            } else {
                Ok(())
            }
        }
    }
}

fn depth_map_core<F>(
    mut factory: F,
    count: usize,
    params: &DepthMapParams,
    cancel: Option<&AtomicBool>,
    progress: Option<&(dyn Fn(Progress))>,
) -> Result<ImageF32, Error>
where
    F: FnMut(usize) -> Result<ImageF32, Error>,
{
    validate(params)?;
    if count == 0 {
        return Err(Error::EmptyInput);
    }
    let soft_max = params.map_type == DepthMapKind::Max && params.temperature >= 1e-4;
    let powered = params.weight_power != 1.0;

    // --- Statistics passes (energies recomputed, never stored). ---
    let mut dims: Option<(u32, u32, u8)> = None;
    let mut stats: Option<WeightStats> = None;
    for i in 0..count {
        check_cancel(cancel)?;
        let frame = factory(i)?;
        validate_frame(&frame, &dims, i)?;
        if dims.is_none() {
            dims = Some((frame.width, frame.height, frame.channels));
            let npix = frame.width_usize() * frame.height_usize();
            stats = Some(WeightStats {
                sum_e: vec![0.0; npix],
                max_e: vec![f32::NEG_INFINITY; npix],
                count_max: vec![0.0; npix],
                sum_rel: vec![0.0; npix],
                sum_pow: vec![0.0; npix],
            });
        }
        let e = energy_map(&frame, params);
        let st = stats.as_mut().expect("stats initialised");
        match params.map_type {
            DepthMapKind::Average => {
                for (p, &v) in e.iter().enumerate() {
                    st.sum_e[p] += v;
                }
            }
            DepthMapKind::Max if soft_max => {
                for (p, &v) in e.iter().enumerate() {
                    if v > st.max_e[p] {
                        st.max_e[p] = v;
                    }
                }
            }
            DepthMapKind::Max => {
                for (p, &v) in e.iter().enumerate() {
                    if v > st.max_e[p] {
                        st.max_e[p] = v;
                        st.count_max[p] = 1.0;
                    } else if v == st.max_e[p] {
                        st.count_max[p] += 1.0;
                    }
                }
            }
        }
        report(progress, i + 1, count, Phase::BuildingPyramids);
    }
    let (width, height, channels) = dims.expect("count > 0");
    let npix = width as usize * height as usize;
    let mut stats = stats.expect("stats built");

    if soft_max {
        for i in 0..count {
            check_cancel(cancel)?;
            let frame = factory(i)?;
            let e = energy_map(&frame, params);
            for (p, &v) in e.iter().enumerate() {
                stats.sum_rel[p] += ((v - stats.max_e[p]) / params.temperature).exp();
            }
            report(progress, i + 1, count, Phase::BuildingPyramids);
        }
    }
    if powered {
        for i in 0..count {
            check_cancel(cancel)?;
            let frame = factory(i)?;
            let e = energy_map(&frame, params);
            for (p, &v) in e.iter().enumerate() {
                stats.sum_pow[p] += stats.weight(v, p, params, count).powf(params.weight_power);
            }
            report(progress, i + 1, count, Phase::BuildingPyramids);
        }
    }

    // --- Weighted pyramid blend. Levels are stored coarse-to-fine. ---
    let levels = params.pyramid_levels as usize;
    let mut shapes_f2c: Vec<(usize, usize)> = vec![(width as usize, height as usize)];
    for _ in 1..levels {
        let (pw, ph) = *shapes_f2c.last().expect("shape");
        shapes_f2c.push(((pw + 1) / 2, (ph + 1) / 2));
    }
    let ch = channels as usize;
    let mut blended: Vec<ImageF32> = shapes_f2c
        .iter()
        .rev()
        .map(|&(w, h)| ImageF32 {
            width: w as u32,
            height: h as u32,
            channels,
            data: vec![0.0; w * h * ch],
        })
        .collect();
    let mut weight_accum: Vec<Vec<f32>> = shapes_f2c
        .iter()
        .rev()
        .map(|&(w, h)| vec![0.0; w * h])
        .collect();

    let weight_smooth_ksize = if params.pyramid_smooth_size == 0 {
        0
    } else if params.pyramid_smooth_size % 2 == 0 {
        params.pyramid_smooth_size + 1
    } else {
        params.pyramid_smooth_size
    };

    for i in 0..count {
        check_cancel(cancel)?;
        let frame = factory(i)?;
        validate_frame(&frame, &Some((width, height, channels)), i)?;
        let e = energy_map(&frame, params);
        let mut weight: Vec<f32> = e
            .iter()
            .enumerate()
            .map(|(p, &v)| {
                let mut w = stats.weight(v, p, params, count);
                if powered {
                    w = w.powf(params.weight_power);
                    let sum = stats.sum_pow[p];
                    if sum != 0.0 {
                        w /= sum;
                    }
                }
                w
            })
            .collect();
        if weight_smooth_ksize > 1 {
            weight = blur_plane(
                &weight,
                width,
                height,
                &gaussian_kernel_ksize(weight_smooth_ksize),
            );
        }

        let work = if channels == 4 {
            premultiply_alpha(&frame, params.max_pixel_value)
        } else {
            frame
        };
        // Gaussian pyramids of the image and of the weight plane.
        let mut gauss: Vec<ImageF32> = vec![work];
        for _ in 1..levels {
            let next = reduce_layer(gauss.last().expect("gauss non-empty"), PYR_KERNEL);
            gauss.push(next);
        }
        let mut gp_weight: Vec<ImageF32> = vec![ImageF32 {
            width,
            height,
            channels: 1,
            data: weight,
        }];
        for _ in 1..levels {
            let next = reduce_layer(gp_weight.last().expect("gp_weight non-empty"), PYR_KERNEL);
            gp_weight.push(next);
        }
        // Laplacian pyramid, coarse-to-fine (index 0 = coarsest).
        let mut lap: Vec<ImageF32> = Vec::with_capacity(levels);
        lap.push(gauss[levels - 1].clone());
        for lvl in (0..levels - 1).rev() {
            lap.push(expand_subtract(&gauss[lvl + 1], &gauss[lvl], PYR_KERNEL));
        }
        for level in 0..levels {
            let wp = &gp_weight[levels - 1 - level].data;
            let lapl = &lap[level].data;
            let acc = &mut weight_accum[level];
            let target = &mut blended[level].data;
            for p in 0..wp.len() {
                let wv = wp[p];
                if wv != 0.0 {
                    acc[p] += wv;
                    let base = p * ch;
                    for c in 0..ch {
                        target[base + c] += lapl[base + c] * wv;
                    }
                }
            }
        }
        report(progress, i + 1, count, Phase::BuildingPyramids);
    }

    // Normalise by the accumulated weight pyramid (upstream: > 1e-8).
    for level in 0..levels {
        let acc = &weight_accum[level];
        let data = &mut blended[level].data;
        for p in 0..acc.len() {
            let s = acc[p];
            if s > 1e-8 {
                let base = p * ch;
                for c in 0..ch {
                    data[base + c] /= s;
                }
            }
        }
    }

    // Collapse coarse-to-fine onto the finest level shape.
    let mut img = blended[0].clone();
    for level in 1..levels {
        let up = crop(
            &expand_layer(&img, PYR_KERNEL),
            blended[level].width_usize(),
            blended[level].height_usize(),
        );
        img = ImageF32 {
            width: up.width,
            height: up.height,
            channels,
            data: up
                .data
                .iter()
                .zip(&blended[level].data)
                .map(|(a, b)| a + b)
                .collect(),
        };
    }
    debug_assert_eq!(img.data.len(), npix * ch);
    // Upstream finish: clip to range (no abs — the weighted blend already
    // reconstructs a positive image), then undo alpha premultiply.
    for v in &mut img.data {
        *v = v.clamp(0.0, params.max_pixel_value);
    }
    if channels == 4 {
        img = unpremultiply_alpha(&img, params.max_pixel_value);
    }
    report(progress, 1, 1, Phase::Collapsing);
    Ok(img)
}

/// Depth-map stacking of already-aligned frames held in memory.
///
/// All frames must share dimensions and channel count (1, 3 or 4).
/// `cancel`, when given, is polled between frames/passes.
pub fn depth_map_fusion(
    frames: &[ImageF32],
    params: &DepthMapParams,
    cancel: Option<&AtomicBool>,
    progress: Option<&(dyn Fn(Progress))>,
) -> Result<ImageF32, Error> {
    if frames.is_empty() {
        return Err(Error::EmptyInput);
    }
    depth_map_core(
        |i| Ok(frames[i].clone()),
        frames.len(),
        params,
        cancel,
        progress,
    )
}

/// Depth-map stacking driven by a factory: `factory(index)` produces the
/// (already selected) frame for `indices[position]` on demand. The
/// factory may be called several times per frame (one statistics pass
/// per enabled option, then the blend pass).
pub fn depth_map_fusion_factory<F>(
    indices: &[usize],
    mut factory: F,
    params: &DepthMapParams,
    cancel: Option<&AtomicBool>,
    progress: Option<&(dyn Fn(Progress))>,
) -> Result<ImageF32, Error>
where
    F: FnMut(usize) -> Result<ImageF32, Error>,
{
    if indices.is_empty() {
        return Err(Error::EmptyInput);
    }
    depth_map_core(
        |pos| factory(indices[pos]),
        indices.len(),
        params,
        cancel,
        progress,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gaussian_kernel_ksize_matches_opencv() {
        assert_eq!(gaussian_kernel_ksize(1), vec![1.0]);
        assert_eq!(gaussian_kernel_ksize(3), vec![0.25, 0.5, 0.25]);
        assert_eq!(gaussian_kernel_ksize(5), vec![0.0625, 0.25, 0.375, 0.25, 0.0625]);
        let k7 = gaussian_kernel_ksize(7);
        let expected = [0.03125, 0.109375, 0.21875, 0.28125, 0.21875, 0.109375, 0.03125];
        for (a, b) in k7.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-7, "ksize7 kernel {a} vs {b}");
        }
    }

    #[test]
    fn laplacian_kernel_impulse_matches_opencv() {
        // Impulse at the centre of a 9x9 plane: the response is the
        // (symmetric) OpenCV Laplacian kernel itself.
        let (w, h) = (9usize, 9usize);
        let mut img = vec![0.0f32; w * h];
        img[4 * w + 4] = 1.0;
        let out = conv2d_plane(&img, w, h, laplacian_kernel(5), 5);
        let expected: [[f32; 5]; 5] = [
            [2.0, 4.0, 4.0, 4.0, 2.0],
            [4.0, 0.0, -8.0, 0.0, 4.0],
            [4.0, -8.0, -24.0, -8.0, 4.0],
            [4.0, 0.0, -8.0, 0.0, 4.0],
            [2.0, 4.0, 4.0, 4.0, 2.0],
        ];
        for (ky, row) in expected.iter().enumerate() {
            for (kx, &e) in row.iter().enumerate() {
                assert_eq!(out[(2 + ky) * w + (2 + kx)], e, "tap {kx},{ky}");
            }
        }
    }

    #[test]
    fn params_validation_rejects_bad_values() {
        let good = DepthMapParams::default();
        assert!(validate(&good).is_ok());
        let mut bad = good.clone();
        bad.kernel_size = 4;
        assert!(validate(&bad).is_err());
        let mut bad = good.clone();
        bad.blur_size = 0;
        assert!(validate(&bad).is_err());
        let mut bad = good.clone();
        bad.weight_power = 0.0;
        assert!(validate(&bad).is_err());
        let mut bad = good.clone();
        bad.pyramid_levels = 0;
        assert!(validate(&bad).is_err());
    }
}
