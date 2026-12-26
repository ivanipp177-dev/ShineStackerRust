//! Rigid (similarity) alignment mirroring `ShineStacker.Sharp`'s
//! `RigidAligner` (LGPL-3.0-or-later there; this port is LGPL-3.0-only
//! alongside the upstream-derived pyramid code — see PROVENANCE.md).
//!
//! Sharp pipeline per frame pair: ORB (500 Harris features) + Hamming
//! cross-check matching -> `estimateAffinePartial2D` RANSAC (3 px,
//! 2000 iters, confidence 0.999, refine 100) -> acceptability gates ->
//! cubic warp with replicate-blur outside coverage. SIFT fallback and
//! OpenCV-exact ORB (pyramid + predefined pattern) are NOT yet ported;
//! the detector here is a single-scale Harris + orientation + binary
//! descriptor with the same interface and gates, to be validated
//! against OpenCV reference transforms (docs/SHARP-MAPPING.md).

use std::sync::atomic::{AtomicBool, Ordering};

use crate::error::Error;
use crate::image::ImageF32;
use crate::pyramid::{gaussian_blur_uncovered, reflect101, ChannelOrder};

/// Similarity transform [[a, b, tx], [c, d, ty]] mapping source -> destination.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PartialAffine {
    pub a: f64,
    pub b: f64,
    pub tx: f64,
    pub c: f64,
    pub d: f64,
    pub ty: f64,
}

impl PartialAffine {
    pub fn identity() -> Self {
        Self {
            a: 1.0,
            b: 0.0,
            tx: 0.0,
            c: 0.0,
            d: 1.0,
            ty: 0.0,
        }
    }

    pub fn apply(&self, x: f64, y: f64) -> (f64, f64) {
        (self.a * x + self.b * y + self.tx, self.c * x + self.d * y + self.ty)
    }

    pub fn inverse(&self) -> Option<Self> {
        let det = self.a * self.d - self.b * self.c;
        if det.abs() < 1e-12 {
            return None;
        }
        let ia = self.d / det;
        let ib = -self.b / det;
        let ic = -self.c / det;
        let id = self.a / det;
        Some(Self {
            a: ia,
            b: ib,
            tx: -(ia * self.tx + ib * self.ty),
            c: ic,
            d: id,
            ty: -(ic * self.tx + id * self.ty),
        })
    }

    pub fn scale_x(&self) -> f64 {
        (self.a * self.a + self.b * self.b).sqrt()
    }

    pub fn scale_y(&self) -> f64 {
        (self.c * self.c + self.d * self.d).sqrt()
    }

    pub fn rotation_degrees(&self) -> f64 {
        self.b.atan2(self.a).to_degrees()
    }

    /// Sharp `IsAcceptable` shear definition.
    pub fn shear_degrees(&self) -> f64 {
        let shear = (-self.c).atan2(self.d).to_degrees() - self.rotation_degrees();
        let wrapped = (shear + 180.0).rem_euclid(360.0) - 180.0;
        if wrapped.is_nan() {
            0.0
        } else {
            wrapped
        }
    }

    /// Acceptability gates identical to Sharp (rotation/scale/shear/translation).
    pub fn is_acceptable(&self, width: u32, height: u32) -> bool {
        let sx = self.scale_x();
        let sy = self.scale_y();
        self.rotation_degrees().abs() <= 20.0
            && (0.5..=1.5).contains(&sx)
            && (0.5..=1.5).contains(&sy)
            && self.shear_degrees().abs() <= 10.0
            && self.tx.abs() <= width as f64 * 0.2
            && self.ty.abs() <= height as f64 * 0.2
    }
}

type Pt = (f64, f64);

fn cmul(alpha: Pt, z: Pt) -> Pt {
    (alpha.0 * z.0 - alpha.1 * z.1, alpha.0 * z.1 + alpha.1 * z.0)
}

/// Exact similarity through two point pairs (complex alpha, translation).
fn similarity_from_two(s1: Pt, s2: Pt, d1: Pt, d2: Pt) -> Option<PartialAffine> {
    let ds = (s2.0 - s1.0, s2.1 - s1.1);
    let dd = (d2.0 - d1.0, d2.1 - d1.1);
    let denom = ds.0 * ds.0 + ds.1 * ds.1;
    if denom < 1e-12 {
        return None;
    }
    // alpha = dd / ds as complex division
    let alpha = (
        (dd.0 * ds.0 + dd.1 * ds.1) / denom,
        (dd.1 * ds.0 - dd.0 * ds.1) / denom,
    );
    let t1 = cmul(alpha, s1);
    Some(PartialAffine {
        a: alpha.0,
        b: -alpha.1,
        tx: d1.0 - t1.0,
        c: alpha.1,
        d: alpha.0,
        ty: d1.1 - t1.1,
    })
}

/// Least-squares similarity (Umeyama without reflection) over the pairs.
fn similarity_least_squares(pairs: &[(Pt, Pt)]) -> Option<PartialAffine> {
    if pairs.len() < 2 {
        return None;
    }
    let n = pairs.len() as f64;
    let ms = pairs.iter().fold((0.0, 0.0), |acc, (s, _)| (acc.0 + s.0, acc.1 + s.1));
    let md = pairs.iter().fold((0.0, 0.0), |acc, (_, d)| (acc.0 + d.0, acc.1 + d.1));
    let ms = (ms.0 / n, ms.1 / n);
    let md = (md.0 / n, md.1 / n);
    let (mut num_re, mut num_im, mut den) = (0.0f64, 0.0f64, 0.0f64);
    for (s, d) in pairs {
        let sc = (s.0 - ms.0, s.1 - ms.1);
        let dc = (d.0 - md.0, d.1 - md.1);
        // alpha += dc * conj(sc)
        num_re += dc.0 * sc.0 + dc.1 * sc.1;
        num_im += dc.1 * sc.0 - dc.0 * sc.1;
        den += sc.0 * sc.0 + sc.1 * sc.1;
    }
    if den < 1e-12 {
        return None;
    }
    let alpha = (num_re / den, num_im / den);
    let t = cmul(alpha, ms);
    Some(PartialAffine {
        a: alpha.0,
        b: -alpha.1,
        tx: md.0 - t.0,
        c: alpha.1,
        d: alpha.0,
        ty: md.1 - t.1,
    })
}

fn inliers_of(model: &PartialAffine, pairs: &[(Pt, Pt)], threshold: f64) -> Vec<usize> {
    let thr2 = threshold * threshold;
    pairs
        .iter()
        .enumerate()
        .filter_map(|(i, (s, d))| {
            let p = model.apply(s.0, s.1);
            let err2 = (p.0 - d.0) * (p.0 - d.0) + (p.1 - d.1) * (p.1 - d.1);
            if err2 <= thr2 {
                Some(i)
            } else {
                None
            }
        })
        .collect()
}

/// Deterministic RANSAC similarity estimation (fixed seed by default,
/// unlike OpenCV's RNG — reproducibility is deliberate for tests).
pub fn estimate_similarity_ransac(
    pairs: &[(Pt, Pt)],
    threshold: f64,
    max_iters: usize,
    seed: u64,
) -> Option<(PartialAffine, Vec<usize>)> {
    if pairs.len() < 2 {
        return None;
    }
    let mut rng = seed.max(1);
    let mut next = move || {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (rng >> 33) as usize
    };
    let mut best: Option<(PartialAffine, Vec<usize>)> = None;
    for _ in 0..max_iters.max(1) {
        let i = next() % pairs.len();
        let mut j = next() % pairs.len();
        if i == j {
            j = (j + 1) % pairs.len();
        }
        let Some(model) = similarity_from_two(pairs[i].0, pairs[j].0, pairs[i].1, pairs[j].1)
        else {
            continue;
        };
        let inl = inliers_of(&model, pairs, threshold);
        if best.as_ref().map_or(true, |(_, b)| inl.len() > b.len()) {
            best = Some((model, inl));
        }
    }
    let (mut model, mut inl) = best?;
    // Local refinement: refit on inliers, reclassify, repeat.
    for _ in 0..10 {
        if inl.len() < 2 {
            break;
        }
        let subset: Vec<(Pt, Pt)> = inl.iter().map(|&i| pairs[i]).collect();
        let Some(refined) = similarity_least_squares(&subset) else {
            break;
        };
        let new_inl = inliers_of(&refined, pairs, threshold);
        let changed = new_inl != inl;
        model = refined;
        inl = new_inl;
        if !changed {
            break;
        }
    }
    if inl.len() < 2 {
        return None;
    }
    Some((model, inl))
}

/// Sharp subsample factor: `int(sqrt(1 + floor(MP / 1.5)))` (megapixels).
pub fn subsample_factor(width: u32, height: u32) -> usize {
    let mp = (height as f64 / 1024.0) * (width as f64 / 1024.0);
    let f = (1.0 + (mp / 1.5).floor()).sqrt() as usize;
    f.max(1)
}

pub(crate) fn to_gray(img: &ImageF32, order: ChannelOrder) -> Vec<f32> {
    let ch = img.channels as usize;
    let n = (img.width * img.height) as usize;
    let mut gray = vec![0.0f32; n];
    if ch == 1 {
        gray.copy_from_slice(&img.data);
        return gray;
    }
    let weights = match order {
        ChannelOrder::Bgr => [0.114f32, 0.587, 0.299],
        ChannelOrder::Rgb => [0.299, 0.587, 0.114],
    };
    for i in 0..n {
        let b = i * ch;
        gray[i] = weights[0] * img.data[b] + weights[1] * img.data[b + 1] + weights[2] * img.data[b + 2];
    }
    gray
}

fn downsample_area(gray: &[f32], w: usize, h: usize, factor: usize) -> (Vec<f32>, usize, usize) {
    if factor <= 1 {
        return (gray.to_vec(), w, h);
    }
    let (ow, oh) = ((w + factor - 1) / factor, (h + factor - 1) / factor);
    let mut out = vec![0.0f32; ow * oh];
    for y in 0..oh {
        for x in 0..ow {
            let (mut sum, mut cnt) = (0.0f32, 0.0f32);
            for dy in 0..factor {
                for dx in 0..factor {
                    let (sx, sy) = (x * factor + dx, y * factor + dy);
                    if sx < w && sy < h {
                        sum += gray[sy * w + sx];
                        cnt += 1.0;
                    }
                }
            }
            out[y * ow + x] = sum / cnt;
        }
    }
    (out, ow, oh)
}

fn row_threads(h: usize) -> usize {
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

/// Separable convolution of a 1-channel buffer, REFLECT101 boundaries.
/// Row-parallel with scoped threads (same accumulation order per value
/// as the serial version, so results are bit-identical).
fn blur_separable(gray: &[f32], w: usize, h: usize, kernel: &[f32]) -> Vec<f32> {
    let r = (kernel.len() / 2) as i64;
    let threads = row_threads(h);
    let mut tmp = vec![0.0f32; gray.len()];
    let h_pass = |src: &[f32], dst_row: &mut [f32], y: usize| {
        for x in 0..w {
            let mut acc = 0.0f32;
            for (k, &kv) in kernel.iter().enumerate() {
                let sx = reflect101(x as i64 + k as i64 - r, w as i64);
                acc += kv * src[y * w + sx];
            }
            dst_row[x] = acc;
        }
    };
    if threads <= 1 {
        for y in 0..h {
            let (head, _) = tmp.split_at_mut((y + 1) * w);
            h_pass(gray, &mut head[y * w..], y);
        }
    } else {
        let rows_per_chunk = (h + threads - 1) / threads;
        let chunks: Vec<&mut [f32]> = tmp.chunks_mut(w * rows_per_chunk).collect();
        std::thread::scope(|scope| {
            for (ci, chunk) in chunks.into_iter().enumerate() {
                let src = gray;
                let h_pass = &h_pass;
                scope.spawn(move || {
                    let y_start = ci * rows_per_chunk;
                    for (ly, row) in chunk.chunks_mut(w).enumerate() {
                        h_pass(src, row, y_start + ly);
                    }
                });
            }
        });
    }
    let mut out = vec![0.0f32; gray.len()];
    let v_pass = |src: &[f32], dst_row: &mut [f32], y: usize| {
        for x in 0..w {
            let mut acc = 0.0f32;
            for (k, &kv) in kernel.iter().enumerate() {
                let sy = reflect101(y as i64 + k as i64 - r, h as i64);
                acc += kv * src[sy * w + x];
            }
            dst_row[x] = acc;
        }
    };
    if threads <= 1 {
        for y in 0..h {
            let (head, _) = out.split_at_mut((y + 1) * w);
            v_pass(&tmp, &mut head[y * w..], y);
        }
    } else {
        let rows_per_chunk = (h + threads - 1) / threads;
        let chunks: Vec<&mut [f32]> = out.chunks_mut(w * rows_per_chunk).collect();
        std::thread::scope(|scope| {
            for (ci, chunk) in chunks.into_iter().enumerate() {
                let src = &tmp;
                let v_pass = &v_pass;
                scope.spawn(move || {
                    let y_start = ci * rows_per_chunk;
                    for (ly, row) in chunk.chunks_mut(w).enumerate() {
                        v_pass(src, row, y_start + ly);
                    }
                });
            }
        });
    }
    out
}

fn sample_bilinear(gray: &[f32], w: usize, h: usize, x: f64, y: f64) -> f32 {
    let x0 = x.floor();
    let y0 = y.floor();
    let (fx, fy) = ((x - x0) as f32, (y - y0) as f32);
    let xi = x0 as i64;
    let yi = y0 as i64;
    let at = |xx: i64, yy: i64| -> f32 {
        if xx >= 0 && yy >= 0 && (xx as usize) < w && (yy as usize) < h {
            gray[yy as usize * w + xx as usize]
        } else {
            0.0
        }
    };
    let _ = (w, h);
    at(xi, yi) * (1.0 - fx) * (1.0 - fy)
        + at(xi + 1, yi) * fx * (1.0 - fy)
        + at(xi, yi + 1) * (1.0 - fx) * fy
        + at(xi + 1, yi + 1) * fx * fy
}

/// One detected feature: position + 256-bit binary descriptor.
#[derive(Debug, Clone)]
pub struct Feature {
    pub x: f32,
    pub y: f32,
    pub descriptor: [u64; 4],
}

/// Harris corner features with intensity-centroid orientation and a
/// rotation-normalised binary descriptor (single scale MVP).
pub fn detect_features(gray: &[f32], w: usize, h: usize, max_features: usize) -> Vec<Feature> {
    if w < 41 || h < 41 {
        return Vec::new();
    }
    let blur_kernel = [0.0625f32, 0.25, 0.375, 0.25, 0.0625];
    let img = blur_separable(gray, w, h, &blur_kernel);
    // Harris response with precomputed gradients and separable 5x5 box
    // sums (the MVP recomputed gradients inside every window).
    let mut gx_plane = vec![0.0f32; w * h];
    let mut gy_plane = vec![0.0f32; w * h];
    let grad_threads = row_threads(h);
    if grad_threads <= 1 {
        for y in 0..h {
            let yu = reflect101(y as i64 - 1, h as i64);
            let yd = reflect101(y as i64 + 1, h as i64);
            for x in 0..w {
                let xl = reflect101(x as i64 - 1, w as i64);
                let xr = reflect101(x as i64 + 1, w as i64);
                gx_plane[y * w + x] = img[y * w + xr] - img[y * w + xl];
                gy_plane[y * w + x] = img[yd * w + x] - img[yu * w + x];
            }
        }
    } else {
        let rows_per_chunk = (h + grad_threads - 1) / grad_threads;
        let pairs: Vec<(&mut [f32], &mut [f32])> = gx_plane
            .chunks_mut(w * rows_per_chunk)
            .zip(gy_plane.chunks_mut(w * rows_per_chunk))
            .collect();
        std::thread::scope(|scope| {
            for (ci, (gx_chunk, gy_chunk)) in pairs.into_iter().enumerate() {
                let src = &img;
                scope.spawn(move || {
                    let y_start = ci * rows_per_chunk;
                    for (ly, (gx_row, gy_row)) in gx_chunk
                        .chunks_mut(w)
                        .zip(gy_chunk.chunks_mut(w))
                        .enumerate()
                    {
                        let y = y_start + ly;
                        let yu = reflect101(y as i64 - 1, h as i64);
                        let yd = reflect101(y as i64 + 1, h as i64);
                        for x in 0..w {
                            let xl = reflect101(x as i64 - 1, w as i64);
                            let xr = reflect101(x as i64 + 1, w as i64);
                            gx_row[x] = src[y * w + xr] - src[y * w + xl];
                            gy_row[x] = src[yd * w + x] - src[yu * w + x];
                        }
                    }
                });
            }
        });
    }
    let box5 = [1.0f32; 5];
    let prod = |a: &[f32], b: &[f32]| -> Vec<f32> {
        let mut out = vec![0.0f32; a.len()];
        let threads = row_threads(h);
        if threads <= 1 || a.is_empty() {
            for i in 0..a.len() {
                out[i] = a[i] * b[i];
            }
        } else {
            let per = (a.len() + threads - 1) / threads;
            let triples: Vec<(&mut [f32], &[f32], &[f32])> = out
                .chunks_mut(per)
                .zip(a.chunks(per))
                .zip(b.chunks(per))
                .map(|((o, aa), bb)| (o, aa, bb))
                .collect();
            std::thread::scope(|scope| {
                for (o, aa, bb) in triples {
                    scope.spawn(move || {
                        for i in 0..o.len() {
                            o[i] = aa[i] * bb[i];
                        }
                    });
                }
            });
        }
        out
    };
    let sxx = blur_separable(&prod(&gx_plane, &gx_plane), w, h, &box5);
    let syy = blur_separable(&prod(&gy_plane, &gy_plane), w, h, &box5);
    let sxy = blur_separable(&prod(&gx_plane, &gy_plane), w, h, &box5);
    let mut response = vec![0.0f32; w * h];
    {
        let threads = row_threads(h);
        if threads <= 1 || response.is_empty() {
            for i in 0..w * h {
                let det = sxx[i] * syy[i] - sxy[i] * sxy[i];
                let trace = sxx[i] + syy[i];
                response[i] = det - 0.04 * trace * trace;
            }
        } else {
            let per = (w * h + threads - 1) / threads;
            let quads: Vec<(&mut [f32], &[f32], &[f32], &[f32])> = response
                .chunks_mut(per)
                .zip(sxx.chunks(per))
                .zip(syy.chunks(per))
                .zip(sxy.chunks(per))
                .map(|(((o, a), b), c)| (o, a, b, c))
                .collect();
            std::thread::scope(|scope| {
                for (o, a, b, c) in quads {
                    scope.spawn(move || {
                        for i in 0..o.len() {
                            let det = a[i] * b[i] - c[i] * c[i];
                            let trace = a[i] + b[i];
                            o[i] = det - 0.04 * trace * trace;
                        }
                    });
                }
            });
        }
    }
    // Local maxima (3x3), sorted by response, greedy min-distance 8 px.
    // Row-chunk scan; chunk results are concatenated in row order so the
    // candidate sequence (and the stable sort below) is unchanged.
    let scan_rows = |y0: usize, y1: usize, response: &[f32]| -> Vec<(usize, f32)> {
        let mut out = Vec::new();
        for y in y0..y1 {
            for x in 20..w.saturating_sub(20) {
                let r = response[y * w + x];
                if r <= 0.0 {
                    continue;
                }
                let mut is_max = true;
                for dy in -1i64..=1 {
                    for dx in -1i64..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        if response[(y as i64 + dy) as usize * w + (x as i64 + dx) as usize] > r {
                            is_max = false;
                        }
                    }
                }
                if is_max {
                    out.push((y * w + x, r));
                }
            }
        }
        out
    };
    let (y_lo, y_hi) = (20usize, h.saturating_sub(20));
    let mut candidates: Vec<(usize, f32)> = Vec::new();
    let scan_threads = row_threads(h);
    if scan_threads <= 1 || y_hi <= y_lo {
        candidates = scan_rows(y_lo, y_hi, &response);
    } else {
        let rows_per_chunk = ((y_hi - y_lo) + scan_threads - 1) / scan_threads;
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            let mut y = y_lo;
            while y < y_hi {
                let y1 = (y + rows_per_chunk).min(y_hi);
                let resp = &response;
                handles.push(scope.spawn(move || scan_rows(y, y1, resp)));
                y = y1;
            }
            for hd in handles {
                candidates.extend(hd.join().expect("scan thread panicked"));
            }
        });
    }
    candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut points: Vec<(usize, usize)> = Vec::new();
    for (idx, _) in candidates {
        if points.len() >= max_features {
            break;
        }
        let (x, y) = (idx % w, idx / w);
        if points
            .iter()
            .any(|&(px, py)| (px as i64 - x as i64).pow(2) + (py as i64 - y as i64).pow(2) <= 64)
        {
            continue;
        }
        points.push((x, y));
    }

    // Deterministic BRIEF-style offset pairs in [-15, 15]^2.
    let mut rng_state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_offset = move || {
        rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((rng_state >> 33) % 31) as i32 - 15
    };
    let pairs: Vec<(i32, i32, i32, i32)> = (0..256)
        .map(|_| (next_offset(), next_offset(), next_offset(), next_offset()))
        .collect();

    let mut features = Vec::with_capacity(points.len());
    for (x, y) in points {
        // Intensity-centroid orientation, patch radius 15.
        let (mut mx, mut my) = (0.0f64, 0.0f64);
        for dy in -15i32..=15 {
            for dx in -15i32..=15 {
                let v = img[(y as i32 + dy) as usize * w + (x as i32 + dx) as usize] as f64;
                mx += dx as f64 * v;
                my += dy as f64 * v;
            }
        }
        let angle = my.atan2(mx);
        let (sin, cos) = angle.sin_cos();
        let sample = |ox: i32, oy: i32| -> f32 {
            let rx = ox as f64 * cos - oy as f64 * sin;
            let ry = ox as f64 * sin + oy as f64 * cos;
            sample_bilinear(&img, w, h, x as f64 + rx, y as f64 + ry)
        };
        let mut descriptor = [0u64; 4];
        for (bit, &(x1, y1, x2, y2)) in pairs.iter().enumerate() {
            if sample(x1, y1) < sample(x2, y2) {
                descriptor[bit / 64] |= 1u64 << (bit % 64);
            }
        }
        features.push(Feature {
            x: x as f32,
            y: y as f32,
            descriptor,
        });
    }
    features
}

/// Quality information about a rigid estimate (own-library addition:
/// Sharp/OpenCV does not surface these through its engine result).
#[derive(Debug, Clone, Copy)]
pub struct RigidEstimateInfo {
    pub matches: usize,
    pub inliers: usize,
    pub rms: f64,
}

/// Multi-scale wrapper: features at scale 1.0 plus scale 0.5 (coordinates
/// mapped back), each capped at half the budget.
pub fn detect_features_multiscale(
    gray: &[f32],
    w: usize,
    h: usize,
    max_features: usize,
    multi_scale: bool,
) -> Vec<Feature> {
    if !multi_scale || w < 256 || h < 256 {
        return detect_features(gray, w, h, max_features);
    }
    let half = (max_features / 2).max(1);
    let mut feats = detect_features(gray, w, h, half);
    let (small, sw, sh) = downsample_area(gray, w, h, 2);
    for f in detect_features(&small, sw, sh, half) {
        feats.push(Feature {
            x: f.x * 2.0,
            y: f.y * 2.0,
            descriptor: f.descriptor,
        });
    }
    feats
}

fn hamming(a: &[u64; 4], b: &[u64; 4]) -> u32 {
    a.iter().zip(b.iter()).map(|(x, y)| (x ^ y).count_ones()).sum()
}

/// Mutual-best Hamming matches (cross-check), like Sharp's BFMatcher path.
pub fn match_cross_check(query: &[Feature], train: &[Feature]) -> Vec<(usize, usize, u32)> {
    if query.is_empty() || train.is_empty() {
        return Vec::new();
    }
    let best_train_for_query: Vec<usize> = query
        .iter()
        .map(|q| {
            let mut best = 0usize;
            let mut best_d = u32::MAX;
            for (ti, t) in train.iter().enumerate() {
                let d = hamming(&q.descriptor, &t.descriptor);
                if d < best_d {
                    best_d = d;
                    best = ti;
                }
            }
            best
        })
        .collect();
    let best_query_for_train: Vec<usize> = train
        .iter()
        .map(|t| {
            let mut best = 0usize;
            let mut best_d = u32::MAX;
            for (qi, q) in query.iter().enumerate() {
                let d = hamming(&q.descriptor, &t.descriptor);
                if d < best_d {
                    best_d = d;
                    best = qi;
                }
            }
            best
        })
        .collect();
    let mut matches = Vec::new();
    for (qi, &ti) in best_train_for_query.iter().enumerate() {
        if best_query_for_train[ti] == qi {
            matches.push((qi, ti, hamming(&query[qi].descriptor, &train[ti].descriptor)));
        }
    }
    matches.sort_by_key(|&(_, _, d)| d);
    matches
}

/// Parameters for rigid estimation (Sharp values are the defaults).
#[derive(Debug, Clone)]
pub struct AlignParams {
    pub channel_order: ChannelOrder,
    pub max_features: usize,
    pub min_good_matches: usize,
    pub ransac_threshold: f64,
    pub ransac_max_iters: usize,
    pub ransac_seed: u64,
    /// Detect features at scale 1.0 and 0.5 and merge (improvement over
    /// the single-scale MVP detector; Sharp/OpenCV ORB is a full pyramid).
    pub multi_scale: bool,
}

impl Default for AlignParams {
    fn default() -> Self {
        Self {
            channel_order: ChannelOrder::Bgr,
            max_features: 500,
            min_good_matches: 20,
            ransac_threshold: 3.0,
            ransac_max_iters: 2000,
            ransac_seed: 12345,
            multi_scale: true,
        }
    }
}

fn estimate_at(
    reference_gray: &[f32],
    moving_gray: &[f32],
    w: usize,
    h: usize,
    params: &AlignParams,
) -> Option<(PartialAffine, RigidEstimateInfo)> {
    let query = detect_features_multiscale(moving_gray, w, h, params.max_features, params.multi_scale);
    let train = detect_features_multiscale(reference_gray, w, h, params.max_features, params.multi_scale);
    let matches = match_cross_check(&query, &train);
    if matches.len() < params.min_good_matches {
        return None;
    }
    let pairs: Vec<(Pt, Pt)> = matches
        .iter()
        .map(|&(qi, ti, _)| {
            (
                (query[qi].x as f64, query[qi].y as f64),
                (train[ti].x as f64, train[ti].y as f64),
            )
        })
        .collect();
    let (model, inl) = estimate_similarity_ransac(
        &pairs,
        params.ransac_threshold,
        params.ransac_max_iters,
        params.ransac_seed,
    )?;
    let rms = if inl.is_empty() {
        0.0
    } else {
        let sum: f64 = inl
            .iter()
            .map(|&i| {
                let pr = model.apply(pairs[i].0.0, pairs[i].0.1);
                (pr.0 - pairs[i].1.0).powi(2) + (pr.1 - pairs[i].1.1).powi(2)
            })
            .sum();
        (sum / inl.len() as f64).sqrt()
    };
    Some((
        model,
        RigidEstimateInfo {
            matches: matches.len(),
            inliers: inl.len(),
            rms,
        },
    ))
}

/// Estimate the similarity transform mapping `moving` pixels onto
/// `reference` pixels (same semantics as Sharp's `EstimateAffinePartial2D`
/// call: source = moving, destination = reference). ORB-only for now;
/// SIFT fallback is a later step. Returns None when estimation fails or
/// the result does not pass Sharp's acceptability gates.
pub fn estimate_rigid(
    reference: &ImageF32,
    moving: &ImageF32,
    params: &AlignParams,
) -> Option<PartialAffine> {
    estimate_rigid_detailed(reference, moving, params).map(|(m, _)| m)
}

/// Like [`estimate_rigid`] but also returns match/inlier statistics.
pub fn estimate_rigid_detailed(
    reference: &ImageF32,
    moving: &ImageF32,
    params: &AlignParams,
) -> Option<(PartialAffine, RigidEstimateInfo)> {
    if reference.width != moving.width || reference.height != moving.height {
        return None;
    }
    let ref_gray = to_gray(reference, params.channel_order);
    let mov_gray = to_gray(moving, params.channel_order);
    estimate_rigid_gray_detailed(
        &ref_gray,
        &mov_gray,
        reference.width,
        reference.height,
        params,
    )
}

/// Gray-level rigid estimation (streaming-conversion core: callers can
/// supply grayscale planes converted on the fly from borrowed buffers).
pub fn estimate_rigid_gray_detailed(
    reference_gray: &[f32],
    moving_gray: &[f32],
    width: u32,
    height: u32,
    params: &AlignParams,
) -> Option<(PartialAffine, RigidEstimateInfo)> {
    let (w, h) = (width as usize, height as usize);
    if reference_gray.len() != w * h || moving_gray.len() != w * h {
        return None;
    }
    let factor = subsample_factor(width, height);
    let mut model = None;
    if factor > 1 {
        let (ref_small, sw, sh) = downsample_area(reference_gray, w, h, factor);
        let (mov_small, _, _) = downsample_area(moving_gray, w, h, factor);
        model = estimate_at(&ref_small, &mov_small, sw, sh, params);
        if let Some((m, _)) = &mut model {
            m.tx *= factor as f64;
            m.ty *= factor as f64;
        }
    }
    if model.is_none() {
        model = estimate_at(reference_gray, moving_gray, w, h, params);
    }
    let out = model?;
    if out.0.is_acceptable(width, height) {
        Some(out)
    } else {
        None
    }
}

fn cubic_kernel(t: f32) -> f32 {
    let a = -0.75f32; // OpenCV INTER_CUBIC constant
    let u = t.abs();
    if u <= 1.0 {
        (a + 2.0) * u * u * u - (a + 3.0) * u * u + 1.0
    } else if u < 2.0 {
        a * u * u * u - 5.0 * a * u * u + 8.0 * a * u - 4.0 * a
    } else {
        0.0
    }
}

/// Warp with similarity transform: bicubic sampling, replicate border,
/// and Gaussian-blur fill where coverage is zero — Sharp's
/// `WarpReplicateBlur` (`INTER_CUBIC` + `BORDER_REPLICATE` + mask blur).
pub fn warp_affine_cubic_replicate_blur(
    img: &ImageF32,
    transform: &PartialAffine,
) -> Result<ImageF32, Error> {
    warp_affine_cubic_replicate_blur_to(img, transform, img.width, img.height)
}

/// Like [`warp_affine_cubic_replicate_blur`], but the output canvas has
/// the given dimensions (which may differ from the source — used by the
/// tiled engine path, where a cropped source tile is warped onto a
/// destination tile rectangle). With `out_width == img.width` and
/// `out_height == img.height` the result is identical to the plain warp.
pub fn warp_affine_cubic_replicate_blur_to(
    img: &ImageF32,
    transform: &PartialAffine,
    out_width: u32,
    out_height: u32,
) -> Result<ImageF32, Error> {
    if out_width == 0 || out_height == 0 {
        return Err(Error::InvalidParameter(
            "warp output dimensions must be > 0",
        ));
    }
    let inv = transform
        .inverse()
        .ok_or(Error::InvalidParameter("singular affine transform"))?;
    let (sw, sh, ch) = (
        img.width_usize(),
        img.height_usize(),
        img.channels as usize,
    );
    let (w, h) = (out_width as usize, out_height as usize);
    let mut warped = vec![0.0f32; w * h * ch];
    let mut coverage = vec![0.0f32; w * h];
    let threads = if h < 128 {
        1
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(8)
            .min(h)
    };
    let sample_rows = |src: &[f32],
                       warped: &mut [f32],
                       coverage: &mut [f32],
                       y_start: usize,
                       rows: usize| {
        for ly in 0..rows {
            let y = y_start + ly;
            for x in 0..w {
                let (sx, sy) = inv.apply(x as f64, y as f64);
                let (sxf, syf) = (sx as f32, sy as f32);
                let x0 = sxf.floor() as i64;
                let y0 = syf.floor() as i64;
                let (fx, fy) = (sxf - x0 as f32, syf - y0 as f32);
                let inside = |xx: i64, yy: i64| -> f32 {
                    if xx >= 0 && yy >= 0 && (xx as usize) < sw && (yy as usize) < sh {
                        1.0
                    } else {
                        0.0
                    }
                };
                coverage[ly * w + x] = inside(x0, y0) * (1.0 - fx) * (1.0 - fy)
                    + inside(x0 + 1, y0) * fx * (1.0 - fy)
                    + inside(x0, y0 + 1) * (1.0 - fx) * fy
                    + inside(x0 + 1, y0 + 1) * fx * fy;
                // Tap coordinates/weights hoisted out of the channel loop
                // (same products and summation order as before). Taps are
                // taken against the *source* dimensions (sw, sh).
                let xs = [
                    reflect101(x0 - 1, sw as i64),
                    reflect101(x0, sw as i64),
                    reflect101(x0 + 1, sw as i64),
                    reflect101(x0 + 2, sw as i64),
                ];
                let ys = [
                    reflect101(y0 - 1, sh as i64),
                    reflect101(y0, sh as i64),
                    reflect101(y0 + 1, sh as i64),
                    reflect101(y0 + 2, sh as i64),
                ];
                let wx = [
                    cubic_kernel(sxf - (x0 - 1) as f32),
                    cubic_kernel(sxf - x0 as f32),
                    cubic_kernel(sxf - (x0 + 1) as f32),
                    cubic_kernel(sxf - (x0 + 2) as f32),
                ];
                let wy = [
                    cubic_kernel(syf - (y0 - 1) as f32),
                    cubic_kernel(syf - y0 as f32),
                    cubic_kernel(syf - (y0 + 1) as f32),
                    cubic_kernel(syf - (y0 + 2) as f32),
                ];
                for c in 0..ch {
                    let mut acc = 0.0f32;
                    for dy in 0..4 {
                        let row_base = ys[dy] * sw;
                        for dx in 0..4 {
                            acc += wx[dx] * wy[dy] * src[(row_base + xs[dx]) * ch + c];
                        }
                    }
                    warped[(ly * w + x) * ch + c] = acc;
                }
            }
        }
    };
    if threads <= 1 {
        sample_rows(&img.data, &mut warped, &mut coverage, 0, h);
    } else {
        let rows_per_chunk = (h + threads - 1) / threads;
        let pairs: Vec<(&mut [f32], &mut [f32])> = warped
            .chunks_mut(w * ch * rows_per_chunk)
            .zip(coverage.chunks_mut(w * rows_per_chunk))
            .collect();
        std::thread::scope(|scope| {
            for (ci, (wchunk, covchunk)) in pairs.into_iter().enumerate() {
                let src = &img.data;
                scope.spawn(move || {
                    sample_rows(src, wchunk, covchunk, ci * rows_per_chunk, rows_per_chunk);
                });
            }
        });
    }
    // Gaussian blur fill (21x21, sigma 50), only where coverage == 0.
    let mut kernel = [0.0f32; 21];
    let sigma = 50.0f32;
    let mut sum = 0.0f32;
    for (i, kv) in kernel.iter_mut().enumerate() {
        let t = i as f32 - 10.0;
        *kv = (-(t * t) / (2.0 * sigma * sigma)).exp();
        sum += *kv;
    }
    for kv in &mut kernel {
        *kv /= sum;
    }
    // Blur values only where coverage is zero (bit-identical to blurring
    // the whole warped frame and copying those pixels).
    let blurred = gaussian_blur_uncovered(&warped, w, h, ch, &kernel, &coverage);
    let mut out = warped;
    for pixel in 0..w * h {
        if coverage[pixel] == 0.0 {
            for c in 0..ch {
                out[pixel * ch + c] = blurred[pixel * ch + c];
            }
        }
    }
    Ok(ImageF32 {
        width: out_width,
        height: out_height,
        channels: img.channels,
        data: out,
    })
}

/// Result of chained alignment: warped frames (None = failed/skipped)
/// and the transform that was applied to each successful frame.
pub struct AlignChainResult {
    pub reference_index: usize,
    pub aligned: Vec<Option<ImageF32>>,
    pub transforms: Vec<Option<PartialAffine>>,
}

/// Transforms + estimate info from chained alignment, without keeping
/// warped frames (own-library improvement for streaming fusion).
pub struct ChainTransforms {
    pub reference_index: usize,
    pub transforms: Vec<Option<PartialAffine>>,
    pub infos: Vec<Option<RigidEstimateInfo>>,
}

/// Chained transforms over on-the-fly grayscale planes: `get_gray(i)`
/// converts frame `i` when asked (streaming conversion from borrowed
/// caller buffers); only the current neighbour's gray plane is kept.
pub fn align_chain_transforms_gray<F>(
    count: usize,
    width: u32,
    height: u32,
    mut get_gray: F,
    params: &AlignParams,
    cancel: Option<&AtomicBool>,
    progress: Option<&dyn Fn(usize, usize)>,
) -> Result<ChainTransforms, Error>
where
    F: FnMut(usize) -> Result<Vec<f32>, Error>,
{
    if count == 0 {
        return Err(Error::InvalidParameter("align_chain requires frames"));
    }
    let (w, h) = (width as usize, height as usize);
    let reference_index = count / 2;
    let mut transforms: Vec<Option<PartialAffine>> = (0..count).map(|_| None).collect();
    let mut infos: Vec<Option<RigidEstimateInfo>> = (0..count).map(|_| None).collect();
    transforms[reference_index] = Some(PartialAffine::identity());
    if let Some(cb) = progress {
        cb(1, count);
    }
    let check = |cancel: Option<&AtomicBool>| -> Result<(), Error> {
        match cancel {
            Some(flag) if flag.load(Ordering::Relaxed) => Err(Error::Cancelled),
            _ => Ok(()),
        }
    };
    let reference_gray = get_gray(reference_index)?;
    let mut neighbour_gray = reference_gray.clone();
    for index in (reference_index + 1)..count {
        check(cancel)?;
        let moving_gray = get_gray(index)?;
        if let Some((m, info)) =
            estimate_rigid_gray_detailed(&neighbour_gray, &moving_gray, width, height, params)
        {
            let moving_img = ImageF32 {
                width,
                height,
                channels: 1,
                data: moving_gray,
            };
            if let Ok(warped) = warp_affine_cubic_replicate_blur(&moving_img, &m) {
                neighbour_gray = warped.data;
                transforms[index] = Some(m);
                infos[index] = Some(info);
            }
        }
        if let Some(cb) = progress {
            cb(index - reference_index + 1, count);
        }
    }
    let mut neighbour_gray = reference_gray;
    for index in (0..reference_index).rev() {
        check(cancel)?;
        let moving_gray = get_gray(index)?;
        if let Some((m, info)) =
            estimate_rigid_gray_detailed(&neighbour_gray, &moving_gray, width, height, params)
        {
            let moving_img = ImageF32 {
                width,
                height,
                channels: 1,
                data: moving_gray,
            };
            if let Ok(warped) = warp_affine_cubic_replicate_blur(&moving_img, &m) {
                neighbour_gray = warped.data;
                transforms[index] = Some(m);
                infos[index] = Some(info);
            }
        }
        if let Some(cb) = progress {
            cb(count - index, count);
        }
    }
    let _ = (w, h);
    Ok(ChainTransforms {
        reference_index,
        transforms,
        infos,
    })
}

/// Estimate chained transforms from the middle frame outward (Sharp
/// order). Only the last aligned neighbour image is kept in memory.
pub fn align_chain_transforms(
    frames: &[ImageF32],
    params: &AlignParams,
    cancel: Option<&AtomicBool>,
    progress: Option<&dyn Fn(usize, usize)>,
) -> Result<ChainTransforms, Error> {
    if frames.is_empty() {
        return Err(Error::InvalidParameter("align_chain requires frames"));
    }
    let count = frames.len();
    let reference_index = count / 2;
    let mut transforms: Vec<Option<PartialAffine>> = (0..count).map(|_| None).collect();
    let mut infos: Vec<Option<RigidEstimateInfo>> = (0..count).map(|_| None).collect();
    transforms[reference_index] = Some(PartialAffine::identity());
    if let Some(cb) = progress {
        cb(1, count);
    }
    let check = |cancel: Option<&AtomicBool>| -> Result<(), Error> {
        match cancel {
            Some(flag) if flag.load(Ordering::Relaxed) => Err(Error::Cancelled),
            _ => Ok(()),
        }
    };
    // Upward: index increases from the reference.
    let mut neighbour = frames[reference_index].clone();
    for index in (reference_index + 1)..count {
        check(cancel)?;
        if let Some((m, info)) = estimate_rigid_detailed(&neighbour, &frames[index], params) {
            if let Ok(warped) = warp_affine_cubic_replicate_blur(&frames[index], &m) {
                neighbour = warped;
                transforms[index] = Some(m);
                infos[index] = Some(info);
            }
        }
        if let Some(cb) = progress {
            cb(index - reference_index + 1, count);
        }
    }
    // Downward: index decreases from the reference.
    let mut neighbour = frames[reference_index].clone();
    for index in (0..reference_index).rev() {
        check(cancel)?;
        if let Some((m, info)) = estimate_rigid_detailed(&neighbour, &frames[index], params) {
            if let Ok(warped) = warp_affine_cubic_replicate_blur(&frames[index], &m) {
                neighbour = warped;
                transforms[index] = Some(m);
                infos[index] = Some(info);
            }
        }
        if let Some(cb) = progress {
            cb(count - index, count);
        }
    }
    Ok(ChainTransforms {
        reference_index,
        transforms,
        infos,
    })
}

/// Sharp chaining: middle frame is the reference; walk outward aligning
/// each frame to the last successfully aligned neighbour. Warped frames
/// are all kept (convenience API; prefer `align_chain_transforms` +
/// streaming fusion for large stacks).
pub fn align_chain(
    frames: &[ImageF32],
    params: &AlignParams,
    cancel: Option<&AtomicBool>,
    progress: Option<&dyn Fn(usize, usize)>,
) -> Result<AlignChainResult, Error> {
    let chain = align_chain_transforms(frames, params, cancel, progress)?;
    let mut aligned: Vec<Option<ImageF32>> = (0..frames.len()).map(|_| None).collect();
    for (i, t) in chain.transforms.iter().enumerate() {
        if let Some(m) = t {
            aligned[i] = warp_affine_cubic_replicate_blur(&frames[i], m).ok();
        }
    }
    Ok(AlignChainResult {
        reference_index: chain.reference_index,
        aligned,
        transforms: chain.transforms,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pattern(w: u32, h: u32, seed: u64) -> ImageF32 {
        // Blocky random texture (8 px blocks) plus gradient: corners everywhere.
        let mut state = seed;
        let mut next = move || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 40) & 0xff) as f32
        };
        let bw = (w as usize + 7) / 8;
        let blocks: Vec<f32> = (0..bw * ((h as usize + 7) / 8)).map(|_| next()).collect();
        let mut data = Vec::with_capacity((w * h) as usize);
        for y in 0..h as usize {
            for x in 0..w as usize {
                let b = blocks[(y / 8) * bw + (x / 8)];
                data.push((b * 0.85 + (x as f32) * 0.05).clamp(0.0, 255.0));
            }
        }
        ImageF32 {
            width: w,
            height: h,
            channels: 1,
            data,
        }
    }

    #[test]
    fn similarity_from_two_recovers_known() {
        // alpha = 1.02 * exp(i*4deg), t = (30, -12)
        let ang = 4.0f64.to_radians();
        let alpha = (1.02 * ang.cos(), 1.02 * ang.sin());
        let t = (30.0, -12.0);
        let map = |p: Pt| {
            let r = cmul(alpha, p);
            (r.0 + t.0, r.1 + t.1)
        };
        let pairs = vec![((10.0, 20.0), map((10.0, 20.0))), ((80.0, 15.0), map((80.0, 15.0)))];
        let m = similarity_from_two(pairs[0].0, pairs[1].0, pairs[0].1, pairs[1].1).unwrap();
        for (s, d) in &pairs {
            let p = m.apply(s.0, s.1);
            assert!((p.0 - d.0).abs() < 1e-9 && (p.1 - d.1).abs() < 1e-9);
        }
        // rotation_degrees is Sharp atan2(b,a); cmul alpha angle is +4deg math -> -4 here.
        assert!((m.rotation_degrees() + 4.0).abs() < 1e-9);
    }

    #[test]
    fn ransac_recovers_with_outliers() {
        let ang = (-3.0f64).to_radians();
        let alpha = (0.99 * ang.cos(), 0.99 * ang.sin());
        let t = (-25.0, 14.0);
        let map = |p: Pt| {
            let r = cmul(alpha, p);
            (r.0 + t.0, r.1 + t.1)
        };
        let mut pairs: Vec<(Pt, Pt)> = Vec::new();
        let mut state = 7u64;
        let mut rnd = move || {
            state = state.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
            ((state >> 33) % 400) as f64
        };
        for _ in 0..60 {
            let s = (rnd(), rnd());
            pairs.push((s, map(s)));
        }
        for _ in 0..12 {
            let s = (rnd(), rnd());
            pairs.push((s, (rnd(), rnd()))); // outliers
        }
        let (model, inl) = estimate_similarity_ransac(&pairs, 3.0, 2000, 42).unwrap();
        assert!(inl.len() >= 58, "inliers: {}", inl.len());
        assert!((model.rotation_degrees() - 3.0).abs() < 0.05); // atan2(b,a) convention, see above
        assert!((model.tx + 25.0).abs() < 0.5 && (model.ty - 14.0).abs() < 0.5);
    }

    #[test]
    fn warp_identity_is_identity() {
        let img = pattern(64, 48, 99);
        let out = warp_affine_cubic_replicate_blur(&img, &PartialAffine::identity()).unwrap();
        let max_diff = out
            .data
            .iter()
            .zip(&img.data)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "identity warp diff {max_diff}");
    }

    #[test]
    fn estimate_recovers_synthetic_shift() {
        let base = pattern(320, 240, 1234);
        // moving = base warped by T (content moves); estimator must find T^-1.
        let ang = 2.0f64.to_radians();
        let (cx, cy) = (160.0, 120.0);
        let scale = 1.01;
        let a = scale * ang.cos();
        let b = -scale * ang.sin();
        let c = scale * ang.sin();
        let d = scale * ang.cos();
        let t = PartialAffine {
            a,
            b,
            tx: cx - (a * cx + b * cy) + 12.0,
            c,
            d,
            ty: cy - (c * cx + d * cy) - 7.0,
        };
        let moving = warp_affine_cubic_replicate_blur(&base, &t).unwrap();
        let expected = t.inverse().unwrap();
        let params = AlignParams::default();
        let est = estimate_rigid(&base, &moving, &params).expect("synthetic estimate");
        // Compare mapped points (robust to parameterisation).
        let mut max_err = 0.0f64;
        for &(x, y) in &[(60.0, 50.0), (260.0, 60.0), (80.0, 190.0), (250.0, 180.0)] {
            let p1 = est.apply(x, y);
            let p2 = expected.apply(x, y);
            max_err = max_err.max((p1.0 - p2.0).hypot(p1.1 - p2.1));
        }
        assert!(max_err < 3.0, "point mapping error {max_err} px");
    }

    #[test]
    fn subsample_factor_matches_sharp() {
        assert_eq!(subsample_factor(1920, 1080), 1);
        assert_eq!(subsample_factor(3840, 2160), 2);
        assert_eq!(subsample_factor(8000, 6000), 5);
    }
}
