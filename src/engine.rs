//! End-to-end stacking: chained rigid alignment + streaming pyramid fusion.
//! Mirrors `ShineStackerEngine.Stack` (minus OpenCV/SIFT for now), with
//! own-library additions: per-frame reports (transform, matches, inliers,
//! RMS), stage timings, deterministic seed, streaming conversion from
//! borrowed buffers (`stack_borrowed`) and memory-streaming fusion
//! (frames are converted/warped/consumed one at a time).

use std::sync::atomic::AtomicBool;
use std::time::Instant;

use crate::align::{
    align_chain_transforms_gray, to_gray, warp_affine_cubic_replicate_blur, AlignParams,
    PartialAffine, RigidEstimateInfo,
};
use crate::depth_map::{depth_map_fusion_factory, DepthMapParams};
use crate::error::Error;
use crate::image::ImageF32;
use crate::pyramid::{
    pyramid_fusion_streaming_factory, Phase, Progress, PyramidParams,
};

/// Which fusion algorithm the engine runs after alignment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FusionAlgorithm {
    /// Sharp-style streaming Laplacian pyramid with halo support
    /// (the original engine behaviour; default).
    PyramidHalo,
    /// Upstream depth-map stacking: per-frame focus energies become
    /// per-pixel weights for a weighted pyramid blend.
    DepthMap,
}

impl Default for FusionAlgorithm {
    fn default() -> Self {
        FusionAlgorithm::PyramidHalo
    }
}

/// Combined parameters for alignment + fusion.
#[derive(Debug, Clone)]
pub struct StackParams {
    pub align: AlignParams,
    pub pyramid: PyramidParams,
    /// Depth-map parameters; used only when `algorithm` is
    /// `FusionAlgorithm::DepthMap`. The engine overrides
    /// `channel_order` (from `align`) and `max_pixel_value` (from
    /// `pyramid`) so a run has a single source of truth for both.
    pub depth_map: DepthMapParams,
    pub algorithm: FusionAlgorithm,
    /// Run the alignment stage; when false every frame is fused as-is.
    pub align_enabled: bool,
}

impl Default for StackParams {
    fn default() -> Self {
        Self {
            align: AlignParams::default(),
            pyramid: PyramidParams::default(),
            depth_map: DepthMapParams::default(),
            algorithm: FusionAlgorithm::PyramidHalo,
            align_enabled: true,
        }
    }
}

/// Whether a frame took part in the fusion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameStatus {
    Used,
    Skipped,
}

/// Per-frame alignment report (Sharp's engine result does not expose these).
#[derive(Debug, Clone, Copy)]
pub struct FrameReport {
    pub index: usize,
    pub status: FrameStatus,
    pub transform: Option<PartialAffine>,
    pub matches: Option<usize>,
    pub inliers: Option<usize>,
    pub rms: Option<f64>,
}

/// Outcome of a stack run.
pub struct StackResult {
    pub image: ImageF32,
    pub frame_count: usize,
    pub frames_used: usize,
    pub reference_index: usize,
    pub transforms: Vec<Option<PartialAffine>>,
    pub reports: Vec<FrameReport>,
    pub align_ms: u64,
    pub fusion_ms: u64,
}

/// Stack in-memory f32 frames. Delegates to [`stack_borrowed`] with
/// on-the-fly grayscale conversion (each source frame is still cloned
/// once inside fusion — for borrowed caller buffers use `stack_borrowed`).
pub fn stack_frames(
    frames: &[ImageF32],
    params: &StackParams,
    cancel: Option<&AtomicBool>,
    progress: Option<&(dyn Fn(Progress))>,
) -> Result<StackResult, Error> {
    if frames.len() < 2 {
        return Err(Error::InvalidParameter(
            "stacking requires at least two frames",
        ));
    }
    let first = &frames[0];
    for (i, f) in frames.iter().enumerate().skip(1) {
        if f.width != first.width || f.height != first.height || f.channels != first.channels {
            return Err(Error::DimensionMismatch { index: i });
        }
    }
    let order = params.align.channel_order;
    stack_borrowed(
        frames.len(),
        first.width,
        first.height,
        |i| Ok(to_gray(&frames[i], order)),
        |i| Ok(frames[i].clone()),
        params,
        cancel,
        progress,
    )
}

/// Streaming-conversion stacking over borrowed frames:
///
/// - `get_gray(i)` converts frame `i` to a grayscale plane on demand
///   (alignment stage; each frame converted once);
/// - `get_image(i)` converts frame `i` to the internal image on demand
///   (fusion stage, in index order, only for used frames).
///
/// Nothing frame-sized is retained across stages except the streaming
/// fusion state and one warped neighbour gray plane.
pub fn stack_borrowed<G, I>(
    frame_count: usize,
    width: u32,
    height: u32,
    mut get_gray: G,
    mut get_image: I,
    params: &StackParams,
    cancel: Option<&AtomicBool>,
    progress: Option<&(dyn Fn(Progress))>,
) -> Result<StackResult, Error>
where
    G: FnMut(usize) -> Result<Vec<f32>, Error>,
    I: FnMut(usize) -> Result<ImageF32, Error>,
{
    if frame_count < 2 {
        return Err(Error::InvalidParameter(
            "stacking requires at least two frames",
        ));
    }
    let align_progress = |completed: usize, total: usize| {
        if let Some(cb) = progress {
            cb(Progress {
                phase: Phase::Aligning,
                current: completed,
                total,
            });
        }
    };

    let started = Instant::now();
    let (transforms, infos, reference_index) = if params.align_enabled {
        let chain = align_chain_transforms_gray(
            frame_count,
            width,
            height,
            &mut get_gray,
            &params.align,
            cancel,
            Some(&align_progress),
        )?;
        (chain.transforms, chain.infos, chain.reference_index)
    } else {
        (
            (0..frame_count).map(|_| Some(PartialAffine::identity())).collect(),
            (0..frame_count).map(|_| None).collect(),
            frame_count / 2,
        )
    };
    let align_ms = started.elapsed().as_millis() as u64;

    let used_indices: Vec<usize> = transforms
        .iter()
        .enumerate()
        .filter_map(|(i, t)| t.map(|_| i))
        .collect();
    if used_indices.is_empty() {
        return Err(Error::InvalidParameter("no frame could be aligned"));
    }

    let reports: Vec<FrameReport> = transforms
        .iter()
        .enumerate()
        .map(|(index, t)| {
            let info: Option<RigidEstimateInfo> = infos.get(index).copied().flatten();
            FrameReport {
                index,
                status: if t.is_some() {
                    FrameStatus::Used
                } else {
                    FrameStatus::Skipped
                },
                transform: *t,
                matches: info.map(|i| i.matches),
                inliers: info.map(|i| i.inliers),
                rms: info.map(|i| i.rms),
            }
        })
        .collect();

    // Pyramid params follow the align channel order (single source of truth).
    let mut pyramid_params = params.pyramid.clone();
    pyramid_params.channel_order = params.align.channel_order;
    let mut depth_map_params = params.depth_map.clone();
    depth_map_params.channel_order = params.align.channel_order;
    depth_map_params.max_pixel_value = pyramid_params.max_pixel_value;

    let mut make_frame = |i: usize| {
        let frame = get_image(i)?;
        if !params.align_enabled || i == reference_index {
            Ok(frame)
        } else {
            match transforms[i] {
                Some(m) => warp_affine_cubic_replicate_blur(&frame, &m),
                None => Ok(frame),
            }
        }
    };

    let started = Instant::now();
    let image = match params.algorithm {
        FusionAlgorithm::PyramidHalo => pyramid_fusion_streaming_factory(
            &used_indices,
            &mut make_frame,
            &pyramid_params,
            cancel,
            progress,
        )?,
        FusionAlgorithm::DepthMap => depth_map_fusion_factory(
            &used_indices,
            &mut make_frame,
            &depth_map_params,
            cancel,
            progress,
        )?,
    };
    let fusion_ms = started.elapsed().as_millis() as u64;

    Ok(StackResult {
        image,
        frame_count,
        frames_used: used_indices.len(),
        reference_index,
        transforms,
        reports,
        align_ms,
        fusion_ms,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::align::warp_affine_cubic_replicate_blur;

    #[test]
    fn stack_frames_two_or_more() {
        // Blocky texture, two shifted copies.
        let (w, h) = (160u32, 120u32);
        let mut state = 99u64;
        let mut next = move || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 40) & 0xff) as f32
        };
        let blocks: Vec<f32> = (0..(w as usize / 8) * (h as usize / 8))
            .map(|_| next())
            .collect();
        let bw = (w / 8) as usize;
        let mut data = Vec::with_capacity((w * h) as usize);
        for y in 0..h as usize {
            for x in 0..w as usize {
                data.push(blocks[(y / 8) * bw + x / 8]);
            }
        }
        let base = ImageF32 {
            width: w,
            height: h,
            channels: 1,
            data,
        };
        let shift = |tx: f64, ty: f64| PartialAffine {
            tx,
            ty,
            ..PartialAffine::identity()
        };
        let f1 = warp_affine_cubic_replicate_blur(&base, &shift(6.0, 3.0)).unwrap();
        let f2 = warp_affine_cubic_replicate_blur(&base, &shift(-5.0, 2.0)).unwrap();
        let params = StackParams {
            pyramid: PyramidParams {
                max_pixel_value: 255.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let result = stack_frames(&[f1, base, f2], &params, None, None).expect("stack");
        assert_eq!(result.frames_used, 3);
        assert_eq!(result.reference_index, 1);
        assert_eq!(result.image.width, w);
        assert_eq!(result.reports.len(), 3);
        assert!(result.reports.iter().all(|r| r.status == FrameStatus::Used));
    }
}
