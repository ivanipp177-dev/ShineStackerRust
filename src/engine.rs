//! End-to-end stacking: chained rigid alignment + streaming pyramid fusion.
//! Mirrors `ShineStackerEngine.Stack` (minus OpenCV/SIFT for now), with
//! own-library additions: per-frame reports (transform, matches, inliers,
//! RMS), stage timings, deterministic seed, streaming conversion from
//! borrowed buffers (`stack_borrowed`) and memory-streaming fusion
//! (frames are converted/warped/consumed one at a time).

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use crate::align::{
    align_chain_transforms_gray, to_gray, warp_affine_cubic_replicate_blur,
    warp_affine_cubic_replicate_blur_to, AlignParams, PartialAffine, RigidEstimateInfo,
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

/// Axis-aligned rectangle in frame pixels (origin top-left).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// Automatic core tile edge (px) for tiled fusion, adapted from the
/// upstream `pyramid_auto` tile bounds (tile sizes in the 512..4096
/// range): single tile up to 2048 px on the long side, 1024 px for
/// medium frames, 2048 px above that (e.g. ~20 MP frames cut into a
/// small grid of tiles instead of one full-frame pyramid working set).
pub fn auto_tile_size(width: u32, height: u32) -> u32 {
    let longest = width.max(height);
    if longest <= 2048 {
        longest.max(1)
    } else if longest <= 4096 {
        1024
    } else {
        2048
    }
}

/// Automatic overlap margin (px) between neighbouring tiles:
/// an eighth of the core tile edge, clamped to 8..=256 px. The margin
/// is the context each tile fusion sees beyond its core and the width
/// of the feathered blend zone between tile results.
pub fn auto_tile_margin(tile_size: u32) -> u32 {
    (tile_size / 8).clamp(8, 256)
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
    /// Tiled fusion for large frames (production mode aimed at
    /// ~20 MP cameras): the frame is cut into overlapping core tiles,
    /// each tile is fused independently (with margin context) and the
    /// tile results are feather-blended over the overlaps. Works for
    /// both fusion algorithms; the pyramid working set is bounded by
    /// the tile size instead of the full frame. Honoured by
    /// [`stack_frames`] and [`stack_borrowed`];
    /// [`stack_borrowed_tiled`] always tiles.
    pub tiled: bool,
    /// Core tile edge in px; 0 = automatic ([`auto_tile_size`]).
    pub tile_size: u32,
    /// Overlap margin in px; 0 = automatic ([`auto_tile_margin`]).
    pub tile_margin: u32,
}

impl Default for StackParams {
    fn default() -> Self {
        Self {
            align: AlignParams::default(),
            pyramid: PyramidParams::default(),
            depth_map: DepthMapParams::default(),
            algorithm: FusionAlgorithm::PyramidHalo,
            align_enabled: true,
            tiled: false,
            tile_size: 0,
            tile_margin: 0,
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
    progress: Option<&dyn Fn(Progress)>,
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
    if params.tiled {
        return stack_borrowed_tiled(
            frames.len(),
            first.width,
            first.height,
            |i| Ok(to_gray(&frames[i], order)),
            |i, r| frames[i].crop(r.x, r.y, r.width, r.height),
            params,
            cancel,
            progress,
        );
    }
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

struct AlignmentOutcome {
    transforms: Vec<Option<PartialAffine>>,
    infos: Vec<Option<RigidEstimateInfo>>,
    reference_index: usize,
    align_ms: u64,
}

fn run_alignment<G>(
    frame_count: usize,
    width: u32,
    height: u32,
    mut get_gray: G,
    params: &StackParams,
    cancel: Option<&AtomicBool>,
    progress: Option<&dyn Fn(Progress)>,
) -> Result<AlignmentOutcome, Error>
where
    G: FnMut(usize) -> Result<Vec<f32>, Error>,
{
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
    Ok(AlignmentOutcome {
        transforms,
        infos,
        reference_index,
        align_ms: started.elapsed().as_millis() as u64,
    })
}

fn build_frame_reports(
    transforms: &[Option<PartialAffine>],
    infos: &[Option<RigidEstimateInfo>],
) -> Vec<FrameReport> {
    transforms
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
        .collect()
}

/// Pyramid/depth-map params follow the align channel order (single
/// source of truth for a run).
fn derived_fusion_params(params: &StackParams) -> (PyramidParams, DepthMapParams) {
    let mut pyramid_params = params.pyramid.clone();
    pyramid_params.channel_order = params.align.channel_order;
    let mut depth_map_params = params.depth_map.clone();
    depth_map_params.channel_order = params.align.channel_order;
    depth_map_params.max_pixel_value = pyramid_params.max_pixel_value;
    (pyramid_params, depth_map_params)
}

fn check_cancelled(cancel: Option<&AtomicBool>) -> Result<(), Error> {
    match cancel {
        Some(flag) if flag.load(Ordering::Relaxed) => Err(Error::Cancelled),
        _ => Ok(()),
    }
}

#[derive(Debug, Clone, Copy)]
struct Tile {
    expanded: TileRect,
    margin: u32,
}

fn resolve_tile_grid(
    width: u32,
    height: u32,
    params: &StackParams,
) -> Result<Vec<Tile>, Error> {
    if width == 0 || height == 0 {
        return Err(Error::InvalidParameter("frame dimensions are zero"));
    }
    let core_edge = if params.tile_size == 0 {
        auto_tile_size(width, height)
    } else {
        if params.tile_size < 16 {
            return Err(Error::InvalidParameter("tile_size must be >= 16"));
        }
        params.tile_size.min(width.max(height)).max(1)
    };
    let mut margin = if params.tile_margin == 0 {
        auto_tile_margin(core_edge)
    } else {
        params.tile_margin
    };
    if margin >= core_edge {
        margin = (core_edge / 2).max(1);
    }
    let mut tiles = Vec::new();
    let mut y = 0u32;
    while y < height {
        let core_h = core_edge.min(height - y);
        let mut x = 0u32;
        while x < width {
            let core_w = core_edge.min(width - x);
            let expanded = TileRect {
                x: x.saturating_sub(margin),
                y: y.saturating_sub(margin),
                width: core_w
                    .saturating_add(margin.saturating_mul(2))
                    .min(width.saturating_sub(x.saturating_sub(margin))),
                height: core_h
                    .saturating_add(margin.saturating_mul(2))
                    .min(height.saturating_sub(y.saturating_sub(margin))),
            };
            tiles.push(Tile { expanded, margin });
            x = x.saturating_add(core_edge);
        }
        y = y.saturating_add(core_edge);
    }
    Ok(tiles)
}

/// Source rectangle that must be supplied for a destination tile under
/// `transform` (source -> destination): inverse-map the destination
/// corners, pad by 8 px (cubic support), clamp to the frame.
fn tile_source_rect(
    transform: &PartialAffine,
    dst: TileRect,
    frame_w: u32,
    frame_h: u32,
) -> TileRect {
    let whole = TileRect {
        x: 0,
        y: 0,
        width: frame_w,
        height: frame_h,
    };
    let inv = match transform.inverse() {
        Some(v) => v,
        None => return whole,
    };
    let x1 = dst.x as f64 + dst.width as f64;
    let y1 = dst.y as f64 + dst.height as f64;
    let corners = [
        inv.apply(dst.x as f64, dst.y as f64),
        inv.apply(x1, dst.y as f64),
        inv.apply(dst.x as f64, y1),
        inv.apply(x1, y1),
    ];
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for (cx, cy) in corners {
        min_x = min_x.min(cx);
        min_y = min_y.min(cy);
        max_x = max_x.max(cx);
        max_y = max_y.max(cy);
    }
    let x0 = (min_x.floor() as i64 - 8).clamp(0, frame_w as i64);
    let y0 = (min_y.floor() as i64 - 8).clamp(0, frame_h as i64);
    let xa = (max_x.ceil() as i64 + 8).clamp(0, frame_w as i64);
    let ya = (max_y.ceil() as i64 + 8).clamp(0, frame_h as i64);
    let xa = if xa <= x0 { (x0 + 1).min(frame_w as i64) } else { xa };
    let ya = if ya <= y0 { (y0 + 1).min(frame_h as i64) } else { ya };
    let x0 = if xa <= x0 { xa.saturating_sub(1).max(0) } else { x0 };
    let y0 = if ya <= y0 { ya.saturating_sub(1).max(0) } else { y0 };
    TileRect {
        x: x0 as u32,
        y: y0 as u32,
        width: (xa - x0).max(1) as u32,
        height: (ya - y0).max(1) as u32,
    }
}

/// Transform for warping a source crop (origin `src_origin`) onto a
/// destination tile (origin `dst_origin`): same linear part, adjusted
/// translation `t' = A * src_origin + t - dst_origin`.
fn adjusted_transform(
    m: &PartialAffine,
    src_origin: TileRect,
    dst_origin: TileRect,
) -> PartialAffine {
    let (sx, sy) = (src_origin.x as f64, src_origin.y as f64);
    PartialAffine {
        a: m.a,
        b: m.b,
        c: m.c,
        d: m.d,
        tx: m.a * sx + m.b * sy + m.tx - dst_origin.x as f64,
        ty: m.c * sx + m.d * sy + m.ty - dst_origin.y as f64,
    }
}

fn expect_rect_dims(img: &ImageF32, rect: TileRect) -> Result<(), Error> {
    if img.width != rect.width || img.height != rect.height {
        return Err(Error::InvalidParameter(
            "rect frame provider returned unexpected tile dimensions",
        ));
    }
    Ok(())
}

/// Produce the warped/source tile for destination rectangle `dst`:
/// asks `source` for exactly the source rectangle the warp needs, so
/// borrowed FFI descriptors convert only that sub-rectangle.
fn warped_tile<S>(
    index: usize,
    dst: TileRect,
    frame_w: u32,
    frame_h: u32,
    align_enabled: bool,
    reference_index: usize,
    transforms: &[Option<PartialAffine>],
    source: &mut S,
) -> Result<ImageF32, Error>
where
    S: FnMut(usize, TileRect) -> Result<ImageF32, Error>,
{
    if !align_enabled || index == reference_index {
        let img = source(index, dst)?;
        expect_rect_dims(&img, dst)?;
        return Ok(img);
    }
    match transforms[index] {
        Some(m) => {
            let src_rect = tile_source_rect(&m, dst, frame_w, frame_h);
            let cropped = source(index, src_rect)?;
            expect_rect_dims(&cropped, src_rect)?;
            let adjusted = adjusted_transform(&m, src_rect, dst);
            warp_affine_cubic_replicate_blur_to(&cropped, &adjusted, dst.width, dst.height)
        }
        None => {
            let img = source(index, dst)?;
            expect_rect_dims(&img, dst)?;
            Ok(img)
        }
    }
}

fn feather_weight(pos: usize, len: usize, margin: u32) -> f32 {
    if margin == 0 || len <= 1 {
        return 1.0;
    }
    let d = pos.min(len - 1 - pos) as f32;
    ((d + 1.0) / (margin as f32 + 1.0)).min(1.0)
}

/// Fuse tile by tile: each expanded tile goes through the selected
/// fusion algorithm over rect-cropped warped frames, results are
/// accumulated with feather weights and normalised at the end.
/// Progress is reported per completed tile as `FusingLevels`.
#[allow(clippy::too_many_arguments)]
fn fuse_tiled<S>(
    used_indices: &[usize],
    width: u32,
    height: u32,
    tiles: &[Tile],
    mut source: S,
    pyramid_params: &PyramidParams,
    depth_map_params: &DepthMapParams,
    algorithm: FusionAlgorithm,
    align_enabled: bool,
    reference_index: usize,
    transforms: &[Option<PartialAffine>],
    cancel: Option<&AtomicBool>,
    progress: Option<&dyn Fn(Progress)>,
) -> Result<ImageF32, Error>
where
    S: FnMut(usize, TileRect) -> Result<ImageF32, Error>,
{
    let (w, h) = (width as usize, height as usize);
    let mut canvas: Option<Vec<f32>> = None;
    let mut channels: usize = 0;
    let mut weights = vec![0.0f32; w * h];
    for (tile_index, tile) in tiles.iter().enumerate() {
        check_cancelled(cancel)?;
        let expanded = tile.expanded;
        let fused = {
            let mut factory = |i: usize| {
                warped_tile(
                    i,
                    expanded,
                    width,
                    height,
                    align_enabled,
                    reference_index,
                    transforms,
                    &mut source,
                )
            };
            match algorithm {
                FusionAlgorithm::PyramidHalo => pyramid_fusion_streaming_factory(
                    used_indices,
                    &mut factory,
                    pyramid_params,
                    cancel,
                    None,
                )?,
                FusionAlgorithm::DepthMap => depth_map_fusion_factory(
                    used_indices,
                    &mut factory,
                    depth_map_params,
                    cancel,
                    None,
                )?,
            }
        };
        if fused.width != expanded.width || fused.height != expanded.height {
            return Err(Error::InvalidParameter(
                "tiled fusion produced unexpected tile dimensions",
            ));
        }
        if canvas.is_none() {
            channels = fused.channels as usize;
            canvas = Some(vec![0.0f32; w * h * channels]);
        }
        if fused.channels as usize != channels {
            return Err(Error::InvalidParameter(
                "tile channel count differs between tiles",
            ));
        }
        let canvas = canvas.as_mut().expect("canvas just allocated");
        let (ew, eh) = (expanded.width as usize, expanded.height as usize);
        for ly in 0..eh {
            let y = expanded.y as usize + ly;
            let wy = feather_weight(ly, eh, tile.margin);
            for lx in 0..ew {
                let x = expanded.x as usize + lx;
                let wgt = wy * feather_weight(lx, ew, tile.margin);
                let p = y * w + x;
                weights[p] += wgt;
                let dst_base = p * channels;
                let src_base = (ly * ew + lx) * channels;
                for c in 0..channels {
                    canvas[dst_base + c] += wgt * fused.data[src_base + c];
                }
            }
        }
        if let Some(cb) = progress {
            cb(Progress {
                phase: Phase::FusingLevels,
                current: tile_index + 1,
                total: tiles.len(),
            });
        }
    }
    let mut canvas = canvas.ok_or(Error::InvalidParameter("no tiles to fuse"))?;
    for p in 0..w * h {
        let wsum = weights[p];
        if wsum > 0.0 {
            let base = p * channels;
            for c in 0..channels {
                canvas[base + c] /= wsum;
            }
        }
    }
    ImageF32::new(width, height, channels as u8, canvas)
}

/// Streaming-conversion stacking over borrowed frames:
///
/// - `get_gray(i)` converts frame `i` to a grayscale plane on demand
///   (alignment stage; each frame converted once);
/// - `get_image(i)` converts frame `i` to the internal image on demand
///   (fusion stage, in index order, only for used frames).
///
/// Nothing frame-sized is retained across stages except the streaming
/// fusion state and one warped neighbour gray plane. When
/// `params.tiled` is set, frames are cropped from the whole images
/// [`get_image`] returns (see [`stack_borrowed_tiled`] for the
/// sub-rectangle provider that avoids whole-frame conversion).
pub fn stack_borrowed<G, I>(
    frame_count: usize,
    width: u32,
    height: u32,
    mut get_gray: G,
    mut get_image: I,
    params: &StackParams,
    cancel: Option<&AtomicBool>,
    progress: Option<&dyn Fn(Progress)>,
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
    if params.tiled {
        let rect_provider = |i: usize, r: TileRect| {
            let frame = get_image(i)?;
            frame.crop(r.x, r.y, r.width, r.height)
        };
        return stack_borrowed_tiled(
            frame_count,
            width,
            height,
            get_gray,
            rect_provider,
            params,
            cancel,
            progress,
        );
    }

    let outcome = run_alignment(
        frame_count,
        width,
        height,
        &mut get_gray,
        params,
        cancel,
        progress,
    )?;
    let AlignmentOutcome {
        transforms,
        infos,
        reference_index,
        align_ms,
    } = outcome;

    let used_indices: Vec<usize> = transforms
        .iter()
        .enumerate()
        .filter_map(|(i, t)| t.map(|_| i))
        .collect();
    if used_indices.is_empty() {
        return Err(Error::InvalidParameter("no frame could be aligned"));
    }

    let reports = build_frame_reports(&transforms, &infos);
    let (pyramid_params, depth_map_params) = derived_fusion_params(params);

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

/// Tiled variant of [`stack_borrowed`]: always tiles (regardless of
/// `params.tiled`), with `get_image_rect(i, rect)` supplying the
/// *source* rectangle `rect` of frame `i` on demand. The engine asks
/// for exactly the source sub-rectangle each destination tile needs
/// under that frame's alignment transform, so borrowed FFI callers
/// convert only tile-sized parts of a frame — the pyramid working set
/// is bounded by the tile, which is the point for ~20 MP frames.
/// Progress during fusion is reported per completed tile
/// (`Phase::FusingLevels`, current = tiles done).
pub fn stack_borrowed_tiled<G, I>(
    frame_count: usize,
    width: u32,
    height: u32,
    mut get_gray: G,
    mut get_image_rect: I,
    params: &StackParams,
    cancel: Option<&AtomicBool>,
    progress: Option<&dyn Fn(Progress)>,
) -> Result<StackResult, Error>
where
    G: FnMut(usize) -> Result<Vec<f32>, Error>,
    I: FnMut(usize, TileRect) -> Result<ImageF32, Error>,
{
    if frame_count < 2 {
        return Err(Error::InvalidParameter(
            "stacking requires at least two frames",
        ));
    }

    let outcome = run_alignment(
        frame_count,
        width,
        height,
        &mut get_gray,
        params,
        cancel,
        progress,
    )?;
    let AlignmentOutcome {
        transforms,
        infos,
        reference_index,
        align_ms,
    } = outcome;

    let used_indices: Vec<usize> = transforms
        .iter()
        .enumerate()
        .filter_map(|(i, t)| t.map(|_| i))
        .collect();
    if used_indices.is_empty() {
        return Err(Error::InvalidParameter("no frame could be aligned"));
    }

    let reports = build_frame_reports(&transforms, &infos);
    let (pyramid_params, depth_map_params) = derived_fusion_params(params);
    let tiles = resolve_tile_grid(width, height, params)?;

    let started = Instant::now();
    let image = fuse_tiled(
        &used_indices,
        width,
        height,
        &tiles,
        &mut get_image_rect,
        &pyramid_params,
        &depth_map_params,
        params.algorithm,
        params.align_enabled,
        reference_index,
        &transforms,
        cancel,
        progress,
    )?;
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
