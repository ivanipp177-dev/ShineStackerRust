//! C ABI for the native DLL (`cdylib`), consumed from .NET via P/Invoke.
//! See `docs/NATIVE_DLL.md` for the .NET-side contract.
//!
//! Ownership rules (the whole point of this ABI):
//! - input frame buffers are owned by the caller and only borrowed;
//! - the output buffer is allocated by the caller (tightly packed Bgr24);
//! - the library allocates no memory that the caller must free;
//! - no Rust panics cross the boundary (caught and mapped to SSR_INTERNAL).

use std::cell::RefCell;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::align::AlignParams;
use crate::depth_map::DepthMapParams;
use crate::engine::{stack_borrowed, stack_borrowed_tiled, FusionAlgorithm, StackParams, TileRect};
use crate::error::Error;
use crate::image::ImageF32;
use crate::pyramid::{ChannelOrder, Phase, Progress, PyramidParams};

pub const SSR_OK: i32 = 0;
pub const SSR_INVALID_ARG: i32 = 1;
pub const SSR_DIMENSION_MISMATCH: i32 = 2;
pub const SSR_TOO_FEW_FRAMES: i32 = 3;
pub const SSR_NO_FRAME_ALIGNED: i32 = 4;
pub const SSR_CANCELLED: i32 = 5;
pub const SSR_OUTPUT_TOO_SMALL: i32 = 6;
pub const SSR_INTERNAL: i32 = 7;

/// Pixel formats (u8 samples): 0=Gray8, 1=Bgr24, 2=Bgr32 (4th byte ignored),
/// 3=Rgb24.
pub const SSR_FMT_GRAY8: u32 = 0;
pub const SSR_FMT_BGR24: u32 = 1;
pub const SSR_FMT_BGR32: u32 = 2;
pub const SSR_FMT_RGB24: u32 = 3;

/// Params flags: bit0 = align before fusion (otherwise direct fusion);
/// bit1 = depth-map fusion algorithm instead of the default pyramid halo;
/// bit2 = tiled fusion (production mode for large ~20 MP frames): the
/// frame is fused tile by tile with overlapping margins and feathered
/// seams; tile size/margin are automatic. Orthogonal to bit1.
pub const SSR_FLAG_ALIGN: u32 = 1;
pub const SSR_FLAG_DEPTH_MAP: u32 = 2;
pub const SSR_FLAG_TILED: u32 = 4;

/// One input frame descriptor (borrowed buffer).
#[repr(C)]
pub struct SsrFrameDesc {
    pub data: *const u8,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub format: u32,
}

/// Stack parameters. Zero fields take defaults (min_size 32, gen_kernel 0.4,
/// max_features 500, min_good_matches 20, ransac_threshold 3.0, seed 12345).
/// `flags` bit0 (SSR_FLAG_ALIGN) enables alignment; 0 = fuse as-is.
/// bit1 (SSR_FLAG_DEPTH_MAP) selects the depth-map fusion algorithm
/// (upstream defaults) instead of the default pyramid halo fusion.
/// bit2 (SSR_FLAG_TILED) selects tiled fusion for large frames.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SsrParams {
    pub min_size: u32,
    pub gen_kernel: f32,
    pub max_features: u32,
    pub min_good_matches: u32,
    pub ransac_threshold: f64,
    pub ransac_seed: u64,
    pub flags: u32,
}

impl Default for SsrParams {
    fn default() -> Self {
        Self {
            min_size: 32,
            gen_kernel: 0.4,
            max_features: 500,
            min_good_matches: 20,
            ransac_threshold: 3.0,
            ransac_seed: 12345,
            flags: SSR_FLAG_ALIGN,
        }
    }
}

/// Output statistics written by the library (caller-allocated).
#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct SsrStats {
    pub frame_count: u32,
    pub frames_used: u32,
    pub reference_index: u32,
    pub reserved: u32,
    pub align_ms: u64,
    pub fusion_ms: u64,
}

/// Progress event passed to the optional callback.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SsrProgress {
    pub phase: u32, // 0=Aligning 1=BuildingPyramids 2=FusingBase 3=FusingLevels 4=Collapsing
    pub current: u32,
    pub total: u32,
    pub percent: u32,
}

pub type SsrProgressCallback = Option<extern "C" fn(*mut c_void, *const SsrProgress)>;

thread_local! {
    static LAST_ERROR: RefCell<String> = RefCell::new(String::new());
}

fn set_error(msg: impl Into<String>) {
    LAST_ERROR.with(|cell| *cell.borrow_mut() = msg.into());
}

/// Extract a human-readable message from a `catch_unwind` panic payload
/// so the host sees the actual cause (e.g. an index-out-of-bounds at an
/// unusual resolution) instead of a generic internal-error text.
fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic payload".to_string()
    }
}

fn map_error(e: &Error) -> i32 {
    match e {
        Error::Cancelled => SSR_CANCELLED,
        Error::DimensionMismatch { .. } => SSR_DIMENSION_MISMATCH,
        Error::EmptyInput => SSR_TOO_FEW_FRAMES,
        Error::InvalidParameter(msg) => {
            if msg.contains("at least two") {
                SSR_TOO_FEW_FRAMES
            } else if msg.contains("no frame could be aligned") {
                SSR_NO_FRAME_ALIGNED
            } else {
                SSR_INVALID_ARG
            }
        }
        _ => SSR_INVALID_ARG,
    }
}

/// Library version packed as (major << 16) | (minor << 8) | patch.
#[no_mangle]
pub extern "C" fn ssr_version() -> u32 {
    (0u32 << 16) | (4u32 << 8) | 0u32
}

/// Copy the last error message into `buf` (at most `len` bytes).
/// Returns the full message length in bytes (excluding any NUL).
#[no_mangle]
pub extern "C" fn ssr_last_error_message(buf: *mut u8, len: u32) -> u32 {
    // Guarded like ssr_stack: a panic here (e.g. TLS access during host
    // teardown) must not unwind into the host; report 0 instead.
    std::panic::catch_unwind(|| {
        LAST_ERROR.with(|cell| {
            let msg = cell.borrow();
            if !buf.is_null() && len > 0 {
                let n = (msg.len() as u32).min(len) as usize;
                let out = unsafe { std::slice::from_raw_parts_mut(buf, n) };
                out.copy_from_slice(&msg.as_bytes()[..n]);
            }
            msg.len() as u32
        })
    })
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn ssr_clear_last_error() {
    let _ = std::panic::catch_unwind(|| set_error(String::new()));
}

fn bpp(format: u32) -> Option<usize> {
    match format {
        SSR_FMT_GRAY8 => Some(1),
        SSR_FMT_BGR24 | SSR_FMT_RGB24 => Some(3),
        SSR_FMT_BGR32 => Some(4),
        _ => None,
    }
}

/// Convert one borrowed frame to a grayscale plane on the fly
/// (streaming conversion: one frame at a time, nothing retained).
fn desc_to_gray(desc: &SsrFrameDesc) -> Result<Vec<f32>, (i32, String)> {
    if desc.data.is_null() {
        return Err((SSR_INVALID_ARG, "frame data pointer is null".into()));
    }
    let bpp = bpp(desc.format)
        .ok_or_else(|| (SSR_INVALID_ARG, format!("unknown format {}", desc.format)))?;
    let (w, h) = (desc.width as usize, desc.height as usize);
    if w == 0 || h == 0 {
        return Err((SSR_INVALID_ARG, "frame dimensions are zero".into()));
    }
    let stride = desc.stride as usize;
    if stride < w * bpp {
        return Err((SSR_INVALID_ARG, "stride smaller than width*bpp".into()));
    }
    let required = stride
        .checked_mul(h - 1)
        .and_then(|v| v.checked_add(w * bpp))
        .ok_or_else(|| (SSR_INVALID_ARG, "frame size overflow".into()))?;
    let buf = unsafe { std::slice::from_raw_parts(desc.data, required) };
    let weights: [f32; 3] = if desc.format == SSR_FMT_RGB24 {
        [0.299, 0.587, 0.114]
    } else {
        [0.114, 0.587, 0.299]
    };
    let mut gray = Vec::with_capacity(w * h);
    for y in 0..h {
        let row = &buf[y * stride..y * stride + w * bpp];
        match desc.format {
            SSR_FMT_GRAY8 => gray.extend(row.iter().map(|&v| v as f32)),
            SSR_FMT_BGR32 => {
                for px in row.chunks_exact(4) {
                    gray.push(weights[0] * px[0] as f32 + weights[1] * px[1] as f32 + weights[2] * px[2] as f32);
                }
            }
            _ => {
                for px in row.chunks_exact(3) {
                    gray.push(weights[0] * px[0] as f32 + weights[1] * px[1] as f32 + weights[2] * px[2] as f32);
                }
            }
        }
    }
    Ok(gray)
}

/// Convert one borrowed frame to internal 3-channel BGR f32 (applying stride,
/// dropping Bgr32 padding, replicating Gray8, swapping Rgb24).
fn frame_to_bgr(desc: &SsrFrameDesc) -> Result<ImageF32, (i32, String)> {
    if desc.data.is_null() {
        return Err((SSR_INVALID_ARG, "frame data pointer is null".into()));
    }
    let bpp = bpp(desc.format)
        .ok_or_else(|| (SSR_INVALID_ARG, format!("unknown format {}", desc.format)))?;
    let (w, h) = (desc.width as usize, desc.height as usize);
    if w == 0 || h == 0 {
        return Err((SSR_INVALID_ARG, "frame dimensions are zero".into()));
    }
    let stride = desc.stride as usize;
    if stride < w * bpp {
        return Err((SSR_INVALID_ARG, "stride smaller than width*bpp".into()));
    }
    let required = stride
        .checked_mul(h - 1)
        .and_then(|v| v.checked_add(w * bpp))
        .ok_or_else(|| (SSR_INVALID_ARG, "frame size overflow".into()))?;
    let buf = unsafe { std::slice::from_raw_parts(desc.data, required) };
    let mut samples = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        let row = &buf[y * stride..y * stride + w * bpp];
        match desc.format {
            SSR_FMT_GRAY8 => {
                for &v in row {
                    samples.extend_from_slice(&[v as f32, v as f32, v as f32]);
                }
            }
            SSR_FMT_BGR32 => {
                for px in row.chunks_exact(4) {
                    samples.extend_from_slice(&[px[0] as f32, px[1] as f32, px[2] as f32]);
                }
            }
            SSR_FMT_RGB24 => {
                for px in row.chunks_exact(3) {
                    samples.extend_from_slice(&[px[2] as f32, px[1] as f32, px[0] as f32]);
                }
            }
            _ => {
                for px in row.chunks_exact(3) {
                    samples.extend_from_slice(&[px[0] as f32, px[1] as f32, px[2] as f32]);
                }
            }
        }
    }
    ImageF32::new(desc.width, desc.height, 3, samples)
        .map_err(|e| (SSR_INVALID_ARG, e.to_string()))
}

/// Stack frames into `out_pixels` (tight Bgr24, caller-allocated).
/// `progress_user` is passed through to the callback untouched.
/// `cancel_flag` (nullable) must point to a valid byte for the call
/// duration; any nonzero value requests cancellation (polled by a
/// watcher thread into an internal atomic).
#[no_mangle]
pub extern "C" fn ssr_stack(
    frames: *const SsrFrameDesc,
    frame_count: u32,
    params: *const SsrParams,
    out_pixels: *mut u8,
    out_capacity: u32,
    out_stats: *mut SsrStats,
    progress_cb: SsrProgressCallback,
    progress_user: *mut c_void,
    cancel_flag: *const u8,
) -> i32 {
    if frame_count < 2 {
        set_error("stacking requires at least two frames");
        return SSR_TOO_FEW_FRAMES;
    }
    if frames.is_null() {
        set_error("frames pointer is null");
        return SSR_INVALID_ARG;
    }
    if out_pixels.is_null() || out_capacity == 0 {
        set_error("output buffer is null or empty");
        return SSR_INVALID_ARG;
    }

    // Cancellation watcher: poll the caller byte into a local atomic.
    let cancel_flag_atomic = Arc::new(AtomicBool::new(false));
    let stop = Arc::new(AtomicBool::new(false));
    let watcher = if cancel_flag.is_null() {
        None
    } else {
        let flag = cancel_flag_atomic.clone();
        let stop_clone = stop.clone();
        let cancel_addr = cancel_flag as usize;
        Some(std::thread::spawn(move || {
            let cancel_ptr = cancel_addr as *const u8;
            while !stop_clone.load(Ordering::Relaxed) {
                let v = unsafe { std::ptr::read_volatile(cancel_ptr) };
                if v != 0 {
                    flag.store(true, Ordering::Relaxed);
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        }))
    };
    let cancel_ref = if cancel_flag.is_null() {
        None
    } else {
        Some(&*cancel_flag_atomic)
    };

    let work = std::panic::AssertUnwindSafe(|| -> Result<(Vec<u8>, SsrStats), (i32, String)> {
        let descs = unsafe { std::slice::from_raw_parts(frames, frame_count as usize) };
        let p: SsrParams = if params.is_null() {
            SsrParams::default()
        } else {
            unsafe { *params }
        };
        let min_size = if p.min_size == 0 { 32 } else { p.min_size };
        let gen_kernel = if p.gen_kernel == 0.0 { 0.4 } else { p.gen_kernel };
        let max_features = if p.max_features == 0 { 500 } else { p.max_features };
        let min_good = if p.min_good_matches == 0 {
            20
        } else {
            p.min_good_matches
        };
        let threshold = if p.ransac_threshold == 0.0 {
            3.0
        } else {
            p.ransac_threshold
        };
        let seed = if p.ransac_seed == 0 { 12345 } else { p.ransac_seed };
        if !gen_kernel.is_finite() || !threshold.is_finite() || threshold < 0.0 {
            return Err((SSR_INVALID_ARG, "invalid numeric parameter".into()));
        }

        // Validate descriptors only: frames stay borrowed and are
        // converted on the fly, one at a time, inside the pipeline.
        let first = &descs[0];
        let (fw, fh) = (first.width as usize, first.height as usize);
        if fw == 0 || fh == 0 {
            return Err((SSR_INVALID_ARG, "frame dimensions are zero".into()));
        }
        for (i, d) in descs.iter().enumerate() {
            if d.width != first.width || d.height != first.height {
                return Err((
                    SSR_DIMENSION_MISMATCH,
                    format!("frame {i} dimensions differ from frame 0"),
                ));
            }
            if d.data.is_null() {
                return Err((SSR_INVALID_ARG, format!("frame {i} data is null")));
            }
            let b = bpp(d.format)
                .ok_or_else(|| (SSR_INVALID_ARG, format!("frame {i} format unknown")))?;
            if !desc_stride_ok(d, b) {
                return Err((SSR_INVALID_ARG, format!("frame {i} stride too small")));
            }
        }
        let required_out = fw
            .checked_mul(fh)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| (SSR_INVALID_ARG, "image size overflow".into()))?;
        if required_out > out_capacity as usize {
            return Err((
                SSR_OUTPUT_TOO_SMALL,
                format!("output buffer too small: need {required_out}, have {out_capacity}"),
            ));
        }

        let user_usize = progress_user as usize;
        let progress = |p: Progress| {
            if let Some(cb) = progress_cb {
                let phase = match p.phase {
                    Phase::Aligning => 0,
                    Phase::BuildingPyramids => 1,
                    Phase::FusingBase => 2,
                    Phase::FusingLevels => 3,
                    Phase::Collapsing => 4,
                };
                let percent = if p.total == 0 {
                    0
                } else {
                    ((p.current as u64 * 100) / p.total as u64) as u32
                };
                let ev = SsrProgress {
                    phase,
                    current: p.current as u32,
                    total: p.total as u32,
                    percent: percent.min(100),
                };
                cb(user_usize as *mut c_void, &ev);
            }
        };

        let pyramid = PyramidParams {
            min_size,
            gen_kernel,
            kernel_size: 5,
            channel_order: ChannelOrder::Bgr,
            max_pixel_value: 255.0,
            premultiply_alpha: false,
        };
        let stack_params = StackParams {
            align_enabled: p.flags & SSR_FLAG_ALIGN != 0,
            align: AlignParams {
                channel_order: ChannelOrder::Bgr,
                max_features: max_features as usize,
                min_good_matches: min_good as usize,
                ransac_threshold: threshold,
                ransac_seed: seed,
                ..Default::default()
            },
            pyramid,
            depth_map: DepthMapParams {
                max_pixel_value: 255.0,
                ..Default::default()
            },
            algorithm: if p.flags & SSR_FLAG_DEPTH_MAP != 0 {
                FusionAlgorithm::DepthMap
            } else {
                FusionAlgorithm::PyramidHalo
            },
            tiled: p.flags & SSR_FLAG_TILED != 0,
            tile_size: 0,
            tile_margin: 0,
        };
        let get_gray = |i: usize| {
            desc_to_gray(&descs[i]).map_err(|_| Error::InvalidParameter("frame conversion"))
        };
        let result = if stack_params.tiled {
            // Sub-rectangle views of the borrowed descriptors: the
            // tiled engine asks for exactly the source pixels it
            // needs, so conversion touches only tile-sized parts.
            let get_image_rect = |i: usize, r: TileRect| {
                let d = &descs[i];
                let b = bpp(d.format).ok_or(Error::InvalidParameter("frame conversion"))?;
                let offset = (r.y as usize)
                    .checked_mul(d.stride as usize)
                    .and_then(|v| v.checked_add((r.x as usize) * b))
                    .ok_or(Error::InvalidParameter("frame conversion"))?;
                let sub = SsrFrameDesc {
                    data: unsafe { d.data.add(offset) },
                    width: r.width,
                    height: r.height,
                    stride: d.stride,
                    format: d.format,
                };
                frame_to_bgr(&sub).map_err(|_| Error::InvalidParameter("frame conversion"))
            };
            stack_borrowed_tiled(
                frame_count as usize,
                first.width,
                first.height,
                get_gray,
                get_image_rect,
                &stack_params,
                cancel_ref,
                Some(&progress),
            )
        } else {
            let get_image = |i: usize| {
                frame_to_bgr(&descs[i]).map_err(|_| Error::InvalidParameter("frame conversion"))
            };
            stack_borrowed(
                frame_count as usize,
                first.width,
                first.height,
                get_gray,
                get_image,
                &stack_params,
                cancel_ref,
                Some(&progress),
            )
        }
        .map_err(|e| (map_error(&e), e.to_string()))?;
        let image = result.image;
        let stats = SsrStats {
            frame_count,
            frames_used: result.frames_used as u32,
            reference_index: result.reference_index as u32,
            reserved: 0,
            align_ms: result.align_ms,
            fusion_ms: result.fusion_ms,
        };
        if image.channels != 3 {
            return Err((SSR_INTERNAL, "internal: output is not 3-channel".into()));
        }
        Ok((image.to_u8_vec(), stats))
    });

    let outcome = std::panic::catch_unwind(work);

    stop.store(true, Ordering::Relaxed);
    if let Some(handle) = watcher {
        let _ = handle.join();
    }

    match outcome {
        Ok(Ok((bytes, stats))) => {
            let out_slice =
                unsafe { std::slice::from_raw_parts_mut(out_pixels, bytes.len()) };
            out_slice.copy_from_slice(&bytes);
            if !out_stats.is_null() {
                unsafe { *out_stats = stats };
            }
            set_error(String::new());
            SSR_OK
        }
        Ok(Err((code, msg))) => {
            set_error(msg);
            code
        }
        Err(payload) => {
            set_error(format!(
                "internal panic caught at the FFI boundary: {}",
                panic_message(payload)
            ));
            SSR_INTERNAL
        }
    }
}

fn desc_stride_ok(desc: &SsrFrameDesc, bpp: usize) -> bool {
    (desc.stride as usize) >= (desc.width as usize) * bpp
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_is_040() {
        assert_eq!(ssr_version(), 0x0004_00);
    }

    #[test]
    fn panic_message_extracts_payload() {
        let r = std::panic::catch_unwind(|| panic!("boom-xyz"));
        assert!(panic_message(r.expect_err("must panic")).contains("boom-xyz"));
        let r2 = std::panic::catch_unwind(|| panic!("owned-{}", 42));
        assert!(panic_message(r2.expect_err("must panic")).contains("owned-42"));
    }

    #[test]
    fn null_frames_is_invalid_arg() {
        let mut out = vec![0u8; 64];
        let code = ssr_stack(
            std::ptr::null(),
            2,
            std::ptr::null(),
            out.as_mut_ptr(),
            out.len() as u32,
            std::ptr::null_mut(),
            None,
            std::ptr::null_mut(),
            std::ptr::null(),
        );
        assert_eq!(code, SSR_INVALID_ARG);
    }

    #[test]
    fn one_frame_is_too_few() {
        let mut out = vec![0u8; 64];
        let code = ssr_stack(
            std::ptr::null(),
            1,
            std::ptr::null(),
            out.as_mut_ptr(),
            out.len() as u32,
            std::ptr::null_mut(),
            None,
            std::ptr::null_mut(),
            std::ptr::null(),
        );
        assert_eq!(code, SSR_TOO_FEW_FRAMES);
    }

    #[test]
    fn direct_fusion_tiny_stack() {
        let (w, h) = (32u32, 24u32);
        let make = |seed: u8| -> Vec<u8> {
            (0..(w * h * 3) as usize)
                .map(|i| seed.wrapping_add((i % 251) as u8))
                .collect()
        };
        let f0 = make(10);
        let f1 = make(40);
        let descs = [
            SsrFrameDesc {
                data: f0.as_ptr(),
                width: w,
                height: h,
                stride: w * 3,
                format: SSR_FMT_BGR24,
            },
            SsrFrameDesc {
                data: f1.as_ptr(),
                width: w,
                height: h,
                stride: w * 3,
                format: SSR_FMT_BGR24,
            },
        ];
        let params = SsrParams {
            flags: 0, // direct fusion
            ..Default::default()
        };
        let mut out = vec![0u8; (w * h * 3) as usize];
        let mut stats = SsrStats::default();
        let code = ssr_stack(
            descs.as_ptr(),
            2,
            &params,
            out.as_mut_ptr(),
            out.len() as u32,
            &mut stats,
            None,
            std::ptr::null_mut(),
            std::ptr::null(),
        );
        assert_eq!(code, SSR_OK);
        assert_eq!(stats.frames_used, 2);
        assert!(out.iter().any(|&v| v != 0));
    }
}
