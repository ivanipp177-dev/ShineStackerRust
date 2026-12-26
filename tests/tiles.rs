//! Tiled fusion (production mode for large frames): tiled results must
//! stay close to the untiled results for both algorithms, with and
//! without alignment, and the public auto-geometry helpers must map
//! frame sizes to the documented tile sizes.

use shine_stacker_rust::align::warp_affine_cubic_replicate_blur;
use shine_stacker_rust::ffi::{
    ssr_stack, SsrFrameDesc, SsrParams, SsrStats, SSR_FLAG_TILED,
};
use shine_stacker_rust::{
    auto_tile_margin, auto_tile_size, stack_borrowed_tiled, stack_frames, ChannelOrder,
    DepthMapParams, FusionAlgorithm, ImageF32, PartialAffine, PyramidParams, StackParams,
};

fn next_rand(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 40) & 0xff) as f32
}

/// 3-channel synthetic frames: blocky texture, its inversion, and a
/// smooth diagonal gradient — different local energies per region, so
/// fusion selection actually has something to decide.
fn synth_frames(w: u32, h: u32) -> Vec<ImageF32> {
    let mut state = 4242u64;
    let bw = (w / 8).max(1) as usize;
    let blocks: Vec<f32> = (0..(bw * ((h / 8).max(1) as usize)))
        .map(|_| next_rand(&mut state))
        .collect();
    let make = |kind: u32| {
        let mut data = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h as usize {
            for x in 0..w as usize {
                let b = blocks[(y / 8) * bw + x / 8];
                let (r, g, bl) = match kind {
                    0 => (b, (b * 0.7 + 20.0).min(255.0), 255.0 - b * 0.5),
                    1 => (255.0 - b, b * 0.8, (b * 0.3 + 40.0).min(255.0)),
                    _ => {
                        let grad = ((x + y) as f32 * 255.0) / ((w + h) as f32);
                        (grad, 255.0 - grad * 0.6, grad * 0.4 + 30.0)
                    }
                };
                data.extend_from_slice(&[bl, g, r]);
            }
        }
        ImageF32 {
            width: w,
            height: h,
            channels: 3,
            data,
        }
    };
    vec![make(0), make(1), make(2)]
}

fn diff_metrics(a: &ImageF32, b: &ImageF32) -> (f64, f64, f64) {
    assert_eq!(a.width, b.width);
    assert_eq!(a.height, b.height);
    assert_eq!(a.data.len(), b.data.len());
    let mut hist = vec![0u64; 256];
    let (mut sum, mut sum_sq) = (0.0f64, 0.0f64);
    for (x, y) in a.data.iter().zip(b.data.iter()) {
        let d = (x - y).abs();
        sum += d as f64;
        sum_sq += (d as f64) * (d as f64);
        hist[d.round().clamp(0.0, 255.0) as usize] += 1;
    }
    let n = a.data.len() as f64;
    let mut cum = 0u64;
    let total = a.data.len() as u64;
    let mut p95 = 255.0f64;
    for (v, c) in hist.iter().enumerate() {
        cum += c;
        if cum as f64 >= 0.95 * total as f64 {
            p95 = v as f64;
            break;
        }
    }
    (sum / n, (sum_sq / n).sqrt(), p95)
}

fn base_params(algorithm: FusionAlgorithm) -> StackParams {
    StackParams {
        align_enabled: false,
        algorithm,
        pyramid: PyramidParams {
            max_pixel_value: 255.0,
            channel_order: ChannelOrder::Bgr,
            ..Default::default()
        },
        depth_map: DepthMapParams {
            max_pixel_value: 255.0,
            channel_order: ChannelOrder::Bgr,
            ..Default::default()
        },
        ..Default::default()
    }
}

#[test]
fn auto_geometry_matches_documented_sizes() {
    // Single tile for small frames, 1024 up to 4096 long side, 2048 above.
    assert_eq!(auto_tile_size(800, 600), 800);
    assert_eq!(auto_tile_size(1920, 1080), 1920);
    assert_eq!(auto_tile_size(3840, 2160), 1024);
    assert_eq!(auto_tile_size(5472, 3648), 2048); // ~20 MP
    assert_eq!(auto_tile_size(8000, 6000), 2048);
    assert_eq!(auto_tile_margin(2048), 256);
    assert_eq!(auto_tile_margin(1024), 128);
    assert_eq!(auto_tile_margin(512), 64);
}

#[test]
fn tiled_pyramid_matches_untiled() {
    let frames = synth_frames(160, 120);
    let mut untiled = base_params(FusionAlgorithm::PyramidHalo);
    untiled.tiled = false;
    let mut tiled = untiled.clone();
    tiled.tiled = true;
    tiled.tile_size = 48;
    tiled.tile_margin = 16;

    let a = stack_frames(&frames, &untiled, None, None).expect("untiled");
    let b = stack_frames(&frames, &tiled, None, None).expect("tiled");
    let (mean, rms, p95) = diff_metrics(&a.image, &b.image);
    println!("pyramid tiled-vs-untiled: mean={mean:.4} rms={rms:.4} p95={p95:.1}");
    assert!(mean < 1.0, "mean abs diff {mean}");
    assert!(p95 <= 6.0, "p95 abs diff {p95}");
}

#[test]
fn tiled_depth_map_matches_untiled() {
    let frames = synth_frames(160, 120);
    let mut untiled = base_params(FusionAlgorithm::DepthMap);
    untiled.tiled = false;
    let mut tiled = untiled.clone();
    tiled.tiled = true;
    tiled.tile_size = 48;
    tiled.tile_margin = 16;

    let a = stack_frames(&frames, &untiled, None, None).expect("untiled");
    let b = stack_frames(&frames, &tiled, None, None).expect("tiled");
    let (mean, rms, p95) = diff_metrics(&a.image, &b.image);
    println!("depth_map tiled-vs-untiled: mean={mean:.4} rms={rms:.4} p95={p95:.1}");
    assert!(mean < 1.0, "mean abs diff {mean}");
    assert!(p95 <= 6.0, "p95 abs diff {p95}");
}

#[test]
fn single_tile_matches_untiled_tightly() {
    let frames = synth_frames(96, 64);
    let untiled = base_params(FusionAlgorithm::PyramidHalo);
    let mut tiled = untiled.clone();
    tiled.tiled = true;
    tiled.tile_size = 4096; // one tile covers the whole frame

    let a = stack_frames(&frames, &untiled, None, None).expect("untiled");
    let b = stack_frames(&frames, &tiled, None, None).expect("tiled");
    let (mean, _, _) = diff_metrics(&a.image, &b.image);
    println!("single-tile mean={mean:.6}");
    assert!(mean < 0.05, "single tile must reproduce untiled, mean {mean}");
}

#[test]
fn tiled_with_alignment_matches_untiled() {
    // Blocky texture + known shifts (mirrors the engine unit test).
    let (w, h) = (160u32, 120u32);
    let mut state = 99u64;
    let bw = (w / 8) as usize;
    let blocks: Vec<f32> = (0..bw * (h as usize / 8))
        .map(|_| next_rand(&mut state))
        .collect();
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
    let f1 = warp_affine_cubic_replicate_blur(&base, &shift(6.0, 3.0)).expect("warp");
    let f2 = warp_affine_cubic_replicate_blur(&base, &shift(-5.0, 2.0)).expect("warp");
    let frames = vec![f1, base, f2];

    let untiled = StackParams {
        pyramid: PyramidParams {
            max_pixel_value: 255.0,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut tiled = untiled.clone();
    tiled.tiled = true;
    tiled.tile_size = 48;
    tiled.tile_margin = 16;

    let a = stack_frames(&frames, &untiled, None, None).expect("untiled");
    let b = stack_frames(&frames, &tiled, None, None).expect("tiled");
    assert_eq!(b.frames_used, 3);
    let (mean, rms, p95) = diff_metrics(&a.image, &b.image);
    println!("aligned tiled-vs-untiled: mean={mean:.4} rms={rms:.4} p95={p95:.1}");
    assert!(mean < 1.5, "mean abs diff {mean}");
    assert!(p95 <= 8.0, "p95 abs diff {p95}");
}

fn gray_of(img: &ImageF32) -> Vec<f32> {
    if img.channels == 1 {
        return img.data.clone();
    }
    img.data
        .chunks_exact(img.channels as usize)
        .map(|px| 0.114 * px[0] + 0.587 * px[1] + 0.299 * px[2])
        .collect()
}

#[test]
fn borrowed_rect_provider_path() {
    let frames = synth_frames(128, 96);
    let mut params = base_params(FusionAlgorithm::PyramidHalo);
    params.tile_size = 40;
    params.tile_margin = 12;
    let result = stack_borrowed_tiled(
        frames.len(),
        128,
        96,
        |i| Ok(gray_of(&frames[i])),
        |i, r| frames[i].crop(r.x, r.y, r.width, r.height),
        &params,
        None,
        None,
    )
    .expect("tiled borrowed");
    assert_eq!(result.frames_used, frames.len());
    assert_eq!(result.image.width, 128);
    assert_eq!(result.image.height, 96);
}

#[test]
fn tiny_tile_size_is_rejected() {
    let frames = synth_frames(64, 48);
    let mut params = base_params(FusionAlgorithm::PyramidHalo);
    params.tiled = true;
    params.tile_size = 8;
    let err = match stack_frames(&frames, &params, None, None) {
        Ok(_) => panic!("must reject tile_size < 16"),
        Err(e) => e,
    };
    assert!(err.to_string().contains("tile_size"), "unexpected error: {err}");
}

#[test]
fn ffi_tiled_flag_matches_untiled() {
    // Two small Bgr24 frames (top half textured, bottom gradient-swapped).
    let (w, h) = (80u32, 56u32);
    let make = |swap: bool| -> Vec<u8> {
        let mut v = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                let checker = ((x / 6) + (y / 6)) % 2 == 0;
                let base: u8 = if checker { 190 } else { 70 };
                let (b, g, r) = if swap {
                    (255 - base, base, 120)
                } else {
                    (base, 120, 255 - base)
                };
                v.extend_from_slice(&[b, g, r]);
            }
        }
        v
    };
    let f0 = make(false);
    let f1 = make(true);
    let descs = [
        SsrFrameDesc {
            data: f0.as_ptr(),
            width: w,
            height: h,
            stride: w * 3,
            format: 1,
        },
        SsrFrameDesc {
            data: f1.as_ptr(),
            width: w,
            height: h,
            stride: w * 3,
            format: 1,
        },
    ];
    let run = |flags: u32| -> (i32, Vec<u8>, SsrStats) {
        let mut out = vec![0u8; (w * h * 3) as usize];
        let mut stats = SsrStats::default();
        let parms = SsrParams {
            flags,
            ..SsrParams::default()
        };
        let code = ssr_stack(
            descs.as_ptr(),
            2,
            &parms,
            out.as_mut_ptr(),
            out.len() as u32,
            &mut stats,
            None,
            std::ptr::null_mut(),
            std::ptr::null(),
        );
        (code, out, stats)
    };
    let (code_a, out_a, _) = run(0);
    let (code_b, out_b, stats_b) = run(SSR_FLAG_TILED);
    assert_eq!(code_a, 0);
    assert_eq!(code_b, 0);
    assert_eq!(stats_b.frame_count, 2);
    let mut sum = 0f64;
    for (x, y) in out_a.iter().zip(out_b.iter()) {
        sum += (*x as f64 - *y as f64).abs();
    }
    let mean = sum / out_a.len() as f64;
    println!("ffi tiled mean abs diff vs untiled: {mean:.4}");
    assert!(mean < 1.0, "ffi tiled mean {mean}");
}

#[test]
fn ffi_tiled_multitile_frame() {
    // Long side > 2048 forces auto_tile_size = 1024, i.e. several
    // tiles across the width: exercises sub-rectangle descriptor
    // views (pointer offsets) in the FFI tiled branch.
    let (w, h) = (2100u32, 64u32);
    let make = |phase: u32| -> Vec<u8> {
        let mut v = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                let checker = ((x / 8) + (y / 8) + phase) % 2 == 0;
                let base: u8 = if checker { 185 } else { 75 };
                v.extend_from_slice(&[base, 255 - base, (x % 251) as u8]);
            }
        }
        v
    };
    let f0 = make(0);
    let f1 = make(1);
    let descs = [
        SsrFrameDesc {
            data: f0.as_ptr(),
            width: w,
            height: h,
            stride: w * 3,
            format: 1,
        },
        SsrFrameDesc {
            data: f1.as_ptr(),
            width: w,
            height: h,
            stride: w * 3,
            format: 1,
        },
    ];
    let run = |flags: u32| -> (i32, Vec<u8>) {
        let mut out = vec![0u8; (w * h * 3) as usize];
        let mut stats = SsrStats::default();
        let parms = SsrParams {
            flags,
            ..SsrParams::default()
        };
        let code = ssr_stack(
            descs.as_ptr(),
            2,
            &parms,
            out.as_mut_ptr(),
            out.len() as u32,
            &mut stats,
            None,
            std::ptr::null_mut(),
            std::ptr::null(),
        );
        (code, out)
    };
    let (code_a, out_a) = run(0);
    let (code_b, out_b) = run(SSR_FLAG_TILED);
    assert_eq!(code_a, 0);
    assert_eq!(code_b, 0);
    let mut sum = 0f64;
    let mut maxd = 0f64;
    for (x, y) in out_a.iter().zip(out_b.iter()) {
        let d = (*x as f64 - *y as f64).abs();
        sum += d;
        maxd = maxd.max(d);
    }
    let mean = sum / out_a.len() as f64;
    println!("ffi multitile: mean={mean:.4} max={maxd:.1}");
    assert!(mean < 1.0, "ffi multitile mean {mean}");
}
