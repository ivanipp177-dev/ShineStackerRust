//! Synthetic tests for the pyramid fusion port.
//! Real-stack parity tests against ShineStacker.Sharp follow once test
//! frames and the Sharp frame format are available (see docs/TEST_FRAMES.md).

use shine_stacker_rust::pyramid::pyramid_fusion;
use shine_stacker_rust::{ChannelOrder, Error, ImageF32, PyramidParams};
use std::sync::atomic::AtomicBool;

fn params8() -> PyramidParams {
    PyramidParams {
        max_pixel_value: 255.0,
        channel_order: ChannelOrder::Rgb,
        ..Default::default()
    }
}

/// Deterministic pseudo-random-ish pattern (no external crates).
fn pattern_image(w: u32, h: u32, scale: f32, seed: u32) -> ImageF32 {
    let mut data = Vec::with_capacity((w * h * 3) as usize);
    let mut state = seed;
    for i in 0..(w * h * 3) {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        let v = ((state >> 16) % 1000) as f32 / 1000.0;
        // Smooth-ish variation plus per-sample detail, scaled to 0..=scale.
        let base = ((i as f32) * 0.001).sin() * 0.5 + 0.5;
        data.push(((base * 0.7 + v * 0.3) * scale).clamp(0.0, scale));
    }
    ImageF32 {
        width: w,
        height: h,
        channels: 3,
        data,
    }
}

#[test]
fn single_frame_is_identity() {
    // Odd dimensions on purpose: exercises crop logic in expand/collapse.
    let frame = pattern_image(37, 23, 255.0, 42);
    let out = pyramid_fusion(&[frame.clone()], &params8(), None, None).expect("fusion");
    assert_eq!(out.width, 37);
    assert_eq!(out.height, 23);
    let max_diff = out
        .data
        .iter()
        .zip(&frame.data)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 0.05, "single-frame identity diff too large: {max_diff}");
}

#[test]
fn fusion_picks_sharp_half_from_each_frame() {
    // Frame A: checkerboard (sharp) on the left, flat on the right.
    // Frame B: flat on the left, checkerboard on the right.
    // Fused result must take the checkerboard from the sharp side.
    let (w, h) = (64u32, 48u32);
    let make = |left_sharp: bool| -> ImageF32 {
        let mut data = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                let sharp_side = (x < w / 2) == left_sharp;
                let v = if sharp_side {
                    if (x + y) % 2 == 0 { 240.0 } else { 20.0 }
                } else {
                    130.0
                };
                data.extend_from_slice(&[v, v, v]);
            }
        }
        ImageF32 {
            width: w,
            height: h,
            channels: 3,
            data,
        }
    };
    let a = make(true);
    let b = make(false);
    let out = pyramid_fusion(&[a.clone(), b.clone()], &params8(), None, None).expect("fusion");

    let mean_abs_diff = |img: &ImageF32, x0: usize, x1: usize| -> f64 {
        let mut sum = 0.0f64;
        let mut n = 0usize;
        for y in 0..h as usize {
            for x in x0..x1 {
                for c in 0..3 {
                    let idx = out.index(x, y, c);
                    sum += (out.data[idx] - img.data[idx]).abs() as f64;
                    n += 1;
                }
            }
        }
        sum / n as f64
    };
    let left_w = w as usize / 2;
    // Interior strips only: pyramid fusion has transition zones at edges.
    let diff_left_to_a = mean_abs_diff(&a, 4, left_w - 4);
    let diff_right_to_b = mean_abs_diff(&b, left_w + 4, w as usize - 4);
    assert!(
        diff_left_to_a < 25.0,
        "left half should come from frame A, mean diff {diff_left_to_a}"
    );
    assert!(
        diff_right_to_b < 25.0,
        "right half should come from frame B, mean diff {diff_right_to_b}"
    );
}

#[test]
fn dimension_mismatch_is_error() {
    let a = pattern_image(16, 16, 255.0, 1);
    let b = pattern_image(16, 8, 255.0, 2);
    let err = pyramid_fusion(&[a, b], &params8(), None, None).unwrap_err();
    assert_eq!(err, Error::DimensionMismatch { index: 1 });
}

#[test]
fn empty_input_is_error() {
    let err = pyramid_fusion(&[], &params8(), None, None).unwrap_err();
    assert_eq!(err, Error::EmptyInput);
}

#[test]
fn pre_cancelled_is_error_not_panic() {
    let flag = AtomicBool::new(true);
    let frame = pattern_image(32, 32, 255.0, 7);
    let err = pyramid_fusion(&[frame], &params8(), Some(&flag), None).unwrap_err();
    assert_eq!(err, Error::Cancelled);
}

#[test]
fn u16_roundtrip_via_helpers() {
    let samples: Vec<u16> = (0..(8 * 8 * 3)).map(|i| (i * 257 % 65536) as u16).collect();
    let img = ImageF32::from_u16_slice(8, 8, 3, &samples).expect("from u16");
    let back = img.to_u16_vec();
    assert_eq!(back, samples);
}

#[test]
fn progress_is_reported() {
    use shine_stacker_rust::Phase;
    use std::sync::Mutex;

    let seen = Mutex::new(Vec::new());
    let cb = |p: shine_stacker_rust::Progress| seen.lock().unwrap().push(p.phase);
    let frame = pattern_image(64, 64, 255.0, 9);
    let _ = pyramid_fusion(&[frame], &params8(), None, Some(&cb)).expect("fusion");
    let phases = seen.lock().unwrap();
    assert!(phases.contains(&Phase::BuildingPyramids));
    assert!(phases.contains(&Phase::FusingBase));
}
