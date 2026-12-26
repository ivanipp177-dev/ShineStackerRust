//! Tests for the streaming (Sharp halo) pyramid fusion path.

use shine_stacker_rust::pyramid::pyramid_fusion_streaming;
use shine_stacker_rust::{ChannelOrder, ImageF32, PyramidParams};

fn params8() -> PyramidParams {
    PyramidParams {
        max_pixel_value: 255.0,
        channel_order: ChannelOrder::Rgb,
        ..Default::default()
    }
}

#[test]
fn streaming_single_frame_is_identity() {
    let (w, h) = (37u32, 23u32);
    let mut state = 42u64;
    let mut data = Vec::with_capacity((w * h * 3) as usize);
    for i in 0..(w * h * 3) {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        let v = ((state >> 16) % 1000) as f32 / 1000.0;
        let base = ((i as f32) * 0.001).sin() * 0.5 + 0.5;
        data.push(((base * 0.7 + v * 0.3) * 255.0).clamp(0.0, 255.0));
    }
    let frame = ImageF32 {
        width: w,
        height: h,
        channels: 3,
        data,
    };
    let out = pyramid_fusion_streaming(&[frame.clone()], &params8(), None, None).expect("stream");
    let max_diff = out
        .data
        .iter()
        .zip(&frame.data)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 0.05, "identity diff {max_diff}");
}

#[test]
fn streaming_picks_sharp_half_from_each_frame() {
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
    let out = pyramid_fusion_streaming(&[a.clone(), b.clone()], &params8(), None, None)
        .expect("stream");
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
    let half = w as usize / 2;
    assert!(mean_abs_diff(&a, 4, half - 4) < 25.0);
    assert!(mean_abs_diff(&b, half + 4, w as usize - 4) < 25.0);
}
