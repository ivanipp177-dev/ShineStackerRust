//! Tests for the depth-map fusion path (upstream `depth_map.py` port).

use std::sync::atomic::AtomicBool;

use shine_stacker_rust::depth_map::depth_map_fusion;
use shine_stacker_rust::{
    ChannelOrder, DepthEnergy, DepthMapKind, DepthMapParams, Error, ImageF32,
};

fn params8() -> DepthMapParams {
    DepthMapParams {
        max_pixel_value: 255.0,
        channel_order: ChannelOrder::Rgb,
        ..Default::default()
    }
}

/// Two frames: `left_sharp` selects which half carries a checkerboard,
/// the other half is flat gray.
fn halves(w: u32, h: u32, left_sharp: bool) -> ImageF32 {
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
}

fn mean_abs_diff(a: &ImageF32, b: &ImageF32, x0: usize, x1: usize) -> f64 {
    let mut sum = 0.0f64;
    let mut n = 0usize;
    for y in 0..a.height as usize {
        for x in x0..x1 {
            for c in 0..3 {
                sum += (a.data[a.index(x, y, c)] - b.data[b.index(x, y, c)]).abs() as f64;
                n += 1;
            }
        }
    }
    sum / n as f64
}

#[test]
fn depth_map_picks_sharp_half_from_each_frame() {
    let (w, h) = (128u32, 96u32);
    let a = halves(w, h, true);
    let b = halves(w, h, false);
    let out = depth_map_fusion(&[a.clone(), b.clone()], &params8(), None, None).expect("fuse");
    let half = w as usize / 2;
    assert!(
        mean_abs_diff(&out, &a, 8, half - 8) < 25.0,
        "left half should come from A: {}",
        mean_abs_diff(&out, &a, 8, half - 8)
    );
    assert!(
        mean_abs_diff(&out, &b, half + 8, w as usize - 8) < 25.0,
        "right half should come from B: {}",
        mean_abs_diff(&out, &b, half + 8, w as usize - 8)
    );
}

#[test]
fn depth_map_average_and_softmax_variants() {
    let (w, h) = (96u32, 64u32);
    let frames = [halves(w, h, true), halves(w, h, false)];

    let avg = DepthMapParams {
        map_type: DepthMapKind::Average,
        ..params8()
    };
    let out = depth_map_fusion(&frames, &avg, None, None).expect("average");
    let half = w as usize / 2;
    assert!(mean_abs_diff(&out, &frames[0], 8, half - 8) < 35.0);
    assert!(mean_abs_diff(&out, &frames[1], half + 8, w as usize - 8) < 35.0);

    let soft = DepthMapParams {
        temperature: 10.0,
        ..params8()
    };
    let out = depth_map_fusion(&frames, &soft, None, None).expect("softmax");
    assert_eq!((out.width, out.height), (w, h));
}

#[test]
fn depth_map_all_energies_smoke() {
    let (w, h) = (64u32, 48u32);
    let frames = [halves(w, h, true), halves(w, h, false)];
    for energy in [
        DepthEnergy::Laplacian,
        DepthEnergy::Sobel,
        DepthEnergy::ModifiedLaplacian,
        DepthEnergy::Variance,
        DepthEnergy::Tenengrad,
    ] {
        let params = DepthMapParams {
            energy,
            ..params8()
        };
        let out = depth_map_fusion(&frames, &params, None, None)
            .unwrap_or_else(|e| panic!("energy {energy:?}: {e}"));
        assert_eq!((out.width, out.height, out.channels), (w, h, 3));
        assert!(out.data.iter().all(|v| v.is_finite() && (0.0..=255.0).contains(v)));
    }
}

#[test]
fn depth_map_weight_power_and_single_frame() {
    let (w, h) = (64u32, 48u32);
    let frames = [halves(w, h, true), halves(w, h, false)];
    let params = DepthMapParams {
        weight_power: 2.0,
        ..params8()
    };
    let out = depth_map_fusion(&frames, &params, None, None).expect("powered");
    assert_eq!((out.width, out.height), (w, h));

    let single = depth_map_fusion(&frames[..1], &params8(), None, None).expect("single");
    let max_diff = single
        .data
        .iter()
        .zip(&frames[0].data)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 1.0, "single frame should pass through, diff {max_diff}");
}

#[test]
fn depth_map_errors_and_cancel() {
    let (w, h) = (32u32, 24u32);
    let frames = [halves(w, h, true), halves(w, h, false)];
    assert!(matches!(
        depth_map_fusion(&[], &params8(), None, None),
        Err(Error::EmptyInput)
    ));

    let mut mismatch = frames[1].clone();
    mismatch.width += 1;
    mismatch.data.resize((w as usize + 1) * h as usize * 3, 0.0);
    let bad = [frames[0].clone(), mismatch];
    assert!(matches!(
        depth_map_fusion(&bad, &params8(), None, None),
        Err(Error::DimensionMismatch { index: 1 })
    ));

    let params = DepthMapParams {
        kernel_size: 4,
        ..params8()
    };
    assert!(matches!(
        depth_map_fusion(&frames, &params, None, None),
        Err(Error::InvalidParameter(_))
    ));

    let cancel = AtomicBool::new(true);
    assert!(matches!(
        depth_map_fusion(&frames, &params8(), Some(&cancel), None),
        Err(Error::Cancelled)
    ));
}
