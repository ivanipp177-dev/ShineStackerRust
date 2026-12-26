//! Test harness: fuse a stack of raw frames with pyramid fusion.
//!
//! Input frames are headerless raw buffers, either 4 bytes/pixel
//! (Bgr32 layout: B, G, R, padding — the padding byte of the sample
//! stacks is 0 and is dropped, it is NOT alpha) or 3 bytes/pixel
//! (B, G, R). Detection is by file size. Output is interleaved
//! 3-channel u8 in the same channel order as the input.
//!
//! Usage:
//!   fuse_raw [--rgb] <width> <height> <output.raw> <frame1> [frame2 ...]
//!
//! Example (sample stack in this repo):
//!   cargo run --release --example fuse_raw -- 1920 1080 /tmp/out.raw \
//!       samples/EDF_20261226_122012_545/frame_*.raw

use shine_stacker_rust::pyramid::{pyramid_fusion, ChannelOrder, PyramidParams};
use shine_stacker_rust::ImageF32;
use std::env;
use std::fs;
use std::process::ExitCode;
use std::time::Instant;

fn load_frame(path: &str, width: u32, height: u32) -> Result<ImageF32, String> {
    let bytes = fs::read(path).map_err(|e| format!("cannot read {path}: {e}"))?;
    let pixels = (width * height) as usize;
    let bpp = match bytes.len() {
        n if n == pixels * 4 => 4usize, // Bgr32: drop the padding byte
        n if n == pixels * 3 => 3usize,
        n => {
            return Err(format!(
                "{path}: unexpected size {n} bytes, expected {} (4bpp) or {} (3bpp)",
                pixels * 4,
                pixels * 3
            ))
        }
    };
    let mut samples = Vec::with_capacity(pixels * 3);
    for px in bytes.chunks_exact(bpp) {
        samples.extend_from_slice(&px[..3]);
    }
    ImageF32::from_u8_slice(width, height, 3, &samples)
        .map_err(|e| format!("{path}: {e}"))
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let (rgb, rest): (bool, Vec<&String>) = match args.first().map(String::as_str) {
        Some("--rgb") => (true, args.iter().skip(1).collect()),
        _ => (false, args.iter().collect()),
    };
    if rest.len() < 4 {
        eprintln!(
            "usage: fuse_raw [--rgb] <width> <height> <output.raw> <frame1> [frame2 ...]"
        );
        return ExitCode::FAILURE;
    }
    let width: u32 = rest[0].parse().unwrap_or_else(|_| {
        eprintln!("invalid width: {}", rest[0]);
        std::process::exit(2);
    });
    let height: u32 = rest[1].parse().unwrap_or_else(|_| {
        eprintln!("invalid height: {}", rest[1]);
        std::process::exit(2);
    });
    let out_path = rest[2].as_str();
    let frame_paths = &rest[3..];

    let started = Instant::now();
    let mut frames = Vec::with_capacity(frame_paths.len());
    for path in frame_paths {
        match load_frame(path, width, height) {
            Ok(img) => frames.push(img),
            Err(msg) => {
                eprintln!("error: {msg}");
                return ExitCode::FAILURE;
            }
        }
    }
    eprintln!("loaded {} frames {}x{} in {:?}", frames.len(), width, height, started.elapsed());

    let params = PyramidParams {
        max_pixel_value: 255.0,
        channel_order: if rgb {
            ChannelOrder::Rgb
        } else {
            ChannelOrder::Bgr
        },
        ..Default::default()
    };
    let progress = |p: shine_stacker_rust::Progress| {
        eprintln!("  {:?}: {}/{}", p.phase, p.current, p.total);
    };
    match pyramid_fusion(&frames, &params, None, Some(&progress)) {
        Ok(fused) => {
            eprintln!("fusion done in {:?}", started.elapsed());
            if let Err(e) = fs::write(out_path, fused.to_u8_vec()) {
                eprintln!("error: cannot write {out_path}: {e}");
                return ExitCode::FAILURE;
            }
            eprintln!("wrote {out_path}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: fusion failed: {e}");
            ExitCode::FAILURE
        }
    }
}
