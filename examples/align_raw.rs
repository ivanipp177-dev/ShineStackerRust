//! Test harness: estimate rigid transform between two raw frames.
//!
//! Frames are headerless Bgr32 (4 bytes/px, padding dropped) or BGR
//! (3 bytes/px), detected by file size — same convention as fuse_raw.
//!
//! Usage:
//!   align_raw <width> <height> <reference.raw> <moving.raw>
//!
//! Prints the similarity transform mapping moving -> reference pixels
//! as: a b tx / c d ty, plus scale/rotation diagnostics.

use shine_stacker_rust::align::{estimate_rigid, AlignParams};
use shine_stacker_rust::ImageF32;
use std::env;
use std::fs;
use std::process::ExitCode;

fn load(path: &str, width: u32, height: u32) -> Result<ImageF32, String> {
    let bytes = fs::read(path).map_err(|e| format!("cannot read {path}: {e}"))?;
    let pixels = (width * height) as usize;
    let bpp = match bytes.len() {
        n if n == pixels * 4 => 4,
        n if n == pixels * 3 => 3,
        n => return Err(format!("{path}: unexpected size {n}")),
    };
    let mut samples = Vec::with_capacity(pixels * 3);
    for px in bytes.chunks_exact(bpp) {
        samples.extend_from_slice(&px[..3]);
    }
    ImageF32::from_u8_slice(width, height, 3, &samples).map_err(|e| format!("{path}: {e}"))
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() != 4 {
        eprintln!("usage: align_raw <width> <height> <reference.raw> <moving.raw>");
        return ExitCode::FAILURE;
    }
    let width: u32 = args[0].parse().unwrap_or_else(|_| std::process::exit(2));
    let height: u32 = args[1].parse().unwrap_or_else(|_| std::process::exit(2));
    let reference = match load(&args[2], width, height) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let moving = match load(&args[3], width, height) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    match estimate_rigid(&reference, &moving, &AlignParams::default()) {
        Some(m) => {
            println!("{:.6} {:.6} {:.4}", m.a, m.b, m.tx);
            println!("{:.6} {:.6} {:.4}", m.c, m.d, m.ty);
            eprintln!(
                "scale={:.4} rotation_deg={:.3}",
                m.scale_x(),
                m.rotation_degrees()
            );
            ExitCode::SUCCESS
        }
        None => {
            eprintln!("error: rigid estimation failed / not acceptable");
            ExitCode::FAILURE
        }
    }
}
