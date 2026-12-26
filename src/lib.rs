//! Pure-Rust EDF (focus stacking) core for nView-macro.
//!
//! Current scope (MVP step 1): Laplacian pyramid fusion ported from
//! upstream Shine Stacker (LGPL-3.0, see `PROVENANCE.md`). Alignment
//! (ORB/SIFT + rigid estimation) is intentionally not included yet —
//! it needs parity validation against `ShineStacker.Sharp` on real
//! frame stacks before any FFI surface is defined.
//!
//! This crate has no external dependencies and no FFI exports yet.

pub mod error;
pub mod image;
pub mod pyramid;

pub use error::Error;
pub use image::ImageF32;
pub use pyramid::{pyramid_fusion, ChannelOrder, Phase, Progress, PyramidParams};
