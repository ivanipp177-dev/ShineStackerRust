//! Pure-Rust EDF (focus stacking) core for nView-macro.
//!
//! Current scope: Laplacian pyramid fusion (upstream Shine Stacker,
//! LGPL-3.0) and rigid alignment (mirroring ShineStacker.Sharp's
//! RigidAligner gates/chain; simplified single-scale detector, SIFT
//! fallback not yet ported). See `docs/SHARP-MAPPING.md`.
//!
//! This crate has no external dependencies and no FFI exports yet.

pub mod align;
pub mod engine;
pub mod error;
pub mod ffi;
pub mod image;
pub mod pyramid;

pub use align::{
    align_chain, align_chain_transforms, align_chain_transforms_gray, detect_features,
    detect_features_multiscale, estimate_rigid, estimate_rigid_detailed,
    estimate_rigid_gray_detailed, estimate_similarity_ransac, match_cross_check,
    warp_affine_cubic_replicate_blur, AlignChainResult, AlignParams, ChainTransforms,
    Feature, PartialAffine, RigidEstimateInfo,
};
pub use engine::{stack_borrowed, stack_frames, FrameReport, FrameStatus, StackParams, StackResult};
pub use error::Error;
pub use image::ImageF32;
pub use pyramid::{
    pyramid_fusion, pyramid_fusion_streaming, pyramid_fusion_streaming_factory,
    pyramid_fusion_streaming_iter, ChannelOrder,
    Phase, Progress, PyramidParams,
};
