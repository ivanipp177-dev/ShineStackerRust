//! Pure-Rust EDF (focus stacking) core for nView-macro.
//!
//! Scope: two fusion algorithms over chained rigid alignment —
//! Sharp-style streaming Laplacian pyramid fusion with halo support
//! ([`pyramid`]) and upstream depth-map stacking ([`depth_map`]) —
//! plus the native-DLL C ABI in [`ffi`] (see `docs/NATIVE_DLL.md`).
//! Alignment mirrors ShineStacker.Sharp's RigidAligner gates/chain
//! with a simplified detector (SIFT fallback not yet ported).
//! See `docs/SHARP-MAPPING.md`.
//!
//! This crate has no external dependencies.

pub mod align;
pub mod depth_map;
pub mod engine;
pub mod error;
pub mod ffi;
pub mod image;
pub mod pyramid;

pub use align::{
    align_chain, align_chain_transforms, align_chain_transforms_gray, detect_features,
    detect_features_multiscale, estimate_rigid, estimate_rigid_detailed,
    estimate_rigid_gray_detailed, estimate_similarity_ransac, match_cross_check,
    warp_affine_cubic_replicate_blur, warp_affine_cubic_replicate_blur_to, AlignChainResult,
    AlignParams, ChainTransforms,
    Feature, PartialAffine, RigidEstimateInfo,
};
pub use depth_map::{
    depth_map_fusion, depth_map_fusion_factory, DepthEnergy, DepthMapKind, DepthMapParams,
};
pub use engine::{
    auto_tile_margin, auto_tile_size, stack_borrowed, stack_borrowed_tiled, stack_frames,
    FrameReport, FrameStatus, FusionAlgorithm, StackParams, StackResult, TileRect,
};
pub use error::Error;
pub use image::ImageF32;
pub use pyramid::{
    pyramid_fusion, pyramid_fusion_streaming, pyramid_fusion_streaming_factory,
    pyramid_fusion_streaming_iter, ChannelOrder,
    Phase, Progress, PyramidParams,
};
