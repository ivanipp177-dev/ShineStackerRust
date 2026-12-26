//! Error type for the pure-Rust EDF core.
//!
//! The FFI boundary (once the .NET integration format is chosen) is expected
//! to map these variants onto stable numeric codes; keep the variants
//! explicit and add new ones rather than overloading existing ones.

use std::fmt;

/// Errors reported by image construction and pyramid fusion.
#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// No input frames were supplied.
    EmptyInput,
    /// A frame does not match the dimensions/channel count of frame 0.
    DimensionMismatch { index: usize },
    /// Buffer length does not match width * height * channels.
    SizeMismatch {
        expected: usize,
        actual: usize,
    },
    /// Only 1, 3 or 4 channels are supported by the fusion core.
    UnsupportedChannels(u8),
    /// A parameter value is outside the supported range.
    InvalidParameter(&'static str),
    /// The caller cancelled the operation via the cancellation flag.
    Cancelled,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::EmptyInput => write!(f, "no input frames"),
            Error::DimensionMismatch { index } => {
                write!(f, "frame {index} dimensions/channels differ from frame 0")
            }
            Error::SizeMismatch { expected, actual } => {
                write!(f, "buffer size mismatch: expected {expected}, got {actual}")
            }
            Error::UnsupportedChannels(ch) => {
                write!(f, "unsupported channel count: {ch} (expected 1, 3 or 4)")
            }
            Error::InvalidParameter(name) => write!(f, "invalid parameter: {name}"),
            Error::Cancelled => write!(f, "operation cancelled"),
        }
    }
}

impl std::error::Error for Error {}
