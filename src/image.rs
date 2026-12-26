//! Minimal owned f32 image used inside the fusion core.
//!
//! Samples are stored in their original numeric range (0..=255 for 8-bit
//! input, 0..=65535 for 16-bit input), mirroring the upstream pipeline
//! where frames are converted to float32 without rescaling. Channel order
//! is *not* interpreted here; callers must state it via
//! [`crate::pyramid::ChannelOrder`] where it matters (grayscale energy).

use crate::error::Error;

/// Interleaved multi-channel float image, row-major.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageF32 {
    pub width: u32,
    pub height: u32,
    pub channels: u8,
    pub data: Vec<f32>,
}

impl ImageF32 {
    /// Create an image from interleaved f32 samples.
    pub fn new(width: u32, height: u32, channels: u8, data: Vec<f32>) -> Result<Self, Error> {
        if width == 0 || height == 0 {
            return Err(Error::InvalidParameter("width/height must be > 0"));
        }
        let expected = width as usize * height as usize * channels as usize;
        if data.len() != expected {
            return Err(Error::SizeMismatch {
                expected,
                actual: data.len(),
            });
        }
        Ok(Self {
            width,
            height,
            channels,
            data,
        })
    }

    /// Create an image from interleaved u8 samples (values stay 0..=255).
    pub fn from_u8_slice(
        width: u32,
        height: u32,
        channels: u8,
        samples: &[u8],
    ) -> Result<Self, Error> {
        let expected = width as usize * height as usize * channels as usize;
        if samples.len() != expected {
            return Err(Error::SizeMismatch {
                expected,
                actual: samples.len(),
            });
        }
        Ok(Self {
            width,
            height,
            channels,
            data: samples.iter().map(|&v| v as f32).collect(),
        })
    }

    /// Create an image from interleaved u16 samples (values stay 0..=65535).
    pub fn from_u16_slice(
        width: u32,
        height: u32,
        channels: u8,
        samples: &[u16],
    ) -> Result<Self, Error> {
        let expected = width as usize * height as usize * channels as usize;
        if samples.len() != expected {
            return Err(Error::SizeMismatch {
                expected,
                actual: samples.len(),
            });
        }
        Ok(Self {
            width,
            height,
            channels,
            data: samples.iter().map(|&v| v as f32).collect(),
        })
    }

    /// Convert back to u8 samples: round (like upstream `np.rint`) and clamp.
    pub fn to_u8_vec(&self) -> Vec<u8> {
        self.data
            .iter()
            .map(|&v| v.round().clamp(0.0, 255.0) as u8)
            .collect()
    }

    /// Convert back to u16 samples: round (like upstream `np.rint`) and clamp.
    pub fn to_u16_vec(&self) -> Vec<u16> {
        self.data
            .iter()
            .map(|&v| v.round().clamp(0.0, 65535.0) as u16)
            .collect()
    }

    /// Copy the sub-rectangle `(x, y, width, height)` into a new image.
    pub fn crop(&self, x: u32, y: u32, width: u32, height: u32) -> Result<Self, Error> {
        if width == 0 || height == 0 {
            return Err(Error::InvalidParameter("crop rectangle is empty"));
        }
        let x1 = x.checked_add(width).ok_or_else(|| {
            Error::InvalidParameter("crop rectangle outside image")
        })?;
        let y1 = y.checked_add(height).ok_or_else(|| {
            Error::InvalidParameter("crop rectangle outside image")
        })?;
        if x1 > self.width || y1 > self.height {
            return Err(Error::InvalidParameter(
                "crop rectangle outside image",
            ));
        }
        let ch = self.channels as usize;
        let mut data = Vec::with_capacity(width as usize * height as usize * ch);
        for row in y..y1 {
            let start = ((row as usize) * (self.width as usize) + x as usize) * ch;
            data.extend_from_slice(&self.data[start..start + width as usize * ch]);
        }
        Ok(Self {
            width,
            height,
            channels: self.channels,
            data,
        })
    }

    pub fn width_usize(&self) -> usize {
        self.width as usize
    }

    pub fn height_usize(&self) -> usize {
        self.height as usize
    }

    /// Flat index of sample (x, y, channel) in `data`.
    pub fn index(&self, x: usize, y: usize, channel: usize) -> usize {
        ((y * self.width_usize()) + x) * self.channels as usize + channel
    }
}
