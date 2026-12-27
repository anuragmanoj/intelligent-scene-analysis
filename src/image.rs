//! Core image buffers, border sampling policies, and PGM/PPM (P5/P6) codecs.

use crate::SceneError;

/// Out-of-bounds pixel sampling policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BorderMode {
    /// Clamp coordinates to `[0, width - 1]` and `[0, height - 1]`.
    Clamp,
    /// Return `T::default()` for any coordinate outside image bounds.
    Zero,
}

/// Row-major dense 2D image buffer with validated non-zero dimensions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Image<T> {
    width: usize,
    height: usize,
    data: Vec<T>,
}

/// 8-bit single-channel grayscale image.
pub type GrayImage = Image<u8>;

/// 32-bit floating-point single-channel image.
pub type ImageF32 = Image<f32>;

fn checked_len(width: usize, height: usize) -> Result<usize, SceneError> {
    if width == 0 || height == 0 {
        return Err(SceneError::InvalidDimensions { width, height });
    }
    width
        .checked_mul(height)
        .ok_or(SceneError::DimensionOverflow { width, height })
}

impl<T> Image<T> {
    /// Creates an image filled with `value`.
    pub fn new(width: usize, height: usize, value: T) -> Result<Self, SceneError>
    where
        T: Clone,
    {
        let len = checked_len(width, height)?;
        Ok(Self {
            width,
            height,
            data: vec![value; len],
        })
    }

    /// Creates an image initialized with `T::default()`.
    pub fn zeros(width: usize, height: usize) -> Result<Self, SceneError>
    where
        T: Default + Clone,
    {
        Self::new(width, height, T::default())
    }

    /// Wraps an existing row-major pixel vector after validating its length.
    pub fn from_vec(width: usize, height: usize, data: Vec<T>) -> Result<Self, SceneError> {
        let expected = checked_len(width, height)?;
        if data.len() != expected {
            return Err(SceneError::LengthMismatch {
                expected,
                actual: data.len(),
            });
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    /// Returns image width in pixels.
    #[inline]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Returns image height in pixels.
    #[inline]
    pub fn height(&self) -> usize {
        self.height
    }

    /// Returns an immutable slice of row-major pixel data.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    /// Returns a mutable slice of row-major pixel data.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }

    /// Consumes the image and returns the underlying pixel vector.
    #[inline]
    pub fn into_vec(self) -> Vec<T> {
        self.data
    }

    /// Returns a reference to pixel `(x, y)`, or `None` if out of bounds.
    #[inline]
    pub fn get(&self, x: usize, y: usize) -> Option<&T> {
        if x < self.width && y < self.height {
            Some(&self.data[y * self.width + x])
        } else {
            None
        }
    }

    /// Returns a mutable reference to pixel `(x, y)`, or `None` if out of bounds.
    #[inline]
    pub fn get_mut(&mut self, x: usize, y: usize) -> Option<&mut T> {
        if x < self.width && y < self.height {
            let idx = y * self.width + x;
            Some(&mut self.data[idx])
        } else {
            None
        }
    }

    /// Sets pixel `(x, y)` or returns `SceneError::OutOfBounds`.
    #[inline]
    pub fn set(&mut self, x: usize, y: usize, value: T) -> Result<(), SceneError> {
        if x < self.width && y < self.height {
            self.data[y * self.width + x] = value;
            Ok(())
        } else {
            Err(SceneError::OutOfBounds {
                x,
                y,
                width: self.width,
                height: self.height,
            })
        }
    }

    /// Samples signed coordinate `(x, y)` according to `mode` without unchecked indexing.
    #[inline]
    pub fn sample(&self, x: isize, y: isize, mode: BorderMode) -> T
    where
        T: Copy + Default,
    {
        match mode {
            BorderMode::Zero => {
                if x < 0 || y < 0 {
                    return T::default();
                }
                let (ux, uy) = (x as usize, y as usize);
                if ux >= self.width || uy >= self.height {
                    T::default()
                } else {
                    self.data[uy * self.width + ux]
                }
            }
            BorderMode::Clamp => {
                let ux = if x < 0 {
                    0
                } else {
                    (x as usize).min(self.width - 1)
                };
                let uy = if y < 0 {
                    0
                } else {
                    (y as usize).min(self.height - 1)
                };
                self.data[uy * self.width + ux]
            }
        }
    }
}

impl GrayImage {
    /// Converts 8-bit grayscale intensities to `f32` in `[0.0, 255.0]`.
    pub fn to_f32(&self) -> ImageF32 {
        let data = self.data.iter().map(|&v| f32::from(v)).collect();
        Image {
            width: self.width,
            height: self.height,
            data,
        }
    }
}

impl ImageF32 {
    /// Clamps floating-point intensities to `[0.0, 255.0]` and rounds to `u8`.
    /// Non-finite (`NaN`) values map to `0`.
    pub fn to_u8_clamped(&self) -> GrayImage {
        let data = self
            .data
            .iter()
            .map(|&v| {
                if v.is_nan() {
                    0
                } else {
                    v.clamp(0.0, 255.0).round() as u8
                }
            })
            .collect();
        Image {
            width: self.width,
            height: self.height,
            data,
        }
    }
}

/// 8-bit interleaved RGB image (`3` bytes per pixel).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbImage {
    width: usize,
    height: usize,
    data: Vec<u8>,
}

impl RgbImage {
    /// Wraps an interleaved RGB byte buffer after validating `width * height * 3`.
    pub fn from_vec(width: usize, height: usize, data: Vec<u8>) -> Result<Self, SceneError> {
        let pixels = checked_len(width, height)?;
        let expected = pixels
            .checked_mul(3)
            .ok_or(SceneError::DimensionOverflow { width, height })?;
        if data.len() != expected {
            return Err(SceneError::LengthMismatch {
                expected,
                actual: data.len(),
            });
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    /// Returns image width in pixels.
    #[inline]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Returns image height in pixels.
    #[inline]
    pub fn height(&self) -> usize {
        self.height
    }

    /// Returns an immutable slice of interleaved RGB bytes.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.data
    }

    /// Returns `[r, g, b]` at `(x, y)` or `None` if out of bounds.
    #[inline]
    pub fn get_rgb(&self, x: usize, y: usize) -> Option<[u8; 3]> {
        if x < self.width && y < self.height {
            let base = (y * self.width + x) * 3;
            Some([self.data[base], self.data[base + 1], self.data[base + 2]])
        } else {
            None
        }
    }

    /// Converts RGB to 8-bit grayscale using integer BT.601 luma weights.
    pub fn to_gray(&self) -> GrayImage {
        let mut out = Vec::with_capacity(self.width * self.height);
        for px in self.data.chunks_exact(3) {
            let r = u32::from(px[0]);
            let g = u32::from(px[1]);
            let b = u32::from(px[2]);
            let y = (77 * r + 150 * g + 29 * b + 128) >> 8;
            out.push(y as u8);
        }
        Image {
            width: self.width,
            height: self.height,
            data: out,
        }
    }

    /// Expands a grayscale image into an RGB image by replicating each intensity.
    pub fn from_gray(gray: &GrayImage) -> Self {
        let mut out = Vec::with_capacity(gray.width * gray.height * 3);
        for &v in gray.as_slice() {
            out.push(v);
            out.push(v);
            out.push(v);
        }
        Self {
            width: gray.width,
            height: gray.height,
            data: out,
        }
    }
}
