//! Core image buffers, border sampling policies, and PGM/PPM (P5/P6) codecs.

use std::alloc::Layout;
use std::fs;
use std::path::Path;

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

fn checked_alloc_len<T>(width: usize, height: usize) -> Result<usize, SceneError> {
    let len = checked_len(width, height)?;
    Layout::array::<T>(len).map_err(|_| SceneError::DimensionOverflow { width, height })?;
    Ok(len)
}

impl<T> Image<T> {
    /// Creates an image filled with `value`.
    pub fn new(width: usize, height: usize, value: T) -> Result<Self, SceneError>
    where
        T: Clone,
    {
        let len = checked_alloc_len::<T>(width, height)?;
        let mut data = Vec::new();
        data.try_reserve_exact(len)
            .map_err(|_| SceneError::DimensionOverflow { width, height })?;
        data.resize(len, value);
        Ok(Self {
            width,
            height,
            data,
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
    /// Clamps finite floating-point intensities to `[0.0, 255.0]` and rounds to `u8`.
    /// Non-finite values (`NaN`, `±inf`) map to `0`.
    pub fn to_u8_clamped(&self) -> GrayImage {
        let data = self
            .data
            .iter()
            .map(|&v| {
                if !v.is_finite() {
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
        for px in self.data.as_chunks::<3>().0 {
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
    pub fn from_gray(gray: &GrayImage) -> Result<Self, SceneError> {
        let pixels = checked_len(gray.width, gray.height)?;
        let expected = pixels.checked_mul(3).ok_or(SceneError::DimensionOverflow {
            width: gray.width,
            height: gray.height,
        })?;
        Layout::array::<u8>(expected).map_err(|_| SceneError::DimensionOverflow {
            width: gray.width,
            height: gray.height,
        })?;
        let mut out = Vec::new();
        out.try_reserve_exact(expected)
            .map_err(|_| SceneError::DimensionOverflow {
                width: gray.width,
                height: gray.height,
            })?;
        for &v in gray.as_slice() {
            out.push(v);
            out.push(v);
            out.push(v);
        }
        Ok(Self {
            width: gray.width,
            height: gray.height,
            data: out,
        })
    }
}

fn is_pnm_ws(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\r' | b'\n' | 0x0b | 0x0c)
}

fn skip_ws_and_comments(bytes: &[u8], pos: &mut usize) {
    while *pos < bytes.len() {
        let b = bytes[*pos];
        if is_pnm_ws(b) {
            *pos += 1;
        } else if b == b'#' {
            *pos += 1;
            while *pos < bytes.len() && bytes[*pos] != b'\n' && bytes[*pos] != b'\r' {
                *pos += 1;
            }
        } else {
            break;
        }
    }
}

fn next_token<'a>(bytes: &'a [u8], pos: &mut usize) -> Result<&'a [u8], SceneError> {
    skip_ws_and_comments(bytes, pos);
    let start = *pos;
    while *pos < bytes.len() && !is_pnm_ws(bytes[*pos]) && bytes[*pos] != b'#' {
        *pos += 1;
    }
    if *pos == start {
        return Err(SceneError::InvalidFormat(
            "unexpected end of Netpbm header".to_string(),
        ));
    }
    Ok(&bytes[start..*pos])
}

fn parse_usize_token(token: &[u8], field: &str) -> Result<usize, SceneError> {
    let text = std::str::from_utf8(token)
        .map_err(|_| SceneError::InvalidFormat(format!("non-UTF-8 {field} token")))?;
    if !text.bytes().all(|b| b.is_ascii_digit()) {
        return Err(SceneError::InvalidFormat(format!(
            "invalid integer for {field}: {text:?}"
        )));
    }
    text.parse::<usize>()
        .map_err(|_| SceneError::InvalidFormat(format!("{field} overflows usize: {text:?}")))
}

fn parse_pnm_header<'a>(
    bytes: &'a [u8],
    expected_magic: &[u8],
    channels: usize,
) -> Result<(usize, usize, &'a [u8]), SceneError> {
    let mut pos = 0;
    let magic = next_token(bytes, &mut pos)?;
    if magic != expected_magic {
        return Err(SceneError::InvalidFormat(format!(
            "expected magic {:?}, got {:?}",
            String::from_utf8_lossy(expected_magic),
            String::from_utf8_lossy(magic)
        )));
    }
    let width = parse_usize_token(next_token(bytes, &mut pos)?, "width")?;
    let height = parse_usize_token(next_token(bytes, &mut pos)?, "height")?;
    let maxval = parse_usize_token(next_token(bytes, &mut pos)?, "maxval")?;
    if maxval != 255 {
        return Err(SceneError::InvalidFormat(format!(
            "unsupported maxval {maxval}: only 8-bit maxval=255 is supported"
        )));
    }
    // Netpbm P5/P6 requires exactly one whitespace delimiter before binary raster bytes.
    if pos >= bytes.len() || !is_pnm_ws(bytes[pos]) {
        return Err(SceneError::InvalidFormat(
            "missing single whitespace delimiter after maxval".to_string(),
        ));
    }
    pos += 1;

    let pixels = checked_len(width, height)?;
    let expected = pixels
        .checked_mul(channels)
        .ok_or(SceneError::DimensionOverflow { width, height })?;
    let raster = &bytes[pos..];
    if raster.len() != expected {
        return Err(SceneError::InvalidFormat(format!(
            "raster byte length mismatch: expected {expected}, got {}",
            raster.len()
        )));
    }
    Ok((width, height, raster))
}

/// Encodes a grayscale image into binary PGM (`P5`) bytes.
pub fn encode_pgm_p5(image: &GrayImage) -> Vec<u8> {
    let header = format!("P5\n{} {}\n255\n", image.width(), image.height());
    let mut out = Vec::with_capacity(header.len() + image.as_slice().len());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(image.as_slice());
    out
}

/// Decodes binary PGM (`P5`) bytes into a `GrayImage`.
pub fn decode_pgm_p5(bytes: &[u8]) -> Result<GrayImage, SceneError> {
    let (width, height, raster) = parse_pnm_header(bytes, b"P5", 1)?;
    GrayImage::from_vec(width, height, raster.to_vec())
}

/// Encodes an RGB image into binary PPM (`P6`) bytes.
pub fn encode_ppm_p6(image: &RgbImage) -> Vec<u8> {
    let header = format!("P6\n{} {}\n255\n", image.width(), image.height());
    let mut out = Vec::with_capacity(header.len() + image.as_slice().len());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(image.as_slice());
    out
}

/// Decodes binary PPM (`P6`) bytes into an `RgbImage`.
pub fn decode_ppm_p6(bytes: &[u8]) -> Result<RgbImage, SceneError> {
    let (width, height, raster) = parse_pnm_header(bytes, b"P6", 3)?;
    RgbImage::from_vec(width, height, raster.to_vec())
}

/// Reads a binary PGM (`P5`) file from disk.
pub fn read_pgm_file(path: impl AsRef<Path>) -> Result<GrayImage, SceneError> {
    let bytes = fs::read(path)?;
    decode_pgm_p5(&bytes)
}

/// Writes a binary PGM (`P5`) file to disk.
pub fn write_pgm_file(path: impl AsRef<Path>, image: &GrayImage) -> Result<(), SceneError> {
    fs::write(path, encode_pgm_p5(image))?;
    Ok(())
}

/// Reads a binary PPM (`P6`) file from disk.
pub fn read_ppm_file(path: impl AsRef<Path>) -> Result<RgbImage, SceneError> {
    let bytes = fs::read(path)?;
    decode_ppm_p6(&bytes)
}

/// Writes a binary PPM (`P6`) file to disk.
pub fn write_ppm_file(path: impl AsRef<Path>, image: &RgbImage) -> Result<(), SceneError> {
    fs::write(path, encode_ppm_p6(image))?;
    Ok(())
}
