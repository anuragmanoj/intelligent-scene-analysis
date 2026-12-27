#![forbid(unsafe_code)]
//! Clean-room classical computer vision and scene analysis primitives.

use std::fmt;

pub mod components;
pub mod edges;
pub mod features;
pub mod geometry;
pub mod image;
pub mod stereo;

pub use components::{connected_components, connected_components_8, CclResult, ComponentStats};

pub use edges::{
    canny_edges, gaussian_blur, gaussian_kernel_1d, sobel_gradients, CannyConfig, SobelOutput,
};
pub use features::{
    compute_brief, fast9_corners, harris_corners, match_brief, BriefDesc, BriefPattern, FastConfig,
    HarrisConfig, Keypoint, Match, BRIEF_PATCH_RADIUS,
};
pub use geometry::{
    estimate_homography_dlt, estimate_homography_ransac, normalize_points, Homography,
    RansacConfig, RansacResult,
};
pub use image::{
    decode_pgm_p5, decode_ppm_p6, encode_pgm_p5, encode_ppm_p6, read_pgm_file, read_ppm_file,
    write_pgm_file, write_ppm_file, BorderMode, GrayImage, Image, ImageF32, RgbImage,
};
pub use stereo::{
    disparity_to_depth, reproject_point_3d, stereo_sad_disparity, DisparityMap, StereoCamera,
    StereoConfig, DISPARITY_SCALE,
};

/// Errors returned by image, geometry, feature, stereo, and I/O operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SceneError {
    /// Width or height was zero.
    InvalidDimensions { width: usize, height: usize },
    /// Computing buffer element count overflowed `usize`.
    DimensionOverflow { width: usize, height: usize },
    /// Supplied pixel buffer length did not match expected dimensions.
    LengthMismatch { expected: usize, actual: usize },
    /// Pixel coordinate was out of image bounds.
    OutOfBounds {
        x: usize,
        y: usize,
        width: usize,
        height: usize,
    },
    /// Invalid algorithm configuration parameter.
    InvalidParameter(&'static str),
    /// Malformed or unsupported serialized image/data format.
    InvalidFormat(String),
    /// Fewer feature correspondences than required by geometric solver.
    InsufficientMatches { found: usize, required: usize },
    /// Collinear, singular, or ill-conditioned geometric configuration.
    DegenerateGeometry(&'static str),
    /// Filesystem or stream I/O failure.
    Io(String),
}

impl fmt::Display for SceneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimensions { width, height } => {
                write!(
                    f,
                    "invalid image dimensions: {width}x{height} (must be non-zero)"
                )
            }
            Self::DimensionOverflow { width, height } => {
                write!(f, "image dimensions overflow usize: {width}x{height}")
            }
            Self::LengthMismatch { expected, actual } => {
                write!(
                    f,
                    "pixel buffer length mismatch: expected {expected}, got {actual}"
                )
            }
            Self::OutOfBounds {
                x,
                y,
                width,
                height,
            } => {
                write!(
                    f,
                    "coordinate ({x}, {y}) out of bounds for {width}x{height}"
                )
            }
            Self::InvalidParameter(msg) => write!(f, "invalid parameter: {msg}"),
            Self::InvalidFormat(msg) => write!(f, "invalid format: {msg}"),
            Self::InsufficientMatches { found, required } => {
                write!(
                    f,
                    "insufficient matches: found {found}, required {required}"
                )
            }
            Self::DegenerateGeometry(msg) => write!(f, "degenerate geometry: {msg}"),
            Self::Io(msg) => write!(f, "I/O error: {msg}"),
        }
    }
}

impl std::error::Error for SceneError {}

impl From<std::io::Error> for SceneError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err.to_string())
    }
}

/// Deterministic 64-bit SplitMix64 pseudorandom number generator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Creates a generator initialized with the provided seed.
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Returns the next deterministic 64-bit unsigned integer.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Returns a deterministic uniform float in `[0.0, 1.0)`.
    pub fn next_f64_unit(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Returns a deterministic unbiased integer in `0..upper`.
    ///
    /// Panics if `upper == 0`.
    pub fn gen_range(&mut self, upper: usize) -> usize {
        assert!(upper > 0, "SplitMix64::gen_range upper bound must be > 0");
        let bound = upper as u64;
        let threshold = bound.wrapping_neg() % bound;
        loop {
            let value = self.next_u64();
            if value >= threshold {
                return (value % bound) as usize;
            }
        }
    }
}
