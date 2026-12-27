//! Corner detectors (Harris, FAST-9), BRIEF-256 binary descriptors, and Hamming matching.

use crate::edges::{gaussian_blur, sobel_gradients};
use crate::image::{BorderMode, GrayImage, ImageF32};
use crate::SceneError;

/// Detected 2D feature keypoint with corner strength response.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Keypoint {
    pub x: f32,
    pub y: f32,
    pub response: f32,
}

/// 256-bit binary BRIEF descriptor packed into four 64-bit words.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BriefDesc(pub [u64; 4]);

impl BriefDesc {
    /// Computes exact Hamming distance in bits (`0..=256`).
    #[inline]
    pub fn hamming_distance(&self, other: &Self) -> u32 {
        (self.0[0] ^ other.0[0]).count_ones()
            + (self.0[1] ^ other.0[1]).count_ones()
            + (self.0[2] ^ other.0[2]).count_ones()
            + (self.0[3] ^ other.0[3]).count_ones()
    }
}

/// Feature correspondence between a query descriptor and a train descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Match {
    pub query_idx: usize,
    pub train_idx: usize,
    pub dist: u32,
}

/// Configuration for the Harris corner detector.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HarrisConfig {
    /// Harris sensitivity parameter `k` in `(0.0, 0.25)` (typically `0.04`).
    pub k: f32,
    /// Gaussian window standard deviation for smoothing the structure tensor.
    pub sigma: f32,
    /// Minimum corner response threshold (`>= 0.0`).
    pub threshold: f32,
    /// Maximum keypoints returned (`0` means unlimited).
    pub max_keypoints: usize,
}

impl Default for HarrisConfig {
    fn default() -> Self {
        Self {
            k: 0.04,
            sigma: 1.0,
            threshold: 1.0e5,
            max_keypoints: 500,
        }
    }
}

pub(crate) fn nms_3x3_keypoints(
    scores: &[f32],
    w: usize,
    h: usize,
    margin: usize,
    threshold: f32,
    max_keypoints: usize,
) -> Vec<Keypoint> {
    if w <= 2 * margin || h <= 2 * margin {
        return Vec::new();
    }
    let mut keypoints = Vec::new();
    for y in margin..(h - margin) {
        let row = y * w;
        for x in margin..(w - margin) {
            let r = scores[row + x];
            if r <= 0.0 || r < threshold {
                continue;
            }
            let mut is_max = true;
            'nbr: for ny in (y - 1)..=(y + 1) {
                let nrow = ny * w;
                for nx in (x - 1)..=(x + 1) {
                    if nx == x && ny == y {
                        continue;
                    }
                    let nr = scores[nrow + nx];
                    // Deterministic tie-breaking: top-left pixel wins exact ties.
                    if nr > r || (nr == r && (ny, nx) < (y, x)) {
                        is_max = false;
                        break 'nbr;
                    }
                }
            }
            if is_max {
                keypoints.push(Keypoint {
                    x: x as f32,
                    y: y as f32,
                    response: r,
                });
            }
        }
    }
    keypoints.sort_by(|a, b| {
        b.response
            .total_cmp(&a.response)
            .then_with(|| a.y.total_cmp(&b.y))
            .then_with(|| a.x.total_cmp(&b.x))
    });
    if max_keypoints > 0 && keypoints.len() > max_keypoints {
        keypoints.truncate(max_keypoints);
    }
    keypoints
}

/// Detects Harris corners using smoothed Sobel structure tensors and 3x3 NMS.
pub fn harris_corners(
    image: &GrayImage,
    config: HarrisConfig,
) -> Result<Vec<Keypoint>, SceneError> {
    if !config.k.is_finite() || config.k <= 0.0 || config.k >= 0.25 {
        return Err(SceneError::InvalidParameter(
            "Harris k must be finite and in (0.0, 0.25)",
        ));
    }
    if !config.threshold.is_finite() || config.threshold < 0.0 {
        return Err(SceneError::InvalidParameter(
            "Harris threshold must be finite and >= 0.0",
        ));
    }
    let w = image.width();
    let h = image.height();
    if w < 3 || h < 3 {
        // Still validate sigma for consistent error behavior.
        let _ = crate::edges::gaussian_kernel_1d(config.sigma)?;
        return Ok(Vec::new());
    }

    let sobel = sobel_gradients(&image.to_f32())?;
    let gx = sobel.gx.as_slice();
    let gy = sobel.gy.as_slice();
    let len = w * h;

    let mut ixx = Vec::with_capacity(len);
    let mut iyy = Vec::with_capacity(len);
    let mut ixy = Vec::with_capacity(len);
    for i in 0..len {
        let x = gx[i];
        let y = gy[i];
        ixx.push(x * x);
        iyy.push(y * y);
        ixy.push(x * y);
    }

    let sxx = gaussian_blur(
        &ImageF32::from_vec(w, h, ixx)?,
        config.sigma,
        BorderMode::Clamp,
    )?;
    let syy = gaussian_blur(
        &ImageF32::from_vec(w, h, iyy)?,
        config.sigma,
        BorderMode::Clamp,
    )?;
    let sxy = gaussian_blur(
        &ImageF32::from_vec(w, h, ixy)?,
        config.sigma,
        BorderMode::Clamp,
    )?;

    let k = f64::from(config.k);
    let mut response = vec![0.0f32; len];
    for ((out, (&a, &b)), &c) in response
        .iter_mut()
        .zip(sxx.as_slice().iter().zip(syy.as_slice().iter()))
        .zip(sxy.as_slice().iter())
    {
        let af = f64::from(a);
        let bf = f64::from(b);
        let cf = f64::from(c);
        let det = af * bf - cf * cf;
        let trace = af + bf;
        *out = (det - k * trace * trace) as f32;
    }

    Ok(nms_3x3_keypoints(
        &response,
        w,
        h,
        1,
        config.threshold,
        config.max_keypoints,
    ))
}

/// Configuration for the FAST-9 corner detector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FastConfig {
    /// Intensity difference threshold `t`.
    pub threshold: u8,
    /// Maximum keypoints returned (`0` means unlimited).
    pub max_keypoints: usize,
}

impl Default for FastConfig {
    fn default() -> Self {
        Self {
            threshold: 20,
            max_keypoints: 500,
        }
    }
}

/// 16-pixel radius-3 Bresenham circle offsets `(dx, dy)` in clockwise order.
const FAST_CIRCLE: [(isize, isize); 16] = [
    (0, -3),
    (1, -3),
    (2, -2),
    (3, -1),
    (3, 0),
    (3, 1),
    (2, 2),
    (1, 3),
    (0, 3),
    (-1, 3),
    (-2, 2),
    (-3, 1),
    (-3, 0),
    (-3, -1),
    (-2, -2),
    (-1, -3),
];

/// Detects FAST-9 corners on the 16-pixel Bresenham circle with exact arc score and 3x3 NMS.
pub fn fast9_corners(image: &GrayImage, config: FastConfig) -> Vec<Keypoint> {
    let w = image.width();
    let h = image.height();
    if w < 7 || h < 7 {
        return Vec::new();
    }

    let src = image.as_slice();
    let t = i16::from(config.threshold);
    let mut scores = vec![0.0f32; w * h];

    let mut offsets = [0isize; 16];
    let wi = w as isize;
    for (i, &(dx, dy)) in FAST_CIRCLE.iter().enumerate() {
        offsets[i] = dy * wi + dx;
    }

    for y in 3..(h - 3) {
        let row = y * w;
        for x in 3..(w - 3) {
            let idx = row + x;
            let center = i16::from(src[idx]);

            // Any 9-pixel contiguous arc on the 16-circle must include two adjacent cardinals.
            let c0 = i16::from(src[(idx as isize + offsets[0]) as usize]) - center;
            let c4 = i16::from(src[(idx as isize + offsets[4]) as usize]) - center;
            let c8 = i16::from(src[(idx as isize + offsets[8]) as usize]) - center;
            let c12 = i16::from(src[(idx as isize + offsets[12]) as usize]) - center;
            let bright_possible = (c0 > t || c8 > t) && (c4 > t || c12 > t);
            let dark_possible = (c0 < -t || c8 < -t) && (c4 < -t || c12 < -t);
            if !bright_possible && !dark_possible {
                continue;
            }

            let mut diffs = [0i16; 16];
            for (k, &off) in offsets.iter().enumerate() {
                diffs[k] = i16::from(src[(idx as isize + off) as usize]) - center;
            }

            let mut bright_run = 0u8;
            let mut dark_run = 0u8;
            let mut is_corner = false;
            for step in 0..24 {
                let d = diffs[step & 15];
                if d > t {
                    bright_run += 1;
                    dark_run = 0;
                    if bright_run >= 9 {
                        is_corner = true;
                        break;
                    }
                } else if d < -t {
                    dark_run += 1;
                    bright_run = 0;
                    if dark_run >= 9 {
                        is_corner = true;
                        break;
                    }
                } else {
                    bright_run = 0;
                    dark_run = 0;
                }
            }
            if !is_corner {
                continue;
            }

            // Exact FAST-9 score: max threshold over all 9-pixel contiguous arcs.
            let mut best_score = 0i16;
            for start in 0..16 {
                let mut min_bright = i16::MAX;
                let mut min_dark = i16::MAX;
                for k in 0..9 {
                    let d = diffs[(start + k) & 15];
                    if d < min_bright {
                        min_bright = d;
                    }
                    if -d < min_dark {
                        min_dark = -d;
                    }
                }
                best_score = best_score.max(min_bright).max(min_dark);
            }
            if best_score > t {
                scores[idx] = f32::from(best_score);
            }
        }
    }

    nms_3x3_keypoints(&scores, w, h, 3, 0.0, config.max_keypoints)
}
