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
