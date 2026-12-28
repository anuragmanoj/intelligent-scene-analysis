//! Corner detectors (Harris, FAST-9), BRIEF-256 binary descriptors, and Hamming matching.

use std::f64::consts::TAU;

use crate::edges::{gaussian_blur, sobel_gradients};
use crate::image::{BorderMode, GrayImage, ImageF32};
use crate::{SceneError, SplitMix64};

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
    strict_positive: bool,
    max_keypoints: usize,
) -> Vec<Keypoint> {
    if !threshold.is_finite() {
        return Vec::new();
    }
    let margin = margin.max(1);
    let two_margin = margin.saturating_mul(2);
    let Some(expected_len) = w.checked_mul(h) else {
        return Vec::new();
    };
    if w <= two_margin || h <= two_margin || scores.len() < expected_len {
        return Vec::new();
    }
    let mut keypoints = Vec::new();
    for y in margin..(h - margin) {
        let row = y * w;
        for x in margin..(w - margin) {
            let r = scores[row + x];
            if !r.is_finite() || r < threshold || (strict_positive && r <= 0.0) {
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
        true,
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
    // Sentinel `-1.0` marks non-corners so contrast-1 corners (`response == 0.0`) survive NMS.
    let mut scores = vec![-1.0f32; w * h];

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

            // Exact FAST-9 score: max integer threshold `t'` still satisfying strict `|d| > t'`.
            let mut best_contrast = 0i16;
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
                best_contrast = best_contrast.max(min_bright).max(min_dark);
            }
            if best_contrast > t {
                scores[idx] = f32::from(best_contrast - 1);
            }
        }
    }

    nms_3x3_keypoints(&scores, w, h, 3, 0.0, false, config.max_keypoints)
}

/// Half-width of the 31x31 BRIEF sampling patch (`2 * 15 + 1 = 31`).
pub const BRIEF_PATCH_RADIUS: usize = 15;

/// Deterministic set of 256 point-pair offsets `(dx1, dy1, dx2, dy2)` within `[-15, 15]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BriefPattern {
    pairs: [(i8, i8, i8, i8); 256],
}

impl BriefPattern {
    /// Generates 256 deterministic Gaussian-distributed point pairs in a `31x31` patch.
    pub fn new(seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed);
        let sigma = 31.0 / 5.0;
        let mut pairs = [(0i8, 0i8, 0i8, 0i8); 256];
        let r = BRIEF_PATCH_RADIUS as f64;

        let sample_coord = |rng: &mut SplitMix64| -> (i8, i8) {
            let u1 = rng.next_f64_unit().max(1.0e-12);
            let u2 = rng.next_f64_unit();
            let mag = (-2.0 * u1.ln()).sqrt() * sigma;
            let x = (mag * (TAU * u2).cos()).round().clamp(-r, r) as i8;
            let y = (mag * (TAU * u2).sin()).round().clamp(-r, r) as i8;
            (x, y)
        };

        for slot in &mut pairs {
            loop {
                let (x1, y1) = sample_coord(&mut rng);
                let (x2, y2) = sample_coord(&mut rng);
                if (x1, y1) != (x2, y2) {
                    *slot = (x1, y1, x2, y2);
                    break;
                }
            }
        }
        Self { pairs }
    }

    /// Returns the 256 `(dx1, dy1, dx2, dy2)` offset pairs.
    #[inline]
    pub fn pairs(&self) -> &[(i8, i8, i8, i8); 256] {
        &self.pairs
    }
}

impl Default for BriefPattern {
    fn default() -> Self {
        Self::new(0x4252_4945_465f_3235)
    }
}

/// Computes BRIEF-256 descriptors for keypoints whose rounded integer center has a full `31x31`
/// patch (`center ± BRIEF_PATCH_RADIUS`) inside `image`.
///
/// Keypoint coordinates are rounded to nearest integer pixel centers (`f64::round`); keypoints
/// with non-finite coordinates or rounded centers within `BRIEF_PATCH_RADIUS` (`15` px) of any
/// border are discarded. Surviving `(Keypoint, BriefDesc)` pairs preserve input order.
pub fn compute_brief(
    image: &GrayImage,
    keypoints: &[Keypoint],
    pattern: &BriefPattern,
) -> Result<Vec<(Keypoint, BriefDesc)>, SceneError> {
    let w = image.width();
    let h = image.height();
    if w <= 2 * BRIEF_PATCH_RADIUS || h <= 2 * BRIEF_PATCH_RADIUS || keypoints.is_empty() {
        return Ok(Vec::new());
    }

    let blurred = gaussian_blur(&image.to_f32(), 1.0, BorderMode::Clamp)?;
    let data = blurred.as_slice();
    let r = BRIEF_PATCH_RADIUS;
    let min_coord = r as f64;
    let max_x = (w - 1 - r) as f64;
    let max_y = (h - 1 - r) as f64;

    let mut out = Vec::with_capacity(keypoints.len());
    for &kp in keypoints {
        if !kp.x.is_finite() || !kp.y.is_finite() {
            continue;
        }
        let rx = f64::from(kp.x).round();
        let ry = f64::from(kp.y).round();
        if rx < min_coord || rx > max_x || ry < min_coord || ry > max_y {
            continue;
        }
        let ix = rx as usize;
        let iy = ry as usize;
        if ix < r || iy < r || ix + r >= w || iy + r >= h {
            continue;
        }

        let mut words = [0u64; 4];
        for (bit_idx, &(dx1, dy1, dx2, dy2)) in pattern.pairs.iter().enumerate() {
            let x1 = (ix as isize + isize::from(dx1)) as usize;
            let y1 = (iy as isize + isize::from(dy1)) as usize;
            let x2 = (ix as isize + isize::from(dx2)) as usize;
            let y2 = (iy as isize + isize::from(dy2)) as usize;
            if data[y1 * w + x1] < data[y2 * w + x2] {
                words[bit_idx >> 6] |= 1u64 << (bit_idx & 63);
            }
        }
        out.push((kp, BriefDesc(words)));
    }
    Ok(out)
}

/// Brute-force Hamming matcher with Lowe's ratio test (`d1 < ratio * d2`).
///
/// When `train.len() < 2`, the ratio test is skipped and only `max_dist` (if provided) applies.
pub fn match_brief(
    query: &[BriefDesc],
    train: &[BriefDesc],
    ratio: f32,
    max_dist: Option<u32>,
) -> Result<Vec<Match>, SceneError> {
    if !ratio.is_finite() || ratio <= 0.0 || ratio > 1.0 {
        return Err(SceneError::InvalidParameter(
            "Lowe ratio must be finite and in (0.0, 1.0]",
        ));
    }
    if query.is_empty() || train.is_empty() {
        return Ok(Vec::new());
    }

    let mut matches = Vec::new();
    if train.len() == 1 {
        for (qi, qd) in query.iter().enumerate() {
            let dist = qd.hamming_distance(&train[0]);
            if max_dist.is_none_or(|m| dist <= m) {
                matches.push(Match {
                    query_idx: qi,
                    train_idx: 0,
                    dist,
                });
            }
        }
    } else {
        let ratio_f64 = f64::from(ratio);
        for (qi, qd) in query.iter().enumerate() {
            let mut best_idx = 0usize;
            let mut d1 = u32::MAX;
            let mut d2 = u32::MAX;
            for (ti, td) in train.iter().enumerate() {
                let d = qd.hamming_distance(td);
                if d < d1 {
                    d2 = d1;
                    d1 = d;
                    best_idx = ti;
                } else if d < d2 {
                    d2 = d;
                }
            }
            if f64::from(d1) < ratio_f64 * f64::from(d2) && max_dist.is_none_or(|m| d1 <= m) {
                matches.push(Match {
                    query_idx: qi,
                    train_idx: best_idx,
                    dist: d1,
                });
            }
        }
    }

    matches.sort_by_key(|m| (m.dist, m.query_idx, m.train_idx));
    Ok(matches)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nms_rejects_nan_and_non_finite_scores_or_thresholds() {
        let mut scores = [0.0f32; 9];
        scores[4] = f32::NAN;
        assert!(nms_3x3_keypoints(&scores, 3, 3, 1, 0.0, false, 0).is_empty());

        scores[4] = f32::INFINITY;
        assert!(nms_3x3_keypoints(&scores, 3, 3, 1, 0.0, false, 0).is_empty());

        scores[4] = 10.0;
        assert!(nms_3x3_keypoints(&scores, 3, 3, 1, f32::NAN, false, 0).is_empty());
        assert!(nms_3x3_keypoints(&scores, 3, 3, 1, f32::INFINITY, false, 0).is_empty());
        assert!(nms_3x3_keypoints(&scores, 3, 3, 1, f32::NEG_INFINITY, false, 0).is_empty());
    }

    #[test]
    fn nms_guards_zero_margin_overflow_and_short_slice() {
        // margin = 0 with a positive top-left pixel must not underflow `y - 1` or `x - 1`.
        let scores = [5.0f32, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0];
        let kps = nms_3x3_keypoints(&scores, 3, 3, 0, 1.0, true, 0);
        assert_eq!(kps.len(), 1);
        assert_eq!((kps[0].x, kps[0].y, kps[0].response), (1.0, 1.0, 10.0));

        // Large margin must not overflow `2 * margin`.
        assert!(nms_3x3_keypoints(&scores, 3, 3, usize::MAX, 0.0, false, 0).is_empty());
        assert!(nms_3x3_keypoints(&scores, 3, 3, usize::MAX / 2 + 1, 0.0, false, 0).is_empty());

        // Short slice and overflowing `w * h` must return empty without panicking.
        assert!(nms_3x3_keypoints(&scores[..4], 3, 3, 1, 0.0, false, 0).is_empty());
        assert!(nms_3x3_keypoints(&scores, usize::MAX, 3, 1, 0.0, false, 0).is_empty());
    }
}
