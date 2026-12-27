//! Stereo block-matching via sliding-window SAD, sub-pixel refinement, and 3D depth projection.

use std::alloc::Layout;

use crate::image::{GrayImage, Image, ImageF32};
use crate::SceneError;

/// Fixed-point disparity scale (`1/16` pixel per integer step).
pub const DISPARITY_SCALE: f32 = 16.0;

/// Maximum supported disparity range so `max_disparity * 16` fits strictly in `u16`.
const MAX_SUPPORTED_DISPARITY: usize = 4095;

/// Maximum supported window radius so `(2*r + 1)^2 * 255` never overflows `u32`.
const MAX_WINDOW_RADIUS: usize = 64;

/// Fixed-point (`1/16` px) stereo disparity map (`0` indicates invalid or infinite depth).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DisparityMap(pub Image<u16>);

impl DisparityMap {
    /// Returns disparity map width in pixels.
    #[inline]
    pub fn width(&self) -> usize {
        self.0.width()
    }

    /// Returns disparity map height in pixels.
    #[inline]
    pub fn height(&self) -> usize {
        self.0.height()
    }

    /// Returns raw fixed-point (`1/16` px) disparity value at `(x, y)`.
    #[inline]
    pub fn raw_at(&self, x: usize, y: usize) -> Option<u16> {
        self.0.get(x, y).copied()
    }

    /// Returns sub-pixel disparity in pixels at `(x, y)`, or `None` if invalid (`0`) or out of bounds.
    #[inline]
    pub fn disparity_px(&self, x: usize, y: usize) -> Option<f32> {
        let raw = self.raw_at(x, y)?;
        if raw == 0 {
            None
        } else {
            Some(f32::from(raw) / DISPARITY_SCALE)
        }
    }

    /// Converts disparity values to an 8-bit preview grayscale image (`0` = invalid, `1..=255` scaled).
    pub fn to_preview_gray(&self, max_disparity: usize) -> GrayImage {
        let denom = (max_disparity.max(1) as f32) * DISPARITY_SCALE;
        let data = self
            .0
            .as_slice()
            .iter()
            .map(|&raw| {
                if raw == 0 {
                    0
                } else {
                    let scaled = (f32::from(raw) / denom * 255.0).round().clamp(1.0, 255.0);
                    scaled as u8
                }
            })
            .collect();
        GrayImage::from_vec(self.width(), self.height(), data)
            .expect("DisparityMap dimensions are always valid")
    }
}

/// Configuration for sliding-window SAD stereo block matching.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StereoConfig {
    /// Number of candidate integer disparities `[0, max_disparity)` (`1..=4095`).
    pub max_disparity: usize,
    /// Half-size of the `(2*r + 1) x (2*r + 1)` SAD window (`0..=64`).
    pub window_radius: usize,
    /// Optional left-right consistency tolerance in integer disparity pixels (`>= 0.0`).
    pub lr_consistency_px: Option<f32>,
}

impl Default for StereoConfig {
    fn default() -> Self {
        Self {
            max_disparity: 64,
            window_radius: 4,
            lr_consistency_px: Some(1.0),
        }
    }
}

/// Compact per-pixel SAD winner statistics gathered in one `O(W * H * D_max)` pass.
#[derive(Debug, Clone)]
pub(crate) struct SadWinners {
    pub width: usize,
    pub height: usize,
    pub d_max: usize,
    pub best_d: Vec<u16>,
    pub best_c: Vec<u32>,
    pub best_left_c: Vec<u32>,
    pub best_right_c: Vec<u32>,
    pub right_best_d: Vec<u16>,
}

fn checked_ring_len(win: usize, width: usize) -> Result<usize, SceneError> {
    let ring_len = win.checked_mul(width).ok_or(SceneError::InvalidParameter(
        "sliding window ring buffer length overflows usize",
    ))?;
    Layout::array::<u8>(ring_len).map_err(|_| {
        SceneError::InvalidParameter("sliding window ring buffer exceeds isize::MAX")
    })?;
    Ok(ring_len)
}

fn fill_abs_diff_row(l_row: &[u8], r_row: &[u8], d: usize, dst: &mut [u8]) {
    let r0 = r_row[0];
    let split = d.min(l_row.len());
    for (out, &lv) in dst[..split].iter_mut().zip(l_row[..split].iter()) {
        *out = lv.abs_diff(r0);
    }
    for ((out, &lv), &rv) in dst[split..]
        .iter_mut()
        .zip(l_row[split..].iter())
        .zip(r_row[..(l_row.len() - split)].iter())
    {
        *out = lv.abs_diff(rv);
    }
}

/// Aggregates sliding-window SAD across `d in 0..d_max` in `O(W * H * D_max)` time and `O(W * H)` memory.
pub(crate) fn aggregate_sad_winners(
    left: &GrayImage,
    right: &GrayImage,
    config: StereoConfig,
) -> Result<SadWinners, SceneError> {
    if left.width() != right.width() || left.height() != right.height() {
        return Err(SceneError::InvalidParameter(
            "left and right stereo images must have identical dimensions",
        ));
    }
    if config.max_disparity == 0 || config.max_disparity > MAX_SUPPORTED_DISPARITY {
        return Err(SceneError::InvalidParameter(
            "max_disparity must be in 1..=4095",
        ));
    }
    if config.window_radius > MAX_WINDOW_RADIUS {
        return Err(SceneError::InvalidParameter("window_radius must be <= 64"));
    }
    if let Some(tol) = config.lr_consistency_px {
        if !tol.is_finite() || tol < 0.0 {
            return Err(SceneError::InvalidParameter(
                "lr_consistency_px must be finite and >= 0.0",
            ));
        }
    }

    let w = left.width();
    let h = left.height();
    let len = w * h;
    let d_max = config.max_disparity.min(w);
    let r = config.window_radius;
    let win = 2 * r + 1;

    let l_data = left.as_slice();
    let r_data = right.as_slice();

    let mut best_d = vec![0u16; len];
    let mut best_c = vec![u32::MAX; len];
    let mut best_left_c = vec![u32::MAX; len];
    let mut best_right_c = vec![u32::MAX; len];
    let mut prev_c = vec![u32::MAX; len];

    let mut right_best_d = vec![0u16; len];
    let mut right_best_c = vec![u32::MAX; len];

    let ring_len = checked_ring_len(win, w)?;
    let mut ring = vec![0u8; ring_len];
    let mut col_sum = vec![0u32; w];

    for d in 0..d_max {
        col_sum.fill(0);
        // Prime vertical ring buffer with clamped rows `(-r)..=r` for `y = 0`.
        for k in 0..win {
            let sy = if k < r { 0 } else { (k - r).min(h - 1) };
            let slot = &mut ring[k * w..(k + 1) * w];
            let l_row = &l_data[sy * w..(sy + 1) * w];
            let r_row = &r_data[sy * w..(sy + 1) * w];
            fill_abs_diff_row(l_row, r_row, d, slot);
            for (cs, &v) in col_sum.iter_mut().zip(slot.iter()) {
                *cs += u32::from(v);
            }
        }

        for y in 0..h {
            if y > 0 {
                let old_idx = (y - 1) % win;
                let y_in = (y + r).min(h - 1);
                let slot = &mut ring[old_idx * w..(old_idx + 1) * w];
                for (cs, &old_v) in col_sum.iter_mut().zip(slot.iter()) {
                    *cs -= u32::from(old_v);
                }
                let l_row = &l_data[y_in * w..(y_in + 1) * w];
                let r_row = &r_data[y_in * w..(y_in + 1) * w];
                fill_abs_diff_row(l_row, r_row, d, slot);
                for (cs, &new_v) in col_sum.iter_mut().zip(slot.iter()) {
                    *cs += u32::from(new_v);
                }
            }

            // Horizontal sliding sum across `col_sum`.
            let mut acc = 0u32;
            for k in 0..win {
                let sx = if k < r { 0 } else { (k - r).min(w - 1) };
                acc += col_sum[sx];
            }

            let row_off = y * w;
            for x in 0..w {
                if x > 0 {
                    let x_out = (x - 1).saturating_sub(r);
                    let x_in = (x + r).min(w - 1);
                    acc = acc - col_sum[x_out] + col_sum[x_in];
                }
                if x < d {
                    continue;
                }
                let idx = row_off + x;
                let c = acc;
                if c < best_c[idx] {
                    best_left_c[idx] = if d > 0 { prev_c[idx] } else { u32::MAX };
                    best_d[idx] = d as u16;
                    best_c[idx] = c;
                    best_right_c[idx] = u32::MAX;
                } else if d == usize::from(best_d[idx]) + 1 {
                    best_right_c[idx] = c;
                }
                prev_c[idx] = c;

                let ridx = row_off + (x - d);
                if c < right_best_c[ridx] {
                    right_best_c[ridx] = c;
                    right_best_d[ridx] = d as u16;
                }
            }
        }
    }

    Ok(SadWinners {
        width: w,
        height: h,
        d_max,
        best_d,
        best_c,
        best_left_c,
        best_right_c,
        right_best_d,
    })
}

/// Fits a 3-point sub-pixel parabola around integer disparity `d` with neighbor costs
/// `(c_left, c_mid, c_right)` and returns the refined disparity `d*`.
#[inline]
fn refine_subpixel_parabola(d: u16, c_left: u32, c_mid: u32, c_right: u32) -> f64 {
    let base = f64::from(d);
    if c_left == u32::MAX || c_right == u32::MAX {
        return base;
    }
    let cm = f64::from(c_left);
    let c0 = f64::from(c_mid);
    let cp = f64::from(c_right);
    let denom = 2.0 * (cp - 2.0 * c0 + cm);
    if denom > 1.0e-9 {
        let delta = ((cm - cp) / denom).clamp(-0.5, 0.5);
        base + delta
    } else {
        base
    }
}

/// Computes a fixed-point (`1/16` px) `DisparityMap` via sliding-window `O(W * H * D_max)` SAD
/// block matching, 3-point sub-pixel parabola refinement, and optional left-right consistency check.
pub fn stereo_sad_disparity(
    left: &GrayImage,
    right: &GrayImage,
    config: StereoConfig,
) -> Result<DisparityMap, SceneError> {
    let winners = aggregate_sad_winners(left, right, config)?;
    let w = winners.width;
    let h = winners.height;
    let d_max = winners.d_max;
    let scale = f64::from(DISPARITY_SCALE);
    let mut data = vec![0u16; w * h];

    for y in 0..h {
        let row_off = y * w;
        for x in 0..w {
            let idx = row_off + x;
            let ld = winners.best_d[idx];
            if ld == 0 {
                continue;
            }
            if let Some(tol) = config.lr_consistency_px {
                let rx = x - usize::from(ld);
                let rd = winners.right_best_d[row_off + rx];
                if f32::from(ld.abs_diff(rd)) > tol {
                    continue;
                }
            }
            let d_star = if usize::from(ld) + 1 < d_max {
                refine_subpixel_parabola(
                    ld,
                    winners.best_left_c[idx],
                    winners.best_c[idx],
                    winners.best_right_c[idx],
                )
            } else {
                f64::from(ld)
            };
            if d_star.is_finite() && d_star > 0.0 {
                let fixed = (d_star * scale).round().clamp(1.0, f64::from(u16::MAX));
                data[idx] = fixed as u16;
            }
        }
    }

    Ok(DisparityMap(Image::from_vec(w, h, data)?))
}

/// Projects a fixed-point `DisparityMap` into a metric depth map `Z = f * B / d*`.
///
/// Pixels with invalid (`0`) disparity map to `f32::INFINITY`.
pub fn disparity_to_depth(
    disparity: &DisparityMap,
    focal_length_px: f32,
    baseline_m: f32,
) -> Result<ImageF32, SceneError> {
    if !focal_length_px.is_finite() || focal_length_px <= 0.0 {
        return Err(SceneError::InvalidParameter(
            "focal_length_px must be finite and > 0.0",
        ));
    }
    if !baseline_m.is_finite() || baseline_m <= 0.0 {
        return Err(SceneError::InvalidParameter(
            "baseline_m must be finite and > 0.0",
        ));
    }
    let fb = f64::from(focal_length_px) * f64::from(baseline_m);
    if !fb.is_finite() || fb <= 0.0 {
        return Err(SceneError::InvalidParameter(
            "focal_length_px * baseline_m must be finite and > 0.0",
        ));
    }

    let scale = f64::from(DISPARITY_SCALE);
    let mut depth_data = Vec::with_capacity(disparity.0.as_slice().len());
    for &raw in disparity.0.as_slice() {
        if raw == 0 {
            depth_data.push(f32::INFINITY);
        } else {
            let d = f64::from(raw) / scale;
            let z = (fb / d) as f32;
            if !z.is_finite() || z <= 0.0 {
                return Err(SceneError::InvalidParameter(
                    "computed depth overflowed or underflowed f32",
                ));
            }
            depth_data.push(z);
        }
    }

    ImageF32::from_vec(disparity.width(), disparity.height(), depth_data)
}

/// Camera pinhole intrinsics and stereo baseline for 3D point reprojection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StereoCamera {
    pub focal_length_px: f32,
    pub baseline_m: f32,
    pub cx: f32,
    pub cy: f32,
}

/// Reprojects image pixel `(x, y)` with positive disparity `disp_px` to camera-frame `[X, Y, Z]`.
pub fn reproject_point_3d(x: f32, y: f32, disp_px: f32, camera: StereoCamera) -> Option<[f32; 3]> {
    if !x.is_finite()
        || !y.is_finite()
        || !disp_px.is_finite()
        || disp_px <= 0.0
        || !camera.focal_length_px.is_finite()
        || camera.focal_length_px <= 0.0
        || !camera.baseline_m.is_finite()
        || camera.baseline_m <= 0.0
        || !camera.cx.is_finite()
        || !camera.cy.is_finite()
    {
        return None;
    }
    let f = f64::from(camera.focal_length_px);
    let b = f64::from(camera.baseline_m);
    let z = (f * b) / f64::from(disp_px);
    let x3 = (f64::from(x) - f64::from(camera.cx)) * z / f;
    let y3 = (f64::from(y) - f64::from(camera.cy)) * z / f;
    let pt = [x3 as f32, y3 as f32, z as f32];
    if pt.iter().all(|v| v.is_finite()) && pt[2] > 0.0 {
        Some(pt)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_ring_len_rejects_overflow_and_isize_max_exceeded() {
        assert!(matches!(
            checked_ring_len(usize::MAX, 2),
            Err(SceneError::InvalidParameter(_))
        ));
        assert!(matches!(
            checked_ring_len(3, (isize::MAX as usize / 2) + 1),
            Err(SceneError::InvalidParameter(_))
        ));
        assert_eq!(checked_ring_len(9, 640), Ok(5760));
    }
}
