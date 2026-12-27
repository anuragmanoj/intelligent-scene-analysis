//! Separable Gaussian filtering, 3x3 Sobel gradients, and Canny edge detection.

use crate::image::{BorderMode, ImageF32};
use crate::SceneError;

const MAX_GAUSSIAN_SIGMA: f32 = 100.0;

/// Builds a normalized symmetric 1D Gaussian kernel of length `2 * ceil(3 * sigma) + 1`.
pub fn gaussian_kernel_1d(sigma: f32) -> Result<Vec<f32>, SceneError> {
    if !sigma.is_finite() || sigma <= 0.0 || sigma > MAX_GAUSSIAN_SIGMA {
        return Err(SceneError::InvalidParameter(
            "sigma must be finite and in (0.0, 100.0]",
        ));
    }
    let radius = (3.0 * f64::from(sigma)).ceil().max(1.0) as usize;
    let len = 2 * radius + 1;
    let denom = 2.0 * f64::from(sigma) * f64::from(sigma);
    let mut weights = Vec::with_capacity(len);
    let mut sum = 0.0f64;
    for i in 0..len {
        let d = i as f64 - radius as f64;
        let w = (-(d * d) / denom).exp();
        weights.push(w);
        sum += w;
    }
    Ok(weights.into_iter().map(|w| (w / sum) as f32).collect())
}

#[inline]
fn sample_1d(row: &[f32], idx: isize, border: BorderMode) -> f32 {
    let len = row.len();
    match border {
        BorderMode::Clamp => {
            let clamped = if idx < 0 {
                0
            } else {
                (idx as usize).min(len - 1)
            };
            row[clamped]
        }
        BorderMode::Zero => {
            if idx < 0 || (idx as usize) >= len {
                0.0
            } else {
                row[idx as usize]
            }
        }
    }
}

/// Applies separable 2D Gaussian blur to `image` in `O(W * H * k)` time.
pub fn gaussian_blur(
    image: &ImageF32,
    sigma: f32,
    border: BorderMode,
) -> Result<ImageF32, SceneError> {
    let kernel = gaussian_kernel_1d(sigma)?;
    let radius = kernel.len() / 2;
    let w = image.width();
    let h = image.height();
    let src = image.as_slice();

    // Horizontal pass.
    let mut horiz = vec![0.0f32; w * h];
    for y in 0..h {
        let row_in = &src[y * w..(y + 1) * w];
        let row_out = &mut horiz[y * w..(y + 1) * w];
        if w > 2 * radius {
            for (x, out_slot) in row_out.iter_mut().enumerate().take(radius) {
                let mut acc = 0.0f32;
                for (ki, &kv) in kernel.iter().enumerate() {
                    let sx = x as isize + ki as isize - radius as isize;
                    acc += kv * sample_1d(row_in, sx, border);
                }
                *out_slot = acc;
            }
            for (base, out_slot) in row_out[radius..(w - radius)].iter_mut().enumerate() {
                let mut acc = 0.0f32;
                for (ki, &kv) in kernel.iter().enumerate() {
                    acc += kv * row_in[base + ki];
                }
                *out_slot = acc;
            }
            for (x, out_slot) in row_out.iter_mut().enumerate().skip(w - radius) {
                let mut acc = 0.0f32;
                for (ki, &kv) in kernel.iter().enumerate() {
                    let sx = x as isize + ki as isize - radius as isize;
                    acc += kv * sample_1d(row_in, sx, border);
                }
                *out_slot = acc;
            }
        } else {
            for (x, out_slot) in row_out.iter_mut().enumerate() {
                let mut acc = 0.0f32;
                for (ki, &kv) in kernel.iter().enumerate() {
                    let sx = x as isize + ki as isize - radius as isize;
                    acc += kv * sample_1d(row_in, sx, border);
                }
                *out_slot = acc;
            }
        }
    }

    // Vertical pass.
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        let out_row = &mut out[y * w..(y + 1) * w];
        for (ki, &kv) in kernel.iter().enumerate() {
            let sy = y as isize + ki as isize - radius as isize;
            let src_row_idx = match border {
                BorderMode::Clamp => {
                    if sy < 0 {
                        0
                    } else {
                        (sy as usize).min(h - 1)
                    }
                }
                BorderMode::Zero => {
                    if sy < 0 || sy >= h as isize {
                        continue;
                    }
                    sy as usize
                }
            };
            let src_row = &horiz[src_row_idx * w..(src_row_idx + 1) * w];
            for (dst_px, &src_px) in out_row.iter_mut().zip(src_row.iter()) {
                *dst_px += kv * src_px;
            }
        }
    }

    ImageF32::from_vec(w, h, out)
}
