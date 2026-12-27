//! Separable Gaussian filtering, 3x3 Sobel gradients, and Canny edge detection.

use std::collections::VecDeque;
use std::f32::consts::{FRAC_PI_8, PI};

use crate::image::{BorderMode, GrayImage, ImageF32};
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

/// Output of the 3x3 Sobel gradient operator.
#[derive(Debug, Clone, PartialEq)]
pub struct SobelOutput {
    /// Horizontal derivative approximation `Gx`.
    pub gx: ImageF32,
    /// Vertical derivative approximation `Gy`.
    pub gy: ImageF32,
    /// Euclidean gradient magnitude `sqrt(Gx^2 + Gy^2)`.
    pub magnitude: ImageF32,
}

/// Computes 3x3 Sobel gradients `(Gx, Gy)` and magnitude using clamped borders.
pub fn sobel_gradients(image: &ImageF32) -> Result<SobelOutput, SceneError> {
    let w = image.width();
    let h = image.height();
    let len = w * h;
    let mut gx = vec![0.0f32; len];
    let mut gy = vec![0.0f32; len];
    let mut magnitude = vec![0.0f32; len];
    let src = image.as_slice();

    for y in 0..h {
        let y_prev = y.saturating_sub(1);
        let y_next = (y + 1).min(h - 1);
        let r0 = &src[y_prev * w..(y_prev + 1) * w];
        let r1 = &src[y * w..(y + 1) * w];
        let r2 = &src[y_next * w..(y_next + 1) * w];
        let row_off = y * w;

        if w >= 3 {
            // Left border (x = 0)
            let dx0 = (-r0[0] + r0[1]) + 2.0 * (-r1[0] + r1[1]) + (-r2[0] + r2[1]);
            let dy0 = (-r0[0] - 2.0 * r0[0] - r0[1]) + (r2[0] + 2.0 * r2[0] + r2[1]);
            gx[row_off] = dx0;
            gy[row_off] = dy0;
            magnitude[row_off] = dx0.hypot(dy0);

            // Fast interior (x in 1..w-1)
            for x in 1..(w - 1) {
                let dx = (-r0[x - 1] + r0[x + 1])
                    + 2.0 * (-r1[x - 1] + r1[x + 1])
                    + (-r2[x - 1] + r2[x + 1]);
                let dy =
                    (-r0[x - 1] - 2.0 * r0[x] - r0[x + 1]) + (r2[x - 1] + 2.0 * r2[x] + r2[x + 1]);
                let idx = row_off + x;
                gx[idx] = dx;
                gy[idx] = dy;
                magnitude[idx] = dx.hypot(dy);
            }

            // Right border (x = w - 1)
            let last = w - 1;
            let dx1 = (-r0[last - 1] + r0[last])
                + 2.0 * (-r1[last - 1] + r1[last])
                + (-r2[last - 1] + r2[last]);
            let dy1 = (-r0[last - 1] - 2.0 * r0[last] - r0[last])
                + (r2[last - 1] + 2.0 * r2[last] + r2[last]);
            gx[row_off + last] = dx1;
            gy[row_off + last] = dy1;
            magnitude[row_off + last] = dx1.hypot(dy1);
        } else {
            for x in 0..w {
                let xl = x.saturating_sub(1);
                let xr = (x + 1).min(w - 1);
                let dx = (-r0[xl] + r0[xr]) + 2.0 * (-r1[xl] + r1[xr]) + (-r2[xl] + r2[xr]);
                let dy = (-r0[xl] - 2.0 * r0[x] - r0[xr]) + (r2[xl] + 2.0 * r2[x] + r2[xr]);
                let idx = row_off + x;
                gx[idx] = dx;
                gy[idx] = dy;
                magnitude[idx] = dx.hypot(dy);
            }
        }
    }

    Ok(SobelOutput {
        gx: ImageF32::from_vec(w, h, gx)?,
        gy: ImageF32::from_vec(w, h, gy)?,
        magnitude: ImageF32::from_vec(w, h, magnitude)?,
    })
}

/// Configuration parameters for Canny edge detection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CannyConfig {
    /// Gaussian smoothing standard deviation (`> 0.0`).
    pub sigma: f32,
    /// Lower hysteresis threshold (`>= 0.0`, `<= high_threshold`).
    pub low_threshold: f32,
    /// Upper hysteresis threshold (`> 0.0`).
    pub high_threshold: f32,
}

impl Default for CannyConfig {
    fn default() -> Self {
        Self {
            sigma: 1.4,
            low_threshold: 20.0,
            high_threshold: 60.0,
        }
    }
}

/// Runs Gaussian smoothing, Sobel gradients, 4-bin quantized NMS, and hysteresis BFS.
///
/// Output pixels are `255` for confirmed edges and `0` otherwise.
pub fn canny_edges(image: &GrayImage, config: CannyConfig) -> Result<GrayImage, SceneError> {
    if !config.low_threshold.is_finite()
        || !config.high_threshold.is_finite()
        || config.low_threshold < 0.0
        || config.high_threshold <= 0.0
        || config.low_threshold > config.high_threshold
    {
        return Err(SceneError::InvalidParameter(
            "thresholds must be finite with 0.0 <= low_threshold <= high_threshold and high_threshold > 0.0",
        ));
    }

    let blurred = gaussian_blur(&image.to_f32(), config.sigma, BorderMode::Clamp)?;
    let sobel = sobel_gradients(&blurred)?;

    let w = image.width();
    let h = image.height();
    let mut state = vec![0u8; w * h];
    if w <= 2 || h <= 2 {
        return GrayImage::from_vec(w, h, state);
    }

    let gx = sobel.gx.as_slice();
    let gy = sobel.gy.as_slice();
    let mag = sobel.magnitude.as_slice();
    let mut queue: VecDeque<(usize, usize)> = VecDeque::new();

    // 4-bin quantized non-maximum suppression + initial strong/weak classification.
    for y in 1..(h - 1) {
        let row = y * w;
        for x in 1..(w - 1) {
            let idx = row + x;
            let m = mag[idx];
            if m < config.low_threshold || m <= 0.0 {
                continue;
            }
            let mut angle = gy[idx].atan2(gx[idx]);
            if angle < 0.0 {
                angle += PI;
            }
            let (n1, n2) = if !(FRAC_PI_8..(7.0 * FRAC_PI_8)).contains(&angle) {
                (mag[idx - 1], mag[idx + 1])
            } else if angle < 3.0 * FRAC_PI_8 {
                (mag[idx - w - 1], mag[idx + w + 1])
            } else if angle < 5.0 * FRAC_PI_8 {
                (mag[idx - w], mag[idx + w])
            } else {
                (mag[idx - w + 1], mag[idx + w - 1])
            };

            // `>= n1 && > n2` retains single-pixel ridges and breaks exact 2-pixel ties cleanly.
            if m >= n1 && m > n2 {
                if m >= config.high_threshold {
                    state[idx] = 255;
                    queue.push_back((x, y));
                } else {
                    state[idx] = 1;
                }
            }
        }
    }

    // 8-connected hysteresis BFS from strong edge seeds.
    while let Some((x, y)) = queue.pop_front() {
        let y_min = y.saturating_sub(1);
        let y_max = (y + 1).min(h - 1);
        let x_min = x.saturating_sub(1);
        let x_max = (x + 1).min(w - 1);
        for ny in y_min..=y_max {
            let nrow = ny * w;
            for nx in x_min..=x_max {
                let nidx = nrow + nx;
                if state[nidx] == 1 {
                    state[nidx] = 255;
                    queue.push_back((nx, ny));
                }
            }
        }
    }

    for px in &mut state {
        if *px != 255 {
            *px = 0;
        }
    }

    GrayImage::from_vec(w, h, state)
}
