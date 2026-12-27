//! Projective homography estimation via Hartley-normalized DLT and SplitMix64 RANSAC.

use std::f64::consts::SQRT_2;

use crate::{SceneError, SplitMix64};

const MIN_DET: f64 = 1.0e-9;
const MIN_SCALE: f64 = 1.0e-12;

/// 3x3 planar projective homography matrix stored in row-major order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Homography(pub [f64; 9]);

impl Homography {
    /// Identity projective transformation.
    pub const fn identity() -> Self {
        Self([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
    }

    /// Projects a 2D Euclidean point `(x, y)` through `H`, returning `None` near the line at infinity.
    pub fn project(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        let h = &self.0;
        let w = h[6] * x + h[7] * y + h[8];
        if !w.is_finite() || w.abs() < MIN_SCALE {
            return None;
        }
        let u = (h[0] * x + h[1] * y + h[2]) / w;
        let v = (h[3] * x + h[4] * y + h[5]) / w;
        if u.is_finite() && v.is_finite() {
            Some((u, v))
        } else {
            None
        }
    }

    /// Computes the 3x3 matrix determinant `det(H)`.
    pub fn det(&self) -> f64 {
        let h = &self.0;
        h[0] * (h[4] * h[8] - h[5] * h[7]) - h[1] * (h[3] * h[8] - h[5] * h[6])
            + h[2] * (h[3] * h[7] - h[4] * h[6])
    }

    /// Computes `H^-1`, returning `None` if `H` is singular or non-finite.
    pub fn invert(&self) -> Option<Self> {
        let d = self.det();
        if !d.is_finite() || d.abs() < MIN_SCALE {
            return None;
        }
        let h = &self.0;
        let inv = [
            (h[4] * h[8] - h[5] * h[7]) / d,
            (h[2] * h[7] - h[1] * h[8]) / d,
            (h[1] * h[5] - h[2] * h[4]) / d,
            (h[5] * h[6] - h[3] * h[8]) / d,
            (h[0] * h[8] - h[2] * h[6]) / d,
            (h[2] * h[3] - h[0] * h[5]) / d,
            (h[3] * h[7] - h[4] * h[6]) / d,
            (h[1] * h[6] - h[0] * h[7]) / d,
            (h[0] * h[4] - h[1] * h[3]) / d,
        ];
        if inv.iter().all(|v| v.is_finite()) {
            Some(Self(inv))
        } else {
            None
        }
    }

    /// Multiplies two 3x3 homography matrices (`self * rhs`).
    pub fn matmul(&self, rhs: &Self) -> Self {
        let a = &self.0;
        let b = &rhs.0;
        let mut out = [0.0f64; 9];
        for r in 0..3 {
            for c in 0..3 {
                out[r * 3 + c] =
                    a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
            }
        }
        Self(out)
    }

    /// Computes squared symmetric transfer error `||H(src) - dst||^2 + ||H^-1(dst) - src||^2`.
    pub fn symmetric_transfer_error_sq(
        &self,
        inv: &Self,
        src: [f64; 2],
        dst: [f64; 2],
    ) -> Option<f64> {
        let (fx, fy) = self.project(src[0], src[1])?;
        let (bx, by) = inv.project(dst[0], dst[1])?;
        let dfx = fx - dst[0];
        let dfy = fy - dst[1];
        let dbx = bx - src[0];
        let dby = by - src[1];
        let err_sq = dfx * dfx + dfy * dfy + dbx * dbx + dby * dby;
        if err_sq.is_finite() {
            Some(err_sq)
        } else {
            None
        }
    }
}

/// Hartley isotropic point normalization: translates centroid to origin and scales mean radius to `sqrt(2)`.
pub fn normalize_points(
    points: &[[f64; 2]],
) -> Result<(Vec<[f64; 2]>, Homography, Homography), SceneError> {
    if points.is_empty() {
        return Err(SceneError::DegenerateGeometry("empty point set"));
    }
    let mut mx = 0.0f64;
    let mut my = 0.0f64;
    for &[x, y] in points {
        if !x.is_finite() || !y.is_finite() {
            return Err(SceneError::InvalidParameter(
                "point coordinates must be finite",
            ));
        }
        mx += x;
        my += y;
    }
    let n = points.len() as f64;
    mx /= n;
    my /= n;

    let mut mean_dist = 0.0f64;
    for &[x, y] in points {
        mean_dist += (x - mx).hypot(y - my);
    }
    mean_dist /= n;
    if !mean_dist.is_finite() || mean_dist < MIN_SCALE {
        return Err(SceneError::DegenerateGeometry(
            "points are coincident or degenerate",
        ));
    }

    let s = SQRT_2 / mean_dist;
    let inv_s = mean_dist / SQRT_2;
    let t = Homography([s, 0.0, -s * mx, 0.0, s, -s * my, 0.0, 0.0, 1.0]);
    let t_inv = Homography([inv_s, 0.0, mx, 0.0, inv_s, my, 0.0, 0.0, 1.0]);
    let norm = points
        .iter()
        .map(|&[x, y]| [s * (x - mx), s * (y - my)])
        .collect();
    Ok((norm, t, t_inv))
}

/// Returns `(eigenvector, lambda_min, lambda_second, lambda_max)` of a symmetric 9x9 matrix
/// via cyclic Jacobi rotations.
fn smallest_eigenvector_9x9(mut a: [[f64; 9]; 9]) -> ([f64; 9], f64, f64, f64) {
    let mut v = [[0.0f64; 9]; 9];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }

    let mut scale = 0.0f64;
    for (i, row) in a.iter().enumerate() {
        scale += row[i].abs();
    }
    let tol = 1.0e-15 * scale.max(1.0);

    for _sweep in 0..100 {
        let mut max_off = 0.0f64;
        for (p, row) in a.iter().enumerate().take(8) {
            for &val in row.iter().skip(p + 1) {
                max_off = max_off.max(val.abs());
            }
        }
        if max_off <= tol {
            break;
        }

        for p in 0..8 {
            for q in (p + 1)..9 {
                let apq = a[p][q];
                if apq.abs() <= 1.0e-18 * scale.max(1.0) {
                    continue;
                }
                let tau = (a[q][q] - a[p][p]) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + tau.hypot(1.0))
                } else {
                    -1.0 / (-tau + tau.hypot(1.0))
                };
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;

                a[p][p] -= t * apq;
                a[q][q] += t * apq;
                a[p][q] = 0.0;
                a[q][p] = 0.0;

                let mut col_p = [0.0f64; 9];
                let mut col_q = [0.0f64; 9];
                for (r, row) in a.iter_mut().enumerate() {
                    if r != p && r != q {
                        let arp = row[p];
                        let arq = row[q];
                        let nrp = c * arp - s * arq;
                        let nrq = s * arp + c * arq;
                        row[p] = nrp;
                        row[q] = nrq;
                        col_p[r] = nrp;
                        col_q[r] = nrq;
                    }
                }
                for (r, (&np, &nq)) in col_p.iter().zip(col_q.iter()).enumerate() {
                    if r != p && r != q {
                        a[p][r] = np;
                        a[q][r] = nq;
                    }
                }
                for row in &mut v {
                    let vrp = row[p];
                    let vrq = row[q];
                    row[p] = c * vrp - s * vrq;
                    row[q] = s * vrp + c * vrq;
                }
            }
        }
    }

    let mut eigvals = [(0.0f64, 0usize); 9];
    for (i, row) in a.iter().enumerate() {
        eigvals[i] = (row[i], i);
    }
    eigvals.sort_by(|x, y| x.0.total_cmp(&y.0).then_with(|| x.1.cmp(&y.1)));

    let min_idx = eigvals[0].1;
    let mut vec = [0.0f64; 9];
    for (r, slot) in vec.iter_mut().enumerate() {
        *slot = v[r][min_idx];
    }
    (vec, eigvals[0].0, eigvals[1].0, eigvals[8].0)
}

/// Estimates a projective homography from `>= 4` correspondences using Hartley-normalized DLT.
pub fn estimate_homography_dlt(
    src: &[[f64; 2]],
    dst: &[[f64; 2]],
) -> Result<Homography, SceneError> {
    if src.len() != dst.len() {
        return Err(SceneError::LengthMismatch {
            expected: src.len(),
            actual: dst.len(),
        });
    }
    if src.len() < 4 {
        return Err(SceneError::InsufficientMatches {
            found: src.len(),
            required: 4,
        });
    }

    let (src_n, t_src, _) = normalize_points(src)?;
    let (dst_n, _, t_dst_inv) = normalize_points(dst)?;

    // Form symmetric 9x9 normal matrix M = A^T A directly without allocating 2N x 9.
    let mut ata = [[0.0f64; 9]; 9];
    for (&[x, y], &[u, v]) in src_n.iter().zip(dst_n.iter()) {
        let r1 = [-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u];
        let r2 = [0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v];
        for (i, row) in ata.iter_mut().enumerate() {
            for (j, slot) in row.iter_mut().enumerate() {
                *slot += r1[i] * r1[j] + r2[i] * r2[j];
            }
        }
    }

    let (eigvec, _lambda_min, lambda_second, lambda_max) = smallest_eigenvector_9x9(ata);
    if !lambda_max.is_finite() || lambda_max <= MIN_SCALE || lambda_second <= 1.0e-10 * lambda_max {
        return Err(SceneError::DegenerateGeometry(
            "rank-deficient DLT system (collinear or underdetermined correspondences)",
        ));
    }

    let h_norm = Homography(eigvec);
    if !h_norm.0.iter().all(|v| v.is_finite()) || h_norm.det().abs() < MIN_DET {
        return Err(SceneError::DegenerateGeometry(
            "singular normalized homography (collinear or degenerate correspondences)",
        ));
    }

    let mut h = t_dst_inv.matmul(&h_norm).matmul(&t_src);
    let norm_scale = if h.0[8].abs() > MIN_SCALE {
        h.0[8]
    } else {
        let frob = h.0.iter().map(|v| v * v).sum::<f64>().sqrt();
        if frob < MIN_SCALE || !frob.is_finite() {
            return Err(SceneError::DegenerateGeometry("zero homography matrix"));
        }
        frob
    };
    for entry in &mut h.0 {
        *entry /= norm_scale;
    }
    if !h.0.iter().all(|v| v.is_finite()) || h.det().abs() < MIN_DET {
        return Err(SceneError::DegenerateGeometry(
            "near-singular homography (|det(H)| < 1e-9)",
        ));
    }

    Ok(h)
}

/// Configuration for deterministic SplitMix64 RANSAC homography estimation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RansacConfig {
    /// Number of minimal 4-point hypotheses to draw (`>= 1`).
    pub iterations: usize,
    /// Symmetric transfer error threshold in pixels (`> 0.0`).
    pub inlier_threshold_px: f64,
    /// Deterministic PRNG seed for 4-point sampling.
    pub seed: u64,
    /// Minimum inliers required to accept a model (`>= 4`).
    pub min_inliers: usize,
}

impl Default for RansacConfig {
    fn default() -> Self {
        Self {
            iterations: 500,
            inlier_threshold_px: 3.0,
            seed: 42,
            min_inliers: 4,
        }
    }
}

/// Output of RANSAC homography estimation.
#[derive(Debug, Clone, PartialEq)]
pub struct RansacResult {
    /// Refined homography fitted across all accepted inliers.
    pub homography: Homography,
    /// Boolean mask aligned with input correspondences (`true` = inlier).
    pub inliers: Vec<bool>,
    /// Number of accepted inliers.
    pub inlier_count: usize,
    /// Forward reprojection RMSE (in pixels) evaluated over accepted inliers.
    pub rmse_px: f64,
}

fn is_quad_degenerate(pts: &[[f64; 2]; 4]) -> bool {
    const TRIPLES: [(usize, usize, usize); 4] = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)];
    for (a, b, c) in TRIPLES {
        let abx = pts[b][0] - pts[a][0];
        let aby = pts[b][1] - pts[a][1];
        let acx = pts[c][0] - pts[a][0];
        let acy = pts[c][1] - pts[a][1];
        let cross = (abx * acy - aby * acx).abs();
        let edge_scale = (abx * abx + aby * aby) + (acx * acx + acy * acy);
        if edge_scale <= 1.0e-18 || cross <= 1.0e-9 * edge_scale {
            return true;
        }
    }
    false
}

fn evaluate_model(
    h: &Homography,
    inv: &Homography,
    src: &[[f64; 2]],
    dst: &[[f64; 2]],
    thresh_sq: f64,
) -> (Vec<bool>, usize, f64) {
    let mut mask = vec![false; src.len()];
    let mut count = 0usize;
    let mut err_sum = 0.0f64;
    for ((&s, &d), slot) in src.iter().zip(dst.iter()).zip(mask.iter_mut()) {
        if let Some(err_sq) = h.symmetric_transfer_error_sq(inv, s, d) {
            if err_sq <= thresh_sq {
                *slot = true;
                count += 1;
                err_sum += err_sq;
            }
        }
    }
    (mask, count, err_sum)
}

fn compute_forward_rmse(
    h: &Homography,
    src: &[[f64; 2]],
    dst: &[[f64; 2]],
    mask: &[bool],
) -> Result<f64, SceneError> {
    let mut sq_sum = 0.0f64;
    let mut count = 0usize;
    for ((&s, &d), &is_inlier) in src.iter().zip(dst.iter()).zip(mask.iter()) {
        if !is_inlier {
            continue;
        }
        let (fx, fy) = h.project(s[0], s[1]).ok_or(SceneError::DegenerateGeometry(
            "inlier projected to infinity during RMSE calculation",
        ))?;
        let dx = fx - d[0];
        let dy = fy - d[1];
        sq_sum += dx * dx + dy * dy;
        count += 1;
    }
    if count == 0 {
        return Err(SceneError::DegenerateGeometry("no inliers for RMSE"));
    }
    Ok((sq_sum / count as f64).sqrt())
}

/// Estimates a robust homography using 4-point Normalized DLT inside a deterministic RANSAC loop.
pub fn estimate_homography_ransac(
    src: &[[f64; 2]],
    dst: &[[f64; 2]],
    config: RansacConfig,
) -> Result<RansacResult, SceneError> {
    if src.len() != dst.len() {
        return Err(SceneError::LengthMismatch {
            expected: src.len(),
            actual: dst.len(),
        });
    }
    if config.iterations == 0 {
        return Err(SceneError::InvalidParameter("iterations must be >= 1"));
    }
    if !config.inlier_threshold_px.is_finite() || config.inlier_threshold_px <= 0.0 {
        return Err(SceneError::InvalidParameter(
            "inlier_threshold_px must be finite and > 0.0",
        ));
    }
    if config.min_inliers < 4 {
        return Err(SceneError::InvalidParameter("min_inliers must be >= 4"));
    }
    if src.len() < config.min_inliers {
        return Err(SceneError::InsufficientMatches {
            found: src.len(),
            required: config.min_inliers,
        });
    }
    for (&[sx, sy], &[dx, dy]) in src.iter().zip(dst.iter()) {
        if !sx.is_finite() || !sy.is_finite() || !dx.is_finite() || !dy.is_finite() {
            return Err(SceneError::InvalidParameter(
                "all correspondence coordinates must be finite",
            ));
        }
    }

    let n = src.len();
    let thresh_sq = config.inlier_threshold_px * config.inlier_threshold_px;
    let mut rng = SplitMix64::new(config.seed);

    let mut best_h: Option<Homography> = None;
    let mut best_mask: Vec<bool> = Vec::new();
    let mut best_count = 0usize;
    let mut best_err_sum = f64::INFINITY;

    for _ in 0..config.iterations {
        let mut idx = [0usize; 4];
        for k in 0..4 {
            loop {
                let candidate = rng.gen_range(n);
                if !idx[..k].contains(&candidate) {
                    idx[k] = candidate;
                    break;
                }
            }
        }
        let s_quad = [src[idx[0]], src[idx[1]], src[idx[2]], src[idx[3]]];
        let d_quad = [dst[idx[0]], dst[idx[1]], dst[idx[2]], dst[idx[3]]];
        if is_quad_degenerate(&s_quad) || is_quad_degenerate(&d_quad) {
            continue;
        }
        let Ok(h) = estimate_homography_dlt(&s_quad, &d_quad) else {
            continue;
        };
        let Some(inv) = h.invert() else {
            continue;
        };
        let (mask, count, err_sum) = evaluate_model(&h, &inv, src, dst, thresh_sq);
        if count > best_count || (count == best_count && count > 0 && err_sum < best_err_sum) {
            best_h = Some(h);
            best_mask = mask;
            best_count = count;
            best_err_sum = err_sum;
        }
    }

    let mut final_h = best_h.ok_or(SceneError::DegenerateGeometry(
        "no valid 4-point homography found during RANSAC",
    ))?;
    if best_count < config.min_inliers {
        return Err(SceneError::DegenerateGeometry(
            "RANSAC inlier count below min_inliers",
        ));
    }

    // Refit Normalized DLT across all best inliers.
    let inlier_src: Vec<[f64; 2]> = src
        .iter()
        .zip(best_mask.iter())
        .filter_map(|(&p, &ok)| ok.then_some(p))
        .collect();
    let inlier_dst: Vec<[f64; 2]> = dst
        .iter()
        .zip(best_mask.iter())
        .filter_map(|(&p, &ok)| ok.then_some(p))
        .collect();

    if let Ok(refined) = estimate_homography_dlt(&inlier_src, &inlier_dst) {
        if let Some(ref_inv) = refined.invert() {
            let (ref_mask, ref_count, ref_err) =
                evaluate_model(&refined, &ref_inv, src, dst, thresh_sq);
            if ref_count > best_count || (ref_count == best_count && ref_err <= best_err_sum) {
                final_h = refined;
                best_mask = ref_mask;
                best_count = ref_count;
            }
        }
    }

    let rmse_px = compute_forward_rmse(&final_h, src, dst, &best_mask)?;
    Ok(RansacResult {
        homography: final_h,
        inliers: best_mask,
        inlier_count: best_count,
        rmse_px,
    })
}
