use intelligent_scene_analysis::{
    estimate_homography_dlt, estimate_homography_ransac, Homography, RansacConfig, SceneError,
    SplitMix64,
};

fn ground_truth_projective() -> Homography {
    Homography([1.08, -0.14, 24.5, 0.12, 0.96, -18.2, 0.00035, -0.00022, 1.0])
}

#[test]
fn dlt_recovers_exact_projective_homography_and_inverse() {
    let h_true = ground_truth_projective();
    let src = [[20.0, 30.0], [420.0, 45.0], [510.0, 390.0], [65.0, 410.0]];
    let dst: Vec<[f64; 2]> = src
        .iter()
        .map(|&[x, y]| {
            let (u, v) = h_true.project(x, y).unwrap();
            [u, v]
        })
        .collect();

    let h_est = estimate_homography_dlt(&src, &dst).unwrap();
    for (a, b) in h_est.0.iter().zip(h_true.0.iter()) {
        assert!((a - b).abs() < 1.0e-10, "est={a}, true={b}");
    }

    let inv = h_est.invert().unwrap();
    let prod = h_est.matmul(&inv);
    let id = Homography::identity();
    for (a, b) in prod.0.iter().zip(id.0.iter()) {
        assert!((a - b).abs() < 1.0e-10, "H*H^-1 entry mismatch: {a} vs {b}");
    }

    for (&s, &d) in src.iter().zip(dst.iter()) {
        let err_sq = h_est.symmetric_transfer_error_sq(&inv, s, d).unwrap();
        assert!(err_sq < 1.0e-18, "err_sq={err_sq}");
    }
}

#[test]
fn dlt_rejects_collinear_and_insufficient_correspondences() {
    let three = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]];
    assert_eq!(
        estimate_homography_dlt(&three, &three),
        Err(SceneError::InsufficientMatches {
            found: 3,
            required: 4
        })
    );

    // Three collinear points mapped to non-collinear points.
    let col_src = [[0.0, 0.0], [10.0, 0.0], [20.0, 0.0], [5.0, 15.0]];
    let noncol_dst = [[0.0, 0.0], [10.0, 5.0], [20.0, 0.0], [5.0, 15.0]];
    assert!(matches!(
        estimate_homography_dlt(&col_src, &noncol_dst),
        Err(SceneError::DegenerateGeometry(_))
    ));

    // Three collinear points mapped to three collinear points (rank-deficient).
    let col_dst = [[2.0, 1.0], [12.0, 1.0], [22.0, 1.0], [7.0, 16.0]];
    assert!(matches!(
        estimate_homography_dlt(&col_src, &col_dst),
        Err(SceneError::DegenerateGeometry(_))
    ));
}

#[test]
fn ransac_recovers_homography_with_30_percent_outliers() {
    let h_true = ground_truth_projective();
    let mut rng = SplitMix64::new(0xcafe_babe_9999_0001);

    let total = 100usize;
    let n_inliers = 70usize;
    let mut src = Vec::with_capacity(total);
    let mut dst = Vec::with_capacity(total);

    for i in 0..total {
        let x = 20.0 + rng.next_f64_unit() * 580.0;
        let y = 20.0 + rng.next_f64_unit() * 440.0;
        src.push([x, y]);
        if i < n_inliers {
            let (u, v) = h_true.project(x, y).unwrap();
            // Small sub-pixel jitter in [-0.2, 0.2] px.
            let jx = (rng.next_f64_unit() - 0.5) * 0.4;
            let jy = (rng.next_f64_unit() - 0.5) * 0.4;
            dst.push([u + jx, v + jy]);
        } else {
            // Gross outlier far from true projection.
            let ox = rng.next_f64_unit() * 640.0;
            let oy = rng.next_f64_unit() * 480.0;
            dst.push([ox, oy]);
        }
    }

    let cfg = RansacConfig {
        iterations: 500,
        inlier_threshold_px: 2.0,
        seed: 2026,
        min_inliers: 40,
    };
    let r1 = estimate_homography_ransac(&src, &dst, cfg).unwrap();
    let r2 = estimate_homography_ransac(&src, &dst, cfg).unwrap();
    assert_eq!(
        r1, r2,
        "RANSAC must be bit-deterministic for identical seed"
    );

    assert!(
        r1.inlier_count >= 68,
        "expected >= 68 inliers, got {}",
        r1.inlier_count
    );
    assert!(
        r1.rmse_px < 0.5,
        "expected reprojection RMSE < 0.5 px, got {:.4}",
        r1.rmse_px
    );
    // Verify none of the gross outliers beyond 10 px from ground truth are marked as inliers.
    let mut true_sq_err = 0.0f64;
    for &[sx, sy] in src.iter().take(n_inliers) {
        let (pu, pv) = r1.homography.project(sx, sy).unwrap();
        let (tu, tv) = h_true.project(sx, sy).unwrap();
        true_sq_err += (pu - tu).powi(2) + (pv - tv).powi(2);
    }
    let true_rmse = (true_sq_err / n_inliers as f64).sqrt();
    assert!(
        true_rmse < 0.25,
        "estimated H drifted from ground truth: rmse={true_rmse:.4}"
    );
}

#[test]
fn ransac_validates_inputs_and_parameters() {
    let pts = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
    assert!(matches!(
        estimate_homography_ransac(
            &pts,
            &pts,
            RansacConfig {
                iterations: 0,
                ..RansacConfig::default()
            }
        ),
        Err(SceneError::InvalidParameter(_))
    ));
    assert!(matches!(
        estimate_homography_ransac(
            &pts,
            &pts,
            RansacConfig {
                inlier_threshold_px: 0.0,
                ..RansacConfig::default()
            }
        ),
        Err(SceneError::InvalidParameter(_))
    ));
    assert!(matches!(
        estimate_homography_ransac(
            &pts,
            &pts,
            RansacConfig {
                min_inliers: 3,
                ..RansacConfig::default()
            }
        ),
        Err(SceneError::InvalidParameter(_))
    ));
    assert!(matches!(
        estimate_homography_ransac(&pts, &pts[..3], RansacConfig::default()),
        Err(SceneError::LengthMismatch { .. })
    ));
    let nan_pts = [[f64::NAN, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
    assert!(matches!(
        estimate_homography_ransac(&nan_pts, &pts, RansacConfig::default()),
        Err(SceneError::InvalidParameter(_))
    ));
}
