use intelligent_scene_analysis::{
    canny_edges, compute_brief, connected_components_8, decode_pgm_p5, decode_ppm_p6,
    disparity_to_depth, estimate_homography_dlt, estimate_homography_ransac, fast9_corners,
    gaussian_kernel_1d, harris_corners, match_brief, normalize_points, reproject_point_3d,
    stereo_sad_disparity, BriefDesc, BriefPattern, CannyConfig, DisparityMap, FastConfig,
    GrayImage, HarrisConfig, Homography, Image, Keypoint, RansacConfig, RgbImage, SceneError,
    SplitMix64, StereoCamera, StereoConfig,
};

#[test]
fn subnormal_scaled_homography_preserves_projection() {
    let tiny = f64::from_bits(1);
    let h = Homography([tiny, 0.0, 0.0, 0.0, tiny, 0.0, 0.0, 0.0, tiny]);
    let (u, v) = h
        .project(2.0, 3.0)
        .expect("subnormal-scaled identity should project cleanly");
    assert!((u - 2.0).abs() <= 1.0e-12);
    assert!((v - 3.0).abs() <= 1.0e-12);
}

#[test]
fn non_finite_and_zero_homography_coefficients_return_none() {
    let cases = [
        Homography([0.0; 9]),
        Homography([f64::NAN, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
        Homography([f64::INFINITY, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
        Homography([1.0, 0.0, 0.0, 0.0, f64::NEG_INFINITY, 0.0, 0.0, 0.0, 1.0]),
    ];
    for h in cases {
        assert_eq!(h.project(1.0, 1.0), None);
        assert_eq!(h.invert(), None);
    }
    let id = Homography::identity();
    assert_eq!(id.project(f64::NAN, 1.0), None);
    assert_eq!(id.project(1.0, f64::INFINITY), None);
}

#[test]
fn oversized_image_allocation_returns_err_instead_of_aborting() {
    let err_cap = Image::<u8>::new((isize::MAX as usize) + 1, 1, 1)
        .expect_err("capacity above isize::MAX must fail deterministically");
    assert!(matches!(err_cap, SceneError::DimensionOverflow { .. }));

    #[cfg(target_pointer_width = "64")]
    {
        let err = Image::<u8>::new(isize::MAX as usize, 1, 1).expect_err(
            "isize::MAX allocation on 64-bit must fail gracefully via try_reserve_exact",
        );
        assert!(matches!(err, SceneError::DimensionOverflow { .. }));
    }

    let err_zero = Image::<u8>::new(0, 10, 0).expect_err("zero width must fail");
    assert!(matches!(err_zero, SceneError::InvalidDimensions { .. }));

    let err_mul = Image::<u8>::new(usize::MAX, 2, 0).expect_err("overflowing product must fail");
    assert!(matches!(err_mul, SceneError::DimensionOverflow { .. }));

    let err_rgb = RgbImage::from_vec(usize::MAX / 2, 1, Vec::new())
        .expect_err("overflowing RGB byte length must fail");
    assert!(matches!(err_rgb, SceneError::DimensionOverflow { .. }));
}

#[test]
fn malformed_pnm_headers_and_fuzz_inputs_never_panic() {
    let bad_inputs: &[&[u8]] = &[
        b"",
        b"P5",
        b"P5\n",
        b"P5\n0 1\n255\n",
        b"P5\n1 0\n255\n",
        b"P5\n99999999999999999999999 1\n255\n",
        b"P5\n18446744073709551615 2\n255\n",
        b"P5\n2 2\n65535\n\x00\x00\x00\x00",
        b"P5\n2 2\n255",
        b"P5\n2 2\n255\n\x01\x02",
        b"P5\n\xff 1\n255\n\x00",
        b"P6\n1 1\n255\n\x00\x01",
        b"P2\n1 1\n255\n0\n",
    ];
    for &raw in bad_inputs {
        assert!(decode_pgm_p5(raw).is_err());
        assert!(decode_ppm_p6(raw).is_err());
    }

    // Deterministic pseudo-random byte streams must never panic in either decoder.
    let mut rng = SplitMix64::new(0xBAD5_EED0_2026_0001);
    for _ in 0..256 {
        let len = rng.gen_range(64);
        let mut buf = Vec::with_capacity(len);
        for _ in 0..len {
            buf.push((rng.next_u64() & 0xff) as u8);
        }
        let _ = decode_pgm_p5(&buf);
        let _ = decode_ppm_p6(&buf);
    }
}

#[test]
fn non_finite_and_degenerate_parameters_are_rejected_cleanly() {
    assert!(gaussian_kernel_1d(0.0).is_err());
    assert!(gaussian_kernel_1d(-1.0).is_err());
    assert!(gaussian_kernel_1d(f32::NAN).is_err());
    assert!(gaussian_kernel_1d(f32::INFINITY).is_err());
    assert!(gaussian_kernel_1d(101.0).is_err());

    let tiny = GrayImage::new(2, 2, 128).unwrap();
    assert!(canny_edges(
        &tiny,
        CannyConfig {
            sigma: 1.0,
            low_threshold: f32::NAN,
            high_threshold: 10.0,
        }
    )
    .is_err());
    assert!(harris_corners(
        &tiny,
        HarrisConfig {
            k: 0.25,
            ..HarrisConfig::default()
        }
    )
    .is_err());
    assert!(harris_corners(
        &tiny,
        HarrisConfig {
            threshold: f32::NAN,
            ..HarrisConfig::default()
        }
    )
    .is_err());
    assert!(fast9_corners(&tiny, FastConfig::default()).is_empty());

    let pattern = BriefPattern::default();
    let kps = [
        Keypoint {
            x: f32::NAN,
            y: 16.0,
            response: 1.0,
        },
        Keypoint {
            x: f32::INFINITY,
            y: 16.0,
            response: 1.0,
        },
        Keypoint {
            x: -10.0,
            y: 16.0,
            response: 1.0,
        },
    ];
    let img32 = GrayImage::new(32, 32, 42).unwrap();
    assert!(compute_brief(&img32, &kps, &pattern).unwrap().is_empty());
    assert!(match_brief(&[BriefDesc([0; 4])], &[BriefDesc([0; 4])], f32::NAN, None).is_err());
    assert!(match_brief(&[BriefDesc([0; 4])], &[BriefDesc([0; 4])], 0.0, None).is_err());
    assert!(match_brief(&[BriefDesc([0; 4])], &[BriefDesc([0; 4])], 1.1, None).is_err());

    // Geometry degenerate / non-finite cases.
    assert!(normalize_points(&[]).is_err());
    assert!(normalize_points(&[[f64::NAN, 0.0], [1.0, 1.0]]).is_err());
    assert!(normalize_points(&[[5.0, 5.0], [5.0, 5.0]]).is_err());
    let collinear = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]];
    assert!(estimate_homography_dlt(&collinear, &collinear).is_err());
    assert!(estimate_homography_ransac(
        &collinear,
        &collinear,
        RansacConfig {
            iterations: 0,
            ..RansacConfig::default()
        }
    )
    .is_err());
    assert!(estimate_homography_ransac(
        &collinear,
        &collinear,
        RansacConfig {
            inlier_threshold_px: 1.0e200,
            ..RansacConfig::default()
        }
    )
    .is_err());

    // Stereo / depth / 3D projection boundary checks.
    assert!(stereo_sad_disparity(
        &tiny,
        &img32,
        StereoConfig {
            max_disparity: 4,
            window_radius: 1,
            lr_consistency_px: Some(1.0),
        }
    )
    .is_err());
    assert!(stereo_sad_disparity(
        &tiny,
        &tiny,
        StereoConfig {
            max_disparity: 0,
            window_radius: 1,
            lr_consistency_px: None,
        }
    )
    .is_err());
    assert!(stereo_sad_disparity(
        &tiny,
        &tiny,
        StereoConfig {
            max_disparity: 4,
            window_radius: 65,
            lr_consistency_px: None,
        }
    )
    .is_err());
    let disp = DisparityMap(Image::new(2, 2, 16u16).unwrap());
    assert!(disparity_to_depth(&disp, f32::NAN, 0.1).is_err());
    assert!(disparity_to_depth(&disp, 500.0, 0.0).is_err());
    assert!(disparity_to_depth(&disp, f32::MAX, f32::MAX).is_err());
    let cam = StereoCamera {
        focal_length_px: 500.0,
        baseline_m: 0.1,
        cx: 1.0,
        cy: 1.0,
    };
    assert_eq!(reproject_point_3d(1.0, 1.0, 0.0, cam), None);
    assert_eq!(reproject_point_3d(f32::NAN, 1.0, 2.0, cam), None);

    // CCL on all-zero and 1x1 foreground masks.
    let ccl_zero = connected_components_8(&GrayImage::new(1, 1, 0).unwrap(), 1).unwrap();
    assert!(ccl_zero.components.is_empty());
    let ccl_one = connected_components_8(&GrayImage::new(1, 1, 255).unwrap(), 1).unwrap();
    assert_eq!(ccl_one.components.len(), 1);
    assert_eq!(ccl_one.components[0].area, 1);
}
