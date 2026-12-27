use intelligent_scene_analysis::{
    disparity_to_depth, reproject_point_3d, stereo_sad_disparity, GrayImage, SceneError,
    SplitMix64, StereoCamera, StereoConfig,
};

/// Smooth continuous procedural texture evaluated at arbitrary sub-pixel `(x, y)` coordinates.
fn procedural_texture(x: f64, y: f64) -> u8 {
    let v = 128.0
        + 42.0 * (x * 0.27 + 0.3 * (y * 0.19).sin()).sin()
        + 36.0 * (y * 0.31 + 0.4 * (x * 0.13).cos()).cos()
        + 26.0 * ((x * 0.53 - y * 0.41).sin())
        + 18.0 * ((x * 0.17 + y * 0.61).cos());
    v.round().clamp(0.0, 255.0) as u8
}

fn synthetic_stereo_pair(w: usize, h: usize, shift_px: f64) -> (GrayImage, GrayImage) {
    let mut left = Vec::with_capacity(w * h);
    let mut right = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let xf = x as f64;
            let yf = y as f64;
            left.push(procedural_texture(xf, yf));
            // Rectified stereo: object at x in left appears at x - d in right => R(u) = L(u + d).
            right.push(procedural_texture(xf + shift_px, yf));
        }
    }
    (
        GrayImage::from_vec(w, h, left).unwrap(),
        GrayImage::from_vec(w, h, right).unwrap(),
    )
}

#[test]
fn stereo_subpixel_textured_shift_mae_under_quarter_pixel() {
    let (w, h) = (160, 96);
    let true_disp = 10.25f64;
    let (left, right) = synthetic_stereo_pair(w, h, true_disp);
    let cfg = StereoConfig {
        max_disparity: 24,
        window_radius: 4,
        lr_consistency_px: Some(1.0),
    };

    let disp = stereo_sad_disparity(&left, &right, cfg).unwrap();
    let x_start = cfg.max_disparity + cfg.window_radius;
    let x_end = w - cfg.window_radius;
    let y_start = cfg.window_radius;
    let y_end = h - cfg.window_radius;

    let mut total = 0usize;
    let mut valid = 0usize;
    let mut abs_err_sum = 0.0f64;
    for y in y_start..y_end {
        for x in x_start..x_end {
            total += 1;
            if let Some(d_px) = disp.disparity_px(x, y) {
                valid += 1;
                abs_err_sum += (f64::from(d_px) - true_disp).abs();
            }
        }
    }

    let valid_ratio = valid as f64 / total as f64;
    assert!(
        valid_ratio >= 0.95,
        "expected >= 95% valid interior pixels, got {valid}/{total} ({valid_ratio:.3})"
    );
    let mae = abs_err_sum / valid as f64;
    assert!(
        mae < 0.25,
        "expected stereo disparity MAE < 0.25 px, got {mae:.4}"
    );

    let preview = disp.to_preview_gray(cfg.max_disparity);
    assert_eq!(preview.width(), w);
    assert_eq!(preview.height(), h);
    assert!(*preview.get(x_start + 10, y_start + 10).unwrap() > 0);
}

#[test]
fn sliding_window_sad_matches_bruteforce_reference() {
    let (w, h) = (32, 24);
    let mut rng = SplitMix64::new(0x1357_9bdf_2468_ace0);
    let mut left_data = vec![0u8; w * h];
    let mut right_data = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            left_data[y * w + x] = (rng.next_u64() & 0xff) as u8;
        }
    }
    let true_shift = 5usize;
    for y in 0..h {
        for x in 0..w {
            let sx = (x + true_shift).min(w - 1);
            right_data[y * w + x] = left_data[y * w + sx];
        }
    }
    let left = GrayImage::from_vec(w, h, left_data).unwrap();
    let right = GrayImage::from_vec(w, h, right_data).unwrap();

    let cfg = StereoConfig {
        max_disparity: 10,
        window_radius: 2,
        lr_consistency_px: None,
    };
    let fast_disp = stereo_sad_disparity(&left, &right, cfg).unwrap();

    // Verify exact integer winner match vs direct brute-force SAD in the interior.
    let r = cfg.window_radius as isize;
    for y in cfg.window_radius..(h - cfg.window_radius) {
        for x in (cfg.max_disparity + cfg.window_radius)..(w - cfg.window_radius) {
            let mut best_d = 0usize;
            let mut best_c = u32::MAX;
            for d in 0..cfg.max_disparity {
                let mut sad = 0u32;
                for dy in -r..=r {
                    for dx in -r..=r {
                        let lx = (x as isize + dx) as usize;
                        let ly = (y as isize + dy) as usize;
                        let lv = *left.get(lx, ly).unwrap();
                        let rv = *right.get(lx - d, ly).unwrap();
                        sad += u32::from(lv.abs_diff(rv));
                    }
                }
                if sad < best_c {
                    best_c = sad;
                    best_d = d;
                }
            }
            let got = fast_disp.disparity_px(x, y).unwrap();
            assert!(
                (got - best_d as f32).abs() <= 0.5,
                "at ({x},{y}) expected ~{best_d}, got {got}"
            );
        }
    }
}

#[test]
fn lr_consistency_masks_occluded_step_discontinuity() {
    let (w, h) = (96, 48);
    let mut left_data = vec![0u8; w * h];
    let mut right_data = vec![0u8; w * h];
    // Background at disparity 3, foreground stripe (x in 48..76 in left) at disparity 12.
    for y in 0..h {
        for x in 0..w {
            left_data[y * w + x] = procedural_texture(x as f64 * 1.3, y as f64 * 1.3);
            right_data[y * w + x] = procedural_texture((x + 3) as f64 * 1.3, y as f64 * 1.3);
        }
    }
    for y in 8..(h - 8) {
        for x in 48..76 {
            let v = procedural_texture(x as f64 * 2.1 + 100.0, y as f64 * 2.1 + 50.0);
            left_data[y * w + x] = v;
            right_data[y * w + (x - 12)] = v;
        }
    }
    let left = GrayImage::from_vec(w, h, left_data).unwrap();
    let right = GrayImage::from_vec(w, h, right_data).unwrap();

    let with_lr = stereo_sad_disparity(
        &left,
        &right,
        StereoConfig {
            max_disparity: 18,
            window_radius: 3,
            lr_consistency_px: Some(1.0),
        },
    )
    .unwrap();
    let no_lr = stereo_sad_disparity(
        &left,
        &right,
        StereoConfig {
            max_disparity: 18,
            window_radius: 3,
            lr_consistency_px: None,
        },
    )
    .unwrap();

    let mut masked_by_lr = 0usize;
    for y in 12..(h - 12) {
        for x in 36..52 {
            if no_lr.raw_at(x, y) != Some(0) && with_lr.raw_at(x, y) == Some(0) {
                masked_by_lr += 1;
            }
        }
    }
    assert!(
        masked_by_lr > 10,
        "L-R check should reject occluded disparity pixels near foreground boundary, got {masked_by_lr}"
    );
}

#[test]
fn depth_projection_and_parameter_validation() {
    let (left, right) = synthetic_stereo_pair(48, 32, 8.0);
    let disp = stereo_sad_disparity(
        &left,
        &right,
        StereoConfig {
            max_disparity: 16,
            window_radius: 3,
            lr_consistency_px: Some(1.0),
        },
    )
    .unwrap();
    let depth = disparity_to_depth(&disp, 500.0, 0.12).unwrap();
    // Invalid x=0 pixels map to +infinity.
    assert!(depth.get(0, 16).unwrap().is_infinite());
    // Valid interior pixel with d=8.0 -> Z = 500 * 0.12 / 8.0 = 7.5 m.
    let z_mid = *depth.get(30, 16).unwrap();
    assert!(
        (z_mid - 7.5).abs() < 0.25,
        "expected depth ~7.5 m, got {z_mid}"
    );

    let cam = StereoCamera {
        focal_length_px: 500.0,
        baseline_m: 0.12,
        cx: 24.0,
        cy: 16.0,
    };
    let pt = reproject_point_3d(34.0, 26.0, 8.0, cam).unwrap();
    assert!((pt[2] - 7.5).abs() < 1.0e-5);
    assert!((pt[0] - 0.15).abs() < 1.0e-5);
    assert!((pt[1] - 0.15).abs() < 1.0e-5);
    assert_eq!(reproject_point_3d(34.0, 26.0, 0.0, cam), None);

    // Parameter errors.
    let wrong_size = GrayImage::new(10, 10, 0).unwrap();
    assert!(matches!(
        stereo_sad_disparity(&left, &wrong_size, StereoConfig::default()),
        Err(SceneError::InvalidParameter(_))
    ));
    assert!(matches!(
        stereo_sad_disparity(
            &left,
            &right,
            StereoConfig {
                max_disparity: 0,
                ..StereoConfig::default()
            }
        ),
        Err(SceneError::InvalidParameter(_))
    ));
    assert!(matches!(
        stereo_sad_disparity(
            &left,
            &right,
            StereoConfig {
                window_radius: 65,
                ..StereoConfig::default()
            }
        ),
        Err(SceneError::InvalidParameter(_))
    ));
    assert!(matches!(
        stereo_sad_disparity(
            &left,
            &right,
            StereoConfig {
                lr_consistency_px: Some(-0.5),
                ..StereoConfig::default()
            }
        ),
        Err(SceneError::InvalidParameter(_))
    ));
    assert!(matches!(
        disparity_to_depth(&disp, 0.0, 0.12),
        Err(SceneError::InvalidParameter(_))
    ));
    assert!(matches!(
        disparity_to_depth(&disp, 500.0, f32::NAN),
        Err(SceneError::InvalidParameter(_))
    ));
}
