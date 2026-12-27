use intelligent_scene_analysis::{
    canny_edges, gaussian_blur, gaussian_kernel_1d, sobel_gradients, BorderMode, CannyConfig,
    GrayImage, ImageF32, SceneError,
};

#[test]
fn gaussian_kernel_and_blur_invariants() {
    let k = gaussian_kernel_1d(1.5).unwrap();
    assert_eq!(k.len() % 2, 1);
    let sum: f32 = k.iter().sum();
    assert!((sum - 1.0).abs() < 1e-5, "sum={sum}");
    for i in 0..(k.len() / 2) {
        assert!((k[i] - k[k.len() - 1 - i]).abs() < 1e-6);
    }

    // Invalid sigma parameters.
    for bad in [0.0, -1.0, f32::NAN, f32::INFINITY, 101.0] {
        assert!(matches!(
            gaussian_kernel_1d(bad),
            Err(SceneError::InvalidParameter(_))
        ));
    }

    // Constant image stays constant under BorderMode::Clamp.
    let constant = ImageF32::new(17, 13, 42.5).unwrap();
    let blurred = gaussian_blur(&constant, 1.4, BorderMode::Clamp).unwrap();
    for &v in blurred.as_slice() {
        assert!((v - 42.5).abs() < 1e-4, "v={v}");
    }

    // Narrow image (w <= 2*radius) works without panic.
    let tiny = ImageF32::from_vec(2, 2, vec![10.0, 20.0, 30.0, 40.0]).unwrap();
    let blurred_tiny = gaussian_blur(&tiny, 2.0, BorderMode::Zero).unwrap();
    assert_eq!(blurred_tiny.width(), 2);
    assert_eq!(blurred_tiny.height(), 2);
}

#[test]
fn sobel_matches_analytical_linear_ramp() {
    let (w, h) = (16, 12);
    let mut data = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            data.push(3.0 * x as f32 + 5.0 * y as f32);
        }
    }
    let ramp = ImageF32::from_vec(w, h, data).unwrap();
    let out = sobel_gradients(&ramp).unwrap();

    // Interior of linear ramp has exact Sobel responses: Gx = 8 * 3 = 24, Gy = 8 * 5 = 40.
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let gx = *out.gx.get(x, y).unwrap();
            let gy = *out.gy.get(x, y).unwrap();
            let mag = *out.magnitude.get(x, y).unwrap();
            assert!((gx - 24.0).abs() < 1e-4, "gx={gx} at ({x},{y})");
            assert!((gy - 40.0).abs() < 1e-4, "gy={gy} at ({x},{y})");
            assert!((mag - 24.0f32.hypot(40.0)).abs() < 1e-4);
        }
    }

    // Tiny 1x1 and constant f32::MAX images across widths 1, 2, 3 produce exact zero gradients without NaN.
    for w_test in [1usize, 2, 3] {
        let max_img = ImageF32::new(w_test, 3, f32::MAX).unwrap();
        let max_out = sobel_gradients(&max_img).unwrap();
        assert!(max_out.gx.as_slice().iter().all(|&v| v == 0.0));
        assert!(max_out.gy.as_slice().iter().all(|&v| v == 0.0));
        assert!(max_out.magnitude.as_slice().iter().all(|&v| v == 0.0));
    }
}

#[test]
fn canny_step_edges_localized_within_one_pixel() {
    let (w, h) = (64, 64);

    // Vertical step at x = 32.
    let mut vert = GrayImage::new(w, h, 20).unwrap();
    for y in 0..h {
        for x in 32..w {
            vert.set(x, y, 220).unwrap();
        }
    }
    let cfg = CannyConfig {
        sigma: 1.2,
        low_threshold: 40.0,
        high_threshold: 100.0,
    };
    let v_edges = canny_edges(&vert, cfg).unwrap();
    let mut v_count = 0usize;
    for y in 4..(h - 4) {
        let mut row_edges = 0usize;
        for x in 0..w {
            if *v_edges.get(x, y).unwrap() == 255 {
                let err = (x as isize - 32).abs();
                assert!(err <= 1, "vertical edge at x={x}, expected ~32");
                row_edges += 1;
                v_count += 1;
            }
        }
        assert!(row_edges >= 1, "missing vertical edge at row y={y}");
    }
    assert!(v_count >= h - 8);

    // Horizontal step at y = 24.
    let mut horiz = GrayImage::new(w, h, 30).unwrap();
    for y in 24..h {
        for x in 0..w {
            horiz.set(x, y, 210).unwrap();
        }
    }
    let h_edges = canny_edges(&horiz, cfg).unwrap();
    for x in 4..(w - 4) {
        let mut col_edges = 0usize;
        for y in 0..h {
            if *h_edges.get(x, y).unwrap() == 255 {
                let err = (y as isize - 24).abs();
                assert!(err <= 1, "horizontal edge at y={y}, expected ~24");
                col_edges += 1;
            }
        }
        assert!(col_edges >= 1, "missing horizontal edge at col x={x}");
    }

    // Diagonal step x + y >= 64.
    let mut diag = GrayImage::new(w, h, 25).unwrap();
    for y in 0..h {
        for x in 0..w {
            if x + y >= 64 {
                diag.set(x, y, 225).unwrap();
            }
        }
    }
    let d_edges = canny_edges(&diag, cfg).unwrap();
    let mut d_count = 0usize;
    for y in 6..(h - 6) {
        for x in 6..(w - 6) {
            if *d_edges.get(x, y).unwrap() == 255 {
                let perp_err = ((x as f32 + y as f32 - 63.5).abs()) / std::f32::consts::SQRT_2;
                assert!(
                    perp_err <= 1.0,
                    "diagonal edge at ({x},{y}) has perp error {perp_err}"
                );
                d_count += 1;
            }
        }
    }
    assert!(d_count >= 30, "expected diagonal edges, got {d_count}");
}

#[test]
fn canny_hysteresis_and_parameter_validation() {
    // Constant image yields zero edges.
    let flat = GrayImage::new(32, 32, 128).unwrap();
    let edges = canny_edges(&flat, CannyConfig::default()).unwrap();
    assert!(edges.as_slice().iter().all(|&v| v == 0));

    // Tiny image yields zero edges cleanly.
    let tiny = GrayImage::from_vec(2, 2, vec![0, 255, 0, 255]).unwrap();
    let tiny_edges = canny_edges(&tiny, CannyConfig::default()).unwrap();
    assert!(tiny_edges.as_slice().iter().all(|&v| v == 0));

    // Weak step smoothly connected to strong step is promoted via hysteresis, while isolated weak step is dropped.
    let mut img = GrayImage::new(64, 64, 40).unwrap();
    for y in 8..52 {
        let val = if y <= 24 {
            220u8
        } else if y <= 36 {
            let t = (y - 24) as f32 / 12.0;
            (220.0 * (1.0 - t) + 85.0 * t).round() as u8
        } else {
            85u8
        };
        for x in 20..36 {
            img.set(x, y, val).unwrap();
        }
    }
    // Isolated weak patch on the right (jump = 45, disconnected).
    for y in 36..50 {
        for x in 48..58 {
            img.set(x, y, 85).unwrap();
        }
    }
    let cfg = CannyConfig {
        sigma: 1.0,
        low_threshold: 70.0,
        high_threshold: 250.0,
    };
    let res = canny_edges(&img, cfg).unwrap();
    let promoted = (36..48).any(|y| (19..=21).any(|x| *res.get(x, y).unwrap() == 255));
    let isolated = (38..48).any(|y| (47..=49).any(|x| *res.get(x, y).unwrap() == 255));
    assert!(
        promoted,
        "weak edge attached to strong edge should be promoted"
    );
    assert!(!isolated, "isolated weak edge should be suppressed");

    // Parameter errors.
    assert!(matches!(
        canny_edges(
            &flat,
            CannyConfig {
                sigma: 1.0,
                low_threshold: 80.0,
                high_threshold: 40.0,
            }
        ),
        Err(SceneError::InvalidParameter(_))
    ));
    assert!(matches!(
        canny_edges(
            &flat,
            CannyConfig {
                sigma: 1.0,
                low_threshold: 0.0,
                high_threshold: 0.0,
            }
        ),
        Err(SceneError::InvalidParameter(_))
    ));
    assert!(matches!(
        canny_edges(
            &flat,
            CannyConfig {
                sigma: 0.0,
                low_threshold: 10.0,
                high_threshold: 30.0,
            }
        ),
        Err(SceneError::InvalidParameter(_))
    ));
}
