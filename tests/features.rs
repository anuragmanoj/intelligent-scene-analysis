use intelligent_scene_analysis::{
    compute_brief, fast9_corners, harris_corners, match_brief, BriefDesc, BriefPattern, FastConfig,
    GrayImage, HarrisConfig, Keypoint, SceneError, SplitMix64, BRIEF_PATCH_RADIUS,
};

fn synthetic_checker_scene(w: usize, h: usize, dx: isize, dy: isize) -> GrayImage {
    let mut data = vec![0u8; w * h];
    let mut rng = SplitMix64::new(0x1122_3344_5566_7788);
    // Deterministic textured field of distinct blocks at varied intensities.
    let mut block_vals = [[0u8; 16]; 16];
    for row in &mut block_vals {
        for cell in row.iter_mut() {
            *cell = 20 + (rng.gen_range(215) as u8);
        }
    }
    for y in 0..h {
        for x in 0..w {
            let sx = x as isize - dx;
            let sy = y as isize - dy;
            if sx < 0 || sy < 0 {
                data[y * w + x] = 15;
                continue;
            }
            let bx = ((sx as usize) / 14).min(15);
            let by = ((sy as usize) / 14).min(15);
            let base = block_vals[by][bx];
            let micro = (((sx * 7 + sy * 13) & 15) as i16) - 8;
            data[y * w + x] = (i16::from(base) + micro).clamp(0, 255) as u8;
        }
    }
    GrayImage::from_vec(w, h, data).unwrap()
}

#[test]
fn harris_detects_square_corners_and_rejects_flat_and_invalid_params() {
    let mut img = GrayImage::new(64, 64, 30).unwrap();
    for y in 20..44 {
        for x in 20..44 {
            img.set(x, y, 220).unwrap();
        }
    }
    let kps = harris_corners(
        &img,
        HarrisConfig {
            k: 0.04,
            sigma: 1.0,
            threshold: 1.0e7,
            max_keypoints: 10,
        },
    )
    .unwrap();
    assert!(
        kps.len() >= 4,
        "expected 4 square corners, got {}",
        kps.len()
    );
    let expected_vertices = [(20.0f32, 20.0f32), (43.0, 20.0), (20.0, 43.0), (43.0, 43.0)];
    for (vx, vy) in expected_vertices {
        assert!(
            kps.iter()
                .take(4)
                .any(|kp| (kp.x - vx).abs() <= 2.0 && (kp.y - vy).abs() <= 2.0),
            "missing Harris corner near ({vx}, {vy}); top 4 = {:?}",
            &kps[..4]
        );
    }

    // Flat image produces no corners.
    let flat = GrayImage::new(32, 32, 100).unwrap();
    assert!(harris_corners(&flat, HarrisConfig::default())
        .unwrap()
        .is_empty());

    // Invalid params.
    assert!(matches!(
        harris_corners(
            &flat,
            HarrisConfig {
                k: 0.25,
                ..HarrisConfig::default()
            }
        ),
        Err(SceneError::InvalidParameter(_))
    ));
    assert!(matches!(
        harris_corners(
            &flat,
            HarrisConfig {
                sigma: 0.0,
                ..HarrisConfig::default()
            }
        ),
        Err(SceneError::InvalidParameter(_))
    ));
}

#[test]
fn fast9_detects_corners_and_handles_small_images() {
    let mut img = GrayImage::new(48, 48, 40).unwrap();
    for y in 16..32 {
        for x in 16..32 {
            img.set(x, y, 210).unwrap();
        }
    }
    let kps = fast9_corners(
        &img,
        FastConfig {
            threshold: 30,
            max_keypoints: 20,
        },
    );
    assert!(kps.len() >= 4, "expected FAST-9 corners, got {}", kps.len());
    let expected_vertices = [(16.0f32, 16.0f32), (31.0, 16.0), (16.0, 31.0), (31.0, 31.0)];
    for (vx, vy) in expected_vertices {
        assert!(
            kps.iter()
                .take(4)
                .any(|kp| (kp.x - vx).abs() <= 2.0 && (kp.y - vy).abs() <= 2.0),
            "missing FAST-9 corner near ({vx}, {vy}); top 4 = {:?}",
            &kps[..4]
        );
    }

    let tiny = GrayImage::new(6, 6, 128).unwrap();
    assert!(fast9_corners(&tiny, FastConfig::default()).is_empty());

    // Exact threshold boundary tests for contrasts 1 and 21 (strict `|d| > t`).
    for contrast in [1u8, 21u8] {
        let mut cimg = GrayImage::new(11, 11, 100).unwrap();
        // Set 9 contiguous top-right Bresenham circle pixels around center (5, 5) to 100 + contrast.
        let arc = [
            (5, 2),
            (6, 2),
            (7, 3),
            (8, 4),
            (8, 5),
            (8, 6),
            (7, 7),
            (6, 8),
            (5, 8),
        ];
        for (ax, ay) in arc {
            cimg.set(ax, ay, 100 + contrast).unwrap();
        }
        let pass_t = contrast - 1;
        let detected = fast9_corners(
            &cimg,
            FastConfig {
                threshold: pass_t,
                max_keypoints: 10,
            },
        );
        let center = detected
            .iter()
            .find(|kp| kp.x == 5.0 && kp.y == 5.0)
            .expect("center pixel must be detected at threshold contrast-1");
        assert_eq!(center.response, f32::from(pass_t));

        let rejected = fast9_corners(
            &cimg,
            FastConfig {
                threshold: contrast,
                max_keypoints: 10,
            },
        );
        assert!(
            !rejected.iter().any(|kp| kp.x == 5.0 && kp.y == 5.0),
            "center pixel must fail at threshold == contrast ({contrast})"
        );
    }
}

#[test]
fn brief_discards_border_keypoints_and_is_deterministic() {
    let img = synthetic_checker_scene(64, 64, 0, 0);
    let r = BRIEF_PATCH_RADIUS as f32;
    let kps = vec![
        Keypoint {
            x: r - 1.0,
            y: 32.0,
            response: 10.0,
        },
        Keypoint {
            x: 32.0,
            y: r - 1.0,
            response: 10.0,
        },
        Keypoint {
            x: 64.0 - r,
            y: 32.0,
            response: 10.0,
        },
        Keypoint {
            x: f32::NAN,
            y: 32.0,
            response: 10.0,
        },
        Keypoint {
            x: 32.0,
            y: 32.0,
            response: 50.0,
        },
    ];
    let p1 = BriefPattern::new(42);
    let p2 = BriefPattern::new(42);
    assert_eq!(p1, p2);

    let d1 = compute_brief(&img, &kps, &p1).unwrap();
    let d2 = compute_brief(&img, &kps, &p2).unwrap();
    assert_eq!(d1.len(), 1);
    assert_eq!(d1[0].0.x, 32.0);
    assert_eq!(d1, d2);

    // Rounded-center half-pixel boundary behavior for width = 64 (valid integer centers 15..=48).
    let half_px = vec![
        Keypoint {
            x: 14.4,
            y: 32.0,
            response: 1.0,
        },
        Keypoint {
            x: 14.5,
            y: 32.0,
            response: 2.0,
        },
        Keypoint {
            x: 48.4,
            y: 32.0,
            response: 3.0,
        },
        Keypoint {
            x: 48.5,
            y: 32.0,
            response: 4.0,
        },
    ];
    let half_res = compute_brief(&img, &half_px, &p1).unwrap();
    assert_eq!(half_res.len(), 2);
    assert_eq!(half_res[0].0.x, 14.5);
    assert_eq!(half_res[1].0.x, 48.4);
}

#[test]
fn fast_brief_shift_matching_recovers_translation() {
    let img_a = synthetic_checker_scene(128, 128, 0, 0);
    let img_b = synthetic_checker_scene(128, 128, 8, 5);

    let cfg = FastConfig {
        threshold: 25,
        max_keypoints: 120,
    };
    let kps_a = fast9_corners(&img_a, cfg);
    let kps_b = fast9_corners(&img_b, cfg);

    let pattern = BriefPattern::default();
    let feats_a = compute_brief(&img_a, &kps_a, &pattern).unwrap();
    let feats_b = compute_brief(&img_b, &kps_b, &pattern).unwrap();

    let descs_a: Vec<BriefDesc> = feats_a.iter().map(|(_, d)| *d).collect();
    let descs_b: Vec<BriefDesc> = feats_b.iter().map(|(_, d)| *d).collect();
    let matches = match_brief(&descs_a, &descs_b, 0.75, Some(48)).unwrap();
    assert!(
        matches.len() >= 10,
        "expected >= 10 matches, got {}",
        matches.len()
    );

    let consistent = matches
        .iter()
        .filter(|m| {
            let ka = feats_a[m.query_idx].0;
            let kb = feats_b[m.train_idx].0;
            (kb.x - (ka.x + 8.0)).abs() <= 1.0 && (kb.y - (ka.y + 5.0)).abs() <= 1.0
        })
        .count();
    let precision = consistent as f64 / matches.len() as f64;
    assert!(
        precision >= 0.85,
        "expected >= 85% shift-consistent matches, got {consistent}/{} ({precision:.2})",
        matches.len()
    );
}

#[test]
fn matcher_ratio_and_single_train_edge_cases() {
    let q = vec![BriefDesc([0, 0, 0, 0])];
    // Single train descriptor skips ratio test.
    let single_train = vec![BriefDesc([0b1111, 0, 0, 0])];
    let res = match_brief(&q, &single_train, 0.75, None).unwrap();
    assert_eq!(res.len(), 1);
    assert_eq!(res[0].dist, 4);

    // Duplicate train descriptors fail strict Lowe ratio test (d1 == d2).
    let dup_train = vec![BriefDesc([0b11, 0, 0, 0]), BriefDesc([0b11, 0, 0, 0])];
    assert!(match_brief(&q, &dup_train, 0.75, None).unwrap().is_empty());

    // Invalid ratio rejected.
    assert!(matches!(
        match_brief(&q, &single_train, 0.0, None),
        Err(SceneError::InvalidParameter(_))
    ));
    assert!(matches!(
        match_brief(&q, &single_train, 1.1, None),
        Err(SceneError::InvalidParameter(_))
    ));
}
