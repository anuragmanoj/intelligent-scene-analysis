use intelligent_scene_analysis::{
    decode_pgm_p5, decode_ppm_p6, encode_pgm_p5, encode_ppm_p6, read_pgm_file, read_ppm_file,
    write_pgm_file, write_ppm_file, BorderMode, GrayImage, Image, ImageF32, RgbImage, SceneError,
    SplitMix64,
};

#[test]
fn image_dimension_and_length_invariants() {
    assert_eq!(
        GrayImage::new(0, 4, 0),
        Err(SceneError::InvalidDimensions {
            width: 0,
            height: 4
        })
    );
    assert_eq!(
        GrayImage::new(4, 0, 0),
        Err(SceneError::InvalidDimensions {
            width: 4,
            height: 0
        })
    );
    assert_eq!(
        GrayImage::from_vec(usize::MAX, 2, Vec::new()),
        Err(SceneError::DimensionOverflow {
            width: usize::MAX,
            height: 2
        })
    );
    assert_eq!(
        GrayImage::from_vec(3, 3, vec![0; 8]),
        Err(SceneError::LengthMismatch {
            expected: 9,
            actual: 8
        })
    );
    assert_eq!(
        RgbImage::from_vec(usize::MAX / 2, 2, Vec::new()),
        Err(SceneError::DimensionOverflow {
            width: usize::MAX / 2,
            height: 2
        })
    );
    assert_eq!(
        GrayImage::new(usize::MAX, 1, 0),
        Err(SceneError::DimensionOverflow {
            width: usize::MAX,
            height: 1
        })
    );
    assert_eq!(
        ImageF32::new((isize::MAX as usize / 4) + 1, 1, 0.0),
        Err(SceneError::DimensionOverflow {
            width: (isize::MAX as usize / 4) + 1,
            height: 1
        })
    );
}

#[test]
fn border_sampling_clamp_zero_and_extreme_coords() {
    let mut img = GrayImage::from_vec(3, 2, vec![10, 20, 30, 40, 50, 60]).unwrap();
    assert_eq!(img.get(2, 1), Some(&60));
    assert_eq!(img.get(3, 1), None);
    assert!(img.set(0, 0, 15).is_ok());
    assert!(matches!(
        img.set(3, 0, 1),
        Err(SceneError::OutOfBounds { .. })
    ));

    assert_eq!(img.sample(-10, -5, BorderMode::Clamp), 15);
    assert_eq!(img.sample(100, 100, BorderMode::Clamp), 60);
    assert_eq!(img.sample(isize::MIN, isize::MAX, BorderMode::Clamp), 40);
    assert_eq!(img.sample(isize::MAX, isize::MIN, BorderMode::Clamp), 30);

    assert_eq!(img.sample(-1, 0, BorderMode::Zero), 0);
    assert_eq!(img.sample(0, -1, BorderMode::Zero), 0);
    assert_eq!(img.sample(3, 1, BorderMode::Zero), 0);
    assert_eq!(img.sample(isize::MIN, isize::MAX, BorderMode::Zero), 0);
    assert_eq!(img.sample(1, 1, BorderMode::Zero), 50);
}

#[test]
fn float_and_rgb_conversions_handle_extremes() {
    let fimg = ImageF32::from_vec(
        6,
        1,
        vec![
            -10.0,
            127.6,
            300.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ],
    )
    .unwrap();
    let clamped = fimg.to_u8_clamped();
    assert_eq!(clamped.as_slice(), &[0, 128, 255, 0, 0, 0]);

    let back = clamped.to_f32();
    assert_eq!(back.as_slice(), &[0.0, 128.0, 255.0, 0.0, 0.0, 0.0]);

    let rgb = RgbImage::from_vec(2, 1, vec![255, 0, 0, 100, 100, 100]).unwrap();
    let gray = rgb.to_gray();
    assert_eq!(gray.get(0, 0), Some(&77));
    assert_eq!(gray.get(1, 0), Some(&100));

    let expanded = RgbImage::from_gray(&gray).unwrap();
    assert_eq!(expanded.get_rgb(1, 0), Some([100, 100, 100]));
}

#[test]
fn pnm_parser_handles_comments_and_whitespace_pixel_boundary() {
    // First raster bytes are space (0x20), newline (0x0A), and '#' (0x23).
    let mut pgm =
        b"P5\n# synthetic test header\n2 # inline comment\n2\n# before maxval\n255\n".to_vec();
    pgm.extend_from_slice(&[b' ', b'\n', b'#', 255]);
    let decoded = decode_pgm_p5(&pgm).unwrap();
    assert_eq!(decoded.width(), 2);
    assert_eq!(decoded.height(), 2);
    assert_eq!(decoded.as_slice(), &[b' ', b'\n', b'#', 255]);

    // Standalone CR comment terminator must not swallow following header tokens.
    let cr_pgm = b"P5\r# cr-only comment\r2 1\r255\r\x2a\x7f";
    let cr_decoded = decode_pgm_p5(cr_pgm).unwrap();
    assert_eq!(cr_decoded.width(), 2);
    assert_eq!(cr_decoded.height(), 1);
    assert_eq!(cr_decoded.as_slice(), &[0x2a, 0x7f]);

    // Reject wrong magic, bad maxval, truncated, trailing, and forged OOM dimensions.
    assert!(matches!(
        decode_pgm_p5(b"P6\n1 1\n255\n\x00"),
        Err(SceneError::InvalidFormat(_))
    ));
    assert!(matches!(
        decode_pgm_p5(b"P5\n1 1\n65535\n\x00\x00"),
        Err(SceneError::InvalidFormat(_))
    ));
    assert!(matches!(
        decode_pgm_p5(b"P5\n2 2\n255\n\x01\x02\x03"),
        Err(SceneError::InvalidFormat(_))
    ));
    assert!(matches!(
        decode_pgm_p5(b"P5\n1 1\n255\n\x01\x02"),
        Err(SceneError::InvalidFormat(_))
    ));
    assert!(matches!(
        decode_pgm_p5(b"P5\n1000000000 1000000000\n255\n\x00"),
        Err(SceneError::InvalidFormat(_)) | Err(SceneError::DimensionOverflow { .. })
    ));
}

#[test]
fn deterministic_roundtrip_fuzz_p5_and_p6() {
    let mut rng = SplitMix64::new(0x5eed_cafe_1234_5678);
    for _ in 0..64 {
        let w = 1 + rng.gen_range(37);
        let h = 1 + rng.gen_range(29);

        let gray_data: Vec<u8> = (0..w * h).map(|_| (rng.next_u64() & 0xff) as u8).collect();
        let gray = Image::from_vec(w, h, gray_data).unwrap();
        let enc_p5 = encode_pgm_p5(&gray);
        let dec_p5 = decode_pgm_p5(&enc_p5).unwrap();
        assert_eq!(dec_p5, gray);

        let rgb_data: Vec<u8> = (0..w * h * 3)
            .map(|_| (rng.next_u64() & 0xff) as u8)
            .collect();
        let rgb = RgbImage::from_vec(w, h, rgb_data).unwrap();
        let enc_p6 = encode_ppm_p6(&rgb);
        let dec_p6 = decode_ppm_p6(&enc_p6).unwrap();
        assert_eq!(dec_p6, rgb);
    }
}

#[test]
fn file_io_roundtrip_p5_and_p6() {
    let dir = std::env::temp_dir();
    let pid = std::process::id();
    let pgm_path = dir.join(format!("isa_test_{pid}.pgm"));
    let ppm_path = dir.join(format!("isa_test_{pid}.ppm"));

    let gray = GrayImage::from_vec(3, 2, vec![0, 10, 32, 35, 128, 255]).unwrap();
    write_pgm_file(&pgm_path, &gray).unwrap();
    assert_eq!(read_pgm_file(&pgm_path).unwrap(), gray);
    let _ = std::fs::remove_file(&pgm_path);

    let rgb = RgbImage::from_vec(2, 1, vec![10, 20, 30, 200, 210, 220]).unwrap();
    write_ppm_file(&ppm_path, &rgb).unwrap();
    assert_eq!(read_ppm_file(&ppm_path).unwrap(), rgb);
    let _ = std::fs::remove_file(&ppm_path);
}
