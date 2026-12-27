#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::io::{self, Write};
use std::process::ExitCode;
use std::time::Instant;

use intelligent_scene_analysis::{
    canny_edges, compute_brief, connected_components_8, disparity_to_depth,
    estimate_homography_ransac, fast9_corners, harris_corners, match_brief, read_pgm_file,
    stereo_sad_disparity, write_pgm_file, BriefDesc, BriefPattern, CannyConfig, FastConfig,
    GrayImage, HarrisConfig, RansacConfig, SceneError, StereoConfig,
};

fn usage() -> &'static str {
    "Usage: intelligent-scene-analysis <edges|match|stereo|ccl|bench> [options]\n\
     Subcommands:\n\
       edges  --input <in.pgm> --output <out.pgm> [--sigma 1.4] [--low 20] [--high 60]\n\
       match  (--left <a.pgm> --right <b.pgm> | --points-csv <pts.csv>) [--detector fast|harris] [--ratio 0.75] [--ransac-iters 500] [--inlier-thresh 3.0] [--min-inliers 4] [--seed 42]\n\
       stereo --left <l.pgm> --right <r.pgm> [--output <preview.pgm>] [--raw-out <disp.bin>] [--max-disp 32] [--radius 4] [--focal 500.0] [--baseline 0.1] [--lr-tol 1.0|none]\n\
       ccl    --input <mask.pgm> [--threshold 1] [--format json|csv]\n\
       bench  [--left <l.pgm> --right <r.pgm> --mask <m.pgm>] [--width 640] [--height 480] [--sigma 1.4] [--low 20] [--high 60] [--max-disp 16] [--radius 3] [--seed 42]"
}

fn next_val<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    *i += 1;
    args.get(*i)
        .map(String::as_str)
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn parse_arg<T: std::str::FromStr>(val: &str, flag: &str) -> Result<T, String> {
    val.parse::<T>()
        .map_err(|_| format!("invalid value for {flag}: {val:?}"))
}

fn run_edges(args: &[String]) -> Result<String, String> {
    let mut input: Option<String> = None;
    let mut output: Option<String> = None;
    let mut cfg = CannyConfig::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" => input = Some(next_val(args, &mut i, "--input")?.to_string()),
            "--output" => output = Some(next_val(args, &mut i, "--output")?.to_string()),
            "--sigma" => cfg.sigma = parse_arg(next_val(args, &mut i, "--sigma")?, "--sigma")?,
            "--low" => cfg.low_threshold = parse_arg(next_val(args, &mut i, "--low")?, "--low")?,
            "--high" => {
                cfg.high_threshold = parse_arg(next_val(args, &mut i, "--high")?, "--high")?
            }
            other => return Err(format!("unknown edges flag: {other}")),
        }
        i += 1;
    }
    let in_path = input.ok_or("edges requires --input <in.pgm>")?;
    let out_path = output.ok_or("edges requires --output <out.pgm>")?;
    let img = read_pgm_file(&in_path).map_err(|e| e.to_string())?;
    let t0 = Instant::now();
    let edges = canny_edges(&img, cfg).map_err(|e| e.to_string())?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    write_pgm_file(&out_path, &edges).map_err(|e| e.to_string())?;
    let edge_pixels = edges.as_slice().iter().filter(|&&v| v == 255).count();
    Ok(format!(
        "{{\"width\":{},\"height\":{},\"edge_pixels\":{},\"elapsed_ms\":{elapsed_ms:.3}}}",
        edges.width(),
        edges.height(),
        edge_pixels
    ))
}

type PointPairs = (Vec<[f64; 2]>, Vec<[f64; 2]>);

fn parse_points_csv_str(content: &str) -> Result<PointPairs, String> {
    let mut src = Vec::new();
    let mut dst = Vec::new();
    let mut saw_first_record = false;
    for (line_no, raw) in content.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if !saw_first_record {
            saw_first_record = true;
            if line == "sx,sy,dx,dy" {
                continue;
            }
        }
        let cols: Vec<&str> = line.split(',').map(str::trim).collect();
        if cols.len() != 4 {
            return Err(format!("line {}: expected 4 CSV columns", line_no + 1));
        }
        let sx: f64 = cols[0]
            .parse()
            .map_err(|_| format!("line {}: bad sx", line_no + 1))?;
        let sy: f64 = cols[1]
            .parse()
            .map_err(|_| format!("line {}: bad sy", line_no + 1))?;
        let dx: f64 = cols[2]
            .parse()
            .map_err(|_| format!("line {}: bad dx", line_no + 1))?;
        let dy: f64 = cols[3]
            .parse()
            .map_err(|_| format!("line {}: bad dy", line_no + 1))?;
        src.push([sx, sy]);
        dst.push([dx, dy]);
    }
    Ok((src, dst))
}

fn parse_points_csv(path: &str) -> Result<PointPairs, String> {
    let content = fs::read_to_string(path).map_err(|e| format!("failed reading {path}: {e}"))?;
    parse_points_csv_str(&content)
}

fn format_homography_json(h: &[f64; 9]) -> Result<String, String> {
    let mut parts = Vec::with_capacity(9);
    for &v in h {
        if !v.is_finite() {
            return Err("non-finite homography coefficient".to_string());
        }
        parts.push(format!("{v}"));
    }
    Ok(format!("[{}]", parts.join(",")))
}

fn validate_ransac_config(cfg: RansacConfig) -> Result<(), String> {
    if cfg.iterations == 0 {
        return Err("invalid parameter: iterations must be >= 1".to_string());
    }
    let thresh_sq = cfg.inlier_threshold_px * cfg.inlier_threshold_px;
    if !cfg.inlier_threshold_px.is_finite()
        || cfg.inlier_threshold_px <= 0.0
        || !thresh_sq.is_finite()
    {
        return Err(
            "invalid parameter: inlier_threshold_px must be finite, > 0.0, and square without overflow"
                .to_string(),
        );
    }
    if cfg.min_inliers < 4 {
        return Err("invalid parameter: min_inliers must be >= 4".to_string());
    }
    Ok(())
}

fn run_match(args: &[String]) -> Result<String, String> {
    let mut left_path: Option<String> = None;
    let mut right_path: Option<String> = None;
    let mut points_csv: Option<String> = None;
    let mut detector = "fast".to_string();
    let mut ratio: f32 = 0.75;
    let mut ransac_cfg = RansacConfig::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--left" => left_path = Some(next_val(args, &mut i, "--left")?.to_string()),
            "--right" => right_path = Some(next_val(args, &mut i, "--right")?.to_string()),
            "--points-csv" => {
                points_csv = Some(next_val(args, &mut i, "--points-csv")?.to_string())
            }
            "--detector" => detector = next_val(args, &mut i, "--detector")?.to_string(),
            "--ratio" => ratio = parse_arg(next_val(args, &mut i, "--ratio")?, "--ratio")?,
            "--ransac-iters" => {
                ransac_cfg.iterations =
                    parse_arg(next_val(args, &mut i, "--ransac-iters")?, "--ransac-iters")?
            }
            "--inlier-thresh" => {
                ransac_cfg.inlier_threshold_px = parse_arg(
                    next_val(args, &mut i, "--inlier-thresh")?,
                    "--inlier-thresh",
                )?
            }
            "--min-inliers" => {
                ransac_cfg.min_inliers =
                    parse_arg(next_val(args, &mut i, "--min-inliers")?, "--min-inliers")?
            }
            "--seed" => ransac_cfg.seed = parse_arg(next_val(args, &mut i, "--seed")?, "--seed")?,
            other => return Err(format!("unknown match flag: {other}")),
        }
        i += 1;
    }

    validate_ransac_config(ransac_cfg)?;

    if let Some(csv) = points_csv {
        if left_path.is_some() || right_path.is_some() {
            return Err("cannot combine --points-csv with --left/--right".to_string());
        }
        let (src, dst) = parse_points_csv(&csv)?;
        let t0 = Instant::now();
        let res = estimate_homography_ransac(&src, &dst, ransac_cfg).map_err(|e| e.to_string())?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let h_json = format_homography_json(&res.homography.0)?;
        let mask_json: Vec<&str> = res
            .inliers
            .iter()
            .map(|&b| if b { "true" } else { "false" })
            .collect();
        return Ok(format!(
            "{{\"matches\":{},\"inlier_count\":{},\"rmse_px\":{:.6},\"homography\":{h_json},\"inliers\":[{}],\"elapsed_ms\":{elapsed_ms:.3}}}",
            src.len(),
            res.inlier_count,
            res.rmse_px,
            mask_json.join(",")
        ));
    }

    let l_path = left_path.ok_or("match requires --left/--right or --points-csv")?;
    let r_path = right_path.ok_or("match requires --right alongside --left")?;
    let left = read_pgm_file(&l_path).map_err(|e| e.to_string())?;
    let right = read_pgm_file(&r_path).map_err(|e| e.to_string())?;

    let t0 = Instant::now();
    let (kps_l, kps_r) = match detector.as_str() {
        "fast" => (
            fast9_corners(&left, FastConfig::default()),
            fast9_corners(&right, FastConfig::default()),
        ),
        "harris" => (
            harris_corners(&left, HarrisConfig::default()).map_err(|e| e.to_string())?,
            harris_corners(&right, HarrisConfig::default()).map_err(|e| e.to_string())?,
        ),
        other => {
            return Err(format!(
                "unsupported detector {other:?}: use fast or harris"
            ))
        }
    };
    let pattern = BriefPattern::new(ransac_cfg.seed);
    let feats_l = compute_brief(&left, &kps_l, &pattern).map_err(|e| e.to_string())?;
    let feats_r = compute_brief(&right, &kps_r, &pattern).map_err(|e| e.to_string())?;
    let descs_l: Vec<BriefDesc> = feats_l.iter().map(|(_, d)| *d).collect();
    let descs_r: Vec<BriefDesc> = feats_r.iter().map(|(_, d)| *d).collect();
    let matches = match_brief(&descs_l, &descs_r, ratio, Some(64)).map_err(|e| e.to_string())?;

    let src_pts: Vec<[f64; 2]> = matches
        .iter()
        .map(|m| {
            let k = feats_l[m.query_idx].0;
            [f64::from(k.x), f64::from(k.y)]
        })
        .collect();
    let dst_pts: Vec<[f64; 2]> = matches
        .iter()
        .map(|m| {
            let k = feats_r[m.train_idx].0;
            [f64::from(k.x), f64::from(k.y)]
        })
        .collect();

    let ransac_json = if src_pts.len() >= ransac_cfg.min_inliers {
        match estimate_homography_ransac(&src_pts, &dst_pts, ransac_cfg) {
            Ok(r) => {
                let h_json = format_homography_json(&r.homography.0)?;
                format!(
                    ",\"inlier_count\":{},\"rmse_px\":{:.6},\"homography\":{h_json}",
                    r.inlier_count, r.rmse_px
                )
            }
            Err(SceneError::DegenerateGeometry(_))
            | Err(SceneError::InsufficientMatches { .. }) => {
                ",\"inlier_count\":0,\"rmse_px\":null,\"homography\":null".to_string()
            }
            Err(err) => return Err(err.to_string()),
        }
    } else {
        ",\"inlier_count\":0,\"rmse_px\":null,\"homography\":null".to_string()
    };
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    Ok(format!(
        "{{\"keypoints_left\":{},\"keypoints_right\":{},\"matches\":{}{ransac_json},\"elapsed_ms\":{elapsed_ms:.3}}}",
        feats_l.len(),
        feats_r.len(),
        matches.len()
    ))
}

fn run_stereo(args: &[String]) -> Result<String, String> {
    let mut left_path: Option<String> = None;
    let mut right_path: Option<String> = None;
    let mut output_pgm: Option<String> = None;
    let mut raw_out: Option<String> = None;
    let mut cfg = StereoConfig {
        max_disparity: 32,
        window_radius: 4,
        lr_consistency_px: Some(1.0),
    };
    let mut focal: f32 = 500.0;
    let mut baseline: f32 = 0.1;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--left" => left_path = Some(next_val(args, &mut i, "--left")?.to_string()),
            "--right" => right_path = Some(next_val(args, &mut i, "--right")?.to_string()),
            "--output" => output_pgm = Some(next_val(args, &mut i, "--output")?.to_string()),
            "--raw-out" => raw_out = Some(next_val(args, &mut i, "--raw-out")?.to_string()),
            "--max-disp" => {
                cfg.max_disparity = parse_arg(next_val(args, &mut i, "--max-disp")?, "--max-disp")?
            }
            "--radius" => {
                cfg.window_radius = parse_arg(next_val(args, &mut i, "--radius")?, "--radius")?
            }
            "--focal" => focal = parse_arg(next_val(args, &mut i, "--focal")?, "--focal")?,
            "--baseline" => {
                baseline = parse_arg(next_val(args, &mut i, "--baseline")?, "--baseline")?
            }
            "--lr-tol" => {
                let raw = next_val(args, &mut i, "--lr-tol")?;
                cfg.lr_consistency_px = if raw.eq_ignore_ascii_case("none") {
                    None
                } else {
                    Some(parse_arg(raw, "--lr-tol")?)
                };
            }
            other => return Err(format!("unknown stereo flag: {other}")),
        }
        i += 1;
    }

    let l_path = left_path.ok_or("stereo requires --left <l.pgm>")?;
    let r_path = right_path.ok_or("stereo requires --right <r.pgm>")?;
    let left = read_pgm_file(&l_path).map_err(|e| e.to_string())?;
    let right = read_pgm_file(&r_path).map_err(|e| e.to_string())?;

    let t0 = Instant::now();
    let disp = stereo_sad_disparity(&left, &right, cfg).map_err(|e| e.to_string())?;
    let depth = disparity_to_depth(&disp, focal, baseline).map_err(|e| e.to_string())?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if let Some(path) = output_pgm {
        let preview = disp.to_preview_gray(cfg.max_disparity);
        write_pgm_file(&path, &preview).map_err(|e| e.to_string())?;
    }
    if let Some(path) = raw_out {
        let mut bytes = Vec::with_capacity(disp.0.as_slice().len() * 2);
        for &raw in disp.0.as_slice() {
            bytes.extend_from_slice(&raw.to_le_bytes());
        }
        fs::write(&path, bytes).map_err(|e| format!("failed writing {path}: {e}"))?;
    }

    let total_pixels = disp.0.as_slice().len();
    let mut valid_pixels = 0usize;
    let mut disp_sum = 0.0f64;
    let mut depth_sum = 0.0f64;
    for (&raw, &z) in disp.0.as_slice().iter().zip(depth.as_slice().iter()) {
        if raw > 0 && z.is_finite() {
            valid_pixels += 1;
            disp_sum += f64::from(raw) / 16.0;
            depth_sum += f64::from(z);
        }
    }
    let mean_disp = if valid_pixels > 0 {
        format!("{:.6}", disp_sum / valid_pixels as f64)
    } else {
        "null".to_string()
    };
    let mean_depth = if valid_pixels > 0 {
        format!("{:.6}", depth_sum / valid_pixels as f64)
    } else {
        "null".to_string()
    };

    Ok(format!(
        "{{\"width\":{},\"height\":{},\"total_pixels\":{total_pixels},\"valid_pixels\":{valid_pixels},\"mean_disparity_px\":{mean_disp},\"mean_depth_m\":{mean_depth},\"elapsed_ms\":{elapsed_ms:.3}}}",
        disp.width(),
        disp.height()
    ))
}

fn run_ccl(args: &[String]) -> Result<String, String> {
    let mut input: Option<String> = None;
    let mut threshold: u8 = 1;
    let mut format = "json".to_string();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" => input = Some(next_val(args, &mut i, "--input")?.to_string()),
            "--threshold" => {
                threshold = parse_arg(next_val(args, &mut i, "--threshold")?, "--threshold")?
            }
            "--format" => format = next_val(args, &mut i, "--format")?.to_string(),
            other => return Err(format!("unknown ccl flag: {other}")),
        }
        i += 1;
    }

    let in_path = input.ok_or("ccl requires --input <mask.pgm>")?;
    let mask = read_pgm_file(&in_path).map_err(|e| e.to_string())?;
    let t0 = Instant::now();
    let res = connected_components_8(&mask, threshold).map_err(|e| e.to_string())?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    match format.as_str() {
        "json" => {
            let items: Vec<String> = res
                .components
                .iter()
                .map(|c| {
                    format!(
                        "{{\"id\":{},\"area\":{},\"bbox\":[{},{},{},{}],\"centroid\":[{:.9},{:.9}]}}",
                        c.id,
                        c.area,
                        c.bbox[0],
                        c.bbox[1],
                        c.bbox[2],
                        c.bbox[3],
                        c.centroid[0],
                        c.centroid[1]
                    )
                })
                .collect();
            Ok(format!(
                "{{\"count\":{},\"elapsed_ms\":{elapsed_ms:.3},\"components\":[{}]}}",
                res.components.len(),
                items.join(",")
            ))
        }
        "csv" => {
            let mut lines = vec!["id,area,min_x,min_y,max_x,max_y,cx,cy".to_string()];
            for c in &res.components {
                lines.push(format!(
                    "{},{},{},{},{},{},{:.9},{:.9}",
                    c.id,
                    c.area,
                    c.bbox[0],
                    c.bbox[1],
                    c.bbox[2],
                    c.bbox[3],
                    c.centroid[0],
                    c.centroid[1]
                ));
            }
            Ok(lines.join("\n"))
        }
        other => Err(format!("unsupported format {other:?}: use json or csv")),
    }
}

fn synthetic_bench_inputs(w: usize, h: usize) -> Result<(GrayImage, GrayImage, GrayImage), String> {
    if w == 0 || h == 0 {
        return Err("width and height must be > 0".to_string());
    }
    let len = w
        .checked_mul(h)
        .ok_or_else(|| "benchmark image dimensions overflow usize".to_string())?;
    let mut left = Vec::new();
    left.try_reserve_exact(len)
        .map_err(|_| "benchmark left image allocation exceeds addressable memory".to_string())?;
    let mut right = Vec::new();
    right
        .try_reserve_exact(len)
        .map_err(|_| "benchmark right image allocation exceeds addressable memory".to_string())?;
    let mut mask = Vec::new();
    mask.try_reserve_exact(len)
        .map_err(|_| "benchmark mask allocation exceeds addressable memory".to_string())?;
    mask.resize(len, 0u8);
    let shift = 8.0f64;
    for y in 0..h {
        for x in 0..w {
            let sample = |px: f64, py: f64| -> u8 {
                let v = 128.0
                    + 50.0 * (px * 0.19 + 0.3 * (py * 0.13).sin()).sin()
                    + 45.0 * (py * 0.23 + 0.4 * (px * 0.11).cos()).cos()
                    + 25.0 * (px * 0.41 - py * 0.37).sin();
                v.round().clamp(0.0, 255.0) as u8
            };
            let lv = sample(x as f64, y as f64);
            left.push(lv);
            right.push(sample(x as f64 + shift, y as f64));
            if lv > 185 {
                mask[y * w + x] = 255;
            }
        }
    }
    Ok((
        GrayImage::from_vec(w, h, left).map_err(|e| e.to_string())?,
        GrayImage::from_vec(w, h, right).map_err(|e| e.to_string())?,
        GrayImage::from_vec(w, h, mask).map_err(|e| e.to_string())?,
    ))
}

fn run_bench(args: &[String]) -> Result<String, String> {
    let mut left_path: Option<String> = None;
    let mut right_path: Option<String> = None;
    let mut mask_path: Option<String> = None;
    let mut width: usize = 640;
    let mut height: usize = 480;
    let mut canny_cfg = CannyConfig::default();
    let mut max_disp: usize = 16;
    let mut radius: usize = 3;
    let mut seed: u64 = 42;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--left" => left_path = Some(next_val(args, &mut i, "--left")?.to_string()),
            "--right" => right_path = Some(next_val(args, &mut i, "--right")?.to_string()),
            "--mask" => mask_path = Some(next_val(args, &mut i, "--mask")?.to_string()),
            "--width" => width = parse_arg(next_val(args, &mut i, "--width")?, "--width")?,
            "--height" => height = parse_arg(next_val(args, &mut i, "--height")?, "--height")?,
            "--sigma" => {
                canny_cfg.sigma = parse_arg(next_val(args, &mut i, "--sigma")?, "--sigma")?
            }
            "--low" => {
                canny_cfg.low_threshold = parse_arg(next_val(args, &mut i, "--low")?, "--low")?
            }
            "--high" => {
                canny_cfg.high_threshold = parse_arg(next_val(args, &mut i, "--high")?, "--high")?
            }
            "--max-disp" => {
                max_disp = parse_arg(next_val(args, &mut i, "--max-disp")?, "--max-disp")?
            }
            "--radius" => radius = parse_arg(next_val(args, &mut i, "--radius")?, "--radius")?,
            "--seed" => seed = parse_arg(next_val(args, &mut i, "--seed")?, "--seed")?,
            other => return Err(format!("unknown bench flag: {other}")),
        }
        i += 1;
    }

    let (left, right, mask) = match (left_path, right_path, mask_path) {
        (Some(lp), Some(rp), Some(mp)) => (
            read_pgm_file(&lp).map_err(|e| e.to_string())?,
            read_pgm_file(&rp).map_err(|e| e.to_string())?,
            read_pgm_file(&mp).map_err(|e| e.to_string())?,
        ),
        (None, None, None) => synthetic_bench_inputs(width, height)?,
        _ => {
            return Err(
                "bench requires either all of --left, --right, --mask or none of them".to_string(),
            )
        }
    };

    let t_total = Instant::now();

    let t0 = Instant::now();
    let edges = canny_edges(&left, canny_cfg).map_err(|e| e.to_string())?;
    let edges_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let edge_pixels = edges.as_slice().iter().filter(|&&v| v == 255).count();

    let t1 = Instant::now();
    let kps_l = fast9_corners(
        &left,
        FastConfig {
            threshold: 20,
            max_keypoints: 250,
        },
    );
    let kps_r = fast9_corners(
        &right,
        FastConfig {
            threshold: 20,
            max_keypoints: 250,
        },
    );
    let pattern = BriefPattern::new(seed);
    let feats_l = compute_brief(&left, &kps_l, &pattern).map_err(|e| e.to_string())?;
    let feats_r = compute_brief(&right, &kps_r, &pattern).map_err(|e| e.to_string())?;
    let dl: Vec<BriefDesc> = feats_l.iter().map(|(_, d)| *d).collect();
    let dr: Vec<BriefDesc> = feats_r.iter().map(|(_, d)| *d).collect();
    let matches = match_brief(&dl, &dr, 0.75, Some(64)).map_err(|e| e.to_string())?;
    let mut inliers = 0usize;
    if matches.len() >= 4 {
        let src_pts: Vec<[f64; 2]> = matches
            .iter()
            .map(|m| {
                let k = feats_l[m.query_idx].0;
                [f64::from(k.x), f64::from(k.y)]
            })
            .collect();
        let dst_pts: Vec<[f64; 2]> = matches
            .iter()
            .map(|m| {
                let k = feats_r[m.train_idx].0;
                [f64::from(k.x), f64::from(k.y)]
            })
            .collect();
        match estimate_homography_ransac(
            &src_pts,
            &dst_pts,
            RansacConfig {
                iterations: 200,
                inlier_threshold_px: 3.0,
                seed,
                min_inliers: 4,
            },
        ) {
            Ok(r) => inliers = r.inlier_count,
            Err(SceneError::DegenerateGeometry(_))
            | Err(SceneError::InsufficientMatches { .. }) => {
                inliers = 0;
            }
            Err(err) => return Err(err.to_string()),
        }
    }
    let features_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let t2 = Instant::now();
    let stereo_cfg = StereoConfig {
        max_disparity: max_disp,
        window_radius: radius,
        lr_consistency_px: Some(1.0),
    };
    let disp = stereo_sad_disparity(&left, &right, stereo_cfg).map_err(|e| e.to_string())?;
    let _depth = disparity_to_depth(&disp, 500.0, 0.1).map_err(|e| e.to_string())?;
    let stereo_ms = t2.elapsed().as_secs_f64() * 1000.0;
    let valid_disparities = disp.0.as_slice().iter().filter(|&&raw| raw > 0).count();

    let t3 = Instant::now();
    let ccl = connected_components_8(&mask, 1).map_err(|e| e.to_string())?;
    let ccl_ms = t3.elapsed().as_secs_f64() * 1000.0;

    let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;

    Ok(format!(
        "{{\"width\":{},\"height\":{},\"edge_pixels\":{edge_pixels},\"matches\":{},\"inliers\":{inliers},\"valid_disparities\":{valid_disparities},\"component_count\":{},\"edges_ms\":{edges_ms:.3},\"features_ms\":{features_ms:.3},\"stereo_ms\":{stereo_ms:.3},\"ccl_ms\":{ccl_ms:.3},\"total_ms\":{total_ms:.3}}}",
        left.width(),
        left.height(),
        matches.len(),
        ccl.components.len()
    ))
}

fn dispatch(args: &[String]) -> Result<String, String> {
    let Some(cmd) = args.first().map(String::as_str) else {
        return Err(usage().to_string());
    };
    let rest = &args[1..];
    match cmd {
        "edges" => run_edges(rest),
        "match" => run_match(rest),
        "stereo" => run_stereo(rest),
        "ccl" => run_ccl(rest),
        "bench" => run_bench(rest),
        "-h" | "--help" | "help" => Ok(usage().to_string()),
        other => Err(format!("unknown subcommand {other:?}\n{}", usage())),
    }
}

fn main() -> ExitCode {
    let mut args = Vec::new();
    for raw in env::args_os().skip(1) {
        match raw.into_string() {
            Ok(s) => args.push(s),
            Err(_) => {
                let _ = writeln!(io::stderr(), "error: CLI arguments must be valid UTF-8");
                return ExitCode::FAILURE;
            }
        }
    }
    match dispatch(&args) {
        Ok(out) => {
            let mut stdout = io::stdout().lock();
            if let Err(e) = writeln!(stdout, "{out}").and_then(|()| stdout.flush()) {
                let _ = writeln!(io::stderr(), "write error: {e}");
                return ExitCode::FAILURE;
            }
            ExitCode::SUCCESS
        }
        Err(msg) => {
            let _ = writeln!(io::stderr(), "error: {msg}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csv_parser_accepts_only_first_header_and_rejects_malformed_or_repeated() {
        let valid = "# comment\nsx,sy,dx,dy\n1,2,3,4\n";
        let (s, d) = parse_points_csv_str(valid).unwrap();
        assert_eq!(s, vec![[1.0, 2.0]]);
        assert_eq!(d, vec![[3.0, 4.0]]);

        let repeated = "sx,sy,dx,dy\n1,2,3,4\nsx,sy,dx,dy\n";
        assert!(parse_points_csv_str(repeated).is_err());

        let malformed = "sx,bad,header\n1,2,3,4\n";
        assert!(parse_points_csv_str(malformed).is_err());
    }

    #[test]
    fn homography_json_preserves_small_nonzero_and_rejects_nonfinite() {
        let h = [1.0e-15, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let json = format_homography_json(&h).unwrap();
        assert!(json.contains("1e-15") || json.contains("0.000000000000001"));
        let bad = [f64::NAN, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        assert!(format_homography_json(&bad).is_err());
    }

    #[test]
    fn synthetic_bench_inputs_rejects_unallocatable_dimensions() {
        assert!(synthetic_bench_inputs(usize::MAX, 1).is_err());
        assert!(synthetic_bench_inputs(0, 10).is_err());
    }

    #[test]
    fn match_validates_ransac_config_even_with_zero_matches() {
        let args: Vec<String> = [
            "match",
            "--left",
            "missing_a.pgm",
            "--right",
            "missing_b.pgm",
            "--ransac-iters",
            "0",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let err = dispatch(&args).unwrap_err();
        assert!(err.contains("iterations"));
    }
}
