"""Unit tests for edge-case guards in benchmarks/bench.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))
import bench


def test_pgm_rejects_nonpositive_dimensions() -> None:
    for w, h in [(0, 4), (4, 0), (-2, -2)]:
        try:
            bench.encode_pgm_p5(w, h, b"")
            raise AssertionError(f"encode_pgm_p5 accepted {w}x{h}")
        except ValueError:
            pass
    for raw in [b"P5\n0 0\n255\n", b"P5\n-2 -2\n255\n1234"]:
        try:
            bench.decode_pgm_p5(raw)
            raise AssertionError(f"decode_pgm_p5 accepted {raw!r}")
        except ValueError:
            pass


def test_narrow_canny_and_empty_stereo_and_mask_bounds() -> None:
    # Narrow 1x4 image with sigma=1 (radius=3 > width=1) must not write out of bounds.
    assert bench.py_canny_edges(1, 4, bytes([10, 20, 30, 40]), 1.0, 10.0, 30.0) == 0
    # Empty height in stereo must return 0 cleanly.
    assert bench.py_stereo_sad(8, 0, b"", b"", 4, 1) == 0
    # generate_ccl_mask validates minimum dimensions.
    try:
        bench.generate_ccl_mask(100, 100)
        raise AssertionError("generate_ccl_mask should reject < 584x420")
    except ValueError:
        pass


def test_all_invalid_stereo_serializes_strict_json_and_na_markdown() -> None:
    w, h = 64, 32
    zeros = (0,) * (w * h)
    stereo = bench.evaluate_stereo_raw(w, h, zeros, 10.25)
    assert stereo["mae_px"] is None
    assert stereo["passed"] is False

    report = {
        "repo": "anuragmanoj/intelligent-scene-analysis",
        "release_build_s": 1.0,
        "all_passed": False,
        "correctness": {
            "canny": {
                "vertical_rows_detected": 116,
                "horizontal_cols_detected": 116,
                "multi_edge_scanlines": 0,
                "max_localization_error_px": 0,
                "target_max_px": 1,
                "passed": True,
            },
            "ransac": {
                "total_points": 100,
                "outlier_ratio": 0.3,
                "inlier_count": 69,
                "true_inliers_marked": 68,
                "mask_consistent": True,
                "false_outlier_inliers": 2,
                "reported_rmse_px": 0.2,
                "true_inlier_rmse_px": 0.1,
                "target_max_rmse_px": 0.5,
                "passed": False,
            },
            "stereo": stereo,
            "ccl": {
                "component_count": 79,
                "python_count": 80,
                "exact_count_area_bbox_centroid_match": False,
                "python_ccl_ms": 15.0,
                "rust_ccl_subprocess_ms": 3.0,
                "passed": False,
            },
        },
        "benchmark_640x480": {
            "python_edges_ms": 500.0,
            "python_features_ms": 500.0,
            "python_stereo_ms": 1400.0,
            "python_ccl_ms": 15.0,
            "python_total_ms": 2415.0,
            "rust_edges_median_ms": 6.0,
            "rust_features_median_ms": 25.0,
            "rust_stereo_median_ms": 10.0,
            "rust_ccl_median_ms": 0.3,
            "rust_internal_median_ms": 41.3,
            "rust_subprocess_median_ms": 45.0,
            "end_to_end_speedup": 53.67,
            "compute_speedup": 58.47,
            "passed": True,
        },
    }
    encoded = json.dumps(report, allow_nan=False)
    assert '"mae_px": null' in encoded
    md = bench.format_markdown(report)
    assert "MAE = N/A" in md
    assert "2 false outliers" in md
    assert "Mismatch (Rust: `79`, Python: `80`)" in md
