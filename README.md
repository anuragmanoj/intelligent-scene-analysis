# intelligent-scene-analysis

Zero-dependency classical computer vision and scene analysis primitives implemented in safe Rust 2021 (`#![forbid(unsafe_code)]`, `std`-only).

## Architecture

- **`src/image.rs`:** Checked `Image<T>` (`GrayImage`, `ImageF32`), `RgbImage`, `BorderMode::{Clamp, Zero}`, layout-checked allocation guards, and lossless binary PGM (`P5`) / PPM (`P6`) codec.
- **`src/edges.rs`:** Separable 1D Gaussian blur, `f64`-accumulated 3x3 Sobel gradients `(Gx, Gy, magnitude)`, and Canny edge detection with 4-bin quantized angle NMS and 8-connected hysteresis BFS.
- **`src/features.rs`:** Harris structure-tensor corner detector, FAST-9 Bresenham circle detector with exact arc threshold score and 3x3 NMS, deterministic SplitMix64 BRIEF-256 descriptors over 31x31 patches, and brute-force Hamming matcher with Lowe's ratio test.
- **`src/geometry.rs`:** Scale-invariant `Homography([f64; 9])`, Hartley isotropic point normalization, 4-point/N-point Normalized DLT via 9x9 cyclic Jacobi eigendecomposition, and deterministic SplitMix64 RANSAC with symmetric transfer error and conditional all-inlier refinement.
- **`src/stereo.rs`:** Sliding-window $O(W H D_{\max})$ SAD block matching in $O(WH)$ memory, 3-point sub-pixel parabola refinement (`1/16` px fixed-point `u16`), single-pass left-right consistency check, and 3D depth projection $Z = fB / d^*$.
- **`src/components.rs`:** Two-pass 8-connected Union-Find labeling (iterative path compression + union by rank) with deterministic row-major IDs, bounding boxes, and `u128`-accumulated centroids.
- **`src/main.rs`:** Zero-dependency CLI supporting `edges`, `match`, `stereo`, `ccl`, and `bench`.

## CLI Usage

```bash
cargo build --release
./target/release/intelligent-scene-analysis edges --input in.pgm --output edges.pgm --sigma 1.4 --low 20 --high 60
./target/release/intelligent-scene-analysis match --left a.pgm --right b.pgm --detector fast --ratio 0.75 --seed 42
./target/release/intelligent-scene-analysis stereo --left l.pgm --right r.pgm --output disp.pgm --max-disp 32 --radius 4
./target/release/intelligent-scene-analysis ccl --input mask.pgm --threshold 1 --format json
./target/release/intelligent-scene-analysis bench --width 640 --height 480 --seed 42
```

## Measured Verification & Benchmark Results

Verified via `cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test --release && python3 benchmarks/bench.py --verify` (raw artifacts in [benchmarks/results/latest.json](benchmarks/results/latest.json) and [benchmarks/results/latest.md](benchmarks/results/latest.md)):

| Metric | Measured | Target |
| --- | --- | --- |
| Clean `cargo build --release` | `1.764 s` (0 external crates, 0 `unsafe`) | `< 3.0 s` |
| Canny step-edge localization | `0 px` max error (V: 116 rows, H: 116 cols, 0 multi-edge scanlines) | `<= 1 px` |
| RANSAC homography (30% outliers) | `0.0296 px` true-inlier RMSE (`0.1433 px` noisy, `70/70` inliers, 0 false outliers) | `< 0.5 px` |
| Stereo sub-pixel disparity (`10.25 px`) | `0.0848 px` MAE (`100.0%` valid interior) | `< 0.25 px` |
| 2-pass Union-Find CCL (`640x480`) | Exact match on all `80` components (count, ID, area, bbox, centroid) | Exact parity |
| `640x480` end-to-end subprocess speedup | **`51.89x`** (`49.77 ms` Rust subprocess vs `2582.80 ms` pure Python; `56.00x` compute-only) | `>= 10.0x` |
