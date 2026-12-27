# intelligent-scene-analysis

Zero-dependency classical computer vision and scene analysis primitives implemented in safe Rust 2021 (`#![forbid(unsafe_code)]`, `std`-only).

## Scope

- **Core Image & Codec (`src/image.rs`):** Checked `Image<T>`, `GrayImage`, `ImageF32`, `RgbImage`, `BorderMode::{Clamp, Zero}`, and lossless binary PGM (P5) / PPM (P6) encoding and decoding.
- **Filtering & Edges (`src/edges.rs`):** Separable 1D Gaussian blur, 3x3 Sobel gradients, and Canny edge detection with 4-bin quantized NMS and dual-threshold hysteresis BFS.
- **Corners & Descriptors (`src/features.rs`):** Harris corner response, FAST-9 Bresenham circle detector, deterministic BRIEF-256 descriptors, and Hamming distance matcher with Lowe's ratio test.
- **Projective Geometry (`src/geometry.rs`):** Hartley point normalization, 4-point Normalized DLT via 9x9 Jacobi eigensolver, and SplitMix64 RANSAC homography estimation with symmetric transfer error.
- **Stereo & Depth (`src/stereo.rs`):** Sliding-window $O(W H D_{\max})$ SAD block matching, sub-pixel parabola interpolation (`1/16` px fixed-point), left-right consistency check, and 3D depth projection $Z = fB / d^*$.
- **Connected Components & CLI (`src/components.rs`, `src/main.rs`):** Two-pass 8-connected Union-Find labeling and CLI runner (`edges`, `match`, `stereo`, `ccl`, `bench`).

## Verification

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --release
python3 benchmarks/bench.py --verify
```
