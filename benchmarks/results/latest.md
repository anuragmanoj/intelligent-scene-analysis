# Measured Verification & Benchmark Results (`640x480`)

## Correctness Contract

| Check | Measured | Target | Status |
| --- | --- | --- | --- |
| Canny step-edge localization | `<= 0 px` (V:116, H:116) | `<= 1 px` | PASS |
| RANSAC homography (30% outliers) | `RMSE = 0.0296 px` (70/70 inliers, 0 false outliers) | `< 0.5 px` | PASS |
| Stereo sub-pixel disparity (`10.25 px`) | `MAE = 0.0848 px` (100.0% valid) | `< 0.25 px` | PASS |
| 2-pass Union-Find CCL parity (`640x480`) | Exact match on all `80` components (count, area, bbox, centroid) | Exact parity | PASS |

## `640x480` Pipeline Performance (Pure-Python stdlib vs Rust `--release`)

| Stage | Pure Python (ms) | Rust Internal (ms) |
| --- | ---: | ---: |
| Gaussian + Sobel + Canny | 497.16 | 6.57 |
| FAST-9 + BRIEF-256 + Match (+ RANSAC in Rust) | 565.01 | 26.04 |
| Stereo SAD (`D=16, r=3`) + Depth | 1461.27 | 9.85 |
| 2-Pass Union-Find CCL | 16.20 | 0.26 |
| **Total Pipeline (Compute)** | **2539.63** | **42.79** |
| **Rust End-to-End Subprocess (incl. spawn + PGM I/O)** | — | **46.29** |

- **End-to-end subprocess speedup:** **54.86x** (target `>= 10.0x`)
- **In-process compute speedup:** **59.35x**
