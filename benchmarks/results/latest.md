# Measured Verification & Benchmark Results (`640x480`)

## Correctness Contract

| Check | Measured | Target | Status |
| --- | --- | --- | --- |
| Canny step-edge localization | `<= 0 px` (V:116, H:116, multi:0) | `<= 1 px` (1 px NMS) | PASS |
| RANSAC homography (30% outliers) | `RMSE = 0.0296 px` (70/70 inliers, 0 false outliers) | `< 0.5 px` | PASS |
| Stereo sub-pixel disparity (`10.25 px`) | `MAE = 0.0848 px` (100.0% valid) | `< 0.25 px` | PASS |
| 2-pass Union-Find CCL parity (`640x480`) | Exact match on all `80` components (count, area, bbox, centroid) | Exact parity | PASS |

## `640x480` Pipeline Performance (Pure-Python stdlib vs Rust `--release`)

| Stage | Pure Python (ms) | Rust Median (ms) |
| --- | ---: | ---: |
| Gaussian + Sobel + Canny | 510.20 | 6.93 |
| FAST-9 + BRIEF-256 + Match (+ RANSAC in Rust) | 551.07 | 28.85 |
| Stereo SAD (`D=16, r=3`) + Depth | 1504.46 | 10.07 |
| 2-Pass Union-Find CCL | 17.08 | 0.30 |
| **Total Pipeline (Compute)** | **2582.80** | **46.12** |
| **Rust End-to-End Subprocess (incl. spawn + PGM I/O)** | — | **49.77** |

- **End-to-end subprocess speedup:** **51.89x** (target `>= 10.0x`)
- **In-process compute speedup:** **56.00x**
