# Architecture Decisions

## ADR-001: Zero-Dependency Safe Rust 2021 Core
- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Implement the entire image I/O, filtering, edge detection, corner/descriptor matching, homography RANSAC, stereo disparity, connected-components, and CLI stack using Rust 2021 `std` only (`[dependencies]` empty) with `#![forbid(unsafe_code)]`.
- **Rationale:** Guarantees zero third-party supply-chain risk, sub-3s clean release builds, memory safety without `unsafe`, and full algorithmic transparency.
- **Alternatives considered:** Depending on external image/linear-algebra crates (`image`, `nalgebra`, `rand`), rejected to enforce a self-contained zero-dependency architecture.

## ADR-002: Explicit `Image<T>` Bounds and Netpbm P5/P6 Codec
- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Store images as row-major `Vec<T>` with checked `width * height` invariants, non-zero dimensions, and explicit `BorderMode::{Clamp, Zero}` sampling; serialize via binary PGM (P5) and PPM (P6).
- **Rationale:** Eliminates out-of-bounds indexing and integer overflow on malformed headers while supporting lossless interoperability with external tools and Python verification harnesses without external image codecs.
- **Alternatives considered:** Unchecked flat slices or PNG/JPEG decoders (rejected for complexity and dependency overhead).

## ADR-003: Deterministic SplitMix64 Sampling and Order-Independent Outputs
- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Drive BRIEF-256 offset generation and RANSAC 4-point sampling from an explicit-seed `SplitMix64` PRNG and avoid `HashMap` iteration in all output paths.
- **Rationale:** Ensures bit-reproducible keypoints, descriptors, homographies, and component IDs across platforms and runs.
- **Alternatives considered:** Process-seeded RNG or hash-table label maps (rejected due to nondeterministic ordering).

## ADR-004: Hartley-Normalized DLT with Jacobi Eigensolver Inside RANSAC
- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Estimate homographies via Hartley point normalization followed by solving the smallest eigenvector of the 9x9 symmetric matrix $A^T A$ using cyclic Jacobi rotations, wrapped in a RANSAC loop scoring symmetric transfer error and refitting on all inliers.
- **Rationale:** Provides numerical conditioning invariant to pixel coordinate scale and achieves sub-pixel reprojection accuracy under high outlier ratios without external BLAS/LAPACK bindings.
- **Alternatives considered:** Direct unnormalized Gaussian elimination with `h8 = 1` (rejected because it breaks when `h8` is near zero and suffers severe ill-conditioning).

## ADR-005: Sliding-Window $O(W H D_{\max})$ Stereo SAD with Sub-Pixel Parabola & L-R Check
- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Compute stereo SAD disparity via rolling row/column box sums across disparities, fit a 3-point sub-pixel parabola into `1/16` px fixed-point `u16`, validate left-right consistency in the same pass, and project 3D depth via $Z = fB / d^*$.
- **Rationale:** Reduces stereo matching complexity from $O(W H D_{\max} w^2)$ to $O(W H D_{\max})$ in $O(WH)$ memory while eliminating occluded false matches.
- **Alternatives considered:** Naive per-pixel nested window loops (rejected for quadratic window scaling) or full 3D cost volume allocation (rejected for memory footprint).

## ADR-006: Two-Pass Union-Find CCL and Honest Cross-Language Verification
- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Label 8-connected components in two raster passes using Union-Find with path compression and union by rank, assigning canonical row-major IDs, and verify correctness and wall-clock speedup against a pure-Python stdlib baseline in `benchmarks/bench.py`.
- **Rationale:** Guarantees $O(W H \alpha(WH))$ runtime with deterministic IDs and verifies end-to-end subprocess performance and accuracy against an independent reference implementation.
- **Alternatives considered:** Recursive flood-fill (rejected due to stack-overflow risk on large masks).
