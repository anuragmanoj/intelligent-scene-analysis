# Security Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| 0.2.x / `main` | Yes |
| < 0.2 | No |

## Safety & Hardening Guarantees

- `#![forbid(unsafe_code)]` across library and binary crates.
- Checked dimension arithmetic and fallible `try_reserve_exact` allocations for image construction and label buffers.
- Strict finite-value and parameter-range validation across filtering, feature detection, homography estimation, and stereo depth projection.
- Netpbm (`P5`/`P6`) decoders validate magic headers, ASCII integer tokens, single-byte raster delimiters, and exact raster byte lengths before buffer allocation.

## Reporting a Vulnerability

Please report security issues privately by opening a GitHub Security Advisory on `anuragmanoj/intelligent-scene-analysis` rather than filing a public issue. Include a minimal reproduction input, affected function or CLI subcommand, and expected vs. observed behavior.
