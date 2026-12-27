#!/usr/bin/env python3
"""Pure-Python baseline, correctness verifier, and 640x480 subprocess benchmark."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from collections import deque
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RUST_BIN = REPO_ROOT / "target" / "release" / "intelligent-scene-analysis"
RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"


class SplitMix64:
    """Deterministic 64-bit SplitMix64 PRNG matching the Rust implementation."""

    def __init__(self, seed: int) -> None:
        self.state = seed & 0xFFFFFFFFFFFFFFFF

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF

    def next_f64_unit(self) -> float:
        return (self.next_u64() >> 11) * (1.0 / (1 << 53))


def encode_pgm_p5(w: int, h: int, data: bytes | bytearray) -> bytes:
    if w <= 0 or h <= 0:
        raise ValueError(f"PGM dimensions must be positive, got {w}x{h}")
    if len(data) != w * h:
        raise ValueError(f"PGM buffer mismatch: expected {w * h}, got {len(data)}")
    return f"P5\n{w} {h}\n255\n".encode("ascii") + bytes(data)


def decode_pgm_p5(raw: bytes) -> tuple[int, int, bytes]:
    pos = 0
    n = len(raw)

    def skip_ws_comments() -> None:
        nonlocal pos
        while pos < n:
            b = raw[pos]
            if b in (9, 10, 11, 12, 13, 32):
                pos += 1
            elif b == 35:  # '#'
                pos += 1
                while pos < n and raw[pos] not in (10, 13):
                    pos += 1
            else:
                break

    def next_tok() -> bytes:
        nonlocal pos
        skip_ws_comments()
        start = pos
        while pos < n and raw[pos] not in (9, 10, 11, 12, 13, 32, 35):
            pos += 1
        return raw[start:pos]

    magic = next_tok()
    if magic != b"P5":
        raise ValueError(f"expected P5 magic, got {magic!r}")
    w = int(next_tok())
    h = int(next_tok())
    if w <= 0 or h <= 0:
        raise ValueError(f"PGM dimensions must be positive, got {w}x{h}")
    maxval = int(next_tok())
    if maxval != 255:
        raise ValueError(f"expected maxval 255, got {maxval}")
    if pos >= n or raw[pos] not in (9, 10, 11, 12, 13, 32):
        raise ValueError("missing single whitespace delimiter after maxval")
    pos += 1  # single whitespace delimiter
    raster = raw[pos:]
    if len(raster) != w * h:
        raise ValueError(f"expected {w * h} bytes, got {len(raster)}")
    return w, h, raster


def generate_stereo_pair(w: int, h: int, shift_px: float) -> tuple[bytearray, bytearray]:
    left = bytearray(w * h)
    right = bytearray(w * h)
    sin = math.sin
    cos = math.cos
    for y in range(h):
        row = y * w
        yf = float(y)
        sy1 = 0.3 * sin(yf * 0.19)
        cy1 = yf * 0.31
        sy2 = yf * 0.41
        cy2 = yf * 0.61
        for x in range(w):
            xf = float(x)
            vl = (
                128.0
                + 42.0 * sin(xf * 0.27 + sy1)
                + 36.0 * cos(cy1 + 0.4 * cos(xf * 0.13))
                + 26.0 * sin(xf * 0.53 - sy2)
                + 18.0 * cos(xf * 0.17 + cy2)
            )
            li = int(round(vl))
            left[row + x] = 0 if li < 0 else (255 if li > 255 else li)
            xr = xf + shift_px
            vr = (
                128.0
                + 42.0 * sin(xr * 0.27 + sy1)
                + 36.0 * cos(cy1 + 0.4 * cos(xr * 0.13))
                + 26.0 * sin(xr * 0.53 - sy2)
                + 18.0 * cos(xr * 0.17 + cy2)
            )
            ri = int(round(vr))
            right[row + x] = 0 if ri < 0 else (255 if ri > 255 else ri)
    return left, right


def generate_ccl_mask(w: int, h: int) -> bytearray:
    if w < 584 or h < 420:
        raise ValueError(f"generate_ccl_mask requires at least 584x420, got {w}x{h}")
    mask = bytearray(w * h)
    # Deterministic mix of solid blocks, U-shapes, diagonal 8-connected chains, and rings.
    for by in range(4):
        for bx in range(5):
            x0 = 20 + bx * 120
            y0 = 20 + by * 110
            # Outer U-shape
            for dy in range(40):
                mask[(y0 + dy) * w + x0] = 255
                mask[(y0 + dy) * w + (x0 + 1)] = 255
                mask[(y0 + dy) * w + (x0 + 38)] = 255
                mask[(y0 + dy) * w + (x0 + 39)] = 255
            for dx in range(40):
                mask[(y0 + 38) * w + (x0 + dx)] = 255
                mask[(y0 + 39) * w + (x0 + dx)] = 255
            # Diagonal chain (8-connected)
            for d in range(20):
                mask[(y0 + 50 + d) * w + (x0 + 50 + d)] = 255
            # Nested square ring + isolated dot inside
            for d in range(24):
                mask[(y0 + 5) * w + (x0 + 60 + d)] = 255
                mask[(y0 + 28) * w + (x0 + 60 + d)] = 255
                mask[(y0 + 5 + d) * w + (x0 + 60)] = 255
                mask[(y0 + 5 + d) * w + (x0 + 83)] = 255
            mask[(y0 + 16) * w + (x0 + 71)] = 255
    return mask


# ---------------------------------------------------------------------------
# Pure-Python reference implementations (stdlib only)
# ---------------------------------------------------------------------------


def py_ccl_8(w: int, h: int, mask: bytes | bytearray, threshold: int = 1) -> list[dict]:
    labels = [0] * (w * h)
    parent = [0]
    rank = [0]

    def find(x: int) -> int:
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            nxt = parent[x]
            parent[x] = root
            x = nxt
        return root

    def union(a: int, b: int) -> int:
        ra = find(a)
        rb = find(b)
        if ra == rb:
            return ra
        if rank[ra] < rank[rb]:
            parent[ra] = rb
            return rb
        if rank[ra] > rank[rb]:
            parent[rb] = ra
            return ra
        parent[rb] = ra
        rank[ra] += 1
        return ra

    for y in range(h):
        row = y * w
        prev = (y - 1) * w
        for x in range(w):
            idx = row + x
            if mask[idx] < threshold:
                continue
            root = 0
            if y > 0:
                if x > 0:
                    lbl = labels[prev + x - 1]
                    if lbl:
                        root = find(lbl)
                lbl = labels[prev + x]
                if lbl:
                    root = union(root, lbl) if root else find(lbl)
                if x + 1 < w:
                    lbl = labels[prev + x + 1]
                    if lbl:
                        root = union(root, lbl) if root else find(lbl)
            if x > 0:
                lbl = labels[idx - 1]
                if lbl:
                    root = union(root, lbl) if root else find(lbl)
            if root == 0:
                nid = len(parent)
                parent.append(nid)
                rank.append(0)
                labels[idx] = nid
            else:
                labels[idx] = root

    root_to_id = [0] * len(parent)
    # Each entry: [area, min_x, min_y, max_x, max_y, sum_x, sum_y]
    accs: list[list[int]] = []
    for y in range(h):
        row = y * w
        for x in range(w):
            raw = labels[row + x]
            if raw == 0:
                continue
            r = find(raw)
            cid = root_to_id[r]
            if cid == 0:
                cid = len(accs) + 1
                root_to_id[r] = cid
                accs.append([1, x, y, x, y, x, y])
            else:
                acc = accs[cid - 1]
                acc[0] += 1
                if x < acc[1]:
                    acc[1] = x
                if x > acc[3]:
                    acc[3] = x
                if y < acc[2]:
                    acc[2] = y
                if y > acc[4]:
                    acc[4] = y
                acc[5] += x
                acc[6] += y

    return [
        {
            "id": i + 1,
            "area": a[0],
            "bbox": [a[1], a[2], a[3], a[4]],
            "centroid": [a[5] / a[0], a[6] / a[0]],
        }
        for i, a in enumerate(accs)
    ]


def py_canny_edges(w: int, h: int, img: bytes | bytearray, sigma: float, low: float, high: float) -> int:
    radius = max(1, math.ceil(3.0 * sigma))
    klen = 2 * radius + 1
    denom = 2.0 * sigma * sigma
    raw_k = [math.exp(-((i - radius) ** 2) / denom) for i in range(klen)]
    ksum = sum(raw_k)
    kern = [v / ksum for v in raw_k]

    # Separable Gaussian blur (horizontal + vertical)
    if w <= 0 or h <= 0:
        return 0
    horiz = [0.0] * (w * h)
    for y in range(h):
        row = y * w
        if w > 2 * radius:
            for x in range(radius, w - radius):
                acc = 0.0
                base = row + x - radius
                for ki, kv in enumerate(kern):
                    acc += kv * img[base + ki]
                horiz[row + x] = acc
            border_xs = list(range(0, radius)) + list(range(w - radius, w))
        else:
            border_xs = list(range(w))
        for x in border_xs:
            acc = 0.0
            for ki, kv in enumerate(kern):
                sx = x + ki - radius
                if sx < 0:
                    sx = 0
                elif sx >= w:
                    sx = w - 1
                acc += kv * img[row + sx]
            horiz[row + x] = acc

    blurred = [0.0] * (w * h)
    for y in range(h):
        out_off = y * w
        for ki, kv in enumerate(kern):
            sy = y + ki - radius
            if sy < 0:
                sy = 0
            elif sy >= h:
                sy = h - 1
            src_off = sy * w
            for x in range(w):
                blurred[out_off + x] += kv * horiz[src_off + x]

    # 3x3 Sobel + magnitude
    gx = [0.0] * (w * h)
    gy = [0.0] * (w * h)
    mag = [0.0] * (w * h)
    hypot = math.hypot
    for y in range(1, h - 1):
        r0 = (y - 1) * w
        r1 = y * w
        r2 = (y + 1) * w
        for x in range(1, w - 1):
            dx = (blurred[r0 + x + 1] - blurred[r0 + x - 1]) + 2.0 * (
                blurred[r1 + x + 1] - blurred[r1 + x - 1]
            ) + (blurred[r2 + x + 1] - blurred[r2 + x - 1])
            dy = (blurred[r2 + x - 1] - blurred[r0 + x - 1]) + 2.0 * (
                blurred[r2 + x] - blurred[r0 + x]
            ) + (blurred[r2 + x + 1] - blurred[r0 + x + 1])
            idx = r1 + x
            gx[idx] = dx
            gy[idx] = dy
            mag[idx] = hypot(dx, dy)

    # 4-bin NMS + Hysteresis BFS
    state = bytearray(w * h)
    q: deque[tuple[int, int]] = deque()
    atan2 = math.atan2
    pi = math.pi
    pi8 = pi / 8.0
    p3 = 3.0 * pi8
    p5 = 5.0 * pi8
    p7 = 7.0 * pi8

    for y in range(1, h - 1):
        row = y * w
        for x in range(1, w - 1):
            idx = row + x
            m = mag[idx]
            if m < low or m <= 0.0:
                continue
            ang = atan2(gy[idx], gx[idx])
            if ang < 0.0:
                ang += pi
            if ang < pi8 or ang >= p7:
                n1, n2 = mag[idx - 1], mag[idx + 1]
            elif ang < p3:
                n1, n2 = mag[idx - w - 1], mag[idx + w + 1]
            elif ang < p5:
                n1, n2 = mag[idx - w], mag[idx + w]
            else:
                n1, n2 = mag[idx - w + 1], mag[idx + w - 1]
            if m >= n1 and m > n2:
                if m >= high:
                    state[idx] = 255
                    q.append((x, y))
                else:
                    state[idx] = 1

    while q:
        cx, cy = q.popleft()
        for ny in range(max(0, cy - 1), min(h, cy + 2)):
            nrow = ny * w
            for nx in range(max(0, cx - 1), min(w, cx + 2)):
                nidx = nrow + nx
                if state[nidx] == 1:
                    state[nidx] = 255
                    q.append((nx, ny))

    return state.count(255)


def py_fast9_brief_match(
    w: int, h: int, left: bytes | bytearray, right: bytes | bytearray, threshold: int = 20, seed: int = 42
) -> int:
    circle = [
        (0, -3), (1, -3), (2, -2), (3, -1), (3, 0), (3, 1), (2, 2), (1, 3),
        (0, 3), (-1, 3), (-2, 2), (-3, 1), (-3, 0), (-3, -1), (-2, -2), (-1, -3),
    ]
    offs = [dy * w + dx for dx, dy in circle]
    o0, o4, o8, o12 = offs[0], offs[4], offs[8], offs[12]

    def detect_fast(img: bytes | bytearray) -> list[tuple[int, int, int]]:
        kps: list[tuple[int, int, int]] = []
        for y in range(15, h - 15):
            row = y * w
            for x in range(15, w - 15):
                idx = row + x
                c = img[idx]
                c0 = img[idx + o0] - c
                c4 = img[idx + o4] - c
                c8 = img[idx + o8] - c
                c12 = img[idx + o12] - c
                if not (
                    ((c0 > threshold or c8 > threshold) and (c4 > threshold or c12 > threshold))
                    or ((c0 < -threshold or c8 < -threshold) and (c4 < -threshold or c12 < -threshold))
                ):
                    continue
                diffs = [img[idx + o] - c for o in offs]
                br = dr = 0
                ok = False
                for step in range(24):
                    d = diffs[step & 15]
                    if d > threshold:
                        br += 1
                        dr = 0
                        if br >= 9:
                            ok = True
                            break
                    elif d < -threshold:
                        dr += 1
                        br = 0
                        if dr >= 9:
                            ok = True
                            break
                    else:
                        br = dr = 0
                if ok:
                    kps.append((abs(c0) + abs(c4) + abs(c8) + abs(c12), x, y))
        kps.sort(reverse=True)
        return kps[:250]

    rng = SplitMix64(seed)
    pairs = []
    for _ in range(256):
        dx1 = (rng.next_u64() % 31) - 15
        dy1 = (rng.next_u64() % 31) - 15
        dx2 = (rng.next_u64() % 31) - 15
        dy2 = (rng.next_u64() % 31) - 15
        pairs.append((dy1 * w + dx1, dy2 * w + dx2))

    def describe(img: bytes | bytearray, kps: list[tuple[int, int, int]]) -> list[int]:
        descs = []
        for _, x, y in kps:
            center = y * w + x
            bits = 0
            for bi, (p1, p2) in enumerate(pairs):
                if img[center + p1] < img[center + p2]:
                    bits |= 1 << bi
            descs.append(bits)
        return descs

    dl = describe(left, detect_fast(left))
    dr = describe(right, detect_fast(right))
    if len(dr) < 2:
        return 0
    matched = 0
    for q in dl:
        d1 = 999
        d2 = 999
        for t in dr:
            d = (q ^ t).bit_count()
            if d < d1:
                d2 = d1
                d1 = d
            elif d < d2:
                d2 = d
        if d1 < 0.75 * d2 and d1 <= 64:
            matched += 1
    return matched


def py_stereo_sad(
    w: int, h: int, left: bytes | bytearray, right: bytes | bytearray, max_disp: int = 16, radius: int = 3
) -> int:
    if w <= 0 or h <= 0:
        return 0
    win = 2 * radius + 1
    n = w * h
    best_d = [0] * n
    best_c = [1 << 30] * n
    r_best_d = [0] * n
    r_best_c = [1 << 30] * n
    d_max = min(max_disp, w)

    for d in range(d_max):
        ring = [[0] * w for _ in range(win)]
        col_sum = [0] * w
        for k in range(win):
            sy = 0 if k < radius else min(h - 1, k - radius)
            l_off = sy * w
            r0 = right[l_off]
            slot = ring[k]
            for u in range(w):
                rv = right[l_off + u - d] if u >= d else r0
                diff = abs(left[l_off + u] - rv)
                slot[u] = diff
                col_sum[u] += diff

        for y in range(h):
            if y > 0:
                old_slot = ring[(y - 1) % win]
                y_in = min(h - 1, y + radius)
                l_off = y_in * w
                r0 = right[l_off]
                for u in range(w):
                    col_sum[u] -= old_slot[u]
                    rv = right[l_off + u - d] if u >= d else r0
                    diff = abs(left[l_off + u] - rv)
                    old_slot[u] = diff
                    col_sum[u] += diff

            acc = 0
            for k in range(win):
                sx = 0 if k < radius else min(w - 1, k - radius)
                acc += col_sum[sx]

            row_off = y * w
            for x in range(w):
                if x > 0:
                    x_out = 0 if x <= radius else x - 1 - radius
                    x_in = min(w - 1, x + radius)
                    acc = acc - col_sum[x_out] + col_sum[x_in]
                if x < d:
                    continue
                idx = row_off + x
                if acc < best_c[idx]:
                    best_c[idx] = acc
                    best_d[idx] = d
                ridx = row_off + (x - d)
                if acc < r_best_c[ridx]:
                    r_best_c[ridx] = acc
                    r_best_d[ridx] = d

    valid = 0
    for y in range(h):
        row_off = y * w
        for x in range(w):
            ld = best_d[row_off + x]
            if ld > 0 and abs(ld - r_best_d[row_off + x - ld]) <= 1:
                valid += 1
    return valid


# ---------------------------------------------------------------------------
# Subprocess verification & benchmarking
# ---------------------------------------------------------------------------


def ensure_release_binary() -> float:
    t0 = time.perf_counter()
    subprocess.run(
        ["cargo", "build", "--release", "--quiet"],
        cwd=str(REPO_ROOT),
        check=True,
        capture_output=True,
        text=True,
    )
    return time.perf_counter() - t0


def run_rust(args: list[str]) -> tuple[dict, float]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(RUST_BIN), *args],
        cwd=str(REPO_ROOT),
        check=True,
        capture_output=True,
        text=True,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return json.loads(proc.stdout.strip()), elapsed_ms


def verify_canny(tmp: Path) -> dict:
    w, h = 128, 128
    # Vertical step at x = 64
    v_img = bytearray(w * h)
    for y in range(h):
        for x in range(w):
            v_img[y * w + x] = 220 if x >= 64 else 30
    v_in = tmp / "v_step.pgm"
    v_out = tmp / "v_edges.pgm"
    v_in.write_bytes(encode_pgm_p5(w, h, v_img))
    run_rust(["edges", "--input", str(v_in), "--output", str(v_out), "--sigma", "1.2", "--low", "40", "--high", "100"])
    vw, vh, ve = decode_pgm_p5(v_out.read_bytes())
    if (vw, vh) != (w, h):
        raise ValueError(f"unexpected vertical edge dimensions: {(vw, vh)}")

    v_max_err = 0
    v_rows_hit = 0
    v_multi_edge_rows = 0
    for y in range(6, h - 6):
        xs = [x for x in range(w) if ve[y * w + x] == 255]
        if len(xs) == 1:
            v_rows_hit += 1
            v_max_err = max(v_max_err, abs(xs[0] - 64))
        elif len(xs) > 1:
            v_multi_edge_rows += 1
            for x in xs:
                v_max_err = max(v_max_err, abs(x - 64))

    # Horizontal step at y = 64
    h_img = bytearray(w * h)
    for y in range(h):
        val = 220 if y >= 64 else 30
        for x in range(w):
            h_img[y * w + x] = val
    h_in = tmp / "h_step.pgm"
    h_out = tmp / "h_edges.pgm"
    h_in.write_bytes(encode_pgm_p5(w, h, h_img))
    run_rust(["edges", "--input", str(h_in), "--output", str(h_out), "--sigma", "1.2", "--low", "40", "--high", "100"])
    hw, hh, he = decode_pgm_p5(h_out.read_bytes())
    if (hw, hh) != (w, h):
        raise ValueError(f"unexpected horizontal edge dimensions: {(hw, hh)}")

    h_max_err = 0
    h_cols_hit = 0
    h_multi_edge_cols = 0
    for x in range(6, w - 6):
        ys = [y for y in range(h) if he[y * w + x] == 255]
        if len(ys) == 1:
            h_cols_hit += 1
            h_max_err = max(h_max_err, abs(ys[0] - 64))
        elif len(ys) > 1:
            h_multi_edge_cols += 1
            for y in ys:
                h_max_err = max(h_max_err, abs(y - 64))

    max_err = max(v_max_err, h_max_err)
    passed = (
        v_rows_hit >= 110
        and h_cols_hit >= 110
        and v_multi_edge_rows == 0
        and h_multi_edge_cols == 0
        and max_err <= 1
    )
    return {
        "vertical_rows_detected": v_rows_hit,
        "horizontal_cols_detected": h_cols_hit,
        "multi_edge_scanlines": v_multi_edge_rows + h_multi_edge_cols,
        "max_localization_error_px": max_err,
        "target_max_px": 1,
        "passed": passed,
    }


def verify_ransac(tmp: Path) -> dict:
    h_true = [1.08, -0.14, 24.5, 0.12, 0.96, -18.2, 0.00035, -0.00022, 1.0]

    def proj(h_mat: list[float], x: float, y: float) -> tuple[float, float]:
        w = h_mat[6] * x + h_mat[7] * y + h_mat[8]
        return (h_mat[0] * x + h_mat[1] * y + h_mat[2]) / w, (h_mat[3] * x + h_mat[4] * y + h_mat[5]) / w

    rng = SplitMix64(0xCAFEBABE99990001)
    total = 100
    n_inliers = 70
    rows = ["sx,sy,dx,dy"]
    src_pts = []
    dst_pts = []
    for i in range(total):
        x = 20.0 + rng.next_f64_unit() * 580.0
        y = 20.0 + rng.next_f64_unit() * 440.0
        src_pts.append((x, y))
        if i < n_inliers:
            u, v = proj(h_true, x, y)
            jx = (rng.next_f64_unit() - 0.5) * 0.35
            jy = (rng.next_f64_unit() - 0.5) * 0.35
            dx, dy = u + jx, v + jy
        else:
            dx = rng.next_f64_unit() * 640.0
            dy = rng.next_f64_unit() * 480.0
        dst_pts.append((dx, dy))
        rows.append(f"{x:.8f},{y:.8f},{dx:.8f},{dy:.8f}")

    csv_path = tmp / "points.csv"
    csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    res, _ = run_rust([
        "match",
        "--points-csv",
        str(csv_path),
        "--ransac-iters",
        "500",
        "--inlier-thresh",
        "2.0",
        "--min-inliers",
        "40",
        "--seed",
        "2026",
    ])
    h_est = res["homography"]
    inlier_mask = res["inliers"]

    sq_sum = 0.0
    for i in range(n_inliers):
        pu, pv = proj(h_est, src_pts[i][0], src_pts[i][1])
        tu, tv = proj(h_true, src_pts[i][0], src_pts[i][1])
        sq_sum += (pu - tu) ** 2 + (pv - tv) ** 2
    true_rmse = math.sqrt(sq_sum / n_inliers)

    mask_consistent = len(inlier_mask) == total and sum(bool(v) for v in inlier_mask) == res["inlier_count"]
    true_inliers_marked = sum(1 for v in inlier_mask[:n_inliers] if v)

    false_outlier_inliers = 0
    for i in range(n_inliers, total):
        tu, tv = proj(h_true, src_pts[i][0], src_pts[i][1])
        if math.hypot(dst_pts[i][0] - tu, dst_pts[i][1] - tv) > 10.0 and inlier_mask[i]:
            false_outlier_inliers += 1

    passed = (
        mask_consistent
        and true_inliers_marked >= 68
        and res["inlier_count"] >= 68
        and false_outlier_inliers == 0
        and res["rmse_px"] < 0.5
        and true_rmse < 0.5
    )
    return {
        "total_points": total,
        "outlier_ratio": 0.30,
        "inlier_count": res["inlier_count"],
        "true_inliers_marked": true_inliers_marked,
        "mask_consistent": mask_consistent,
        "false_outlier_inliers": false_outlier_inliers,
        "reported_rmse_px": round(res["rmse_px"], 6),
        "true_inlier_rmse_px": round(true_rmse, 6),
        "target_max_rmse_px": 0.5,
        "passed": passed,
    }


def evaluate_stereo_raw(w: int, h: int, raw_vals: tuple[int, ...], true_disp: float) -> dict:
    total = 0
    valid = 0
    err_sum = 0.0
    for y in range(4, h - 4):
        row = y * w
        for x in range(28, w - 4):
            total += 1
            rv = raw_vals[row + x]
            if rv > 0:
                valid += 1
                err_sum += abs((rv / 16.0) - true_disp)
    valid_ratio = valid / total if total else 0.0
    mae = round(err_sum / valid, 6) if valid > 0 else None
    passed = valid_ratio >= 0.95 and mae is not None and mae < 0.25
    return {
        "true_disparity_px": true_disp,
        "valid_interior_ratio": round(valid_ratio, 4),
        "mae_px": mae,
        "target_max_mae_px": 0.25,
        "passed": passed,
    }


def verify_stereo(tmp: Path) -> dict:
    w, h = 160, 96
    true_disp = 10.25
    left, right = generate_stereo_pair(w, h, true_disp)
    lp = tmp / "stereo_l.pgm"
    rp = tmp / "stereo_r.pgm"
    raw_out = tmp / "disp.bin"
    lp.write_bytes(encode_pgm_p5(w, h, left))
    rp.write_bytes(encode_pgm_p5(w, h, right))
    run_rust([
        "stereo",
        "--left",
        str(lp),
        "--right",
        str(rp),
        "--raw-out",
        str(raw_out),
        "--max-disp",
        "24",
        "--radius",
        "4",
        "--lr-tol",
        "1.0",
    ])
    raw_bytes = raw_out.read_bytes()
    if len(raw_bytes) != w * h * 2:
        raise ValueError(f"expected {w * h * 2} disparity bytes, got {len(raw_bytes)}")
    raw_vals = struct.unpack(f"<{w * h}H", raw_bytes)
    return evaluate_stereo_raw(w, h, raw_vals, true_disp)


def verify_ccl_and_benchmark_640x480(tmp: Path, runs: int) -> tuple[dict, dict]:
    w, h = 640, 480
    left, right = generate_stereo_pair(w, h, 8.0)
    mask = generate_ccl_mask(w, h)

    lp = tmp / "bench_l.pgm"
    rp = tmp / "bench_r.pgm"
    mp = tmp / "bench_mask.pgm"
    lp.write_bytes(encode_pgm_p5(w, h, left))
    rp.write_bytes(encode_pgm_p5(w, h, right))
    mp.write_bytes(encode_pgm_p5(w, h, mask))

    # 1. Exact CCL parity vs pure-Python baseline on 640x480
    t_py_ccl0 = time.perf_counter()
    py_comps = py_ccl_8(w, h, mask, 1)
    py_ccl_ms = (time.perf_counter() - t_py_ccl0) * 1000.0

    rust_ccl_res, rust_ccl_wall_ms = run_rust(["ccl", "--input", str(mp), "--threshold", "1", "--format", "json"])
    rust_comps = rust_ccl_res["components"]
    ccl_exact = len(py_comps) == len(rust_comps)
    if ccl_exact:
        for pc, rc in zip(py_comps, rust_comps):
            if (
                pc["id"] != rc["id"]
                or pc["area"] != rc["area"]
                or pc["bbox"] != rc["bbox"]
                or abs(pc["centroid"][0] - rc["centroid"][0]) > 1e-6
                or abs(pc["centroid"][1] - rc["centroid"][1]) > 1e-6
            ):
                ccl_exact = False
                break

    ccl_check = {
        "component_count": len(rust_comps),
        "python_count": len(py_comps),
        "exact_count_area_bbox_centroid_match": ccl_exact,
        "python_ccl_ms": round(py_ccl_ms, 3),
        "rust_ccl_subprocess_ms": round(rust_ccl_wall_ms, 3),
        "passed": ccl_exact and len(rust_comps) > 0,
    }

    # 2. Pure-Python full 640x480 pipeline baseline (same inputs & parameters)
    t0 = time.perf_counter()
    py_edge_px = py_canny_edges(w, h, left, 1.4, 20.0, 60.0)
    py_edges_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    py_matches = py_fast9_brief_match(w, h, left, right, 20, 42)
    py_features_ms = (time.perf_counter() - t1) * 1000.0

    t2 = time.perf_counter()
    py_valid_disp = py_stereo_sad(w, h, left, right, 16, 3)
    py_stereo_ms = (time.perf_counter() - t2) * 1000.0

    py_total_ms = py_edges_ms + py_features_ms + py_stereo_ms + py_ccl_ms

    # 3. Rust release binary subprocess on identical 640x480 PGM files
    wall_samples: list[float] = []
    internal_samples: list[float] = []
    edges_samples: list[float] = []
    features_samples: list[float] = []
    stereo_samples: list[float] = []
    ccl_samples: list[float] = []
    outputs_valid = True
    last_payload: dict = {}
    for _ in range(runs):
        payload, wall_ms = run_rust([
            "bench",
            "--left",
            str(lp),
            "--right",
            str(rp),
            "--mask",
            str(mp),
            "--sigma",
            "1.4",
            "--low",
            "20",
            "--high",
            "60",
            "--max-disp",
            "16",
            "--radius",
            "3",
            "--seed",
            "42",
        ])
        # Verify every benchmark run produced genuine pipeline outputs matching baseline tolerances.
        edge_diff_ratio = abs(payload["edge_pixels"] - py_edge_px) / max(1, py_edge_px)
        run_ok = (
            payload["width"] == w
            and payload["height"] == h
            and payload["edge_pixels"] > 0
            and edge_diff_ratio <= 0.02
            and payload["matches"] > 0
            and payload["inliers"] > 0
            and payload["valid_disparities"] == py_valid_disp
            and payload["component_count"] == len(py_comps)
        )
        outputs_valid = outputs_valid and run_ok
        wall_samples.append(wall_ms)
        internal_samples.append(payload["total_ms"])
        edges_samples.append(payload["edges_ms"])
        features_samples.append(payload["features_ms"])
        stereo_samples.append(payload["stereo_ms"])
        ccl_samples.append(payload["ccl_ms"])
        last_payload = payload

    rust_wall_med = statistics.median(wall_samples)
    rust_internal_med = statistics.median(internal_samples)
    rust_edges_med = statistics.median(edges_samples)
    rust_features_med = statistics.median(features_samples)
    rust_stereo_med = statistics.median(stereo_samples)
    rust_ccl_med = statistics.median(ccl_samples)
    e2e_speedup = py_total_ms / rust_wall_med
    compute_speedup = py_total_ms / rust_internal_med

    perf = {
        "resolution": "640x480",
        "runs": runs,
        "python_edges_ms": round(py_edges_ms, 2),
        "python_features_ms": round(py_features_ms, 2),
        "python_stereo_ms": round(py_stereo_ms, 2),
        "python_ccl_ms": round(py_ccl_ms, 2),
        "python_total_ms": round(py_total_ms, 2),
        "python_edge_pixels": py_edge_px,
        "python_matches": py_matches,
        "python_valid_disparities": py_valid_disp,
        "rust_edges_median_ms": round(rust_edges_med, 2),
        "rust_features_median_ms": round(rust_features_med, 2),
        "rust_stereo_median_ms": round(rust_stereo_med, 2),
        "rust_ccl_median_ms": round(rust_ccl_med, 2),
        "rust_internal_median_ms": round(rust_internal_med, 2),
        "rust_subprocess_median_ms": round(rust_wall_med, 2),
        "rust_edge_pixels": last_payload["edge_pixels"],
        "rust_matches": last_payload["matches"],
        "rust_inliers": last_payload["inliers"],
        "rust_valid_disparities": last_payload["valid_disparities"],
        "outputs_validated": outputs_valid,
        "end_to_end_speedup": round(e2e_speedup, 2),
        "compute_speedup": round(compute_speedup, 2),
        "target_min_speedup": 10.0,
        "passed": outputs_valid and e2e_speedup >= 10.0,
    }
    return ccl_check, perf


def format_markdown(report: dict) -> str:
    perf = report["benchmark_640x480"]
    canny = report["correctness"]["canny"]
    ransac = report["correctness"]["ransac"]
    stereo = report["correctness"]["stereo"]
    ccl = report["correctness"]["ccl"]
    stereo_mae_str = f"{stereo['mae_px']:.4f} px" if stereo["mae_px"] is not None else "N/A"
    ccl_parity_str = (
        f"Exact match on all `{ccl['component_count']}` components (count, area, bbox, centroid)"
        if ccl["exact_count_area_bbox_centroid_match"]
        else f"Mismatch (Rust: `{ccl['component_count']}`, Python: `{ccl['python_count']}`)"
    )
    return "\n".join([
        "# Measured Verification & Benchmark Results (`640x480`)",
        "",
        "## Correctness Contract",
        "",
        "| Check | Measured | Target | Status |",
        "| --- | --- | --- | --- |",
        f"| Canny step-edge localization | `<= {canny['max_localization_error_px']} px` (V:{canny['vertical_rows_detected']}, H:{canny['horizontal_cols_detected']}, multi:{canny['multi_edge_scanlines']}) | `<= 1 px` (1 px NMS) | {'PASS' if canny['passed'] else 'FAIL'} |",
        f"| RANSAC homography (30% outliers) | `RMSE = {ransac['true_inlier_rmse_px']:.4f} px` ({ransac['inlier_count']}/70 inliers, {ransac['false_outlier_inliers']} false outliers) | `< 0.5 px` | {'PASS' if ransac['passed'] else 'FAIL'} |",
        f"| Stereo sub-pixel disparity (`10.25 px`) | `MAE = {stereo_mae_str}` ({stereo['valid_interior_ratio']*100:.1f}% valid) | `< 0.25 px` | {'PASS' if stereo['passed'] else 'FAIL'} |",
        f"| 2-pass Union-Find CCL parity (`640x480`) | {ccl_parity_str} | Exact parity | {'PASS' if ccl['passed'] else 'FAIL'} |",
        "",
        "## `640x480` Pipeline Performance (Pure-Python stdlib vs Rust `--release`)",
        "",
        "| Stage | Pure Python (ms) | Rust Median (ms) |",
        "| --- | ---: | ---: |",
        f"| Gaussian + Sobel + Canny | {perf['python_edges_ms']:.2f} | {perf['rust_edges_median_ms']:.2f} |",
        f"| FAST-9 + BRIEF-256 + Match (+ RANSAC in Rust) | {perf['python_features_ms']:.2f} | {perf['rust_features_median_ms']:.2f} |",
        f"| Stereo SAD (`D=16, r=3`) + Depth | {perf['python_stereo_ms']:.2f} | {perf['rust_stereo_median_ms']:.2f} |",
        f"| 2-Pass Union-Find CCL | {perf['python_ccl_ms']:.2f} | {perf['rust_ccl_median_ms']:.2f} |",
        f"| **Total Pipeline (Compute)** | **{perf['python_total_ms']:.2f}** | **{perf['rust_internal_median_ms']:.2f}** |",
        f"| **Rust End-to-End Subprocess (incl. spawn + PGM I/O)** | — | **{perf['rust_subprocess_median_ms']:.2f}** |",
        "",
        f"- **End-to-end subprocess speedup:** **{perf['end_to_end_speedup']:.2f}x** (target `>= 10.0x`)",
        f"- **In-process compute speedup:** **{perf['compute_speedup']:.2f}x**",
        "",
    ])


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify correctness and benchmark Rust vs pure-Python 640x480 pipeline.")
    parser.add_argument("--verify", action="store_true", help="Fail non-zero if any correctness or speedup gate fails.")
    parser.add_argument("--runs", type=int, default=3, help="Number of Rust subprocess benchmark runs (median reported).")
    parser.add_argument("--write-results", action="store_true", help="Write latest.json and latest.md under benchmarks/results/.")
    args = parser.parse_args()

    if args.runs < 1:
        print("error: --runs must be >= 1", file=sys.stderr)
        return 2

    build_s = ensure_release_binary()
    with tempfile.TemporaryDirectory(prefix="isa_bench_") as td:
        tmp = Path(td)
        canny = verify_canny(tmp)
        ransac = verify_ransac(tmp)
        stereo = verify_stereo(tmp)
        ccl, perf = verify_ccl_and_benchmark_640x480(tmp, args.runs)

    all_passed = all([canny["passed"], ransac["passed"], stereo["passed"], ccl["passed"], perf["passed"]])
    report = {
        "repo": "anuragmanoj/intelligent-scene-analysis",
        "release_build_s": round(build_s, 3) if build_s is not None else None,
        "all_passed": all_passed,
        "correctness": {
            "canny": canny,
            "ransac": ransac,
            "stereo": stereo,
            "ccl": ccl,
        },
        "benchmark_640x480": perf,
    }

    serialized = json.dumps(report, indent=2, allow_nan=False)
    if args.write_results:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        (RESULTS_DIR / "latest.json").write_text(serialized + "\n", encoding="utf-8")
        (RESULTS_DIR / "latest.md").write_text(format_markdown(report), encoding="utf-8")

    print(serialized)
    if args.verify and not all_passed:
        print("CONTRACT VERIFICATION FAILED", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
