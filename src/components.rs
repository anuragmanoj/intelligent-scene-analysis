//! Two-pass 8-connected components labeling using Union-Find (path compression + union by rank).

use crate::image::{GrayImage, Image};
use crate::SceneError;

/// Summary statistics for a single 8-connected foreground component.
#[derive(Debug, Clone, PartialEq)]
pub struct ComponentStats {
    /// Deterministic 1-based component identifier assigned in row-major first-encounter order.
    pub id: u32,
    /// Number of pixels belonging to this component.
    pub area: usize,
    /// Inclusive axis-aligned bounding box `[min_x, min_y, max_x, max_y]`.
    pub bbox: [usize; 4],
    /// Centroid `[mean_x, mean_y]` in pixel coordinates.
    pub centroid: [f64; 2],
}

/// Output of two-pass 8-connected components labeling.
#[derive(Debug, Clone, PartialEq)]
pub struct CclResult {
    /// Dense label map (`0` = background, `1..=components.len()` = component ID).
    pub labels: Image<u32>,
    /// Per-component statistics ordered by `id` (`1..=K`).
    pub components: Vec<ComponentStats>,
}

struct UnionFind {
    parent: Vec<u32>,
    rank: Vec<u8>,
}

impl UnionFind {
    fn new() -> Self {
        // Index 0 is reserved for background.
        Self {
            parent: vec![0],
            rank: vec![0],
        }
    }

    fn make_set(&mut self) -> Result<u32, SceneError> {
        let id = u32::try_from(self.parent.len()).map_err(|_| {
            SceneError::InvalidParameter("provisional label count exceeds u32::MAX")
        })?;
        self.parent.push(id);
        self.rank.push(0);
        Ok(id)
    }

    /// Iterative root lookup with full path compression (avoids recursion stack overflow).
    fn find(&mut self, mut x: u32) -> u32 {
        let mut root = x;
        while self.parent[root as usize] != root {
            root = self.parent[root as usize];
        }
        while self.parent[x as usize] != root {
            let next = self.parent[x as usize];
            self.parent[x as usize] = root;
            x = next;
        }
        root
    }

    fn union(&mut self, a: u32, b: u32) -> u32 {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return ra;
        }
        let rank_a = self.rank[ra as usize];
        let rank_b = self.rank[rb as usize];
        if rank_a < rank_b {
            self.parent[ra as usize] = rb;
            rb
        } else if rank_a > rank_b {
            self.parent[rb as usize] = ra;
            ra
        } else {
            self.parent[rb as usize] = ra;
            self.rank[ra as usize] = rank_a.saturating_add(1);
            ra
        }
    }

    fn len(&self) -> usize {
        self.parent.len()
    }
}

struct CompAcc {
    area: usize,
    min_x: usize,
    min_y: usize,
    max_x: usize,
    max_y: usize,
    sum_x: u128,
    sum_y: u128,
}

/// Labels 8-connected foreground regions (`pixel >= foreground_threshold`) in `O(W * H * alpha(W * H))`.
///
/// Component IDs `1..=K` are assigned deterministically in row-major first-encounter order without
/// hash-map iteration. An empty mask produces an all-zero label map and zero components.
pub fn connected_components_8(
    mask: &GrayImage,
    foreground_threshold: u8,
) -> Result<CclResult, SceneError> {
    let w = mask.width();
    let h = mask.height();
    let src = mask.as_slice();
    let mut labels = Vec::new();
    labels
        .try_reserve_exact(src.len())
        .map_err(|_| SceneError::DimensionOverflow {
            width: w,
            height: h,
        })?;
    labels.resize(src.len(), 0u32);
    let mut uf = UnionFind::new();

    // Pass 1: provisional labeling and equivalence recording across 8-connected past neighbors.
    for y in 0..h {
        let row = y * w;
        let prev_row = y.saturating_sub(1) * w;
        for x in 0..w {
            let idx = row + x;
            if src[idx] < foreground_threshold {
                continue;
            }
            let mut nbrs = [0u32; 4];
            let mut count = 0usize;
            if y > 0 {
                if x > 0 {
                    let l = labels[prev_row + x - 1];
                    if l != 0 {
                        nbrs[count] = l;
                        count += 1;
                    }
                }
                let l = labels[prev_row + x];
                if l != 0 {
                    nbrs[count] = l;
                    count += 1;
                }
                if x + 1 < w {
                    let l = labels[prev_row + x + 1];
                    if l != 0 {
                        nbrs[count] = l;
                        count += 1;
                    }
                }
            }
            if x > 0 {
                let l = labels[idx - 1];
                if l != 0 {
                    nbrs[count] = l;
                    count += 1;
                }
            }

            if count == 0 {
                labels[idx] = uf.make_set()?;
            } else {
                let mut root = uf.find(nbrs[0]);
                for &other in &nbrs[1..count] {
                    root = uf.union(root, other);
                }
                labels[idx] = root;
            }
        }
    }

    // Pass 2: assign contiguous canonical IDs 1..=K in row-major order and accumulate stats.
    let mut root_to_id = vec![0u32; uf.len()];
    let mut accs: Vec<CompAcc> = Vec::new();

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            let raw = labels[idx];
            if raw == 0 {
                continue;
            }
            let root = uf.find(raw) as usize;
            let cid = if root_to_id[root] == 0 {
                let next_id = (accs.len() + 1) as u32;
                root_to_id[root] = next_id;
                accs.push(CompAcc {
                    area: 1,
                    min_x: x,
                    min_y: y,
                    max_x: x,
                    max_y: y,
                    sum_x: x as u128,
                    sum_y: y as u128,
                });
                next_id
            } else {
                let id = root_to_id[root];
                let acc = &mut accs[(id - 1) as usize];
                acc.area += 1;
                if x < acc.min_x {
                    acc.min_x = x;
                }
                if x > acc.max_x {
                    acc.max_x = x;
                }
                if y < acc.min_y {
                    acc.min_y = y;
                }
                if y > acc.max_y {
                    acc.max_y = y;
                }
                acc.sum_x += x as u128;
                acc.sum_y += y as u128;
                id
            };
            labels[idx] = cid;
        }
    }

    let components = accs
        .into_iter()
        .enumerate()
        .map(|(i, acc)| ComponentStats {
            id: (i + 1) as u32,
            area: acc.area,
            bbox: [acc.min_x, acc.min_y, acc.max_x, acc.max_y],
            centroid: [
                acc.sum_x as f64 / acc.area as f64,
                acc.sum_y as f64 / acc.area as f64,
            ],
        })
        .collect();

    Ok(CclResult {
        labels: Image::from_vec(w, h, labels)?,
        components,
    })
}

/// Convenience wrapper for binary masks treating any non-zero pixel (`>= 1`) as foreground.
pub fn connected_components(mask: &GrayImage) -> Result<CclResult, SceneError> {
    connected_components_8(mask, 1)
}
