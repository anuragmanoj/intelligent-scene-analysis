use std::collections::VecDeque;

use intelligent_scene_analysis::{
    connected_components, connected_components_8, GrayImage, SplitMix64,
};

#[test]
fn ccl_handles_empty_single_pixel_and_zero_threshold() {
    let empty = GrayImage::new(16, 12, 0).unwrap();
    let res = connected_components(&empty).unwrap();
    assert!(res.components.is_empty());
    assert!(res.labels.as_slice().iter().all(|&v| v == 0));

    let one = GrayImage::from_vec(1, 1, vec![255]).unwrap();
    let res1 = connected_components(&one).unwrap();
    assert_eq!(res1.components.len(), 1);
    assert_eq!(res1.components[0].id, 1);
    assert_eq!(res1.components[0].area, 1);
    assert_eq!(res1.components[0].bbox, [0, 0, 0, 0]);
    assert_eq!(res1.components[0].centroid, [0.0, 0.0]);
    assert_eq!(res1.labels.get(0, 0), Some(&1));

    // Threshold 0 treats all pixels as foreground (single component).
    let all_fg = connected_components_8(&empty, 0).unwrap();
    assert_eq!(all_fg.components.len(), 1);
    assert_eq!(all_fg.components[0].area, 16 * 12);
    assert_eq!(all_fg.components[0].bbox, [0, 0, 15, 11]);
}

#[test]
fn ccl_merges_u_shapes_diagonals_and_preserves_row_major_ids() {
    #[rustfmt::skip]
    let grid: [u8; 49] = [
        1, 0, 0, 0, 1, 0, 0,
        1, 0, 0, 0, 1, 0, 1,
        1, 0, 0, 0, 1, 0, 0,
        1, 1, 1, 1, 1, 0, 0,
        0, 0, 0, 0, 0, 0, 0,
        0, 1, 0, 0, 0, 1, 0,
        0, 0, 1, 0, 0, 0, 1,
    ];
    let mask = GrayImage::from_vec(7, 7, grid.to_vec()).unwrap();
    let res = connected_components(&mask).unwrap();
    assert_eq!(res.components.len(), 4);

    // ID 1: U-shape (area 11, bbox [0, 0, 4, 3]).
    let u_comp = &res.components[0];
    assert_eq!(u_comp.id, 1);
    assert_eq!(u_comp.area, 11);
    assert_eq!(u_comp.bbox, [0, 0, 4, 3]);

    // ID 2: isolated pixel at (6, 1).
    let iso = &res.components[1];
    assert_eq!(iso.id, 2);
    assert_eq!(iso.area, 1);
    assert_eq!(iso.bbox, [6, 1, 6, 1]);
    assert_eq!(iso.centroid, [6.0, 1.0]);

    // ID 3: 8-connected diagonal pair at (1, 5) and (2, 6).
    let diag1 = &res.components[2];
    assert_eq!(diag1.id, 3);
    assert_eq!(diag1.area, 2);
    assert_eq!(diag1.bbox, [1, 5, 2, 6]);
    assert_eq!(diag1.centroid, [1.5, 5.5]);

    // ID 4: 8-connected diagonal pair at (5, 5) and (6, 6).
    let diag2 = &res.components[3];
    assert_eq!(diag2.id, 4);
    assert_eq!(diag2.area, 2);
    assert_eq!(diag2.bbox, [5, 5, 6, 6]);
    assert_eq!(diag2.centroid, [5.5, 5.5]);
}

#[test]
fn ccl_matches_bfs_reference_on_random_masks() {
    let mut rng = SplitMix64::new(0xfeed_face_0001_0002);
    let (w, h) = (48, 36);
    for density in [15usize, 35, 55, 75] {
        let data: Vec<u8> = (0..w * h)
            .map(|_| if rng.gen_range(100) < density { 255 } else { 0 })
            .collect();
        let mask = GrayImage::from_vec(w, h, data.clone()).unwrap();
        let res = connected_components(&mask).unwrap();

        // Independent BFS 8-connected labeling in row-major discovery order.
        let mut ref_labels = vec![0u32; w * h];
        let mut ref_areas = Vec::new();
        let mut next_id = 0u32;
        let mut q = VecDeque::new();
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                if data[idx] == 0 || ref_labels[idx] != 0 {
                    continue;
                }
                next_id += 1;
                ref_labels[idx] = next_id;
                q.push_back((x, y));
                let mut area = 0usize;
                while let Some((cx, cy)) = q.pop_front() {
                    area += 1;
                    for ny in cy.saturating_sub(1)..=(cy + 1).min(h - 1) {
                        for nx in cx.saturating_sub(1)..=(cx + 1).min(w - 1) {
                            let nidx = ny * w + nx;
                            if data[nidx] != 0 && ref_labels[nidx] == 0 {
                                ref_labels[nidx] = next_id;
                                q.push_back((nx, ny));
                            }
                        }
                    }
                }
                ref_areas.push(area);
            }
        }

        assert_eq!(res.labels.as_slice(), ref_labels.as_slice());
        assert_eq!(res.components.len(), ref_areas.len());
        for (comp, &area) in res.components.iter().zip(ref_areas.iter()) {
            assert_eq!(comp.area, area);
        }
    }
}
