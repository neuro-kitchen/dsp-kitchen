use crate::base::compute::{row_position, row_share};
use cubecl::prelude::*;

/// Merges `b`'s `(count, mean, m2)` into `a`'s (Chan et al. parallel variance); an empty `b`
/// leaves `a`.
#[cube]
fn merge<F: Float>(n: &mut F, mean: &mut F, m2: &mut F, nb: F, mb: F, qb: F) {
    if nb > F::new(0.0f32) {
        let na = *n;
        let total = na + nb;
        let delta = mb - *mean;
        *mean += delta * nb / total;
        *m2 += qb + delta * delta * na * nb / total;
        *n = total;
    }
}

/// Merges the plane's moments across its lanes by a butterfly of shuffles (every lane ends with
/// the plane's total).
#[cube]
fn plane_merge<F: Float>(n: &mut F, mean: &mut F, m2: &mut F) {
    let mut mask = PLANE_DIM / 2u32;
    while mask > 0u32 {
        let nb = plane_shuffle_xor(*n, mask);
        let mb = plane_shuffle_xor(*mean, mask);
        let qb = plane_shuffle_xor(*m2, mask);
        merge::<F>(n, mean, m2, nb, mb, qb);
        mask /= 2u32;
    }
}

/// [`super::row_mean_std_kernel`] with the cube's partial moments merged by plane shuffles: each
/// plane merges its lanes, then the first plane merges the planes' totals. `units` (the cube's x
/// size, a power of two) is a multiple of the plane size, which is fixed.
#[cube(launch)]
pub fn row_mean_std_plane_kernel<F: Float>(
    input: &[F],
    out_mean: &mut [F],
    out_std: &mut [F],
    rows: u32,
    cols: u32,
    #[comptime] units: u32,
) {
    let row = row_position();
    // `row` is uniform across the cube, so every unit of a cube takes the same branch
    if row < rows {
        let unit = UNIT_POS_X;
        let base = (row * cols) as usize;

        // Welford over this unit's share of the row
        let mut n = F::new(0.0f32);
        let mut mean = F::new(0.0f32);
        let mut m2 = F::new(0.0f32);
        let share = row_share(cols, units);
        let mut col = share.start;
        while col < share.end {
            let x = input[base + col as usize];
            n += F::new(1.0f32);
            let delta = x - mean;
            mean += delta / n;
            m2 += delta * (x - mean);
            col += share.step;
        }

        plane_merge::<F>(&mut n, &mut mean, &mut m2);
        let mut count_s = Shared::<[F]>::new_slice(comptime!(units as usize));
        let mut mean_s = Shared::<[F]>::new_slice(comptime!(units as usize));
        let mut m2_s = Shared::<[F]>::new_slice(comptime!(units as usize));
        let planes = units / PLANE_DIM;
        let plane = unit / PLANE_DIM;
        if UNIT_POS_PLANE == 0u32 {
            count_s[plane as usize] = n;
            mean_s[plane as usize] = mean;
            m2_s[plane as usize] = m2;
        }
        sync_cube();

        // The first plane (all its lanes, so the shuffles stay uniform) merges the planes' totals
        if plane == 0u32 {
            let lane = UNIT_POS_PLANE;
            let mut cn = F::new(0.0f32);
            let mut cm = F::new(0.0f32);
            let mut cq = F::new(0.0f32);
            // A plane holds at most `PLANE_DIM` totals per pass; larger cubes fold in turns
            let mut p = lane;
            while p < planes {
                merge::<F>(&mut cn, &mut cm, &mut cq, count_s[p as usize], mean_s[p as usize], m2_s[p as usize]);
                p += PLANE_DIM;
            }
            plane_merge::<F>(&mut cn, &mut cm, &mut cq);
            if lane == 0u32 {
                out_mean[row as usize] = cm;
                let total = F::max(cn, F::new(1.0f32));
                out_std[row as usize] = F::sqrt(cq / total);
            }
        }
    }
}
