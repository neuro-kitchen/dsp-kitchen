use crate::base::compute::element_position;
use cubecl::prelude::*;

/// Peak-to-peak height of every row of `[rows, snippet_len]` snippets (`rows` = spikes × K
/// neighbours): one unit per row.
#[cube(launch)]
pub fn snippet_peak_to_peak_kernel(snippets: &[f32], out: &mut [f32], rows: u32, snippet_len: u32) {
    let row = element_position() as u32;
    if row < rows {
        let base = row * snippet_len;
        let mut lo = snippets[base as usize];
        let mut hi = lo;
        let mut t = 1u32;
        while t < snippet_len {
            let v = snippets[(base + t) as usize];
            lo = f32::min(lo, v);
            hi = f32::max(hi, v);
            t += 1u32;
        }
        out[row as usize] = hi - lo;
    }
}
