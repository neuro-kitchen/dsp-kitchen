//! Snippets of spikes on their probe neighbours: the window cutting and sub-sample realignment are
//! dspk-ops' ([`dspk_ops::events::snippets`]); which channels a spike's snippet holds (its primary
//! and nearest contacts) is the probe's, here; and SpikeInterface's detection prototype ([`prototype`](mod@prototype)).

mod device;
pub mod extractor;
pub mod prototype;

pub use crate::types::{SnippetBatch, WaveformSnippet};
pub use device::{VramSnippets, execute_extract_sinc_in_vram};
pub use dspk_ops::events::snippets::{SINC_KERNEL_RADIUS, extraction_margin};
pub use extractor::{
    DEFAULT_SNIPPET_K_NEIGHBORS, DEFAULT_SNIPPET_POST_SAMPLES, DEFAULT_SNIPPET_PRE_SAMPLES, SnippetOptions,
    extract_snippet_batch, extract_snippets, extract_snippets_single_channel, read_snippets, snippet_fits,
};
pub use prototype::prototype;
