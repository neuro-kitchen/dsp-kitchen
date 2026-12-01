//! `dspk-live`: dsp-kitchen's live app, tuned for live operations: devices, streaming, a director
//! and its viewers. Only the crate exists so far; the live code is still in the libraries and the
//! app behind their `live` and `device` features, and moves here from Wednesday 2026-12-02
//! (`.tasks/next/50_kitchen-shared-views.md`, section 9).

fn main() {
    println!(
        "dspk-live {}: dsp-kitchen's live app (devices, streaming, director and viewers).",
        env!("CARGO_PKG_VERSION")
    );
    println!("Not built yet: the live features arrive from Wednesday 2026-12-02. Until then use `dspk device …`.");
}
