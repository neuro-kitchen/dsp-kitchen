//! What differs between the desktop and a browser tab, in one place (as Kotlin Multiplatform's
//! `expect` / `actual`): each target's file gives the same names, and the rest of the app calls
//! them and has no `cfg` of its own.
//!
//! | | desktop | browser, threaded build | browser, single thread |
//! |---|---|---|---|
//! | threads | the system's | web workers | none: work runs where it is asked for |
//! | a lock on the UI thread | waits | may not wait: spins | spins |
//! | files | the disk, a file dialog | the page's server | files the user picks |
//! | servers | QUIC, a profile per server | the page's own server (WebSocket) | the same |

#[cfg(not(target_family = "wasm"))]
mod desktop;
#[cfg(not(target_family = "wasm"))]
pub use desktop::*;

#[cfg(target_family = "wasm")]
mod web;
#[cfg(target_family = "wasm")]
pub use web::*;

/// Connecting, listing, opening, fetching and remote jobs on this target.
#[cfg(not(target_family = "wasm"))]
#[path = "desktop_remote.rs"]
pub mod remote;
#[cfg(target_family = "wasm")]
#[path = "web_remote.rs"]
pub mod remote;

/// Locks a mutex without waiting on a browser page's main thread (kitchen's).
pub use kitchen_threads::lock;
