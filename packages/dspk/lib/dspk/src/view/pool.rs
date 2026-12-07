//! The threads a view's host work is split over: kitchen's (`kitchen-threads`, moved there from
//! here in 0.0.16, so every app splits its work the same way). On the desktop and a server:
//! rayon's own. In a browser built with threads: a pool of web workers the page starts
//! ([`start_browser_pool`]), used once every worker runs, and never from the page's own thread.
//! Else one thread.

pub use kitchen_threads::start_browser_pool;
pub(crate) use kitchen_threads::{run, threads};
