//! A queue from worker threads to the UI thread (finished frames, progress, readouts): kitchen's
//! lock-free channel, which never waits on a browser page's main thread.

pub use kitchen_threads::channel::*;
