//! dspk's core: the work on one folder, with no window. Whoever works on it (the desktop app, an
//! agent, a server's client, a script) does so through kitchen's runtime API, on the same
//! documents and with the same calls.
//!
//! - [`Core`]: kitchen's [`kitchen_client::Local`] over the folder, its documents, its recordings.
//! - [`Plug`]: what a domain adds: kinds of document, calls, formats. The program registers it: the
//!   core knows of no domain.
//! - [`Asked`]: who makes a call, and what they may name: all of the folder, or one recording and what
//!   was made from it ([`Core::share_only`]).
//! - [`session`]: the work on a project as a document: recordings, views, their steps, epochs.
//! - [`Offers`]: the scripts and recipes that are operations here beside the built-in ones (`ops`).
//! - Runs: an operation or a pipeline on a recording (`run`), a session's views written
//!   (`session.write`), a recording converted (`recording.convert`), one after the other.
//! - Versions: which steps have a newer one (`session.updates`), and what it would change on a part of
//!   the recording (`session.compare_version`).
//! - [`api_lock`]: what is released of the calls and documents, for the test that holds it.
//! - [`Recordings`]: the folder's recordings as plugs read them, stored or processed.
//! - [`Views`]: what a screen shows of them, for the program itself and for whoever calls the API.
//!
//! It draws nothing. A program that draws holds the [`Core`] and its plugs, and reads what is open
//! from them with no JSON in between.

pub mod api_lock;
mod core;
mod limit;
mod offers;
mod plug;
mod recordings;
mod runs;
#[cfg(test)]
mod runs_tests;
pub mod session;
mod sources;
#[cfg(test)]
mod tests;
mod versions;
#[cfg(all(test, feature = "test-ops"))]
mod versions_tests;
pub mod views;

pub use self::core::{APP, Core};
pub use limit::Shared;
pub use offers::Offers;
pub use plug::{Asked, Plug};
pub use recordings::{Recordings, on_the_gpu};
pub use runs::{RunOn, write_chains};
pub use versions::{ComparedChannel, Comparison, Difference, Place};
pub use views::Views;

use dspk_ops::base::DspError;
use kitchen_client::RuntimeError;
use schemars::JsonSchema;
use serde_json::Value;

/// The JSON Schema of `T`.
pub fn schema_of<T: JsonSchema>() -> Value {
    serde_json::to_value(schemars::schema_for!(T)).unwrap_or(Value::Null)
}

/// `e` as the runtime API says it.
pub fn failed(e: DspError) -> RuntimeError {
    match e {
        DspError::Io(message) => RuntimeError::Io(message),
        e => RuntimeError::Invalid(e.to_string()),
    }
}
