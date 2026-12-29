//! The socket: the module `dspk` a script imports. `call(method, body)` answers with the curation
//! service's reply, off the UI thread.

use std::cell::RefCell;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;

use dspk_electrophysiology::curation::service::{Caller, Service};
use dspk_ops::base::{DspError, DspResult};
use gpui_shell::{HostError, HostModule, HostValue};

/// The calls whose reply is JSON and that need no recording.
const METHODS: [&str; 3] = ["units", "files", "save"];

const TYPES: &str = "\
/** Calls dspk's curation service: `units`, `files` or `save`. Body and reply are JSON text. */
export function call(method: string, body: string): Promise<string>;
/** Keeps the edits on the program's side: they outlive the panel, when its file changes. JSON text. */
export function keep(edits: string): void;
/** The edits kept, or null. */
export function kept(): string | null;
/** Whether `save` is allowed. */
export function may_write(): boolean;
";

pub fn module(sorting: PathBuf, may_write: bool) -> HostModule {
    let service = Arc::new(Service::default());
    let edits = Rc::new(RefCell::new(None::<String>));
    let kept = edits.clone();
    HostModule::new("dspk")
        .async_function("call", move |args| {
            let (method, body) = (args.string(0)?.to_string(), args.string(1)?.to_string());
            let (service, sorting) = (service.clone(), sorting.clone());
            Ok(async move { answer(&service, &sorting, may_write, &method, &body) })
        })
        .function("keep", move |args| {
            *edits.borrow_mut() = Some(args.string(0)?.to_string());
            Ok(HostValue::Null)
        })
        .function("kept", move |_| Ok(HostValue::from(kept.borrow().clone())))
        .function("may_write", move |_| Ok(HostValue::from(may_write)))
        .declarations(TYPES)
}

fn answer(
    service: &Service,
    sorting: &std::path::Path,
    may_write: bool,
    method: &str,
    body: &str,
) -> Result<HostValue, HostError> {
    if !METHODS.contains(&method) {
        return Err(HostError::new(format!("no call {method:?}: there are {}", METHODS.join(", "))));
    }
    // One sorting is open; a script names it "" and reaches no other path
    let resolve = |path: &str| -> DspResult<PathBuf> {
        if path.is_empty() {
            Ok(sorting.to_path_buf())
        } else {
            Err(DspError::InvalidConfig(format!("{path:?} is not open")))
        }
    };
    let reply = service
        .call(method, body.as_bytes(), &resolve, None, Caller { name: "script", may_write })
        .map_err(|e| HostError::new(e.to_string()))?;
    let text = String::from_utf8(reply).map_err(|e| HostError::new(e.to_string()))?;
    // `save` answers nothing
    Ok(HostValue::from(if text.is_empty() { "null".to_string() } else { text }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_script_reaches_only_the_open_sorting_and_the_listed_calls() {
        let service = Service::default();
        let dir = std::env::temp_dir();
        let error = |method, body| answer(&service, &dir, false, method, body).unwrap_err().message().to_string();
        assert!(error("read", "{}").contains("no call"));
        assert!(error("units", r#"{"path": "/etc"}"#).contains("is not open"));
        assert!(error("save", r#"{"path": "", "ops": []}"#).contains("may only read"));
    }
}
