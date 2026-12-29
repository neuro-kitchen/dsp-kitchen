//! The sorter programs as the plugin knows them: what they run (`describe`, asked once and again
//! after an install), and installing them. Sort and the Programs page read the same answer.

use std::path::PathBuf;

use dspk_electrophysiology::sorting::describe::{self, Described};
use dspk_electrophysiology::sorting::programs;
use gpui_kit::{AppContext as _, Context, Task};

use super::{SynapseEvent, SynapseState};

impl SynapseState {
    /// Asks the sorter programs what they run (in the background; a page served by a server
    /// asks the server's).
    pub fn describe_sorters(&mut self, cx: &mut Context<Self>) {
        self.sorters = None;
        cx.emit(SynapseEvent::SortersChanged);
        let work: Task<Result<Described, String>> = if dspk_app_api::platform::remote::served() {
            cx.spawn(async move |_, _| {
                let reply = dspk_app_api::platform::remote::plugin_call(
                    dspk_electrophysiology::curation::service::PLUGIN,
                    "sorters",
                    Vec::new(),
                )
                .await
                .map_err(|e| format!("{e:#}"))?;
                let v: serde_json::Value =
                    serde_json::from_slice(&reply).map_err(|e| format!("the server's sorters: {e}"))?;
                describe::parse_describe(PathBuf::from("the server's sorter programs"), &v)
            })
        } else {
            cx.background_spawn(async { describe::describe() })
        };
        cx.spawn(async move |this, cx| {
            let d = work.await;
            let _ = this.update(cx, |s, cx| {
                s.sorters = Some(d);
                cx.emit(SynapseEvent::SortersChanged);
                cx.notify();
            });
        })
        .detach();
    }

    /// Installs this version's sorter programs (in the background), then asks them again.
    pub fn install_sorters(&mut self, cx: &mut Context<Self>) {
        if self.installing {
            return;
        }
        self.installing = true;
        cx.emit(SynapseEvent::SortersChanged);
        self.store.update(cx, |s, cx| s.set_status("Installing the sorter programs…", cx));
        let work = cx.background_spawn(async { programs::install() });
        cx.spawn(async move |this, cx| {
            let installed = work.await;
            let _ = this.update(cx, |s, cx| {
                s.installing = false;
                let status = match &installed {
                    Ok(paths) => format!("Sorters installed: {} programs", paths.len()),
                    Err(e) => format!("Sorters not installed: {e}"),
                };
                s.store.update(cx, |st, cx| st.set_status(status, cx));
                s.describe_sorters(cx);
            });
        })
        .detach();
    }

    /// Checks the installed `program` against its release (SHA-256 and size, off the UI thread).
    #[cfg(not(target_family = "wasm"))]
    pub fn verify_program(&mut self, program: &'static dspk_sorter_cli::SorterProgram, cx: &mut Context<Self>) {
        let name = program.release.name;
        self.checks.insert(name, None);
        cx.notify();
        let release = program.release;
        let work = cx.background_spawn(async move { dspk_hub::programs::verify(&release, env!("CARGO_PKG_VERSION")) });
        cx.spawn(async move |this, cx| {
            let ok = work.await;
            let _ = this.update(cx, |s, cx| {
                s.checks.insert(name, Some(ok));
                cx.notify();
            });
        })
        .detach();
    }

    /// Removes this version's installed `program`, then asks the programs again.
    #[cfg(not(target_family = "wasm"))]
    pub fn remove_program(&mut self, program: &'static dspk_sorter_cli::SorterProgram, cx: &mut Context<Self>) {
        let name = program.release.name;
        let status = match dspk_hub::programs::remove(&program.release, env!("CARGO_PKG_VERSION")) {
            Ok(()) => format!("Removed {name}"),
            Err(e) => format!("{name} was not removed: {e}"),
        };
        self.checks.remove(name);
        self.store.update(cx, |s, cx| s.set_status(status, cx));
        self.describe_sorters(cx);
    }
}
