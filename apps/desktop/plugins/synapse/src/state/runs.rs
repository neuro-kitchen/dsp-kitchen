//! The open recording's runs on disk: read again on whatever can change them.

use std::path::PathBuf;

use dspk_app_api::data::store::AppEvent;
use dspk_app_api::navigation::route::Workspace;
use dspk_session::command::Changed;
use gpui_kit::{AppContext as _, Context};

use super::{SynapseEvent, SynapseState};
use crate::spikes::runs::{RunFiles, listed};

/// What a read looks for: the recording, and the runs named outside its folders.
pub(super) type Asked = (Option<PathBuf>, Vec<PathBuf>);

impl SynapseState {
    /// The runs on disk as last read.
    pub(crate) fn run_files(&self) -> &RunFiles {
        &self.run_files
    }

    /// Reads the runs again after the store's events that can change them: another recording or
    /// view, a sorting linked, a job ended, the workspace shown.
    pub(super) fn follow_runs(&mut self, e: &AppEvent, cx: &mut Context<Self>) {
        let again = match e {
            AppEvent::RecordingChanged | AppEvent::Document(Changed::Views | Changed::Plugin(..)) => true,
            AppEvent::Document(_) => self.runs_wanted(cx) != self.runs_asked,
            AppEvent::JobChanged => self.store.read(cx).job.is_none(),
            AppEvent::WorkspaceChanged => self.store.read(cx).workspace == Workspace::Sorting,
            _ => false,
        };
        if again {
            self.refresh_runs(cx);
        }
    }

    fn runs_wanted(&self, cx: &Context<Self>) -> Asked {
        let view = self.store.read(cx).active_view();
        (view.map(|v| v.recording.path.clone()), listed(view, self.standalone_sorting.as_ref()))
    }

    /// Reads the open recording's runs from disk, off the UI thread (a read under way is dropped);
    /// says so when they changed.
    pub fn refresh_runs(&mut self, cx: &mut Context<Self>) {
        let asked = self.runs_wanted(cx);
        self.runs_asked = asked.clone();
        let read = cx.background_spawn(async move { RunFiles::read(asked.0, asked.1) });
        self._runs = Some(cx.spawn(async move |this, cx| {
            let files = read.await;
            let _ = this.update(cx, |s, cx| {
                if s.run_files == files {
                    return;
                }
                s.run_files = files;
                // Code's documents of the runs
                s.store.update(cx, |st, cx| st.plugin_changed(cx));
                cx.emit(SynapseEvent::RunsChanged);
                cx.notify();
            });
        }));
    }
}
