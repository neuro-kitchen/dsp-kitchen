//! What Curate reads: the run's sorting (curated), and the signal its waveforms come from.

use super::*;

impl CurationWorkspace {
    /// In front (its strip draws) or behind Sort.
    pub fn set_in_front(&mut self, front: bool, cx: &mut Context<Self>) {
        self.strip.update(cx, |s, cx| s.set_active(front, cx));
    }

    pub(super) fn sorting(&self, cx: &App) -> Option<Arc<SortingData>> {
        state(cx)?.read(cx).active_sorting(cx)
    }

    /// Why the active sorting does not fit the open recording ([`SortingData::mismatch`]), if it
    /// does not: views that read the recording at its spikes say this instead of drawing.
    pub(super) fn mismatch(&self, cx: &App) -> Option<String> {
        let sorting = self.sorting(cx)?;
        let sources = self.store.read(cx).sources()?.clone();
        let e = sources.default_entry();
        sorting.mismatch(e.channels, e.sample_rate.rate_hz())
    }

    pub(super) fn sorting_path(&self, cx: &App) -> Option<std::path::PathBuf> {
        state(cx)?.read(cx).active_sorting_path(cx)
    }

    /// How the signal is read on the page's server; `None`: here.
    pub(super) fn on_server(&self, cx: &App) -> Option<crate::state::OnServer> {
        let path = self.sorting_path(cx)?;
        let view = self.store.read(cx).active_view();
        state(cx)?.read(cx).on_server_reads(&path, view, self.source_override.clone(), self.use_raw_signal)
    }

    pub(super) fn set_source(&mut self, source: Option<String>, use_raw: bool, cx: &mut Context<Self>) {
        self.source_override = source.clone();
        self.use_raw_signal = use_raw;
        if let Some(src) = source {
            self.strip.update(cx, |s, cx| s.set_source(&src, cx));
        }
        self.compute(cx);
    }

    /// Resolves the signal, dataset, and source id Curation uses (respecting `source_override` and `use_raw_signal`).
    pub(super) fn curation_signal(
        &self,
        cx: &App,
    ) -> Option<(Arc<dyn dspk::view::SignalBackend>, Arc<dspk_app_api::data::recording::Dataset>, String, bool)> {
        let store = self.store.read(cx);
        let sources = store.sources()?;
        let source = self
            .source_override
            .clone()
            .filter(|id| sources.entries().iter().any(|e| &e.id == id))
            .or_else(|| store.active_view().map(|v| store.view_source(v)))
            .unwrap_or_else(|| sources.default_entry().id.clone());
        let dataset = sources.get(&source);
        let processed_sig = (!self.use_raw_signal).then(|| store.signal_for(&source)).flatten();
        let is_processed = processed_sig.is_some();
        let signal = processed_sig.unwrap_or_else(|| dataset.signal().clone());
        Some((signal, dataset, source, is_processed))
    }
}
