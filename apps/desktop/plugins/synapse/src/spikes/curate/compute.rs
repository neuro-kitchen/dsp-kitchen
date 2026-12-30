//! Every plot of the selected units, computed off the UI thread (a newer selection replaces the
//! work), and the strip that follows them.

use super::*;

impl CurationWorkspace {
    /// A subset view sorted on its own output: the sorting's channel i is the view's i-th.
    pub(super) fn channel_map(
        &self,
        sorting: &SortingData,
        cx: &App,
    ) -> impl Fn(usize) -> Option<usize> + Send + 'static {
        let map = self
            .store
            .read(cx)
            .active_view()
            .and_then(|v| v.recording.channels.clone())
            .filter(|c| sorting.channels == Some(c.len()));
        move |c: usize| map.as_ref().map_or(Some(c), |m| m.get(c).copied())
    }

    /// Every plot of the selected units, on a background thread (a newer selection replaces it).
    pub(super) fn compute(&mut self, cx: &mut Context<Self>) {
        // A pick on a view drawn before the last edit may name a unit that is gone
        if let Some(sorting) = self.sorting(cx) {
            self.selected.retain(|&u| u < sorting.units.len());
        }
        self.select_rows(cx);
        let sorting = self.sorting(cx);
        // By id, for the selection to stay on its units whatever is edited, and by whom
        self.selected_ids = sorting.as_deref().map(|s| ids_of(s, &self.selected)).unwrap_or_default();
        #[cfg(not(target_family = "wasm"))]
        self.share_selection(cx);
        let (palette, selected) = (self.store.read(cx).palette(), self.selected.clone());
        self.templates.update(cx, |g, cx| g.set(sorting.clone(), selected, palette, cx));
        let Some(sorting) = sorting else { return };
        let Some(&lead) = self.selected.first() else {
            self.plots = Plots::default();
            self.notify_panels(cx);
            return;
        };
        // The last plots stay until the new ones replace them (no blank "Computing…" panels)
        let rec_signal = self.curation_signal(cx);
        let to_view = self.channel_map(&sorting, cx);
        let channel =
            to_view(sorting.units[lead].info.primary_channel).unwrap_or(sorting.units[lead].info.primary_channel);
        let units = self.selected.clone();
        let duration = match &rec_signal {
            Some((_, dataset, _, _)) => (dataset.total_samples as f64 / dataset.sample_rate) as f32,
            None => {
                let max_t =
                    (0..sorting.units.len()).filter_map(|u| sorting.unit_times(u).last().copied()).max().unwrap_or(0);
                ((max_t as f64 / sorting.sample_rate.max(1.0)) as f32).max(1.0)
            }
        };
        // The strip follows the selection: the lead unit's channels
        let strip_channels: Vec<usize> =
            sorting.units[lead].extent.channels.iter().filter_map(|&c| to_view(c)).collect();
        let strip_units = units.clone();
        self.strip.update(cx, |s, cx| s.set_focus(strip_units, strip_channels, cx));
        let set = self.settings;
        let note = match &rec_signal {
            Some((_, _, _, processed)) => format!(
                "Ch {channel} · ≤{} spikes · {}",
                set.spikes,
                if *processed { "processed" } else { "as stored" }
            ),
            None => format!("Ch {channel} · spike-only (no recording attached)"),
        };
        let wanted: Vec<ViewKind> = self.visible.clone();
        // A newer selection makes this work stale: it stops at its next step
        let generation = self.generation.fetch_add(1, Ordering::SeqCst) + 1;
        let current = self.generation.clone();
        let stale = move || current.load(Ordering::SeqCst) != generation;
        self.computing = true;
        self.notify_panels(cx);
        // What to compute: the same request whichever computes it (here, or a page's server)
        let request = ViewsRequest {
            units: units.clone(),
            wanted,
            settings: set,
            duration_s: duration,
            channel,
            grid_channels: sorting.units[lead]
                .extent
                .channels
                .iter()
                .filter_map(|&c| to_view(c))
                .take(FEATURE_GRID_CHANNELS)
                .collect(),
        };
        // Fast: everything from the spike times alone (shown at once — works even without a recording!)
        let fast = cx.background_spawn({
            let (sorting, request, stale) = (sorting.clone(), request.clone(), stale.clone());
            async move { dspk_electrophysiology::curation::views::from_spikes(&sorting, &request, stale) }
        });
        // Slow: waveforms and features from the signal's windows (read once per signal); for a
        // sorting on the page's server, computed there on its recording rather than its windows
        // sent here
        let reads_signal =
            dspk_electrophysiology::curation::views::SIGNAL_VIEWS.iter().any(|k| request.wanted.contains(k));
        let on_server = self.on_server(cx);
        let slow: Task<Views> = match (on_server, rec_signal) {
            (Some(server), _) => cx.spawn(async move |_, _| {
                if !reads_signal || stale() {
                    return Views::default();
                }
                server.views(&sorting, request).await.unwrap_or_else(|e| {
                    tracing::warn!("curation views on the server: {e}");
                    Views::default()
                })
            }),
            (None, Some((signal, _, _, _))) => cx.background_spawn(async move {
                if stale() || !reads_signal {
                    return Views::default();
                }
                let windows = crate::sorting::windows_of(&signal, &sorting);
                dspk_electrophysiology::curation::views::from_signal(&sorting, &windows, &request, stale)
            }),
            (None, None) => cx.spawn(async move |_, _| Views::default()),
        };
        self.plots.note = note;
        self._work = Some(cx.spawn(async move |this, cx| {
            let views = fast.await;
            let _ = this.update(cx, |w, cx| {
                if w.generation.load(Ordering::SeqCst) == generation {
                    w.plots.charts.extend(views.charts.into_iter().map(|(k, g)| (k, Arc::new(g))));
                    if !views.scatter.is_empty() {
                        w.plots.scatter = views.scatter;
                    }
                    w.notify_panels(cx);
                }
            });
            let views = slow.await;
            let _ = this.update(cx, |w, cx| {
                if w.generation.load(Ordering::SeqCst) == generation {
                    if views.features.is_some() {
                        w.plots.features = views.features;
                    }
                    w.plots.charts.extend(views.charts.into_iter().map(|(k, g)| (k, Arc::new(g))));
                    w.computing = false;
                    w.notify_panels(cx);
                }
            });
        }));
    }

    /// Changes a plot setting and computes the plots again.
    pub fn set_settings(&mut self, f: impl FnOnce(&mut PlotSettings), cx: &mut Context<Self>) {
        f(&mut self.settings);
        self.compute(cx);
    }

    pub(super) fn notify_panels(&self, cx: &mut Context<Self>) {
        for p in self.panels.values() {
            p.update(cx, |_, cx| cx.notify());
        }
        cx.notify();
    }
}
