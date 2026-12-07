use super::*;

impl CurationWorkspace {
    /// Splits the lead unit: its spikes inside `polygon` (time s, amplitude: the amplitude
    /// plot's data coordinates) become a new unit, which joins the selection.
    pub(super) fn split_lasso(&mut self, polygon: &[(f32, f32)], cx: &mut Context<Self>) {
        let (Some(path), Some(sorting), Some(&lead)) = (self.sorting_path(cx), self.sorting(cx), self.selected.first())
        else {
            return;
        };
        if polygon.len() < 3 {
            return;
        }
        if sorting.amplitudes.is_empty() {
            self.store.update(cx, |s, cx| {
                s.set_status(
                    "Not split: this sorting stores no spike amplitudes. Draw the lasso on Features instead",
                    cx,
                )
            });
            return;
        }
        let spikes = dspk_synapse::curation::split::spikes_in_polygon(&sorting, lead, polygon);
        let n = spikes.len();
        if n == 0 || n == sorting.by_unit[lead].len() {
            self.store.update(cx, |s, cx| {
                s.set_status(
                    if n == 0 {
                        "The lasso holds none of the unit's spikes"
                    } else {
                        "The lasso holds every spike of the unit: nothing to split"
                    },
                    cx,
                )
            });
            return;
        }
        let (unit, into, new_index) = (sorting.units[lead].info.unit_id, next_unit_id(&sorting), sorting.units.len());
        let Some(st) = state(cx) else { return };
        st.update(cx, |s, cx| s.curate(&path, CurationOp::Split { unit, spikes, into }, cx));
        self.store.update(cx, |s, cx| s.set_status(format!("Unit {unit}: {n} spikes split off as unit {into}"), cx));
        self.selected = vec![lead, new_index];
        self.compute(cx);
    }

    /// Selects the unit of the unit scatter nearest to (`x`, `y`) in its units, within a twentieth
    /// of the shown spans (`sx`, `sy`); with `add`, adds it to the selection.
    pub(super) fn pick_nearest(&mut self, x: f32, y: f32, sx: f32, sy: f32, add: bool, cx: &mut Context<Self>) {
        let d = |&(px_, py_, _): &(f32, f32, usize)| {
            ((px_ - x) / sx.max(1e-9)).powi(2) + ((py_ - y) / sy.max(1e-9)).powi(2)
        };
        if let Some(&(_, _, unit)) =
            self.plots.scatter.iter().min_by(|a, b| d(a).total_cmp(&d(b))).filter(|p| d(p) < 0.05f32.powi(2))
        {
            self.pick_unit(unit, add, cx);
        }
    }

    /// Splits off the lead unit's spikes inside `polygon` on the features view (PC1, PC2): every
    /// spike of the unit is read and projected as the view projected its own (in the background:
    /// a few dozen reads of the signal), then the split is a curation edit as the amplitude
    /// lasso's.
    pub(super) fn split_features(&mut self, polygon: &[(f32, f32)], cx: &mut Context<Self>) {
        let (Some(path), Some(sorting), Some(&lead), Some(features)) =
            (self.sorting_path(cx), self.sorting(cx), self.selected.first(), self.plots.features.clone())
        else {
            return;
        };
        if polygon.len() < 3 {
            return;
        }
        let Some((signal, dataset, _, _)) = self.curation_signal(cx) else { return };
        let (polygon, total) = (polygon.to_vec(), dataset.total_samples as u64);
        self.store.update(cx, |s, cx| s.set_status("Splitting: reading the unit's spikes…", cx));
        let work = cx.background_spawn({
            let sorting = sorting.clone();
            async move {
                dspk_synapse::curation::split::spikes_in_feature_polygon(
                    &sorting,
                    lead,
                    features.before,
                    features.after,
                    &features.basis,
                    &polygon,
                    total,
                    |range, out| signal.read(&[features.channel], range, out),
                )
            }
        });
        self._work = Some(cx.spawn(async move |this, cx| {
            let found = work.await;
            let _ = this.update(cx, |w, cx| {
                let spikes = match found {
                    Ok(s) => s,
                    Err(e) => {
                        w.store.update(cx, |s, cx| s.set_status(format!("Not split: {e}"), cx));
                        return;
                    }
                };
                let n = spikes.len();
                if n == 0 || n == sorting.by_unit[lead].len() {
                    w.store.update(cx, |s, cx| s.set_status(if n == 0 { "The lasso holds none of the unit's spikes" } else { "The lasso holds every spike of the unit: nothing to split" }, cx));
                    return;
                }
                let (unit, into, new_index) = (sorting.units[lead].info.unit_id, next_unit_id(&sorting), sorting.units.len());
                let Some(st) = state(cx) else { return };
                st.update(cx, |s, cx| s.curate(&path, CurationOp::Split { unit, spikes, into }, cx));
                w.store.update(cx, |s, cx| s.set_status(format!("Unit {unit}: {n} spikes split off as unit {into} (every spike of the unit, by its features)"), cx));
                w.selected = vec![lead, new_index];
                w.compute(cx);
            });
        }));
    }

    /// Keeps a lasso drawn on `kind` for the lead unit, to split with **Split**.
    pub(super) fn hold_lasso(&mut self, kind: ViewKind, polygon: Vec<(f32, f32)>, cx: &mut Context<Self>) {
        let Some(&lead) = self.selected.first() else { return };
        self.pending_split = Some((kind, lead, polygon));
        self.store.update(cx, |s, cx| s.set_status("Lasso drawn: Split separates the lead unit's spikes inside it (every spike of the unit, not only those shown)", cx));
        self.notify_panels(cx);
        cx.notify();
    }

    /// Splits a sorting the page's server serves there: the server finds the lead unit's spikes
    /// inside `polygon` (a features lasso reads every spike of the unit from its recording, as its
    /// views did), and the split is a curation edit here, as a local one.
    pub(super) fn split_served(
        &mut self,
        path: std::path::PathBuf,
        polygon: &[(f32, f32)],
        features: Option<dspk_electrophysiology::curation::views::FeatureBasis>,
        cx: &mut Context<Self>,
    ) {
        let (Some(sorting), Some(&lead)) = (self.sorting(cx), self.selected.first()) else { return };
        if polygon.len() < 3 {
            return;
        }
        let ops = state(cx).and_then(|st| st.read(cx).curations.get(&path).map(|l| l.ops.clone())).unwrap_or_default();
        let processing: Vec<String> = self
            .store
            .read(cx)
            .active_view()
            .map(|v| v.ops.iter().filter(|o| o.enabled).filter_map(|o| serde_json::to_string(&o.node).ok()).collect())
            .unwrap_or_default();
        let by_features = features.is_some();
        let call = dspk_electrophysiology::curation::service::SplitCall {
            path: path.to_string_lossy().into_owned(),
            ops,
            unit: lead,
            polygon: polygon.to_vec(),
            features,
            processing,
        };
        let body = serde_json::to_vec(&call).unwrap_or_default();
        self.store.update(cx, |s, cx| s.set_status("Splitting on the server: reading the unit's spikes…", cx));
        self._work = Some(cx.spawn(async move |this, cx| {
            let reply = dspk_app_api::platform::remote::plugin_call(
                dspk_electrophysiology::curation::service::PLUGIN,
                "split",
                body,
            )
            .await;
            let _ = this.update(cx, |w, cx| {
                let spikes: Vec<u64> = match reply
                    .map_err(|e| format!("{e:#}"))
                    .and_then(|r| serde_json::from_slice(&r).map_err(|e| e.to_string()))
                {
                    Ok(s) => s,
                    Err(e) => {
                        w.store.update(cx, |s, cx| s.set_status(format!("Not split: {e}"), cx));
                        return;
                    }
                };
                let n = spikes.len();
                if n == 0 || n == sorting.by_unit[lead].len() {
                    w.store.update(cx, |s, cx| {
                        s.set_status(
                            if n == 0 {
                                "The lasso holds none of the unit's spikes"
                            } else {
                                "The lasso holds every spike of the unit: nothing to split"
                            },
                            cx,
                        )
                    });
                    return;
                }
                let (unit, into, new_index) =
                    (sorting.units[lead].info.unit_id, next_unit_id(&sorting), sorting.units.len());
                let Some(st) = state(cx) else { return };
                st.update(cx, |s, cx| s.curate(&path, CurationOp::Split { unit, spikes, into }, cx));
                let how = if by_features { " (every spike of the unit, by its features)" } else { "" };
                w.store.update(cx, |s, cx| {
                    s.set_status(format!("Unit {unit}: {n} spikes split off as unit {into}{how}"), cx)
                });
                w.selected = vec![lead, new_index];
                w.compute(cx);
            });
        }));
    }

    /// Splits off the lead unit's spikes inside the lasso drawn (see [`Self::hold_lasso`]).
    pub(super) fn split_pending(&mut self, cx: &mut Context<Self>) {
        let Some((kind, lead, polygon)) = self.pending_split.take() else { return };
        let served = self.sorting_path(cx).filter(|p| state(cx).is_some_and(|st| st.read(cx).served.contains(p)));
        if self.selected.first() != Some(&lead) {
            self.store.update(cx, |s, cx| s.set_status("The lasso was drawn for another unit: draw it again", cx));
        } else if let Some(path) = served {
            let features = if kind == ViewKind::Features { self.plots.features.clone() } else { None };
            if kind == ViewKind::Features && features.is_none() {
                self.store.update(cx, |s, cx| s.set_status("Not split: the features are still being computed", cx));
            } else {
                self.split_served(path, &polygon, features, cx);
            }
        } else if kind == ViewKind::Features {
            self.split_features(&polygon, cx);
        } else {
            self.split_lasso(&polygon, cx);
        }
        self.notify_panels(cx);
        cx.notify();
    }

    /// Takes the lead unit apart when it is a merge: the units merged into it come back, selected.
    pub(super) fn unmerge_lead(&mut self, cx: &mut Context<Self>) {
        let (Some(path), Some(sorting), Some(&lead)) = (self.sorting_path(cx), self.sorting(cx), self.selected.first())
        else {
            return;
        };
        let unit = sorting.units[lead].info.unit_id;
        let Some(st) = state(cx) else { return };
        let ops = st.read(cx).curations.get(&path).map(|l| l.ops.clone()).unwrap_or_default();
        let Some(parts) = dspk_synapse::curation::merged_parts(&ops, unit) else { return };
        st.update(cx, |s, cx| s.curate(&path, CurationOp::Unmerge { unit }, cx));
        // The units it gives back keep their rows: select them
        self.selected =
            parts.iter().filter_map(|id| sorting.units.iter().position(|u| u.info.unit_id == *id)).collect();
        self.store.update(cx, |s, cx| {
            s.set_status(
                format!(
                    "Unit {unit} taken apart: units {} are back",
                    parts.iter().map(usize::to_string).collect::<Vec<_>>().join(", ")
                ),
                cx,
            )
        });
        self.compute(cx);
    }

    /// Whether the lead unit is a merge that can be taken apart.
    pub(super) fn lead_is_merge(&self, cx: &Context<Self>) -> bool {
        let (Some(path), Some(sorting), Some(&lead)) = (self.sorting_path(cx), self.sorting(cx), self.selected.first())
        else {
            return false;
        };
        let ops = state(cx).and_then(|st| st.read(cx).curations.get(&path).map(|l| l.ops.clone())).unwrap_or_default();
        dspk_synapse::curation::merged_parts(&ops, sorting.units[lead].info.unit_id).is_some()
    }

    /// Labels the selected units.
    pub(super) fn label_selected(&mut self, label: &str, cx: &mut Context<Self>) {
        let (Some(path), Some(sorting)) = (self.sorting_path(cx), self.sorting(cx)) else { return };
        let units: Vec<usize> = self.selected.iter().map(|&u| sorting.units[u].info.unit_id).collect();
        if units.is_empty() {
            return;
        }
        let Some(st) = state(cx) else { return };
        st.update(cx, |s, cx| s.curate(&path, CurationOp::Label { units, label: label.to_string() }, cx));
    }

    /// Merges the selected units into a new one, which is selected.
    pub(super) fn merge_selected(&mut self, cx: &mut Context<Self>) {
        let (Some(path), Some(sorting)) = (self.sorting_path(cx), self.sorting(cx)) else { return };
        if self.selected.len() < 2 {
            return;
        }
        let units: Vec<usize> = self.selected.iter().map(|&u| sorting.units[u].info.unit_id).collect();
        let into = next_unit_id(&sorting);
        let new_index = sorting.units.len();
        let Some(st) = state(cx) else { return };
        st.update(cx, |s, cx| s.curate(&path, CurationOp::Merge { units, into }, cx));
        self.selected = vec![new_index];
        self.compute(cx);
    }

    pub(super) fn undo(&mut self, redo: bool, cx: &mut Context<Self>) {
        let (Some(path), Some(st)) = (self.sorting_path(cx), state(cx)) else { return };
        st.update(cx, |s, cx| if redo { s.redo(&path, cx) } else { s.undo(&path, cx) });
    }

    pub(super) fn save(&mut self, cx: &mut Context<Self>) {
        let (Some(path), Some(st)) = (self.sorting_path(cx), state(cx)) else { return };
        st.update(cx, |s, cx| s.save_curation(&path, cx));
    }

    /// Writes the curated sorting as phy reads it: into the Phy folder it was imported from, else
    /// into a folder the user picks (a Phy folder of the same sorting, or a new
    /// `<sorting>.phy` inside the folder picked).
    pub(super) fn export_phy(&mut self, cx: &mut Context<Self>) {
        let (Some(path), Some(st)) = (self.sorting_path(cx), state(cx)) else { return };
        let Some(curated) = st.read(cx).sorting(&path) else { return };
        let store = self.store.clone();
        let origin = dspk_synapse::curation::phy::phy_origin(&path);
        let picked = origin.is_none().then(|| {
            cx.prompt_for_paths(gpui_kit::PathPromptOptions {
                files: false,
                directories: true,
                multiple: false,
                prompt: Some("Export to Phy folder".into()),
            })
        });
        cx.spawn(async move |_, cx| {
            let picked = match picked {
                Some(rx) => match rx.await {
                    Ok(Ok(Some(paths))) => paths.into_iter().next(),
                    _ => return,
                },
                None => None,
            };
            let Some(dir) = dspk_synapse::curation::phy::export_target(&path, picked.as_deref()) else { return };
            let (store_path, target) = (path.clone(), dir.clone());
            let result = cx
                .background_executor()
                .spawn(async move { dspk_synapse::curation::phy::export_phy(&store_path, &curated, &target) })
                .await;
            let status = match result {
                Ok(n) => format!("Exported to Phy: {} ({n} clusters)", dspk_session::paths::short_path(&dir)),
                Err(e) => format!("Not exported to Phy: {e:#}"),
            };
            let _ = store.update(cx, |s, cx| s.set_status(status, cx));
        })
        .detach();
    }

    pub(super) fn on_key(&mut self, e: &KeyDownEvent, _: &mut Window, cx: &mut Context<Self>) {
        let k = &e.keystroke;
        if k.key == "escape" && self.show_keys {
            self.show_keys = false;
            cx.notify();
            cx.stop_propagation();
            return;
        }
        let Some(command) =
            curation_command(k.modifiers.control || k.modifiers.platform, k.modifiers.alt, k.modifiers.shift, &k.key)
        else {
            return;
        };
        match command {
            "label_good" => self.label_selected("good", cx),
            "label_mua" => self.label_selected("mua", cx),
            "label_noise" => self.label_selected("noise", cx),
            "label_unsorted" => self.label_selected("unsorted", cx),
            "next_unit" => self.step_unit(1, cx),
            "previous_unit" => self.step_unit(-1, cx),
            "next_similar" => self.step_similar(1, cx),
            "previous_similar" => self.step_similar(-1, cx),
            "show_keys" => {
                self.show_keys = !self.show_keys;
                cx.notify();
            }
            "merge" => self.merge_selected(cx),
            "undo" => self.undo(false, cx),
            "redo" => self.undo(true, cx),
            "save" => self.save(cx),
            _ => return,
        }
        cx.stop_propagation();
    }

    /// Shows or hides `kind`, then arranges the views again.
    pub(super) fn toggle_view(&mut self, kind: ViewKind, window: &mut Window, cx: &mut Context<Self>) {
        match self.visible.iter().position(|&k| k == kind) {
            Some(i) => {
                self.visible.remove(i);
            }
            None => {
                self.visible.push(kind);
                self.visible.sort_by_key(|k| ViewKind::ALL.iter().position(|a| a == k));
            }
        }
        self.apply_layout(window, cx);
        self.compute(cx);
    }

    /// A view's tab was closed.
    pub(super) fn closed(&mut self, kind: ViewKind, cx: &mut Context<Self>) {
        self.visible.retain(|&k| k != kind);
        cx.notify();
    }

    pub(super) fn panel(&mut self, kind: ViewKind, cx: &mut Context<Self>) -> Entity<CurationPanel> {
        let ws = cx.weak_entity();
        let relayout = self.relayout.clone();
        self.panels
            .entry(kind)
            .or_insert_with(|| {
                cx.new(|cx| CurationPanel {
                    ws,
                    relayout,
                    kind,
                    focus: cx.focus_handle(),
                    lasso: Vec::new(),
                    drawing: false,
                    plot: Default::default(),
                    view: None,
                    image: None,
                    drawn: None,
                    pan: None,
                    _draw: None,
                })
            })
            .clone()
    }

    /// The visible views: the table on the left, Similar units in a column of its own beside it
    /// (a plot added or closed does not move it), the plots in rows of `columns`.
    pub(super) fn apply_layout(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let plot_kinds: Vec<ViewKind> =
            self.visible.iter().copied().filter(|k| !matches!(k, ViewKind::Table | ViewKind::Similarity)).collect();
        let cols = match self.grid {
            Grid::Auto => (plot_kinds.len() as f32).sqrt().ceil().max(1.0) as usize,
            Grid::Columns(n) => n.max(1),
        };
        let mut grid = DockLayout::v_split();
        let mut any = false;
        for chunk in plot_kinds.chunks(cols) {
            let mut row = DockLayout::h_split();
            for &k in chunk {
                let p = self.panel(k, cx);
                row = row.child(DockLayout::tabs().panel_view(panel_handle(p), cx), None);
            }
            grid = grid.child(row, None);
            any = true;
        }
        // Fixed columns on the left: the table, then Similar units; the grid takes the rest
        let mut columns: Vec<(ViewKind, f32)> = Vec::new();
        if self.visible.contains(&ViewKind::Table) {
            columns.push((ViewKind::Table, TABLE_W));
        }
        if self.visible.contains(&ViewKind::Similarity) {
            columns.push((ViewKind::Similarity, SIMILAR_W));
        }
        let root = if columns.is_empty() {
            grid
        } else {
            let mut root = DockLayout::h_split();
            for (kind, width) in columns {
                let p = self.panel(kind, cx);
                root = root.child(DockLayout::tabs().panel_view(panel_handle(p), cx), Some(px(width)));
            }
            if any {
                root = root.child(grid, None);
            }
            root
        };
        // Rebuilding takes the panels out of the dock (they report it while this workspace is
        // being updated): flagged so they do not take it for the user closing them
        self.relayout.set(true);
        self.dock.update(cx, |d, cx| d.set_center(root, window, cx));
        self.relayout.set(false);
        cx.notify();
    }

    pub(super) fn set_grid(&mut self, grid: Grid, window: &mut Window, cx: &mut Context<Self>) {
        self.grid = grid;
        self.apply_layout(window, cx);
    }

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
        self.select_rows(cx);
        let sorting = self.sorting(cx);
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
        // sorting on the page's server, computed there on its recording (with this page's edits,
        // so units are numbered alike) rather than its windows sent here
        let reads_signal =
            dspk_electrophysiology::curation::views::SIGNAL_VIEWS.iter().any(|k| request.wanted.contains(k));
        let served = self.sorting_path(cx).filter(|p| state(cx).is_some_and(|st| st.read(cx).served.contains(p)));
        let slow: Task<Views> = match (served, rec_signal) {
            (Some(path), _) => {
                let ops = state(cx)
                    .and_then(|st| st.read(cx).curations.get(&path).map(|l| l.ops.clone()))
                    .unwrap_or_default();
                let processing: Vec<String> = if self.use_raw_signal {
                    Vec::new()
                } else {
                    self.store
                        .read(cx)
                        .active_view()
                        .map(|v| {
                            v.ops
                                .iter()
                                .filter(|o| o.enabled)
                                .filter_map(|o| serde_json::to_string(&o.node).ok())
                                .collect()
                        })
                        .unwrap_or_default()
                };
                let call = dspk_electrophysiology::curation::service::ViewsCall {
                    path: path.to_string_lossy().into_owned(),
                    ops,
                    request,
                    processing,
                };
                let body = serde_json::to_vec(&call).unwrap_or_default();
                cx.spawn(async move |_, _| {
                    if !reads_signal || stale() {
                        return Views::default();
                    }
                    match dspk_app_api::platform::remote::plugin_call(
                        dspk_electrophysiology::curation::service::PLUGIN,
                        "views",
                        body,
                    )
                    .await
                    {
                        Ok(reply) => serde_json::from_slice(&reply).unwrap_or_default(),
                        Err(e) => {
                            tracing::warn!("curation views on the server: {e:#}");
                            Views::default()
                        }
                    }
                })
            }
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
