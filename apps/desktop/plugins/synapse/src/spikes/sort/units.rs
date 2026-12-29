//! The units of the shown run: the channels' table, the channel's cards and clusters (drawn on a
//! background thread or by the page's server), the template grid and the strip's focus.

use super::*;

/// Pictures of a channel: each unit's card, and the clusters.
pub(super) type ChannelPictures = (Vec<(usize, Arc<RenderImage>)>, Option<Arc<RenderImage>>);

/// Draws a channel's cards and clusters (on a background thread).
pub(super) fn draw_channel(sorting: &SortingData, found: &ChannelUnits, palette: &Palette) -> ChannelPictures {
    let style = |(width, height)| plots::PlotStyle { palette, width, height, scale: 1.5 };
    let card = |w: &UnitWave| {
        let isi = compute_isi_histogram(&sorting.unit_times(w.unit), sorting.sample_rate, ISI_MAX_MS, ISI_BIN_MS);
        let refractory = (REFRACTORY_MS / ISI_BIN_MS) as f32;
        let colour = palette.instance(w.unit as u64);
        let frame = plots::unit_card(&w.mean, &w.sd, &isi, refractory, colour, &style(CARD_PX));
        plots::to_image(frame).map(|i| (w.unit, i))
    };
    let cards = found.waves.iter().filter(|w| w.unit < sorting.units.len()).filter_map(card).collect();
    (cards, plots::to_image(plots::scatter(&found.points, &found.labels, &style(CLUSTER_PX))))
}

impl SortingWorkspace {
    /// The channels of the sorting shown, each marked in its largest unit's colour.
    pub(super) fn refresh_table(&mut self, cx: &mut Context<Self>) {
        let Some(sorting) = self.sorting(cx) else {
            self.rows.clear();
            return;
        };
        let (data, rows) = table::channels(&sorting);
        let palette = self.store.read(cx).palette();
        let colors = rows.iter().map(|&(_, u)| Some(color(palette.instance(u as u64)).into())).collect();
        self.table.update(cx, |t, cx| {
            t.update_data(data, cx);
            t.set_row_colors(colors, cx);
        });
        self.rows = rows;
        self.select_row(cx);
    }

    /// The channel shown, selected in the table.
    pub(super) fn select_row(&mut self, cx: &mut Context<Self>) {
        let row = self.rows.iter().position(|(c, _)| Some(*c) == self.channel);
        self.table.update(cx, |t, cx| t.set_selected_rows(row, cx));
    }

    pub(super) fn set_tab(&mut self, tab: CenterTab, cx: &mut Context<Self>) {
        self.tab = tab;
        self.sync_grid(cx);
        cx.notify();
    }

    pub(super) fn sync_grid(&mut self, cx: &mut Context<Self>) {
        let sorting = self.sorting(cx);
        let palette = self.store.read(cx).palette();
        let selected = self.focused.clone();
        self.grid.update(cx, |g, cx| g.set(sorting, selected, palette, cx));
    }

    /// Templates picked in the grid (Ctrl / Shift+click adds or removes one): the lead's channel,
    /// and every picked unit's spikes on the timeline (the window jumps to the lead's next spike).
    pub(super) fn focus_unit(&mut self, unit: usize, add: bool, cx: &mut Context<Self>) {
        let Some(sorting) = self.sorting(cx) else { return };
        if add {
            match self.focused.iter().position(|&u| u == unit) {
                Some(i) => {
                    self.focused.remove(i);
                }
                None => self.focused.push(unit),
            }
        } else {
            self.focused = vec![unit];
        }
        let Some(&lead) = self.focused.first() else {
            self.sync_grid(cx);
            return;
        };
        self.channel = Some(sorting.units[lead].info.primary_channel);
        self.select_row(cx);
        self.compute(cx);
        let map = self
            .store
            .read(cx)
            .active_view()
            .and_then(|v| v.recording.channels.clone())
            .filter(|c| sorting.channels == Some(c.len()));
        let mut channels: Vec<usize> = Vec::new();
        for &u in &self.focused {
            for &c in &sorting.units[u].extent.channels {
                if let Some(v) = map.as_ref().map_or(Some(c), |m| m.get(c).copied()) {
                    if !channels.contains(&v) {
                        channels.push(v);
                    }
                }
            }
        }
        let units = self.focused.clone();
        self.strip.update(cx, |s, cx| {
            s.set_focus(units, channels, cx);
            if !add {
                s.step_spike(true, cx);
            }
        });
        self.sync_grid(cx);
    }

    pub(super) fn pick_channel(&mut self, channel: usize, cx: &mut Context<Self>) {
        self.channel = Some(channel);
        self.compute(cx);
    }

    /// The units of the channel, largest first.
    pub(super) fn channel_units(sorting: &SortingData, channel: usize) -> Vec<usize> {
        let mut units: Vec<usize> =
            sorting.alive().filter(|&u| sorting.units[u].info.primary_channel == channel).collect();
        units.sort_by_key(|&u| std::cmp::Reverse(sorting.units[u].info.num_spikes));
        units
    }

    /// The `channel` call for a sorting on the page's server; `None` when it is not served.
    pub(super) fn served_call(&self, request: &ChannelRequest, cx: &App) -> Option<Vec<u8>> {
        let view = self.store.read(cx).active_view()?;
        let st = state(cx)?.read(cx);
        let path = st.active_sorting_path(cx).filter(|p| st.served.contains(p))?;
        let call = ChannelCall {
            path: path.to_string_lossy().into_owned(),
            ops: st.curations.get(&path).map(|l| l.ops.clone()).unwrap_or_default(),
            request: request.clone(),
            processing: view
                .ops
                .iter()
                .filter(|o| o.enabled)
                .filter_map(|o| serde_json::to_string(&o.node).ok())
                .collect(),
        };
        serde_json::to_vec(&call).ok()
    }

    /// Cards and clusters of the channel's units, on a background thread.
    pub(super) fn compute(&mut self, cx: &mut Context<Self>) {
        let (Some(sorting), Some(channel)) = (self.sorting(cx), self.channel) else {
            self.cards.clear();
            self.clusters = None;
            return;
        };
        let s = self.store.read(cx);
        let Some((signal, _, _)) = view_signal(s) else { return };
        // A subset view sorted on its own output: the sorting's channel i is the view's i-th
        let map =
            s.active_view().and_then(|v| v.recording.channels.clone()).filter(|c| sorting.channels == Some(c.len()));
        let to_view = move |c: usize| map.as_ref().map_or(Some(c), |m| m.get(c).copied());
        let Some(view_channel) = to_view(channel) else { return };
        let mut units = Self::channel_units(&sorting, channel);
        units.truncate(MAX_CARDS);
        let palette = s.palette();
        let lead_channels: Vec<usize> = units
            .first()
            .map(|&u| sorting.units[u].extent.channels.iter().filter_map(|&c| to_view(c)).collect())
            .unwrap_or_else(|| vec![view_channel]);
        let strip_units = units.clone();
        // Templates picked in the grid keep the strip on them
        if self.focused.is_empty() {
            self.strip.update(cx, |st, cx| st.set_focus(strip_units, lead_channels, cx));
        }
        self.computing = true;
        let request = ChannelRequest { units, channel: view_channel, spikes_per_unit: SPIKES_PER_UNIT };
        // The signal's numbers: from the server for a sorting it serves (with this page's edits, so
        // units are numbered alike) rather than its windows sent here; else read here
        let found: Task<Result<ChannelUnits, String>> = match self.served_call(&request, cx) {
            Some(body) => cx.spawn(async move |_, _| {
                let reply = remote_page::plugin_call(service::PLUGIN, "channel", body).await;
                let reply = reply.map_err(|e| format!("{e:#}"))?;
                serde_json::from_slice(&reply).map_err(|e| e.to_string())
            }),
            None => cx.background_spawn({
                let sorting = sorting.clone();
                async move { Ok(channel_units(&sorting, &crate::sorting::windows_of(&signal, &sorting), &request)) }
            }),
        };
        let background = cx.background_executor().clone();
        let work = cx.spawn(async move |_, _| {
            let found = found.await?;
            Ok::<_, String>(background.spawn(async move { draw_channel(&sorting, &found, &palette) }).await)
        });
        self._work = Some(cx.spawn(async move |this, cx| {
            let drawn = work.await;
            let _ = this.update(cx, |w, cx| {
                match drawn {
                    Ok((cards, clusters)) => {
                        w.cards = cards;
                        w.clusters = clusters;
                    }
                    Err(e) => {
                        w.cards.clear();
                        w.clusters = None;
                        w.store.update(cx, |s, cx| s.set_status(format!("The channel's units: {e}"), cx));
                    }
                }
                w.computing = false;
                cx.notify();
            });
        }));
    }
}
