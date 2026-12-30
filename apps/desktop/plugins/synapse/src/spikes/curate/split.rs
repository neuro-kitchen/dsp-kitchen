//! Splitting units (a lasso on the amplitudes or the features, on the page's server too),
//! picking the nearest spike, undoing a merge.

use super::*;

/// What the status bar adds to a split drawn on the features.
const BY_FEATURES: &str = " (every spike of the unit, by its features)";

impl CurationWorkspace {
    /// Splits the lead unit: its spikes inside `polygon` (time s, amplitude: the amplitude
    /// plot's data coordinates) become a new unit, which joins the selection.
    pub(super) fn split_lasso(&mut self, polygon: &[(f32, f32)], cx: &mut Context<Self>) {
        let (Some(sorting), Some(&lead)) = (self.sorting(cx), self.selected.first()) else { return };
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
        self.split_off(&sorting, lead, spikes, "", cx);
    }

    /// Splits `spikes` off the unit at `lead` of `sorting`; both are selected then. `how`: what the
    /// status bar adds.
    fn split_off(
        &mut self,
        sorting: &SortingData,
        lead: usize,
        spikes: Vec<u64>,
        how: &'static str,
        cx: &mut Context<Self>,
    ) {
        let n = spikes.len();
        if n == 0 || n == sorting.by_unit[lead].len() {
            let why = if n == 0 {
                "The lasso holds none of the unit's spikes"
            } else {
                "The lasso holds every spike of the unit: nothing to split"
            };
            self.store.update(cx, |s, cx| s.set_status(why, cx));
            return;
        }
        let unit = sorting.units[lead].info.unit_id;
        let made = move |w: &mut Self, made: Vec<usize>, cx: &mut Context<Self>| {
            let Some(&into) = made.first() else { return };
            let said = format!("Unit {unit}: {n} spikes split off as unit {into}{how}");
            w.store.update(cx, |s, cx| s.set_status(said, cx));
            w.select_made(vec![unit, into], cx);
        };
        self.edit(CurationEdit::Split { unit, spikes }, made, cx);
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
        let (Some(sorting), Some(&lead), Some(features)) =
            (self.sorting(cx), self.selected.first(), self.plots.features.clone())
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
                w.split_off(&sorting, lead, spikes, BY_FEATURES, cx);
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

    /// Splits a sorting the page's server has: the server finds the lead unit's spikes inside
    /// `polygon` (a features lasso reads every spike of the unit from its recording, as its views
    /// did), and the split is a curation edit as a local one.
    pub(super) fn split_served(
        &mut self,
        server: crate::state::OnServer,
        polygon: Vec<(f32, f32)>,
        features: Option<dspk_electrophysiology::curation::views::FeatureBasis>,
        cx: &mut Context<Self>,
    ) {
        let (Some(sorting), Some(&lead)) = (self.sorting(cx), self.selected.first()) else { return };
        if polygon.len() < 3 {
            return;
        }
        let how = if features.is_some() { BY_FEATURES } else { "" };
        self.store.update(cx, |s, cx| s.set_status("Splitting on the server: reading the unit's spikes…", cx));
        self._work = Some(cx.spawn(async move |this, cx| {
            let found = server.split(&sorting, lead, polygon, features).await;
            let _ = this.update(cx, |w, cx| match found {
                Ok(spikes) => w.split_off(&sorting, lead, spikes, how, cx),
                Err(e) => w.store.update(cx, |s, cx| s.set_status(format!("Not split: {e}"), cx)),
            });
        }));
    }

    /// Splits off the lead unit's spikes inside the lasso drawn (see [`Self::hold_lasso`]).
    pub(super) fn split_pending(&mut self, cx: &mut Context<Self>) {
        let Some((kind, lead, polygon)) = self.pending_split.take() else { return };
        let on_server = self.on_server(cx);
        if self.selected.first() != Some(&lead) {
            self.store.update(cx, |s, cx| s.set_status("The lasso was drawn for another unit: draw it again", cx));
        } else if let Some(server) = on_server {
            let features = if kind == ViewKind::Features { self.plots.features.clone() } else { None };
            if kind == ViewKind::Features && features.is_none() {
                self.store.update(cx, |s, cx| s.set_status("Not split: the features are still being computed", cx));
            } else {
                self.split_served(server, polygon, features, cx);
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
        if dspk_synapse::curation::merged_parts(st.read(cx).edits(&path), unit).is_none() {
            return;
        }
        // The units it gives back keep their rows: they are selected
        let made = move |w: &mut Self, parts: Vec<usize>, cx: &mut Context<Self>| {
            let back = parts.iter().map(usize::to_string).collect::<Vec<_>>().join(", ");
            w.store.update(cx, |s, cx| s.set_status(format!("Unit {unit} taken apart: units {back} are back"), cx));
            w.select_made(parts, cx);
        };
        self.edit(CurationEdit::Unmerge { unit }, made, cx);
    }

    /// Whether the lead unit is a merge that can be taken apart.
    pub(super) fn lead_is_merge(&self, cx: &Context<Self>) -> bool {
        let (Some(path), Some(sorting), Some(&lead)) = (self.sorting_path(cx), self.sorting(cx), self.selected.first())
        else {
            return false;
        };
        let Some(st) = state(cx) else { return false };
        let edits = st.read(cx).edits(&path);
        dspk_synapse::curation::merged_parts(edits, sorting.units[lead].info.unit_id).is_some()
    }
}
