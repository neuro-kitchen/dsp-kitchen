//! Edits of the run's units: labels, merges, undo and redo, saving the curation, exporting to
//! Phy.

use super::*;

impl CurationWorkspace {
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
}
