//! Edits of the run's units: labels, merges, undo and redo, saving the curation, exporting to
//! Phy.

use super::*;

impl CurationWorkspace {
    /// Makes `edit` in the sorting's curation, then `made` with the ids of the units it made.
    pub(super) fn edit(
        &mut self,
        edit: CurationEdit,
        made: impl FnOnce(&mut Self, Vec<usize>, &mut Context<Self>) + 'static,
        cx: &mut Context<Self>,
    ) {
        let (Some(path), Some(st)) = (self.sorting_path(cx), state(cx)) else { return };
        let me = cx.weak_entity();
        // Later in the cycle: this workspace reads the state, which is being changed then
        let made = move |_: &mut crate::SynapseState, ids: Vec<usize>, cx: &mut Context<crate::SynapseState>| {
            cx.defer(move |cx| {
                let _ = me.update(cx, |w, cx| made(w, ids, cx));
            });
        };
        st.update(cx, |s, cx| s.curate(&path, edit, made, cx));
    }

    /// Labels the selected units.
    pub(super) fn label_selected(&mut self, label: &str, cx: &mut Context<Self>) {
        let Some(sorting) = self.sorting(cx) else { return };
        let units = ids_of(&sorting, &self.selected);
        if !units.is_empty() {
            self.edit(CurationEdit::Label { units, label: label.to_string() }, |_, _, _| {}, cx);
        }
    }

    /// Merges the selected units into a new one, which is selected.
    pub(super) fn merge_selected(&mut self, cx: &mut Context<Self>) {
        let Some(sorting) = self.sorting(cx) else { return };
        let units = ids_of(&sorting, &self.selected);
        if units.len() >= 2 {
            self.edit(CurationEdit::Merge { units }, |w, made, cx| w.select_made(made, cx), cx);
        }
    }

    pub(super) fn undo(&mut self, redo: bool, cx: &mut Context<Self>) {
        let (Some(path), Some(st)) = (self.sorting_path(cx), state(cx)) else { return };
        self.to_select = None;
        st.update(cx, |s, cx| s.undo(&path, redo, cx));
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
