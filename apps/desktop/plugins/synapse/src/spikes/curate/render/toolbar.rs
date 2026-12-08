//! Curate's toolbar: the sorting, the source, labels, merge / split / unmerge, undo / redo,
//! save, the selection's colours and what is computing.

use super::*;

impl CurationWorkspace {
    pub(super) fn toolbar(&self, sorting: &crate::sorting::SortingData, cx: &mut Context<Self>) -> gpui_kit::AnyElement {
        let me = cx.weak_entity();
        let muted = cx.theme().muted_foreground;
        let palette = self.store.read(cx).palette();
        let legend = h_flex().gap_3().min_w_0().overflow_hidden().children(self.selected.iter().take(8).map(|&u| {
            h_flex()
                .gap_1()
                .flex_none()
                .child(div().size(px(8.)).rounded_full().bg(color(palette.instance(u as u64))))
                .child(div().text_xs().child(format!("Unit {}", sorting.units[u].info.unit_id)))
        }));
        let status = if self.computing { "Computing…".to_string() } else { self.plots.note.clone() };
        // Curation: labels, merge, undo / redo, save
        let path = self.sorting_path(cx);
        let (can_undo, can_redo, dirty, edits) = path
            .as_ref()
            .and_then(|p| {
                state(cx).and_then(|st| {
                    st.read(cx)
                        .curations
                        .get(p)
                        .map(|c| (!c.ops.is_empty(), !c.undone.is_empty(), c.dirty(), c.ops.len()))
                })
            })
            .unwrap_or_default();
        let n = self.selected.len();
        let lead_label: Option<String> = self
            .selected
            .first()
            .and_then(|&u| sorting.units.get(u))
            .map(|u| u.info.quality_label.to_ascii_lowercase());
        let label_button = |label: &'static str, keys: &'static str| {
            let me = me.clone();
            let active = lead_label.as_deref() == Some(label);
            Button::new(SharedString::from(format!("label-{label}")))
                .map(|b| if active { b.primary().icon(IconName::Check) } else { b.ghost() })
                .label(label)
                .tooltip(format!("Label the selected units {label} ({keys})"))
                .disabled(n == 0)
                .on_click(move |_, _, cx| {
                    let _ = me.update(cx, |w, cx| w.label_selected(label, cx));
                })
        };
        let act = |id: &'static str,
                   icon: gpui_kit::assets::IconName,
                   tip: &'static str,
                   enabled: bool,
                   f: fn(&mut CurationWorkspace, &mut Context<CurationWorkspace>)| {
            let me = me.clone();
            icon_button(id, Icon::new(icon), tip).disabled(!enabled).on_click(move |_, _, cx| {
                let _ = me.update(cx, |w, cx| f(w, cx));
            })
        };
        let keys = ["Alt+G", "Alt+M", "Alt+N", "Alt+U"];
        let mut labels = h_flex().gap_1().flex_none();
        for (l, k) in LABELS.iter().zip(keys) {
            labels = labels.child(label_button(l, k));
        }
        let source_picker = self.source_picker(cx);
        let edit = h_flex()
            .gap_1()
            .flex_wrap()
            .child(labels)
            .child({
                let me = me.clone();
                Button::new("curation-merge")
                    .ghost()
                    .icon(Icon::new(gpui_kit::assets::IconName::Merge))
                    .label("Merge")
                    .tooltip("Merge the selected units into one (G)")
                    .disabled(n < 2)
                    .on_click(move |_, _, cx| {
                        let _ = me.update(cx, |w, cx| w.merge_selected(cx));
                    })
            })
            .child({
                let me = me.clone();
                let ready = self.pending_split.as_ref().is_some_and(|(_, lead, _)| self.selected.first() == Some(lead));
                Button::new("curation-split")
                    .ghost()
                    .icon(Icon::new(gpui_kit::assets::IconName::Scissors))
                    .label("Split")
                    .tooltip(if ready {
                        "Separate the lead unit's spikes inside the lasso into a new unit"
                    } else {
                        "Draw a lasso on Features or Amplitude first: Split separates the lead unit's spikes inside it"
                    })
                    .disabled(!ready)
                    .on_click(move |_, _, cx| {
                        let _ = me.update(cx, |w, cx| w.split_pending(cx));
                    })
            })
            .child({
                let me = me.clone();
                let merged = self.lead_is_merge(cx);
                Button::new("curation-unmerge")
                    .ghost()
                    .icon(Icon::new(gpui_kit::assets::IconName::Split))
                    .label("Unmerge")
                    .tooltip(if merged {
                        "Take the lead unit apart: the units merged into it come back, with their spikes and labels"
                    } else {
                        "Select a merged unit to take it apart"
                    })
                    .disabled(!merged)
                    .on_click(move |_, _, cx| {
                        let _ = me.update(cx, |w, cx| w.unmerge_lead(cx));
                    })
            })
            .child(act("curation-undo", gpui_kit::assets::IconName::Undo2, "Undo (Ctrl+Z)", can_undo, |w, cx| {
                w.undo(false, cx)
            }))
            .child(act("curation-redo", gpui_kit::assets::IconName::Redo2, "Redo (Ctrl+Shift+Z)", can_redo, |w, cx| {
                w.undo(true, cx)
            }))
            .child({
                let me = me.clone();
                Button::new("curation-save")
                    .map(|b| if dirty { b.primary() } else { b.ghost() })
                    .icon(Icon::new(gpui_kit::assets::IconName::Save))
                    .label(if dirty { format!("Save ({edits})") } else { "Saved".to_string() })
                    .tooltip("Write the curation log into the .sorting.zarr (dspk-curation.json; Ctrl+S)")
                    .disabled(!dirty)
                    .on_click(move |_, _, cx| {
                        let _ = me.update(cx, |w, cx| w.save(cx));
                    })
            });
        let toolbar = h_flex()
            .min_h(px(40.))
            .py_1()
            .px_2()
            .gap_2()
            .flex_wrap()
            .min_w_0()
            .items_center()
            .child(
                div()
                    .text_sm()
                    .font_weight(FontWeight::SEMIBOLD)
                    .flex_none()
                    .child(SharedString::from(sorting.summary())),
            )
            .child(source_picker)
            .child(edit)
            .child(legend)
            .child(div().flex_1().min_w_0())
            .child(div().text_xs().text_color(muted).truncate().child(status));
        toolbar.into_any_element()
    }
}
