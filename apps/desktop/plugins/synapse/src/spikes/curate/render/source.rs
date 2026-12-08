//! The source picker: which recording source (and whether raw) the waveforms and features are
//! extracted from.

use super::*;

impl CurationWorkspace {
    pub(super) fn source_picker(&self, cx: &mut Context<Self>) -> gpui_kit::AnyElement {
        let me = cx.weak_entity();
        let source_picker = {
            let sources: Vec<(String, String)> = self
                .store
                .read(cx)
                .sources()
                .map(|s| s.entries().iter().map(|e| (e.id.clone(), e.name.clone())).collect())
                .unwrap_or_default();
            let active_src = self
                .source_override
                .clone()
                .or_else(|| self.store.read(cx).active_view().map(|v| self.store.read(cx).view_source(v)))
                .or_else(|| sources.first().map(|(id, _)| id.clone()));
            let src_label = match (&active_src, sources.is_empty()) {
                (_, true) => "No recording".to_string(),
                (Some(id), false) => {
                    let name =
                        sources.iter().find(|(i, _)| i == id).map(|(_, n)| n.clone()).unwrap_or_else(|| id.clone());
                    if self.use_raw_signal { format!("{name} (raw)") } else { name }
                }
                (None, false) => "Source".to_string(),
            };
            let me = me.clone();
            let cur_raw = self.use_raw_signal;
            Button::new("curation-source")
                .ghost()
                .child(
                    h_flex()
                        .gap_1()
                        .items_center()
                        .child(Icon::new(gpui_kit::assets::IconName::AudioWaveform).xsmall())
                        .child(src_label)
                        .child(Icon::new(IconName::ChevronDown).xsmall()),
                )
                .tooltip("Recording source used for waveform & feature extraction")
                .disabled(sources.is_empty())
                .dropdown_menu(move |menu: PopupMenu, _, _| {
                    let mut menu = menu;
                    for (id, name) in &sources {
                        let me = me.clone();
                        let id_c = id.clone();
                        let checked = active_src.as_deref() == Some(id.as_str());
                        menu =
                            menu.item(PopupMenuItem::new(name.clone()).checked(checked).on_click(move |_, _, cx| {
                                let id_c = id_c.clone();
                                let _ = me.update(cx, |ws, cx| ws.set_source(Some(id_c), cur_raw, cx));
                            }));
                    }
                    let me_raw = me.clone();
                    let active_c = active_src.clone();
                    menu = menu.separator().item(
                        PopupMenuItem::new("Use raw signal (ignore Explore ops)").checked(cur_raw).on_click(
                            move |_, _, cx| {
                                let active_c = active_c.clone();
                                let _ = me_raw.update(cx, |ws, cx| ws.set_source(active_c, !cur_raw, cx));
                            },
                        ),
                    );
                    menu
                })
        };
        source_picker.into_any_element()
    }
}
