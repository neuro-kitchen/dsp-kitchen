//! The left rail: the views in groups (each toggles), and Views, Layout and the keys help pinned
//! at the bottom.

use super::*;

impl CurationWorkspace {
    pub(super) fn rail(&self, cx: &mut Context<Self>) -> gpui_kit::AnyElement {
        let me = cx.weak_entity();
        let views = {
            let (me, visible) = (me.clone(), self.visible.clone());
            Button::new("curation-views")
                .ghost()
                .icon(IconName::Eye)
                .tooltip("Show or hide curation views")
                .dropdown_menu(move |menu: PopupMenu, _, _| {
                    let mut menu = menu;
                    for k in ViewKind::ALL {
                        let me = me.clone();
                        menu = menu.item(PopupMenuItem::new(k.title()).checked(visible.contains(&k)).on_click(
                            move |_, w, cx| {
                                let _ = me.update(cx, |ws, cx| ws.toggle_view(k, w, cx));
                            },
                        ));
                    }
                    menu
                })
        };
        let layout = {
            let (me, grid) = (me.clone(), self.grid);
            Button::new("curation-layout")
                .ghost()
                .icon(gpui_kit::assets::IconName::LayoutGrid)
                .tooltip("Arrange the views in a grid")
                .dropdown_menu(move |menu: PopupMenu, _, _| {
                    let mut menu = menu;
                    for (label, g) in [
                        ("Auto grid", Grid::Auto),
                        ("1 column", Grid::Columns(1)),
                        ("2 columns", Grid::Columns(2)),
                        ("3 columns", Grid::Columns(3)),
                    ] {
                        let me = me.clone();
                        menu = menu.item(PopupMenuItem::new(label).checked(grid == g).on_click(move |_, w, cx| {
                            let _ = me.update(cx, |ws, cx| ws.set_grid(g, w, cx));
                        }));
                    }
                    menu
                })
        };
        let help_btn = {
            let me = me.clone();
            let on = self.show_keys;
            Button::new("curation-keys-help")
                .map(|b| if on { b.primary() } else { b.ghost() })
                .label("?")
                .tooltip("Per-view Curation shortcuts (? or H)")
                .on_click(move |_, _, cx| {
                    let _ = me.update(cx, |w, cx| {
                        w.show_keys = !w.show_keys;
                        cx.notify();
                    });
                })
        };
        // Affinity-style grouped & scrollable left rail with Views, Layout & ? pinned at bottom
        let make_group = |id: &'static str,
                          tip: &'static str,
                          icon_override: Option<gpui_kit::assets::IconName>,
                          kinds: &[ViewKind]| {
            let active_kind = kinds.iter().copied().find(|k| self.visible.contains(k)).unwrap_or(kinds[0]);
            let selected = kinds.iter().any(|k| self.visible.contains(k));
            let items = kinds
                .iter()
                .map(|&k| {
                    let me = me.clone();
                    dspk_app_api::ui::panel_edge::RailSubItem {
                        label: k.title().into(),
                        checked: self.visible.contains(&k),
                        on_click: std::rc::Rc::new(move |window, cx| {
                            let _ = me.update(cx, |w, cx| w.toggle_view(k, window, cx));
                        }),
                    }
                })
                .collect();
            dspk_app_api::ui::panel_edge::RailGroup {
                id: SharedString::from(id),
                icon: Icon::new(icon_override.unwrap_or_else(|| active_kind.icon())),
                tip: tip.into(),
                selected,
                items,
            }
        };
        let rail = dspk_app_api::ui::panel_edge::rail_affinity(
            vec![
                make_group("rail-units", "Units", None, &[ViewKind::Table]),
                make_group("rail-similar", "Similar units", None, &[ViewKind::Similarity]),
                make_group("rail-waveforms", "Waveforms", None, &[ViewKind::Waveforms]),
                make_group(
                    "rail-group-templates",
                    "Template & All templates",
                    None,
                    &[ViewKind::Template, ViewKind::Templates],
                ),
                make_group(
                    "rail-group-timing",
                    "Timing (Correlograms, ACG, ISI, Firing rate)",
                    Some(gpui_kit::assets::IconName::ChartColumn),
                    &[ViewKind::Correlograms, ViewKind::Acg, ViewKind::Isi, ViewKind::FiringRate],
                ),
                make_group(
                    "rail-group-features",
                    "Features & PCA",
                    None,
                    &[ViewKind::Features, ViewKind::FeatureGrid, ViewKind::TemplateFeatures],
                ),
                make_group(
                    "rail-group-amplitude",
                    "Amplitude & Quality",
                    None,
                    &[ViewKind::Amplitude, ViewKind::AmplitudeHist, ViewKind::UnitScatter],
                ),
                make_group("rail-probe", "Probe", None, &[ViewKind::Probe]),
            ],
            vec![views.into_any_element(), layout.into_any_element(), help_btn.into_any_element()],
        );
        rail.into_any_element()
    }
}
