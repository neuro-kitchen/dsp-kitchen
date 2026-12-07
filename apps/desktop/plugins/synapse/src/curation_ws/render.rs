use super::*;

impl Render for CurationWorkspace {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let t = cx.theme();
        let (muted, bg) = (t.muted_foreground, t.background);
        let Some(sorting) = self.sorting(cx) else {
            let store_open = self.store.clone();
            let store_sort = self.store.clone();
            return div()
                .size_full()
                .child(
                    EmptyState::new(
                        dspk_app_api::navigation::route::Workspace::Curation.icon(),
                        "No sorting loaded",
                        "Open a .sorting.zarr or Phy folder directly (works with or without a recording), or run a sorter in Sorting.",
                    )
                    .child(
                        h_flex()
                            .gap_2()
                            .child(
                                Button::new("curation-open-sorting")
                                    .primary()
                                    .icon(IconName::FolderOpen)
                                    .label("Open sorting file…")
                                    .on_click(move |_, w, cx| crate::panel::open_sorting_for_curation(&store_open, w, cx)),
                            )
                            .child(
                                Button::new("curation-go-sorting")
                                    .ghost()
                                    .label("Go to Sorting")
                                    .on_click(move |_, _, cx| store_sort.update(cx, |s, cx| s.set_workspace(dspk_app_api::navigation::route::Workspace::Sorting, cx))),
                            ),
                    ),
                )
                .into_any_element();
        };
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
        // Source dropdown: lets the user see and pick which recording source Curation extracts waveforms from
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
        v_flex()
            .id("curation-workspace")
            .track_focus(&self.focus)
            .on_key_down(cx.listener(Self::on_key))
            .on_drag_move(cx.listener(
                |this, e: &gpui_kit::DragMoveEvent<dspk_app_api::ui::panel_edge::PanelResize>, _, cx| {
                    dspk_app_api::ui::panel_edge::follow_panel_drag(&this.store, e, cx);
                    this.strip.update(cx, |_, cx| cx.notify());
                },
            ))
            .on_mouse_down(
                gpui_kit::MouseButton::Left,
                cx.listener(|this, _, window, cx| window.focus(&this.focus, cx)),
            )
            // The toolbar, the rail, the views and the bottom strip are cards on the chrome
            .size_full()
            .p(px(PANE_GAP))
            .gap(px(PANE_GAP))
            .bg(dspk_app_api::ui::theme::color::chrome())
            .child(div().flex_none().rounded(px(RADIUS_LG)).overflow_hidden().bg(bg).child(toolbar))
            .child(
                h_flex().flex_1().min_h_0().gap(px(PANE_GAP)).child(rail).child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .h_full()
                        .rounded(px(RADIUS_LG))
                        .overflow_hidden()
                        .bg(bg)
                        .child(self.dock.clone()),
                ),
            )
            .child(self.strip.clone())
            .when(self.show_keys, |d| d.child(keys_help(cx)))
            .into_any_element()
    }
}
