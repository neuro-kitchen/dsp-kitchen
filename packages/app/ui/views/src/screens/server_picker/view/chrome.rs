//! Around the folder: servers and favorites at the side, the toolbar, the footer.

use super::*;

impl ServerPicker {
    pub(super) fn sidebar(&self, cx: &mut Context<Self>) -> AnyElement {
        let head = |t: &'static str| {
            div().px_2().pt_2().text_xs().font_weight(FontWeight::SEMIBOLD).text_color(color::text_muted()).child(t)
        };
        let item = |id: String, icon: IconName, label: String, on: bool| {
            h_flex()
                .id(SharedString::from(id))
                .h(px(ROW_H))
                .px_2()
                .gap_2()
                .items_center()
                .flex_none()
                .rounded(px(theme::RADIUS))
                .cursor_pointer()
                .text_sm()
                .when(on, |d| d.bg(color::selection()))
                .when(!on, |d| d.hover(|d| d.bg(color::hover())))
                .child(Icon::new(icon).small().text_color(color::text_muted()))
                .child(div().flex_1().min_w_0().truncate().child(label))
        };
        let alone = crate::platform::remote::runs_alone();
        let servers = self.store.read(cx).session.servers.clone();
        let mut col = v_flex()
            .id("picker-side")
            .size_full()
            .p_2()
            .gap(px(2.))
            .overflow_y_scroll()
            .bg(color::chrome())
            .rounded_tl(px(theme::RADIUS_LG))
            .border_r_1()
            .border_color(color::border())
            .child(head(if alone { "Your folder" } else { "Servers" }));
        for (i, s) in servers.iter().enumerate() {
            let on = self.server == Some(i) && self.model.dir.is_empty();
            col =
                col.child(item(format!("picker-server-{i}"), IconName::Server, s.name.clone(), on).on_click(
                    cx.listener(move |p, _, window, cx| {
                        if p.server == Some(i) { p.change(window, cx, |m| m.go("")) } else { p.set_server(i, cx) }
                    }),
                ));
        }
        let favorites = self.favorites(cx);
        if !favorites.is_empty() {
            col = col.child(head("Favorites"));
        }
        for dir in favorites {
            let name = dir.rsplit('/').next().unwrap_or_default().to_string();
            let on = dir == self.model.dir;
            col = col.child(
                item(format!("picker-favorite-{dir}"), IconName::Folder, name, on)
                    .on_click(cx.listener(move |p, _, window, cx| p.change(window, cx, |m| m.go(&dir)))),
            );
        }
        let recent = self.recent(cx);
        if !recent.is_empty() {
            col = col.child(head("Recent"));
        }
        for path in recent {
            let name = path.rsplit('/').next().unwrap_or_default().to_string();
            col = col.child(
                item(format!("picker-recent-{path}"), IconName::AudioWaveform, name, false)
                    .on_click(cx.listener(move |p, _, _, cx| p.open_recording(path.clone(), cx))),
            );
        }
        col.into_any_element()
    }

    pub(super) fn toolbar(&self, cx: &mut Context<Self>) -> AnyElement {
        let layout = |id: &'static str, icon: IconName, tip: &'static str, which: Layout| {
            Button::new(id)
                .ghost()
                .small()
                .icon(icon)
                .tooltip(tip)
                .selected(self.model.layout == which)
                .on_click(cx.listener(move |p, _, window, cx| p.change(window, cx, |m| m.layout = which)))
        };
        let root = self.profile(cx).map_or_else(|| "Server".to_string(), |p| p.name);
        let name = |dir: &str| dir.rsplit('/').next().filter(|n| !n.is_empty()).map_or(root.clone(), str::to_string);
        let here = name(&self.model.dir);
        let folders: Vec<(String, String)> = chain(&self.model.dir).into_iter().rev().map(|d| (name(&d), d)).collect();
        let me = cx.entity().downgrade();
        let path = Button::new("picker-path").small().label(here).dropdown_menu(move |mut menu: PopupMenu, _, _| {
            for (label, dir) in folders.iter().cloned() {
                let me = me.clone();
                menu = menu.item(PopupMenuItem::new(label).on_click(move |_, window, cx| {
                    let _ = me.update(cx, |p, cx| p.change(window, cx, |m| m.go(&dir)));
                }));
            }
            menu
        });
        let starred = self.favorites(cx).contains(&self.model.dir);
        h_flex()
            .flex_none()
            .h(px(46.))
            .px_3()
            .gap_2()
            .items_center()
            .bg(color::panel())
            .rounded_tr(px(theme::RADIUS_LG))
            .border_b_1()
            .border_color(color::border())
            .child(
                Button::new("picker-back")
                    .ghost()
                    .small()
                    .icon(IconName::ChevronLeft)
                    .tooltip("Back")
                    .disabled(!self.model.can_back())
                    .on_click(cx.listener(|p, _, window, cx| p.change(window, cx, |m| m.back()))),
            )
            .child(
                Button::new("picker-forward")
                    .ghost()
                    .small()
                    .icon(IconName::ChevronRight)
                    .tooltip("Forward")
                    .disabled(!self.model.can_forward())
                    .on_click(cx.listener(|p, _, window, cx| p.change(window, cx, |m| m.forward()))),
            )
            .child(layout("picker-as-icons", IconName::LayoutGrid, "Icons", Layout::Icons))
            .child(layout("picker-as-list", IconName::Menu, "List", Layout::List))
            .child(layout("picker-as-columns", IconName::Columns2, "Columns", Layout::Columns))
            .child(path)
            .child(
                Button::new("picker-favorite")
                    .ghost()
                    .small()
                    .label(if starred { "★" } else { "☆" })
                    .tooltip(if starred { "Remove from favorites" } else { "Add this folder to favorites" })
                    .disabled(self.model.dir.is_empty())
                    .on_click(cx.listener(|p, _, _, cx| p.toggle_favorite(cx))),
            )
            .child(div().flex_1())
            .child(div().w(px(190.)).min_w_0().child(Input::new(&self.search).small()))
            .into_any_element()
    }

    pub(super) fn footer(&self, cx: &mut Context<Self>) -> AnyElement {
        let entry = self.model.entry();
        let usable = entry.as_ref().is_some_and(|e| self.model.usable(e));
        let file = usable && entry.as_ref().is_some_and(|e| e.kind != Kind::Folder);
        let sorting = entry.as_ref().is_some_and(|e| e.kind == Kind::Sorting);
        let status = match (&self.message, &entry) {
            (Some((_, m)), _) => m.clone(),
            (None, Some(e)) if e.size > 0 => format!("{}, {}", e.name, size_text(e.size)),
            (None, Some(e)) => e.name.clone(),
            (None, None) => match self.model.list(&self.model.dir) {
                Some(Ok(l)) if l.len() == 1 => "1 item".into(),
                Some(Ok(l)) => format!("{} items", l.len()),
                _ => String::new(),
            },
        };
        let bad = matches!(self.message, Some((false, _)));
        let (me, now) = (cx.entity().downgrade(), self.model.show);
        let show =
            Button::new("picker-show").small().label(now.title()).dropdown_menu(move |mut menu: PopupMenu, _, _| {
                for s in Show::ALL {
                    let me = me.clone();
                    menu = menu.item(PopupMenuItem::new(s.title()).checked(s == now).on_click(move |_, window, cx| {
                        let _ = me.update(cx, |p, cx| {
                            p.change(window, cx, |m| {
                                m.show = s;
                                m.selected = None;
                            })
                        });
                    }));
                }
                menu
            });
        h_flex()
            .flex_none()
            .h(px(50.))
            .px_3()
            .gap_2()
            .items_center()
            .bg(color::panel())
            .rounded_b(px(theme::RADIUS_LG))
            .border_t_1()
            .border_color(color::border())
            .child(show)
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .truncate()
                    .text_xs()
                    .text_color(if bad { color::danger() } else { color::text_muted() })
                    .child(status),
            )
            // A page has nowhere to copy to
            .when(cfg!(not(target_family = "wasm")), |d| {
                d.child(
                    Button::new("picker-copy")
                        .small()
                        .label("Save a copy")
                        .tooltip("Copies it into the results folder (Settings)")
                        .disabled(!file)
                        .on_click(cx.listener(|p, _, _, cx| p.save_copy(cx))),
                )
            })
            .child(
                Button::new("picker-cancel")
                    .small()
                    .label("Cancel")
                    .on_click(cx.listener(|_, _, _, cx| cx.emit(PickerEvent::Close))),
            )
            .child(
                Button::new("picker-open")
                    .primary()
                    .small()
                    .label(if sorting { "Open in Curation" } else { "Open" })
                    .disabled(!usable)
                    .on_click(cx.listener(|p, _, window, cx| p.open(window, cx))),
            )
            .into_any_element()
    }
}
