//! The folder shown: as icons, a list or columns.

use super::*;

impl ServerPicker {
    fn icon(kind: Kind) -> (IconName, gpui_kit::Hsla) {
        match kind {
            Kind::Folder => (IconName::Folder, kitchen_ui::theme::data(4)),
            Kind::Recording => (IconName::AudioWaveform, color::accent_mark()),
            Kind::Sorting => (IconName::Microscope, kitchen_ui::theme::data(1)),
            Kind::Other => (IconName::File, color::text_muted()),
        }
    }

    /// An entry's element with what clicks on it do: one selects, two open.
    fn clickable(
        &self,
        el: gpui_kit::Div,
        dir: &str,
        e: &Entry,
        selected: bool,
        cx: &mut Context<Self>,
    ) -> gpui_kit::Stateful<gpui_kit::Div> {
        let usable = self.model.usable(e);
        let (dir_, name) = (dir.to_string(), e.name.clone());
        el.id(SharedString::from(format!("picker-{}", join(dir, &e.name))))
            .rounded(px(theme::RADIUS))
            .when(selected, |d| d.bg(color::selection()))
            .when(!usable, |d| d.text_color(color::text_disabled()))
            .when(usable, |d| {
                d.when(!selected, |d| d.hover(|d| d.bg(color::hover()))).on_click(cx.listener(
                    move |p, e: &gpui_kit::ClickEvent, window, cx| {
                        window.focus(&p.focus, cx);
                        if e.click_count() > 1 {
                            p.change(window, cx, |m| m.pick(&dir_, &name));
                            p.open(window, cx);
                        } else {
                            p.change(window, cx, |m| m.pick(&dir_, &name));
                        }
                    },
                ))
            })
    }

    fn note(text: impl Into<SharedString>) -> AnyElement {
        div().size_full().p_4().text_sm().text_color(color::text_muted()).child(text.into()).into_any_element()
    }

    /// What `dir` holds, or why nothing shows.
    fn entries(&self, dir: &str, cx: &mut Context<Self>) -> Result<Vec<Entry>, AnyElement> {
        match self.model.list(dir) {
            None if self.server.is_none() => Err(Self::note("No servers yet: add one in Settings (Ctrl+,).")),
            None => Err(Self::note("Loading…")),
            Some(Err(why)) => Err(v_flex()
                .p_4()
                .gap_2()
                .items_start()
                .text_sm()
                .child(div().text_color(color::danger()).child(why))
                .child(
                    Button::new(SharedString::from(format!("picker-retry-{dir}")))
                        .small()
                        .label("Try again")
                        .on_click(cx.listener(|p, _, window, cx| p.change(window, cx, |m| m.reload()))),
                )
                .into_any_element()),
            Some(Ok(list)) if list.is_empty() => {
                Err(Self::note(if dir == self.model.dir && !self.model.query.is_empty() {
                    "No matches"
                } else {
                    "This folder is empty"
                }))
            }
            Some(Ok(list)) => Ok(list),
        }
    }

    /// `dir` as rows, one per entry, drawn as they scroll into view.
    fn rows(&self, dir: String, list: bool, cx: &mut Context<Self>) -> AnyElement {
        let entries = match self.entries(&dir, cx) {
            Ok(e) => e,
            Err(note) => return note,
        };
        let selected =
            if dir == self.model.dir { self.model.selected.clone() } else { step_towards(&dir, &self.model.dir) };
        let id = SharedString::from(format!("picker-rows-{dir}"));
        uniform_list(
            id,
            entries.len(),
            cx.processor(move |p: &mut Self, range: std::ops::Range<usize>, _, cx| {
                entries[range]
                    .iter()
                    .map(|e| {
                        let on = selected.as_deref() == Some(e.name.as_str());
                        let (icon, tint) = Self::icon(e.kind);
                        let muted = |w: f32, t: String| {
                            div().w(px(w)).flex_none().text_xs().text_color(color::text_muted()).child(t)
                        };
                        let el = h_flex()
                            .h(px(ROW_H))
                            .w_full()
                            .px_2()
                            .gap_2()
                            .items_center()
                            .text_sm()
                            .child(Icon::new(icon).small().text_color(tint))
                            .child(div().flex_1().min_w_0().truncate().child(e.name.clone()))
                            .when(!list && e.kind == Kind::Folder, |d| {
                                d.child(Icon::new(IconName::ChevronRight).xsmall())
                            })
                            .when(list, |d| {
                                d.child(muted(96., date_text(e.modified)))
                                    .child(muted(80., size_text(e.size)))
                                    .child(muted(80., e.kind.title().into()))
                            });
                        p.clickable(el, &dir, e, on, cx)
                    })
                    .collect::<Vec<_>>()
            }),
        )
        .size_full()
        .into_any_element()
    }

    pub(super) fn list_view(&self, cx: &mut Context<Self>) -> AnyElement {
        let (by, up) = self.model.sort;
        let head = |id: &'static str, label: &'static str, which: SortBy, w: Option<f32>| {
            let mark = if by == which { if up { " ↑" } else { " ↓" } } else { "" };
            let el = div()
                .id(id)
                .cursor_pointer()
                .text_xs()
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(color::text_muted())
                .child(format!("{label}{mark}"))
                .on_click(cx.listener(move |p, _, window, cx| {
                    p.change(window, cx, |m| m.sort = (which, m.sort.0 != which || !m.sort.1))
                }));
            match w {
                Some(w) => el.w(px(w)).flex_none(),
                None => el.flex_1(),
            }
        };
        let header = h_flex()
            .h(px(ROW_H))
            .flex_none()
            .px_3()
            .gap_2()
            .bg(color::panel())
            .border_b_1()
            .border_color(color::border())
            .child(head("picker-by-name", "Name", SortBy::Name, None))
            .child(head("picker-by-date", "Date", SortBy::Date, Some(96.)))
            .child(head("picker-by-size", "Size", SortBy::Size, Some(80.)))
            .child(head("picker-by-kind", "Kind", SortBy::Kind, Some(80.)));
        let rows = self.rows(self.model.dir.clone(), true, cx);
        v_flex().size_full().child(header).child(div().flex_1().min_h_0().p_1().child(rows)).into_any_element()
    }

    pub(super) fn icons_view(&self, cx: &mut Context<Self>) -> AnyElement {
        let dir = self.model.dir.clone();
        let entries = match self.entries(&dir, cx) {
            Ok(e) => e,
            Err(note) => return note,
        };
        let per = self.tiles_per_row();
        let selected = self.model.selected.clone();
        uniform_list(
            "picker-icons",
            entries.len().div_ceil(per),
            cx.processor(move |p: &mut Self, range: std::ops::Range<usize>, _, cx| {
                range
                    .map(|r| {
                        let tiles = &entries[r * per..((r + 1) * per).min(entries.len())];
                        h_flex().h(px(TILE_H)).items_start().children(tiles.iter().map(|e| {
                            let on = selected.as_deref() == Some(e.name.as_str());
                            let (icon, tint) = Self::icon(e.kind);
                            let el = v_flex()
                                .w(px(TILE_W))
                                .h(px(TILE_H - 4.))
                                .flex_none()
                                .p_2()
                                .gap_1()
                                .items_center()
                                .child(Icon::new(icon).size(px(36.)).text_color(tint))
                                .child(div().w_full().text_center().text_xs().truncate().child(e.name.clone()));
                            p.clickable(el, &dir, e, on, cx)
                        }))
                    })
                    .collect::<Vec<_>>()
            }),
        )
        .size_full()
        .p_2()
        .into_any_element()
    }

    pub(super) fn columns_view(&self, cx: &mut Context<Self>) -> AnyElement {
        let w = self.size(Edge::Column);
        let columns: Vec<AnyElement> = self
            .model
            .columns()
            .into_iter()
            .map(|dir| {
                let rows = self.rows(dir.clone(), false, cx);
                let bar = div()
                    .top_0()
                    .bottom_0()
                    .right(px(-3.))
                    .w(px(7.))
                    .cursor_col_resize()
                    .hover(|d| d.bg(color::hover()));
                div()
                    .id(SharedString::from(format!("picker-column-{dir}")))
                    .relative()
                    .w(px(w))
                    .h_full()
                    .flex_none()
                    .p_1()
                    .border_r_1()
                    .border_color(color::border())
                    .child(rows)
                    .child(self.handle("picker-resize-column", Edge::Column, bar, cx))
                    .into_any_element()
            })
            .collect();
        let details = self.model.entry().filter(|e| e.kind != Kind::Folder).map(|e| self.details(&e, cx));
        h_flex()
            .size_full()
            .items_start()
            .child(
                h_flex()
                    .id("picker-columns")
                    .flex_1()
                    .min_w_0()
                    .h_full()
                    .items_start()
                    .overflow_x_scroll()
                    .children(columns),
            )
            .children(details)
            .into_any_element()
    }

    fn details(&self, e: &Entry, cx: &mut Context<Self>) -> AnyElement {
        let (icon, tint) = Self::icon(e.kind);
        let line = |k: &'static str, v: String| {
            h_flex()
                .justify_between()
                .gap_2()
                .text_xs()
                .child(div().text_color(color::text_muted()).child(k))
                .child(div().child(v))
        };
        let bar = div().top_0().bottom_0().left(px(-3.)).w(px(7.)).cursor_col_resize().hover(|d| d.bg(color::hover()));
        v_flex()
            .relative()
            .w(px(self.size(Edge::Details)))
            .h_full()
            .flex_none()
            .p_4()
            .gap_2()
            .border_l_1()
            .border_color(color::border())
            .child(v_flex().items_center().child(Icon::new(icon).size(px(56.)).text_color(tint)))
            .child(div().text_sm().text_center().font_weight(FontWeight::SEMIBOLD).child(e.name.clone()))
            .child(line("Kind", e.kind.title().into()))
            .when(e.size > 0, |d| d.child(line("Size", size_text(e.size))))
            .when(e.modified > 0, |d| d.child(line("Date", date_text(e.modified))))
            .child(self.handle("picker-resize-details", Edge::Details, bar, cx))
            .into_any_element()
    }
}
