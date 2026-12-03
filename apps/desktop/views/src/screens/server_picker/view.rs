//! The server picker on screen, over the app dimmed behind it.

use std::time::Duration;

use web_time::Instant;

use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::menu::{DropdownMenu as _, PopupMenu, PopupMenuItem};
use gpui_kit::component::{Disableable as _, Icon, Selectable as _, Sizable as _, h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    AnyElement, AppContext as _, Context, Entity, EventEmitter, FocusHandle, FontWeight, InteractiveElement as _,
    IntoElement, KeyDownEvent, MouseButton, MouseDownEvent, MouseMoveEvent, ParentElement as _, Render, SharedString,
    StatefulInteractiveElement as _, Styled as _, Subscription, Task, Window, div, px, uniform_list,
};

use super::model::{Entry, Kind, Layout, Model, Show, SortBy, chain, date_text, join, size_text, step_towards};
use crate::data::remote::{self, ServerProfile};
use crate::data::store::Store;
use crate::ui::theme::{self, color};

const ROW_H: f32 = 28.;
const TILE_W: f32 = 112.;
const TILE_H: f32 = 92.;
const RECENT_MAX: usize = 6;
/// Keys typed this close together are one name.
const TYPING: Duration = Duration::from_millis(700);

/// What can be resized: its key in the preferences, its size at first, smallest and largest.
#[derive(Clone, Copy, PartialEq)]
enum Edge {
    Side,
    Column,
    Details,
    Width,
    Height,
    Corner,
}

impl Edge {
    fn size(self) -> (&'static str, f32, f32, f32) {
        match self {
            Edge::Side => ("picker.side", 196., 140., 360.),
            Edge::Column => ("picker.column", 220., 130., 460.),
            Edge::Details => ("picker.details", 240., 180., 460.),
            Edge::Width | Edge::Corner => ("picker.width", 1040., 520., 4000.),
            Edge::Height => ("picker.height", 660., 320., 4000.),
        }
    }
}

/// What the picker tells its owner.
pub enum PickerEvent {
    /// A recording was opened: close it and show Explore.
    Recording,
    /// Close it (cancelled, or a plugin opened what was picked and shows it).
    Close,
}

pub struct ServerPicker {
    store: Entity<Store>,
    server: Option<usize>,
    model: Model,
    message: Option<(bool, String)>,
    /// Sizes as dragged (saved when the drag ends).
    sizes: [f32; 5],
    drag: Option<(Edge, f32, f32, [f32; 5])>,
    search: Entity<InputState>,
    typed: (String, Option<Instant>),
    focus: FocusHandle,
    /// Bumped when the server changes: older answers are dropped.
    epoch: u64,
    _tasks: Vec<Task<()>>,
    _sub: Subscription,
}

impl EventEmitter<PickerEvent> for ServerPicker {}

const EDGES: [Edge; 5] = [Edge::Side, Edge::Column, Edge::Details, Edge::Width, Edge::Height];

impl ServerPicker {
    pub fn new(store: Entity<Store>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let search = cx.new(|cx| InputState::new(window, cx).placeholder("Search this folder"));
        let sub = cx.subscribe(&search, |this, search, e: &InputEvent, cx| {
            if matches!(e, InputEvent::Change) {
                this.model.query = search.read(cx).value().to_string();
                this.model.selected = None;
                cx.notify();
            }
        });
        let focus = cx.focus_handle();
        window.focus(&focus, cx);
        let s = store.read(cx);
        let sizes = EDGES.map(|e| {
            let (key, first, lo, hi) = e.size();
            s.session.panel_widths.get(key).copied().unwrap_or(first).clamp(lo, hi)
        });
        let server = (!s.session.servers.is_empty()).then_some(0);
        let mut this = Self {
            store,
            server,
            model: Model::default(),
            message: None,
            sizes,
            drag: None,
            search,
            typed: Default::default(),
            focus,
            epoch: 0,
            _tasks: Vec::new(),
            _sub: sub,
        };
        this.read_wanted(cx);
        this
    }

    fn size(&self, e: Edge) -> f32 {
        EDGES.iter().position(|x| *x == e).map_or(0., |i| self.sizes[i])
    }

    fn profile(&self, cx: &Context<Self>) -> Option<ServerProfile> {
        self.server.and_then(|i| self.store.read(cx).session.servers.get(i).cloned())
    }

    /// Asks the server for the folders shown and not read yet.
    fn read_wanted(&mut self, cx: &mut Context<Self>) {
        let Some(profile) = self.profile(cx) else { return };
        let epoch = self.epoch;
        for dir in self.model.wanted() {
            let handle = remote::runtime().spawn(remote::list(profile.clone(), dir.clone()));
            self._tasks.push(cx.spawn(async move |this, cx| {
                let answer = match handle.await {
                    Ok(Ok(list)) => Ok(list.entries.iter().map(Entry::from_wire).collect()),
                    Ok(Err(e)) => Err(format!("{e:#}")),
                    Err(e) => Err(e.to_string()),
                };
                let _ = this.update(cx, |p, cx| {
                    if p.epoch == epoch {
                        p.model.arrived(&dir, answer);
                        p.read_wanted(cx);
                        cx.notify();
                    }
                });
            }));
        }
    }

    /// Changes the model with `f`, then reads what it now shows.
    fn change(&mut self, window: &mut Window, cx: &mut Context<Self>, f: impl FnOnce(&mut Model)) {
        let dir = self.model.dir.clone();
        f(&mut self.model);
        self.message = None;
        if self.model.dir != dir {
            self.search.update(cx, |s, cx| s.set_value("", window, cx));
        }
        self.read_wanted(cx);
        cx.notify();
    }

    fn set_server(&mut self, i: usize, cx: &mut Context<Self>) {
        self.server = Some(i);
        self.epoch += 1;
        self._tasks.clear();
        let (layout, show, sort) = (self.model.layout, self.model.show, self.model.sort);
        self.model = Model::default();
        (self.model.layout, self.model.show, self.model.sort) = (layout, show, sort);
        self.read_wanted(cx);
        cx.notify();
    }

    /// Opens what is selected: into a folder, a recording, or a plugin's file (a sorting).
    fn open(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let (Some(entry), Some(path)) = (self.model.entry(), self.model.path()) else { return };
        if !self.model.usable(&entry) {
            return;
        }
        match entry.kind {
            Kind::Folder => self.change(window, cx, |m| m.go(&path)),
            Kind::Recording => self.open_recording(path, cx),
            Kind::Sorting => {
                let found = crate::plugin::server_entry_actions(dspk_stream::protocol::wire::FileKind::Sorting);
                match found.into_iter().next() {
                    Some((_, action)) => {
                        action(&self.store.clone(), path, window, cx);
                        cx.emit(PickerEvent::Close);
                    }
                    None => {
                        self.message = Some((false, "No plugin of this app opens sortings".into()));
                        cx.notify();
                    }
                }
            }
            Kind::Other => {}
        }
    }

    fn open_recording(&mut self, path: String, cx: &mut Context<Self>) {
        let Some(profile) = self.profile(cx) else { return };
        self.store.update(cx, |s, cx| s.open_remote(profile, path, cx));
        cx.emit(PickerEvent::Recording);
    }

    /// Copies what is selected into the results folder (the desktop app).
    fn save_copy(&mut self, cx: &mut Context<Self>) {
        let (Some(profile), Some(path)) = (self.profile(cx), self.model.path()) else { return };
        let results = self.store.read(cx).session.results_dir();
        self.message = Some((true, format!("Copying {path}…")));
        let handle = remote::runtime().spawn(remote::fetch(profile, path.clone(), results));
        self._tasks.push(cx.spawn(async move |this, cx| {
            let answer = handle.await;
            let _ = this.update(cx, |p, cx| {
                p.message = Some(match answer {
                    Ok(Ok(local)) => (true, format!("Copied to {}", dspk_session::paths::short_path(&local))),
                    Ok(Err(e)) => (false, format!("{e:#}")),
                    Err(e) => (false, e.to_string()),
                });
                cx.notify();
            });
        }));
        cx.notify();
    }

    fn favorites(&self, cx: &Context<Self>) -> Vec<String> {
        let Some(p) = self.profile(cx) else { return Vec::new() };
        self.store.read(cx).session.server_favorites.get(&p.name).cloned().unwrap_or_default()
    }

    fn toggle_favorite(&mut self, cx: &mut Context<Self>) {
        let Some(p) = self.profile(cx) else { return };
        let dir = self.model.dir.clone();
        self.store.update(cx, |s, cx| s.toggle_server_favorite(&p.name, &dir, cx));
        cx.notify();
    }

    /// The recent recordings of this server (paths under its data root), newest first.
    fn recent(&self, cx: &Context<Self>) -> Vec<String> {
        let Some(p) = self.profile(cx) else { return Vec::new() };
        let here = |u: &std::path::PathBuf| remote::parse_uri(u).filter(|(s, _)| *s == p.name).map(|(_, path)| path);
        self.store.read(cx).session.recent.iter().filter_map(here).take(RECENT_MAX).collect()
    }

    fn on_key(&mut self, e: &KeyDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        let k = &e.keystroke;
        let per_row = self.tiles_per_row() as i64;
        let icons = self.model.layout == Layout::Icons;
        match k.key.as_str() {
            "escape" => cx.emit(PickerEvent::Close),
            "enter" => self.open(window, cx),
            "down" => self.change(window, cx, |m| m.move_by(if icons { per_row } else { 1 })),
            "up" => self.change(window, cx, |m| m.move_by(if icons { -per_row } else { -1 })),
            "right" if icons => self.change(window, cx, |m| m.move_by(1)),
            "left" if icons => self.change(window, cx, |m| m.move_by(-1)),
            "right" => {
                if self.model.entry().is_some_and(|e| e.kind == Kind::Folder) {
                    self.change(window, cx, |m| {
                        if let Some(p) = m.path() {
                            m.go(&p);
                            m.move_by(1);
                        }
                    })
                }
            }
            "left" | "backspace" => self.change(window, cx, |m| m.up()),
            _ => {
                let plain = !k.modifiers.control && !k.modifiers.platform && !k.modifiers.alt;
                let Some(c) = k.key_char.as_ref().filter(|c| plain && !c.trim().is_empty()).cloned() else { return };
                let now = Instant::now();
                if self.typed.1.is_none_or(|t| now - t > TYPING) {
                    self.typed.0.clear();
                }
                self.typed.0.push_str(&c);
                self.typed.1 = Some(now);
                let typed = self.typed.0.clone();
                self.change(window, cx, |m| m.jump(&typed));
            }
        }
        cx.stop_propagation();
    }

    fn tiles_per_row(&self) -> usize {
        (((self.size(Edge::Width) - self.size(Edge::Side) - 16.) / TILE_W) as usize).max(1)
    }

    /// A strip dragged to resize; `at` places it.
    fn handle(&self, id: &'static str, edge: Edge, at: gpui_kit::Div, cx: &mut Context<Self>) -> AnyElement {
        at.id(id)
            .absolute()
            .occlude()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |p, e: &MouseDownEvent, _, cx| {
                    p.drag = Some((edge, e.position.x.as_f32(), e.position.y.as_f32(), p.sizes));
                    cx.stop_propagation();
                }),
            )
            .into_any_element()
    }

    fn on_drag(&mut self, e: &MouseMoveEvent, window: &mut Window, cx: &mut Context<Self>) {
        let Some((edge, x0, y0, from)) = self.drag else { return };
        if e.pressed_button != Some(MouseButton::Left) {
            self.end_drag(cx);
            return;
        }
        let (dx, dy) = (e.position.x.as_f32() - x0, e.position.y.as_f32() - y0);
        let room = window.viewport_size();
        let mut put = |e: Edge, by: f32| {
            let i = EDGES.iter().position(|x| *x == e).expect("an edge with a size");
            let (_, _, lo, hi) = e.size();
            let hi = match e {
                Edge::Width => room.width.as_f32() - 24.,
                Edge::Height => room.height.as_f32() - 24.,
                _ => hi,
            };
            self.sizes[i] = (from[i] + by).clamp(lo.min(hi), hi);
        };
        // The window stays centred: its edge follows the pointer when both sides move
        match edge {
            Edge::Width => put(Edge::Width, 2. * dx),
            Edge::Height => put(Edge::Height, 2. * dy),
            Edge::Corner => {
                put(Edge::Width, 2. * dx);
                put(Edge::Height, 2. * dy);
            }
            Edge::Details => put(Edge::Details, -dx),
            e => put(e, dx),
        }
        cx.notify();
    }

    fn end_drag(&mut self, cx: &mut Context<Self>) {
        if self.drag.take().is_some() {
            let sizes = self.sizes;
            self.store.update(cx, |s, cx| {
                for (e, v) in EDGES.iter().zip(sizes) {
                    s.set_panel_width(e.size().0, v, cx);
                }
            });
        }
    }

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

    fn list_view(&self, cx: &mut Context<Self>) -> AnyElement {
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

    fn icons_view(&self, cx: &mut Context<Self>) -> AnyElement {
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

    fn columns_view(&self, cx: &mut Context<Self>) -> AnyElement {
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

    fn sidebar(&self, cx: &mut Context<Self>) -> AnyElement {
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

    fn toolbar(&self, cx: &mut Context<Self>) -> AnyElement {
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

    fn footer(&self, cx: &mut Context<Self>) -> AnyElement {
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

impl Render for ServerPicker {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let files = match self.model.layout {
            Layout::Icons => self.icons_view(cx),
            Layout::List => self.list_view(cx),
            Layout::Columns => self.columns_view(cx),
        };
        let side_bar =
            div().top_0().bottom_0().right(px(-3.)).w(px(7.)).cursor_col_resize().hover(|d| d.bg(color::hover()));
        let right = div().top_0().bottom(px(16.)).right(px(-4.)).w(px(8.)).cursor_ew_resize();
        let bottom = div().left_0().right(px(16.)).bottom(px(-4.)).h(px(8.)).cursor_ns_resize();
        let corner = div().right(px(-4.)).bottom(px(-4.)).size(px(18.)).cursor_nwse_resize();
        let card = v_flex()
            .id("server-picker")
            .relative()
            .w(px(self.size(Edge::Width)))
            .h(px(self.size(Edge::Height)))
            .max_w(gpui_kit::relative(0.98))
            .max_h(gpui_kit::relative(0.98))
            .border_1()
            .border_color(color::border())
            .rounded(px(theme::RADIUS_LG))
            .shadow_lg()
            .bg(color::raised())
            .text_color(color::text())
            .child(
                h_flex()
                    .flex_1()
                    .min_h_0()
                    .items_start()
                    .child(
                        div()
                            .relative()
                            .w(px(self.size(Edge::Side)))
                            .h_full()
                            .flex_none()
                            .child(self.sidebar(cx))
                            .child(self.handle("picker-resize-side", Edge::Side, side_bar, cx)),
                    )
                    .child(
                        v_flex().flex_1().min_w_0().h_full().child(self.toolbar(cx)).child(
                            div()
                                .id("picker-files")
                                .track_focus(&self.focus)
                                .on_key_down(cx.listener(Self::on_key))
                                .flex_1()
                                .min_h_0()
                                .w_full()
                                .child(files),
                        ),
                    ),
            )
            .child(self.footer(cx))
            .child(self.handle("picker-resize-width", Edge::Width, right, cx))
            .child(self.handle("picker-resize-height", Edge::Height, bottom, cx))
            .child(self.handle("picker-resize-both", Edge::Corner, corner, cx));
        // The app behind is dimmed, not blurred: the drawing library has no blur behind an element
        div()
            .id("server-picker-overlay")
            .absolute()
            .size_full()
            .occlude()
            .flex()
            .items_center()
            .justify_center()
            .bg(gpui_kit::hsla(0., 0., 0., 0.62))
            .on_mouse_move(cx.listener(Self::on_drag))
            .on_mouse_up(MouseButton::Left, cx.listener(|p, _, _, cx| p.end_drag(cx)))
            .child(card)
    }
}
