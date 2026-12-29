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

mod chrome;
mod files;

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
