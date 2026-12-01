//! The Explore workspace's side panels, as dock panels: Channels (left), View settings (right),
//! Timeline (bottom). Each follows the focused view; their docks open and close with the toggle
//! beside the views' tabs.

use std::cell::Cell;
use std::rc::Rc;

use gpui_kit::TestSupportExt as _;
use gpui_kit::base::dock::{DockPlacement, Panel as BasePanel, PanelEvent};
use gpui_kit::component::Disableable as _;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::dock::Panel;
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::menu::{ContextMenuExt as _, DropdownMenu as _, PopupMenu, PopupMenuItem};
use gpui_kit::component::switch::Switch;
use gpui_kit::component::{ActiveTheme as _, Icon, IconName, Selectable as _, Sizable as _, h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    App, AppContext as _, Bounds, Context, CursorStyle, Entity, EventEmitter, FocusHandle, Focusable,
    InteractiveElement as _, IntoElement, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent,
    ParentElement as _, Pixels, Render, SharedString, StatefulInteractiveElement as _, Styled as _, Subscription,
    Window, canvas, div, px, relative, uniform_list,
};

use crate::data::store::{AppEvent, Store};
use crate::screens::explore::trace::renderer::{ColorBy, TimeViewKind};
use crate::screens::explore::trace::trace_panel::color;
use crate::screens::explore::{ExploreEvent, ExploreVm};
use crate::ui::widgets::{Edge, MenuSelect, PanelHeader, Section, icon_button, row};

/// The focused view's source id (else the recording's default source).
fn focused_source(explore: &Entity<ExploreVm>, cx: &App) -> Option<String> {
    let ex = explore.read(cx);
    match &ex.focused {
        Some(f) => Some(f.read(cx).view.source.clone()),
        None => ex.store().read(cx).sources().map(|s| s.default_entry().id.clone()),
    }
}

/// Opens and closes the side a panel lives in (the panel's hide button).
#[derive(Clone)]
pub struct DockToggle {
    pub placement: DockPlacement,
    pub open: Rc<dyn Fn(&App) -> bool>,
    pub toggle: Rc<dyn Fn(&mut Window, &mut App)>,
}

impl DockToggle {
    pub fn is_open(&self, cx: &App) -> bool {
        (self.open)(cx)
    }

    pub fn toggle(&self, window: &mut Window, cx: &mut App) {
        (self.toggle)(window, cx)
    }

    pub fn edge(&self) -> Edge {
        match self.placement {
            DockPlacement::Left => Edge::Left,
            DockPlacement::Right => Edge::Right,
            _ => Edge::Bottom,
        }
    }
}

/// A side panel: its own header (title and the hide button at the window edge), its body, no tab
/// bar (and so no tab menu) while it is alone in its dock.
macro_rules! side_panel {
    ($ty:ty, $name:literal, $title:literal) => {
        impl Render for $ty {
            fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
                let toggle = self.dock.clone();
                let open = toggle.is_open(cx);
                let header = PanelHeader::new(concat!($name, ".toggle"), $title, toggle.edge(), move |window, cx| {
                    toggle.toggle(window, cx)
                })
                .open(open);
                let header = match self.header_extra(cx) {
                    Some(extra) => header.extra(extra),
                    None => header,
                };
                let body = self.body(window, cx);
                // The panel colour at the root, as lumen's panels: the dock behind is not shown
                v_flex()
                    .size_full()
                    .bg($crate::ui::theme::color::panel())
                    .child(header)
                    .child(div().flex_1().min_h_0().child(body))
            }
        }

        impl EventEmitter<PanelEvent> for $ty {}

        impl Focusable for $ty {
            fn focus_handle(&self, _: &App) -> FocusHandle {
                self.focus.clone()
            }
        }

        impl BasePanel for $ty {
            fn panel_name(&self) -> &'static str {
                $name
            }

            fn closable(&self, _: &App) -> bool {
                false
            }

            fn zoomable(&self, _: &App) -> bool {
                false
            }
        }

        impl Panel for $ty {
            fn title(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                $title
            }

            fn zoom_control(&self, _: &App) -> Option<gpui_kit::component::dock::PanelControl> {
                None
            }

            fn title_bar(&self, _: &App) -> bool {
                false
            }

            fn inner_padding(&self, _: &App) -> bool {
                false
            }
        }
    };
}

pub(crate) use side_panel;

// ----------------------------------------------------------------------------
// Channels
// ----------------------------------------------------------------------------

pub struct ChannelsPanel {
    explore: Entity<ExploreVm>,
    dock: DockToggle,
    focus: FocusHandle,
    /// One field: a number or site filters the list; a range (`0-31, 40`) + Enter shows those.
    filter: Entity<InputState>,
    range_error: Option<String>,
    /// Groups unfolded, by index (the first one when a recording opens).
    expanded: std::collections::HashSet<usize>,
    _subs: Vec<Subscription>,
}

/// Channels per group when the recording has one group (or no layout): compact chunks of 8.
const CHANNEL_BLOCK: usize = 8;
/// Row height (8 pt grid).
const ROW_H: f32 = 24.;

/// A row of the channel tree.
#[derive(Debug, Clone, Copy)]
enum TreeRow {
    /// Group `g`: channels shown of it, of all, and whether it is unfolded.
    Group {
        g: usize,
        on: usize,
        of: usize,
        open: bool,
    },
    Channel(usize),
}

side_panel!(ChannelsPanel, "dspk-app.channels", "Channels");

/// Whether `text` is a range expression (`0-31, 40`) rather than a filter.
fn is_range(text: &str) -> bool {
    text.contains('-') || text.contains(',')
}

impl ChannelsPanel {
    pub fn new(explore: Entity<ExploreVm>, dock: DockToggle, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let filter = cx.new(|cx| InputState::new(window, cx).placeholder("Find, or show 0-31, 40 ⏎"));
        let store = explore.read(cx).store().clone();
        let store_ev = store.clone();
        let subs = vec![
            cx.observe(&explore, |_, _, cx| cx.notify()),
            cx.subscribe(&explore, |_, _, _: &ExploreEvent, cx| cx.notify()),
            cx.subscribe(&store, move |this, _, e: &AppEvent, cx| {
                if matches!(e, AppEvent::RecordingChanged) {
                    let small = store_ev.read(cx).sources().is_some_and(|s| s.default_entry().channels <= 2);
                    this.expanded = if small { [0].into_iter().collect() } else { Default::default() };
                }
                if matches!(e, AppEvent::SelectionChanged(_) | AppEvent::RecordingChanged | AppEvent::Picked) {
                    cx.notify();
                }
            }),
            cx.subscribe(&filter, |this, state, e: &InputEvent, cx| match e {
                InputEvent::Change => {
                    this.range_error = None;
                    cx.notify();
                }
                InputEvent::PressEnter { .. } => {
                    let text = state.read(cx).value().to_string();
                    if is_range(&text) {
                        this.apply_ranges(&text, cx);
                    }
                }
                _ => {}
            }),
        ];
        let small = store.read(cx).sources().is_some_and(|s| s.default_entry().channels <= 2);
        Self {
            explore,
            dock,
            focus: cx.focus_handle(),
            filter,
            range_error: None,
            expanded: if small { [0].into_iter().collect() } else { Default::default() },
            _subs: subs,
        }
    }

    fn store(&self, cx: &App) -> Entity<Store> {
        self.explore.read(cx).store().clone()
    }

    fn pinned_vm(&self, cx: &App) -> Option<Entity<crate::screens::explore::TraceVm>> {
        self.explore.read(cx).focused.clone().filter(|vm| vm.read(cx).view.pinned_selection)
    }

    fn apply_ranges(&mut self, text: &str, cx: &mut Context<Self>) {
        if let Some(vm) = self.pinned_vm(cx) {
            self.range_error = vm.update(cx, |vm, cx| vm.select_ranges(text, cx)).err();
            cx.notify();
            return;
        }
        let Some(source) = focused_source(&self.explore, cx) else { return };
        let result = self.store(cx).update(cx, |s, cx| s.select_ranges(&source, text, cx));
        self.range_error = result.err();
        cx.notify();
    }

    fn select_all(&self, cx: &mut Context<Self>) {
        if let Some(vm) = self.pinned_vm(cx) {
            vm.update(cx, |vm, cx| vm.select_all(cx));
        } else if let Some(source) = focused_source(&self.explore, cx) {
            self.store(cx).update(cx, |s, cx| s.select_all(&source, cx));
        }
    }

    fn select_none(&self, cx: &mut Context<Self>) {
        if let Some(vm) = self.pinned_vm(cx) {
            vm.update(cx, |vm, cx| vm.select_none(cx));
        } else if let Some(source) = focused_source(&self.explore, cx) {
            self.store(cx).update(cx, |s, cx| s.select_none(&source, cx));
        }
    }

    fn select_invert(&self, cx: &mut Context<Self>) {
        if let Some(vm) = self.pinned_vm(cx) {
            vm.update(cx, |vm, cx| vm.select_invert(cx));
        } else if let Some(source) = focused_source(&self.explore, cx) {
            self.store(cx).update(cx, |s, cx| s.select_invert(&source, cx));
        }
    }
}

impl ChannelsPanel {
    /// `12 / 385` shown
    fn header_extra(&self, cx: &App) -> Option<gpui_kit::AnyElement> {
        let source = focused_source(&self.explore, cx)?;
        let s = self.store(cx);
        let s = s.read(cx);
        let total = s.sources()?.entry(&source).channels;
        let count = match self.pinned_vm(cx) {
            Some(vm) => vm.read(cx).view.selection.len(),
            None => s.selection(&source).len(),
        };
        Some(
            div()
                .text_xs()
                .text_color(cx.theme().muted_foreground)
                .child(format!("{count} / {total}"))
                .into_any_element(),
        )
    }

    /// Shown channels (of the pinned view, else of the source).
    fn shown(&self, source: &str, cx: &App) -> Vec<usize> {
        match self.pinned_vm(cx) {
            Some(vm) => vm.read(cx).view.selection.clone(),
            None => self.store(cx).read(cx).selection(source).to_vec(),
        }
    }

    fn set_shown(&self, source: &str, channels: Vec<usize>, cx: &mut App) {
        match self.pinned_vm(cx) {
            Some(vm) => vm.update(cx, |vm, cx| vm.set_selection(channels, cx)),
            None => self.store(cx).update(cx, |s, cx| s.set_selection(source, channels, cx)),
        }
    }

    fn body(&mut self, _: &mut Window, cx: &mut Context<Self>) -> gpui_kit::AnyElement {
        let store = self.store(cx);
        let muted = cx.theme().muted_foreground;
        let Some(source) = focused_source(&self.explore, cx) else {
            return v_flex()
                .size_full()
                .p_4()
                .text_sm()
                .text_color(muted)
                .child("No recording open.")
                .into_any_element();
        };
        let pinned = self.pinned_vm(cx).is_some();
        let focused_vm = self.explore.read(cx).focused.clone();
        let (total, ds, picked) = {
            let s = store.read(cx);
            let ds = s.sources().map(|ss| ss.get(&source));
            (s.sources().map_or(0, |ss| ss.entry(&source).channels), ds, s.picked_channel)
        };
        let shown_list = self.shown(&source, cx);
        let shown: Rc<Vec<bool>> = Rc::new({
            let mut v = vec![false; total];
            for &c in &shown_list {
                if c < total {
                    v[c] = true;
                }
            }
            v
        });
        let text = self.filter.read(cx).value().trim().to_lowercase();
        let filtering = !text.is_empty() && !is_range(&text);
        let layout = ds.as_ref().and_then(|d| d.layout.clone());
        let labels: Rc<Vec<Option<String>>> =
            Rc::new((0..total).map(|c| layout.as_ref().and_then(|l| l.label(c).map(str::to_string))).collect());
        let matches = |c: usize| {
            !filtering
                || c.to_string().contains(&text)
                || labels[c].as_ref().is_some_and(|s| s.to_lowercase().contains(&text))
        };
        // Groups: the layout's (shanks) when it has several, else blocks of 32 channels
        let groups: Vec<(String, Vec<usize>)> = match &layout {
            Some(l) if l.groups.len() > 1 => l
                .groups
                .iter()
                .map(|g| {
                    (
                        format!("{} {}", l.group_kind, g.name),
                        g.channels.iter().copied().filter(|&c| c < total).collect(),
                    )
                })
                .collect(),
            _ => (0..total)
                .step_by(CHANNEL_BLOCK)
                .map(|a| {
                    let b = (a + CHANNEL_BLOCK).min(total);
                    (format!("{a}–{}", b - 1), (a..b).collect())
                })
                .collect(),
        };
        let mut rows: Vec<TreeRow> = Vec::new();
        for (g, (_, chans)) in groups.iter().enumerate() {
            let visible: Vec<usize> = chans.iter().copied().filter(|&c| matches(c)).collect();
            if visible.is_empty() {
                continue;
            }
            // A search unfolds what it finds
            let open = filtering || self.expanded.contains(&g);
            rows.push(TreeRow::Group { g, on: chans.iter().filter(|&&c| shown[c]).count(), of: chans.len(), open });
            if open {
                rows.extend(visible.into_iter().map(TreeRow::Channel));
            }
        }
        let t = cx.theme();
        let (accent, accent_fg, danger, fg) = (t.accent, t.accent_foreground, t.danger, t.foreground);
        let rows = Rc::new(rows);
        let groups = Rc::new(groups);
        let this = cx.entity().downgrade();
        let (list_rows, list_labels, list_groups, src) = (rows.clone(), labels.clone(), groups.clone(), source.clone());

        let list = uniform_list("channel-rows", rows.len(), move |range, _, _| {
            range
                .map(|i| {
                    let (this, src) = (this.clone(), src.clone());
                    match list_rows[i] {
                        TreeRow::Group { g, on, of, open } => {
                            let chans = list_groups[g].1.clone();
                            let all = on == of;
                            let (t2, s2) = (this.clone(), src.clone());
                            h_flex()
                                .id(("channel-group", g))
                                .h(px(ROW_H + 4.))
                                .pl_2()
                                .pr_1()
                                .gap_2()
                                .cursor_pointer()
                                .child(
                                    gpui_kit::component::Icon::new(if open {
                                        IconName::ChevronDown
                                    } else {
                                        IconName::ChevronRight
                                    })
                                    .xsmall()
                                    .text_color(muted),
                                )
                                .child(
                                    div()
                                        .flex_1()
                                        .text_sm()
                                        .font_weight(gpui_kit::FontWeight::MEDIUM)
                                        .child(list_groups[g].0.clone()),
                                )
                                .child(div().text_xs().text_color(muted).child(format!("{on}/{of}")))
                                .child(
                                    icon_button(
                                        ("group-eye", g),
                                        if on == 0 { IconName::EyeOff } else { IconName::Eye },
                                        if all { "Hide this group" } else { "Show this group" },
                                    )
                                    .xsmall()
                                    .on_click(move |_, _, cx| {
                                        let _ = t2.update(cx, |p, cx| {
                                            let mut next: Vec<usize> =
                                                p.shown(&s2, cx).into_iter().filter(|c| !chans.contains(c)).collect();
                                            if !all {
                                                next.extend(chans.iter().copied());
                                                next.sort_unstable();
                                            }
                                            p.set_shown(&s2, next, cx);
                                        });
                                    }),
                                )
                                .on_click(move |_, _, cx| {
                                    let _ = this.update(cx, |p, cx| {
                                        if !p.expanded.remove(&g) {
                                            p.expanded.insert(g);
                                        }
                                        cx.notify();
                                    });
                                })
                                .into_any_element()
                        }
                        TreeRow::Channel(ch) => {
                            let on = shown[ch];
                            let is_picked = picked == Some(ch);
                            let label = list_labels[ch].clone();
                            let t2 = this.clone();
                            h_flex()
                                .id(("channel", ch))
                                .h(px(ROW_H))
                                .pl(px(32.))
                                .pr_1()
                                .gap_2()
                                .rounded_sm()
                                .cursor_pointer()
                                .when(is_picked, |d| d.bg(accent).text_color(accent_fg))
                                .child(
                                    div()
                                        .w(px(36.))
                                        .text_sm()
                                        .text_color(if on { fg } else { muted })
                                        .child(ch.to_string()),
                                )
                                .child(div().flex_1().min_w_0().truncate().text_xs().text_color(muted).children(label))
                                .child(
                                    icon_button(
                                        ("channel-eye", ch),
                                        if on { IconName::Eye } else { IconName::EyeOff },
                                        if on { "Hide" } else { "Show" },
                                    )
                                    .xsmall()
                                    .on_click(move |_, _, cx| {
                                        let _ = t2.update(cx, |p, cx| {
                                            let mut next = p.shown(&src, cx);
                                            match next.iter().position(|&c| c == ch) {
                                                Some(i) => {
                                                    next.remove(i);
                                                }
                                                None => {
                                                    let at = next.partition_point(|&c| c < ch);
                                                    next.insert(at, ch);
                                                }
                                            }
                                            p.set_shown(&src, next, cx);
                                        });
                                    }),
                                )
                                .on_click(move |_, _, cx| {
                                    let _ = this.update(cx, |p, cx| {
                                        p.store(cx).update(cx, |s, cx| s.pick_channel(Some(ch), cx))
                                    });
                                })
                                .into_any_element()
                        }
                    }
                })
                .collect()
        })
        .flex_1()
        .min_h_0();

        // Every selection action in one menu (few visible choices)
        let menu = {
            let this = cx.entity().downgrade();
            let pin_vm = focused_vm.clone();
            Button::new("channels-menu")
                .ghost()
                .xsmall()
                .icon(IconName::Ellipsis)
                .tooltip("Show all, none, invert; pin to the view")
                .dropdown_menu(move |menu: gpui_kit::component::menu::PopupMenu, _, _| {
                    let item = |label: &'static str, f: fn(&ChannelsPanel, &mut Context<ChannelsPanel>)| {
                        let this = this.clone();
                        gpui_kit::component::menu::PopupMenuItem::new(label).on_click(move |_, _, cx| {
                            let _ = this.update(cx, |p, cx| f(p, cx));
                        })
                    };
                    let mut menu = menu
                        .item(item("Show all", |p, cx| p.select_all(cx)))
                        .item(item("Show none", |p, cx| p.select_none(cx)))
                        .item(item("Invert", |p, cx| p.select_invert(cx)));
                    if let Some(vm) = pin_vm.clone() {
                        menu = menu.separator().item(
                            gpui_kit::component::menu::PopupMenuItem::new(if pinned {
                                "Unpin from this view"
                            } else {
                                "Pin to this view"
                            })
                            .on_click(move |_, _, cx| vm.update(cx, |vm, cx| vm.set_pinned_selection(!pinned, cx))),
                        );
                    }
                    menu
                })
        };

        v_flex()
            .id("channels-panel")
            .test_support()
            .size_full()
            .gap_2()
            .p_2()
            .child(
                h_flex()
                    .gap_1()
                    .child(
                        div().flex_1().child(
                            Input::new(&self.filter)
                                .small()
                                .prefix(gpui_kit::component::Icon::new(IconName::Search).small()),
                        ),
                    )
                    .child(menu),
            )
            .when_some(self.range_error.clone(), |d, e| d.child(div().text_xs().text_color(danger).child(e)))
            .when(pinned, |d| d.child(div().text_xs().text_color(muted).child("Pinned to the focused view")))
            .child(list)
            .into_any_element()
    }
}

// ----------------------------------------------------------------------------
// View settings
// ----------------------------------------------------------------------------

pub struct SettingsPanel {
    explore: Entity<ExploreVm>,
    dock: DockToggle,
    focus: FocusHandle,
    _focused: Option<Subscription>,
    _subs: Vec<Subscription>,
}

side_panel!(SettingsPanel, "dspk-app.view-settings", "Display");

/// Reusable `Processed | Raw` toggle buttons shared by Inspector and Processing.
pub(crate) fn show_raw_processed_buttons(
    id_prefix: &'static str,
    store: &Entity<Store>,
    cx: &App,
) -> Option<gpui_kit::AnyElement> {
    let view = store.read(cx).active_view()?.clone();
    let show = |which: dspk_session::session::Show, text: &'static str| {
        let (store, id, display) = (store.clone(), view.id.clone(), view.display.clone());
        Button::new(SharedString::from(format!("{id_prefix}-{text}")))
            .xsmall()
            .label(text)
            .map(|b| if display.show == which { b.primary() } else { b.ghost() })
            .on_click(move |_, _, cx| {
                let display = dspk_session::session::DisplayDoc { show: which, ..display.clone() };
                let _ = store.update(cx, |s, cx| {
                    s.execute(dspk_session::command::SessionCommand::SetDisplay { view: id.clone(), display }, cx)
                });
            })
    };
    Some(
        h_flex()
            .gap_1()
            .child(show(dspk_session::session::Show::Processed, "Processed"))
            .child(show(dspk_session::session::Show::Raw, "Raw"))
            .into_any_element(),
    )
}

/// Reusable View-kind selector (`Traces`, `Spikes`, `Raster`, `Heatmap`) shared by Inspector and Processing.
pub(crate) fn view_kind_selector(
    id_prefix: &'static str,
    vm: &Entity<crate::screens::explore::TraceVm>,
    cx: &App,
) -> gpui_kit::AnyElement {
    let v = vm.read(cx).view.clone();
    let traces = v.kind == TimeViewKind::Traces;
    let layer = |suffix: &'static str,
                 icon: gpui_kit::assets::IconName,
                 label: &'static str,
                 tip: &'static str,
                 on: bool,
                 kind: TimeViewKind,
                 spikes: bool| {
        let vm = vm.clone();
        Button::new(SharedString::from(format!("{id_prefix}-{suffix}")))
            .xsmall()
            .icon(icon)
            .label(label)
            .tooltip(tip)
            .map(|b| if on { b.primary() } else { b.ghost() })
            .on_click(move |_, _, cx| {
                vm.update(cx, |vm, cx| {
                    vm.set_kind(kind, cx);
                    if kind == TimeViewKind::Traces {
                        vm.set_spikes(spikes, cx);
                    }
                })
            })
    };
    let (has_spikes, has_units) = {
        let vm_ref = vm.read(cx);
        let store = vm_ref.store().read(cx);
        let layers = vm_ref.shown_view(store).map(|sv| crate::plugin::layers(store, sv, cx)).unwrap_or_default();
        let events = store.recording.as_ref().is_some_and(|r| !r.events.is_empty());
        (layers.spikes || events, layers.units)
    };
    h_flex()
        .gap_1()
        .flex_wrap()
        .child(layer(
            "traces",
            gpui_kit::assets::IconName::AudioWaveform,
            "Traces",
            "The traces alone",
            traces && !(v.spikes && has_spikes),
            TimeViewKind::Traces,
            false,
        ))
        .when(has_spikes, |row| {
            row.child(layer(
                "spikes",
                gpui_kit::assets::IconName::Activity,
                "Spikes",
                "Traces faint, each spike in its unit's colour",
                traces && v.spikes,
                TimeViewKind::Traces,
                true,
            ))
        })
        .when(has_units || v.kind == TimeViewKind::Raster, |row| {
            row.child(layer(
                "raster",
                gpui_kit::assets::IconName::GitCommitVertical,
                "Raster",
                "Spike times, one row per unit",
                v.kind == TimeViewKind::Raster,
                TimeViewKind::Raster,
                false,
            ))
        })
        .child(layer(
            "heatmap",
            gpui_kit::assets::IconName::Flame,
            "Heatmap",
            "Every channel as a row, colour = amplitude",
            v.kind == TimeViewKind::Heatmap,
            TimeViewKind::Heatmap,
            false,
        ))
        .into_any_element()
}

impl SettingsPanel {
    pub fn new(explore: Entity<ExploreVm>, dock: DockToggle, cx: &mut Context<Self>) -> Self {
        let subs = vec![cx.subscribe(&explore, |this, _, e: &ExploreEvent, cx| {
            if matches!(e, ExploreEvent::Focus | ExploreEvent::Reset(_)) {
                this.follow(cx);
            }
        })];
        let mut this = Self { explore, dock, focus: cx.focus_handle(), _focused: None, _subs: subs };
        this.follow(cx);
        this
    }

    /// Re-renders with the focused view.
    fn follow(&mut self, cx: &mut Context<Self>) {
        self._focused = self.explore.read(cx).focused.clone().map(|vm| cx.observe(&vm, |_, _, cx| cx.notify()));
        cx.notify();
    }
}

impl SettingsPanel {
    fn header_extra(&self, _: &App) -> Option<gpui_kit::AnyElement> {
        None
    }

    fn body(&mut self, window: &mut Window, cx: &mut Context<Self>) -> gpui_kit::AnyElement {
        let sections = self.sections(window, cx);
        v_flex()
            .id("settings-panel")
            .test_support()
            .size_full()
            .gap_4()
            .p_3()
            .overflow_y_scroll()
            .children(sections)
            .into_any_element()
    }

    /// The focused view: its title, its source (picked here only, with what the source is), and
    /// how it is drawn: the Inspector's upper half.
    pub fn sections(&mut self, _: &mut Window, cx: &mut Context<Self>) -> Vec<gpui_kit::AnyElement> {
        let muted = cx.theme().muted_foreground;
        let Some(vm) = self.explore.read(cx).focused.clone() else {
            return vec![div().text_sm().text_color(muted).child("Click a view to inspect it here, or a recording's source (Timeline → Recordings) for what it holds.").into_any_element()];
        };
        let v = vm.read(cx).view.clone();
        let sources = vm.read(cx).store().read(cx).sources().cloned();
        let traces = v.kind == TimeViewKind::Traces;

        let kind = view_kind_selector("kind", &vm, cx);
        let color_by = {
            let vm = vm.clone();
            let names: Vec<SharedString> = ColorBy::ALL.iter().map(|c| SharedString::from(c.name())).collect();
            let sel = ColorBy::ALL.iter().position(|c| *c == v.color_by);
            MenuSelect::new("color-by", names, sel, move |i, _, cx| {
                vm.update(cx, |vm, cx| vm.set_color_by(ColorBy::ALL[i], cx))
            })
        };

        let source = sources.as_ref().map(|ss| {
            let names: Vec<SharedString> = ss.entries().iter().map(|e| e.summary().into()).collect();
            let ids: Vec<String> = ss.entries().iter().map(|e| e.id.clone()).collect();
            let selected = ids.iter().position(|id| *id == v.source);
            let vm = vm.clone();
            MenuSelect::new("view-source", names, selected, move |i, _, cx| {
                let id = ids[i].clone();
                vm.update(cx, |vm, cx| vm.set_source(&id, cx));
            })
        });

        let stepper = |id: &'static str,
                       value: String,
                       tip_down: &'static str,
                       tip_up: &'static str,
                       down: Rc<dyn Fn(&mut App)>,
                       up: Rc<dyn Fn(&mut App)>| {
            h_flex()
                .gap_1()
                .child(
                    icon_button(SharedString::from(format!("{id}-down")), IconName::Minus, tip_down)
                        .on_click(move |_, _, cx| down(cx)),
                )
                .child(div().min_w(px(64.)).flex().justify_center().text_sm().child(value))
                .child(
                    icon_button(SharedString::from(format!("{id}-up")), IconName::Plus, tip_up)
                        .on_click(move |_, _, cx| up(cx)),
                )
        };
        // Channels: compact page/range controls (replaces the 3-stepper Start / End / Step wall)
        let total = sources.as_ref().map_or(0, |ss| ss.entry(&v.source).channels);
        let drawn: Vec<usize> = v.drawn_channels().to_vec();
        let (start, end, step, is_slice) = slice_of(&drawn, total);
        let apply = {
            let vm = vm.clone();
            Rc::new(move |cx: &mut App, start: usize, end: usize, step: usize| {
                let (start, end) = (start.clamp(1, total.max(1)), end.clamp(1, total.max(1)));
                let (start, end) = (start.min(end), end.max(start));
                let step = step.clamp(1, (end - start + 1).max(1));
                let channels: Vec<usize> = (start - 1..end).step_by(step).collect();
                let n = channels.len();
                vm.update(cx, |vm, cx| {
                    vm.set_selection(channels, cx);
                    vm.set_lanes(n, cx);
                })
            })
        };
        let shown = drawn.len();
        let page_len = shown.max(1);
        let summary = format!(
            "Ch {start}–{end} · {shown} of {total}{}",
            match (is_slice, step) {
                (false, _) => " · custom".to_string(),
                (true, 1) => String::new(),
                (true, s) => format!(" · every {s}"),
            }
        );
        let page_prev = {
            let a = apply.clone();
            icon_button("range-prev", IconName::ChevronLeft, "Previous channels")
                .xsmall()
                .disabled(start <= 1)
                .on_click(move |_, _, cx| {
                    let s0 = start.saturating_sub(page_len).max(1);
                    let e0 = (s0 + page_len - 1).min(total.max(1));
                    a(cx, s0, e0, step);
                })
        };
        let page_next = {
            let a = apply.clone();
            icon_button("range-next", IconName::ChevronRight, "Next channels").xsmall().disabled(end >= total).on_click(
                move |_, _, cx| {
                    let e0 = (end + page_len).min(total.max(1));
                    let s0 = e0.saturating_sub(page_len - 1).max(1);
                    a(cx, s0, e0, step);
                },
            )
        };
        let range_head = h_flex()
            .w_full()
            .gap_1()
            .items_center()
            .child(div().flex_1().min_w_0().truncate().text_sm().child(summary))
            .child(page_prev)
            .child(page_next);
        // Quick count chips (M3 tonal/filled pills, zero colored edges)
        let mut count_chips = h_flex().gap_1().flex_wrap();
        for &n in &[4usize, 8, 16, 32] {
            if n < total {
                let a = apply.clone();
                let active = is_slice && step == 1 && shown == n;
                count_chips = count_chips.child(
                    Button::new(SharedString::from(format!("range-n-{n}")))
                        .xsmall()
                        .label(n.to_string())
                        .tooltip(format!("Show {n} channels at once"))
                        .map(|b| if active { b.primary() } else { b.ghost() })
                        .on_click(move |_, _, cx| {
                            let s0 = start.min(total.saturating_sub(n) + 1).max(1);
                            let e0 = (s0 + n - 1).min(total);
                            a(cx, s0, e0, 1);
                        }),
                );
            }
        }
        {
            let a = apply.clone();
            let active = total > 0 && (start, end, step, is_slice) == (1, total, 1, true);
            count_chips = count_chips.child(
                Button::new("range-all")
                    .xsmall()
                    .label("All")
                    .tooltip("Show every channel of the source")
                    .map(|b| if active { b.primary() } else { b.ghost() })
                    .disabled(total == 0)
                    .on_click(move |_, _, cx| a(cx, 1, total, 1)),
            );
        }
        let step_row = {
            let (a1, a2) = (apply.clone(), apply.clone());
            stepper(
                "range-step",
                step.to_string(),
                "Smaller step",
                "Larger step (show every Nth channel)",
                Rc::new(move |cx| a1(cx, start, end, step.saturating_sub(1).max(1))),
                Rc::new(move |cx| a2(cx, start, end, (step + 1).min(total.max(1)))),
            )
        };
        let gain_row = {
            let (a, b) = (vm.clone(), vm.clone());
            stepper(
                "gain",
                v.gain_label(),
                "Lower gain ([ or Alt+wheel on the view)",
                "Higher gain (] or Alt+wheel on the view)",
                Rc::new(move |cx| a.update(cx, |vm, cx| vm.zoom_gain(0.75, cx))),
                Rc::new(move |cx| b.update(cx, |vm, cx| vm.zoom_gain(1.0 / 0.75, cx))),
            )
        };
        let auto = {
            let vm = vm.clone();
            Switch::new("auto-scale")
                .checked(v.auto_scale)
                .label("Fit amplitude to what is shown")
                .on_click(move |on, _, cx| vm.update(cx, |vm, cx| vm.set_auto_scale(*on, cx)))
        };
        let dc = {
            let vm = vm.clone();
            Switch::new("remove-dc")
                .checked(v.remove_dc)
                .label("Remove DC offset")
                .on_click(move |on, _, cx| vm.update(cx, |vm, cx| vm.set_remove_dc(*on, cx)))
        };
        let tick_w_row = {
            let (a, b) = (vm.clone(), vm.clone());
            let cur = v.raster_tick_w;
            stepper(
                "raster-tick-w",
                format!("{cur:.1} px"),
                "Narrower raster ticks",
                "Wider raster ticks",
                Rc::new(move |cx| a.update(cx, |vm, cx| vm.set_raster_tick_w(cur - 0.5, cx))),
                Rc::new(move |cx| b.update(cx, |vm, cx| vm.set_raster_tick_w(cur + 0.5, cx))),
            )
        };
        let tick_h_row = {
            let (a, b) = (vm.clone(), vm.clone());
            let cur = v.raster_tick_h;
            stepper(
                "raster-tick-h",
                format!("{:.0}%", cur * 100.0),
                "Shorter raster ticks",
                "Taller raster ticks",
                Rc::new(move |cx| a.update(cx, |vm, cx| vm.set_raster_tick_h(cur - 0.1, cx))),
                Rc::new(move |cx| b.update(cx, |vm, cx| vm.set_raster_tick_h(cur + 0.1, cx))),
            )
        };

        // Compact 1-line source metadata summary instead of 4 tall rows
        let compact_facts = sources.as_ref().map(|ss| {
            let e = ss.entry(&v.source);
            let line = format!(
                "{} ch · {:.1} kHz · {} · {}",
                e.channels,
                e.sample_rate.rate_hz() / 1e3,
                crate::data::store::duration(e.duration_sec()),
                e.format.name()
            );
            div().text_xs().text_color(muted).truncate().child(line)
        });
        let raw_processed = show_raw_processed_buttons("insp-show", vm.read(cx).store(), cx);
        let mut out = vec![
            Section::new("Source").children(source).children(compact_facts).into_any_element(),
            // View (renamed from Layer) sits directly below Source, with Processed | Raw toggle
            Section::new("View")
                .child(kind)
                .children(raw_processed)
                .when(traces, |d| d.child(row("Colour", color_by)))
                .into_any_element(),
            Section::new("Channels")
                .when(v.kind != TimeViewKind::Raster, |s| {
                    s.child(range_head).child(count_chips).when(total > 8, |s| s.child(row("Step", step_row)))
                })
                .when(v.kind == TimeViewKind::Raster, |s| s.child(row("Shown", div().text_sm().child(v.range_label()))))
                .into_any_element(),
        ];
        if v.kind == TimeViewKind::Raster {
            out.push(
                Section::new("Raster ticks")
                    .child(row("Width", tick_w_row))
                    .child(row("Height", tick_h_row))
                    .into_any_element(),
            );
        }
        if traces {
            out.push(Section::new("Traces").child(row("Gain", gain_row)).into_any_element());
        }
        out.push(Section::new("Scaling").child(auto).child(dc).into_any_element());
        out
    }
}

/// The selection as a slice of the source's `total` channels: (start, end, step) 1-based with the
/// end included, and whether it is one (an even step through ascending channels).
fn slice_of(selection: &[usize], total: usize) -> (usize, usize, usize, bool) {
    match selection {
        [] => (1, total.max(1), 1, false),
        [one] => (one + 1, one + 1, 1, true),
        [first, second, ..] => {
            let last = *selection.last().expect("not empty");
            let step = second.saturating_sub(*first);
            let even = step > 0 && selection.windows(2).all(|w| w[1] == w[0] + step);
            if even { (first + 1, last + 1, step, true) } else { (first + 1, last + 1, 1, false) }
        }
    }
}

/// What a source is: channels, rate, length, how it is stored.
pub fn source_facts(e: &dspk::io::SourceEntry, muted: gpui_kit::Hsla) -> gpui_kit::Div {
    let fact = |k: &'static str, v: String| {
        h_flex()
            .gap_2()
            .child(div().w(px(84.)).text_xs().text_color(muted).child(k))
            .child(div().flex_1().min_w_0().truncate().text_xs().child(v))
    };
    v_flex()
        .gap_0p5()
        .child(fact("Channels", e.channels.to_string()))
        .child(fact("Rate", format!("{} Hz", e.sample_rate.rate_hz())))
        .child(fact("Length", format!("{} ({} samples)", crate::data::store::duration(e.duration_sec()), e.samples)))
        .child(fact("Stored as", format!("{} · {}", e.format.name(), e.unit.symbol())))
}

/// The open recording's default source.
fn s_sources_default(store: &Entity<Store>, cx: &App) -> Option<std::sync::Arc<crate::data::recording::Dataset>> {
    Some(store.read(cx).sources()?.default_dataset())
}

// ----------------------------------------------------------------------------
// Timeline
// ----------------------------------------------------------------------------

/// Pixels of a window-box edge that resize instead of move.
const EDGE: f32 = 6.;
const SPEEDS: [f64; 5] = [0.25, 0.5, 1.0, 2.0, 4.0];

#[derive(Debug, Clone, Copy)]
enum TrackDrag {
    /// Moving the window box: seconds between its start and the pointer.
    Window {
        grab: f64,
    },
    Edge {
        left: bool,
    },
    Scrub,
    /// Marking an area (an epoch to be): where the drag began.
    Mark {
        from: f64,
    },
    /// Moving an edge of the marked area.
    MarkEdge {
        left: bool,
    },
}

/// What a right-click on the track was on.
#[derive(Debug, Clone)]
enum TrackHit {
    Marked(f64, f64),
    Epoch(dspk_session::epoch::EpochDoc),
    Nothing,
}

pub struct TimelinePanel {
    store: Entity<Store>,
    dock: DockToggle,
    /// Activity per overview column (and the width it was computed for); kept visible while a
    /// throttled refresh updates it.
    activity: Option<(usize, Rc<Vec<f32>>)>,
    activity_dirty: bool,
    activity_in_flight: bool,
    last_activity_at: Option<web_time::Instant>,
    activity_raw_done: u64,
    focus: FocusHandle,
    track: Rc<Cell<Bounds<Pixels>>>,
    drag: Option<TrackDrag>,
    /// The marked area (s), until saved as an epoch or cleared; a plain drag marks while on.
    marked: Option<(f64, f64)>,
    marking: bool,
    hit: Rc<std::cell::RefCell<TrackHit>>,
    _sub: Subscription,
}

side_panel!(TimelinePanel, "dspk-app.timeline", "Timeline");

impl TimelinePanel {
    pub fn new(store: Entity<Store>, dock: DockToggle, cx: &mut Context<Self>) -> Self {
        let sub = cx.subscribe(&store, |this, store, e: &AppEvent, cx| {
            match e {
                AppEvent::RecordingChanged | AppEvent::PaletteChanged => {
                    this.activity = None;
                    this.activity_dirty = true;
                    this.last_activity_at = None;
                    this.activity_raw_done = 0;
                }
                AppEvent::PyramidProgress(_) => {
                    // Only refresh raw activity when the default raw dataset's pyramid advances,
                    // not on derived processed pyramid pages; keep existing bars visible meanwhile.
                    let raw_done = s_sources_default(&store, cx).map(|ds| ds.signal().progress().done);
                    if raw_done.is_some_and(|d| d != this.activity_raw_done) {
                        this.activity_dirty = true;
                    }
                }
                _ => {}
            }
            if matches!(
                e,
                AppEvent::WindowMoved
                    | AppEvent::PlaybackChanged
                    | AppEvent::RecordingChanged
                    | AppEvent::PyramidProgress(_)
                    | AppEvent::PaletteChanged
            ) {
                cx.notify();
            }
        });
        Self {
            store,
            dock,
            activity: None,
            activity_dirty: true,
            activity_in_flight: false,
            last_activity_at: None,
            activity_raw_done: 0,
            focus: cx.focus_handle(),
            track: Rc::new(Cell::new(Bounds::default())),
            drag: None,
            marked: None,
            marking: false,
            hit: Rc::new(std::cell::RefCell::new(TrackHit::Nothing)),
            _sub: sub,
        }
    }

    /// Time under `x` of the track.
    fn time_at(&self, x: Pixels, cx: &App) -> f64 {
        let b = self.track.get();
        let w = b.size.width.as_f32().max(1.0);
        (((x - b.origin.x).as_f32() / w).clamp(0.0, 1.0) as f64) * self.store.read(cx).timeline.total_duration_sec
    }

    fn on_down(&mut self, e: &MouseDownEvent, _: &mut Window, cx: &mut Context<Self>) {
        let b = self.track.get();
        if !b.contains(&e.position) {
            return;
        }
        let tl = self.store.read(cx).timeline.clone();
        let total = tl.total_duration_sec.max(1e-9);
        let w = b.size.width.as_f32();
        let x = (e.position.x - b.origin.x).as_f32();
        let (x0, x1) = (
            (tl.window_start_sec / total) as f32 * w,
            ((tl.window_start_sec + tl.visible_window_sec) / total) as f32 * w,
        );
        let t = self.time_at(e.position.x, cx);
        // The marked area's edges, then a new mark (Shift+drag, or Mark on)
        if let Some((m0, m1)) = self.marked {
            let (mx0, mx1) = ((m0 / total) as f32 * w, (m1 / total) as f32 * w);
            if (x - mx0).abs() <= EDGE || (x - mx1).abs() <= EDGE {
                self.drag = Some(TrackDrag::MarkEdge { left: (x - mx0).abs() <= (x - mx1).abs() });
                cx.stop_propagation();
                return;
            }
        }
        if e.modifiers.shift || self.marking {
            self.marked = Some((t, t));
            self.drag = Some(TrackDrag::Mark { from: t });
            cx.stop_propagation();
            cx.notify();
            return;
        }
        self.drag = Some(if (x - x0).abs() <= EDGE {
            TrackDrag::Edge { left: true }
        } else if (x - x1).abs() <= EDGE {
            TrackDrag::Edge { left: false }
        } else if x > x0 && x < x1 {
            TrackDrag::Window { grab: t - tl.window_start_sec }
        } else {
            self.store.update(cx, |s, cx| s.scrub_to(t, cx));
            TrackDrag::Scrub
        });
        cx.stop_propagation();
    }

    fn on_move(&mut self, e: &MouseMoveEvent, _: &mut Window, cx: &mut Context<Self>) {
        let Some(drag) = self.drag else { return };
        if e.pressed_button != Some(MouseButton::Left) {
            self.drag = None;
            return;
        }
        let t = self.time_at(e.position.x, cx);
        match drag {
            TrackDrag::Mark { from } => {
                self.marked = Some((from.min(t), from.max(t)));
                cx.notify();
                return;
            }
            TrackDrag::MarkEdge { left } => {
                if let Some((a, b)) = self.marked {
                    self.marked = Some(if left { (t.min(b), b) } else { (a, t.max(a)) });
                }
                cx.notify();
                return;
            }
            _ => {}
        }
        self.store.update(cx, |s, cx| {
            let (a, span) = (s.timeline.window_start_sec, s.timeline.visible_window_sec);
            match drag {
                TrackDrag::Window { grab } => s.set_window(t - grab, t - grab + span, cx),
                TrackDrag::Edge { left: true } => s.set_window(t.min(a + span - 0.005), a + span, cx),
                TrackDrag::Edge { left: false } => s.set_window(a, t.max(a + 0.005), cx),
                TrackDrag::Scrub => s.scrub_to(t, cx),
                TrackDrag::Mark { .. } | TrackDrag::MarkEdge { .. } => {}
            }
        });
    }

    fn on_up(&mut self, _: &MouseUpEvent, _: &mut Window, cx: &mut Context<Self>) {
        if matches!(self.drag, Some(TrackDrag::Mark { .. })) && self.marked.is_some_and(|(a, b)| b - a < 1e-4) {
            self.marked = None;
            cx.notify();
        }
        self.drag = None;
    }

    /// What a right-click at `x` is on (read by the track's menu).
    fn on_right(&mut self, e: &MouseDownEvent, _: &mut Window, cx: &mut Context<Self>) {
        let t = self.time_at(e.position.x, cx);
        let s = self.store.read(cx);
        let open = s.recording.as_ref().and_then(|r| r.path.clone());
        let hit = match self.marked {
            Some((a, b)) if t >= a && t <= b => TrackHit::Marked(a, b),
            _ => s
                .doc
                .epochs
                .iter()
                .find(|ep| Some(&ep.recording) == open.as_ref() && t >= ep.start_sec && t <= ep.end_sec)
                .cloned()
                .map_or(TrackHit::Nothing, TrackHit::Epoch),
        };
        *self.hit.borrow_mut() = hit;
    }
}

/// The overview's state beside the time readout: a small bar and "Overview 19 % · 2 min left"
/// while it builds (the bar and the words say it, not the colour alone), "Overview ready" for a
/// few seconds after; hovering explains it.
fn overview_status(s: &Store, cx: &App) -> Option<gpui_kit::AnyElement> {
    let label = s.pyramid_label()?;
    let t = cx.theme();
    let (accent, track, muted) = (t.primary, t.border, t.muted_foreground);
    let detail = s.pyramid_detail();
    let bar = s.pyramid_status().map(|(fraction, _)| {
        div()
            .w(px(48.))
            .h(px(4.))
            .rounded_full()
            .bg(track)
            .overflow_hidden()
            .child(div().h_full().w(relative(fraction as f32)).bg(accent))
    });
    let ready = bar.is_none();
    let el = h_flex()
        .id("building-overview")
        .gap_1p5()
        .items_center()
        .children(bar)
        .children(ready.then(|| Icon::new(IconName::Check).xsmall().text_color(muted)))
        .child(div().text_xs().text_color(if ready { muted } else { t.foreground }).whitespace_nowrap().child(label));
    Some(match detail {
        Some(text) => el
            .tooltip(move |w, cx| gpui_kit::component::tooltip::Tooltip::new(text.clone()).build(w, cx))
            .into_any_element(),
        None => el.into_any_element(),
    })
}

impl TimelinePanel {
    /// The time readout, also visible while the timeline is folded down to its header.
    fn header_extra(&self, cx: &App) -> Option<gpui_kit::AnyElement> {
        let s = self.store.read(cx);
        let muted = cx.theme().muted_foreground;
        Some(
            h_flex()
                .gap_3()
                .child(div().text_xs().text_color(muted).child(s.timeline.format_time_readout()))
                .children(overview_status(s, cx))
                .into_any_element(),
        )
    }

    fn body(&mut self, _: &mut Window, cx: &mut Context<Self>) -> gpui_kit::AnyElement {
        let s = self.store.read(cx);
        let tl = s.timeline.clone();
        let open = s.recording.is_some();
        let t = cx.theme();
        let (muted, border, accent, fg) = (t.muted_foreground, t.border, t.primary, t.foreground);
        let store = self.store.clone();
        let act = move |f: fn(&mut Store, &mut Context<Store>)| {
            let store = store.clone();
            move |_: &gpui_kit::ClickEvent, _: &mut Window, cx: &mut App| store.update(cx, f)
        };
        use gpui_kit::assets::IconName as Lucide;
        let speed_ix = SPEEDS.iter().position(|v| (*v - tl.playback_speed).abs() < 1e-9);
        let speed = {
            let store = self.store.clone();
            MenuSelect::new(
                "speed",
                SPEEDS.iter().map(|v| SharedString::from(format!("{v}×"))).collect(),
                speed_ix,
                move |i, _, cx| store.update(cx, |s, cx| s.set_speed(SPEEDS[i], cx)),
            )
        };
        let transport = h_flex()
            .gap_0p5()
            .child(
                icon_button("jump-start", Lucide::SkipBack, "Start of the recording (Home)")
                    .on_click(act(Store::jump_to_start)),
            )
            .child(icon_button("step-back", Lucide::StepBack, "Step back").on_click(act(|s, cx| s.step(false, cx))))
            .child(
                Button::new("play")
                    .small()
                    .primary()
                    .icon(if tl.is_playing { IconName::Pause } else { IconName::Play })
                    .tooltip(if tl.is_playing { "Pause (Space)" } else { "Play (Space)" })
                    .on_click(act(Store::toggle_play)),
            )
            .child(
                icon_button("step-forward", Lucide::StepForward, "Step forward")
                    .on_click(act(|s, cx| s.step(true, cx))),
            )
            .child(
                icon_button("jump-end", Lucide::SkipForward, "End of the recording (End)")
                    .on_click(act(Store::jump_to_end)),
            )
            .child(
                icon_button(
                    "loop",
                    Lucide::Repeat,
                    if tl.loop_playback { "Looping: on (L)" } else { "Looping: off (L)" },
                )
                .selected(tl.loop_playback)
                .on_click(act(Store::toggle_loop)),
            )
            .child(speed)
            .children(s.live.as_ref().map(|live| {
                let following = live.follow;
                Button::new("live-follow")
                    .small()
                    .map(|b| if following { b.primary() } else { b.outline() })
                    .label(if following { "● Live" } else { "● Return to live" })
                    .tooltip(if following {
                        format!("Following {}: scroll back any time, the run goes on", live.label)
                    } else {
                        format!("Back to the newest data of {} and follow it", live.label)
                    })
                    .on_click(act(Store::follow_live))
            }))
            .child({
                let marking = self.marking;
                Button::new("mark-epoch")
                    .small()
                    .ghost()
                    .icon(Icon::new(Lucide::ChartGantt))
                    .label("Mark")
                    .selected(marking)
                    .tooltip("Mark an epoch: drag on the track (or Shift+drag any time), then right-click it → Save")
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.marking = !this.marking;
                        cx.notify();
                    }))
            });
        // Epochs of the open recording, and the marked area (fractions of the track)
        let open_path = s.recording.as_ref().and_then(|r| r.path.clone());
        let epoch_bands: Vec<(f32, f32, gpui_kit::Hsla, String)> = s
            .doc
            .epochs
            .iter()
            .filter(|e| Some(&e.recording) == open_path.as_ref())
            .map(|e| {
                (
                    ((e.start_sec / tl.total_duration_sec.max(1e-9)) as f32),
                    (((e.end_sec - e.start_sec) / tl.total_duration_sec.max(1e-9)) as f32),
                    super::timeline_tab::epoch_color(&e.kind),
                    e.name.clone(),
                )
            })
            .collect();
        let marked = self.marked.map(|(a, b)| {
            (((a / tl.total_duration_sec.max(1e-9)) as f32), (((b - a) / tl.total_duration_sec.max(1e-9)) as f32))
        });
        // Activity of the whole recording behind the window box (columns of ~2 px), throttled while
        // the raw pyramid builds so derived pyramid ticks never thrash the background thread or
        // flicker existing bars.
        let columns = (self.track.get().size.width.as_f32() / 2.0).round().max(1.0) as usize;
        let raw_pyramid_complete = self.store.read(cx).pyramid_status().is_none();
        let need_refresh = self.activity.as_ref().is_none_or(|(w, _)| *w != columns)
            || (self.activity_dirty
                && self.last_activity_at.is_none_or(|t| t.elapsed().as_secs_f64() >= 1.0 || raw_pyramid_complete));
        if need_refresh && !self.activity_in_flight {
            self.activity_in_flight = true;
            self.activity_dirty = false;
            self.last_activity_at = Some(web_time::Instant::now());
            let kept = self.activity.take().map(|(_, v)| v).unwrap_or_default();
            self.activity = Some((columns, kept));
            if let Some(ds) = s_sources_default(&self.store, cx) {
                let done_before = ds.signal().progress().done;
                cx.spawn(async move |this, cx| {
                    let values = cx
                        .background_spawn(async move { crate::data::recording::dataset::activity(&ds, columns) })
                        .await;
                    let _ = this.update(cx, |panel, cx| {
                        panel.activity_in_flight = false;
                        if panel.activity.as_ref().is_some_and(|(w, _)| *w == columns) {
                            panel.activity = Some((columns, Rc::new(values)));
                            panel.activity_raw_done = done_before;
                            if s_sources_default(&panel.store, cx)
                                .is_some_and(|d| d.signal().progress().done != done_before)
                            {
                                panel.activity_dirty = true;
                            }
                            cx.notify();
                        }
                    });
                })
                .detach();
            } else {
                self.activity_in_flight = false;
            }
        }
        let activity = self.activity.as_ref().map(|(_, v)| v.clone()).unwrap_or_default();
        // While the overview builds: which parts are built, as a band along the track's foot
        let built = self.store.read(cx).pyramid_built((columns / 2).max(1));
        let palette = self.store.read(cx).palette();
        let bar = color(palette.text).opacity(0.55);

        let total = tl.total_duration_sec.max(1e-9);
        let (a, b) =
            ((tl.window_start_sec / total) as f32, ((tl.window_start_sec + tl.visible_window_sec) / total) as f32);
        let p = (tl.current_time_sec / total) as f32;
        let cell = self.track.clone();
        let track = div()
            .id("overview")
            .h(px(30.))
            .w_full()
            .relative()
            .rounded_md()
            .border_1()
            .border_color(border)
            .bg(color(self.store.read(cx).palette().background))
            .overflow_hidden()
            .cursor(CursorStyle::PointingHand)
            .on_mouse_down(MouseButton::Left, cx.listener(Self::on_down))
            .on_mouse_move(cx.listener(Self::on_move))
            .on_mouse_up(MouseButton::Left, cx.listener(Self::on_up))
            .child(
                canvas(
                    move |bounds, _, _| cell.set(bounds),
                    move |bounds, _, window, _| {
                        let n = activity.len();
                        if n == 0 {
                            return;
                        }
                        let w = bounds.size.width / n as f32;
                        for (i, v) in activity.iter().enumerate() {
                            if !v.is_finite() || *v <= 0.0 {
                                continue;
                            }
                            let h = bounds.size.height * v.min(1.0);
                            let origin = gpui_kit::point(
                                bounds.origin.x + w * i as f32,
                                bounds.origin.y + bounds.size.height - h,
                            );
                            window.paint_quad(gpui_kit::fill(Bounds { origin, size: gpui_kit::size(w, h) }, bar));
                        }
                    },
                )
                .absolute()
                .size_full(),
            )
            .children(built.map(|built| {
                let (have, missing) = (accent.opacity(0.85), border);
                canvas(
                    |_, _, _| {},
                    move |bounds, _, window, _| {
                        let n = built.len().max(1);
                        let (w, h) = (bounds.size.width / n as f32, px(3.));
                        let y = bounds.origin.y + bounds.size.height - h;
                        for (i, b) in built.iter().enumerate() {
                            let origin = gpui_kit::point(bounds.origin.x + w * i as f32, y);
                            window.paint_quad(gpui_kit::fill(
                                Bounds { origin, size: gpui_kit::size(w, h) },
                                if *b { have } else { missing },
                            ));
                        }
                    },
                )
                .absolute()
                .size_full()
            }))
            .child(
                div()
                    .id("overview-window")
                    .absolute()
                    .top_0()
                    .bottom_0()
                    .left(relative(a))
                    .w(relative((b - a).max(0.004)))
                    .min_w(px(6.))
                    .rounded_sm()
                    .bg(accent.opacity(0.28))
                    .cursor(CursorStyle::ResizeLeftRight)
                    .overflow_hidden()
                    .flex()
                    .items_center()
                    .justify_center()
                    .text_xs()
                    .text_color(fg)
                    .child(crate::data::store::duration(tl.visible_window_sec)),
            )
            .children(epoch_bands.into_iter().map(|(a, w, c, name)| {
                div()
                    .absolute()
                    .top_0()
                    .bottom_0()
                    .left(relative(a))
                    .w(relative(w.max(0.002)))
                    .rounded_sm()
                    .bg(c.opacity(0.24))
                    .overflow_hidden()
                    .px_1()
                    .text_xs()
                    .text_color(fg)
                    .child(name)
            }))
            .children(marked.map(|(a, w)| {
                div()
                    .id("marked-area")
                    .absolute()
                    .top_0()
                    .bottom_0()
                    .left(relative(a))
                    .w(relative(w.max(0.002)))
                    .bg(accent.opacity(0.18))
                    .border_x_2()
                    .border_color(fg)
                    .cursor(CursorStyle::ResizeLeftRight)
            }))
            .child(
                div()
                    .absolute()
                    .top_0()
                    .bottom_0()
                    .left(relative(p))
                    .w(px(2.))
                    .bg(color(self.store.read(cx).palette().playhead)),
            )
            .on_mouse_down(MouseButton::Right, cx.listener(Self::on_right))
            .context_menu({
                let (hit, store, me) = (self.hit.clone(), self.store.clone(), cx.entity().downgrade());
                move |m: PopupMenu, _, _| match hit.borrow().clone() {
                    TrackHit::Marked(a, b) => {
                        let (store, me, me2) = (store.clone(), me.clone(), me.clone());
                        m.item(PopupMenuItem::new("Save as epoch…").on_click(move |_, _, cx| {
                            store.update(cx, |s, cx| {
                                if let Some(path) = s.recording.as_ref().and_then(|r| r.path.clone()) {
                                    let epoch = dspk_session::epoch::EpochDoc {
                                        id: String::new(),
                                        recording: path,
                                        name: String::new(),
                                        kind: "stimulus".into(),
                                        start_sec: a,
                                        end_sec: b,
                                        notes: String::new(),
                                    };
                                    s.open_floating(crate::data::store::Floating::Epoch(epoch), cx);
                                }
                            });
                            let _ = me.update(cx, |p, cx| {
                                p.marked = None;
                                cx.notify();
                            });
                        }))
                        .item(PopupMenuItem::new("Clear the mark").on_click(
                            move |_, _, cx| {
                                let _ = me2.update(cx, |p, cx| {
                                    p.marked = None;
                                    cx.notify();
                                });
                            },
                        ))
                    }
                    TrackHit::Epoch(e) => {
                        let (store, store2, e2) = (store.clone(), store.clone(), e.clone());
                        m.label(e.name.clone())
                            .item(PopupMenuItem::new("Edit…").on_click(move |_, _, cx| {
                                store.update(cx, |s, cx| {
                                    s.open_floating(crate::data::store::Floating::Epoch(e.clone()), cx)
                                })
                            }))
                            .item(PopupMenuItem::new("Delete").on_click(move |_, _, cx| {
                                let _ = store2.update(cx, |s, cx| {
                                    s.execute(
                                        dspk_session::command::SessionCommand::RemoveEpoch { id: e2.id.clone() },
                                        cx,
                                    )
                                });
                            }))
                    }
                    TrackHit::Nothing => {
                        let store = store.clone();
                        m.item(
                            PopupMenuItem::new("New epoch from the visible window…")
                                .on_click(move |_, _, cx| super::timeline_tab::new_epoch(&store, cx)),
                        )
                    }
                }
            });
        let ruler =
            h_flex().justify_between().children((0..=4).map(|q| {
                div().text_xs().text_color(muted).child(crate::data::store::duration(total * q as f64 / 4.0))
            }));

        v_flex()
            .id("timeline-panel")
            .test_support()
            .size_full()
            .gap_1p5()
            .px_3()
            .py_2()
            .when(!open, |d| d.opacity(0.5))
            .child(h_flex().gap_3().child(transport))
            .child(track)
            .child(ruler)
            .into_any_element()
    }
}
