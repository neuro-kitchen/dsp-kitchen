//! The Explore workspace, laid out as Zed / VS Code: the time views in the centre (a dock: tabs
//! and splits the user rearranges by dragging tabs); an icon bar at each side edge that shows
//! one panel at a time on that side (left: Channels or Timeline; right: the Inspector or
//! Processing), clicking the shown panel's icon hides the side; the
//! Timeline fixed at the bottom (minimised to its header, never shared).

use std::collections::HashMap;
use std::rc::Rc;

use gpui_kit::TestSupportExt as _;
use gpui_kit::base::Placement;
use gpui_kit::base::dock::{DockArea, DockLayout, DockPlacement, InsertTarget};
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::dock::{DockSkin, panel_handle};
use gpui_kit::component::{ActiveTheme as _, Icon, IconName, Selectable as _, Sizable as _, h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    AnyView, App, AppContext as _, Context, DragMoveEvent, Entity, InteractiveElement as _, IntoElement,
    ParentElement as _, Render, SharedString, StatefulInteractiveElement as _, Styled as _, Subscription, WeakEntity,
    Window, div, px,
};

use crate::data::store::{AppEvent, Store};
use crate::screens::explore::trace::renderer::TimeViewKind;
use crate::screens::explore::trace::view::ViewId;
use crate::screens::explore::{ExploreEvent, ExploreVm, TraceVm};
use crate::ui::theme::{self, color};
use crate::ui::widgets::{HEADER_HEIGHT, PaneResize, PaneSide, follow_pane_drag, pane, pane_edge};

#[cfg(not(target_family = "wasm"))]
use super::components::conflict_bar::conflict_bar;
use super::components::convert_banner::{convert_banner, convert_dialog};
use super::components::inspector::InspectorPanel;
use super::components::panels::{ChannelsPanel, DockToggle, TimelinePanel};
use super::components::processing::ProcessingPanel;
use super::components::timeline_tab::TimelineTab;
use super::trace::trace_panel::TracePanel;

mod add_dialog;
#[cfg(not(target_family = "wasm"))]
mod videos;

pub use add_dialog::Arrangement;

/// Widths of the side panels and their icon bars, and the open timeline's height (logical px).
const LEFT_W: f32 = 264.;
const RIGHT_W: f32 = 328.;
const RAIL_W: f32 = 40.;
const TIMELINE_H: f32 = 136.;

/// The panel shown on the right of Explore (Sorting belongs in its own workspace).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RightPanel {
    /// The selected view's display (source, view type, channels, scaling) or recording metadata.
    Inspector,
    /// The active view's GPU processing chain, parameters and output.
    Processing,
}

impl RightPanel {
    fn key(self) -> String {
        match self {
            Self::Inspector => "inspector".into(),
            Self::Processing => "processing".into(),
        }
    }

    fn from_key(key: &str) -> Self {
        match key {
            "processing" => Self::Processing,
            _ => Self::Inspector,
        }
    }
}

pub struct ExploreView {
    pub vm: Entity<ExploreVm>,
    /// The centre: the time views.
    pub dock: Entity<DockArea>,
    pub panels: HashMap<ViewId, Entity<TracePanel>>,
    store: Entity<Store>,
    channels: Entity<ChannelsPanel>,
    timeline_tab: Entity<TimelineTab>,
    /// The left side shows the timeline tab (else Channels).
    left_timeline: bool,
    inspector: Entity<InspectorPanel>,
    processing: Entity<ProcessingPanel>,
    timeline: Entity<TimelinePanel>,
    left_open: bool,
    /// The right panel shown, and the last one (an icon click on a hidden side shows it again).
    right: Option<RightPanel>,
    last_right: RightPanel,
    timeline_open: bool,
    /// "Add view or container" is open over the views; its keyboard focus and highlighted row.
    add_dialog: bool,
    dialog_focus: gpui_kit::FocusHandle,
    dialog_cursor: usize,
    /// The open recording's videos, beside the views.
    #[cfg(not(target_family = "wasm"))]
    videos: videos::Videos,
    _subs: Vec<Subscription>,
}

/// Opens / closes one side of `explore` (the panels' hide buttons).
fn toggle_of(explore: WeakEntity<ExploreView>, placement: DockPlacement) -> DockToggle {
    let e = explore.clone();
    DockToggle {
        placement,
        open: Rc::new(move |cx: &App| e.upgrade().is_some_and(|e| e.read(cx).is_side_open(placement))),
        toggle: Rc::new(move |window: &mut Window, cx: &mut App| {
            let _ = explore.update(cx, |e, cx| e.toggle_dock(placement, window, cx));
        }),
    }
}

impl ExploreView {
    pub fn new(store: Entity<Store>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let vm = cx.new(|cx| ExploreVm::new(store.clone(), cx));
        let mut skin = None;
        let dock = cx.new(|cx| {
            let s = DockSkin::new(cx);
            skin = Some(s.clone());
            DockArea::new("explore", Some(1), window, cx).with_renderer(s)
        });
        if let Some(skin) = skin {
            skin.set_toggle_button_visible(false, cx);
        }
        let me = cx.weak_entity();
        let channels =
            cx.new(|cx| ChannelsPanel::new(vm.clone(), toggle_of(me.clone(), DockPlacement::Left), window, cx));
        let timeline_tab = cx.new(|cx| TimelineTab::new(vm.clone(), toggle_of(me.clone(), DockPlacement::Left), cx));
        let inspector = cx.new(|cx| InspectorPanel::new(vm.clone(), toggle_of(me.clone(), DockPlacement::Right), cx));
        let processing = cx.new(|cx| ProcessingPanel::new(vm.clone(), toggle_of(me.clone(), DockPlacement::Right), cx));
        let timeline = cx.new(|cx| TimelinePanel::new(store.clone(), toggle_of(me.clone(), DockPlacement::Bottom), cx));
        let saved = store.read(cx).session.explore.clone();
        let last_right = RightPanel::from_key(&saved.right_panel);
        let sub = cx.subscribe_in(&vm, window, |this, _, event, window, cx| match event {
            ExploreEvent::Reset(views) => {
                this.reset(views.clone(), window, cx);
                // The views laid out anew: the videos again beside them
                #[cfg(not(target_family = "wasm"))]
                this.sync_videos(window, cx);
            }
            ExploreEvent::Added { vm, below } => this.add(vm.clone(), *below, window, cx),
            ExploreEvent::Focus => {}
            ExploreEvent::Close(id) => {
                if let Some(panel) = this.panels.remove(id) {
                    this.dock.update(cx, |d, cx| d.remove_panel(panel, window, cx));
                }
                cx.notify();
            }
        });
        // Picking a recording source opens Inspector; picking/adding an op keeps/opens Processing (never reverts to Inspector)
        let store_ev = store.clone();
        let picked = cx.subscribe(&store, move |this, _, e: &AppEvent, cx| {
            if matches!(e, AppEvent::Picked) {
                let s = store_ev.read(cx);
                if s.inspected.is_some() {
                    if this.right != Some(RightPanel::Inspector) {
                        this.show_right(RightPanel::Inspector, cx);
                    }
                } else if s.picked_op.is_some() && this.right != Some(RightPanel::Processing) {
                    this.show_right(RightPanel::Processing, cx);
                }
            }
            if matches!(e, AppEvent::Document(_) | AppEvent::RecordingChanged | AppEvent::ConvertOffer) {
                cx.notify();
            }
        });
        #[cfg_attr(target_family = "wasm", allow(unused_mut))]
        let mut subs = vec![sub, picked];
        #[cfg(not(target_family = "wasm"))]
        subs.push(cx.subscribe_in(&store, window, |this, _, e: &AppEvent, window, cx| {
            if matches!(e, AppEvent::VideosChanged) {
                this.sync_videos(window, cx);
            }
        }));
        let mut this = Self {
            vm,
            dock,
            panels: HashMap::new(),
            store,
            channels,
            timeline_tab,
            left_timeline: false,
            inspector,
            processing,
            timeline,
            left_open: saved.left_open,
            right: saved.right_open.then_some(last_right),
            last_right,
            timeline_open: saved.bottom_open,
            add_dialog: false,
            dialog_focus: cx.focus_handle(),
            dialog_cursor: 0,
            #[cfg(not(target_family = "wasm"))]
            videos: Default::default(),
            _subs: subs,
        };
        let views = this.vm.read(cx).views.clone();
        if !views.is_empty() {
            this.reset(views, window, cx);
        }
        this
    }

    /// Whether a side shows a panel (the bottom: the timeline open, not minimised).
    pub fn is_side_open(&self, placement: DockPlacement) -> bool {
        match placement {
            DockPlacement::Left => self.left_open,
            DockPlacement::Right => self.right.is_some(),
            _ => self.timeline_open,
        }
    }

    fn save_sides(&self, cx: &mut Context<Self>) {
        let (l, r, b, key) = (self.left_open, self.right.is_some(), self.timeline_open, self.last_right.key());
        self.store.update(cx, |s, _| {
            s.set_explore_docks(l, r, b);
            s.set_explore_right(&key);
        });
    }

    /// The right side shows `which` (it stays when it shows it already).
    pub fn open_right(&mut self, which: RightPanel, cx: &mut Context<Self>) {
        if self.right != Some(which) {
            self.show_right(which, cx);
        }
    }

    /// The right side shows `which`; when it shows it already, the side hides.
    pub fn show_right(&mut self, which: RightPanel, cx: &mut Context<Self>) {
        self.right = if self.right == Some(which) { None } else { Some(which) };
        self.last_right = which;
        self.save_sides(cx);
        cx.notify();
    }

    fn panel(&mut self, vm: Entity<TraceVm>, cx: &mut Context<Self>) -> Entity<TracePanel> {
        let id = vm.read(cx).id();
        let explore = self.vm.downgrade();
        let panel = cx.new(|cx| TracePanel::new(vm, explore, cx));
        self.panels.insert(id, panel.clone());
        panel
    }

    /// Traces over the heatmap (65 / 35).
    fn reset(&mut self, views: Vec<Entity<TraceVm>>, window: &mut Window, cx: &mut Context<Self>) {
        self.panels.clear();
        let panels: Vec<Entity<TracePanel>> = views.into_iter().map(|vm| self.panel(vm, cx)).collect();
        let mut layout = DockLayout::v_split();
        let n = panels.len();
        for (i, p) in panels.into_iter().enumerate() {
            let size = (n > 1 && i == 0).then(|| px(420.));
            layout = layout.child(DockLayout::tabs().panel_view(panel_handle(p), cx), size);
        }
        self.dock.update(cx, |d, cx| d.set_center(layout, window, cx));
    }

    /// A new view in its own group beside the focused view's group (to its right, or under it).
    fn add(&mut self, vm: Entity<TraceVm>, below: bool, window: &mut Window, cx: &mut Context<Self>) {
        if self.panels.is_empty() {
            self.reset(vec![vm], window, cx);
            cx.notify();
            return;
        }
        let focused =
            self.vm.read(cx).focused.as_ref().and_then(|f| self.panels.get(&f.read(cx).id())).map(|p| p.entity_id());
        let panel = self.panel(vm, cx);
        let id = gpui_kit::base::dock::PanelId::from(panel.entity_id());
        self.dock.update(cx, |d, cx| {
            let target = focused
                .and_then(|f| d.layout(DockPlacement::Center)?.find_panel_node(gpui_kit::base::dock::PanelId::from(f)));
            d.add_panel_view(panel_handle(panel), DockPlacement::Center, None, window, cx);
            if let Some(node) = target {
                let placement = if below { Placement::Bottom } else { Placement::Right };
                d.move_panel(id, InsertTarget::Split { node, placement, size: None }, window, cx);
            }
        });
    }

    pub fn add_view(&mut self, kind: TimeViewKind, cx: &mut Context<Self>) {
        self.vm.update(cx, |vm, cx| {
            vm.add(kind, cx);
        });
    }

    /// The left side shows the timeline tab (`timeline`) or Channels; when it shows it already,
    /// the side hides.
    fn show_left(&mut self, timeline: bool, window: &mut Window, cx: &mut Context<Self>) {
        if self.left_open && self.left_timeline == timeline {
            self.toggle_dock(DockPlacement::Left, window, cx);
            return;
        }
        self.left_timeline = timeline;
        if !self.left_open {
            self.toggle_dock(DockPlacement::Left, window, cx);
        }
        cx.notify();
    }

    pub fn toggle_dock(&mut self, placement: DockPlacement, _window: &mut Window, cx: &mut Context<Self>) {
        match placement {
            DockPlacement::Left => self.left_open = !self.left_open,
            DockPlacement::Right => self.right = if self.right.is_some() { None } else { Some(self.last_right) },
            _ => self.timeline_open = !self.timeline_open,
        }
        self.save_sides(cx);
        cx.notify();
    }

    fn right_view(&self, which: RightPanel) -> AnyView {
        match which {
            RightPanel::Inspector => self.inspector.clone().into(),
            RightPanel::Processing => self.processing.clone().into(),
        }
    }
}

impl ExploreView {
    /// Above the views: what the focused view shows, and "Add view…".
    fn toolbar(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let t = cx.theme();
        let (muted, border) = (t.muted_foreground, t.border);
        let s = self.store.read(cx);
        let shown = s.active_view().map(|v| {
            let ops = v.ops.iter().filter(|o| o.enabled).count();
            format!(
                "{} · {}",
                v.name,
                if ops == 0 { "raw".to_string() } else { format!("{ops} op{}", if ops == 1 { "" } else { "s" }) }
            )
        });
        h_flex()
            .h(px(30.))
            .flex_none()
            .px_1()
            .gap_2()
            .border_b_1()
            .border_color(border)
            .child(self.add_view_button("explore-add-view", cx))
            .when_some(shown, |d, label| d.child(div().text_xs().text_color(muted).truncate().child(label)))
            .child(div().flex_1())
            .child(
                Button::new("explore-keys-help")
                    .ghost()
                    .small()
                    .label("?")
                    .tooltip("Search keyboard & mouse shortcuts (F1)")
                    .on_click(|_, window, cx| crate::commands::run_command("help.keys", window, cx)),
            )
    }

    /// No views: say so, and offer "Add view…" (or opening a recording).
    fn empty_state(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let muted = cx.theme().muted_foreground;
        let has_recording = self.store.read(cx).recording.is_some();
        v_flex()
            .size_full()
            .items_center()
            .justify_center()
            .gap_2()
            .child(div().text_sm().text_color(muted).child(if has_recording {
                "No views"
            } else {
                "No recording open"
            }))
            .child(div().text_xs().text_color(muted).child(if has_recording {
                "Add a view of a source: traces, a heatmap, or a raster when units are linked."
            } else {
                "Open a recording (File → Open, or drop it here); it is listed under Timeline → Recordings."
            }))
            .when(has_recording, |d| d.child(self.add_view_button("explore-empty-add-view", cx)))
    }
}

/// An icon of a side bar: selected while its panel shows.
fn rail_button(
    id: impl Into<SharedString>,
    icon: Icon,
    tip: SharedString,
    selected: bool,
    on: impl Fn(&mut Window, &mut App) + 'static,
) -> Button {
    Button::new(gpui_kit::ElementId::Name(id.into()))
        .ghost()
        .icon(icon)
        .tooltip(tip)
        .selected(selected)
        .on_click(move |_, window, cx| on(window, cx))
}

impl Render for ExploreView {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let me = cx.weak_entity();
        // The rails and panels are cards on the chrome, PANE_GAP apart (kitchen-ui)
        let rail_card = || {
            v_flex()
                .w(px(RAIL_W))
                .flex_none()
                .h_full()
                .py_2()
                .gap_1()
                .items_center()
                .rounded(px(theme::RADIUS_LG))
                .bg(color::panel())
        };
        let left_rail = {
            let me = me.clone();
            rail_card()
                .child(rail_button(
                    "rail-channels",
                    Icon::new(gpui_kit::assets::IconName::Rows3),
                    "Channels".into(),
                    self.left_open && !self.left_timeline,
                    {
                        let me = me.clone();
                        move |w, cx| {
                            let _ = me.update(cx, |e, cx| e.show_left(false, w, cx));
                        }
                    },
                ))
                .child(rail_button(
                    "rail-timeline",
                    Icon::new(gpui_kit::assets::IconName::ChartGantt),
                    "Timeline: recordings and epochs".into(),
                    self.left_open && self.left_timeline,
                    move |w, cx| {
                        let _ = me.update(cx, |e, cx| e.show_left(true, w, cx));
                    },
                ))
        };
        let items: Vec<(String, Icon, SharedString, RightPanel)> = vec![
            (
                "rail-inspector".into(),
                Icon::new(gpui_kit::assets::IconName::SlidersHorizontal),
                "Inspector: source, view, channels & display".into(),
                RightPanel::Inspector,
            ),
            (
                "rail-processing".into(),
                Icon::new(gpui_kit::assets::IconName::Workflow),
                "Processing: op chain & parameters".into(),
                RightPanel::Processing,
            ),
        ];
        let right_rail = rail_card().children(items.into_iter().map(|(id, icon, tip, which)| {
            let me = me.clone();
            rail_button(id, icon, tip, self.right == Some(which), move |_, cx| {
                let _ = me.update(cx, |e, cx| e.show_right(which, cx));
            })
        }));
        let right_panel = self.right.map(|r| self.right_view(r));
        let (left_w, right_w) = {
            let s = self.store.read(cx);
            (s.panel_width("explore.left", LEFT_W), s.panel_width("explore.right", RIGHT_W))
        };
        // The row of cards has no padding of its own: a side panel starts after its rail and a gap
        let side_offset = RAIL_W + theme::PANE_GAP;
        v_flex()
            .size_full()
            .p(px(theme::PANE_GAP))
            .gap(px(theme::PANE_GAP))
            .bg(color::chrome())
            .child(
                h_flex()
                    .flex_1()
                    .min_h_0()
                    .gap(px(theme::PANE_GAP))
                    .on_drag_move(cx.listener(|this, e: &DragMoveEvent<PaneResize>, _, cx| {
                        follow_pane_drag(&this.store, e, cx);
                        cx.notify();
                    }))
                    .child(left_rail)
                    .when(self.left_open, |d| {
                        d.child(
                            pane()
                                .relative()
                                .w(px(left_w))
                                .flex_none()
                                .h_full()
                                .map(|d| {
                                    if self.left_timeline {
                                        d.child(self.timeline_tab.clone())
                                    } else {
                                        d.child(self.channels.clone())
                                    }
                                })
                                .child(pane_edge("explore.left", PaneSide::Left, side_offset)),
                        )
                    })
                    .child({
                        let empty = self.vm.read(cx).views.is_empty();
                        let dialog = self.add_dialog.then(|| self.add_dialog(cx));
                        #[cfg(not(target_family = "wasm"))]
                        let refused = conflict_bar(&self.store, cx);
                        #[cfg(target_family = "wasm")]
                        let refused = None::<gpui_kit::Div>;
                        pane()
                            .relative()
                            .flex()
                            .flex_col()
                            .flex_1()
                            .min_w_0()
                            .h_full()
                            .child(self.toolbar(cx))
                            .children(refused)
                            .children(convert_banner(&self.store, cx))
                            .child(div().flex_1().min_h_0().map(|d| {
                                if empty { d.child(self.empty_state(cx)) } else { d.child(self.dock.clone()) }
                            }))
                            .children(dialog)
                            .children(convert_dialog(&self.store, cx))
                            .children(crate::screens::versions::dialog(cx))
                    })
                    .when_some(right_panel, |d, p| {
                        d.child(pane().relative().w(px(right_w)).flex_none().h_full().child(p).child(pane_edge(
                            "explore.right",
                            PaneSide::Right,
                            side_offset,
                        )))
                    })
                    .child(right_rail),
            )
            // Fixed at the bottom: open, or minimised to its header; nothing else goes here
            .child(
                pane()
                    .flex_none()
                    .h(px(if self.timeline_open { TIMELINE_H } else { HEADER_HEIGHT }))
                    .child(self.timeline.clone()),
            )
    }
}
