//! The widgets screens and plugins use, from one place: kitchen-ui's (`kitchen_ui::widgets`: panes
//! and their edges, rails, a pane's header, a tool rail, sections, rows, sliders, steppers, menus,
//! the accent picker, …), and the two that keep their state in this app's store. A screen never
//! defines a widget of its own: a generic one goes to kitchen-ui, one that needs the store here.

use gpui_kit::component::Icon;
use gpui_kit::{App, DragMoveEvent, Entity, SharedString};
pub use kitchen_ui::widgets::{
    AccentChanged, AccentPicker, EmptyState, HEADER_HEIGHT, LiveAction, LiveBar, LiveState, MAX_PANE, MIN_PANE, MenuSelect, OnSlide, OnStep,
    OnTool, PaneResize, PaneSide, PanelHeader, RAIL_W, RailItem, SCRUB_PX, Section, ToolGroup, ToolItem,
    hidden_pane, icon_button, pane, pane_corners, pane_drag_size, pane_edge, rail, rail_groups, row, scrub_field,
    live_bar, scrub_label, slider, stepper, swatch, tool_rail,
};

use crate::data::store::Store;

/// Follows a pane edge's drag (the workspace root's `on_drag_move::<PaneResize>`): the pane's new
/// size, kept per workspace and pane in the preferences (`panel_widths`).
pub fn follow_pane_drag(store: &Entity<Store>, e: &DragMoveEvent<PaneResize>, cx: &mut App) {
    let (key, size) = pane_drag_size(e, cx);
    store.update(cx, |s, cx| s.set_panel_width(key, size, cx));
}

/// A rail icon that shows or hides side pane `key` (kept in the preferences).
pub fn toggle_item(store: &Entity<Store>, key: &'static str, icon: Icon, tip: &'static str, cx: &App) -> RailItem {
    let open = store.read(cx).panel_open(key);
    let store = store.clone();
    RailItem {
        id: SharedString::from(format!("rail-{key}")),
        icon,
        tip: tip.into(),
        selected: open,
        on_click: Box::new(move |_, cx| store.update(cx, |s, cx| s.set_panel_open(key, !open, cx))),
        menu: None,
    }
}
