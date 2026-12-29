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
use crate::ui::widgets::{MenuSelect, PaneSide, PanelHeader, Section, icon_button, row};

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

    pub fn edge(&self) -> PaneSide {
        match self.placement {
            DockPlacement::Left => PaneSide::Left,
            DockPlacement::Right => PaneSide::Right,
            _ => PaneSide::Bottom,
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

mod channels;
mod settings;
mod timeline;

pub use channels::ChannelsPanel;
pub(crate) use settings::view_kind_selector;
pub use settings::{SettingsPanel, source_facts};
pub use timeline::TimelinePanel;
