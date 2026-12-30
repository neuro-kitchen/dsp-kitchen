//! What the app's screens share with its panels written as scripts ([`values`]): the selected units,
//! for one. Whoever owns a value defines it when it is installed; a screen and a panel then set it
//! and watch it alike, neither knowing of the other.

use gpui_kit::{App, Global};
pub use kitchen_panels::{Changed, Host, Panels, ValueEvents, Values};

/// Who a change is by when a screen of the app made it; a panel's are by `panel:<id>`.
pub const APP: &str = "app";

#[derive(Default)]
struct Shared(Values);

impl Global for Shared {}

/// The values this app shares with its panels: always the same ones.
pub fn values(cx: &mut App) -> Values {
    cx.default_global::<Shared>().0.clone()
}
