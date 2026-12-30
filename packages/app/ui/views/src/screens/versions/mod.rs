//! A step's newer version: a quiet mark on the step ([`mark`]), and the comparison it opens over the
//! views ([`dialog`]). In a browser neither is there: the session is not in a core of the page.

#[cfg(not(target_family = "wasm"))]
mod comparison;

#[cfg(not(target_family = "wasm"))]
pub use comparison::{dialog, install, mark};

#[cfg(target_family = "wasm")]
mod nothing {
    use gpui_kit::{AnyElement, App, Entity};

    use crate::data::store::Store;

    pub fn install(_: &Entity<Store>, _: &mut App) {}

    pub fn mark(_: &str, _: &App) -> Option<AnyElement> {
        None
    }

    pub fn dialog(_: &App) -> Option<AnyElement> {
        None
    }
}

#[cfg(target_family = "wasm")]
pub use nothing::{dialog, install, mark};
