//! The view-models of the screens (`dspk-app-viewmodels`) and the panels a plugin embeds.

#[cfg(not(target_family = "wasm"))]
pub use dspk_app_viewmodels::screens::versions;
pub use dspk_app_viewmodels::screens::{analytics, pipeline};

pub mod explore {
    //! Explore's view-models and the time view's panel.
    pub use dspk_app_viewmodels::screens::explore::*;

    pub mod trace {
        //! One time view: its view-model, state and renderer, and its panel (`trace_panel`).
        pub use dspk_app_viewmodels::screens::explore::trace::*;

        pub mod trace_panel;
    }
}
