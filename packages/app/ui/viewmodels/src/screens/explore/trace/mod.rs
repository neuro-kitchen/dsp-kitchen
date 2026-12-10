//! One time view (traces or heatmap): its state (`view`), rasterizer (`renderer`), hover readouts
//! (`hover`) and view model (`trace_vm`). Its panel is `dspk-app-api`'s `trace_panel`.

pub mod hover;
pub mod renderer;
pub mod trace_vm;
pub mod view;

pub use trace_vm::TraceVm;
