//! The Curation views' charts as data: kitchen-plot's model (layers in the data's units, colours
//! by meaning, JSON), made where the sorting is ([`super::views`]: the app, or a server for a
//! page) and drawn by the app. A unit is coloured by its index in the sorting ([`unit_ink`]).

pub use kitchen_plot::model::layer::{Bars, Lines, Marker, Points};
pub use kitchen_plot::{Chart, ChartGrid, Ink, Layer, Rows};

/// The ink of unit index `u` (its colour in every view).
pub fn unit_ink(u: usize) -> Ink {
    Ink::instance(u as u64)
}
