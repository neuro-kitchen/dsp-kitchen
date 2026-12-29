//! Plot colours: kitchen-plot's [`Palette`] (moved there). Renderers and overlays take a palette,
//! so plots follow the app's light or dark theme; a unit is coloured by its index
//! ([`Palette::instance`]).

pub use kitchen_plot::raster::palette::{DARK_CHROMA, INSTANCE_COLORS as UNIT_COLORS, Palette};
