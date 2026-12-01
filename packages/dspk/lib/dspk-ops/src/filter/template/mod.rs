pub mod device;
pub mod kernels;
#[cfg(test)]
mod reference;
pub mod subtraction;

pub use subtraction::{DEFAULT_MAX_LAG, MIN_TEMPLATE_ENERGY, TemplateFilter};
