//! High-density surface EMG: motor-unit decomposition by convolutive blind source separation
//! ([`cbss`]) and muscle-fibre conduction velocity ([`conduction`]).

pub mod cbss;
pub mod conduction;

pub use cbss::{ConvolutiveBssDecomposer, MotorUnitPulseTrain};
pub use conduction::{ConductionVelocityEstimate, estimate_hdemg_conduction_velocity};
