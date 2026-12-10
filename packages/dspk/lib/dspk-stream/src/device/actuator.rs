//! Closed loop on the device: what a chain's detections drive. A chain that ends in a
//! `crossings` node and names an actuator in its live settings (`"live": {"actuate": {"actuator":
//! "log"}}`) fires it on every crossing, next to the acquisition, never over the network. The
//! threshold is the crossings node's `level`: a scalar, so it changes while recording, each change
//! a revision. Every firing is a line of the session (turso, and the recording's session log):
//! the channel, the sample, and the latency from the sample to the firing.
//!
//! Actuators are the device's ports (the contract's `ActuatorPort`s); `log` is always there: it
//! fires nothing outside and only counts (the mock rig, tests). Hardware ports (TTL, serial) plug
//! in through [`Actuator`].

use std::collections::HashMap;

/// An output a closed loop drives.
pub trait Actuator: Send {
    /// Fires for `channel` at `sample` of the run; `Err` says why it could not.
    fn fire(&mut self, channel: u32, sample: u64) -> Result<(), String>;
}

/// Fires nothing outside: counts (the mock rig, tests).
#[derive(Debug, Default)]
pub struct LogActuator {
    pub fired: u64,
}

impl Actuator for LogActuator {
    fn fire(&mut self, _channel: u32, _sample: u64) -> Result<(), String> {
        self.fired += 1;
        Ok(())
    }
}

/// The device's actuators by name; `log` always.
pub struct Actuators {
    by_name: HashMap<String, Box<dyn Actuator>>,
}

impl Default for Actuators {
    fn default() -> Self {
        let mut by_name: HashMap<String, Box<dyn Actuator>> = HashMap::new();
        by_name.insert("log".into(), Box::new(LogActuator::default()));
        Self { by_name }
    }
}

impl Actuators {
    /// Adds (or replaces) the actuator `name`.
    pub fn add(&mut self, name: impl Into<String>, actuator: Box<dyn Actuator>) {
        self.by_name.insert(name.into(), actuator);
    }

    /// The names, sorted (for refusals and the contract).
    pub fn names(&self) -> Vec<String> {
        let mut n: Vec<String> = self.by_name.keys().cloned().collect();
        n.sort();
        n
    }

    pub fn has(&self, name: &str) -> bool {
        self.by_name.contains_key(name)
    }

    /// Fires `name`; `Err` when there is no such actuator or it refused.
    pub fn fire(&mut self, name: &str, channel: u32, sample: u64) -> Result<(), String> {
        if !self.has(name) {
            return Err(format!("no actuator {name:?} on this device ({})", self.names().join(", ")));
        }
        self.by_name.get_mut(name).expect("checked above").fire(channel, sample)
    }
}
