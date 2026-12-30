//! The version of a step's numbers. Every op has a list of versions beside its code
//! ([`dspk_ops::versions`]); a step keeps the one it was made with (its **pin**, `version` in the
//! node), so a project gives the same numbers after the op got a newer one.
//!
//! - A step that says none is one from before pins, or an op with one version: version 1.
//! - A new step takes the newest ([`Node::pin_newest`]); reading, copying and running never change a
//!   pin; taking a newer version is an edit of the document.
//! - The pin is in the node, so whatever carries a node (a session, a recipe, a view's chain, the
//!   spec beside an output) carries it, and [`crate::chain::step_key`] has it.
//!
//! An op's second version: give its variant of [`Node`] the field
//! `#[serde(default, skip_serializing_if = "Option::is_none")] version: Option<u32>`, name it in
//! `pin_of` and `pin_in` below, and choose the code by [`Node::version`] in [`Node::stage`]. A test
//! here refuses an op with two versions and no pin.

pub use dspk_ops::versions::OpVersion;
use dspk_ops::versions::{FIRST, newest};
use dspk_ops::{base::recording::remap, crossings, filter, math, resampler, spatial};
use serde_json::Value;

use crate::Node;

/// Versions of an op that exists for tests only: a real change of numbers, without inventing one
/// for an op people use.
#[cfg(any(test, feature = "test-ops"))]
pub const TEST_GAIN_VERSIONS: &[OpVersion] = &[
    OpVersion { version: 1, changed: "" },
    OpVersion { version: 2, changed: "The gain is squared: it is an amplitude, and the output is a power." },
];

impl Node {
    /// Its name in a spec (`iir`, `car`, …).
    pub fn op_name(&self) -> &'static str {
        match self {
            Node::Read { .. } => "read",
            Node::Write { .. } => "write",
            Node::Scale { .. } => "scale",
            Node::SubtractBaseline { .. } => "subtract_baseline",
            Node::Clamp { .. } => "clamp",
            Node::Rectify {} => "rectify",
            Node::Square {} => "square",
            Node::Sqrt {} => "sqrt",
            Node::Log10 {} => "log10",
            Node::Laplacian { .. } => "laplacian",
            Node::Whiten { .. } => "whiten",
            Node::Iir { .. } => "iir",
            Node::Notch { .. } => "notch",
            Node::Sos { .. } => "sos",
            Node::Fir { .. } => "fir",
            Node::Resample { .. } => "resample",
            Node::Remap { .. } => "remap",
            Node::Car {} => "car",
            Node::Cmr {} => "cmr",
            Node::GaussianSmooth { .. } => "gaussian_smooth",
            Node::Median { .. } => "median",
            Node::TeagerKaiser { .. } => "teager_kaiser",
            Node::Crossings { .. } => "crossings",
            Node::Script { .. } => "script",
            #[cfg(any(test, feature = "test-ops"))]
            Node::TestGain { .. } => "test_gain",
        }
    }

    /// Every version of its op this dspk computes, oldest first. A script has one: its numbers are
    /// those of its file, whose content is in [`crate::chain::step_key`].
    pub fn versions(&self) -> &'static [OpVersion] {
        match self {
            Node::Read { .. } | Node::Write { .. } | Node::Script { .. } => FIRST,
            Node::Scale { .. } => math::SCALE_VERSIONS,
            Node::SubtractBaseline { .. } => math::SUBTRACT_BASELINE_VERSIONS,
            Node::Clamp { .. } => math::CLAMP_VERSIONS,
            Node::Rectify {} => math::RECTIFY_VERSIONS,
            Node::Square {} => math::SQUARE_VERSIONS,
            Node::Sqrt {} => math::SQRT_VERSIONS,
            Node::Log10 {} => math::LOG10_VERSIONS,
            Node::Laplacian { .. } => spatial::laplacian::VERSIONS,
            Node::Whiten { .. } => spatial::WHITEN_VERSIONS,
            Node::Iir { .. } => filter::iir::IIR_VERSIONS,
            Node::Notch { .. } => filter::design::NOTCH_VERSIONS,
            Node::Sos { .. } => filter::iir::SOS_VERSIONS,
            Node::Fir { .. } => filter::fir::conv::VERSIONS,
            Node::Resample { .. } => resampler::poly::VERSIONS,
            Node::Remap { .. } => remap::VERSIONS,
            Node::Car {} => spatial::car::VERSIONS,
            Node::Cmr {} => spatial::common_median::VERSIONS,
            Node::GaussianSmooth { .. } => filter::fir::gaussian::VERSIONS,
            Node::Median { .. } => filter::non_linear::median::VERSIONS,
            Node::TeagerKaiser { .. } => filter::non_linear::teager_kaiser::VERSIONS,
            Node::Crossings { .. } => crossings::VERSIONS,
            #[cfg(any(test, feature = "test-ops"))]
            Node::TestGain { .. } => TEST_GAIN_VERSIONS,
        }
    }

    /// The pin the node carries; `None`: it says none, or its op has one version.
    // One arm until an op has a second version
    #[allow(clippy::match_single_binding)]
    fn pin_of(&self) -> Option<u32> {
        match self {
            #[cfg(any(test, feature = "test-ops"))]
            Node::TestGain { version, .. } => *version,
            _ => None,
        }
    }

    /// Where the node carries its pin; `None`: its op has one version.
    #[allow(clippy::match_single_binding)]
    fn pin_in(&mut self) -> Option<&mut Option<u32>> {
        match self {
            #[cfg(any(test, feature = "test-ops"))]
            Node::TestGain { version, .. } => Some(version),
            _ => None,
        }
    }

    /// The version of its op it computes with.
    pub fn version(&self) -> u32 {
        self.pin_of().unwrap_or(1)
    }

    /// The newest version of its op.
    pub fn newest(&self) -> u32 {
        newest(self.versions())
    }

    /// What changed since the version it computes with, oldest first; empty: it has the newest.
    pub fn changes(&self) -> impl Iterator<Item = &'static OpVersion> + use<> {
        let version = self.version();
        self.versions().iter().filter(move |v| v.version > version)
    }

    /// Makes it compute with `version` (an op with one version has nothing to say).
    pub fn pin(&mut self, version: u32) {
        if let Some(pin) = self.pin_in() {
            *pin = Some(version);
        }
    }

    /// Makes it compute with `version`, one its op has, or says why not.
    pub fn take_version(&mut self, version: u32) -> Result<(), String> {
        check(self.op_name(), self.versions(), version)?;
        self.pin(version);
        Ok(())
    }

    /// Pins a step that was just made and says no version to the newest.
    pub fn pin_newest(&mut self) {
        self.pin_if_none(self.newest());
    }

    /// Pins a step that says no version, read from a file, to version 1: what it was made with. A
    /// copy of it put elsewhere is then not taken for a new one.
    pub fn pin_first(&mut self) {
        self.pin_if_none(1);
    }

    /// [`Node::pin`] with `version`, unless it says one.
    pub fn pin_if_none(&mut self, version: u32) {
        if self.pin_of().is_none() {
            self.pin(version);
        }
    }

    /// The same step without its pin: what the pin does not change (its parameters).
    pub fn unpinned(&self) -> Node {
        let mut node = self.clone();
        if let Some(pin) = node.pin_in() {
            *pin = None;
        }
        node
    }

    /// Whether this dspk computes the version it was made with, or a sentence.
    pub fn check_version(&self) -> Result<(), String> {
        check(self.op_name(), self.versions(), self.version())
    }
}

fn check(op: &str, versions: &[OpVersion], version: u32) -> Result<(), String> {
    if versions.iter().any(|v| v.version == version) {
        return Ok(());
    }
    let newest = newest(versions);
    Err(if version > newest {
        format!("made with version {version} of {op}; this dspk computes up to version {newest}: update dspk")
    } else {
        format!("{op} has no version {version} (the newest is {newest})")
    })
}

/// Makes the nodes of a file (a session, a recipe, a spec) readable: a step made with a version this
/// dspk does not compute is an error that says so, and `"version": 1` on an op that has no other is
/// taken out (its node has no such field). A script's `params` and a view's `plugins` are theirs.
pub fn check_pins(value: &mut Value) -> Result<(), String> {
    match value {
        Value::Array(items) => items.iter_mut().try_for_each(check_pins),
        Value::Object(fields) => {
            let op = fields.get("op").and_then(Value::as_str).and_then(crate::ops::template);
            if let (Some(mut op), Some(version)) = (op, fields.get("version").and_then(Value::as_u64)) {
                check(op.op_name(), op.versions(), u32::try_from(version).unwrap_or(u32::MAX))?;
                if op.pin_in().is_none() {
                    fields.remove("version");
                }
            }
            fields
                .iter_mut()
                .filter(|(key, _)| !matches!(key.as_str(), "params" | "plugins"))
                .try_for_each(|(_, value)| check_pins(value))
        }
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use dspk_ops::Stage;
    use serde_json::json;

    use super::*;
    use crate::chain::{Purpose, op_name, plan_chain, step_key};
    use crate::ops::families;

    fn gain(version: Option<u32>) -> Node {
        Node::TestGain { gain: 3.0, version }
    }

    /// The device's gain for `node`.
    fn alpha(node: &Node) -> f32 {
        match node.stage().unwrap() {
            Some(Stage::Scale { alpha, .. }) => alpha,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn every_op_lists_its_versions_and_can_be_pinned_to_each() {
        for item in families().into_iter().flat_map(|f| f.items) {
            let mut node: Node = serde_json::from_value(item.node).unwrap();
            // The name written here is the one a spec has
            assert_eq!(op_name(&node), serde_json::to_value(&node).unwrap()["op"], "{}", item.title);
            let versions = node.versions();
            for (i, v) in versions.iter().enumerate() {
                assert_eq!(v.version as usize, i + 1, "{}: versions count up from 1", item.title);
                assert_eq!(v.changed.is_empty(), i == 0, "{}: version {} says what changed", item.title, v.version);
                node.pin(v.version);
                assert_eq!(node.version(), v.version, "{}: an op with more versions needs a pin", item.title);
                // A new remap has no pairs yet, and says so
                let computed = node.stage().is_ok() || matches!(node, Node::Remap { .. });
                assert!(computed, "{}: version {} is computed", item.title, v.version);
            }
        }
    }

    #[test]
    fn an_old_step_keeps_its_numbers_and_a_new_one_takes_the_newest() {
        let before: Node = serde_json::from_value(json!({ "op": "test_gain", "gain": 3.0 })).unwrap();
        assert_eq!((before.version(), alpha(&before)), (1, 3.0), "from before pins");
        let mut made = before.clone();
        made.pin_newest();
        assert_eq!((made.version(), alpha(&made)), (2, 9.0));
        let mut kept = before.clone();
        kept.pin_first();
        assert_eq!(kept, gain(Some(1)));
        for node in [&mut made, &mut kept] {
            let was = node.clone();
            node.pin_newest();
            node.pin_first();
            assert_eq!(*node, was, "a pin is not changed by either");
        }
        let changed: Vec<&str> = kept.changes().map(|v| v.changed).collect();
        assert_eq!((changed.len(), made.changes().count()), (1, 0));
        assert!(changed[0].contains("squared"));
        // Written, read, the same
        let text = serde_json::to_string(&made).unwrap();
        assert_eq!(serde_json::from_str::<Node>(&text).unwrap(), made);
        let mut car = Node::Car {};
        car.pin_newest();
        assert_eq!(serde_json::to_string(&car).unwrap(), r#"{"op":"car"}"#, "one version: nothing to say");
    }

    #[test]
    fn a_version_is_in_the_key_of_its_step_and_of_what_follows() {
        assert_eq!(step_key(&gain(None), None), step_key(&gain(Some(1)), None), "none is 1");
        assert_ne!(step_key(&gain(Some(1)), None), step_key(&gain(Some(2)), None));
        let keys = |version| {
            let nodes = [("a".to_string(), gain(version)), ("b".to_string(), Node::Car {})];
            let plan = plan_chain(&nodes, &[0, 1], Purpose::View, None).unwrap();
            plan.steps.into_iter().map(|s| s.key).collect::<Vec<_>>()
        };
        assert_eq!(keys(None), keys(Some(1)));
        assert_ne!(keys(Some(1)), keys(Some(2)));
    }

    #[test]
    fn a_version_this_dspk_does_not_compute_is_refused_with_what_to_do() {
        let refused = gain(Some(3)).stage().unwrap_err().to_string();
        assert!(refused.contains("version 3 of test_gain") && refused.contains("update dspk"), "{refused}");
        let nodes = [("a".to_string(), gain(Some(3)))];
        let refused = plan_chain(&nodes, &[0], Purpose::View, None).unwrap_err();
        assert!(refused[0].reason.contains("update dspk"), "{refused:?}");
        // In a file: also for an op whose node has no such field in this dspk
        let mut newer = json!({ "nodes": [{ "node": { "op": "car", "version": 2 } }] });
        assert!(check_pins(&mut newer).unwrap_err().contains("version 2 of car"));
        let mut file = json!({ "a": { "op": "car", "version": 1 }, "b": { "op": "test_gain", "gain": 1.0, "version": 2 },
            "c": { "op": "script", "path": "x.py", "params": { "op": "car", "version": 7 } } });
        check_pins(&mut file).unwrap();
        assert_eq!(file["a"], json!({ "op": "car" }));
        assert_eq!(file["b"]["version"], 2);
        assert_eq!(file["c"]["params"]["version"], 7, "a script's own");
    }
}
