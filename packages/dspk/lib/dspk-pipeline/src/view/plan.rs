//! A view's ops planned for its preview ([`view_plan`]).

use dspk_ops::Stage;

/// How a view's op chain is previewed, as the pipeline runs it.
pub struct ViewPlan {
    /// Source channels read, in order.
    pub group: Vec<usize>,
    /// Device steps and their keys (for sharing computed prefixes).
    pub steps: Vec<(String, Stage)>,
    /// Source channels shown, in order.
    pub shown: Vec<usize>,
    /// Whitening steps (by index in `steps`, identities until fitted) and how to fit them.
    pub fits: Vec<(usize, crate::WhitenFit)>,
}

/// The plan of `ops` (a view's enabled ops, in order) over `group` (the channels the view
/// starts with), planned as every chain is ([`crate::chain`], for a view): `group`, the channels
/// read (through the remaps that open the chain: they fold into the read and may drop); `steps`,
/// the processing on the device with each step's key (a remap between processing steps reorders
/// there and keeps every channel); `shown`, the channels it ends with (through the remaps after
/// the last processing step: they may drop). Resampling and crossings are not previewed (the view
/// shows the signal before them). `base_dir`: where a remap's channel-map file is read.
pub fn view_plan(ops: &[&crate::Node], group: Vec<usize>, base_dir: &std::path::Path) -> Result<ViewPlan, String> {
    use crate::chain::{Purpose, Step, plan_chain, refusals_text};
    let nodes: Vec<(String, crate::Node)> =
        ops.iter().enumerate().map(|(i, n)| (format!("op {}", i + 1), (*n).clone())).collect();
    let plan = plan_chain(&nodes, &group, Purpose::View, Some(base_dir)).map_err(|r| refusals_text(&r))?;
    let fits = plan
        .steps
        .iter()
        .enumerate()
        .filter_map(|(i, s)| if let Step::Whiten(fit) = &s.step { Some((i, *fit)) } else { None })
        .collect();
    let steps = plan.stages(|_, channels| Stage::SpatialWhitening(crate::unfitted_whitening(channels)));
    Ok(ViewPlan { group: plan.read.clone(), steps, shown: plan.shown(), fits })
}
