//! What can be put on the Pipeline canvas, grouped as the operations tree and the menu bar show
//! it (Photoshop style: one menu per kind of operation), and how a node reads on the canvas:
//! its title and its call in Kotlin Flow terms (`.bandpass(300.0, 6000.0, order = 3)`). The ops are
//! `dspk_pipeline`'s ([`dspk_pipeline::ops`]); here are their icons, and what is not an op.

use dspk_pipeline::ops::families;
pub use dspk_pipeline::ops::{flow_call, op_summary, presets, type_name};
use gpui_kit::assets::IconName;
use serde_json::{Value, json};

use dspk_session::graph::NodeKind;

/// What an item adds.
#[derive(Debug, Clone, PartialEq)]
pub enum Template {
    /// The recording open in Explore.
    OpenRecording,
    /// A recording picked in a file dialog.
    RecordingFile,
    /// An op (its node as spec JSON).
    Op(Value),
    /// A channel map, every channel of the input in order to start (edited in the inspector).
    Remap,
    View,
    Write,
}

#[derive(Debug, Clone)]
pub struct Item {
    pub label: &'static str,
    pub hint: &'static str,
    pub template: Template,
}

#[derive(Debug, Clone)]
pub struct Category {
    /// Also the menu's title.
    pub name: &'static str,
    pub icon: IconName,
    pub items: Vec<Item>,
}

/// A family's icon.
fn icon(family: &str) -> IconName {
    match family {
        "Channels" => IconName::ListOrdered,
        "Filter" => IconName::SlidersHorizontal,
        "Reference" => IconName::Rows3,
        "Smooth" => IconName::Activity,
        "Transform" => IconName::Workflow,
        _ => IconName::ChartNoAxesColumn,
    }
}

/// Every family, in tree and menu order. Each item is one op type of the spec (Author: "sub
/// families … like filter iir fir notch"); its values are set in the inspector, from presets.
pub fn catalog() -> Vec<Category> {
    let sources = Category {
        name: "Sources",
        icon: IconName::AudioWaveform,
        items: vec![
            Item { label: "Open recording", hint: "The recording open in Explore", template: Template::OpenRecording },
            Item {
                label: "Recording from file…",
                hint: "SpikeGLX, raw .bin + .meta, NWB Zarr",
                template: Template::RecordingFile,
            },
        ],
    };
    let ops = families().into_iter().map(|family| {
        let item = |op: dspk_pipeline::ops::Op| {
            let template = if op.node["op"] == "remap" { Template::Remap } else { Template::Op(op.node) };
            Item { label: op.title, hint: op.hint, template }
        };
        let mut items: Vec<Item> = family.items.into_iter().map(item).collect();
        if family.name == "Transform" {
            items.push(Item {
                label: "Script",
                hint: "Your Python or Rust function (@dspk.op, the Code workspace), window by window after the device ops; batch runs",
                template: Template::Op(json!({"op": "script", "path": "script.py"})),
            });
        }
        Category { name: family.name, icon: icon(family.name), items }
    });
    let output = Category {
        name: "Output",
        icon: IconName::Eye,
        items: vec![
            Item {
                label: "View",
                hint: "A stream shown in Explore (traces, with ticks after Crossings)",
                template: Template::View,
            },
            Item {
                label: "Write",
                hint: "The chain written to a processed file (float32 Zarr); after Crossings, its events as an event set",
                template: Template::Write,
            },
        ],
    };
    std::iter::once(sources).chain(ops).chain([output]).collect()
}

/// A node's title, its second line, and its icon on the canvas.
pub fn describe(kind: &NodeKind) -> (String, String, IconName) {
    match kind {
        NodeKind::Source { recording } => {
            let name = dspk_session::session::view_name(recording);
            let channels = recording
                .channels
                .as_ref()
                .map_or_else(|| "all channels".to_string(), |c| format!("{} channels", c.len()));
            (name, format!("flowOf(recording) · {channels}"), IconName::AudioWaveform)
        }
        NodeKind::Op { node, .. } => (type_name(node).to_string(), op_summary(node), IconName::SlidersHorizontal),
        NodeKind::View { name, .. } => (name.clone(), ".collect(view) · shown in Explore".into(), IconName::Eye),
        NodeKind::Write {} => ("Write".into(), ".collect(write) · processed file".into(), IconName::ArrowDown),
        NodeKind::Recipe { recipe, overrides, .. } => {
            let own = if overrides.is_empty() {
                String::new()
            } else {
                format!(" · {} own value{}", overrides.len(), if overrides.len() == 1 { "" } else { "s" })
            };
            (recipe.clone(), format!("recipe{own}"), IconName::Package)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_menus_are_the_ops_with_the_apps_own_items() {
        let c = catalog();
        let names: Vec<&str> = c.iter().map(|c| c.name).collect();
        let expected =
            ["Sources", "Channels", "Filter", "Reference", "Smooth", "Transform", "Events", "Rate", "Output"];
        assert_eq!(names, expected);
        assert!(c[1].items[0].template == Template::Remap);
        assert_eq!(c[5].items.last().unwrap().label, "Script");
        for item in c.into_iter().flat_map(|c| c.items) {
            if let Template::Op(v) = item.template {
                let node: dspk_pipeline::Node = serde_json::from_value(v).unwrap();
                assert_eq!(type_name(&node), item.label);
            }
        }
    }
}
