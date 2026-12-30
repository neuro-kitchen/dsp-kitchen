//! The files a command names, for whoever must place them or check them: an agent gives them
//! relative to the project, and a client may name only what its folder holds.

use std::path::PathBuf;

use dspk_pipeline::Node;

use super::SessionCommand;
use crate::graph::{GraphDoc, NodeKind};

impl SessionCommand {
    /// Every path in it: recordings, event tables, and the files its ops read (a script, a channel
    /// map). What a plugin keeps (`set_plugin_data`) is not known here.
    pub fn paths_mut(&mut self) -> Vec<&mut PathBuf> {
        use SessionCommand as C;
        match self {
            C::OpenView { recording, .. } | C::SetSource { recording, .. } => vec![&mut recording.path],
            C::AddOp { node, .. } | C::SetOp { node, .. } | C::SetNode { node, .. } | C::SetRecipeOp { node, .. } => {
                of_node(node).into_iter().collect()
            }
            C::AddNode { kind, .. } => of_kind(kind).into_iter().collect(),
            C::SetGraph { graph } => of_graph(graph),
            C::AddRecipe { recipe } => recipe.ops.iter_mut().filter_map(|op| of_node(&mut op.node)).collect(),
            C::SetEpoch { epoch } => vec![&mut epoch.recording],
            C::SetEpochs { epochs } => epochs.iter_mut().map(|e| &mut e.recording).collect(),
            C::SetEventSet { set } => vec![&mut set.recording, &mut set.table],
            C::PlaceRecording { path, .. } | C::UnplaceRecording { path } => vec![path],
            C::CopyView { .. }
            | C::CloseView { .. }
            | C::AddStep { .. }
            | C::SetStep { .. }
            | C::RenameView { .. }
            | C::SelectView { .. }
            | C::EnableOp { .. }
            | C::RemoveOp { .. }
            | C::TakeVersion { .. }
            | C::MoveOp { .. }
            | C::SetDisplay { .. }
            | C::SetPluginData { .. }
            | C::RemoveNodes { .. }
            | C::MoveNodes { .. }
            | C::Connect { .. }
            | C::Disconnect { .. }
            | C::EnableNode { .. }
            | C::MakeRecipe { .. }
            | C::SetRecipeOverride { .. }
            | C::SetRecipeInfo { .. }
            | C::Ungroup { .. }
            | C::RemoveEpoch { .. }
            | C::RemoveEventSet { .. }
            | C::KeepOriginal { .. }
            | C::SetVideo { .. } => Vec::new(),
        }
    }
}

fn of_graph(graph: &mut GraphDoc) -> Vec<&mut PathBuf> {
    graph.nodes.iter_mut().filter_map(|n| of_kind(&mut n.kind)).collect()
}

fn of_kind(kind: &mut NodeKind) -> Option<&mut PathBuf> {
    match kind {
        NodeKind::Source { recording } => Some(&mut recording.path),
        NodeKind::Op { node, .. } => of_node(node),
        _ => None,
    }
}

fn of_node(node: &mut Node) -> Option<&mut PathBuf> {
    match node {
        Node::Script { path, .. } | Node::Remap { path: Some(path), .. } => Some(path),
        _ => None,
    }
}
