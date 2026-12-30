//! Commands: every change to the session document. The UI and an agent (future MCP server) send
//! the same commands, so there is one code path; each command is plain data (serializable, so an
//! agent sends it as JSON) and [`apply`] is pure (no I/O, no device), so it is tested directly.
//!
//! Two families, one graph: view commands (`add_op`, `set_op`, …) act on a view's chain (the
//! path from its recording to the view node), graph commands (`add_node`, `connect`, …) on the
//! Pipeline canvas. After every command the views are compiled from the graph again.
//!
//! Running work (preview, write, sort) is not a document change: the data layer does it and
//! records its result with a command (e.g. a sort: [`SessionCommand::SetPluginData`]).

mod graph;
mod paths;
mod recipes;
mod steps;
mod timeline;
mod views;

use std::collections::BTreeMap;

use dspk_pipeline::Node;
use kitchen_contract::ParamValue;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::epoch::{EpochDoc, EventSetDoc};
use crate::graph::{GraphDoc, GraphNode, NodeKind};
use crate::recipe::RecipeDoc;
use crate::session::{DisplayDoc, RecordingRef, SessionDoc, op_name};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "command", rename_all = "snake_case", deny_unknown_fields)]
pub enum SessionCommand {
    /// Adds a recording and a view of it (all its channels, no ops) and shows it.
    OpenView {
        recording: RecordingRef,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
    },
    /// Copies a view (its chain, display, plugin data) into a new one, optionally reading only
    /// `channels` (indices into the source, in order): how some channels get other processing.
    CopyView {
        view: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        channels: Option<Vec<usize>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
    },
    /// Removes a view and what only fed it.
    CloseView {
        view: String,
    },
    RenameView {
        view: String,
        name: String,
    },
    /// Shows a view.
    SelectView {
        view: String,
    },
    /// Inserts an op at `index` (default: the end) of a view's chain.
    AddOp {
        view: String,
        node: Node,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        index: Option<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
    },
    /// Adds operation `op` of the catalog (`ops`: `iir`, `car`, `recipe:<name>`) at `index`
    /// (default: the end) of a view's chain, with `params` as the catalog names them; those left
    /// out have their defaults.
    AddStep {
        view: String,
        op: String,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        params: BTreeMap<String, ParamValue>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        index: Option<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
    },
    /// Sets `params` of the step `step` of a view's chain, as the catalog names them; the others
    /// stay.
    SetStep {
        view: String,
        step: String,
        params: BTreeMap<String, ParamValue>,
    },
    /// Replaces an op's parameters (the node may not change kind to `read` / `write`).
    SetOp {
        view: String,
        op: String,
        node: Node,
    },
    EnableOp {
        view: String,
        op: String,
        enabled: bool,
    },
    /// Removes an op (from every chain through it: its input feeds what it fed).
    RemoveOp {
        view: String,
        op: String,
    },
    /// Makes a step compute with another version of its operation (default: the newest); its
    /// parameters stay. `step` as its view's `ops` names it, or a node of the graph; the operation
    /// of a recipe's use (`<step>.<op>`) changes in the recipe, so in every use. Undone like any
    /// other edit.
    TakeVersion {
        step: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        version: Option<u32>,
    },
    /// Moves an op to `index` in the view's chain (an op other chains share stays put).
    MoveOp {
        view: String,
        op: String,
        index: usize,
    },
    SetDisplay {
        view: String,
        display: DisplayDoc,
    },
    /// Replaces what plugin `plugin` keeps for a view (`null` removes it), e.g.
    /// `{"plugin": "synapse", "data": {"sorting": "rec.kilosort4.sorting.zarr"}}`.
    SetPluginData {
        view: String,
        plugin: String,
        data: serde_json::Value,
    },
    /// Adds a node at (`x`, `y`), fed by `after` when given.
    AddNode {
        kind: NodeKind,
        #[serde(default)]
        x: f32,
        #[serde(default)]
        y: f32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        after: Option<String>,
    },
    /// Replaces the whole graph (kitchen's Pipeline workspace hands over each edit as a new
    /// pipeline, [`crate::kitchen::to_graph`]): one undo step. Ids are unique, every edge joins
    /// two nodes, a node has at most one input and a source none, and every recipe used is
    /// defined.
    SetGraph {
        graph: GraphDoc,
    },
    /// Removes nodes and their edges.
    RemoveNodes {
        nodes: Vec<String>,
    },
    /// Places nodes.
    MoveNodes {
        moves: Vec<NodeMove>,
    },
    /// Feeds `to` from `from` (replacing `to`'s input).
    Connect {
        from: String,
        to: String,
    },
    /// Removes `to`'s input.
    Disconnect {
        to: String,
    },
    /// Replaces an op node's parameters.
    SetNode {
        id: String,
        node: Node,
    },
    EnableNode {
        id: String,
        enabled: bool,
    },
    /// Points a source node at another recording (or channel subset).
    SetSource {
        id: String,
        recording: RecordingRef,
    },
    /// Adds (or replaces) a recipe definition in the session (e.g. from the library).
    AddRecipe {
        recipe: RecipeDoc,
    },
    /// Turns a chain of op nodes into a recipe and one node using it, wired as they were.
    MakeRecipe {
        nodes: Vec<String>,
        name: String,
        #[serde(default)]
        labels: Vec<String>,
    },
    /// A use's own value of `key` (`"<op>.<key>"`); `null` goes back to the recipe's.
    SetRecipeOverride {
        id: String,
        key: String,
        value: serde_json::Value,
    },
    /// Edits the recipe itself (every use follows): op `op`'s values become `node`'s.
    SetRecipeOp {
        recipe: String,
        op: String,
        node: Node,
    },
    /// Renames a recipe and relabels it (every use follows).
    SetRecipeInfo {
        recipe: String,
        name: String,
        labels: Vec<String>,
        description: String,
    },
    /// Replaces a recipe node by its ops (with its overrides), wired as it was.
    Ungroup {
        id: String,
    },
    /// Adds an epoch, or replaces the one with its id (an empty id: a new one).
    SetEpoch {
        epoch: EpochDoc,
    },
    RemoveEpoch {
        id: String,
    },
    /// Adds several epochs as one change (one undo step); none when one of them is invalid.
    SetEpochs {
        epochs: Vec<EpochDoc>,
    },
    /// Adds an event set (empty id: a new one) or replaces the one with its id (its look).
    SetEventSet {
        set: EventSetDoc,
    },
    RemoveEventSet {
        id: String,
    },
    /// Puts a recording at `start_sec` on the session's time.
    PlaceRecording {
        path: std::path::PathBuf,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        source: Option<String>,
        start_sec: f64,
    },
    /// Takes a recording off the session's time.
    UnplaceRecording {
        path: std::path::PathBuf,
    },
    /// Whether the recording file `name` (in the project folder) is kept as it is: dspk then does
    /// not offer to convert it.
    KeepOriginal {
        name: String,
        keep: bool,
    },
    /// How the video file `name` (in the project folder) is shown; `null` forgets it.
    SetVideo {
        name: String,
        display: serde_json::Value,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NodeMove {
    pub id: String,
    pub x: f32,
    pub y: f32,
}

/// What a command changed, so the app redraws only that.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Changed {
    /// Views added, removed or renamed, or another view shown.
    Views,
    /// The view's op chain (its processed signal changes).
    Ops(String),
    /// The view's display only.
    Display(String),
    /// What a plugin keeps for the view: (view, plugin).
    Plugin(String, String),
    /// The graph (nodes, places, edges); the views it changed are reported on their own.
    Graph,
    /// Epochs or placements.
    Timeline,
    /// What the session keeps for files of the project: recordings left as they are, videos.
    Files,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CommandError {
    #[error("no view {0:?}")]
    NoView(String),
    #[error("view {view:?} has no op {op:?}")]
    NoOp { view: String, op: String },
    #[error("no node {0:?}")]
    NoNode(String),
    #[error("{0}")]
    Invalid(String),
}

/// Applies `cmd` to `doc`; on an error `doc` is unchanged.
pub fn apply(doc: &mut SessionDoc, cmd: SessionCommand) -> Result<Changed, CommandError> {
    let mut work = doc.clone();
    let change = apply_graph(&mut work, cmd)?;
    work.compile();
    *doc = work;
    Ok(change)
}

fn apply_graph(doc: &mut SessionDoc, cmd: SessionCommand) -> Result<Changed, CommandError> {
    use SessionCommand as C;
    match cmd {
        C::OpenView { recording, name } => views::open_view(doc, recording, name),
        C::CopyView { view, channels, name } => views::copy_view(doc, view, channels, name),
        C::CloseView { view } => views::close_view(doc, view),
        C::RenameView { view, name } => views::rename_view(doc, view, name),
        C::SelectView { view } => views::select_view(doc, view),
        C::AddOp { view, node, index, id } => views::add_op(doc, view, node, index, id),
        C::AddStep { view, op, params, index, id } => steps::add_step(doc, view, &op, params, index, id),
        C::SetStep { view, step, params } => steps::set_step(doc, view, step, params),
        C::SetOp { view, op, node } => views::set_op(doc, view, op, node),
        C::EnableOp { view, op, enabled } => views::enable_op(doc, view, op, enabled),
        C::RemoveOp { view, op } => views::remove_op(doc, view, op),
        C::TakeVersion { step, version } => graph::take_version(doc, step, version),
        C::MoveOp { view, op, index } => views::move_op(doc, view, op, index),
        C::SetDisplay { view, display } => views::set_display(doc, view, display),
        C::SetPluginData { view, plugin, data } => views::set_plugin_data(doc, view, plugin, data),
        C::AddNode { kind, x, y, id, after } => graph::add_node(doc, kind, x, y, id, after),
        C::SetGraph { graph } => graph::set_graph(doc, graph),
        C::RemoveNodes { nodes } => graph::remove_nodes(doc, nodes),
        C::MoveNodes { moves } => graph::move_nodes(doc, moves),
        C::Connect { from, to } => graph::connect(doc, from, to),
        C::Disconnect { to } => graph::disconnect(doc, to),
        C::SetNode { id, node } => graph::set_node(doc, id, node),
        C::EnableNode { id, enabled } => graph::enable_node(doc, id, enabled),
        C::AddRecipe { recipe } => recipes::add_recipe(doc, recipe),
        C::MakeRecipe { nodes, name, labels } => recipes::make_recipe(doc, nodes, name, labels),
        C::SetRecipeOverride { id, key, value } => recipes::set_recipe_override(doc, id, key, value),
        C::SetRecipeOp { recipe, op, node } => recipes::set_recipe_op(doc, recipe, op, node),
        C::SetRecipeInfo { recipe, name, labels, description } => {
            recipes::set_recipe_info(doc, recipe, name, labels, description)
        }
        C::Ungroup { id } => recipes::ungroup(doc, id),
        C::SetEpoch { epoch } => timeline::set_epoch(doc, epoch),
        C::RemoveEpoch { id } => timeline::remove_epoch(doc, id),
        C::SetEpochs { epochs } => timeline::set_epochs(doc, epochs),
        C::SetEventSet { set } => timeline::set_event_set(doc, set),
        C::RemoveEventSet { id } => timeline::remove_event_set(doc, id),
        C::PlaceRecording { path, source, start_sec } => timeline::place_recording(doc, path, source, start_sec),
        C::UnplaceRecording { path } => timeline::unplace_recording(doc, path),
        C::SetSource { id, recording } => graph::set_source(doc, id, recording),
        C::KeepOriginal { name, keep } => {
            doc.keep_original.retain(|n| *n != name);
            if keep {
                doc.keep_original.push(name);
            }
            Ok(Changed::Files)
        }
        C::SetVideo { name, display } => {
            if display.is_null() {
                doc.videos.remove(&name);
            } else {
                doc.videos.insert(name, display);
            }
            Ok(Changed::Files)
        }
    }
}

/// A new view node, with a fresh derived-signal UUID (`drv/<drv_id>_drv_<source>.minmax`).
pub fn view_kind(name: String) -> NodeKind {
    NodeKind::View {
        name,
        drv_id: Some(dspk::view::new_uuid()),
        display: DisplayDoc::default(),
        plugins: Default::default(),
    }
}

/// `id` for a new `what` (op, node), when nothing has it yet.
fn free_id(doc: &SessionDoc, what: &str, id: String) -> Result<String, CommandError> {
    if doc.graph.contains(&id) || doc.view(&id).is_some() || id == "read" || id == "write" {
        return Err(CommandError::Invalid(format!("{what} id {id:?} is taken")));
    }
    Ok(id)
}

fn source_id(doc: &SessionDoc) -> String {
    doc.graph.numbered_id("s", |id| doc.view(id).is_some())
}

fn check_channels(channels: &Option<Vec<usize>>) -> Result<(), CommandError> {
    if channels.as_ref().is_some_and(Vec::is_empty) {
        return Err(CommandError::Invalid("a view needs at least one channel".into()));
    }
    Ok(())
}

/// Processing nodes run on the visible window and in the written output; `read` / `write` are the
/// view's recording and its write step, and `resample` changes the timeline (not in v1 views).
fn check_processing(node: &Node) -> Result<(), CommandError> {
    match node {
        Node::Read { .. } | Node::Write { .. } | Node::Resample { .. } => {
            Err(CommandError::Invalid(format!("{} is not an op of a view", op_name(node))))
        }
        _ => node.stage().map(|_| ()).map_err(|e| CommandError::Invalid(e.to_string())),
    }
}

fn node<'a>(doc: &'a SessionDoc, id: &str) -> Result<&'a GraphNode, CommandError> {
    doc.graph.node(id).ok_or_else(|| CommandError::NoNode(id.to_string()))
}

/// The view node `view`.
fn view_node<'a>(doc: &'a mut SessionDoc, view: &str) -> Result<&'a mut GraphNode, CommandError> {
    match doc.graph.node_mut(view) {
        Some(n) if matches!(n.kind, NodeKind::View { .. }) => Ok(n),
        _ => Err(CommandError::NoView(view.to_string())),
    }
}

/// `view`'s chain `[source, op…, view]`.
fn view_path(doc: &mut SessionDoc, view: &str) -> Result<Vec<String>, CommandError> {
    view_node(doc, view)?;
    doc.graph.path(view).ok_or_else(|| CommandError::Invalid(format!("view {view:?} is not connected to a recording")))
}

/// Op `op` on `view`'s chain.
fn chain_op<'a>(doc: &'a mut SessionDoc, view: &str, op: &str) -> Result<&'a mut GraphNode, CommandError> {
    let path = view_path(doc, view)?;
    if !path[1..path.len() - 1].iter().any(|n| n == op) {
        return Err(CommandError::NoOp { view: view.to_string(), op: op.to_string() });
    }
    doc.graph.node_mut(op).ok_or_else(|| CommandError::NoOp { view: view.to_string(), op: op.to_string() })
}

#[cfg(test)]
mod tests;
