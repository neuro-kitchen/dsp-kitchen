//! Commands on the graph itself (the Pipeline canvas): nodes, edges and their places.

use dspk_pipeline::Node;

use super::{Changed, CommandError, NodeMove, check_channels, check_processing, free_id, node, source_id};
use crate::graph::{GraphDoc, GraphNode, NodeKind};
use crate::session::{RecordingRef, SessionDoc};

pub(super) fn add_node(
    doc: &mut SessionDoc,
    kind: NodeKind,
    x: f32,
    y: f32,
    id: Option<String>,
    after: Option<String>,
) -> Result<Changed, CommandError> {
    let id = match id {
        Some(id) => free_id(doc, "node", id)?,
        None => match &kind {
            NodeKind::Source { .. } => source_id(doc),
            NodeKind::Op { node, .. } => doc.new_op_id(node),
            NodeKind::View { .. } => doc.new_view_id(),
            NodeKind::Write {} => doc.graph.numbered_id("w", |id| doc.view(id).is_some()),
            NodeKind::Recipe { recipe, .. } => doc.graph.fresh_id(&crate::recipe::file_stem(recipe).replace('-', "_")),
        },
    };
    match &kind {
        NodeKind::Op { node, .. } => check_processing(node)?,
        NodeKind::Recipe { recipe, .. } if !doc.recipes.contains_key(recipe) => {
            return Err(CommandError::Invalid(format!("no recipe {recipe:?} in the session")));
        }
        NodeKind::Source { recording } => check_channels(&recording.channels)?,
        _ => {}
    }
    doc.graph.nodes.push(GraphNode { id: id.clone(), x, y, kind });
    if let Some(from) = after {
        doc.graph.connect(&from, &id).map_err(CommandError::Invalid)?;
    }
    Ok(Changed::Graph)
}

pub(super) fn set_graph(doc: &mut SessionDoc, graph: GraphDoc) -> Result<Changed, CommandError> {
    check_graph(&graph, &doc.recipes)?;
    doc.graph = graph;
    Ok(Changed::Graph)
}

pub(super) fn remove_nodes(doc: &mut SessionDoc, nodes: Vec<String>) -> Result<Changed, CommandError> {
    for id in &nodes {
        node(doc, id)?;
    }
    for id in &nodes {
        doc.graph.remove(id);
    }
    Ok(Changed::Graph)
}

pub(super) fn move_nodes(doc: &mut SessionDoc, moves: Vec<NodeMove>) -> Result<Changed, CommandError> {
    for m in moves {
        let n = doc.graph.node_mut(&m.id).ok_or_else(|| CommandError::NoNode(m.id.clone()))?;
        if !(m.x.is_finite() && m.y.is_finite()) {
            return Err(CommandError::Invalid("node positions are numbers".into()));
        }
        (n.x, n.y) = (m.x, m.y);
    }
    Ok(Changed::Graph)
}

pub(super) fn connect(doc: &mut SessionDoc, from: String, to: String) -> Result<Changed, CommandError> {
    doc.graph.connect(&from, &to).map_err(CommandError::Invalid)?;
    Ok(Changed::Graph)
}

pub(super) fn disconnect(doc: &mut SessionDoc, to: String) -> Result<Changed, CommandError> {
    node(doc, &to)?;
    doc.graph.disconnect(&to);
    Ok(Changed::Graph)
}

pub(super) fn set_node(doc: &mut SessionDoc, id: String, n: Node) -> Result<Changed, CommandError> {
    check_processing(&n)?;
    match &mut doc.graph.node_mut(&id).ok_or_else(|| CommandError::NoNode(id.clone()))?.kind {
        NodeKind::Op { node, .. } => *node = n,
        _ => return Err(CommandError::Invalid(format!("{id} is not an op"))),
    }
    Ok(Changed::Graph)
}

pub(super) fn enable_node(doc: &mut SessionDoc, id: String, enabled: bool) -> Result<Changed, CommandError> {
    match &mut doc.graph.node_mut(&id).ok_or_else(|| CommandError::NoNode(id.clone()))?.kind {
        NodeKind::Op { enabled: e, .. } | NodeKind::Recipe { enabled: e, .. } => *e = enabled,
        _ => return Err(CommandError::Invalid(format!("{id} is not an op"))),
    }
    Ok(Changed::Graph)
}

pub(super) fn set_source(doc: &mut SessionDoc, id: String, recording: RecordingRef) -> Result<Changed, CommandError> {
    check_channels(&recording.channels)?;
    match &mut doc.graph.node_mut(&id).ok_or_else(|| CommandError::NoNode(id.clone()))?.kind {
        NodeKind::Source { recording: r } => *r = recording,
        _ => return Err(CommandError::Invalid(format!("{id} is not a recording"))),
    }
    Ok(Changed::Graph)
}

/// Whether `graph` is one the commands could have made (see [`SessionCommand::SetGraph`]).
fn check_graph(graph: &GraphDoc, recipes: &crate::graph::Recipes) -> Result<(), CommandError> {
    let bad = |m: String| Err(CommandError::Invalid(m));
    let mut ids = std::collections::BTreeSet::new();
    for n in &graph.nodes {
        if !ids.insert(n.id.as_str()) {
            return bad(format!("two nodes are called {}", n.id));
        }
        if let NodeKind::Recipe { recipe, .. } = &n.kind
            && !recipes.contains_key(recipe)
        {
            return bad(format!("{}: no recipe {recipe}", n.id));
        }
    }
    let mut fed = std::collections::BTreeSet::new();
    for e in &graph.edges {
        let (Some(from), Some(to)) = (graph.node(&e.from), graph.node(&e.to)) else {
            return bad(format!("{} → {}: not two nodes of the graph", e.from, e.to));
        };
        if !from.kind.has_output() || !to.kind.has_input() {
            return bad(format!("{} cannot feed {}", e.from, e.to));
        }
        if !fed.insert(e.to.as_str()) {
            return bad(format!("{} has two inputs", e.to));
        }
    }
    Ok(())
}
