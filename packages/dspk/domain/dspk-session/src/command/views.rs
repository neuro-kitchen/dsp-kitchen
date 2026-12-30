//! Commands on views: opening, copying and closing them, their chain of ops, display and plugin
//! data.

use dspk_pipeline::Node;

use super::{
    Changed, CommandError, chain_op, check_channels, check_processing, free_id, node, source_id, view_kind, view_node,
    view_path,
};
use crate::graph::{COLUMN, GraphNode, NodeKind};
use crate::session::{DisplayDoc, RecordingRef, SessionDoc};

pub(super) fn open_view(
    doc: &mut SessionDoc,
    recording: RecordingRef,
    name: Option<String>,
) -> Result<Changed, CommandError> {
    check_channels(&recording.channels)?;
    let name = name.unwrap_or_else(|| crate::session::view_name(&recording));
    let y = doc.graph.next_row();
    let s = source_id(doc);
    let v = doc.new_view_id();
    doc.graph.nodes.push(GraphNode { id: s.clone(), x: 0.0, y, kind: NodeKind::Source { recording } });
    doc.graph.nodes.push(GraphNode { id: v.clone(), x: COLUMN, y, kind: view_kind(name) });
    doc.graph.connect(&s, &v).map_err(CommandError::Invalid)?;
    doc.active_view = Some(v);
    Ok(Changed::Views)
}

pub(super) fn copy_view(
    doc: &mut SessionDoc,
    view: String,
    channels: Option<Vec<usize>>,
    name: Option<String>,
) -> Result<Changed, CommandError> {
    let path = view_path(doc, &view)?;
    let NodeKind::Source { recording } = node(doc, &path[0])?.kind.clone() else {
        unreachable!("a path starts at a source")
    };
    let NodeKind::View { name: old, display, plugins, .. } = node(doc, &view)?.kind.clone() else {
        unreachable!("checked by view_path")
    };
    check_channels(&channels)?;
    let y = doc.graph.next_row();
    let source = match channels {
        Some(subset) => {
            // `subset` indexes the source; a copy of a subset view must stay inside it
            if let Some(parent) = &recording.channels {
                if let Some(c) = subset.iter().find(|c| !parent.contains(c)) {
                    return Err(CommandError::Invalid(format!("channel {c} is not read by view {view:?}")));
                }
            }
            let s = source_id(doc);
            let recording = RecordingRef { channels: Some(subset), ..recording };
            doc.graph.nodes.push(GraphNode { id: s.clone(), x: 0.0, y, kind: NodeKind::Source { recording } });
            s
        }
        None => path[0].clone(),
    };
    // Its own copy of the chain (edits to it leave the original alone)
    let mut last = source;
    let mut x = COLUMN;
    for op in &path[1..path.len() - 1] {
        let kind = node(doc, op)?.kind.clone();
        let NodeKind::Op { node: n, .. } = &kind else { continue };
        let id = doc.new_op_id(n);
        doc.graph.nodes.push(GraphNode { id: id.clone(), x, y, kind });
        doc.graph.connect(&last, &id).map_err(CommandError::Invalid)?;
        last = id;
        x += COLUMN;
    }
    let v = doc.new_view_id();
    let name = name.unwrap_or_else(|| format!("{old} (copy)"));
    doc.graph.nodes.push(GraphNode {
        id: v.clone(),
        x,
        y,
        kind: NodeKind::View { name, drv_id: Some(dspk::view::new_uuid()), display, plugins },
    });
    doc.graph.connect(&last, &v).map_err(CommandError::Invalid)?;
    doc.active_view = Some(v);
    Ok(Changed::Views)
}

pub(super) fn close_view(doc: &mut SessionDoc, view: String) -> Result<Changed, CommandError> {
    view_node(doc, &view)?;
    let mut cur = doc.graph.input(&view).map(str::to_string);
    doc.graph.remove(&view);
    // What fed only this view goes with it
    while let Some(id) = cur {
        if !doc.graph.outputs(&id).is_empty() {
            break;
        }
        cur = doc.graph.input(&id).map(str::to_string);
        doc.graph.remove(&id);
    }
    if doc.active_view.as_deref() == Some(view.as_str()) {
        let i = doc.views.iter().position(|v| v.id == view).unwrap_or(0);
        let rest: Vec<String> = doc.views.iter().filter(|v| v.id != view).map(|v| v.id.clone()).collect();
        doc.active_view = rest.get(i.min(rest.len().saturating_sub(1))).cloned();
    }
    Ok(Changed::Views)
}

pub(super) fn rename_view(doc: &mut SessionDoc, view: String, name: String) -> Result<Changed, CommandError> {
    if let NodeKind::View { name: n, .. } = &mut view_node(doc, &view)?.kind {
        *n = name;
    }
    Ok(Changed::Views)
}

pub(super) fn select_view(doc: &mut SessionDoc, view: String) -> Result<Changed, CommandError> {
    view_path(doc, &view)?;
    doc.active_view = Some(view);
    Ok(Changed::Views)
}

pub(super) fn add_op(
    doc: &mut SessionDoc,
    view: String,
    mut op: Node,
    index: Option<usize>,
    id: Option<String>,
) -> Result<Changed, CommandError> {
    op.pin_newest();
    check_processing(&op)?;
    let id = match id {
        Some(id) => free_id(doc, "op", id)?,
        None => doc.new_op_id(&op),
    };
    put_in_chain(doc, view, NodeKind::Op { enabled: true, node: op }, index, id)
}

/// Puts a new node `id` at `index` (default: the end) of `view`'s chain.
pub(super) fn put_in_chain(
    doc: &mut SessionDoc,
    view: String,
    kind: NodeKind,
    index: Option<usize>,
    id: String,
) -> Result<Changed, CommandError> {
    let path = view_path(doc, &view)?;
    let ops = path.len() - 2;
    let at = index.unwrap_or(ops).min(ops);
    let (x, y) = node(doc, &path[at + 1]).map(|n| (n.x, n.y))?;
    // Room for it: what follows on this chain moves one column right
    for later in &path[at + 1..] {
        if let Some(n) = doc.graph.node_mut(later) {
            n.x += COLUMN;
        }
    }
    doc.graph.nodes.push(GraphNode { id: id.clone(), x, y, kind });
    doc.graph.splice(&path[at], &path[at + 1], &id);
    Ok(Changed::Ops(view))
}

pub(super) fn set_op(doc: &mut SessionDoc, view: String, op: String, mut n: Node) -> Result<Changed, CommandError> {
    check_processing(&n)?;
    if let NodeKind::Op { node, .. } = &mut chain_op(doc, &view, &op)?.kind {
        crate::versions::pin_as(&mut n, Some(&*node));
        *node = n;
    }
    Ok(Changed::Ops(view))
}

pub(super) fn enable_op(
    doc: &mut SessionDoc,
    view: String,
    op: String,
    enabled: bool,
) -> Result<Changed, CommandError> {
    if let NodeKind::Op { enabled: e, .. } = &mut chain_op(doc, &view, &op)?.kind {
        *e = enabled;
    }
    Ok(Changed::Ops(view))
}

pub(super) fn remove_op(doc: &mut SessionDoc, view: String, op: String) -> Result<Changed, CommandError> {
    chain_op(doc, &view, &op)?;
    doc.graph.remove_bridging(&op);
    Ok(Changed::Ops(view))
}

pub(super) fn move_op(doc: &mut SessionDoc, view: String, op: String, index: usize) -> Result<Changed, CommandError> {
    chain_op(doc, &view, &op)?;
    if doc.graph.outputs(&op).len() > 1 {
        return Err(CommandError::Invalid(format!("{op} feeds other chains too: move it on the Pipeline canvas")));
    }
    doc.graph.unlink_bridging(&op);
    let path = view_path(doc, &view)?;
    let at = index.min(path.len() - 2);
    doc.graph.splice(&path[at], &path[at + 1], &op);
    Ok(Changed::Ops(view))
}

pub(super) fn set_display(doc: &mut SessionDoc, view: String, display: DisplayDoc) -> Result<Changed, CommandError> {
    if display.lanes == 0 || !(display.gain.is_finite() && display.gain > 0.0) {
        return Err(CommandError::Invalid("display: lanes ≥ 1 and gain > 0".into()));
    }
    if let NodeKind::View { display: d, .. } = &mut view_node(doc, &view)?.kind {
        *d = display;
    }
    Ok(Changed::Display(view))
}

pub(super) fn set_plugin_data(
    doc: &mut SessionDoc,
    view: String,
    plugin: String,
    data: serde_json::Value,
) -> Result<Changed, CommandError> {
    if let NodeKind::View { plugins, .. } = &mut view_node(doc, &view)?.kind {
        if data.is_null() {
            plugins.remove(&plugin);
        } else {
            plugins.insert(plugin.clone(), data);
        }
    }
    Ok(Changed::Plugin(view, plugin))
}
