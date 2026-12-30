//! Commands on recipes: made from a selection, edited, overridden by a use, ungrouped.

use dspk_pipeline::Node;

use super::{Changed, CommandError, check_processing, node};
use crate::graph::{COLUMN, GraphNode, NodeKind};
use crate::recipe::RecipeDoc;
use crate::session::SessionDoc;

pub(super) fn add_recipe(doc: &mut SessionDoc, mut recipe: RecipeDoc) -> Result<Changed, CommandError> {
    if recipe.name.trim().is_empty() {
        return Err(CommandError::Invalid("a recipe needs a name".into()));
    }
    for op in &mut recipe.ops {
        op.node.pin_newest();
        check_processing(&op.node)?;
    }
    doc.recipes.insert(recipe.name.clone(), recipe);
    Ok(Changed::Graph)
}

pub(super) fn make_recipe(
    doc: &mut SessionDoc,
    nodes: Vec<String>,
    name: String,
    labels: Vec<String>,
) -> Result<Changed, CommandError> {
    let name = name.trim().to_string();
    if name.is_empty() || doc.recipes.contains_key(&name) {
        return Err(CommandError::Invalid(format!("recipe name {name:?} is empty or taken")));
    }
    let order = chain_order(doc, &nodes)?;
    let ops: Vec<crate::session::OpDoc> = order
        .iter()
        .map(|id| match &doc.graph.node(id).expect("checked").kind {
            NodeKind::Op { enabled, node } => {
                crate::session::OpDoc { id: id.clone(), enabled: *enabled, node: node.clone() }
            }
            _ => unreachable!("checked: ops only"),
        })
        .collect();
    let (head, tail) = (order[0].clone(), order[order.len() - 1].clone());
    let input = doc.graph.input(&head).map(str::to_string);
    let outputs: Vec<String> = doc.graph.outputs(&tail).into_iter().map(str::to_string).collect();
    let (x, y) = node(doc, &head).map(|n| (n.x, n.y))?;
    let id = doc.graph.fresh_id(&crate::recipe::file_stem(&name).replace('-', "_"));
    let mut labels = labels;
    if labels.is_empty() {
        let mut fams: Vec<String> = ops.iter().map(|o| crate::session::op_family(&o.node).to_string()).collect();
        fams.dedup();
        labels = fams;
    }
    doc.recipes.insert(name.clone(), RecipeDoc::new(name.clone(), labels, ops));
    for n in &order {
        doc.graph.remove(n);
    }
    doc.graph.nodes.push(GraphNode {
        id: id.clone(),
        x,
        y,
        kind: NodeKind::Recipe { recipe: name, enabled: true, overrides: Default::default() },
    });
    if let Some(i) = input {
        doc.graph.connect(&i, &id).map_err(CommandError::Invalid)?;
    }
    for o in outputs {
        doc.graph.connect(&id, &o).map_err(CommandError::Invalid)?;
    }
    Ok(Changed::Graph)
}

pub(super) fn set_recipe_override(
    doc: &mut SessionDoc,
    id: String,
    key: String,
    value: serde_json::Value,
) -> Result<Changed, CommandError> {
    let recipe = match &node(doc, &id)?.kind {
        NodeKind::Recipe { recipe, .. } => recipe.clone(),
        _ => return Err(CommandError::Invalid(format!("{id} is not a recipe"))),
    };
    if key.ends_with(".version") {
        return Err(CommandError::Invalid(format!(
            "{key} is not a parameter: another version is taken by take_version"
        )));
    }
    let def = recipe_of(doc, &recipe)?.clone();
    let Some(NodeKind::Recipe { overrides, .. }) = doc.graph.node_mut(&id).map(|n| &mut n.kind) else { unreachable!() };
    if value.is_null() {
        overrides.remove(&key);
    } else {
        overrides.insert(key.clone(), value);
    }
    // The values must still make valid ops
    for op in def.try_ops_with(overrides).map_err(CommandError::Invalid)? {
        check_processing(&op.node)?;
    }
    Ok(Changed::Graph)
}

pub(super) fn set_recipe_op(
    doc: &mut SessionDoc,
    recipe: String,
    op: String,
    mut n: Node,
) -> Result<Changed, CommandError> {
    check_processing(&n)?;
    let def = doc.recipes.get_mut(&recipe).ok_or_else(|| no_recipe(&recipe))?;
    let slot = def
        .ops
        .iter_mut()
        .find(|o| o.id == op)
        .ok_or_else(|| CommandError::Invalid(format!("recipe {recipe:?} has no op {op:?}")))?;
    crate::versions::pin_as(&mut n, Some(&slot.node));
    slot.node = n;
    def.version += 1;
    Ok(Changed::Graph)
}

pub(super) fn set_recipe_info(
    doc: &mut SessionDoc,
    recipe: String,
    name: String,
    labels: Vec<String>,
    description: String,
) -> Result<Changed, CommandError> {
    let name = name.trim().to_string();
    if name.is_empty() || (name != recipe && doc.recipes.contains_key(&name)) {
        return Err(CommandError::Invalid(format!("recipe name {name:?} is empty or taken")));
    }
    let mut def = doc.recipes.remove(&recipe).ok_or_else(|| no_recipe(&recipe))?;
    def.name = name.clone();
    def.labels = labels;
    def.description = description;
    def.version += 1;
    doc.recipes.insert(name.clone(), def);
    for n in &mut doc.graph.nodes {
        if let NodeKind::Recipe { recipe: r, .. } = &mut n.kind {
            if *r == recipe {
                *r = name.clone();
            }
        }
    }
    Ok(Changed::Graph)
}

pub(super) fn ungroup(doc: &mut SessionDoc, id: String) -> Result<Changed, CommandError> {
    let (recipe, enabled, overrides, x, y) = match &node(doc, &id)?.kind {
        NodeKind::Recipe { recipe, enabled, overrides } => {
            (recipe.clone(), *enabled, overrides.clone(), node(doc, &id)?.x, node(doc, &id)?.y)
        }
        _ => return Err(CommandError::Invalid(format!("{id} is not a recipe"))),
    };
    let def = recipe_of(doc, &recipe)?.clone();
    let input = doc.graph.input(&id).map(str::to_string);
    let outputs: Vec<String> = doc.graph.outputs(&id).into_iter().map(str::to_string).collect();
    doc.graph.remove(&id);
    let mut last = input;
    for (k, op) in def.ops_with(&overrides).into_iter().enumerate() {
        let nid = doc.new_op_id(&op.node);
        doc.graph.nodes.push(GraphNode {
            id: nid.clone(),
            x: x + k as f32 * COLUMN,
            y,
            kind: NodeKind::Op { enabled: op.enabled && enabled, node: op.node },
        });
        if let Some(l) = &last {
            doc.graph.connect(l, &nid).map_err(CommandError::Invalid)?;
        }
        last = Some(nid);
    }
    if let Some(l) = last {
        for o in outputs {
            doc.graph.connect(&l, &o).map_err(CommandError::Invalid)?;
        }
    }
    Ok(Changed::Graph)
}

fn no_recipe(name: &str) -> CommandError {
    CommandError::Invalid(format!("no recipe {name:?}"))
}

fn recipe_of<'a>(doc: &'a SessionDoc, name: &str) -> Result<&'a RecipeDoc, CommandError> {
    doc.recipes.get(name).ok_or_else(|| no_recipe(name))
}

/// `nodes` (op nodes) in chain order: one enters the group from outside, each leads to the next.
fn chain_order(doc: &SessionDoc, nodes: &[String]) -> Result<Vec<String>, CommandError> {
    let bad = |m: &str| Err(CommandError::Invalid(format!("a recipe is made of a chain of ops: {m}")));
    if nodes.is_empty() {
        return bad("nothing selected");
    }
    for id in nodes {
        if !matches!(node(doc, id)?.kind, NodeKind::Op { .. }) {
            return bad(&format!("{id} is not an op"));
        }
    }
    let inside = |id: &str| nodes.iter().any(|n| n == id);
    let heads: Vec<&String> = nodes.iter().filter(|n| !doc.graph.input(n).is_some_and(inside)).collect();
    if heads.len() != 1 {
        return bad("the selection must be one chain");
    }
    let mut order = vec![heads[0].clone()];
    while order.len() < nodes.len() {
        let next: Vec<&str> =
            doc.graph.outputs(order.last().expect("non-empty")).into_iter().filter(|o| inside(o)).collect();
        match next.as_slice() {
            [one] if doc.graph.outputs(order.last().expect("non-empty")).len() == 1 => order.push(one.to_string()),
            _ => return bad("the selection branches or has gaps"),
        }
    }
    Ok(order)
}
