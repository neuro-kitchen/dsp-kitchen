//! Steps of a view's chain by the catalog's names: an operation's id and its parameters as `ops`
//! lists them (an agent's way; the app sends whole nodes).

use std::collections::BTreeMap;

use kitchen_contract::ParamValue;

use super::{Changed, CommandError, chain_op, free_id, recipes, views};
use crate::catalog::template;
use crate::graph::NodeKind;
use crate::kitchen::{RECIPE_PREFIX, op_params, override_key, with_params};
use crate::session::SessionDoc;

type Params = BTreeMap<String, ParamValue>;

pub(super) fn add_step(
    doc: &mut SessionDoc,
    view: String,
    op: &str,
    params: Params,
    index: Option<usize>,
    id: Option<String>,
) -> Result<Changed, CommandError> {
    let Some(name) = op.strip_prefix(RECIPE_PREFIX) else {
        let start = template(op, &[]).ok_or_else(|| no_op(op))?;
        return views::add_op(doc, view, with(&start, &params)?, index, id);
    };
    if !doc.recipes.contains_key(name) {
        return Err(CommandError::Invalid(format!("the session has no recipe {name:?}: add it (add_recipe)")));
    }
    let id = match id {
        Some(id) => free_id(doc, "op", id)?,
        None => doc.graph.fresh_id(&crate::recipe::file_stem(name).replace('-', "_")),
    };
    let kind = NodeKind::Recipe { recipe: name.to_string(), enabled: true, overrides: BTreeMap::new() };
    views::put_in_chain(doc, view.clone(), kind, index, id.clone())?;
    override_with(doc, &id, params)?;
    Ok(Changed::Ops(view))
}

fn no_op(op: &str) -> CommandError {
    let there: std::collections::BTreeSet<String> = dspk_pipeline::ops::families()
        .iter()
        .flat_map(|family| &family.items)
        .filter_map(|item| item.node["op"].as_str().map(str::to_string))
        .collect();
    let there: Vec<String> = there.into_iter().collect();
    CommandError::Invalid(format!("no operation {op:?}: there are {}", there.join(", ")))
}

pub(super) fn set_step(
    doc: &mut SessionDoc,
    view: String,
    step: String,
    params: Params,
) -> Result<Changed, CommandError> {
    match &mut chain_op(doc, &view, &step)?.kind {
        NodeKind::Op { node, .. } => *node = with(node, &params)?,
        NodeKind::Recipe { .. } => override_with(doc, &step, params)?,
        _ => return Err(CommandError::NoOp { view, op: step }),
    }
    Ok(Changed::Ops(view))
}

fn override_with(doc: &mut SessionDoc, id: &str, params: Params) -> Result<(), CommandError> {
    for (name, value) in params {
        recipes::set_recipe_override(doc, id.to_string(), override_key(&name), value.to_json())?;
    }
    Ok(())
}

/// `node` with `params`; one it does not have is refused with those it has.
fn with(node: &dspk_pipeline::Node, params: &Params) -> Result<dspk_pipeline::Node, CommandError> {
    with_params(node, params).map_err(|why| {
        let (op, has) = op_params(node);
        let has: Vec<&str> = has.keys().map(String::as_str).collect();
        CommandError::Invalid(format!("{op}: {why}. Its parameters: {}", has.join(", ")))
    })
}
