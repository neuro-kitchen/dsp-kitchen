//! What a session's steps were made with and what is newer ([`updates`]): a step keeps the version of
//! its operation ([`dspk_pipeline::versions`]) until an edit takes another
//! ([`crate::command::SessionCommand::TakeVersion`]). A pinned older version is a choice, not a
//! problem: nothing here changes a document.

use dspk_pipeline::Node;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::graph::{GraphDoc, NodeKind};
use crate::recipe::RecipeDoc;
use crate::session::SessionDoc;

/// A step whose operation has a newer version than the one it was made with.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Update {
    /// The step, as its view's `ops` name it (`iir`; an operation of a recipe's use: `<step>.<op>`).
    pub step: String,
    /// The views whose chain it is in.
    pub views: Vec<String>,
    /// The recipe it belongs to: taking a version there changes every use of the recipe.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recipe: Option<String>,
    /// Its operation (`iir`).
    pub op: String,
    /// The version it computes with.
    pub pinned: u32,
    /// The newest version there is.
    pub newest: u32,
    /// What changed since and why.
    pub changed: String,
}

/// The update of `node`, when it does not compute with its operation's newest version.
pub fn update_of(step: &str, node: &Node) -> Option<Update> {
    let changed: Vec<&str> = node.changes().map(|v| v.changed).collect();
    (!changed.is_empty()).then(|| Update {
        step: step.to_string(),
        views: Vec::new(),
        recipe: None,
        op: node.op_name().to_string(),
        pinned: node.version(),
        newest: node.newest(),
        changed: changed.join(" "),
    })
}

/// Every step of `doc` that has a newer version, in the graph's order.
pub fn updates(doc: &SessionDoc) -> Vec<Update> {
    let mut found: Vec<Update> = Vec::new();
    for n in &doc.graph.nodes {
        match &n.kind {
            NodeKind::Op { node, .. } => found.extend(update_of(&n.id, node)),
            NodeKind::Recipe { recipe, overrides, .. } => {
                let ops = doc.recipes.get(recipe).map(|def| def.ops_with(overrides)).unwrap_or_default();
                found.extend(ops.iter().filter_map(|op| {
                    let update = update_of(&format!("{}.{}", n.id, op.id), &op.node)?;
                    Some(Update { recipe: Some(recipe.clone()), ..update })
                }));
            }
            _ => {}
        }
    }
    for update in &mut found {
        let of = doc.views.iter().filter(|v| v.op(&update.step).is_some());
        update.views = of.map(|v| v.id.clone()).collect();
    }
    found
}

/// Pins `new`, put where `old` was, when it says no version: to `old`'s when it is the same
/// operation (its parameters were edited), else to the newest (another operation: a new step).
pub(crate) fn pin_as(new: &mut Node, old: Option<&Node>) {
    match old.filter(|old| old.op_name() == new.op_name()) {
        Some(old) => new.pin_if_none(old.version()),
        None => new.pin_newest(),
    }
}

/// [`pin_as`] for every step of `graph`, which replaces `old`.
pub(crate) fn pin_graph(graph: &mut GraphDoc, old: &GraphDoc) {
    for n in &mut graph.nodes {
        if let NodeKind::Op { node, .. } = &mut n.kind {
            let was = old.node(&n.id).and_then(|old| match &old.kind {
                NodeKind::Op { node, .. } => Some(node),
                _ => None,
            });
            pin_as(node, was);
        }
    }
}

/// Pins the steps read from a file that say no version to version 1: the project was made before
/// versions were kept, with what version 1 computes.
pub(crate) fn pin_read(doc: &mut SessionDoc) {
    for n in &mut doc.graph.nodes {
        if let NodeKind::Op { node, .. } = &mut n.kind {
            node.pin_first();
        }
    }
    doc.recipes.values_mut().for_each(pin_recipe);
    // A document with views only: its graph is made of them
    doc.views.iter_mut().flat_map(|v| &mut v.ops).for_each(|op| op.node.pin_first());
}

/// As [`pin_read`], for a recipe's file.
pub(crate) fn pin_recipe(recipe: &mut RecipeDoc) {
    recipe.ops.iter_mut().for_each(|op| op.node.pin_first());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recipe::RecipeError;
    use crate::session::SessionError;

    /// A project's session and a library recipe as dspk 0.0.17 wrote them.
    const SESSION: &str = include_str!("../tests/data/v0.0.17/session.json");
    const RECIPE: &str = include_str!("../tests/data/v0.0.17/emg-envelope.recipe.json");

    #[test]
    fn files_of_0_0_17_are_read_with_version_1_and_written_the_same() {
        let doc = SessionDoc::from_json(SESSION).unwrap();
        let steps: Vec<(&str, u32)> =
            doc.views.iter().flat_map(|v| &v.ops).map(|o| (o.id.as_str(), o.node.version())).collect();
        assert_eq!(steps.len(), 6);
        assert!(steps.iter().all(|(_, version)| *version == 1), "{steps:?}");
        // As values: every field is still there, and none is new
        let value = |text: &str| serde_json::from_str::<serde_json::Value>(text).unwrap();
        assert_eq!(value(&doc.to_json()), value(SESSION));
        let recipe = RecipeDoc::from_json(RECIPE).unwrap();
        assert_eq!(serde_json::to_value(&recipe).unwrap(), value(RECIPE));
        assert_eq!(doc.recipes["EMG envelope"], recipe);
    }

    #[test]
    fn a_newer_form_is_refused_and_not_written_over() {
        let newer = SESSION.replacen("\"dspk_session\": 1", "\"dspk_session\": 2", 1);
        let why = SessionDoc::from_json(&newer).unwrap_err();
        assert!(matches!(why, SessionError::Newer(_)) && why.to_string().contains("update dspk"), "{why}");
        let why = RecipeDoc::from_json(&RECIPE.replacen("\"dspk_recipe\": 1", "\"dspk_recipe\": 9", 1)).unwrap_err();
        assert!(matches!(why, RecipeError::Newer(_)), "{why}");
        // A step of a version this dspk does not have: the sentence, not a list of fields
        let step = SESSION.replacen("\"op\": \"cmr\"", "\"op\": \"cmr\", \"version\": 7", 1);
        let why = SessionDoc::from_json(&step).unwrap_err().to_string();
        assert!(why.contains("version 7 of cmr") && why.contains("update dspk"), "{why}");

        let path = std::env::temp_dir().join(format!("dspk_newer_{}", std::process::id())).join("session.json");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, &newer).unwrap();
        assert!(SessionDoc::default().save(&path).is_err());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), newer, "left as it was");
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }

    #[test]
    fn the_ops_of_today_have_nothing_newer() {
        assert_eq!(updates(&SessionDoc::from_json(SESSION).unwrap()), []);
    }
}
