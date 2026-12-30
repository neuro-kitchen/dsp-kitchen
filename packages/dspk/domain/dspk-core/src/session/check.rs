//! What an edit of a session is checked against: the files it may name, the operations there are,
//! what their parameters may be, the recording they are applied to.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use dspk_pipeline::Node;
use dspk_pipeline::ops::limits;
use dspk_session::catalog::check_node;
use dspk_session::command::SessionCommand;
use dspk_session::graph::NodeKind;
use dspk_session::kitchen::{RECIPE_PREFIX, op_params, script_path};
use dspk_session::session::{OpDoc, SessionDoc, ViewDoc};
use kitchen_client::{Reach, Reply, RuntimeError};
use kitchen_contract::{ParamValue, check_params};
use serde_json::Value;

use super::Around;
use crate::plug::{allowed, on_a_server};

impl Around {
    /// `command` with its files where whoever asks may name them, and a step's operation found: a
    /// recipe is given back, to be added to the session first.
    pub(super) fn placed(
        &self,
        mut command: SessionCommand,
        doc: &SessionDoc,
        reach: Reach,
    ) -> Reply<(Option<SessionCommand>, SessionCommand)> {
        let known = named(doc);
        for path in command.paths_mut() {
            if !known.contains(path.as_path()) && self.offers.script(path).is_none() {
                *path = allowed(&self.folder, &self.shared, reach, path)?;
            }
        }
        let mut recipe = None;
        match &mut command {
            SessionCommand::SetPluginData { data, .. } => self.place(data, &known, reach)?,
            SessionCommand::AddNode { kind: NodeKind::View { plugins, .. }, .. } => {
                plugins.values_mut().try_for_each(|data| self.place(data, &known, reach))?;
            }
            SessionCommand::SetGraph { graph } => {
                for node in &mut graph.nodes {
                    if let NodeKind::View { plugins, .. } = &mut node.kind {
                        plugins.values_mut().try_for_each(|data| self.place(data, &known, reach))?;
                    }
                }
            }
            SessionCommand::AddStep { op, params, .. } => {
                if let Some(path) = script_path(op) {
                    let script = self.offers.script(&path).ok_or_else(|| self.no_script(&path))?;
                    *params = check_params(&script.params, params)
                        .map_err(|why| RuntimeError::Invalid(format!("{}: {}", script.title, why.join("; "))))?;
                } else if let Some(name) = op.strip_prefix(RECIPE_PREFIX)
                    && !doc.recipes.contains_key(name)
                {
                    let found = self.offers.recipe(name).ok_or_else(|| {
                        let there: Vec<String> = self.offers.recipes().into_iter().map(|r| r.name).collect();
                        RuntimeError::Invalid(format!("no recipe {name:?}: there are {}", there.join(", ")))
                    })?;
                    recipe = Some(SessionCommand::AddRecipe { recipe: found });
                }
            }
            _ => {}
        }
        Ok((recipe, command))
    }

    fn no_script(&self, path: &Path) -> RuntimeError {
        let there: Vec<String> = self.offers.scripts().iter().map(|s| s.path.display().to_string()).collect();
        let there = if there.is_empty() { "none is".to_string() } else { there.join(", ") };
        RuntimeError::Invalid(format!("{} is not a script offered here: {there}", path.display()))
    }

    /// The files named in what a plug keeps for a view (its sorting): one in the folder by its whole
    /// path, one a client may not name refused.
    fn place(&self, data: &mut Value, known: &BTreeSet<PathBuf>, reach: Reach) -> Reply<()> {
        match data {
            Value::String(text) => {
                let path = Path::new(text.as_str());
                if known.contains(path) || on_a_server(path) && reach == Reach::Everything {
                    return Ok(());
                }
                let in_folder = path.extension().is_some() && self.folder.join(path).exists();
                if on_a_server(path) || (path.is_absolute() && reach == Reach::Clients) || in_folder {
                    *text = allowed(&self.folder, &self.shared, reach, path)?.to_string_lossy().into_owned();
                }
                Ok(())
            }
            Value::Array(items) => items.iter_mut().try_for_each(|item| self.place(item, known, reach)),
            Value::Object(fields) => fields.values_mut().try_for_each(|field| self.place(field, known, reach)),
            _ => Ok(()),
        }
    }

    /// Refuses what the edit from `before` to `after` made that cannot run.
    pub(super) fn check(&self, before: &SessionDoc, after: &SessionDoc, reach: Reach) -> Reply<()> {
        let had = nodes(before);
        for node in nodes(after).iter().filter(|node| !had.contains(node)) {
            check_node(node).map_err(RuntimeError::Invalid)?;
            if let Node::Script { path, params } = node {
                self.check_script(path, params, reach)?;
            }
        }
        for view in &after.views {
            let was = before.view(&view.id);
            if was.is_none_or(|was| was.recording != view.recording || was.ops != view.ops) {
                self.check_view(view, was, reach)?;
            }
        }
        Ok(())
    }

    /// A client runs the scripts offered, never a file it put in the folder.
    fn check_script(&self, path: &Path, params: &BTreeMap<String, Value>, reach: Reach) -> Reply<()> {
        let Some(script) = self.offers.script(path) else {
            return if reach == Reach::Clients { Err(self.no_script(path)) } else { Ok(()) };
        };
        let given = params.iter().filter_map(|(k, v)| Some((k.clone(), ParamValue::from_json(v)?))).collect();
        check_params(&script.params, &given)
            .map(|_| ())
            .map_err(|why| RuntimeError::Invalid(format!("{}: {}", script.title, why.join("; "))))
    }

    /// What a client asks of `view` can run: its recording is here and has the channels it reads, and
    /// its new steps fit the recording's rate. The program's user sees what a view draws, and may
    /// put a step first and set it after, or name a recording that is on another disk.
    fn check_view(&self, view: &ViewDoc, was: Option<&ViewDoc>, reach: Reach) -> Reply<()> {
        if reach == Reach::Everything {
            return Ok(());
        }
        let recording = &view.recording;
        let source = recording.source.as_deref().unwrap_or_default();
        let known = was.is_some_and(|was| was.recording == *recording);
        let read = match self.recordings.stored(&recording.path, source) {
            Ok(read) => read,
            Err(_) if known => return Ok(()),
            Err(why) => return Err(why),
        };
        let (channels, rate) = (read.info().channel_count(), read.info().sample_rate.rate_hz());
        if let Some(past) = recording.channels.iter().flatten().find(|c| **c >= channels) {
            return Err(RuntimeError::Invalid(format!(
                "no channel {past}: the recording has {channels}, from 0 to {}",
                channels.saturating_sub(1)
            )));
        }
        let had = |op: &OpDoc| known && was.is_some_and(|was| was.ops.contains(op));
        for step in view.ops.iter().filter(|op| !had(op)) {
            let (op, params) = op_params(&step.node);
            for (name, value) in params {
                let in_hz = limits(&op, &name).unit == Some("Hz");
                if let Some(value) = value.as_f64().filter(|v| in_hz && *v >= rate / 2.0) {
                    return Err(RuntimeError::Invalid(format!(
                        "{op}: {name} is below {} Hz, half of the recording's rate (got {value})",
                        rate / 2.0
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Every operation of `doc`: its steps, its recipes', and those with a use's own values.
fn nodes(doc: &SessionDoc) -> Vec<Node> {
    let recipes = doc.recipes.values().flat_map(|r| r.ops.iter().map(|op| op.node.clone()));
    let mut found: Vec<Node> = recipes.collect();
    for node in &doc.graph.nodes {
        match &node.kind {
            NodeKind::Op { node, .. } => found.push(node.clone()),
            NodeKind::Recipe { recipe, overrides, .. } => {
                let ops = doc.recipes.get(recipe).map(|r| r.ops_with(overrides)).unwrap_or_default();
                found.extend(ops.into_iter().map(|op| op.node));
            }
            _ => {}
        }
    }
    found
}

/// Every file `doc` names already: whoever put it there might.
fn named(doc: &SessionDoc) -> BTreeSet<PathBuf> {
    let mut graph = SessionCommand::SetGraph { graph: doc.graph.clone() };
    let mut found: BTreeSet<PathBuf> = graph.paths_mut().into_iter().map(|p| p.clone()).collect();
    found.extend(doc.epochs.iter().map(|e| e.recording.clone()));
    found.extend(doc.event_sets.iter().flat_map(|s| [s.recording.clone(), s.table.clone()]));
    found.extend(doc.placements.iter().map(|p| p.path.clone()));
    for data in doc.views.iter().flat_map(|v| v.plugins.values()) {
        texts(data, &mut found);
    }
    found
}

fn texts(data: &Value, found: &mut BTreeSet<PathBuf>) {
    match data {
        Value::String(text) => drop(found.insert(text.into())),
        Value::Array(items) => items.iter().for_each(|item| texts(item, found)),
        Value::Object(fields) => fields.values().for_each(|field| texts(field, found)),
        _ => {}
    }
}
