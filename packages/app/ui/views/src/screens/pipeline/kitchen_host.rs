//! The Pipeline workspace on kitchen's canvas (plan 56, P2/P3): dsp-kitchen's part
//! ([`DspkPipelineHost`]: its ops, recipes, presets, help, and runs) and the view that keeps
//! kitchen's document and the session's graph in step ([`KitchenPipeline`]). The session's graph
//! stays the truth: each edit made on the canvas becomes one session command
//! ([`SessionCommand::SetGraph`]), so undo, saving and Explore's views work as with dsp-kitchen's
//! own screen; a change made elsewhere (Explore, a command) is drawn again.
//!
//! The app's Pipeline workspace (plan 56, P4: dsp-kitchen's own canvas is gone). Its menus are
//! kitchen's with dsp-kitchen's File (recordings) and View; the Process menu's operations and
//! recipes land here ([`KitchenPipeline::add`], [`KitchenPipeline::add_recipe`]).

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use dspk_pipeline::script_info::ScriptInfo;
use gpui_kit::assets::IconName;
use gpui_kit::component::button::Button;
use gpui_kit::component::input::{Input, InputState};
use gpui_kit::component::{ActiveTheme as _, Sizable as _, v_flex};
use gpui_kit::{
    AnyView, App, AppContext as _, Context, Entity, IntoElement, ParentElement as _, Render, SharedString, Styled as _,
    WeakEntity, Window, div,
};
use kitchen_contract::ParamSpec;
use kitchen_contract::{Catalog, Pipeline};
use kitchen_pipeline::{
    ItemId, OpHelp, OpLink, PipelineDoc, PipelineHost, PipelineWorkspace, Preset, RecipeEntry, RecipeOrigin,
    SourceOption,
};

use super::catalog::{Template, catalog, type_name};
use super::kitchen_catalog::{
    RECIPES_FAMILY, SCRIPTS_FAMILY, call_line, help, kitchen_catalog, kitchen_presets, template,
};
use crate::data::store::{AppEvent, Store};
use crate::ui::param_editor::{Commit, EditNode as _, ParamEditor};
use crate::ui::widgets::{Section, row};
use dspk_session::command::{Changed, SessionCommand};
use dspk_session::graph::{GraphDoc, GraphNode, NodeKind};
use dspk_session::kitchen::{RECIPE_PREFIX, SIGNAL, VIEW_PREFIX, to_graph, to_pipeline};
use dspk_session::recipe::{RecipeDoc, builtin};
use dspk_session::session::RecordingRef;
use kitchen_shell::{CommandSpec, MenuItem, MenuSpec};

/// dsp-kitchen's part of kitchen's Pipeline workspace.
pub struct DspkPipelineHost {
    store: Entity<Store>,
    /// The channel table of each Remap node shown in the inspector, by node id.
    tables: RefCell<HashMap<String, AnyView>>,
    /// The recipe section of each recipe use shown in the inspector, by node id.
    recipes: RefCell<HashMap<String, AnyView>>,
    /// The part-of-the-recording section of each source shown in the inspector, by node id.
    ranges: RefCell<HashMap<String, AnyView>>,
}

impl DspkPipelineHost {
    pub fn new(store: Entity<Store>) -> Self {
        Self { store, tables: RefCell::default(), recipes: RefCell::default(), ranges: RefCell::default() }
    }

    /// The recordings loaded in the app, each as a source the canvas may add: a name free in the
    /// graph (the file's stem), and the recording.
    fn recording_sources(&self, cx: &App) -> Vec<(String, SharedString, RecordingRef)> {
        let s = self.store.read(cx);
        let g = &s.doc.graph;
        let mut taken: Vec<String> = g.nodes.iter().map(|n| n.id.clone()).collect();
        s.recordings()
            .filter_map(|r| {
                let path = r.path.clone()?;
                let stem: String = path
                    .file_stem()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "recording".into())
                    .chars()
                    .map(|c| if c.is_alphanumeric() { c } else { '_' })
                    .collect();
                let name = (1..)
                    .map(|i| if i == 1 { stem.clone() } else { format!("{stem}_{i}") })
                    .find(|n| !taken.contains(n))
                    .expect("names are unbounded");
                taken.push(name.clone());
                let file = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                let source = Some(r.sources.default_entry().id.clone());
                Some((
                    name,
                    format!("Recording: {file}").into(),
                    RecordingRef { path, source, channels: None, start_sec: None, end_sec: None },
                ))
            })
            .collect()
    }

    /// The session's recipes, then the built-in ones it does not define.
    fn recipes_of(&self, cx: &App) -> Vec<(RecipeDoc, RecipeOrigin)> {
        let doc = &self.store.read(cx).doc;
        let mut out: Vec<_> = doc.recipes.values().cloned().map(|r| (r, RecipeOrigin::Session)).collect();
        out.extend(
            builtin().into_iter().filter(|r| !doc.recipes.contains_key(&r.name)).map(|r| (r, RecipeOrigin::BuiltIn)),
        );
        out
    }
}

impl PipelineHost for DspkPipelineHost {
    fn catalog(&self, cx: &App) -> Arc<Catalog> {
        let recipes: Vec<RecipeDoc> = self.recipes_of(cx).into_iter().map(|(r, _)| r).collect();
        Arc::new(kitchen_catalog(&your_scripts(), &recipes))
    }

    fn describe_source(&self, name: &str, _ty: &kitchen_contract::Type, cx: &App) -> Option<SharedString> {
        let doc = &self.store.read(cx).doc;
        let Some(NodeKind::Source { recording }) = doc.graph.node(name).map(|n| &n.kind) else { return None };
        let file = recording.path.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default();
        Some(match &recording.channels {
            Some(c) => format!("{file} · {} channels", c.len()).into(),
            None => file.into(),
        })
    }

    fn name(&self) -> SharedString {
        "dsp-kitchen pipeline".into()
    }

    /// The loaded recordings (a file not loaded yet: File → Add a recording from file…).
    fn sources(&self, cx: &App) -> Vec<SourceOption> {
        self.recording_sources(cx)
            .into_iter()
            .map(|(name, title, _)| SourceOption { name, title, ty: kitchen_contract::Type::new(SIGNAL) })
            .collect()
    }

    /// A Remap node's channel table, on its `base` parameter (its one value kitchen holds).
    fn param_editor(
        &self,
        node: &str,
        param: &ParamSpec,
        _doc: &Entity<PipelineDoc>,
        _window: &mut Window,
        cx: &mut App,
    ) -> Option<AnyView> {
        let is_remap = matches!(
            self.store.read(cx).doc.graph.node(node).map(|n| &n.kind),
            Some(NodeKind::Op { node: dspk_pipeline::Node::Remap { .. }, .. })
        );
        if param.name != "base" || !is_remap {
            return None;
        }
        let mut tables = self.tables.borrow_mut();
        let view = tables.entry(node.to_string()).or_insert_with(|| {
            let (store, id) = (self.store.clone(), node.to_string());
            cx.new(|cx| RemapTable::new(store, id, cx)).into()
        });
        Some(view.clone())
    }

    /// A source's part of the recording (what Write outputs reads).
    fn source_editor(&self, name: &str, window: &mut Window, cx: &mut App) -> Option<AnyView> {
        if !matches!(self.store.read(cx).doc.graph.node(name).map(|n| &n.kind), Some(NodeKind::Source { .. })) {
            return None;
        }
        let mut views = self.ranges.borrow_mut();
        let view = views.entry(name.to_string()).or_insert_with(|| {
            let (store, id) = (self.store.clone(), name.to_string());
            cx.new(|cx| super::source_range::SourceRange::new(store, id, window, cx)).into()
        });
        Some(view.clone())
    }

    /// A recipe use's definition: its name, labels, description and operations (edits change the
    /// recipe, so every use).
    fn node_editor(&self, id: &str, _doc: &Entity<PipelineDoc>, window: &mut Window, cx: &mut App) -> Option<AnyView> {
        if !matches!(self.store.read(cx).doc.graph.node(id).map(|n| &n.kind), Some(NodeKind::Recipe { .. })) {
            return None;
        }
        let mut views = self.recipes.borrow_mut();
        let view = views.entry(id.to_string()).or_insert_with(|| {
            let (store, id) = (self.store.clone(), id.to_string());
            cx.new(|cx| RecipeSection::new(store, id, window, cx)).into()
        });
        Some(view.clone())
    }

    /// The session keeps the history: the canvas's undo is Edit → Undo's.
    fn owns_history(&self) -> bool {
        true
    }

    fn undo(&self, cx: &mut App) {
        self.store.update(cx, |s, cx| s.undo(false, cx));
    }

    fn redo(&self, cx: &mut App) {
        self.store.update(cx, |s, cx| s.undo(true, cx));
    }

    /// The op as dsp-kitchen's cards say it (`.bandpass(300.0, 6000.0)`).
    fn call_line(
        &self,
        op: &str,
        params: &std::collections::BTreeMap<String, kitchen_contract::ParamValue>,
    ) -> Option<SharedString> {
        call_line(op, params).map(Into::into)
    }

    fn makes_recipes(&self) -> bool {
        true
    }

    /// The pipeline's chain of operations becomes a recipe: one reusable node in its place.
    fn make_recipe(&self, pipeline: &Pipeline, _window: &mut Window, cx: &mut App) {
        let nodes: Vec<String> = pipeline.nodes.keys().cloned().collect();
        self.store.update(cx, |s, cx| {
            let name = (s.doc.recipes.len() + 1..)
                .map(|i| format!("Recipe {i}"))
                .find(|n| !s.doc.recipes.contains_key(n))
                .expect("names are unbounded");
            match s.execute(SessionCommand::MakeRecipe { nodes, name: name.clone(), labels: Vec::new() }, cx) {
                Ok(_) => s.set_status(format!("Made {name} (Recipes pane; rename it in the inspector)"), cx),
                Err(e) => s.set_status(format!("Make recipe takes one chain of operations: {e}"), cx),
            }
        });
    }

    fn recipes(&self, cx: &App) -> Vec<RecipeEntry> {
        self.recipes_of(cx)
            .into_iter()
            .map(|(r, origin)| {
                let summary = if r.description.is_empty() { r.labels.join(", ") } else { r.description.clone() };
                RecipeEntry::new(format!("{RECIPE_PREFIX}{}", r.name), r.name.clone(), summary, origin)
                    .version(r.version)
                    .labels(r.labels.clone())
            })
            .collect()
    }

    fn presets(&self, op: &str, _cx: &App) -> Vec<Preset> {
        kitchen_presets(op).into_iter().map(|(name, params)| Preset { name: name.into(), params }).collect()
    }

    fn op_help(&self, op: &str) -> Option<OpHelp> {
        let links = help(op)?;
        let mut out = vec![OpLink::docs(links.docs), OpLink::source(links.source)];
        out.extend(links.kernel.map(OpLink::kernel));
        Some(OpHelp { explainer: None, links: out })
    }

    fn family_icon(&self, family: &str) -> IconName {
        match family {
            SCRIPTS_FAMILY => IconName::FileCode,
            RECIPES_FAMILY => IconName::Package,
            _ => catalog().into_iter().find(|c| c.name == family).map_or(IconName::Workflow, |c| c.icon),
        }
    }

    fn quick_ops(&self, _cx: &App) -> Vec<String> {
        ["iir", "notch", "car", "cmr", "whiten"].map(String::from).to_vec()
    }

    fn run_label(&self) -> SharedString {
        "Write outputs".into()
    }

    /// Views are drawn in Explore as the graph changes; a run writes every written output.
    fn run(&self, pipeline: Pipeline, doc: WeakEntity<PipelineDoc>, _window: &mut Window, cx: &mut App) {
        let writes: Vec<String> = pipeline.outputs.keys().filter(|n| !n.starts_with("view:")).cloned().collect();
        let status = if writes.is_empty() {
            "Nothing to write: add a Write output (views are drawn in Explore)".to_string()
        } else {
            let started = self.store.update(cx, |s, cx| s.write_outputs(&writes, cx));
            if started.is_empty() {
                self.store.read(cx).status.clone()
            } else {
                format!("Writing {} (see Jobs)", started.join(", "))
            }
        };
        let _ = doc.update(cx, |d, cx| d.set_status(status, cx));
    }

    fn open(&self, item: &ItemId, _window: &mut Window, cx: &mut App) {
        if let ItemId::Output(name) = item
            && let Some(view) = name.strip_prefix("view:")
        {
            let view = view.to_string();
            self.store.update(cx, |s, cx| {
                let _ = s.execute(SessionCommand::SelectView { view }, cx);
                s.set_workspace(crate::navigation::route::Workspace::Explore, cx);
            });
        }
    }

    /// An edit on the canvas: the session's graph follows, as one command.
    fn changed(&self, pipeline: &Pipeline, cx: &mut App) {
        let scripts = your_scripts();
        // A built-in recipe used for the first time: the session takes it first (a step of its own)
        let missing: Vec<RecipeDoc> = {
            let have = &self.store.read(cx).doc.recipes;
            let used: std::collections::BTreeSet<&str> =
                pipeline.nodes.values().filter_map(|n| n.op.strip_prefix(RECIPE_PREFIX)).collect();
            builtin().into_iter().filter(|r| used.contains(r.name.as_str()) && !have.contains_key(&r.name)).collect()
        };
        for recipe in missing {
            self.store.update(cx, |s, cx| {
                if let Err(e) = s.execute(SessionCommand::AddRecipe { recipe }, cx) {
                    s.set_status(format!("The recipe was not added: {e}"), cx);
                }
            });
        }
        // Only the open recording's part is on the canvas: the rest is merged back unchanged
        let full = self.store.read(cx).doc.graph.clone();
        let (mut base, aside) = scoped(&self.store, cx);
        // What was added under a name another recording's chain holds gets its own
        let canvas = pipeline;
        let taken = aside.nodes.iter().map(|n| n.id.clone()).collect();
        let (pipeline, renamed) = dspk_session::kitchen::rename_apart(canvas, &taken);
        let pipeline = &pipeline;
        // A source added on the canvas from the loaded recordings: its node, with its recording
        let offered = self.recording_sources(cx);
        let new: Vec<&String> = pipeline.sources.keys().filter(|n| base.node(n).is_none()).collect();
        for name in new {
            let offered_as = renamed.iter().find(|(_, to)| *to == name).map_or(name, |(from, _)| from);
            if let Some((_, _, recording)) = offered.iter().find(|(n, _, _)| n == offered_as) {
                let [x, y] = pipeline.layout.sources.get(name).copied().unwrap_or([0.0, 0.0]);
                base.nodes.push(GraphNode {
                    id: name.clone(),
                    x,
                    y,
                    kind: NodeKind::Source { recording: recording.clone() },
                });
            }
        }
        let base = base;
        let (graph, errors) = to_graph(pipeline, &base, &|op| template(op, &scripts));
        let graph = dspk_session::graph_scope::merge(graph, &aside);
        let applied = same(&graph, &full)
            || self.store.update(cx, |s, cx| match s.execute(SessionCommand::SetGraph { graph }, cx) {
                Ok(_) if errors.is_empty() => true,
                Ok(_) => {
                    let why: Vec<String> = errors.iter().map(ToString::to_string).collect();
                    s.set_status(format!("Left out: {}", why.join("; ")), cx);
                    false
                }
                Err(e) => {
                    s.set_status(format!("The pipeline was not changed: {e}"), cx);
                    false
                }
            });
        // The canvas shows the session, never more: an edit the session did not take whole (or
        // took under other names) is drawn again from it, so nothing left over comes back later
        if !applied || &to_pipeline(&scoped(&self.store, cx).0) != canvas {
            self.store.update(cx, |_, cx| cx.emit(AppEvent::Document(Changed::Graph)));
        }
    }
}

/// The session's graph as the Pipeline shows it: the open recording's chains (and nodes not
/// joined to any recording yet), and the other recordings' chains kept aside. The open recording,
/// not the active view: with its last output deleted there is no view, and the other recordings'
/// chains must not come onto the canvas. A recording without a path (synthetic): the active
/// view's. Nothing open: nothing shown, all of it aside.
fn scoped(store: &Entity<Store>, cx: &App) -> (GraphDoc, GraphDoc) {
    let s = store.read(cx);
    let Some(recording) = s.recording.as_ref() else {
        return (GraphDoc::default(), s.doc.graph.clone());
    };
    match recording.path.clone().or_else(|| s.active_view().map(|v| v.recording.path.clone())) {
        Some(path) => dspk_session::graph_scope::split(&s.doc.graph, &path),
        None => (s.doc.graph.clone(), GraphDoc::default()),
    }
}

/// Whether two graphs hold the same nodes and edges, in whatever order (a pipeline keeps its nodes
/// by id: no undo step for an order).
fn same(a: &GraphDoc, b: &GraphDoc) -> bool {
    let key = |g: &GraphDoc| {
        let mut n = g.nodes.clone();
        n.sort_by(|x, y| x.id.cmp(&y.id));
        let mut e: Vec<(String, String)> = g.edges.iter().map(|e| (e.from.clone(), e.to.clone())).collect();
        e.sort();
        (n, e)
    };
    key(a) == key(b)
}

/// The session's pipeline as Code shows it: kitchen's pipeline JSON, indented.
pub fn pipeline_json(graph: &GraphDoc) -> String {
    serde_json::to_string_pretty(&to_pipeline(graph)).unwrap_or_else(|e| format!("The pipeline cannot be shown: {e}"))
}

/// kitchen's Pipeline workspace over the session's graph.
pub struct KitchenPipeline {
    workspace: Entity<PipelineWorkspace>,
    store: Entity<Store>,
}

impl KitchenPipeline {
    pub fn new(store: Entity<Store>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let host: Rc<dyn PipelineHost> = Rc::new(DspkPipelineHost::new(store.clone()));
        let pipeline = to_pipeline(&scoped(&store, cx).0);
        let workspace = cx.new(|cx| PipelineWorkspace::new(host, pipeline, window, cx));
        // A change made elsewhere (Explore, a command, undo): drawn again; the operations again
        // when recipes or scripts may have changed
        let ws = workspace.clone();
        cx.subscribe(&store, move |_, store, e: &AppEvent, cx| {
            let changed = match e {
                AppEvent::Document(c) => matches!(c, Changed::Graph | Changed::Views | Changed::Ops(_)),
                e => matches!(e, AppEvent::RecordingChanged),
            };
            if !changed {
                return;
            }
            let now = to_pipeline(&scoped(&store, cx).0);
            let doc = ws.read(cx).doc().clone();
            doc.update(cx, |d, cx| {
                d.refresh_catalog(cx);
                if d.pipeline() != &now {
                    d.replace(now, cx);
                }
            });
        })
        .detach();
        Self { workspace, store }
    }

    /// Reads the scripts again and offers their operations as they are now.
    pub fn rescan_scripts(&mut self, cx: &mut Context<Self>) {
        SCRIPTS.set(None);
        let doc = self.workspace.read(cx).doc().clone();
        doc.update(cx, |d, cx| d.refresh_catalog(cx));
    }

    /// The canvas.
    fn canvas(&self, cx: &App) -> Entity<kitchen_pipeline::GraphCanvas> {
        self.workspace.read(cx).canvas().clone()
    }

    /// The session's id of the selected item (a node, a source, a view or a written output).
    fn selected(&self, cx: &App) -> Option<String> {
        Some(match self.canvas(cx).read(cx).single()? {
            ItemId::Node(id) | ItemId::Source(id) => id.clone(),
            ItemId::Output(name) => name.strip_prefix(VIEW_PREFIX).unwrap_or(name).to_string(),
        })
    }

    /// Adds `template` after the selected item (the Process menu, the File menu): an operation on
    /// kitchen's canvas; a source, a channel map, a view or a write as a session node.
    pub fn add(&mut self, template: &Template, window: &mut Window, cx: &mut Context<Self>) {
        let kind = match template {
            Template::Op(v) => {
                // kitchen's op id (a script: `script:<path>`); the operations read again first, a
                // script may be new
                let op = match serde_json::from_value::<dspk_pipeline::Node>(v.clone()) {
                    Ok(node) => dspk_session::kitchen::op_params(&node).0,
                    Err(e) => return self.store.update(cx, |s, cx| s.set_status(e.to_string(), cx)),
                };
                self.rescan_scripts(cx);
                self.canvas(cx).update(cx, |c, cx| c.add_op(&op, None, cx));
                return;
            }
            Template::RecordingFile => {
                let picked = crate::ui::recording_picker::ask_and_pick("Add recording", false, window, cx);
                let store = self.store.clone();
                cx.spawn(async move |_, cx| {
                    let Some(path) = picked.await.and_then(|p| p.into_iter().next()) else { return };
                    let kind = NodeKind::Source {
                        recording: RecordingRef { path, source: None, channels: None, start_sec: None, end_sec: None },
                    };
                    let _ = store.update(cx, |s, cx| {
                        let _ = s.execute(SessionCommand::AddNode { kind, x: 0.0, y: 0.0, id: None, after: None }, cx);
                    });
                })
                .detach();
                return;
            }
            Template::OpenRecording => {
                let s = self.store.read(cx);
                let Some(path) = s.recording.as_ref().and_then(|r| r.path.clone()) else {
                    self.store.update(cx, |s, cx| {
                        s.set_status("No recording is open: File → Add a recording from file…", cx)
                    });
                    return;
                };
                let source = s.sources().map(|ss| ss.default_entry().id.clone());
                NodeKind::Source {
                    recording: RecordingRef { path, source, channels: None, start_sec: None, end_sec: None },
                }
            }
            Template::Remap => {
                // Every channel of the input in order: of the open recording's default source
                let channels = self.store.read(cx).sources().map(|ss| ss.default_entry().channels).unwrap_or(1);
                NodeKind::Op { enabled: true, node: super::channel_table::Rows::identity(channels).node() }
            }
            Template::View => {
                let g = &self.store.read(cx).doc.graph;
                let n = g.nodes.iter().filter(|n| matches!(n.kind, NodeKind::View { .. })).count() + 1;
                dspk_session::command::view_kind(format!("View {n}"))
            }
            Template::Write => NodeKind::Write {},
        };
        let after = if kind.has_input() { self.selected(cx) } else { None };
        let (x, y) = after
            .as_ref()
            .and_then(|a| self.store.read(cx).doc.graph.node(a).map(|n| (n.x + 240.0, n.y)))
            .unwrap_or((0.0, 0.0));
        self.store.update(cx, |s, cx| {
            if let Err(e) = s.execute(SessionCommand::AddNode { kind, x, y, id: None, after }, cx) {
                s.set_status(format!("Not added: {e}"), cx);
            }
        });
    }

    /// Adds a use of `recipe` after the selected item (the session takes the recipe first when it
    /// does not have it).
    pub fn add_recipe(&mut self, recipe: RecipeDoc, cx: &mut Context<Self>) {
        let name = recipe.name.clone();
        if !self.store.read(cx).doc.recipes.contains_key(&name) {
            let added = self.store.update(cx, |s, cx| s.execute(SessionCommand::AddRecipe { recipe }, cx));
            if let Err(e) = added {
                self.store.update(cx, |s, cx| s.set_status(format!("The recipe was not added: {e}"), cx));
                return;
            }
        }
        let op = format!("{RECIPE_PREFIX}{name}");
        self.canvas(cx).update(cx, |c, cx| c.add_op(&op, None, cx));
    }

    /// dsp-kitchen's commands of the Pipeline: recordings as sources (kitchen's own are registered
    /// by [`PipelineWorkspace::register`]).
    pub fn commands(this: WeakEntity<Self>) -> Vec<CommandSpec> {
        let add = |template: Template| {
            let this = this.clone();
            move |window: &mut Window, cx: &mut App| {
                let _ = this.update(cx, |p, cx| p.add(&template, window, cx));
            }
        };
        vec![
            CommandSpec::new(
                "pipeline.add_open_recording",
                "Add the open recording",
                IconName::AudioWaveform,
                add(Template::OpenRecording),
            )
            .group("Pipeline")
            .hint("The recording open in Explore, as a source"),
            CommandSpec::new(
                "pipeline.add_recording_file",
                "Add a recording from file…",
                IconName::FolderOpen,
                add(Template::RecordingFile),
            )
            .group("Pipeline")
            .hint("SpikeGLX, raw .bin + .meta, NWB Zarr, as a source"),
        ]
    }

    /// The Pipeline's menus: File (recordings), kitchen's (Sources, Operations, Pipeline), Edit
    /// (the session's undo) and View.
    pub fn menu_specs() -> Vec<MenuSpec> {
        let c = |id: &str| MenuItem::command(id.to_string());
        let mut menus =
            vec![MenuSpec::new("File", vec![c("pipeline.add_open_recording"), c("pipeline.add_recording_file")])];
        menus.extend(PipelineWorkspace::menu_specs());
        menus.push(MenuSpec::new("Edit", vec![c("edit.undo"), c("edit.redo")]));
        menus.push(MenuSpec::new("View", vec![c("view.dark_plots"), c("view.follow_system"), c("shell.theme")]));
        menus
    }

    /// The workspace (its commands, its document).
    pub fn workspace(&self) -> &Entity<PipelineWorkspace> {
        &self.workspace
    }
}

impl Render for KitchenPipeline {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div().size_full().child(self.workspace.clone())
    }
}

/// Draws an inspector section again when the session or the recording changed.
fn notify_on_session<T: 'static>(_: &mut T, _: Entity<Store>, e: &AppEvent, cx: &mut Context<T>) {
    if matches!(e, AppEvent::Document(_) | AppEvent::RecordingChanged) {
        cx.notify();
    }
}

/// A Remap node's channel table in kitchen's inspector (drawn again when the session changes).
struct RemapTable {
    store: Entity<Store>,
    id: String,
}

impl RemapTable {
    fn new(store: Entity<Store>, id: String, cx: &mut Context<Self>) -> Self {
        cx.subscribe(&store, notify_on_session).detach();
        Self { store, id }
    }
}

impl Render for RemapTable {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let (danger, muted) = (cx.theme().danger, cx.theme().muted_foreground);
        v_flex()
            .gap_2()
            .children(super::channel_table::remap_section(&self.store, &self.id, danger, muted, cx))
            .child(div().text_xs().text_color(muted).child(super::channel_table::REMAP_NOTE))
    }
}

/// A recipe use's definition in kitchen's inspector: the recipe's name, labels and description
/// (saved with the button), and one editor per operation. Edits change the recipe itself, so every
/// use; this use's own values are kitchen's parameters above (`<op>__<key>`).
struct RecipeSection {
    store: Entity<Store>,
    id: String,
    name: Entity<InputState>,
    labels: Entity<InputState>,
    description: Entity<InputState>,
    /// The recipe the inputs were filled from.
    filled_for: String,
    ops: Vec<Entity<ParamEditor>>,
}

impl RecipeSection {
    fn new(store: Entity<Store>, id: String, window: &mut Window, cx: &mut Context<Self>) -> Self {
        cx.subscribe(&store, notify_on_session).detach();
        Self {
            store,
            id,
            name: cx.new(|cx| InputState::new(window, cx)),
            labels: cx.new(|cx| InputState::new(window, cx).placeholder("spikes, ephys")),
            description: cx.new(|cx| InputState::new(window, cx)),
            filled_for: String::new(),
            ops: Vec::new(),
        }
    }

    /// The recipe this node uses.
    fn recipe(&self, cx: &App) -> Option<RecipeDoc> {
        let doc = &self.store.read(cx).doc;
        match doc.graph.node(&self.id).map(|n| &n.kind) {
            Some(NodeKind::Recipe { recipe, .. }) => doc.recipes.get(recipe).cloned(),
            _ => None,
        }
    }

    fn save_info(&mut self, cx: &mut Context<Self>) {
        let Some(def) = self.recipe(cx) else { return };
        let name = self.name.read(cx).value().trim().to_string();
        let labels: Vec<String> = self
            .labels
            .read(cx)
            .value()
            .split(',')
            .map(|l| l.trim().to_lowercase())
            .filter(|l| !l.is_empty())
            .collect();
        let description = self.description.read(cx).value().trim().to_string();
        if name == def.name && labels == def.labels && description == def.description {
            return;
        }
        let cmd = SessionCommand::SetRecipeInfo { recipe: def.name.clone(), name: name.clone(), labels, description };
        self.store.update(cx, |s, cx| match s.execute(cmd, cx) {
            Ok(_) => self.filled_for = name,
            Err(e) => s.set_status(format!("The recipe was not renamed: {e}"), cx),
        });
    }
}

impl Render for RecipeSection {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let muted = cx.theme().muted_foreground;
        let Some(def) = self.recipe(cx) else {
            return div().into_any_element();
        };
        if self.filled_for != def.name {
            self.filled_for = def.name.clone();
            let (n, l, d) = (def.name.clone(), def.labels.join(", "), def.description.clone());
            self.name.update(cx, |i, cx| i.set_value(n, window, cx));
            self.labels.update(cx, |i, cx| i.set_value(l, window, cx));
            self.description.update(cx, |i, cx| i.set_value(d, window, cx));
        }
        let uses = self
            .store
            .read(cx)
            .doc
            .graph
            .nodes
            .iter()
            .filter(|n| matches!(&n.kind, NodeKind::Recipe { recipe, .. } if *recipe == def.name))
            .count();
        while self.ops.len() < def.ops.len() {
            self.ops.push(cx.new(|_| ParamEditor::new()));
        }
        let mut sections = Vec::new();
        for (k, op) in def.ops.iter().enumerate() {
            let commit: Commit = {
                let (store, recipe, op_id) = (self.store.clone(), def.name.clone(), op.id.clone());
                Rc::new(move |node, cx| {
                    store
                        .update(cx, |s, cx| {
                            s.execute(
                                SessionCommand::SetRecipeOp { recipe: recipe.clone(), op: op_id.clone(), node },
                                cx,
                            )
                        })
                        .map(|_| ())
                        .map_err(|e| e.to_string())
                })
            };
            let key = format!("{}/{}/recipe", self.id, op.id);
            self.ops[k].update(cx, |p, cx| p.set_node(&key, &op.node, commit, window, cx));
            sections.push(Section::new(format!("{} · {}", op.id, type_name(&op.node))).child(self.ops[k].clone()));
        }
        let me = cx.entity().downgrade();
        let uses_line = if uses == 1 {
            "Changes here change the recipe (one use).".to_string()
        } else {
            format!("Changes here change the recipe, so all {uses} uses.")
        };
        v_flex()
            .gap_2()
            .child(
                Section::new(format!("Recipe · {}", def.name))
                    .child(row("Name", div().w_full().child(Input::new(&self.name).small())))
                    .child(row("Labels", div().w_full().child(Input::new(&self.labels).small())))
                    .child(row("About", div().w_full().child(Input::new(&self.description).small())))
                    .child(Button::new("recipe-save-info").outline().small().label("Save name and labels").on_click(
                        move |_, _, cx| {
                            let _ = me.update(cx, |r, cx| r.save_info(cx));
                        },
                    )),
            )
            .child(div().text_xs().text_color(muted).child(uses_line))
            .children(sections)
            .into_any_element()
    }
}

thread_local! {
    /// The scripts as last read: the catalogue is asked for at every edit
    /// ([`KitchenPipeline::rescan_scripts`] reads them again).
    static SCRIPTS: RefCell<Option<Vec<ScriptInfo>>> = const { RefCell::new(None) };
}

/// The user's scripts that declare an operation, as last read.
fn your_scripts() -> Vec<ScriptInfo> {
    SCRIPTS.with_borrow_mut(|s| s.get_or_insert_with(read_scripts).clone())
}

/// Reads them: the scripts folder on a computer, the browser's storage on a page.
fn read_scripts() -> Vec<ScriptInfo> {
    #[cfg(not(target_family = "wasm"))]
    {
        crate::data::preferences::Session::scripts_dir()
            .map(|d| dspk_pipeline::script_info::scan(&d))
            .unwrap_or_default()
    }
    #[cfg(target_family = "wasm")]
    {
        let mut out: Vec<_> = crate::platform::kept_scripts()
            .into_iter()
            .filter(|(p, _)| p.extension().is_some_and(|e| e == "py" || e == "rs"))
            .filter_map(|(p, t)| dspk_pipeline::script_info::describe(&p, &t))
            .collect();
        out.sort_by(|a, b| a.path.cmp(&b.path));
        out
    }
}
