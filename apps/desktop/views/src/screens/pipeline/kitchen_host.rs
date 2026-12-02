//! The Pipeline workspace on kitchen's canvas (plan 56, P2/P3): dsp-kitchen's part
//! ([`DspkPipelineHost`]: its ops, recipes, presets, help, and runs) and the view that keeps
//! kitchen's document and the session's graph in step ([`KitchenPipeline`]). The session's graph
//! stays the truth: each edit made on the canvas becomes one session command
//! ([`SessionCommand::SetGraph`]), so undo, saving and Explore's views work as with dsp-kitchen's
//! own screen; a change made elsewhere (Explore, a command) is drawn again.
//!
//! Shown in place of dsp-kitchen's own screen when Settings' `[pipeline] kitchen` is on, so the
//! two can be compared.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use gpui_kit::assets::IconName;
use gpui_kit::component::{ActiveTheme as _, v_flex};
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

use super::catalog::catalog;
use super::kitchen_catalog::{RECIPES_FAMILY, SCRIPTS_FAMILY, help, kitchen_catalog, kitchen_presets, template};
use crate::data::store::{AppEvent, Store};
use dspk_session::command::SessionCommand;
use dspk_session::graph::{GraphDoc, GraphNode, NodeKind};
use dspk_session::kitchen::{RECIPE_PREFIX, SIGNAL, to_graph, to_pipeline};
use dspk_session::recipe::{RecipeDoc, builtin};
use dspk_session::session::RecordingRef;

/// dsp-kitchen's part of kitchen's Pipeline workspace.
pub struct DspkPipelineHost {
    store: Entity<Store>,
    /// The channel table of each Remap node shown in the inspector, by node id.
    tables: RefCell<HashMap<String, AnyView>>,
}

impl DspkPipelineHost {
    pub fn new(store: Entity<Store>) -> Self {
        Self { store, tables: RefCell::default() }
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
                Some((name, format!("Recording: {file}").into(), RecordingRef { path, source, channels: None }))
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
        Arc::new(kitchen_catalog(&super::pipeline_screen::your_scripts(), &recipes))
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
            self.store.update(cx, |s, cx| {
                for w in &writes {
                    s.write_node(w, cx);
                }
            });
            format!("Writing {} (see Jobs)", writes.join(", "))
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
        let scripts = super::pipeline_screen::your_scripts();
        let mut base = self.store.read(cx).doc.graph.clone();
        // A source added on the canvas from the loaded recordings: its node, with its recording
        let offered = self.recording_sources(cx);
        let new: Vec<&String> = pipeline.sources.keys().filter(|n| base.node(n).is_none()).collect();
        for name in new {
            if let Some((_, _, recording)) = offered.iter().find(|(n, _, _)| n == name) {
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
        if same(&graph, &base) {
            return;
        }
        self.store.update(cx, |s, cx| match s.execute(SessionCommand::SetGraph { graph }, cx) {
            Ok(_) if errors.is_empty() => {}
            Ok(_) => {
                let why: Vec<String> = errors.iter().map(ToString::to_string).collect();
                s.set_status(format!("Left out: {}", why.join("; ")), cx);
            }
            Err(e) => s.set_status(format!("The pipeline was not changed: {e}"), cx),
        });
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

/// kitchen's Pipeline workspace over the session's graph.
pub struct KitchenPipeline {
    workspace: Entity<PipelineWorkspace>,
}

impl KitchenPipeline {
    pub fn new(store: Entity<Store>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let host: Rc<dyn PipelineHost> = Rc::new(DspkPipelineHost::new(store.clone()));
        let pipeline = to_pipeline(&store.read(cx).doc.graph);
        let workspace = cx.new(|cx| PipelineWorkspace::new(host, pipeline, window, cx));
        // A change made elsewhere (Explore, a command, undo): drawn again; the operations again
        // when recipes or scripts may have changed
        let ws = workspace.clone();
        cx.subscribe(&store, move |_, store, e: &AppEvent, cx| {
            if !matches!(e, AppEvent::Document(_)) {
                return;
            }
            let now = to_pipeline(&store.read(cx).doc.graph);
            let doc = ws.read(cx).doc().clone();
            doc.update(cx, |d, cx| {
                d.refresh_catalog(cx);
                if d.pipeline() != &now {
                    d.replace(now, cx);
                }
            });
        })
        .detach();
        Self { workspace }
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

/// A Remap node's channel table in kitchen's inspector (drawn again when the session changes).
struct RemapTable {
    store: Entity<Store>,
    id: String,
}

impl RemapTable {
    fn new(store: Entity<Store>, id: String, cx: &mut Context<Self>) -> Self {
        cx.observe(&store, |_, _, cx| cx.notify()).detach();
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
