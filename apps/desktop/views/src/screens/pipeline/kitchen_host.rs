//! The Pipeline workspace on kitchen's canvas (plan 56, P2/P3): dsp-kitchen's part
//! ([`DspkPipelineHost`]: its ops, recipes, presets, help, and runs) and the view that keeps
//! kitchen's document and the session's graph in step ([`KitchenPipeline`]). The session's graph
//! stays the truth: each edit made on the canvas becomes one session command
//! ([`SessionCommand::SetGraph`]), so undo, saving and Explore's views work as with dsp-kitchen's
//! own screen; a change made elsewhere (Explore, a command) is drawn again.
//!
//! Shown in place of dsp-kitchen's own screen when Settings' `[pipeline] kitchen` is on, so the
//! two can be compared.

use std::rc::Rc;
use std::sync::Arc;

use gpui_kit::assets::IconName;
use gpui_kit::{
    App, AppContext as _, Context, Entity, IntoElement, ParentElement as _, Render, SharedString, Styled as _,
    WeakEntity, Window, div,
};
use kitchen_contract::{Catalog, Pipeline};
use kitchen_pipeline::{
    ItemId, OpHelp, OpLink, PipelineDoc, PipelineHost, PipelineWorkspace, Preset, RecipeEntry, RecipeOrigin,
};

use super::catalog::catalog;
use super::kitchen_catalog::{RECIPES_FAMILY, SCRIPTS_FAMILY, help, kitchen_catalog, kitchen_presets, template};
use crate::data::store::{AppEvent, Store};
use dspk_session::command::SessionCommand;
use dspk_session::graph::NodeKind;
use dspk_session::kitchen::{RECIPE_PREFIX, to_graph, to_pipeline};
use dspk_session::recipe::{RecipeDoc, builtin};

/// dsp-kitchen's part of kitchen's Pipeline workspace.
pub struct DspkPipelineHost {
    store: Entity<Store>,
}

impl DspkPipelineHost {
    pub fn new(store: Entity<Store>) -> Self {
        Self { store }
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
        let base = self.store.read(cx).doc.graph.clone();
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
fn same(a: &dspk_session::graph::GraphDoc, b: &dspk_session::graph::GraphDoc) -> bool {
    let key = |g: &dspk_session::graph::GraphDoc| {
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
