//! kitchen's Code workspace in dsp-kitchen: the user's scripts, dsp-kitchen's port types, and the
//! open recording as the script's context. On a computer the scripts are files; on a page they are
//! kept in the browser's storage and run on a computer or a server. A script marked `@dspk.op` is a
//! pipeline step: "Add to pipeline" puts it on the canvas with its parameters' defaults.

use kitchen_editor::CodeWorkspace;

use super::*;

/// The frame, known once it is made (after its workspaces).
pub(super) type ShellCell = Rc<std::cell::OnceCell<WeakEntity<Shell>>>;

/// Builds the workspace: its editor, its documents (the pipeline, the plugins'), its Console and
/// its `code.open` command.
pub(super) fn code_workspace(
    store: &Entity<Store>,
    pipeline: &Entity<KitchenPipeline>,
    registry: &Registry,
    shell_cell: &ShellCell,
    window: &mut Window,
    cx: &mut Context<DspApp>,
) -> Entity<CodeWorkspace> {
    kitchen_editor::keys::bind_keys(cx);
    let code = editor(store, window, cx);
    follow_steps(&code, store, pipeline, window, cx);
    register_open(&code, registry, shell_cell);
    follow_documents(&code, store, shell_cell, cx);
    #[cfg(not(target_family = "wasm"))]
    add_console(&code, store, window, cx);
    code
}

/// The editor over the user's scripts.
fn editor(store: &Entity<Store>, window: &mut Window, cx: &mut Context<DspApp>) -> Entity<CodeWorkspace> {
    #[cfg(not(target_family = "wasm"))]
    let (dir, store_): (PathBuf, Rc<dyn kitchen_editor::ScriptStore>) = (
        crate::data::preferences::Session::scripts_dir().unwrap_or_else(|| std::env::temp_dir().join("dspk-scripts")),
        Rc::new(kitchen_editor::FileStore),
    );
    #[cfg(target_family = "wasm")]
    let (dir, store_): (PathBuf, Rc<dyn kitchen_editor::ScriptStore>) = (
        PathBuf::from(crate::platform::SCRIPTS_DIR),
        Rc::new(
            kitchen_editor::MemoryStore::new(crate::platform::kept_scripts())
                .on_save(|p, t| crate::platform::keep_script(p, t)),
        ),
    );
    let types = ["signal", "events", "table", "sorting"].map(String::from).to_vec();
    let st = store.clone();
    cx.new(|cx| {
        #[allow(unused_mut)]
        let mut ws = kitchen_editor::CodeWorkspace::with_store(
            dir,
            store_,
            Some(dspk_pipeline::script_info::options()),
            types,
            move |cx| {
                let s = st.read(cx);
                let rec = s.recording.as_ref();
                serde_json::json!({
                    "recording": rec.and_then(|r| r.path.as_ref()).map(|p| p.display().to_string()),
                    "name": rec.map(|r| r.name.clone()),
                })
            },
            window,
            cx,
        );
        // A page: a script runs on the server that served it (its `scripts` plugin, a page
        // paired with control); a page on its own runs none
        #[cfg(target_family = "wasm")]
        ws.set_async_runner(Rc::new(|script, text, input| {
            let name = script.path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            Box::pin(async move {
                if !crate::platform::remote::served() {
                    return Err("Scripts run in the desktop app or on a server: open this page from \
                                `dspk serve` to run them; here they are written and kept"
                        .to_string());
                }
                let body = serde_json::to_vec(&serde_json::json!({"name": name, "text": text, "input": input}))
                    .map_err(|e| e.to_string())?;
                let reply =
                    crate::platform::remote::plugin_call("scripts", "run", body).await.map_err(|e| format!("{e:#}"))?;
                let v: serde_json::Value = serde_json::from_slice(&reply).map_err(|e| e.to_string())?;
                let text = |k: &str| v[k].as_str().unwrap_or_default().to_string();
                Ok(kitchen_editor::RunOutput {
                    ok: v["ok"].as_bool().unwrap_or(false),
                    stdout: text("stdout"),
                    stderr: text("stderr"),
                    result: v.get("result").filter(|r| !r.is_null()).cloned(),
                    errors: v["errors"]
                        .as_array()
                        .map(|a| {
                            a.iter()
                                .filter_map(|e| {
                                    Some((e["line"].as_u64()? as usize, e["message"].as_str()?.to_string()))
                                })
                                .collect()
                        })
                        .unwrap_or_default(),
                })
            })
        }));
        ws
    })
}

/// "Add to pipeline": the script as a step on the canvas.
fn follow_steps(
    code: &Entity<CodeWorkspace>,
    store: &Entity<Store>,
    pipeline: &Entity<KitchenPipeline>,
    window: &mut Window,
    cx: &mut Context<DspApp>,
) {
    let (st, pl) = (store.clone(), pipeline.clone());
    cx.subscribe_in(code, window, move |_, code, e: &kitchen_editor::CodeEvent, window, cx| {
        if let kitchen_editor::CodeEvent::AddToPipeline(spec) = e {
            let text = code.read(cx).editor().map(|ed| ed.read(cx).text(cx)).unwrap_or_default();
            match dspk_pipeline::script_info::describe(&spec.script, &text) {
                Some(info) if info.usable() => {
                    let template = crate::screens::pipeline::catalog::Template::Op(info.node());
                    st.update(cx, |s, cx| s.set_workspace(Workspace::Pipeline, cx));
                    pl.update(cx, |p, cx| p.add(&template, window, cx));
                }
                Some(info) => st.update(cx, |s, cx| {
                    s.set_status(format!("{} is not a pipeline step: {}", info.title, info.problems.join("; ")), cx)
                }),
                None => st.update(cx, |s, cx| {
                    s.set_status("Not a pipeline step: mark the function with @dspk.op".to_string(), cx)
                }),
            }
        }
    })
    .detach();
}

/// "Open in Code" (a script node in the Pipeline): the script opened, Code shown.
fn register_open(code: &Entity<CodeWorkspace>, registry: &Registry, shell_cell: &ShellCell) {
    #[derive(serde::Deserialize, schemars::JsonSchema)]
    struct OpenScript {
        /// The script's file.
        path: PathBuf,
    }
    let (code, shell) = (code.clone(), shell_cell.clone());
    registry.add(
        kitchen_shell::CommandSpec::with_args::<OpenScript>(
            "code.open",
            "Open a script in Code",
            IconName::FileCode,
            move |a, window, cx| {
                if !code.update(cx, |c, cx| c.open_path(&a.path, window, cx)) {
                    return Err(format!("{}: not in the scripts folder", a.path.display()));
                }
                if let Some(shell) = shell.get().and_then(|s| s.upgrade()) {
                    shell.update(cx, |s, cx| s.set_workspace("code", cx));
                }
                Ok(serde_json::Value::Null)
            },
        )
        .group("Code")
        .hint("Opens the script in the Code workspace"),
    );
}

/// Code's documents, view only.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Documents {
    /// `pipeline.json`: the session's graph.
    Pipeline,
    /// The plugins' ([`crate::plugin::AppPlugin::code_documents`]).
    Plugins,
    All,
}

impl Documents {
    /// The ones to write again after `e`.
    fn changed_by(e: &AppEvent) -> Option<Self> {
        use dspk_session::command::Changed;
        match e {
            AppEvent::RecordingChanged | AppEvent::OpenInCode(_) | AppEvent::Document(Changed::Views) => {
                Some(Self::All)
            }
            AppEvent::Document(Changed::Graph | Changed::Ops(_)) => Some(Self::Pipeline),
            AppEvent::Document(Changed::Plugin(..)) | AppEvent::PluginChanged => Some(Self::Plugins),
            _ => None,
        }
    }
}

/// Keeps Code's documents as they are now: a block added in the Pipeline shows at once.
fn follow_documents(
    code: &Entity<CodeWorkspace>,
    store: &Entity<Store>,
    shell_cell: &ShellCell,
    cx: &mut Context<DspApp>,
) {
    let show = |store: &Entity<Store>, code: &Entity<CodeWorkspace>, what: Documents, cx: &mut App| {
        if what != Documents::Plugins {
            let text = crate::screens::pipeline::kitchen_host::pipeline_json(&store.read(cx).doc.graph);
            code.update(cx, |c, cx| c.set_document("pipeline.json", text, cx));
        }
        // What the plugins keep (a sorter run's parameters…), registered by each
        if what != Documents::Pipeline {
            for p in crate::plugin::plugins() {
                if let Some((prefix, docs)) = p.code_documents(store, cx) {
                    code.update(cx, |c, cx| c.set_documents(prefix, docs, cx));
                }
            }
        }
    };
    show(store, code, Documents::All, cx);
    let code = code.downgrade();
    let shell = shell_cell.clone();
    cx.subscribe(store, move |_, store, e: &AppEvent, cx| {
        let Some(code) = code.upgrade() else { return };
        if let Some(what) = Documents::changed_by(e) {
            show(&store, &code, what, cx);
        }
        // A plugin's document (a run's record): made current, opened, Code shown
        if let AppEvent::OpenInCode(name) = e
            && code.update(cx, |c, cx| c.open_document(name, cx))
            && let Some(shell) = shell.get().and_then(|s| s.upgrade())
        {
            shell.update(cx, |s, cx| s.set_workspace("code", cx));
        }
    })
    .detach();
}

/// The Console under the editor: the plugins' tables by name (`units`, `channels`), their columns
/// written in the project's `.dspk/variables/` when code uses them. Desktop only (a cell runs a
/// process).
#[cfg(not(target_family = "wasm"))]
fn add_console(code: &Entity<CodeWorkspace>, store: &Entity<Store>, window: &mut Window, cx: &mut Context<DspApp>) {
    let project = |s: &Store| s.active_view().map(|v| v.recording.path.clone()).filter(|p| p.is_file() || p.is_dir());
    let fallback = crate::data::preferences::Session::scripts_dir()
        .and_then(|d| d.parent().map(std::path::Path::to_path_buf))
        .unwrap_or_else(std::env::temp_dir);
    let (st_dir, st_tables, st_open, st_sent) = (store.clone(), store.clone(), store.clone(), store.clone());
    let fb = fallback.clone();
    let host = Rc::new(kitchen_editor::TablesHost {
        dir: Rc::new(move |cx| match project(st_dir.read(cx)) {
            Some(rec) => crate::data::jobs::project_of(&rec).variables_dir(),
            None => fb.join("variables"),
        }),
        tables: Rc::new(move |cx| {
            crate::plugin::plugins().iter().flat_map(|p| p.console_tables(&st_tables, cx)).collect()
        }),
        open: Rc::new(move |name, cx| {
            let name = name.to_string();
            st_open.update(cx, |s, cx| s.set_status(format!("{name}: shown in Sort and Curate"), cx));
        }),
        sent: Rc::new(move |tables, cx| {
            let names: Vec<String> = tables.iter().map(|t| t.name.clone()).collect();
            st_sent.update(cx, |s, cx| {
                s.set_status(format!("Code handed over {} (kept in the Console's folder)", names.join(", ")), cx)
            });
        }),
    });
    let folder =
        project(store.read(cx)).and_then(|r| r.parent().map(std::path::Path::to_path_buf)).unwrap_or(fallback.clone());
    let console_dir = fallback.join("console");
    let console = cx.new(|cx| kitchen_editor::ConsoleView::new(host, folder, console_dir, window, cx));
    code.update(cx, |c, _| c.set_console(console));
}

#[cfg(test)]
mod tests {
    use dspk_session::command::Changed;

    use super::*;

    #[test]
    fn documents_are_written_again_only_when_theirs_changed() {
        let of = |e| Documents::changed_by(&e);
        assert_eq!(of(AppEvent::Document(Changed::Graph)), Some(Documents::Pipeline));
        assert_eq!(of(AppEvent::Document(Changed::Plugin("v1".into(), "p".into()))), Some(Documents::Plugins));
        assert_eq!(of(AppEvent::Document(Changed::Views)), Some(Documents::All));
        assert_eq!(of(AppEvent::RecordingChanged), Some(Documents::All));
        assert_eq!(of(AppEvent::Document(Changed::Display("v1".into()))), None);
        assert_eq!(of(AppEvent::WindowMoved), None);
    }
}
