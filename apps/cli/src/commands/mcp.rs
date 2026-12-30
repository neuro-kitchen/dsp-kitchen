//! `mcp`: the recordings and sortings of a folder as an agent's tools, over stdin and stdout, with
//! no window open. The core is the one the desktop app has (dspk-core with synapse's plug); when
//! the app has the folder open and shares it (Settings), it is the app's own, documents and all.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::Context;
use clap::Args;
use dspk_core::Core;
use dspk_electrophysiology::plug::Synapse;
use kitchen_client::{Reach, Runtime};
use kitchen_mcp::{McpServer, RuntimeTools};

/// What an agent is told first, before how the tools go together.
const ABOUT: &str = "dsp-kitchen: neural recordings and spike sorting. `sources` lists the folder's recordings \
                     (signal) and sortings (dspk:sorting). The work on them is a document of the kind \
                     `session`, opened by the folder (`.`): `session_edit` opens a recording as a view and \
                     adds the steps it applies (`ops` lists them with their parameters), `session_write` \
                     writes a view to `results/`. `sorting_sorters` lists the spike sorters and \
                     `sorting_start` sorts a view; both kinds of work are runs: `run_watch` them. \
                     `sorting_list` says what each sorting was made from. A sorting is curated as a document of the kind \
                     `curation`, opened by the sorting's path: `curation_units` and `curation_unit` give its \
                     units' numbers and which units are alike, `curation_edit` labels, merges and splits them. \
                     The recording itself is never changed.";

#[derive(Args, Debug)]
pub struct McpArgs {
    /// The folder the agent works in: recordings, sortings, `results/`. Nothing outside it, and no
    /// hidden file, can be named
    #[arg(default_value = ".")]
    folder: PathBuf,
    /// Who the agent works for: its edits are recorded as made by this name, through `mcp`
    /// (default: this computer's user)
    #[arg(long, env = "DSPK_MCP_BY")]
    by: Option<String>,
}

/// Serves the folder until the agent goes away. Stdout is the protocol's: only that is written there.
pub async fn run(args: &McpArgs) -> anyhow::Result<()> {
    let by = args.by.clone().filter(|by| !by.trim().is_empty()).unwrap_or_else(user);
    let folder = args.folder.clone();
    // Looking for the app may wait a moment on the network
    let app = tokio::task::spawn_blocking(move || dspk_stream::shared::join(&folder)).await?;
    if let Some(app) = app {
        anstream::eprintln!("joined the dsp-kitchen app that has this folder open: its documents, its unsaved edits");
        // Its documents stay open in the app, unsaved edits and all
        return serve(Arc::new(app), &by).await;
    }
    let core = core(&args.folder)?;
    serve(core.local().clone(), &by).await?;
    // They were this program's: it ends now
    for doc in core.documents().docs(Reach::Everything).into_iter().filter(|d| d.unsaved) {
        anstream::eprintln!("{}: edits that were not saved are lost", doc.path);
    }
    Ok(())
}

async fn serve(runtime: Arc<dyn Runtime>, by: &str) -> anyhow::Result<()> {
    kitchen_mcp::serve_stdio(server(runtime, by)?).await.map_err(anyhow::Error::msg).context("the agent's connection")
}

/// The core of `folder`, spike sorting in it.
pub fn core(folder: &Path) -> anyhow::Result<Core> {
    Core::new(folder, vec![Arc::new(Synapse::default())]).with_context(|| format!("opening {}", folder.display()))
}

/// `runtime` for an agent that works for `by`.
pub fn server(runtime: Arc<dyn Runtime>, by: &str) -> anyhow::Result<McpServer> {
    let tools = RuntimeTools::new(runtime, by)?;
    Ok(tools.server("dspk", env!("CARGO_PKG_VERSION"), ABOUT))
}

/// This computer's user, as the system says it.
fn user() -> String {
    ["USER", "USERNAME"]
        .iter()
        .find_map(|name| std::env::var(name).ok().filter(|v| !v.is_empty()))
        .unwrap_or_else(|| kitchen_services::people::GUEST.into())
}
