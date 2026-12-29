//! A dspk panel written as a script. This program gives the script one function, `call` of the
//! module `dspk`: the curation service's calls (`dspk_electrophysiology::curation::service`), JSON
//! in and out. The script has no files, network or programs; the panel is drawn natively by GPUI.
//!
//! `script-panels <x.sorting.zarr> [--panel panels/units] [--read-only]`; saving a file of the
//! panel shows the change in the open window.

mod socket;

use std::path::PathBuf;

use anyhow::{Context as _, Result};
use clap::Parser;
use gpui_kit::{App, Bounds, TitlebarOptions, WindowBounds, WindowOptions, px, size};
use gpui_shell::{Capabilities, ShellRuntime};

#[derive(Parser)]
#[command(name = "script-panels")]
struct Args {
    /// The sorting (`.sorting.zarr`) the panel shows
    sorting: PathBuf,
    /// The panel's folder (its `main.js`)
    #[arg(long, default_value = concat!(env!("CARGO_MANIFEST_DIR"), "/panels/units"))]
    panel: PathBuf,
    /// The panel may look, not save
    #[arg(long)]
    read_only: bool,
}

fn main() -> Result<()> {
    tracing_subscriber::fmt().with_writer(std::io::stderr).init();
    let args = Args::parse();
    let sorting = args.sorting.canonicalize().with_context(|| args.sorting.display().to_string())?;
    let panel = gpui_shell::resolve_app_root(&args.panel, "main.js")?;
    gpui_shell::export_module(socket::module(sorting, !args.read_only)).map_err(|e| anyhow::anyhow!("{e}"))?;

    gpui_kit::application().run(move |cx: &mut App| {
        gpui_kit::init(cx);
        gpui_shell::init(cx);
        // Nothing but `dspk`
        gpui_shell::set_capabilities(Capabilities::new());
        cx.on_window_closed(|cx, _| cx.quit()).detach();
        let runtime = match ShellRuntime::new(cx) {
            Ok(runtime) => runtime,
            Err(e) => {
                eprintln!("the script runtime did not start: {e:#}");
                std::process::exit(1);
            }
        };
        let options = WindowOptions {
            window_bounds: Some(WindowBounds::Windowed(Bounds::centered(None, size(px(760.), px(640.)), cx))),
            titlebar: Some(TitlebarOptions { title: Some("Units (a script)".into()), ..Default::default() }),
            ..Default::default()
        };
        let loader = runtime.clone();
        let opening = gpui_kit::open_window(options, cx, move |window, cx| {
            loader.try_load(&panel, window, cx).unwrap_or_else(|e| {
                eprintln!("the panel did not load: {e:#}");
                std::process::exit(1);
            })
        });
        cx.spawn(async move |cx| {
            let Ok((window, root)) = opening.await else { return };
            let watching = cx.update(|cx| window.update(cx, |_, window, cx| runtime.watch(&root, window, cx)));
            match watching {
                Ok(Ok(watch)) => watch.forget(),
                Ok(Err(e)) => eprintln!("changes are not watched: {e}"),
                Err(e) => eprintln!("changes are not watched: {e}"),
            }
        })
        .detach();
    });
    Ok(())
}
