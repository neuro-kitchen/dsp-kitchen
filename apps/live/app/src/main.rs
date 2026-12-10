//! dspk-live: dsp-kitchen's live app. The same core as dspk-app (`dspk-app-views`: Explore,
//! Pipeline, the views, the frame) with the devices on and no offline plugins: it opens on the
//! devices (connect, take control, send a chain, open a tap in Explore), and a tap in Explore
//! follows the run live with its bar (state, Preview, Record, Stop, Mark, Live). Its preferences,
//! layout and recent files are its own (`<config>/dspk-live/`), apart from dspk-app's.

use dspk_app_views::{app, data, di, navigation, plugin, ui};

use std::path::PathBuf;

use anyhow::Result;
use clap::Parser;
use gpui_kit::component::TitleBar;
use gpui_kit::{App, AppContext as _, Bounds, TitlebarOptions, WindowBounds, WindowOptions, px, size};

use data::preferences::Session;
use data::store::Store;
use navigation::actions;
use ui::assets;

/// This app's folder for its preferences and session (dspk-app keeps its own).
const APP_FOLDER: &str = "dspk-live";

#[derive(Parser, Debug)]
#[command(name = "dspk-live", version)]
#[command(about = "dspk-live: connect to dspk devices, direct a run, follow it live")]
struct Args {
    /// A finished recording to open (a device's raw.zarr, or any recording dspk-app opens);
    /// without it the app opens on the devices.
    #[arg(value_name = "PATH")]
    path: Option<PathBuf>,

    /// Neither read nor write the saved session (recent files, workspace)
    #[arg(long)]
    no_session: bool,
}

fn main() -> Result<()> {
    // dspk's names on the wire, before any authority, TLS configuration or connection
    dspk_stream::init();
    tracing_subscriber::fmt::init();
    data::preferences::set_app_folder(APP_FOLDER);
    // No plugins: the offline ones (spike sorting) are dspk-app's
    plugin::register(Vec::new());
    let args = Args::parse();

    let session_path = if args.no_session { None } else { Session::path() };
    let mut session = Session::load(session_path.as_deref());
    let settings_path = if args.no_session { None } else { Session::settings_path() };
    let keys_path = if args.no_session { None } else { Session::keybindings_path() };
    for notice in
        settings_path.as_deref().map(|p| data::settings::Settings::load_into(&mut session, p)).unwrap_or_default()
    {
        eprintln!("{notice}");
    }
    if let Some(path) = &keys_path {
        data::settings::load_keybindings(path);
    }
    let file = args.path.clone().map(|p| std::fs::canonicalize(&p).unwrap_or(p));

    gpui_kit::application().with_assets(assets::app_assets()).run(move |cx: &mut App| {
        gpui_kit::init(cx);
        actions::bind_keys(cx);
        di::install(cx);
        cx.on_window_closed(|cx, _| cx.quit()).detach();
        cx.on_app_quit(|_| async { dspk_app_views::data::writer::flush() }).detach();
        dspk_app_views::data::history::install();
        let document = if args.no_session { None } else { Session::document_path() };
        let store = cx.new(|cx| {
            let mut store = Store::new(session, session_path);
            if let Some(path) = document {
                store.attach_document(path, cx);
            }
            if let Some(path) = settings_path {
                store.attach_settings(path, cx);
            }
            store
        });
        let options = WindowOptions {
            titlebar: Some(TitlebarOptions { title: Some("dspk-live".into()), ..TitleBar::title_bar_options() }),
            window_bounds: Some(WindowBounds::Windowed(Bounds::centered(None, size(px(1400.), px(880.)), cx))),
            window_min_size: Some(size(px(760.), px(520.))),
            app_id: Some("org.neuro-kitchen.dspk-live".into()),
            window_background: gpui_kit::WindowBackgroundAppearance::Transparent,
            window_decorations: Some(gpui_kit::WindowDecorations::Client),
            ..TitleBar::window_options()
        };
        let s = store.clone();
        // Once the window is open: the recording named, else the devices
        let then =
            move |handle: gpui_kit::AnyWindowHandle, root: gpui_kit::Entity<app::DspApp>, cx: &mut App| match file {
                Some(p) => root.update(cx, |a, cx| a.open_any(p, cx)),
                None => {
                    let _ = handle.update(cx, |_, window, cx| {
                        let registry = root.read(cx).registry.clone();
                        if let Err(e) = registry.run("file.devices", serde_json::Value::Null, window, cx) {
                            tracing::warn!("opening the devices: {e}");
                        }
                    });
                }
            };
        kitchen_ui::window::open_then(
            options,
            cx,
            move |window, cx| cx.new(|cx| app::DspApp::new(s, window, cx)),
            then,
        );
        cx.activate(true);
    });
    Ok(())
}
