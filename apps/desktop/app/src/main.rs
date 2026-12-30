//! DSP App: the workbench (`dspk-app-views`: any multichannel signal) with the plugins it is built
//! with (feature `synapse`: electrophysiology, `dspk-app-synapse`): its workspaces, on one
//! timeline. `--snapshot` uses the data
//! layer and the trace renderer alone.

mod sharing;

use dspk_app_views::{app, data, di, navigation, plugin, screens, ui};

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Result;
use clap::Parser;
use gpui_kit::component::TitleBar;
use gpui_kit::{App, AppContext as _, Bounds, TitlebarOptions, WindowBounds, WindowOptions, px, size};

use data::preferences::Session;
use data::recording::{Dataset, SourceSet, SpikeEventStore};
use data::store::Store;
use dspk_session::timeline::TimelineState;
use navigation::actions;
use screens::explore::trace::renderer::{TimeViewKind, WaveformRenderer};
use screens::explore::trace::view::TimeView;
use ui::assets;

#[derive(Parser, Debug)]
#[command(name = "dspk-app", version)]
#[command(about = "DSP App: electrophysiology workbench (GPUI): docked time views on one timeline")]
struct Args {
    /// Recording to open: SpikeGLX .bin/.cbin, raw .bin with a JSON .meta, or a Zarr store
    /// (`dspk-app <path>`, or `--file <path>`). Without it (and without --synthetic) the
    /// start screen shows, or the last recording when Settings → Start says so.
    #[arg(value_name = "PATH", conflicts_with = "file")]
    path: Option<PathBuf>,

    /// Same as PATH.
    #[arg(short, long)]
    file: Option<PathBuf>,

    /// Open a procedural recording of this length instead, e.g. 90s, 10m, 2h
    #[arg(long)]
    synthetic: Option<String>,

    /// Channels of the --synthetic recording
    #[arg(short, long, default_value_t = 32)]
    channels: usize,

    /// Sample rate of the --synthetic recording in Hz
    #[arg(short = 'r', long, default_value_t = 30_000.0)]
    sample_rate: f64,

    /// Render one view to this PNG (no window) and exit
    #[arg(long)]
    snapshot: Option<PathBuf>,

    /// Render the snapshot as a heatmap
    #[arg(long)]
    heatmap: bool,

    /// Source (signal) of the file for --snapshot, by name or id (e.g. EMG)
    #[arg(long)]
    source: Option<String>,

    /// Where the --snapshot window is centred (seconds)
    #[arg(long, default_value_t = 2.45)]
    at: f64,

    /// Neither read nor write the saved session (recent files, workspace)
    #[arg(long)]
    no_session: bool,

    /// Start with the built-in layout and the side panels written as scripts off (also
    /// KITCHEN_SAFE=1): when one of them makes the app hard to use
    // Read by the frame itself (kitchen_shell::layout::safe_start)
    #[arg(long)]
    safe: bool,
}

/// The plugins this build has, registered before anything opens a file.
fn register_plugins() {
    #[allow(unused_mut)]
    let mut plugins: Vec<Arc<dyn plugin::AppPlugin>> = Vec::new();
    #[cfg(feature = "synapse")]
    plugins.push(Arc::new(dspk_app_synapse::SynapsePlugin::new()));
    plugin::register(plugins);
}

fn main() -> Result<()> {
    // dspk's names on the wire, before any authority, TLS configuration or connection
    dspk_stream::init();
    tracing_subscriber::fmt::init();
    register_plugins();
    let mut args = Args::parse();
    args.file = args.file.take().or(args.path.take());

    if args.safe {
        tracing::info!("safe start: the built-in layout, side panels written as scripts off");
    }
    if let Some(path) = &args.snapshot {
        return snapshot(&args, path);
    }

    let session_path = if args.no_session { None } else { Session::path() };
    let mut session = Session::load(session_path.as_deref());
    // settings.toml and keybindings.toml, the two files the user edits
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
    // The compute runtime chosen in Settings, unless the environment names one
    if let Some(runtime) = session.runtime.as_deref().filter(|r| !r.is_empty())
        && std::env::var_os("DSPK_RUNTIME").is_none()
    {
        // SAFETY: no other thread exists yet (the UI, the work pool and the network runtime all
        // start below), so nothing reads the environment while it changes
        unsafe { std::env::set_var("DSPK_RUNTIME", runtime) };
    }
    // What to open at start: --synthetic, --file, else the last recording when Settings says so
    let synthetic = args.synthetic.as_deref().map(parse_duration).transpose()?;
    let file = args
        .file
        .clone()
        .map(|p| std::fs::canonicalize(&p).unwrap_or(p))
        .or_else(|| session.reopen_last.then(|| session.recent.first().cloned().filter(|p| p.exists())).flatten());
    let (channels, rate) = (args.channels, args.sample_rate);

    gpui_kit::application().with_assets(assets::app_assets()).run(move |cx: &mut App| {
        gpui_kit::init(cx);
        actions::bind_keys(cx);
        di::install(cx);
        // One main window: closing it ends the app (Linux / Windows convention)
        cx.on_window_closed(|cx, _| cx.quit()).detach();
        // The preferences and the session written in the background: what waits is written now
        cx.on_app_quit(|_| async { dspk_app_views::data::writer::flush() }).detach();

        // Who works: the people (what is saved names them)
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
        for p in plugin::plugins() {
            p.install(&store, cx);
        }
        // After the plugins: what they add to a project's core is shared with it
        sharing::install(&store, cx);
        let options = WindowOptions {
            titlebar: Some(TitlebarOptions { title: Some("dsp-kitchen".into()), ..TitleBar::title_bar_options() }),
            window_bounds: Some(WindowBounds::Windowed(Bounds::centered(None, size(px(1400.), px(880.)), cx))),
            window_min_size: Some(size(px(760.), px(520.))),
            app_id: Some("org.neuro-kitchen.dspk-app".into()),
            // The app draws its own frame on Linux (rounded corners and a shadow while it floats,
            // no shadow margin around it): the window behind the corners is transparent
            window_background: gpui_kit::WindowBackgroundAppearance::Transparent,
            window_decorations: Some(gpui_kit::WindowDecorations::Client),
            ..TitleBar::window_options()
        };
        let s = store.clone();
        // Once the window is open: what the command line named
        let then = move |_, root: gpui_kit::Entity<app::DspApp>, cx: &mut gpui_kit::App| match (synthetic, file) {
            (Some(d), _) => store.update(cx, |s, cx| s.open_synthetic(channels, rate, d, cx)),
            (None, Some(p)) => root.update(cx, |a, cx| a.open_any(p, cx)),
            (None, None) => {}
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

/// Renders the default traces (or heatmap) view of the recording around `--at` to a PNG, exact
/// at any zoom: the pyramid is built over the visible window first.
fn snapshot(args: &Args, path: &std::path::Path) -> Result<()> {
    let sources = match (&args.synthetic, &args.file) {
        (Some(d), _) => SourceSet::single(Dataset::procedural(args.channels, args.sample_rate, parse_duration(d)?)?),
        (None, Some(p)) => SourceSet::open(p)?,
        (None, None) => anyhow::bail!("--snapshot needs --file or --synthetic"),
    };
    let entry = match &args.source {
        Some(name) => sources
            .entries()
            .iter()
            .find(|e| &e.name == name || &e.id == name)
            .ok_or_else(|| anyhow::anyhow!("no source {name}"))?
            .clone(),
        None => sources.default_entry().clone(),
    };
    let (w, h) = (1200u32, 600u32);
    let mut timeline = TimelineState::new(sources.extent_sec());
    timeline.scrub_to(args.at);
    let kind = if args.heatmap { TimeViewKind::Heatmap } else { TimeViewKind::Traces };
    let mut view = TimeView::new(1, kind, Vec::new());
    view.set_source(&entry.id, &entry.name, &entry.unit, entry.channels);
    view.set_canvas(w, h, 1.0);
    let dataset = sources.get(&entry.id);
    let window = |t: f64| ((t - dataset.start_time_sec) * dataset.sample_rate).max(0.0) as u64;
    let (start, end) =
        (window(timeline.window_start_sec), window(timeline.window_start_sec + timeline.visible_window_sec));
    dataset.signal().prepare(start, end)?;
    let req = view.render_request(
        &timeline,
        dataset.signal().clone(),
        Arc::new(SpikeEventStore::default()),
        ui::theme::palette::Palette::DARK,
    );
    let (frame, scale) = WaveformRenderer::default().render_scaled(&req);
    view.amp_scale = scale;
    println!("Source {} · scale bar {}", dataset.name, view.scale_bar_label());
    image::save_buffer(path, &frame.to_rgba(), w, h, image::ExtendedColorType::Rgba8)?;
    println!("Plot snapshot saved to {} ({w}x{h} px).", path.display());
    Ok(())
}

/// Parses `90`, `90s`, `10m`, `2h`, `1.5h` into seconds.
fn parse_duration(s: &str) -> Result<f64> {
    let s = s.trim();
    let (num, mult) = match s.chars().last() {
        Some('h') => (&s[..s.len() - 1], 3600.0),
        Some('m') => (&s[..s.len() - 1], 60.0),
        Some('s') => (&s[..s.len() - 1], 1.0),
        _ => (s, 1.0),
    };
    Ok(num.parse::<f64>()? * mult)
}
