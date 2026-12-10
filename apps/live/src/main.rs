//! `dspk-live`: dsp-kitchen's live app (devices, streaming, director and viewers), built on
//! `gpui-kit` and `kitchen-ui` matching the Plan 1 UI specification.

mod client;
mod renderer;
mod state;
mod video_bridge;
mod views;

use std::path::PathBuf;

use clap::Parser;
use gpui_kit::{App, AppContext as _, Bounds, TitlebarOptions, WindowBounds, WindowOptions, px, size};

use client::{LiveBridge, LiveCommand};
use views::LiveApp;

#[derive(Parser, Debug)]
#[command(name = "dspk-live", version, about = "dsp-kitchen live: Source Engine director, viewer and monitor")]
struct Args {
    /// Device QUIC endpoint to connect to on launch (e.g. 127.0.0.1:50060).
    #[arg(long)]
    device: Option<String>,
    /// Optional separate video device QUIC endpoint (e.g. 127.0.0.1:50061).
    #[arg(long)]
    video_device: Option<String>,
    /// Client identity PEM from `dspk pair`.
    #[arg(long)]
    identity: Option<PathBuf>,
    /// Optional client identity PEM for the video device (defaults to --identity).
    #[arg(long)]
    video_identity: Option<PathBuf>,
    /// TLS server name in the device certificate.
    #[arg(long, default_value = "localhost")]
    name: String,
}

fn main() -> anyhow::Result<()> {
    dspk_stream::init();
    tracing_subscriber::fmt().with_max_level(tracing::Level::INFO).init();
    let args = Args::parse();

    let bridge = LiveBridge::spawn();
    if let (Some(addr), Some(identity)) = (args.device, args.identity.clone()) {
        bridge.send(LiveCommand::Connect { addr, name: args.name.clone(), identity });
    }
    if let (Some(addr), Some(identity)) = (args.video_device, args.video_identity.or(args.identity)) {
        bridge.send(LiveCommand::ConnectVideo { addr, name: args.name, identity });
    }

    gpui_kit::application().run(move |cx: &mut App| {
        gpui_kit::init(cx);
        kitchen_ui::theme::use_look(kitchen_ui::Look::new(kitchen_ui::Palette::LIME), cx);
        cx.on_window_closed(|cx, _| cx.quit()).detach();

        let options = WindowOptions {
            titlebar: Some(TitlebarOptions { title: Some("dsp-kitchen live".into()), ..Default::default() }),
            window_bounds: Some(WindowBounds::Windowed(Bounds::centered(None, size(px(1360.), px(840.)), cx))),
            window_min_size: Some(size(px(800.), px(540.))),
            app_id: Some("org.neuro-kitchen.dspk-live".into()),
            ..Default::default()
        };
        let b = bridge.clone();
        kitchen_ui::window::open_then(
            options,
            cx,
            move |_window, cx| cx.new(|cx| LiveApp::new(b, cx)),
            |_, _, _| {},
        );
        cx.activate(true);
    });

    Ok(())
}
