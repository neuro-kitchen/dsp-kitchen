//! `device`: run a dspk device (as the `dspk-device` program does), or work with one as a client.
//!
//! ```bash
//! dspk device run --generator --channels 32 --rate 30000 --pair      # a device, here
//! dspk pair 127.0.0.1:50060 42-1234-5678 --out me.pem                 # once, with its code
//! dspk device status    --identity me.pem 127.0.0.1:50060
//! dspk device configure --identity me.pem 127.0.0.1:50060 chain.json  # takes control first
//! dspk device start     --identity me.pem 127.0.0.1:50060 --label test
//! dspk device watch     --identity me.pem 127.0.0.1:50060 gen --seconds 5
//! dspk device set       --identity me.pem 127.0.0.1:50060 spikes level -80
//! dspk device pair-code --identity me.pem 127.0.0.1:50060             # a viewer pairs with it
//! dspk device stop      --identity me.pem 127.0.0.1:50060
//! ```

use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::Context;
use clap::{Args, Subcommand};
use dspk::io::live::GeneratorParams;
use dspk_stream::device::{DEFAULT_PORT, DeviceConfig, LiveDevice, serve};
use dspk_stream::live::quic::DeviceClient;
use dspk_stream::live::quic::live_client_config;
use dspk_stream::live::wire;
use kitchen_network::auth::ClientIdentity;
use kitchen_network::tls::ServerTrust;

#[derive(Args, Debug)]
pub struct DeviceArgs {
    #[command(subcommand)]
    command: DeviceCommand,
}

#[derive(Subcommand, Debug)]
enum DeviceCommand {
    /// Run a device here, from its device.toml or with a generator
    Run(RunArgs),
    /// The device's state, its run, its sources' health
    Status(ClientArgs),
    /// Send a chain (a pipeline spec, JSON or TOML); takes control first
    Configure {
        #[command(flatten)]
        client: ClientArgs,
        spec: PathBuf,
        /// Only check it: what the device would refuse, and why
        #[arg(long)]
        dry_run: bool,
    },
    /// Start a run: a recording, or a preview that stores nothing
    Start {
        #[command(flatten)]
        client: ClientArgs,
        #[arg(long)]
        preview: bool,
        #[arg(long, default_value = "")]
        label: String,
        #[arg(long, default_value = "")]
        notes: String,
    },
    /// Stop the run
    Stop(ClientArgs),
    /// Change one parameter of the running chain (its filters start again), e.g. `spikes level -80`
    Set {
        #[command(flatten)]
        client: ClientArgs,
        node: String,
        parameter: String,
        /// The new value as JSON: a number, a list `[300, 3000]`, a string `"forward"`
        value: String,
    },
    /// Put a marker in the run ("sensor moved")
    Mark {
        #[command(flatten)]
        client: ClientArgs,
        label: String,
    },
    /// A one-time pairing code for another computer (director only): a viewer, or with
    /// --control one that may direct
    PairCode {
        #[command(flatten)]
        client: ClientArgs,
        #[arg(long)]
        control: bool,
    },
    /// The device's taps
    Taps(ClientArgs),
    /// Receive a tap for a while: frames, throughput, drops, and p50/p95/p99/max latency
    Watch {
        #[command(flatten)]
        client: ClientArgs,
        tap: String,
        #[arg(long, default_value_t = 5.0)]
        seconds: f64,
        /// Optional channel subset for signal taps (e.g. "0..32" or "0,1,2"; empty = all)
        #[arg(long)]
        channels: Option<String>,
        /// QUIC delivery mode: reliable | deadline | datagram
        #[arg(long, default_value = "reliable")]
        delivery: String,
        /// Delivery deadline in ms for deadline/datagram modes (0 = default 50 ms)
        #[arg(long, default_value_t = 50)]
        deadline_ms: u32,
    },
    /// What this machine's network offers (interfaces and link speeds, RDMA devices) and which
    /// low-latency socket options the kernel allows a device (busy polling, buffer sizes)
    Network,
    /// Probe Khronos Vulkan Video hardware GPUs (vendor-neutral, no NVENC) & benchmark encode
    VulkanVideo {
        #[arg(long, default_value_t = 1920)]
        width: u32,
        #[arg(long, default_value_t = 1080)]
        height: u32,
        #[arg(long, default_value_t = 60)]
        frames: usize,
        /// Skip running the ffmpeg h264_vulkan hardware encode benchmark (probe only)
        #[arg(long)]
        probe_only: bool,
    },
    /// Benchmark pure-Rust ISO/IEC 21122 JPEG XS encode/decode latency & PSNR
    BenchCodec {
        #[arg(long, default_value_t = 400)]
        width: u32,
        #[arg(long, default_value_t = 450)]
        height: u32,
        #[arg(long, default_value_t = 2)]
        quantization: u8,
        #[arg(long, default_value_t = 10)]
        frames: usize,
    },
    /// Fetch lightweight 1-second timeline overview bins (morning reconnect catch-up)
    Timeline {
        #[command(flatten)]
        client: ClientArgs,
        #[arg(long, default_value = "")]
        filter: String,
        #[arg(long, default_value_t = 200)]
        max_bins: u32,
    },
    /// The device's last log entries
    Log(ClientArgs),
    /// Read a tap from shared memory, on the device's machine (`[local] shm = true`): frames,
    /// samples and losses per second, without the network
    #[cfg(unix)]
    ReadShm {
        /// The device's name (its config's `name`)
        device: String,
        /// The tap (a source's name, or a chain's tap)
        tap: String,
        #[arg(long, default_value_t = 5.0)]
        seconds: f64,
    },
    /// Monitor a device: prints immediate Catch-Up Summary and live health telemetry
    Monitor {
        #[command(flatten)]
        client: ClientArgs,
        /// Optional duration in seconds (omit to monitor until Ctrl-C)
        #[arg(long)]
        seconds: Option<f64>,
        /// Poll interval in seconds
        #[arg(long, default_value_t = 1.0)]
        interval: f64,
    },
}

#[derive(Args, Debug)]
pub struct RunArgs {
    #[arg(long, conflicts_with = "generator")]
    config: Option<PathBuf>,
    #[arg(long)]
    generator: bool,
    #[arg(long, default_value_t = 32)]
    channels: usize,
    #[arg(long, default_value_t = 30_000.0)]
    rate: f64,
    #[arg(long, default_value_t = 1)]
    seed: u64,
    #[arg(long, default_value = "dspk-device-data")]
    data: PathBuf,
    #[arg(long)]
    listen: Option<SocketAddr>,
    /// Print a pairing code for a director
    #[arg(long)]
    pair: bool,
}

#[derive(Args, Debug)]
pub struct ClientArgs {
    /// This computer's identity, from `dspk pair` with the device
    #[arg(long)]
    identity: PathBuf,
    /// The device: host:port (UDP)
    device: String,
    /// The name in the device's certificate
    #[arg(long, default_value = "localhost")]
    name: String,
}

async fn connect(args: &ClientArgs) -> anyhow::Result<DeviceClient> {
    let identity =
        ClientIdentity::from_file(&args.identity).with_context(|| format!("reading {}", args.identity.display()))?;
    let config = live_client_config(&ServerTrust::from_identity(&identity), Some(&identity))?;
    let addr = tokio::net::lookup_host(&args.device)
        .await
        .with_context(|| format!("resolving {}", args.device))?
        .next()
        .with_context(|| format!("{}: no address", args.device))?;
    Ok(DeviceClient::connect(addr, &args.name, config).await?)
}

/// `stopped`, `running`, … (the protocol's names without their prefix).
fn state_name(state: i32) -> String {
    wire::DeviceState::try_from(state)
        .map(|s| s.as_str_name().trim_start_matches("DEVICE_STATE_").to_ascii_lowercase())
        .unwrap_or_else(|_| "?".into())
}

fn print_status(s: &wire::DeviceStatus) {
    let state = state_name(s.state);
    println!("state     {state}{}", if s.message.is_empty() { String::new() } else { format!(" ({})", s.message) });
    println!("director  {}", if s.director.is_empty() { "none" } else { &s.director });
    let waiting = s.run.as_ref().is_some_and(|r| r.running && r.head_sample == 0);
    if let Some(run) = &s.run {
        let what = if run.recording { format!("recording {}", run.path) } else { "preview".into() };
        if waiting {
            println!("run       {what}: starting, waiting for the first data");
        } else {
            println!(
                "run       {what}: {} samples{}, {} lost",
                run.head_sample,
                if run.running { " so far" } else { "" },
                run.lost_samples
            );
        }
    }
    for src in &s.sources {
        let health = if waiting {
            "starting".into()
        } else if src.connected {
            format!("connected at {:.1} Hz", src.measured_rate_hz)
        } else {
            "SILENT (no data for over a second)".into()
        };
        println!(
            "source    {}: {health}, {} checksum errors, {} lost",
            src.name, src.checksum_errors, src.lost_samples
        );
    }
    if let Some(h) = &s.health
        && !waiting
    {
        println!(
            "health    block latency {} µs median, {} µs max; ring {:.0} %; {} frames dropped",
            h.block_latency_median_us,
            h.block_latency_max_us,
            h.ring_use * 100.0,
            h.frames_dropped
        );
    }
}

/// Runs `f` with a connection, then closes it so the device sees this client leave at once.
async fn with_device<T>(
    args: &ClientArgs,
    f: impl AsyncFnOnce(&DeviceClient) -> anyhow::Result<T>,
) -> anyhow::Result<T> {
    let device = connect(args).await?;
    let result = f(&device).await;
    device.finish().await;
    result
}

pub async fn run(args: &DeviceArgs) -> anyhow::Result<()> {
    match &args.command {
        DeviceCommand::Run(a) => {
            let config = match (&a.config, a.generator) {
                (Some(path), _) => DeviceConfig::from_file(path)?,
                (None, true) => {
                    let params = GeneratorParams { channels: a.channels, sample_rate_hz: a.rate, seed: a.seed, ..Default::default() };
                    DeviceConfig::generator(a.data.clone(), a.listen.unwrap_or(SocketAddr::from(([127, 0, 0, 1], DEFAULT_PORT))), params)
                }
                (None, false) => anyhow::bail!("give --config device.toml, or --generator"),
            };
            let device = tokio::task::spawn_blocking(move || LiveDevice::open(config)).await??;
            serve(device, a.pair, |l| {
                println!("Device listening on {} (QUIC)", l.addr);
                println!("Authority: {} (SHA-256)", l.authority_fingerprint);
                if let Some(web) = l.web_addr {
                    println!("Pages: http://{web}/live");
                }
                if let Some(code) = &l.pairing_code {
                    println!("Pairing code (director): {code}   →   dspk pair {} {code}", l.addr);
                }
            })
            .await
        }
        DeviceCommand::Status(c) => with_device(c, async |d| Ok(print_status(&d.status().await?))).await,
        DeviceCommand::Configure { client, spec, dry_run } => {
            let text = std::fs::read_to_string(spec).with_context(|| format!("reading {}", spec.display()))?;
            with_device(client, async |d| {
                if !dry_run {
                    d.request_control().await?;
                }
                let result = d.configure(&text, *dry_run).await?;
                if result.refusals.is_empty() {
                    let chain = result.chain.unwrap_or_default();
                    let taps = chain.taps.iter().map(|t| t.name.as_str()).collect::<Vec<_>>().join(", ");
                    println!("{}: {} taps ({taps}), blocks of {} samples, delay {} samples", if *dry_run { "Accepted" } else { "Configured" }, chain.taps.len(), chain.block_samples, chain.delay_samples);
                    Ok(())
                } else {
                    println!("Refused:");
                    for r in &result.refusals {
                        println!("  {} ({}): {}", if r.node.is_empty() { "spec" } else { &r.node }, r.op, r.reason);
                    }
                    anyhow::bail!("{} refusal(s)", result.refusals.len())
                }
            })
            .await
        }
        DeviceCommand::Start { client, preview, label, notes } => with_device(client, async |d| {
            d.request_control().await?;
            print_status(&d.start(!preview, label, notes).await?);
            Ok(())
        })
        .await,
        DeviceCommand::Stop(c) => with_device(c, async |d| {
            d.request_control().await?;
            print_status(&d.stop().await?);
            Ok(())
        })
        .await,
        DeviceCommand::Set { client, node, parameter, value } => with_device(client, async |d| {
            d.request_control().await?;
            d.set_parameter(node, parameter, value).await?;
            println!("{node}.{parameter} = {value} (the chain's filters start again from the next block)");
            Ok(())
        })
        .await,
        DeviceCommand::Mark { client, label } => with_device(client, async |d| {
            let s = d.mark(0, label).await?;
            println!("Marked {label:?} at sample {}", s.run.map_or(0, |r| r.head_sample));
            Ok(())
        })
        .await,
        DeviceCommand::PairCode { client, control } => with_device(client, async |d| {
            d.request_control().await?;
            let code = d.pairing_code(*control).await?;
            let what = if *control { "may direct" } else { "watch only" };
            println!("Pairing code ({what}): {}   →   dspk pair {} {} --name <its name>", code.code, client.device, code.code);
            Ok(())
        })
        .await,
        DeviceCommand::Taps(c) => with_device(c, async |d| {
            for t in d.list_taps().await? {
                let kind = wire::TapKind::try_from(t.kind).map(|k| k.as_str_name().trim_start_matches("TAP_KIND_").to_ascii_lowercase()).unwrap_or_else(|_| "?".into());
                println!("{:<16} {kind:<8} {:>3} channels  {}", t.name, t.channels.len(), if t.node.is_empty() { "raw data".to_string() } else { format!("node {}", t.node) });
            }
            Ok(())
        })
        .await,
        DeviceCommand::Watch { client, tap, seconds, channels, delivery, deadline_ms } => with_device(client, async |d| {
            let picked = parse_channel_spec(channels.as_deref())?;
            let mode = match delivery.to_ascii_lowercase().as_str() {
                "reliable" | "stream" => wire::DeliveryMode::DeliveryReliableStream,
                "deadline" | "moq" => wire::DeliveryMode::DeliveryMoqDeadline,
                "datagram" | "dgram" => wire::DeliveryMode::DeliveryQuicDatagram,
                other => anyhow::bail!("unknown --delivery {other:?} (expected reliable, deadline, or datagram)"),
            };
            let clock = d.clock().await.ok();
            let mut rx = d.subscribe_with(tap, &picked, mode, *deadline_ms).await?;
            let (mut frames, mut values, mut bytes, mut keyframes, mut gaps, mut last_seq, mut latencies) =
                (0u64, 0u64, 0u64, 0u64, 0u64, None::<u64>, Vec::new());
            let start = Instant::now();
            let info = rx.info().clone();
            let ch_count = if picked.is_empty() { info.channels.len().max(1) } else { picked.len() } as u64;
            let events = info.kind == wire::TapKind::Events as i32;
            let video = info.kind == wire::TapKind::Video as i32;
            while start.elapsed() < Duration::from_secs_f64(*seconds) {
                let Ok(next) = tokio::time::timeout(Duration::from_secs(2), rx.next()).await else {
                    println!("no frame for 2 s (is a run going?)");
                    continue;
                };
                let Some(f) = next? else { break };
                if let Some(prev) = last_seq
                    && f.sequence != prev + 1
                {
                    gaps += f.sequence - prev - 1;
                }
                last_seq = Some(f.sequence);
                frames += 1;
                bytes += f.data.len() as u64;
                if f.keyframe {
                    keyframes += 1;
                }
                values += if events || video { f.count as u64 } else { f.count as u64 * ch_count };
                latencies.push(dspk_stream::live::unix_now_ns().saturating_sub(f.sent_unix_ns) / 1000);
            }
            latencies.sort_unstable();
            let p = |q: f64| {
                latencies.get(((latencies.len() as f64 - 1.0) * q).round().max(0.0) as usize).copied().unwrap_or(0)
            };
            let secs = start.elapsed().as_secs_f64().max(1e-6);
            let mbps = (bytes as f64) / (1024.0 * 1024.0) / secs;
            let clock_note = clock
                .map(|c| format!("clock_rtt={} µs offset={} µs", c.round_trip_ns / 1000, c.offset_ns / 1000))
                .unwrap_or_else(|| "clock_rtt=n/a".into());
            if video {
                let w = info.tensor_shape.first().copied().unwrap_or(0);
                let h = info.tensor_shape.get(1).copied().unwrap_or(0);
                println!(
                    "VIDEO {tap} ({w}x{h} {}): {frames} frames ({:.1} fps, {keyframes} keyframes), {:.2} MB/s, {gaps} dropped; latency p50={} µs p95={} µs p99={} µs max={} µs; {clock_note}",
                    info.codec,
                    frames as f64 / secs,
                    mbps,
                    p(0.50),
                    p(0.95),
                    p(0.99),
                    p(1.0),
                );
            } else {
                let what = if events { "events" } else { "values" };
                println!(
                    "{tap} ({ch_count} ch): {frames} frames, {:.0} {what}/s, {:.2} MB/s, {gaps} dropped; latency p50={} µs p95={} µs p99={} µs max={} µs; {clock_note}",
                    values as f64 / secs,
                    mbps,
                    p(0.50),
                    p(0.95),
                    p(0.99),
                    p(1.0),
                );
            }
            Ok(())
        })
        .await,
        DeviceCommand::Network => {
            use kitchen_stream::socket::{Tuning, network, tune};
            let net = network();
            println!("kernel {}", if net.kernel.is_empty() { "(not reported)" } else { &net.kernel });
            for (name, speed) in &net.interfaces {
                match speed {
                    Some(mbps) => println!("  {name}: {mbps} Mb/s"),
                    None => println!("  {name}: link speed not reported"),
                }
            }
            if net.interfaces.is_empty() {
                println!("  no network interface besides loopback");
            }
            println!("RDMA: {}", if net.rdma.is_empty() { "none".to_string() } else { net.rdma.join(", ") });
            let tuning = Tuning::default();
            let socket = std::net::UdpSocket::bind("0.0.0.0:0")?;
            let refused = tune(&socket, tuning);
            println!(
                "socket options a device asks for (busy poll {} µs, buffers {} B):",
                tuning.busy_poll_us, tuning.buffer_bytes
            );
            if refused.is_empty() {
                println!("  all granted");
            }
            for (option, why) in &refused.0 {
                println!("  {option}: {why}");
            }
            Ok(())
        }
        DeviceCommand::VulkanVideo { width, height, frames, probe_only } => {
            use dspk_stream::device::vulkan_video::{
                benchmark_vulkan_h264_encode, probe_vulkan_video, verify_vulkan_encode_session,
            };
            let adapters = probe_vulkan_video()?;
            println!("=== Khronos Vulkan Video Hardware Probe ({} GPU(s)) ===", adapters.len());
            for a in &adapters {
                println!(
                    "  [{}] {} (vendor=0x{:04x}) dec_q={:?} enc_q={:?} h264(d={} e={}) h265(d={} e={}) av1(d={} e={}) intra_refresh={} dmabuf={} max_dec={:?} max_enc={:?} dpb={}",
                    a.index,
                    a.name,
                    a.vendor_id,
                    a.decode_queue_family,
                    a.encode_queue_family,
                    a.decode_h264,
                    a.encode_h264,
                    a.decode_h265,
                    a.encode_h265,
                    a.decode_av1,
                    a.encode_av1,
                    a.intra_refresh,
                    a.dmabuf_zero_copy,
                    a.max_decode_extent,
                    a.max_encode_extent,
                    a.max_dpb_slots,
                );
            }
            if let Some(enc) = adapters.iter().find(|a| a.encode_h264) {
                match verify_vulkan_encode_session(enc.index, *width, *height) {
                    Ok(s) => println!(
                        "  VkVideoSessionKHR verified on {} ({}x{}): dmabuf={} intra_refresh={} bindings={} vram={:.2} MB",
                        s.adapter_name,
                        s.width,
                        s.height,
                        s.dmabuf_enabled,
                        s.intra_refresh_enabled,
                        s.memory_bindings,
                        s.total_vram_bytes as f64 / (1024.0 * 1024.0),
                    ),
                    Err(e) => println!("  VkVideoSessionKHR verify note: {e}"),
                }
                if !probe_only {
                    match benchmark_vulkan_h264_encode(enc.index, &enc.name, *width, *height, *frames) {
                        Ok(r) => println!(
                            "Vulkan Video h264_vulkan ({} · {}x{}, {} frames): {:.1} fps ({} µs/frame avg), {} B encoded in {:.1} ms",
                            r.adapter_name, r.width, r.height, r.frames, r.fps, r.us_per_frame, r.encoded_bytes, r.total_ms
                        ),
                        Err(e) => println!("Vulkan Video h264_vulkan benchmark skipped/unavailable: {e}"),
                    }
                }
            }
            Ok(())
        }
        DeviceCommand::BenchCodec { width, height, quantization, frames } => {
            use dspk_stream::device::jpegxs::{JpegXsCodec, JpegXsProfile};
            let codec = JpegXsCodec::new(JpegXsProfile { width: *width, height: *height, quantization: *quantization });
            let r = codec.benchmark(*frames)?;
            println!(
                "JPEG XS ({}x{} q={}, {frames} frames): raw={} B -> encoded={} B ({:.2}x), encode={} µs, decode={} µs, PSNR={:.2} dB",
                r.width, r.height, r.quantization, r.raw_bytes, r.encoded_bytes, r.compression_ratio, r.encode_us, r.decode_us, r.psnr_db
            );
            Ok(())
        }
        #[cfg(unix)]
        DeviceCommand::ReadShm { device, tap, seconds } => read_shm(device, tap, *seconds),
        DeviceCommand::Timeline { client, filter, max_bins } => with_device(client, async |d| {
            let t0 = Instant::now();
            let summary = d.timeline_summary(filter, *max_bins).await?;
            println!(
                "Timeline summary: {} bins fetched in {:.2} ms",
                summary.bins.len(),
                t0.elapsed().as_secs_f64() * 1000.0
            );
            for b in summary.bins.iter().take(10) {
                println!(
                    "  [{}] bin={} samples={}..{} min={:.2} max={:.2} rms={:.2} dropped={}",
                    b.device, b.bin_idx, b.start_sample, b.end_sample, b.min_val, b.max_val, b.rms, b.dropped
                );
            }
            if summary.bins.len() > 10 {
                println!("  ... ({} more bins)", summary.bins.len() - 10);
            }
            Ok(())
        })
        .await,
        DeviceCommand::Log(c) => with_device(c, async |d| {
            for e in d.log(50, wire::LogLevel::Info).await? {
                let level = wire::LogLevel::try_from(e.level).map(|l| l.as_str_name().trim_start_matches("LOG_LEVEL_").to_ascii_lowercase()).unwrap_or_else(|_| "?".into());
                println!("{level:<6} {:<12} {}", e.source, e.message);
            }
            Ok(())
        })
        .await,
        DeviceCommand::Monitor { client, seconds, interval } => with_device(client, async |d| {
            let started = Instant::now();
            let s = d.status().await?;
            println!("=== Catch-Up Summary ===");
            print_status(&s);
            let step = Duration::from_secs_f64(interval.max(0.2));
            loop {
                if let Some(limit) = seconds
                    && started.elapsed() >= Duration::from_secs_f64(*limit)
                {
                    break;
                }
                tokio::time::sleep(step).await;
                let s = d.status().await?;
                let st = state_name(s.state);
                let (head, lost, rec) = s.run.as_ref().map_or((0, 0, false), |r| (r.head_sample, r.lost_samples, r.recording));
                let (med, max, drop) = s.health.as_ref().map_or((0, 0, 0), |h| {
                    (h.block_latency_median_us, h.block_latency_max_us, h.frames_dropped)
                });
                println!(
                    "[{:>5.1}s] state={st} mode={} head={head} lost={lost} dropped={drop} lat_us={med}/{max}",
                    started.elapsed().as_secs_f64(),
                    if rec { "recording" } else { "preview" },
                );
            }
            Ok(())
        })
        .await,
    }
}

/// Reads `tap` of `device` from its shared-memory ring for `seconds`, printing once a second.
#[cfg(unix)]
fn read_shm(device: &str, tap: &str, seconds: f64) -> anyhow::Result<()> {
    use kitchen_stream::shm::{Reader, path_for};
    let path = path_for(&dspk_stream::device::config::LocalConfig::ring_name(device, tap));
    let mut reader = Reader::open(&path)
        .with_context(|| format!("{} (is the device running with [local] shm = true?)", path.display()))?;
    println!("reading {}", path.display());
    let end = Instant::now() + Duration::from_secs_f64(seconds);
    let mut tick = Instant::now();
    let (mut frames, mut samples, mut bytes, mut lost) = (0u64, 0u64, 0u64, 0u64);
    let mut last_sample = 0u64;
    while Instant::now() < end {
        match reader.try_next() {
            Some(r) => {
                frames += 1;
                samples += u64::from(r.frame.count);
                bytes += r.frame.data.len() as u64;
                lost += r.lost;
                last_sample = r.frame.first_sample + u64::from(r.frame.count);
            }
            None => std::thread::sleep(Duration::from_micros(200)),
        }
        if tick.elapsed() >= Duration::from_secs(1) {
            println!("  {frames} frames, {samples} samples, {bytes} B, {lost} lost; at sample {last_sample}");
            (frames, samples, bytes, lost) = (0, 0, 0, 0);
            tick = Instant::now();
        }
    }
    Ok(())
}

fn parse_channel_spec(spec: Option<&str>) -> anyhow::Result<Vec<u32>> {
    let Some(s) = spec.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    for part in s.split(',') {
        let part = part.trim();
        if let Some((a, b)) = part.split_once("..") {
            let start: u32 = a.trim().parse().with_context(|| format!("invalid channel range {part}"))?;
            let end: u32 = b.trim().parse().with_context(|| format!("invalid channel range {part}"))?;
            out.extend(start..end);
        } else if !part.is_empty() {
            out.push(part.parse().with_context(|| format!("invalid channel index {part}"))?);
        }
    }
    Ok(out)
}
