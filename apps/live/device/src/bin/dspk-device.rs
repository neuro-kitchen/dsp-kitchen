//! `dspk-device`: runs a device from its `device.toml`, or a generator for a quick test.
//!
//! ```bash
//! dspk-device --config device.toml --pair
//! dspk-device --generator --channels 32 --rate 30000 --data ./device-data --pair
//! dspk-device --generator --self-test 10 --overwrite --data ./device-data
//! ```

use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use clap::Parser;
use dspk::io::ZarrOptions;
use dspk::io::live::{GeneratorParams, LiveEvent, RAW_BIN, RAW_ZARR, RawBinWriter, SessionLog, finalize_bin_to_zarr};
use dspk_ops::base::{RecordingSource, SampleFormat};
use dspk_stream::device::recordings::new_or_overwrite_folder;
use dspk_stream::device::sources::open_source;
use dspk_stream::device::{DEFAULT_PORT, DeviceConfig, LiveDevice, serve};
use serde_json::json;

#[derive(Parser)]
#[command(name = "dspk-device", version, about = "A dspk device: live source, causal chain, taps, recording")]
struct Args {
    /// The device's configuration.
    #[arg(long, conflicts_with = "generator")]
    config: Option<PathBuf>,
    /// No configuration: one generator (noise, spikes and a sine).
    #[arg(long)]
    generator: bool,
    #[arg(long, default_value_t = 32)]
    channels: usize,
    /// Sample rate (Hz).
    #[arg(long, default_value_t = 30_000.0)]
    rate: f64,
    /// Raw storage sample format for `--generator` (i16, i32, f16, f32, f64).
    #[arg(long, default_value = "i16")]
    format: String,
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// With --generator: where recordings and the device's authority go.
    #[arg(long, default_value = "dspk-device-data")]
    data: PathBuf,
    /// With --generator: the address to listen on (UDP).
    #[arg(long)]
    listen: Option<SocketAddr>,
    /// Print a pairing code for a director (valid for a few minutes).
    #[arg(long)]
    pair: bool,
    /// Overwrite `latest_<label>` recording folder instead of accumulating folders (for smoke tests).
    #[arg(long)]
    overwrite: bool,
    /// Run a standalone timed collection (seconds) into `raw.bin`, finalize to compressed
    /// `raw.zarr`, delete `raw.bin`, verify round-trip integrity, and exit.
    #[arg(long)]
    self_test: Option<f64>,
}

fn parse_format(s: &str) -> anyhow::Result<SampleFormat> {
    match s.to_ascii_lowercase().as_str() {
        "i16" | "int16" => Ok(SampleFormat::I16),
        "i32" | "int32" => Ok(SampleFormat::I32),
        "f16" | "float16" => Ok(SampleFormat::F16),
        "f32" | "float32" => Ok(SampleFormat::F32),
        "f64" | "float64" => Ok(SampleFormat::F64),
        other => anyhow::bail!("unsupported --format {other:?} (expected i16, i32, f16, f32, f64)"),
    }
}

fn run_self_test(config: &DeviceConfig, seconds: f64) -> anyhow::Result<()> {
    anyhow::ensure!(seconds > 0.0, "--self-test duration must be positive");
    let slot = config.sources.first().ok_or_else(|| anyhow::anyhow!("no source configured"))?;
    let mut source = open_source(slot)?;
    let layout = source.layout().clone();
    let target_samples = (seconds * layout.sample_rate.rate_hz()).round() as u64;

    let folder = new_or_overwrite_folder(&config.recordings_dir(), "selftest", config.recording.overwrite_existing)?;
    let bin_path = folder.join(RAW_BIN);
    let zarr_path = folder.join(RAW_ZARR);
    let mut log = SessionLog::create(&folder)?;
    log.log(
        "start",
        json!({
            "mode": "self_test",
            "source": layout.name,
            "channels": layout.channel_count(),
            "sample_rate_hz": layout.sample_rate.rate_hz(),
            "format": layout.format,
            "target_samples": target_samples,
        }),
    )?;

    let mut writer = RawBinWriter::create(&bin_path, &layout, config.recording.overwrite_existing)?;
    let started = Instant::now();
    let mut blocks = 0u64;
    let mut lost = 0u64;

    while writer.stored_samples() < target_samples {
        match source.next(Duration::from_millis(200))? {
            LiveEvent::Block(block) => {
                lost += block.lost_before;
                writer.push(&block)?;
                blocks += 1;
            }
            LiveEvent::Idle => {}
            LiveEvent::Ended => break,
        }
    }
    let collect_elapsed = started.elapsed();
    let stored_samples = writer.finish()?;

    let chunk_samples = ((config.recording.chunk_seconds * layout.sample_rate.rate_hz()).round() as usize).max(1);
    let zarr_opts =
        ZarrOptions { chunk_samples, compression: config.recording.zarr_compression(), ..Default::default() };
    let finalize_started = Instant::now();
    let report = finalize_bin_to_zarr(
        &bin_path,
        &zarr_path,
        &layout,
        &zarr_opts,
        config.recording.delete_bin_after_zarr,
        config.recording.overwrite_existing,
    )?;
    let finalize_elapsed = finalize_started.elapsed();

    // Verify finalized Zarr opens cleanly and matches sample count
    let rec = dspk::io::ZarrRecording::open(&zarr_path)?;
    anyhow::ensure!(
        rec.info().samples == stored_samples,
        "zarr sample count mismatch: {} != {stored_samples}",
        rec.info().samples
    );
    if config.recording.delete_bin_after_zarr {
        anyhow::ensure!(!bin_path.exists(), "raw.bin was not deleted after finalization");
    }

    log.log(
        "finalized",
        json!({
            "samples": report.samples,
            "raw_bin_bytes": report.raw_bin_bytes,
            "zarr_bytes": report.zarr_bytes,
            "compression_ratio": report.compression_ratio,
            "bin_deleted": report.bin_deleted,
        }),
    )?;
    log.log("stop", json!({"reason": "self_test complete", "samples_stored": stored_samples, "lost_samples": lost}))?;

    println!("dspk-device self-test PASSED");
    println!(
        "  source: {} ({} ch × {:.0} Hz, {})",
        layout.name,
        layout.channel_count(),
        layout.sample_rate.rate_hz(),
        layout.format.name()
    );
    println!(
        "  collected: {stored_samples} samples/ch in {blocks} blocks ({:.2}s), lost={lost}",
        collect_elapsed.as_secs_f64()
    );
    println!(
        "  finalized: {:.2} MB raw.bin -> {:.2} MB raw.zarr ({:.2}x lossless) in {:.2}s, raw.bin deleted={}",
        report.raw_bin_bytes as f64 / (1024.0 * 1024.0),
        report.zarr_bytes as f64 / (1024.0 * 1024.0),
        report.compression_ratio,
        finalize_elapsed.as_secs_f64(),
        report.bin_deleted
    );
    println!("  folder: {}", folder.display());
    Ok(())
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // pliron (the GPU compiler's IR) logs every pass at INFO: only its warnings here
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info,pliron=warn".into()),
        )
        .init();
    let args = Args::parse();
    let mut config = match (&args.config, args.generator) {
        (Some(path), _) => DeviceConfig::from_file(path)?,
        (None, true) => {
            let params = GeneratorParams {
                channels: args.channels,
                sample_rate_hz: args.rate,
                format: parse_format(&args.format)?,
                seed: args.seed,
                ..Default::default()
            };
            DeviceConfig::generator(
                args.data.clone(),
                args.listen.unwrap_or(SocketAddr::from(([127, 0, 0, 1], DEFAULT_PORT))),
                params,
            )
        }
        (None, false) => anyhow::bail!("give --config device.toml, or --generator"),
    };
    if args.overwrite {
        config.recording.overwrite_existing = true;
    }
    if let Some(seconds) = args.self_test {
        return tokio::task::spawn_blocking(move || run_self_test(&config, seconds)).await?;
    }
    let device = tokio::task::spawn_blocking(move || LiveDevice::open(config)).await??;
    serve(device, args.pair, |l| {
        println!("dspk-device listening on {} (QUIC)", l.addr);
        println!("authority fingerprint: {}", l.authority_fingerprint);
        if let Some(web) = l.web_addr {
            println!("pages: http://{web}/live (the live protocol over a WebSocket)");
        }
        if let Some(code) = &l.pairing_code {
            println!("pairing code (director): {code}");
        }
    })
    .await
}
