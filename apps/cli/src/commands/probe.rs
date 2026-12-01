//! `probe`: a probe layout (a preset, or a probe .json file with its wiring), and its channel map
//! written for `remap` nodes and `--channel-map`.

use clap::{Args, ValueEnum};
use dspk_synapse::io::probe::Rewire as _;
use dspk_synapse::io::probe::{self, SensorLayout};

/// Default electrode pitch of the HD-EMG grid presets (µm).
pub const DEFAULT_HDEMG_PITCH_UM: f32 = 8_000.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Preset {
    Neuropixels1,
    Neuropixels2,
    Tetrode,
    Utah,
    Hdemg4x8,
    Hdemg8x8,
}

#[derive(Args, Debug)]
#[command(group = clap::ArgGroup::new("which").required(true).args(["preset", "file"]))]
pub struct ProbeArgs {
    /// Layout preset
    #[arg(value_enum)]
    preset: Option<Preset>,
    /// A probe file instead (.json: probeinterface or Kilosort 4)
    #[arg(long)]
    file: Option<std::path::PathBuf>,
    /// Write the channel map (.toml / .json): a file's wiring (contact order), or a preset's
    /// channels sorted by shank and depth; never overwritten
    #[arg(long)]
    write_map: Option<std::path::PathBuf>,
    /// Electrode pitch of HD-EMG grids (µm)
    #[arg(long, default_value_t = DEFAULT_HDEMG_PITCH_UM)]
    pitch_um: f32,
}

impl Preset {
    /// The preset's layout; `pitch_um` sets the HD-EMG grids' electrode pitch.
    pub fn layout(self, pitch_um: f32) -> SensorLayout {
        match self {
            Preset::Neuropixels1 => probe::neuropixels_1_0(),
            Preset::Neuropixels2 => probe::neuropixels_2_0(),
            Preset::Tetrode => probe::tetrode(),
            Preset::Utah => probe::utah_array(),
            Preset::Hdemg4x8 => probe::hdemg_4x8(pitch_um),
            Preset::Hdemg8x8 => probe::hdemg_8x8(pitch_um),
        }
    }
}

pub fn run(args: &ProbeArgs) -> anyhow::Result<()> {
    let (layout, map) = match (&args.file, args.preset) {
        (Some(file), _) => {
            let w = probe::read_probe_wiring(file)?;
            (w.layout, w.map)
        }
        (None, Some(preset)) => {
            let layout = preset.layout(args.pitch_um);
            let map = layout.depth_order();
            (layout, map)
        }
        (None, None) => unreachable!("clap requires a preset or --file"),
    };
    if let Some(out) = &args.write_map {
        if out.exists() {
            anyhow::bail!("{} exists: choose another path (it is never overwritten)", out.display());
        }
        let text = match out.extension().and_then(|e| e.to_str()) {
            Some("toml") => dspk::io::channel_map_toml(&map),
            Some("json") => {
                serde_json::to_string_pretty(&dspk_ops::base::ChannelMapFile { remap: map.clone() })? + "\n"
            }
            _ => anyhow::bail!("{}: a channel map is a .toml or .json file", out.display()),
        };
        std::fs::write(out, text)?;
        println!("Channel map: {} ({} channels)", out.display(), map.pairs.len());
    }
    let sites = layout.sites();
    let span = |coord: fn(&probe::SensorSite) -> f32| {
        let (lo, hi) =
            sites.iter().map(coord).fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), v| (a.min(v), b.max(v)));
        if lo <= hi { hi - lo } else { 0.0 }
    };
    let shanks = sites.iter().map(|s| s.shank_id).max().map_or(0, |m| m + 1);
    println!("{}", layout.name);
    println!("Sites:    {} ({} active), {shanks} shank(s)", layout.total_channels(), layout.active_channels());
    println!("Extent:   {:.0} µm × {:.0} µm", span(|s| s.position.x_um), span(|s| s.position.y_um));
    for site in sites.iter().take(1).chain(sites.last()) {
        let p = &site.position;
        println!(
            "  channel {:>4}: ({:.1}, {:.1}, {:.1}) µm, shank {}",
            site.channel_id, p.x_um, p.y_um, p.z_um, site.shank_id
        );
    }
    Ok(())
}
