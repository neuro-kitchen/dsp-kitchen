//! `device.toml`: what a device is, where it listens, its sources, where it records.
//!
//! ```toml
//! name = "bench-generator"
//! data = "/data"                     # recordings, the session logs, the device's authority
//! listen = "127.0.0.1:50060"         # QUIC (UDP); clients pair, then connect with a certificate
//! names = ["localhost"]              # names in the device's certificate
//!
//! [ring]
//! seconds = 30
//! max_mb = 256
//!
//! [recording]
//! chunk_seconds = 1.0
//!
//! [discovery]                        # found without typing an address
//! announce = true                    # on the local network (mDNS: _dspk._udp)
//! local_code = true                  # a pairing code for this computer's apps, in a private file
//! # local_dir = "/run/user/1000/dspk/local"   # default: the user's runtime folder
//!
//! [local]                            # programs on this machine (a recorder, a sorter)
//! shm = true                         # every tap also in shared memory: /dev/shm/dspk-<device>-<tap>
//! slots = 64                         # frames each ring keeps
//!
//! [[sources]]
//! name = "gen"
//! kind = "generator"
//! channels = 32
//! sample_rate_hz = 30000
//! format = "i16"
//! seed = 1
//!
//! [[sources]]                        # the minimal sensor format
//! name = "ppg"
//! kind = "sensor"
//! transport = { tcp = "127.0.0.1:50070" }
//! channels = ["red", "ir"]
//! sample_rate_hz = 400
//! format = "i32"
//! unit = "Dimensionless"
//! ```

use std::net::SocketAddr;
use std::path::{Path, PathBuf};

use dspk::io::live::sensor::SensorTransport;
use dspk::io::live::{GeneratorParams, LiveLayout};
use dspk_ops::base::{ChannelInfo, DspError, DspResult, SampleFormat, SampleRate, SignalUnit};
use serde::{Deserialize, Serialize};

/// Default QUIC port of a device.
pub const DEFAULT_PORT: u16 = 50060;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeviceConfig {
    pub name: String,
    /// Recordings, session logs, the device's id and authority.
    pub data: PathBuf,
    #[serde(default = "default_listen")]
    pub listen: SocketAddr,
    /// Names in the device's certificate (what clients connect to).
    #[serde(default = "default_names")]
    pub names: Vec<String>,
    /// `wgpu`, `cuda`, `cpu`; default: `DSPK_RUNTIME`, else the first compiled in.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime: Option<String>,
    #[serde(default)]
    pub ring: RingConfig,
    #[serde(default)]
    pub recording: RecordingConfig,
    /// Programs on this machine read the taps from shared memory, not the network.
    #[serde(default)]
    pub local: LocalConfig,
    #[serde(default)]
    pub sources: Vec<SourceConfig>,
    /// Zero-transcode video sources (`[[videos]]`), e.g. paced MP4 H.264 streams published on
    /// `TAP_KIND_VIDEO` streams.
    #[serde(default)]
    pub videos: Vec<VideoReplayConfig>,
    /// Pages (browsers) reach the device too: its live protocol over a WebSocket (`/live`), and
    /// the web app's files when `root` is given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub web: Option<WebConfig>,
    /// How apps find the device without its address.
    #[serde(default)]
    pub discovery: DiscoveryConfig,
}

/// How apps find a device: announced on the local network, and a pairing code left for the apps
/// of this computer (`kitchen_network::discovery`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DiscoveryConfig {
    /// Announce the device on the local network (mDNS).
    #[serde(default = "default_true")]
    pub announce: bool,
    /// Leave a pairing code (director) for this computer's apps, renewed before it expires.
    #[serde(default = "default_true")]
    pub local_code: bool,
    /// Where the code goes (shared with a container by mounting it); default: the user's
    /// runtime folder (`kitchen_network::discovery::local_dir`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_dir: Option<PathBuf>,
}

impl Default for DiscoveryConfig {
    fn default() -> Self {
        Self { announce: true, local_code: true, local_dir: None }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WebConfig {
    /// TCP. Plain HTTP on loopback (a browser counts it as secure); any other address gets the
    /// device's certificate (encrypted; a browser warns until its authority is trusted).
    pub listen: SocketAddr,
    /// The web app's built files (`apps/desktop/web/build.sh`), if pages load it from here.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub root: Option<PathBuf>,
}

/// Taps for programs on the same machine (`[local]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LocalConfig {
    /// Every tap also published to a shared-memory ring, `/dev/shm/dspk-<device>-<tap>`
    /// (kitchen-stream's `shm`; Unix).
    #[serde(default)]
    pub shm: bool,
    /// Frames each ring keeps (a reader further behind is told what it lost).
    #[serde(default = "default_shm_slots")]
    pub slots: usize,
}

fn default_shm_slots() -> usize {
    64
}

impl Default for LocalConfig {
    fn default() -> Self {
        Self { shm: false, slots: default_shm_slots() }
    }
}

impl LocalConfig {
    /// The ring's name for `tap` of `device` (file-name safe).
    pub fn ring_name(device: &str, tap: &str) -> String {
        let safe = |s: &str| {
            s.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' { c } else { '_' }).collect::<String>()
        };
        format!("dspk-{}-{}", safe(device), safe(tap))
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RingConfig {
    pub seconds: f64,
    pub max_mb: u64,
}

impl Default for RingConfig {
    fn default() -> Self {
        Self { seconds: 30.0, max_mb: 256 }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecordingConfig {
    /// Length of a Zarr chunk (s): what a crash can lose at most, and the disk's write rhythm.
    #[serde(default = "default_chunk_seconds")]
    pub chunk_seconds: f64,
    /// How chunks are compressed: `zstd` (default) or `none`.
    #[serde(default)]
    pub compression: Compression,
    /// zstd's level (1 – 22; higher is smaller and slower).
    #[serde(default = "default_zstd_level")]
    pub level: i32,
    /// How raw data is recorded: `bin-then-zarr` (default: fast sequential raw.bin during live
    /// recording, converted to compressed raw.zarr on stop) or `zarr-direct`.
    #[serde(default)]
    pub storage: StorageMode,
    /// When `storage = "bin-then-zarr"`, delete `raw.bin` (and its sidecars) after verified Zarr
    /// conversion so device storage never bloats.
    #[serde(default = "default_true")]
    pub delete_bin_after_zarr: bool,
    /// For automated/smoke tests: reuse and overwrite a fixed `latest_<label>` folder instead of
    /// accumulating new timestamped recording folders on every run.
    #[serde(default)]
    pub overwrite_existing: bool,
}

impl Default for RecordingConfig {
    fn default() -> Self {
        Self {
            chunk_seconds: default_chunk_seconds(),
            compression: Compression::default(),
            level: default_zstd_level(),
            storage: StorageMode::default(),
            delete_bin_after_zarr: true,
            overwrite_existing: false,
        }
    }
}

/// How a device records raw streams during a live session.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum StorageMode {
    /// Append flat sequential `raw.bin` during live acquisition; convert to compressed `raw.zarr`
    /// on session stop and optionally remove `raw.bin`.
    #[default]
    BinThenZarr,
    /// Write compressed Zarr chunks inline during live acquisition.
    ZarrDirect,
}

fn default_chunk_seconds() -> f64 {
    1.0
}

/// How a recording's chunks are compressed. (Blosc is left out: its byte shuffle assumes 4-byte
/// samples in dspk-io today.)
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Compression {
    #[default]
    Zstd,
    None,
}

fn default_zstd_level() -> i32 {
    3
}

impl RecordingConfig {
    /// The Zarr compression of this configuration.
    pub fn zarr_compression(&self) -> dspk::io::ZarrCompression {
        match self.compression {
            Compression::Zstd => dspk::io::ZarrCompression::Zstd { level: self.level },
            Compression::None => dspk::io::ZarrCompression::None,
        }
    }
}

/// One paced video replay source (`[[videos]]` in `device.toml`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VideoReplayConfig {
    pub name: String,
    pub path: PathBuf,
    #[serde(default = "default_true")]
    pub looped: bool,
}

/// One source.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SourceConfig {
    /// Noise, spikes and a sine, paced at the sample rate.
    Generator {
        name: String,
        #[serde(flatten)]
        params: GeneratorParams,
    },
    /// Packets of the minimal sensor format.
    Sensor {
        name: String,
        transport: SensorTransport,
        /// Packets over the network are not authenticated: refused off loopback unless set.
        #[serde(default)]
        allow_remote: bool,
        /// Channel names (their number is the packets' channel count).
        channels: Vec<String>,
        sample_rate_hz: f64,
        format: SampleFormat,
        /// Unit per stored step, and the unit.
        #[serde(default = "one")]
        gain: f32,
        #[serde(default)]
        unit: SignalUnit,
    },
    /// A recording replayed at its rate.
    Replay {
        name: String,
        path: PathBuf,
        #[serde(default = "default_true")]
        looped: bool,
        #[serde(default = "default_block_ms")]
        block_ms: f64,
    },
}

fn default_listen() -> SocketAddr {
    SocketAddr::from(([127, 0, 0, 1], DEFAULT_PORT))
}
fn default_names() -> Vec<String> {
    vec!["localhost".into()]
}
fn one() -> f32 {
    1.0
}
fn default_true() -> bool {
    true
}
fn default_block_ms() -> f64 {
    1.0
}

impl SourceConfig {
    pub fn name(&self) -> &str {
        match self {
            SourceConfig::Generator { name, .. }
            | SourceConfig::Sensor { name, .. }
            | SourceConfig::Replay { name, .. } => name,
        }
    }

    pub fn kind(&self) -> &'static str {
        match self {
            SourceConfig::Generator { .. } => "generator",
            SourceConfig::Sensor { .. } => "sensor",
            SourceConfig::Replay { .. } => "replay",
        }
    }

    /// The layout a sensor's packets must have (others learn theirs when opened).
    pub fn sensor_layout(&self) -> Option<DspResult<LiveLayout>> {
        let SourceConfig::Sensor { name, channels, sample_rate_hz, format, gain, unit, .. } = self else { return None };
        Some((|| {
            if dspk::io::live::sensor::sample_type_code(*format).is_none() {
                return Err(DspError::InvalidConfig(format!(
                    "sensor {name}: format {} (int16, int32 or float32)",
                    format.name()
                )));
            }
            let channels = channels
                .iter()
                .map(|n| ChannelInfo { name: n.clone(), gain: *gain, offset: 0.0, unit: unit.clone() })
                .collect();
            Ok(LiveLayout {
                name: name.clone(),
                channels,
                sample_rate: SampleRate::new(*sample_rate_hz)?,
                format: *format,
            })
        })())
    }
}

impl DeviceConfig {
    pub fn from_file(path: &Path) -> DspResult<Self> {
        let text = std::fs::read_to_string(path).map_err(|e| DspError::Io(format!("{}: {e}", path.display())))?;
        let mut config: Self =
            toml::from_str(&text).map_err(|e| DspError::InvalidConfig(format!("{}: {e}", path.display())))?;
        if config.data.is_relative()
            && let Some(dir) = path.parent()
        {
            config.data = dir.join(&config.data);
        }
        config.check()?;
        Ok(config)
    }

    /// A device with one generator: `dspk-device --generator` and tests.
    pub fn generator(data: PathBuf, listen: SocketAddr, params: GeneratorParams) -> Self {
        Self {
            name: "generator".into(),
            data,
            listen,
            names: default_names(),
            runtime: None,
            ring: RingConfig::default(),
            recording: RecordingConfig::default(),
            local: LocalConfig::default(),
            sources: vec![SourceConfig::Generator { name: "gen".into(), params }],
            videos: Vec::new(),
            web: None,
            discovery: DiscoveryConfig::default(),
        }
    }

    pub fn check(&self) -> DspResult<()> {
        if self.sources.is_empty() && self.videos.is_empty() {
            return Err(DspError::InvalidConfig("a device needs at least one signal or video source".into()));
        }
        let mut names: Vec<&str> =
            self.sources.iter().map(SourceConfig::name).chain(self.videos.iter().map(|v| v.name.as_str())).collect();
        names.sort_unstable();
        if let Some(w) = names.windows(2).find(|w| w[0] == w[1]) {
            return Err(DspError::InvalidConfig(format!(
                "two sources are named {}: each source and its raw tap need a name of their own",
                w[0]
            )));
        }
        if !(self.ring.seconds > 0.0) || !(self.recording.chunk_seconds > 0.0) {
            return Err(DspError::InvalidConfig("ring.seconds and recording.chunk_seconds must be positive".into()));
        }
        Ok(())
    }

    /// Where recordings go.
    pub fn recordings_dir(&self) -> PathBuf {
        self.data.join("recordings")
    }

    /// The device's authority (who may connect).
    pub fn authority_dir(&self) -> PathBuf {
        self.data.join("authority")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_the_documented_example() {
        let text = r#"
            name = "bench"
            data = "/tmp/x"
            [[sources]]
            name = "ppg"
            kind = "sensor"
            transport = { tcp = "127.0.0.1:50070" }
            channels = ["red", "ir"]
            sample_rate_hz = 400
            format = "i32"
        "#;
        let c: DeviceConfig = toml::from_str(text).unwrap();
        c.check().unwrap();
        let layout = c.sources[0].sensor_layout().unwrap().unwrap();
        assert_eq!(layout.channel_count(), 2);
        assert_eq!(c.listen.port(), DEFAULT_PORT);

        let g: DeviceConfig = toml::from_str("name = \"g\"\ndata = \"d\"\n[[sources]]\nname = \"gen\"\nkind = \"generator\"\nchannels = 8\nsample_rate_hz = 1000\n").unwrap();
        let SourceConfig::Generator { params, .. } = &g.sources[0] else { panic!() };
        assert_eq!((params.channels, params.sample_rate_hz), (8, 1000.0));
    }
}
