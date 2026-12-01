//! SpikeGLX recordings: `*.imecN.ap.bin` / `*.lf.bin` / `*.nidq.bin` with a `key=value` `.meta`.
//!
//! Samples are int16, interleaved. Conversion to µV follows the SpikeGLX metadata guide:
//! `µV = i * AiRangeMax / MaxInt / gain * 1e6`, with the probe's gains as neuro-io reads them
//! ([`neuro_io::spikeglx::probe::Gains`]: `imroTbl`, `imChan0apGain`, the NP2.0 fixed gains) or
//! `niMNGain` / `niMAGain` (nidq). Probe geometry ([`probe_layout`]) is neuro-io's
//! ([`neuro_io::spikeglx::probe::sites`]): `snsGeomMap` when present, otherwise `snsShankMap` in
//! SpikeGLX's layout of the probe type. Compressed IBL files
//! (`.cbin` + `.ch`) are read through [`MtscompRecording`].

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::io::mtscomp::MtscompRecording;
use crate::probe::{Position3D, ProbeSource, SensorLayout, SensorSite};
use dspk::io::core::Format;
use dspk::io::core::sources::{SourceEntry, SourceKind};
use dspk::io::generic::raw::{RawParams, RawRecording};
use dspk_ops::base::{
    ChannelInfo, DspError, DspResult, MICROVOLTS_PER_VOLT, MemoryOrder, RationalTime, RecordingInfo, RecordingSource,
    SampleFormat, SampleRate, SignalUnit,
};
use neuro_io::spikeglx::meta::Meta;
use neuro_io::spikeglx::probe::{Gains, sites};

/// Parsed `.meta` file (`~` prefixes of table keys are dropped).
#[derive(Debug, Clone, Default)]
pub struct SpikeGlxMeta(pub BTreeMap<String, String>);

impl SpikeGlxMeta {
    pub fn path_for(data: &Path) -> PathBuf {
        data.with_extension("meta")
    }

    pub fn read(path: &Path) -> DspResult<Self> {
        let text = std::fs::read_to_string(path).map_err(|e| DspError::Io(format!("{}: {e}", path.display())))?;
        Ok(Self::parse(&text))
    }

    pub fn parse(text: &str) -> Self {
        let map = text
            .lines()
            .filter_map(|l| l.split_once('='))
            .map(|(k, v)| (k.trim().trim_start_matches('~').to_string(), v.trim().to_string()))
            .collect();
        Self(map)
    }

    /// True when `data`'s `.meta` sidecar is a SpikeGLX file.
    pub fn is_spikeglx(data: &Path) -> bool {
        std::fs::read_to_string(Self::path_for(data)).is_ok_and(|t| t.lines().any(|l| l.starts_with("nSavedChans=")))
    }

    pub fn get(&self, key: &str) -> Option<&str> {
        self.0.get(key).map(String::as_str)
    }

    fn f64(&self, key: &str) -> Option<f64> {
        self.get(key)?.parse().ok()
    }

    fn require_f64(&self, key: &str) -> DspResult<f64> {
        self.f64(key).ok_or_else(|| DspError::InvalidConfig(format!("SpikeGLX meta is missing {key}")))
    }

    fn counts(&self, key: &str) -> Option<Vec<usize>> {
        self.get(key)?.split(',').map(|v| v.trim().parse().ok()).collect()
    }

    fn is_nidq(&self) -> bool {
        self.get("typeThis") == Some("nidq")
    }

    /// Acquired channel id of each saved channel, in file order.
    fn saved_channels(&self, n_saved: usize) -> Vec<usize> {
        match self.get("snsSaveChanSubset") {
            None | Some("all") => (0..n_saved).collect(),
            Some(list) => list
                .split(',')
                .flat_map(|part| match part.split_once(':') {
                    Some((a, b)) => a.trim().parse().unwrap_or(0)..b.trim().parse::<usize>().unwrap_or(0) + 1,
                    None => {
                        let v = part.trim().parse().unwrap_or(0);
                        v..v + 1
                    }
                })
                .collect(),
        }
    }

    /// `(AP, LF)` acquired channel counts of an imec stream (the rest are sync channels).
    fn ap_lf_counts(&self, n_saved: usize) -> (usize, usize) {
        let c =
            self.counts("acqApLfSy").or_else(|| self.counts("snsApLfSy")).unwrap_or_else(|| vec![n_saved - 1, 0, 1]);
        (c[0], c[1])
    }
}

impl SpikeGlxMeta {
    /// The same metadata as neuro-io reads it: its probe gains and site geometry are the ones
    /// used here (SpikeGLX's own conventions: `readSGLX.py`, `SGLXMetaToCoords`).
    fn neuro(&self) -> Meta {
        Meta::parse(&self.0.iter().map(|(k, v)| format!("{k}={v}\n")).collect::<String>())
    }
}

/// Sets a channel's scaling: `volts_per_bit` for neural and analog channels (reported in µV),
/// none for sync and digital words (raw counts).
fn set_gain(ch: &mut ChannelInfo, volts_per_bit: Option<f64>) {
    (ch.gain, ch.unit) = match volts_per_bit {
        Some(v) => ((v * MICROVOLTS_PER_VOLT) as f32, SignalUnit::Microvolt),
        None => (1.0, SignalUnit::Dimensionless),
    };
}

/// Applies SpikeGLX names, µV gains and metadata to `info` (samples unchanged).
pub fn apply_meta(meta: &SpikeGlxMeta, mut info: RecordingInfo, lf_stream: bool) -> DspResult<RecordingInfo> {
    let n_saved = info.channels.len();
    let saved = meta.saved_channels(n_saved);
    if saved.len() != n_saved {
        return Err(DspError::InvalidConfig(format!(
            "snsSaveChanSubset lists {} channels, file has {n_saved}",
            saved.len()
        )));
    }

    let mut sync = Vec::new();
    if meta.is_nidq() {
        // Acquired order: MN, MA, XA analog, then digital words
        let c =
            meta.counts("acqMnMaXaDw").or_else(|| meta.counts("snsMnMaXaDw")).unwrap_or_else(|| vec![0, 0, n_saved, 0]);
        let (mn, ma, xa) = (c[0], c[1], c[2]);
        let range = meta.require_f64("niAiRangeMax")?;
        let max_int = meta.f64("niMaxInt").unwrap_or(32768.0);
        let (g_mn, g_ma) = (meta.f64("niMNGain").unwrap_or(1.0), meta.f64("niMAGain").unwrap_or(1.0));
        for (ch, &id) in info.channels.iter_mut().zip(&saved) {
            let (name, gain) = if id < mn {
                (format!("MN{id}"), Some(g_mn))
            } else if id < mn + ma {
                (format!("MA{}", id - mn), Some(g_ma))
            } else if id < mn + ma + xa {
                (format!("XA{}", id - mn - ma), Some(1.0))
            } else {
                (format!("DW{}", id - mn - ma - xa), None)
            };
            ch.name = name;
            set_gain(ch, gain.map(|g| range / max_int / g));
        }
    } else {
        let (n_ap, n_lf) = meta.ap_lf_counts(n_saved);
        let range = meta.require_f64("imAiRangeMax")?;
        let max_int = meta.f64("imMaxInt").unwrap_or(512.0);
        let gains = Gains::from_meta(&meta.neuro());
        for (i, (ch, &id)) in info.channels.iter_mut().zip(&saved).enumerate() {
            let (name, gain) = if id < n_ap {
                (format!("AP{id}"), gains.get(id, false))
            } else if id < n_ap + n_lf {
                (format!("LF{}", id - n_ap), gains.get((id - n_ap) % n_ap.max(1), true))
            } else {
                sync.push(i);
                (format!("SY{}", id - n_ap - n_lf), None)
            };
            // An LF-only file's LF channels carry the LF gain even when numbered like AP
            let gain = if lf_stream && id < n_ap { gains.get(id, true) } else { gain };
            ch.name = name;
            set_gain(ch, gain.map(|g| range / max_int / g));
        }
    }

    for key in [
        "typeThis",
        "imDatPrb_type",
        "imDatPrb_pn",
        "imDatPrb_sn",
        "imProbeOpt",
        "appVersion",
        "fileCreateTime",
        "firstSample",
    ] {
        if let Some(v) = meta.get(key) {
            info.metadata.insert(key.to_string(), v.to_string());
        }
    }
    if !sync.is_empty() {
        info.metadata.insert("sync_channels".into(), sync.iter().map(usize::to_string).collect::<Vec<_>>().join(","));
    }
    info.metadata.insert("format".into(), "SpikeGLX".into());
    Ok(info)
}

/// Probe geometry of an imec stream: one site per saved neural (AP / LF) channel, numbered by its
/// file channel. `None` for nidq streams or when the meta has no geometry map.
pub fn probe_layout(meta: &SpikeGlxMeta) -> Option<SensorLayout> {
    if meta.is_nidq() {
        return None;
    }
    let n_saved = meta.f64("nSavedChans")? as usize;
    let (n_ap, n_lf) = meta.ap_lf_counts(n_saved);
    let geom = sites(&meta.neuro())?;
    let contacts = meta
        .saved_channels(n_saved)
        .iter()
        .enumerate()
        .filter(|&(_, &id)| id < n_ap + n_lf)
        .zip(&geom)
        .map(|((file_ch, _), site)| SensorSite::new(file_ch, Position3D::new(site.x, site.z, 0.0), site.shank))
        .collect();
    let probe = meta.get("imDatPrb_pn").unwrap_or(if meta.get("imProbeOpt").is_some() { "3A" } else { "Neuropixels" });
    Some(SensorLayout::new(probe, contacts))
}

/// Opens a SpikeGLX `.bin` (memory-mapped) or IBL `.cbin` (mtscomp) with its `.meta`.
pub fn open(path: &Path) -> DspResult<Box<dyn RecordingSource>> {
    let meta = SpikeGlxMeta::read(&SpikeGlxMeta::path_for(path))?;
    let n_saved = meta.require_f64("nSavedChans")? as usize;
    let rate = meta
        .f64("imSampRate")
        .or_else(|| meta.f64("niSampRate"))
        .ok_or_else(|| DspError::InvalidConfig("SpikeGLX meta has no sample rate".into()))?;
    let lf = path.to_string_lossy().contains(".lf.");

    if path.extension().is_some_and(|e| e == "cbin") {
        let rec = MtscompRecording::open(path)?;
        if rec.info().channel_count() != n_saved {
            return Err(DspError::InvalidConfig(format!(
                "{} has {} channels, meta says {n_saved}",
                path.display(),
                rec.info().channel_count()
            )));
        }
        let info = apply_meta(&meta, rec.info().clone(), lf)?;
        return Ok(Box::new(rec.with_info(info)?));
    }

    let mut params = RawParams::new(n_saved, rate, SampleFormat::I16, MemoryOrder::TimeMajor);
    // Trust the file size over fileSizeBytes: a recording can be read while still being written
    params.samples = None;
    let rec = RawRecording::open_with(path, &params)?;
    let info = apply_meta(&meta, rec.info().clone(), lf)?;
    Ok(Box::new(rec.with_info(info)))
}

pub struct SpikeGlx;

impl Format for SpikeGlx {
    fn name(&self) -> &'static str {
        "spikeglx"
    }

    fn detect(&self, path: &Path) -> bool {
        path.is_file() && SpikeGlxMeta::is_spikeglx(path)
    }

    fn sources(&self, path: &Path) -> DspResult<Vec<SourceEntry>> {
        Ok(streams(path).iter().filter_map(|p| entry(p)).collect())
    }

    fn open(&self, path: &Path, id: &str) -> DspResult<Box<dyn RecordingSource>> {
        super::open(&stream(path, id)?)
    }

    /// The stream `path` names.
    fn open_default(&self, path: &Path) -> DspResult<Box<dyn RecordingSource>> {
        super::open(path)
    }
}

impl ProbeSource for SpikeGlx {
    fn probe(&self, path: &Path, id: &str) -> DspResult<Option<SensorLayout>> {
        let meta = SpikeGlxMeta::read(&SpikeGlxMeta::path_for(&stream(path, id)?))?;
        Ok(probe_layout(&meta))
    }
}

/// Stream `id` (a file name from [`streams`]) of the run `path` belongs to.
fn stream(path: &Path, id: &str) -> DspResult<PathBuf> {
    streams(path)
        .into_iter()
        .find(|p| p.file_name().is_some_and(|n| n.to_string_lossy() == id))
        .ok_or_else(|| DspError::InvalidConfig(format!("no SpikeGLX stream {id} next to {}", path.display())))
}

/// SpikeGLX streams of the same run in the same folder: `<run>.imecN.ap.bin`, `.lf.bin`,
/// `<run>.nidq.bin` (and `.cbin`), sorted by name.
fn streams(path: &Path) -> Vec<PathBuf> {
    let name = path.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    let run = name.split(".imec").next().unwrap_or(&name).split(".nidq").next().unwrap_or(&name).to_string();
    let Some(dir) = path.parent() else { return vec![path.to_path_buf()] };
    let mut out: Vec<PathBuf> = std::fs::read_dir(if dir.as_os_str().is_empty() { Path::new(".") } else { dir })
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            let n = p.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned());
            n.starts_with(&run) && (n.ends_with(".bin") || n.ends_with(".cbin")) && SpikeGlxMeta::is_spikeglx(p)
        })
        .collect();
    out.sort();
    if out.is_empty() {
        out.push(path.to_path_buf());
    }
    out
}

fn entry(path: &Path) -> Option<SourceEntry> {
    let meta = SpikeGlxMeta::read(&SpikeGlxMeta::path_for(path)).ok()?;
    let channels: usize = meta.get("nSavedChans")?.parse().ok()?;
    let rate: f64 = meta.get("imSampRate").or_else(|| meta.get("niSampRate"))?.parse().ok()?;
    let file = path.file_name()?.to_string_lossy().into_owned();
    // Payload size: the file itself for .bin (may still be growing), the meta for .cbin
    let bytes = if file.ends_with(".cbin") {
        meta.get("fileSizeBytes")?.parse().ok()?
    } else {
        std::fs::metadata(path).ok()?.len()
    };
    let nidq = meta.get("typeThis") == Some("nidq");
    Some(SourceEntry {
        name: stream_name(&file),
        kind: if nidq { SourceKind::Other } else { SourceKind::Electrical },
        channels,
        samples: bytes / (2 * channels.max(1) as u64),
        sample_rate: SampleRate::new(rate).ok()?,
        start_time: RationalTime::ZERO,
        format: SampleFormat::I16,
        unit: SignalUnit::Microvolt,
        id: file,
    })
}

/// `run_g0_t0.imec0.ap.bin` → `imec0.ap`; `run_g0_t0.nidq.bin` → `nidq`.
fn stream_name(file: &str) -> String {
    let stem = file.trim_end_matches(".cbin").trim_end_matches(".bin");
    let at = stem.find(".imec").or_else(|| stem.find(".nidq")).or_else(|| stem.find(".obx"));
    at.map_or_else(|| stem.to_string(), |i| stem[i + 1..].to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use dspk_ops::base::SampleRate;

    const META_3A: &str = "nSavedChans=5\nimSampRate=30000\nimAiRangeMax=0.6\ntypeThis=imec\nimProbeOpt=3\n\
acqApLfSy=4,4,1\nsnsApLfSy=4,0,1\nsnsSaveChanSubset=0:3,8\n\
~imroTbl=(641251510,3,4)(0 0 0 500 250)(1 0 0 500 250)(2 0 0 1000 250)(3 0 0 500 250)\n\
~snsShankMap=(1,2,480)(0:0:0:1)(0:1:0:1)(0:0:1:1)(0:1:1:1)\n";

    fn info(n: usize) -> RecordingInfo {
        RecordingInfo::new("t", n, 10, SampleRate::new(30000.0).unwrap(), SampleFormat::I16, MemoryOrder::TimeMajor)
    }

    #[test]
    fn test_imec_3a_gains_names_geometry() {
        let meta = SpikeGlxMeta::parse(META_3A);
        let i = apply_meta(&meta, info(5), false).unwrap();
        let names: Vec<&str> = i.channels.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, ["AP0", "AP1", "AP2", "AP3", "SY0"]);
        // 0.6 V / 512 / 500 = 2.34375 µV per bit; channel 2 has gain 1000
        assert!((i.channels[0].gain - 2.34375).abs() < 1e-5);
        assert!((i.channels[2].gain - 1.171875).abs() < 1e-5);
        assert_eq!(i.channels[4].gain, 1.0);
        assert_eq!(i.metadata["sync_channels"], "4");

        let layout = probe_layout(&meta).unwrap();
        assert_eq!(layout.total_channels(), 4);
        let p: Vec<(f32, f32)> = layout.sites().iter().map(|s| (s.position.x_um, s.position.y_um)).collect();
        // SpikeGLX's NP1.0 layout (SGLXMetaToCoords): 27 / 59 µm on even rows, 11 / 43 µm on odd rows
        assert_eq!(p, [(27.0, 0.0), (59.0, 0.0), (11.0, 20.0), (43.0, 20.0)]);
    }

    #[test]
    fn test_np2_fixed_gain_and_geom_map() {
        let meta = SpikeGlxMeta::parse(
            "nSavedChans=3\nimSampRate=30000\nimAiRangeMax=0.5\nimMaxInt=8192\ntypeThis=imec\nimDatPrb_type=24\n\
snsApLfSy=2,0,1\n~imroTbl=(24,2)(0 0 0 0 0)(1 0 0 0 1)\n~snsGeomMap=(NP2014,4,250,70)(0:27:0:1)(1:59:15:1)\n",
        );
        let i = apply_meta(&meta, info(3), false).unwrap();
        // 0.5 V / 8192 / 80 = 0.762939 µV per bit
        assert!((i.channels[1].gain - 0.762_939).abs() < 1e-5);
        let p: Vec<(f32, f32, usize)> = probe_layout(&meta)
            .unwrap()
            .sites()
            .iter()
            .map(|s| (s.position.x_um, s.position.y_um, s.shank_id))
            .collect();
        assert_eq!(p, [(27.0, 0.0, 0), (309.0, 15.0, 1)]);
    }

    #[test]
    fn test_open_bin_with_meta() {
        let dir = std::env::temp_dir().join(format!("dspk_io_sglx_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let bin = dir.join("rec_g0_t0.imec0.ap.bin");
        // 2 samples x 5 channels interleaved
        let bytes: Vec<u8> = (0..10i16).flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(&bin, bytes).unwrap();
        std::fs::write(SpikeGlxMeta::path_for(&bin), META_3A).unwrap();

        assert!(SpikeGlxMeta::is_spikeglx(&bin));
        let rec = crate::io::open(&bin).unwrap();
        assert_eq!(rec.info().samples, 2);
        let mut out = [0.0; 2];
        rec.read(&[4], 0..2, &mut out).unwrap();
        assert_eq!(out, [4.0, 9.0]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    use dspk::io::core::default_source;

    #[test]
    fn test_spikeglx_run_streams() {
        let dir = std::env::temp_dir().join(format!("dspk_io_sglx_run_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let meta = |ch: usize, rate: &str, ty: &str| {
            format!(
                "nSavedChans={ch}\n{rate}\ntypeThis={ty}\nimAiRangeMax=0.6\nniAiRangeMax=5\nsnsApLfSy={},0,1\n",
                ch - 1
            )
        };
        for (file, ch, rate, ty) in [
            ("run_g0_t0.imec0.ap.bin", 3, "imSampRate=30000", "imec"),
            ("run_g0_t0.imec0.lf.bin", 3, "imSampRate=2500", "imec"),
            ("run_g0_t0.nidq.bin", 2, "niSampRate=25000", "nidq"),
        ] {
            std::fs::write(dir.join(file), vec![0u8; ch * 2 * 10]).unwrap();
            std::fs::write(SpikeGlxMeta::path_for(&dir.join(file)), meta(ch, rate, ty)).unwrap();
        }
        let list = crate::io::sources(&dir.join("run_g0_t0.imec0.ap.bin")).unwrap();
        let names: Vec<(&str, SourceKind, f64)> =
            list.iter().map(|s| (s.name.as_str(), s.kind, s.sample_rate.rate_hz())).collect();
        assert_eq!(
            names,
            vec![
                ("imec0.ap", SourceKind::Electrical, 30000.0),
                ("imec0.lf", SourceKind::Electrical, 2500.0),
                ("nidq", SourceKind::Other, 25000.0)
            ]
        );
        assert_eq!(list[0].samples, 10);
        assert_eq!(default_source(&list).unwrap().name, "imec0.ap");
        let lf = crate::io::open_source(&dir.join("run_g0_t0.imec0.ap.bin"), "run_g0_t0.imec0.lf.bin").unwrap();
        assert_eq!(lf.info().sample_rate_hz(), 2500.0);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
