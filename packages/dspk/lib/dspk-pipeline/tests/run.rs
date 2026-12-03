//! Spec parsing and validation; the executor against the same stages run on the whole recording
//! at once, on every runtime of `ComputeTarget::for_tests()` (DSPK_TEST_RUNTIMES).

use std::path::{Path, PathBuf};

use dspk_ops::base::{ComputeTarget, MemoryOrder, MemoryRecording, SampleFormat};
use dspk_ops::filter::design::DEFAULT_SETTLING_TOLERANCE;
use dspk_ops::stages::ChainWorkspace;
use dspk_pipeline::{ExecutedMode, PROVENANCE_SUFFIX, PipelineError, PipelineSpec, RunReport};

/// Runs a single-input spec.
fn run(spec: &PipelineSpec, dir: &Path) -> Result<RunReport, PipelineError> {
    dspk_pipeline::run(spec, dir).map(|mut reports| {
        assert_eq!(reports.len(), 1, "one input");
        reports.remove(0)
    })
}

const FS: f64 = 30_000.0;
const CHANNELS: usize = 6;
const SAMPLES: usize = 50_000;
/// Not a divisor of SAMPLES, so the last window is short
const CHUNK: usize = 7_001;

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dspk_pipeline_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Tones at 50 Hz (shared by all channels), 400·(c+1) Hz and 9 kHz, plus a DC offset.
fn recording() -> MemoryRecording {
    let data = (0..CHANNELS)
        .flat_map(|c| {
            (0..SAMPLES).map(move |i| {
                let t = i as f64 / FS;
                let x = (2.0 * std::f64::consts::PI * 50.0 * t).sin()
                    + (2.0 * std::f64::consts::PI * 400.0 * (c + 1) as f64 * t).sin()
                    + 0.3 * (2.0 * std::f64::consts::PI * 9_000.0 * t).sin()
                    + 2.0;
                (100.0 * x) as f32
            })
        })
        .collect();
    MemoryRecording::new("synthetic", data, CHANNELS, FS).unwrap()
}

fn write_input(dir: &Path) -> MemoryRecording {
    let rec = recording();
    dspk::io::write_raw(
        &rec,
        &dir.join("in.bin"),
        SampleFormat::F32,
        MemoryOrder::ChannelMajor,
        1.0,
        10_000,
        |_, _| {},
    )
    .unwrap();
    rec
}

fn read_all(path: &Path) -> Vec<f32> {
    let rec = dspk::io::open(path).unwrap();
    let all: Vec<usize> = (0..rec.info().channel_count()).collect();
    let mut out = vec![0.0f32; all.len() * rec.info().samples as usize];
    rec.read(&all, 0..rec.info().samples, &mut out).unwrap();
    out
}

fn spec(stages: &str, edges: &str, extra: &str) -> PipelineSpec {
    PipelineSpec::from_json(&format!(
        r#"{{"dspk_pipeline": 1,
            "nodes": {{"in": {{"op": "read", "path": "in.bin"}}, {stages}
                       "out": {{"op": "write", "path": "out.bin"}}}},
            "edges": {edges} {extra}}}"#
    ))
    .unwrap()
}

/// The chain's stages over the whole recording as one chunk, on `target`.
fn whole_recording(spec: &PipelineSpec, target: ComputeTarget, stateful: bool) -> Vec<f32> {
    let chain = spec.chain().unwrap();
    let stages = chain.stages.iter().map(|(_, n)| n.stage().unwrap().unwrap()).collect();
    let pipeline = dspk_ops::StageChain::with_stages(stages);
    let client = target.client().unwrap();
    let mut ws = if stateful {
        ChainWorkspace::<f32>::new_stateful(client, pipeline, CHANNELS, SAMPLES, FS).unwrap()
    } else {
        ChainWorkspace::<f32>::new(client, pipeline, CHANNELS, SAMPLES, FS).unwrap()
    };
    let rec = recording();
    let mut out = vec![0.0f32; CHANNELS * SAMPLES];
    ws.process_chunk(rec.data(), SAMPLES, &mut out);
    out
}

fn max_rel_err(got: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(got.len(), expected.len());
    let peak = expected.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    got.iter().zip(expected).fold(0.0f32, |m, (a, b)| m.max((a - b).abs())) / peak
}

fn targets() -> Vec<ComputeTarget> {
    let targets = ComputeTarget::for_tests();
    assert!(!targets.is_empty(), "no CubeCL runtime to test");
    targets
}

#[test]
fn toml_and_json_give_the_same_spec_and_json_round_trips() {
    let json = PipelineSpec::from_json(
        r#"{"dspk_pipeline": 1,
            "nodes": {"raw": {"op": "read", "path": "recording.bin"},
                      "hp": {"op": "iir", "band": "highpass", "cutoff": [300.0], "mode": "forward"},
                      "out": {"op": "write", "path": "filtered.zarr", "format": "zarr"}},
            "edges": [["raw", "hp"], ["hp", "out"]]}"#,
    )
    .unwrap();
    let toml = PipelineSpec::from_toml(
        r#"
        dspk_pipeline = 1
        edges = [["raw", "hp"], ["hp", "out"]]

        [nodes.raw]
        op = "read"
        path = "recording.bin"

        [nodes.hp]
        op = "iir"            # Butterworth high-pass, causal
        band = "highpass"
        cutoff = [300.0]
        mode = "forward"

        [nodes.out]
        op = "write"
        path = "filtered.zarr"
        format = "zarr"
        "#,
    )
    .unwrap();
    assert_eq!(json, toml);
    assert_eq!(PipelineSpec::from_json(&json.to_json()).unwrap(), json);
    // Defaults are written out in the canonical form
    let canonical = json.to_json();
    assert!(canonical.contains("\"order\": 5") && canonical.contains("\"chunk_samples\": 65536"), "{canonical}");
    let schema = PipelineSpec::json_schema();
    assert!(schema.contains("dspk_pipeline") && schema.contains("teager_kaiser"));
}

#[test]
fn invalid_specs_are_refused_with_a_reason() {
    let base = r#""in": {"op": "read", "path": "a.bin"}, "out": {"op": "write", "path": "b.bin"}"#;
    let check = |nodes: &str, edges: &str, want: &str| {
        let text = format!(r#"{{"dspk_pipeline": 1, "nodes": {{{base}{nodes}}}, "edges": {edges}}}"#);
        let err = match PipelineSpec::from_json(&text) {
            Ok(spec) => spec.chain().err().map(|e| e.to_string()).unwrap_or_else(|| "accepted".into()),
            Err(e) => e.to_string(),
        };
        assert!(err.contains(want), "expected {want:?}, got {err:?}");
    };
    check("", r#"[["in", "out"], ["in", "out"]]"#, "more than one output");
    check(
        r#", "a": {"op": "car"}, "b": {"op": "cmr"}"#,
        r#"[["in", "a"], ["in", "b"], ["a", "out"]]"#,
        "more than one output",
    );
    check(r#", "a": {"op": "car"}"#, r#"[["in", "out"]]"#, "not on the chain");
    check(r#", "a": {"op": "car"}"#, r#"[["in", "out"], ["a", "out"]]"#, "more than one input");
    check(
        r#", "a": {"op": "car"}, "b": {"op": "cmr"}"#,
        r#"[["in", "out"], ["a", "b"], ["b", "a"]]"#,
        "not on the chain",
    );
    check("", r#"[["in", "nowhere"]]"#, "no node");
    check(r#", "a": {"op": "car", "strength": 2}"#, r#"[["in", "a"], ["a", "out"]]"#, "unknown field");
    check(
        r#", "a": {"op": "iir", "band": "lowpass", "cutof": [10.0]}"#,
        r#"[["in", "a"], ["a", "out"]]"#,
        "unknown field",
    );
    let bad_version = r#"{"dspk_pipeline": 2, "nodes": {}, "edges": []}"#;
    assert!(PipelineSpec::from_json(bad_version).unwrap().chain().unwrap_err().to_string().contains("version 2"));
    let cheby = spec(
        r#""f": {"op": "iir", "band": "lowpass", "cutoff": [1000.0], "design": "chebyshev1"},"#,
        r#"[["in", "f"], ["f", "out"]]"#,
        "",
    );
    let err = cheby.chain().unwrap().stages[0].1.stage().unwrap_err();
    assert!(err.to_string().contains("ripple_db"), "{err}");
}

#[test]
fn stream_mode_in_uneven_windows_equals_the_whole_recording() {
    for target in targets() {
        let dir = scratch(&format!("stream_{}", target.name()));
        write_input(&dir);
        let spec = spec(
            r#""s": {"op": "scale", "alpha": 0.5}, "c": {"op": "car"},
               "hp": {"op": "iir", "band": "highpass", "cutoff": [300.0], "mode": "forward"},"#,
            r#"[["in", "s"], ["s", "c"], ["c", "hp"], ["hp", "out"]]"#,
            &format!(r#", "execution": {{"chunk_samples": {CHUNK}, "runtime": "{}"}}"#, target.name()),
        );
        let report = run(&spec, &dir).unwrap();
        assert_eq!(report.mode, ExecutedMode::Stream);
        assert_eq!(
            (report.channels, report.samples, report.windows),
            (CHANNELS, SAMPLES as u64, SAMPLES.div_ceil(CHUNK))
        );
        let got = read_all(&dir.join("out.bin"));
        let expected = whole_recording(&spec, target, true);
        let err = max_rel_err(&got, &expected);
        assert!(err < 1e-6, "{}: stream vs whole recording, max error {err:.2e} of the peak", target.name());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[test]
fn window_mode_stays_within_the_settling_tolerance() {
    for target in targets() {
        let dir = scratch(&format!("windows_{}", target.name()));
        write_input(&dir);
        let spec = spec(
            r#""bp": {"op": "iir", "band": "bandpass", "cutoff": [300.0, 6000.0]}, "m": {"op": "median", "width": 5},"#,
            r#"[["in", "bp"], ["bp", "m"], ["m", "out"]]"#,
            &format!(r#", "execution": {{"chunk_samples": {CHUNK}, "runtime": "{}"}}"#, target.name()),
        );
        let report = run(&spec, &dir).unwrap();
        let ExecutedMode::Windows { left, right } = report.mode else {
            panic!("expected windows, got {:?}", report.mode)
        };
        assert!(left > 2 && right > 2, "zero-phase filter and median need context on both sides");
        let got = read_all(&dir.join("out.bin"));
        let expected = whole_recording(&spec, target, false);
        let err = max_rel_err(&got, &expected);
        assert!(
            err <= DEFAULT_SETTLING_TOLERANCE as f32,
            "{}: windows vs whole recording, max error {err:.2e} of the peak",
            target.name()
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[test]
fn stream_mode_is_refused_for_zero_phase_filters() {
    let dir = scratch("refuse");
    write_input(&dir);
    let spec = spec(
        r#""bp": {"op": "iir", "band": "bandpass", "cutoff": [300.0, 6000.0]},"#,
        r#"[["in", "bp"], ["bp", "out"]]"#,
        r#", "execution": {"mode": "stream"}"#,
    );
    let err = run(&spec, &dir).unwrap_err();
    assert!(matches!(err, PipelineError::Invalid(_)) && err.to_string().contains("zero-phase"), "{err}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Every compression, chunk length and thread setting of Zarr output writes the same values as
/// raw output; compression on raw output is refused.
#[test]
fn zarr_write_options_keep_the_values() {
    let target = targets()[0];
    let dir = scratch("zarr-options");
    write_input(&dir);
    // A stage without autotuned choices: two runs give the same values, so any difference is the
    // writer's (an autotuned IIR may pick another block layout in the second run: last-bit changes)
    let stages = r#""sc": {"op": "scale", "alpha": 2.0, "beta": 1.0},"#;
    let edges = r#"[["in", "sc"], ["sc", "out"]]"#;
    let exec = format!(r#", "execution": {{"chunk_samples": {CHUNK}, "runtime": "{}"}}"#, target.name());
    let raw = spec(stages, edges, &exec);
    run(&raw, &dir).unwrap();
    let want = read_all(&dir.join("out.bin"));
    let writes = [
        r#"{"op": "write", "path": "a.zarr", "format": "zarr"}"#,
        r#"{"op": "write", "path": "b.zarr", "format": "zarr", "compression": {"codec": "blosc_lz4"}, "chunk_samples": 777}"#,
        r#"{"op": "write", "path": "c.zarr", "format": "zarr", "compression": {"codec": "none"}, "parallel": false}"#,
        r#"{"op": "write", "path": "d.zarr", "format": "zarr", "compression": {"codec": "zstd", "level": 9}, "chunk_samples": 50000}"#,
    ];
    for (i, write) in writes.iter().enumerate() {
        let mut zarr = raw.clone();
        let node =
            PipelineSpec::from_json(&format!(r#"{{"dspk_pipeline": 1, "nodes": {{"o": {write}}}, "edges": []}}"#))
                .unwrap()
                .nodes["o"]
                .clone();
        zarr.nodes.insert("out".into(), node);
        let report = run(&zarr, &dir).unwrap();
        assert_eq!(read_all(&report.output), want, "write {i}: {write}");
    }
    let mut bad = raw.clone();
    let node = PipelineSpec::from_json(r#"{"dspk_pipeline": 1, "nodes": {"o": {"op": "write", "path": "e.bin", "compression": {"codec": "zstd"}}}, "edges": []}"#)
        .unwrap()
        .nodes["o"]
        .clone();
    bad.nodes.insert("out".into(), node);
    assert!(matches!(run(&bad, &dir), Err(PipelineError::Invalid(_))), "compression on raw output");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn zarr_output_matches_raw_and_provenance_is_written() {
    let target = targets()[0];
    let dir = scratch("zarr");
    write_input(&dir);
    let stages = r#""hp": {"op": "iir", "band": "highpass", "cutoff": [300.0], "mode": "forward"},"#;
    let edges = r#"[["in", "hp"], ["hp", "out"]]"#;
    let exec = format!(r#", "execution": {{"chunk_samples": {CHUNK}, "runtime": "{}"}}"#, target.name());
    let raw = spec(stages, edges, &exec);
    run(&raw, &dir).unwrap();
    let mut zarr = raw.clone();
    zarr.nodes.insert("out".into(), PipelineSpec::from_json(r#"{"dspk_pipeline": 1, "nodes": {"o": {"op": "write", "path": "out.zarr", "format": "zarr"}}, "edges": []}"#).unwrap().nodes["o"].clone());
    let report = run(&zarr, &dir).unwrap();
    assert_eq!(read_all(&dir.join("out.zarr")), read_all(&dir.join("out.bin")));
    assert!(!dir.join("out.dspk-tmp.bin").exists(), "written directly, no temporary raw file");
    let t = report.timings;
    assert!(t.device > 0.0 && t.disk > 0.0, "device and writer time measured: {t:?}");
    assert!(report.seconds > 0.0);
    assert_eq!(report.provenance, dir.join(format!("out.zarr{PROVENANCE_SUFFIX}")));
    assert_eq!(PipelineSpec::load(&report.provenance).unwrap(), zarr);
    // Beside it, the record of the run: when, what ran it, the input as it was
    let record: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dspk_pipeline::run_record_path(&report.output)).unwrap())
            .unwrap();
    assert_eq!(record["dspk_run"], dspk_pipeline::RUN_RECORD_VERSION);
    assert!(
        record["started_at"].as_str().unwrap().ends_with('Z') && record["inputs"][0]["bytes"].as_u64().unwrap() > 0,
        "{record}"
    );
    assert_eq!(record["samples"].as_u64(), Some(report.samples));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The chain over `data` (`[channels, samples]` channel-major) as one chunk, streamed, on `target`.
fn stream_once(spec: &PipelineSpec, target: ComputeTarget, data: &[f32], channels: usize) -> Vec<f32> {
    let chain = spec.chain().unwrap();
    let pipeline =
        dspk_ops::StageChain::with_stages(chain.stages.iter().map(|(_, n)| n.stage().unwrap().unwrap()).collect());
    let samples = data.len() / channels;
    let mut ws =
        ChainWorkspace::<f32>::new_stateful(target.client().unwrap(), pipeline, channels, samples, FS).unwrap();
    let mut out = vec![0.0f32; data.len()];
    ws.process_chunk(data, samples, &mut out);
    out
}

#[test]
fn a_channel_subset_and_sample_range_equal_the_stages_on_that_slice() {
    let (picked, range) = ([4usize, 1, 2], 5_000..41_000);
    for target in targets() {
        let dir = scratch(&format!("subset_{}", target.name()));
        let rec = write_input(&dir);
        let spec = PipelineSpec::from_json(&format!(
            r#"{{"dspk_pipeline": 1,
                "nodes": {{"in": {{"op": "read", "path": "in.bin", "channels": [4, 1, 2], "start": {}, "stop": {}}},
                           "c": {{"op": "car"}},
                           "hp": {{"op": "iir", "band": "highpass", "cutoff": [300.0], "mode": "forward"}},
                           "out": {{"op": "write", "path": "out.bin"}}}},
                "edges": [["in", "c"], ["c", "hp"], ["hp", "out"]],
                "execution": {{"chunk_samples": {CHUNK}, "runtime": "{}"}}}}"#,
            range.start,
            range.end,
            target.name()
        ))
        .unwrap();
        let report = run(&spec, &dir).unwrap();
        assert_eq!((report.channels, report.samples), (3, (range.end - range.start) as u64));
        let slice: Vec<f32> = picked
            .iter()
            .flat_map(|&c| rec.data()[c * SAMPLES + range.start..c * SAMPLES + range.end].to_vec())
            .collect();
        let expected = stream_once(&spec, target, &slice, picked.len());
        let err = max_rel_err(&read_all(&dir.join("out.bin")), &expected);
        assert!(err < 1e-6, "{}: subset vs slice, max error {err:.2e}", target.name());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[test]
fn int16_recordings_upload_stored_integers_with_the_same_result() {
    for target in targets() {
        let dir = scratch(&format!("stored_{}", target.name()));
        let rec = recording();
        dspk::io::write_raw(
            &rec,
            &dir.join("in.bin"),
            SampleFormat::I16,
            MemoryOrder::TimeMajor,
            0.25,
            10_000,
            |_, _| {},
        )
        .unwrap();
        let run_with_upload = |upload: &str, out: &str| {
            let spec = spec(
                r#""hp": {"op": "iir", "band": "highpass", "cutoff": [300.0], "mode": "forward"},"#,
                r#"[["in", "hp"], ["hp", "out"]]"#,
                &format!(
                    r#", "execution": {{"chunk_samples": {CHUNK}, "runtime": "{}", "upload": "{upload}"}}"#,
                    target.name()
                ),
            );
            let mut spec = spec;
            if let Some(dspk_pipeline::Node::Write { path, .. }) = spec.nodes.get_mut("out") {
                *path = out.into();
            }
            run(&spec, &dir).unwrap()
        };
        let stored = run_with_upload("auto", "stored.bin");
        let scaled = run_with_upload("scaled", "scaled.bin");
        assert!(stored.stored_upload && !scaled.stored_upload);
        // int16 = 2 bytes a sample against 4 for float32 (plus at most 3 bytes of word padding a window)
        let windows = stored.windows as u64;
        assert!(
            stored.bytes.uploaded <= scaled.bytes.uploaded / 2 + 3 * windows,
            "{:?} vs {:?}",
            stored.bytes,
            scaled.bytes
        );
        assert_eq!(stored.bytes.read, scaled.bytes.read);
        assert_eq!((stored.bytes.downloaded, stored.bytes.written), (scaled.bytes.downloaded, scaled.bytes.written));
        let err = max_rel_err(&read_all(&dir.join("stored.bin")), &read_all(&dir.join("scaled.bin")));
        assert!(err < 1e-6, "{}: stored vs scaled upload, max error {err:.2e}", target.name());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[test]
fn bad_read_options_are_refused() {
    let dir = scratch("read_opts");
    write_input(&dir);
    for (read, want) in [
        (r#""channels": [0, 9]"#, "does not exist"),
        (r#""channels": [1, 1]"#, "listed twice"),
        (r#""channels": []"#, "empty"),
        (r#""start": 100, "stop": 100"#, "non-empty range"),
        (&format!(r#""stop": {}"#, SAMPLES + 1), "non-empty range"),
    ] {
        let spec = PipelineSpec::from_json(&format!(
            r#"{{"dspk_pipeline": 1, "nodes": {{"in": {{"op": "read", "path": "in.bin", {read}}}, "out": {{"op": "write", "path": "o.bin"}}}},
                "edges": [["in", "out"]]}}"#
        ))
        .unwrap();
        let err = run(&spec, &dir).unwrap_err().to_string();
        assert!(err.contains(want), "{read}: expected {want:?}, got {err:?}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn fir_runs_in_window_mode_and_equals_the_whole_recording() {
    let taps: Vec<f32> = dspk_ops::resampler::firwin(31, 0.2, dspk_ops::resampler::FirWindow::Hamming)
        .into_iter()
        .map(|t| t as f32)
        .collect();
    let taps_json = serde_json::to_string(&taps).unwrap();
    for target in targets() {
        let dir = scratch(&format!("fir_{}", target.name()));
        write_input(&dir);
        for centered in [false, true] {
            let spec = spec(
                &format!(r#""f": {{"op": "fir", "taps": {taps_json}, "centered": {centered}}},"#),
                r#"[["in", "f"], ["f", "out"]]"#,
                &format!(r#", "execution": {{"chunk_samples": {CHUNK}, "runtime": "{}"}}"#, target.name()),
            );
            let report = run(&spec, &dir).unwrap();
            let expected_halo = if centered { (15, 15) } else { (30, 0) };
            assert_eq!(report.mode, ExecutedMode::Windows { left: expected_halo.0, right: expected_halo.1 });
            let err = max_rel_err(&read_all(&dir.join("out.bin")), &whole_recording(&spec, target, false));
            assert!(err < 1e-6, "{} centered={centered}: windows vs whole recording, {err:.2e}", target.name());
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

/// The chain's stages on the whole recording, then resample_poly over the whole result, on `target`.
fn whole_then_resample(stages_spec: &PipelineSpec, target: ComputeTarget, up: usize, down: usize) -> Vec<f32> {
    let staged = whole_recording(stages_spec, target, false);
    let client = target.client().unwrap();
    let input = dspk_ops::core::buffer::upload(&client, &staged);
    let out_len = dspk_ops::resampler::resample_poly_len(SAMPLES, up, down);
    let out = dspk_ops::core::buffer::empty::<f32>(&client, CHANNELS * out_len);
    dspk_ops::resampler::execute_resample_poly::<f32>(
        &client,
        &input,
        &out,
        CHANNELS,
        SAMPLES,
        up,
        down,
        &Default::default(),
        dspk_ops::core::EdgeMode::Zeros,
    );
    dspk_ops::core::buffer::download_prefix::<f32>(&client, out, CHANNELS * out_len)
}

#[test]
fn resample_at_the_end_equals_resampling_the_whole_recording() {
    for target in targets() {
        let dir = scratch(&format!("resample_{}", target.name()));
        write_input(&dir);
        for (up, down) in [(1usize, 3usize), (2, 3)] {
            let exec = format!(r#", "execution": {{"chunk_samples": {CHUNK}, "runtime": "{}"}}"#, target.name());
            let with_resample = spec(
                &format!(r#""c": {{"op": "car"}}, "r": {{"op": "resample", "up": {up}, "down": {down}}},"#),
                r#"[["in", "c"], ["c", "r"], ["r", "out"]]"#,
                &exec,
            );
            let stages_only = spec(r#""c": {"op": "car"},"#, r#"[["in", "c"], ["c", "out"]]"#, &exec);
            let report = run(&with_resample, &dir).unwrap();
            let out_len = dspk_ops::resampler::resample_poly_len(SAMPLES, up, down);
            assert_eq!(report.samples, out_len as u64);
            assert!((report.sample_rate_hz - FS * up as f64 / down as f64).abs() < 1e-9);
            assert_eq!(dspk::io::open(&dir.join("out.bin")).unwrap().info().sample_rate_hz(), report.sample_rate_hz);
            let expected = whole_then_resample(&stages_only, target, up, down);
            let err = max_rel_err(&read_all(&dir.join("out.bin")), &expected);
            assert!(err < 1e-6, "{} {up}/{down}: windows vs whole recording, {err:.2e}", target.name());
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[test]
fn resample_is_refused_where_it_cannot_be_exact() {
    let dir = scratch("resample_refused");
    write_input(&dir);
    let not_last = spec(
        r#""r": {"op": "resample", "up": 1, "down": 2}, "c": {"op": "car"},"#,
        r#"[["in", "r"], ["r", "c"], ["c", "out"]]"#,
        "",
    );
    assert!(run(&not_last, &dir).unwrap_err().to_string().contains("last processing node"));
    let mut misaligned = spec(r#""r": {"op": "resample", "up": 1, "down": 3},"#, r#"[["in", "r"], ["r", "out"]]"#, "");
    if let Some(dspk_pipeline::Node::Read { start, .. }) = misaligned.nodes.get_mut("in") {
        *start = Some(100);
    }
    assert!(run(&misaligned, &dir).unwrap_err().to_string().contains("multiple"));
    let stream = spec(
        r#""r": {"op": "resample", "up": 1, "down": 2},"#,
        r#"[["in", "r"], ["r", "out"]]"#,
        r#", "execution": {"mode": "stream"}"#,
    );
    assert!(run(&stream, &dir).unwrap_err().to_string().contains("stream"));
    std::fs::remove_dir_all(&dir).unwrap();
}

fn write_raw_rec(path: &Path, channels: usize, samples: usize, seed: f32, format: SampleFormat) -> MemoryRecording {
    let data = (0..channels * samples).map(|i| 100.0 * ((i as f32 * 0.013 + seed).sin())).collect();
    let rec = MemoryRecording::new("r", data, channels, FS).unwrap();
    dspk::io::write_raw(&rec, path, format, MemoryOrder::ChannelMajor, 0.05, 10_000, |_, _| {}).unwrap();
    rec
}

#[test]
fn a_glob_runs_the_pipeline_once_per_file() {
    let target = targets()[0];
    let dir = scratch("batch");
    for (name, seed) in [("day_a", 0.1), ("day_b", 0.7), ("day_c", 1.3)] {
        write_raw_rec(&dir.join(format!("{name}.bin")), 3, 20_000, seed, SampleFormat::F32);
    }
    let text = |write: &str| {
        format!(
            r#"{{"dspk_pipeline": 1,
                "nodes": {{"in": {{"op": "read", "path": "day_*.bin"}}, "c": {{"op": "car"}}, "out": {{"op": "write", "path": "{write}"}}}},
                "edges": [["in", "c"], ["c", "out"]],
                "execution": {{"runtime": "{}"}}}}"#,
            target.name()
        )
    };
    let spec = PipelineSpec::from_json(&text("out/{stem}.bin")).unwrap();
    let reports = dspk_pipeline::run(&spec, &dir).unwrap();
    assert_eq!(reports.len(), 3);
    for (report, name) in reports.iter().zip(["day_a", "day_b", "day_c"]) {
        assert_eq!(report.output, dir.join(format!("out/{name}.bin")));
        // Each output equals that file run on its own; provenance names the concrete file
        let single =
            PipelineSpec::from_json(&text(&format!("single_{name}.bin")).replace("day_*.bin", &format!("{name}.bin")))
                .unwrap();
        run(&single, &dir).unwrap();
        assert_eq!(read_all(&report.output), read_all(&dir.join(format!("single_{name}.bin"))));
        let saved = PipelineSpec::load(&report.provenance).unwrap();
        let Some(dspk_pipeline::Node::Read { path: Some(p), .. }) = saved.nodes.get("in") else {
            panic!("provenance read")
        };
        assert_eq!(p, &dir.join(format!("{name}.bin")));
    }
    let err = dspk_pipeline::run(&PipelineSpec::from_json(&text("same.bin")).unwrap(), &dir).unwrap_err();
    assert!(err.to_string().contains("{stem}"), "{err}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_merge_reads_several_recordings_side_by_side() {
    for target in targets() {
        let dir = scratch(&format!("merge_{}", target.name()));
        let a = write_raw_rec(&dir.join("probe.bin"), 4, 20_000, 0.2, SampleFormat::I16);
        let b = write_raw_rec(&dir.join("emg.bin"), 3, 20_000, 0.9, SampleFormat::I16);
        let spec = PipelineSpec::from_json(&format!(
            r#"{{"dspk_pipeline": 1,
                "nodes": {{"in": {{"op": "read", "inputs": [{{"merge": [{{"path": "probe.bin", "channels": [3, 0]}}, {{"path": "emg.bin"}}]}}]}},
                           "hp": {{"op": "iir", "band": "highpass", "cutoff": [300.0], "mode": "forward"}},
                           "out": {{"op": "write", "path": "merged.bin"}}}},
                "edges": [["in", "hp"], ["hp", "out"]],
                "execution": {{"chunk_samples": {CHUNK}, "runtime": "{}"}}}}"#,
            target.name()
        ))
        .unwrap();
        let report = run(&spec, &dir).unwrap();
        assert_eq!(report.channels, 5);
        assert!(report.stored_upload, "both parts are int16: stored integers still upload");
        // Reference: the stored (quantized) values of the picked channels, concatenated
        let stored = |path: &str, chans: &[usize]| {
            let rec = dspk::io::open(&dir.join(path)).unwrap();
            let mut out = vec![0.0f32; chans.len() * 20_000];
            rec.read(chans, 0..20_000, &mut out).unwrap();
            out
        };
        let mut joined = stored("probe.bin", &[3, 0]);
        joined.extend(stored("emg.bin", &[0, 1, 2]));
        let expected = stream_once(&spec, target, &joined, 5);
        let err = max_rel_err(&read_all(&dir.join("merged.bin")), &expected);
        assert!(err < 1e-5, "{}: merge vs concatenation, {err:.2e}", target.name());
        let _ = (a, b);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[test]
fn a_batch_of_merges_uses_the_index() {
    let target = targets()[0];
    let dir = scratch("batch_merge");
    for name in ["a1", "a2", "b1", "b2"] {
        write_raw_rec(&dir.join(format!("{name}.bin")), 2, 10_000, name.len() as f32, SampleFormat::F32);
    }
    let spec = PipelineSpec::from_json(&format!(
        r#"{{"dspk_pipeline": 1,
            "nodes": {{"in": {{"op": "read", "inputs": [{{"merge": [{{"path": "a1.bin"}}, {{"path": "a2.bin"}}]}},
                                                        {{"merge": [{{"path": "b1.bin"}}, {{"path": "b2.bin"}}]}}]}},
                       "out": {{"op": "write", "path": "session_{{index}}_{{stem}}.bin"}}}},
            "edges": [["in", "out"]],
            "execution": {{"runtime": "{}"}}}}"#,
        target.name()
    ))
    .unwrap();
    let reports = dspk_pipeline::run(&spec, &dir).unwrap();
    let names: Vec<_> = reports.iter().map(|r| r.output.file_name().unwrap().to_string_lossy().to_string()).collect();
    assert_eq!(names, ["session_0_a1+a2.bin", "session_1_b1+b2.bin"]);
    assert!(reports.iter().all(|r| r.channels == 4));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn plan_matches_the_run_and_a_cancel_removes_the_output() {
    let target = targets()[0];
    let dir = scratch("plan_cancel");
    write_raw_rec(&dir.join("x.bin"), 3, 50_000, 0.3, SampleFormat::I16);
    let text = |out: &str| {
        format!(
            r#"{{"dspk_pipeline": 1,
                "nodes": {{"in": {{"op": "read", "path": "x.bin"}},
                           "f": {{"op": "iir", "band": "highpass", "cutoff": [300.0]}},
                           "out": {{"op": "write", "path": "{out}"}}}},
                "edges": [["in", "f"], ["f", "out"]],
                "execution": {{"chunk_samples": 8000, "runtime": "{}"}}}}"#,
            target.name()
        )
    };
    let spec = PipelineSpec::from_json(&text("y.bin")).unwrap();
    let plans = dspk_pipeline::plan(&spec, &dir).unwrap();
    assert!(!dir.join("y.bin").exists(), "plan writes nothing");
    let report = run(&spec, &dir).unwrap();
    let plan = &plans[0];
    assert_eq!((plan.mode, plan.windows, plan.stored_upload), (report.mode, report.windows, report.stored_upload));
    assert_eq!((plan.bytes_read, plan.bytes_uploaded), (report.bytes.read, report.bytes.uploaded));

    let cancelled = PipelineSpec::from_json(&text("z.bin")).unwrap();
    let mut calls = 0;
    let err = dspk_pipeline::run_with(&cancelled, &dir, dspk_pipeline::default_open, |p| {
        calls += 1;
        p.windows_done < 2
    })
    .unwrap_err();
    assert!(matches!(err, PipelineError::Cancelled), "{err}");
    assert_eq!(calls, 2);
    assert!(!dir.join("z.bin").exists());
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A branched spec (one read, a shared band-pass, then two writes: one scaled, one referenced)
/// writes both outputs in one pass, each equal to its branch run on its own.
#[test]
fn branches_from_one_read_equal_their_chains() {
    let target = targets()[0];
    let dir = scratch("branches");
    write_input(&dir);
    let branched = PipelineSpec::from_json(&format!(
        r#"{{"dspk_pipeline": 1,
            "nodes": {{"in": {{"op": "read", "path": "in.bin"}},
                       "bp": {{"op": "iir", "band": "bandpass", "cutoff": [300.0, 6000.0]}},
                       "x2": {{"op": "scale", "alpha": 2.0}},
                       "cmr": {{"op": "cmr"}},
                       "a": {{"op": "write", "path": "a.bin"}},
                       "b": {{"op": "write", "path": "b.bin"}}}},
            "edges": [["in", "bp"], ["bp", "x2"], ["x2", "a"], ["bp", "cmr"], ["cmr", "b"]],
            "execution": {{"chunk_samples": {CHUNK}, "runtime": "{}"}}}}"#,
        target.name()
    ))
    .unwrap();
    assert_eq!(branched.writes(), 2);
    let branches = branched.branches().unwrap();
    assert_eq!(branches.len(), 2);
    let reports = dspk_pipeline::run(&branched, &dir).unwrap();
    assert_eq!(reports.len(), 2, "one report per output");
    // Each branch on its own, to compare
    for (b, out) in branches.iter().zip(["a.bin", "b.bin"]) {
        let mut alone = b.clone();
        for n in alone.nodes.values_mut() {
            if let dspk_pipeline::Node::Write { path, .. } = n {
                *path = PathBuf::from(format!("alone-{out}"));
            }
        }
        run(&alone, &dir).unwrap();
        let (x, y) = (read_all(&dir.join(out)), read_all(&dir.join(format!("alone-{out}"))));
        assert_eq!(x.len(), y.len());
        let peak = y.iter().fold(0f32, |m, v| m.max(v.abs()));
        for (i, (p, q)) in x.iter().zip(&y).enumerate() {
            assert!((p - q).abs() <= 1e-3 * peak, "{out} sample {i}: {p} vs {q}");
        }
    }
    // A node feeding no write is an error
    let mut stray = branched.clone();
    stray.nodes.insert("loose".into(), dspk_pipeline::Node::Cmr {});
    stray.edges.push(("bp".into(), "loose".into()));
    assert!(stray.branches().is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

/// Remaps: right after read (a map file, 1-based, after a channel pick, then an inline one) the
/// output has the mapped channels, in the mapped order, with the map's names; after the last
/// processing node the same; between processing nodes a reorder runs and a drop is refused; in a
/// branched spec each branch writes its own channels.
#[test]
fn remaps_fold_into_the_read() {
    let target = targets()[0];
    let dir = scratch("remap");
    let rec = write_input(&dir);
    // The read picks [5, 0, 3, 2]; the file maps (1-based) picked 3 → 1 "A1", 1 → 2, 4 → 3
    std::fs::write(dir.join("map.toml"), "[remap]\nbase = 1\npairs = [{ from = 3, to = 1, name = \"A1\" }, { from = 1, to = 2 }, { from = 4, to = 3, name = \"A3\" }]\n").unwrap();
    let spec = |extra_edge: &str, after: &str| {
        PipelineSpec::from_json(&format!(
            r#"{{"dspk_pipeline": 1,
                "nodes": {{"in": {{"op": "read", "path": "in.bin", "channels": [5, 0, 3, 2]}},
                           "m": {{"op": "remap", "path": "map.toml"}},
                           "swap": {{"op": "remap", "pairs": [{{"from": 1, "to": 0, "name": "B"}}, {{"from": 0, "to": 1}}]}},
                           "x2": {{"op": "scale", "alpha": 2.0}},
                           "out": {{"op": "write", "path": "out.zarr", "format": "zarr"}}}},
                "edges": [{extra_edge}, ["{after}", "out"]],
                "execution": {{"chunk_samples": {CHUNK}, "runtime": "{}"}}}}"#,
            target.name()
        ))
        .unwrap()
    };
    let ok = spec(r#"["in", "m"], ["m", "swap"], ["swap", "x2"]"#, "x2");
    let report = run(&ok, &dir).unwrap();
    assert_eq!(report.channels, 2);
    // m gives [3 "A1", 5, 2 "A3"]; swap gives [5 "B", 3 "A1"] (2 dropped)
    let out = dspk::io::open(&dir.join("out.zarr")).unwrap();
    let names: Vec<&str> = out.info().channels.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(names, ["B", "A1"]);
    let got = read_all(&dir.join("out.zarr"));
    let expected: Vec<f32> =
        [5usize, 3].iter().flat_map(|&c| rec.data()[c * SAMPLES..(c + 1) * SAMPLES].iter().map(|v| v * 2.0)).collect();
    assert_eq!(got.len(), expected.len());
    assert!(max_rel_err(&got, &expected) < 1e-6);
    // After the last processing node (a gather on the device before the download): the same
    std::fs::remove_dir_all(dir.join("out.zarr")).unwrap();
    let late = spec(r#"["in", "x2"], ["x2", "m"], ["m", "swap"]"#, "swap");
    assert_eq!(run(&late, &dir).unwrap().channels, 2);
    let names: Vec<String> =
        dspk::io::open(&dir.join("out.zarr")).unwrap().info().channels.iter().map(|c| c.name.clone()).collect();
    assert_eq!(names, ["B", "A1"]);
    assert!(max_rel_err(&read_all(&dir.join("out.zarr")), &expected) < 1e-6);
    // Between processing nodes: a reorder runs on the device; dropping there is refused
    let middle = |pairs: &str| {
        PipelineSpec::from_json(&format!(
            r#"{{"dspk_pipeline": 1,
                "nodes": {{"in": {{"op": "read", "path": "in.bin", "channels": [5, 0, 3, 2]}},
                           "x2": {{"op": "scale", "alpha": 2.0}},
                           "r": {{"op": "remap", "pairs": {pairs}}},
                           "car": {{"op": "car"}},
                           "out": {{"op": "write", "path": "mid.bin"}}}},
                "edges": [["in", "x2"], ["x2", "r"], ["r", "car"], ["car", "out"]],
                "execution": {{"chunk_samples": {CHUNK}, "runtime": "{}"}}}}"#,
            target.name()
        ))
        .unwrap()
    };
    let reversed =
        middle(r#"[{"from": 3, "to": 0}, {"from": 2, "to": 1}, {"from": 1, "to": 2}, {"from": 0, "to": 3}]"#);
    assert_eq!(run(&reversed, &dir).unwrap().channels, 4);
    // CAR is the same whatever the order: the output is the CAR of [2, 3, 0, 5] · 2
    let picked = [2usize, 3, 0, 5];
    let x: Vec<Vec<f32>> =
        picked.iter().map(|&c| rec.data()[c * SAMPLES..(c + 1) * SAMPLES].iter().map(|v| v * 2.0).collect()).collect();
    let expected_car: Vec<f32> = (0..4)
        .flat_map(|c| {
            let x = &x;
            (0..SAMPLES).map(move |t| x[c][t] - x.iter().map(|r| r[t]).sum::<f32>() / 4.0)
        })
        .collect();
    assert!(max_rel_err(&read_all(&dir.join("mid.bin")), &expected_car) < 1e-5);
    let dropping = middle(r#"[{"from": 3, "to": 0}]"#);
    let err = run(&dropping, &dir).unwrap_err().to_string();
    assert!(err.contains("keeps every channel"), "{err}");
    // Branches: one writes two channels gathered at its end, the other all four
    let branched = PipelineSpec::from_json(&format!(
        r#"{{"dspk_pipeline": 1,
            "nodes": {{"in": {{"op": "read", "path": "in.bin", "channels": [5, 0, 3, 2]}},
                       "x2": {{"op": "scale", "alpha": 2.0}},
                       "few": {{"op": "remap", "pairs": [{{"from": 2, "to": 0, "name": "c3"}}, {{"from": 0, "to": 1}}]}},
                       "a": {{"op": "write", "path": "few.zarr", "format": "zarr"}},
                       "b": {{"op": "write", "path": "all.bin"}}}},
            "edges": [["in", "x2"], ["x2", "few"], ["few", "a"], ["x2", "b"]],
            "execution": {{"chunk_samples": {CHUNK}, "runtime": "{}"}}}}"#,
        target.name()
    ))
    .unwrap();
    let reports = dspk_pipeline::run(&branched, &dir).unwrap();
    assert_eq!(reports.iter().map(|r| r.channels).collect::<Vec<_>>(), [2, 4]);
    let few: Vec<f32> =
        [3usize, 5].iter().flat_map(|&c| rec.data()[c * SAMPLES..(c + 1) * SAMPLES].iter().map(|v| v * 2.0)).collect();
    assert!(max_rel_err(&read_all(&dir.join("few.zarr")), &few) < 1e-6);
    assert_eq!(dspk::io::open(&dir.join("few.zarr")).unwrap().info().channels[0].name, "c3");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The per-sample ops and a grid's surface Laplacian run as written (equal to the stages over the
/// whole recording); a grid of another size than the chain's channels is refused with the reason.
#[test]
fn per_sample_ops_and_the_laplacian_of_a_grid() {
    let dir = scratch("laplacian");
    write_input(&dir);
    for target in targets() {
        let exec = format!(r#", "execution": {{"runtime": "{}"}}"#, target.name());
        let chain = spec(
            r#""r": {"op": "rectify"}, "l": {"op": "laplacian", "grid": [2, 3]}, "q": {"op": "sqrt"},"#,
            r#"[["in", "r"], ["r", "l"], ["l", "q"], ["q", "out"]]"#,
            &exec,
        );
        run(&chain, &dir).unwrap();
        let got = read_all(&dir.join("out.bin"));
        let expected = whole_recording(&chain, target, false);
        assert!(max_rel_err(&got, &expected) < 1e-5, "{}: {}", target.name(), max_rel_err(&got, &expected));
        let wrong = spec(r#""l": {"op": "laplacian", "grid": [2, 2]},"#, r#"[["in", "l"], ["l", "out"]]"#, &exec);
        let err = run(&wrong, &dir).unwrap_err().to_string();
        assert!(err.contains("made for 4 channels") && err.contains("has 6"), "{err}");
    }
    let empty = spec(r#""l": {"op": "laplacian", "grid": [1, 1]},"#, r#"[["in", "l"], ["l", "out"]]"#, "");
    assert!(empty.chain().unwrap().stages[0].1.stage().unwrap_err().to_string().contains("at least two"));
}

/// Covariance of `channels` rows (means removed).
fn covariance(data: &[f32], channels: usize) -> Vec<f64> {
    let n = data.len() / channels;
    let means: Vec<f64> =
        (0..channels).map(|c| data[c * n..(c + 1) * n].iter().map(|&v| v as f64).sum::<f64>() / n as f64).collect();
    let mut cov = vec![0.0; channels * channels];
    for a in 0..channels {
        for b in 0..channels {
            cov[a * channels + b] =
                (0..n).map(|t| (data[a * n + t] as f64 - means[a]) * (data[b * n + t] as f64 - means[b])).sum::<f64>()
                    / n as f64;
        }
    }
    cov
}

/// `whiten` is fitted before the run on the signal of the nodes before it: the written channels
/// are uncorrelated with unit variance; a branched spec fits the same way; bad settings are refused.
#[test]
fn whitening_is_fitted_before_the_run() {
    let dir = scratch("whiten");
    write_input(&dir);
    for target in targets() {
        let exec = format!(r#", "execution": {{"runtime": "{}"}}"#, target.name());
        let chain = spec(
            r#""f": {"op": "iir", "band": "highpass", "cutoff": [20.0]}, "w": {"op": "whiten"},"#,
            r#"[["in", "f"], ["f", "w"], ["w", "out"]]"#,
            &exec,
        );
        run(&chain, &dir).unwrap();
        let got = read_all(&dir.join("out.bin"));
        let cov = covariance(&got, CHANNELS);
        for a in 0..CHANNELS {
            for b in 0..CHANNELS {
                let want = if a == b { 1.0 } else { 0.0 };
                assert!(
                    (cov[a * CHANNELS + b] - want).abs() < 0.05,
                    "{}: cov[{a}][{b}] = {:.3}",
                    target.name(),
                    cov[a * CHANNELS + b]
                );
            }
        }
        // Two branches (one read): the whitened one writes the same
        let branched = PipelineSpec::from_json(&format!(
            r#"{{"dspk_pipeline": 1, "nodes": {{"in": {{"op": "read", "path": "in.bin"}}, "f": {{"op": "iir", "band": "highpass", "cutoff": [20.0]}},
            "w": {{"op": "whiten"}}, "a": {{"op": "write", "path": "a.bin"}}, "b": {{"op": "write", "path": "b.bin"}}}},
            "edges": [["in", "f"], ["f", "w"], ["w", "a"], ["f", "b"]], "execution": {{"runtime": "{}"}}}}"#,
            target.name()
        ))
        .unwrap();
        dspk_pipeline::run(&branched, &dir).unwrap();
        assert!(max_rel_err(&read_all(&dir.join("a.bin")), &got) < 1e-4, "{}", target.name());
        let bad = spec(r#""w": {"op": "whiten", "chunks": 0},"#, r#"[["in", "w"], ["w", "out"]]"#, &exec);
        assert!(run(&bad, &dir).unwrap_err().to_string().contains("chunks at least 1"));
    }
}

/// A `crossings` chain run in uneven windows writes the events found on the whole recording at
/// once, and the spec checks where `crossings` and `format = "events"` may go.
#[test]
fn crossings_in_windows_equal_the_whole_recording() {
    use dspk_ops::base::RecordingSource as _;
    for target in targets() {
        let dir = scratch(&format!("crossings_{}", target.name()));
        write_input(&dir);
        let spec = PipelineSpec::from_json(&format!(
            r#"{{"dspk_pipeline": 1,
                "nodes": {{"in": {{"op": "read", "path": "in.bin"}},
                           "s": {{"op": "scale", "alpha": 0.5}},
                           "on": {{"op": "crossings", "level": 200.0, "release": 150.0, "min_duration_ms": 0.1}},
                           "out": {{"op": "write", "path": "events.csv", "format": "events"}}}},
                "edges": [["in", "s"], ["s", "on"], ["on", "out"]],
                "execution": {{"chunk_samples": {CHUNK}, "runtime": "{}"}}}}"#,
            target.name()
        ))
        .unwrap();
        let report = run(&spec, &dir).unwrap();
        assert_eq!(report.mode, ExecutedMode::Stream);
        let got = std::fs::read_to_string(dir.join("events.csv")).unwrap();
        assert!(dir.join(format!("events.csv{PROVENANCE_SUFFIX}")).exists());

        let halved: Vec<f32> = recording().data().iter().map(|v| v * 0.5).collect();
        let mut o = dspk_ops::crossings::CrossingOptions::new(200.0);
        o.releases = vec![150.0];
        o.min_duration_samples = 3; // 0.1 ms at 30 kHz
        let events = dspk_ops::crossings::detect_crossings(&halved, CHANNELS, SAMPLES, &o).unwrap();
        assert!(events.len() > 50, "{} events", events.len());
        let names: Vec<String> = (0..CHANNELS).map(|c| recording().info().channels[c].name.clone()).collect();
        assert_eq!(got, dspk_pipeline::events_csv(&events, &names, FS), "{}", target.name());

        // The same as Parquet (any other extension), read back as a table
        let mut spec = spec;
        spec.set_output(dir.join("events.parquet")).unwrap();
        run(&spec, &dir).unwrap();
        let table = kitchen_table::parquet::read_parquet_file(&dir.join("events.parquet")).unwrap();
        let expected = dspk_pipeline::events_frame(&events, &names, FS).unwrap();
        assert_eq!(table.names(), expected.names(), "{}", target.name());
        for column in expected.names() {
            assert_eq!(table.column(&column).unwrap().as_ref(), expected.column(&column).unwrap().as_ref(), "{column}");
        }

        // As a Zarr group: the same events, rate and names back
        spec.set_output(dir.join("events.zarr")).unwrap();
        run(&spec, &dir).unwrap();
        let (back, rate, back_names) = dspk_pipeline::read_events_zarr(&dir.join("events.zarr")).unwrap();
        assert_eq!((back, rate, back_names), (events.clone(), FS, names.clone()), "{}", target.name());
        // A group inside a store (the app's `<recording>.dspk.zarr/events/<name>`) is Zarr too
        spec.set_output(dir.join("rec.dspk.zarr/events/on")).unwrap();
        run(&spec, &dir).unwrap();
        assert_eq!(
            dspk_pipeline::read_events_zarr(&dir.join("rec.dspk.zarr/events/on")).unwrap().0,
            events,
            "{}",
            target.name()
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    let refused = |nodes: &str, edges: &str| {
        let dir = scratch("crossings_refused");
        write_input(&dir);
        let spec = PipelineSpec::from_json(&format!(r#"{{"dspk_pipeline": 1, "nodes": {{"in": {{"op": "read", "path": "in.bin"}}, {nodes}}}, "edges": {edges}}}"#)).unwrap();
        let err = run(&spec, &dir).unwrap_err().to_string();
        std::fs::remove_dir_all(&dir).unwrap();
        err
    };
    let e = refused(
        r#""on": {"op": "crossings", "level": 1.0}, "out": {"op": "write", "path": "o.bin"}"#,
        r#"[["in", "on"], ["on", "out"]]"#,
    );
    assert!(e.contains("format = \"events\""), "{e}");
    let e = refused(
        r#""on": {"op": "crossings", "level": 0.1, "release": 25.0}, "out": {"op": "write", "path": "o.csv", "format": "events"}"#,
        r#"[["in", "on"], ["on", "out"]]"#,
    );
    assert!(e.contains("release (25) must be at most the level"), "{e}");
    let e = refused(r#""out": {"op": "write", "path": "o.csv", "format": "events"}"#, r#"[["in", "out"]]"#);
    assert!(e.contains("needs a crossings node"), "{e}");
    let e = refused(
        r#""on": {"op": "crossings", "level": 1.0}, "s": {"op": "scale", "alpha": 2.0}, "out": {"op": "write", "path": "o.csv", "format": "events"}"#,
        r#"[["in", "on"], ["on", "s"], ["s", "out"]]"#,
    );
    assert!(e.contains("last processing node"), "{e}");
}

/// A Python `script` node after a device stage, over uneven windows: equal to the function on the
/// whole recording (its halo carries the context across windows, edges included). Needs the
/// repository's `.venv` (NumPy): skipped without it.
#[test]
fn a_python_script_node_equals_its_function_on_the_whole_recording() {
    let venv = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../../.venv");
    if !venv.join("bin/python").is_file() {
        eprintln!("skipped: no .venv at the repository's root (uv sync)");
        return;
    }
    let dir = scratch("script");
    write_input(&dir);
    // The worker's Python: the project's .venv, found next to the script
    std::os::unix::fs::symlink(venv.canonicalize().unwrap(), dir.join(".venv")).unwrap();
    const HALO: usize = 10;
    std::fs::write(
        dir.join("smooth.py"),
        format!(
            r#"import numpy as np
import dspk

@dspk.op(halo={HALO})
def smooth(x: dspk.Signal, width: int = {w}) -> dspk.Signal:
    k = np.ones(width) / width
    return np.stack([np.convolve(c, k, mode="same") for c in x]).astype(np.float32)
"#,
            w = 2 * HALO + 1
        ),
    )
    .unwrap();
    let s = spec(
        r#""x2": {"op": "scale", "alpha": 2.0, "beta": 0.0}, "smooth": {"op": "script", "path": "smooth.py"},"#,
        r#"[["in", "x2"], ["x2", "smooth"], ["smooth", "out"]]"#,
        &format!(r#", "execution": {{"chunk_samples": {CHUNK}}}"#),
    );
    let report = run(&s, &dir).unwrap();
    assert!(report.windows > 1, "several windows");
    let got = read_all(&dir.join("out.bin"));
    // The same moving average of 2·x on the whole recording (zeros past the ends, as np.convolve)
    let all = read_all(&dir.join("in.bin"));
    let w = (2 * HALO + 1) as f64;
    let mut worst = 0.0f64;
    for c in 0..CHANNELS {
        let row = &all[c * SAMPLES..(c + 1) * SAMPLES];
        for i in 0..SAMPLES {
            let lo = i.saturating_sub(HALO);
            let hi = (i + HALO + 1).min(SAMPLES);
            let expected: f64 = row[lo..hi].iter().map(|&v| 2.0 * v as f64).sum::<f64>() / w;
            worst = worst.max((got[c * SAMPLES + i] as f64 - expected).abs() / expected.abs().max(1.0));
        }
    }
    assert!(worst < 1e-5, "worst relative error {worst}");
    assert!(report.timings.script > 0.0);
    // A parameter it does not have is refused with the ones it has
    let bad = spec(
        r#""smooth": {"op": "script", "path": "smooth.py", "params": {"widht": 3}},"#,
        r#"[["in", "smooth"], ["smooth", "out"]]"#,
        "",
    );
    let err = run(&bad, &dir).unwrap_err().to_string();
    assert!(err.contains("widht") && err.contains("width"), "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Pieces cut on the device equal the same samples of the window read whole, on every channel, again
/// from the windows kept, and a channel the chain does not give is refused.
#[test]
fn pieces_equal_the_windows_they_are_cut_from() {
    for target in targets() {
        dspk_ops::base::device::with_target(target, pieces_equal_windows);
    }
}

fn pieces_equal_windows() {
    use dspk::view::{LocalSignal, SignalBackend};
    use dspk_ops::Stage;
    use dspk_pipeline::view::ProcessedSignal;
    use std::sync::Arc;
    let (channels, samples) = (5usize, 4 * FS as usize);
    let data: Vec<f32> = (0..channels * samples).map(|i| ((i * 7919 % 10_007) as f32 * 0.37).sin() * 20.0).collect();
    let source: Arc<dyn dspk_ops::base::RecordingSource> =
        Arc::new(MemoryRecording::new("pieces", data, channels, FS).unwrap());
    let raw: Arc<dyn SignalBackend> = Arc::new(LocalSignal::open(source.clone(), None).unwrap());
    let stages = vec![
        Stage::bandpass(300.0, 6000.0),
        Stage::ReorderChannels { order: vec![4, 2, 0, 1, 3] },
        Stage::Scale { alpha: 2.0, beta: 1.0 },
    ];
    let signal = ProcessedSignal::new(raw, source, (0..channels).collect(), stages).unwrap();
    assert!(signal.keeps_windows(FS as u64, 3));
    assert!(!signal.keeps_windows(FS as u64, usize::MAX));
    let n = FS as usize;
    let all: Vec<usize> = (0..channels).collect();
    for s0 in [0u64, FS as u64, 3 * FS as u64, FS as u64] {
        let mut whole = vec![0.0f32; channels * n];
        signal.read(&all, s0..s0 + n as u64, &mut whole).unwrap();
        let starts = [s0, s0 + 17, s0 + n as u64 - 60];
        for ch in 0..channels {
            let mut cut = Vec::new();
            assert!(signal.read_pieces(ch, s0..s0 + n as u64, &starts, 60, &mut cut).unwrap());
            let want: Vec<f32> =
                starts.iter().flat_map(|&s| whole[ch * n + (s - s0) as usize..][..60].to_vec()).collect();
            assert_eq!(cut, want, "window at {s0}, channel {ch}");
        }
        assert!(!signal.read_pieces(channels, s0..s0 + n as u64, &starts, 60, &mut Vec::new()).unwrap());
    }
}

/// Timing (ignored; plan 61): the curation view's window reads — 64 one-second windows of every
/// channel spread over the recording, read one after another as `Windows::read_with` does —
/// through a processed chain (`ProcessedSignal`, bandpass + scale) and through the raw signal.
///
/// ```text
/// cargo test -p dspk-pipeline --profile validate --test run -- --ignored --nocapture curation_window_reads
/// ```
#[test]
#[ignore = "timing: run with --ignored --nocapture"]
fn curation_window_reads() {
    use dspk::view::{LocalSignal, SignalBackend};
    use dspk_ops::Stage;
    use dspk_pipeline::view::ProcessedSignal;
    use std::sync::Arc;
    use std::time::Instant;
    // A real recording with DSPK_TIMING_RECORDING (e.g. a Neuropixels .bin), else 32 synthetic channels
    let source: Arc<dyn dspk_ops::base::RecordingSource> = match std::env::var("DSPK_TIMING_RECORDING") {
        Ok(path) => Arc::from(dspk::io::open(std::path::Path::new(&path)).unwrap()),
        Err(_) => {
            let (channels, samples) = (32usize, 200 * FS as usize);
            let data: Vec<f32> = (0..channels * samples).map(|i| ((i % 9973) as f32 * 0.37).sin() * 20.0).collect();
            Arc::new(MemoryRecording::new("timing", data, channels, FS).unwrap())
        }
    };
    let (channels, samples) = (source.info().channels.len(), source.info().samples as usize);
    let fs = source.info().sample_rate_hz();
    println!("{channels} channels, {:.1} s, {:?}", samples as f64 / fs, source.info().format);
    let raw: Arc<dyn SignalBackend> = Arc::new(LocalSignal::open(source.clone(), None).unwrap());
    let concrete = Arc::new(
        ProcessedSignal::new(
            raw.clone(),
            source.clone(),
            (0..channels).collect(),
            vec![Stage::bandpass(300.0, 6000.0), Stage::Scale { alpha: 1.0, beta: 0.0 }],
        )
        .unwrap(),
    );
    let processed: Arc<dyn SignalBackend> = concrete.clone();
    // The same chain with its input sent as the file's bytes, and through the app's RAM cache
    let variant = |cached: bool, way| -> Arc<dyn SignalBackend> {
        let source: Arc<dyn dspk_ops::base::RecordingSource> = match cached {
            true => Arc::new(
                dspk_pipeline::view::CachedSource::new(source.clone(), format!("timing-{way:?}"))
                    .with_way(dspk_pipeline::view::CacheWay::Original),
            ),
            false => source.clone(),
        };
        Arc::new(
            ProcessedSignal::new(
                raw.clone(),
                source,
                (0..channels).collect(),
                vec![Stage::bandpass(300.0, 6000.0), Stage::Scale { alpha: 1.0, beta: 0.0 }],
            )
            .unwrap()
            .with_input_way(way),
        )
    };
    use dspk_pipeline::view::PreviewInput;
    let frames = variant(false, PreviewInput::Frames);
    let cached = variant(true, PreviewInput::Original);
    let cached_frames = variant(true, PreviewInput::Frames);
    let build = |source: Arc<dyn dspk_ops::base::RecordingSource>, output| -> Arc<dyn SignalBackend> {
        let stages = vec![Stage::bandpass(300.0, 6000.0), Stage::Scale { alpha: 1.0, beta: 0.0 }];
        let signal = ProcessedSignal::new(raw.clone(), source, (0..channels).collect(), stages).unwrap();
        Arc::new(signal.with_output_way(output))
    };
    use dspk_pipeline::view::{BlockOutput, CacheWay, CachedSource};
    let direct = CachedSource::new(source.clone(), "timing-direct".into()).with_way(CacheWay::SkipUncompressed);
    let direct = build(Arc::new(direct), BlockOutput::Original);
    let taken = build(source.clone(), BlockOutput::Taken);
    let ahead = build(source.clone(), BlockOutput::Original);
    let pieces = build(source.clone(), BlockOutput::Original);
    let len = fs as u64;
    // As the curation view: as many one-second windows as its RAM budget holds (≤ 64)
    let count = ((512usize << 20) / (channels * len as usize * 4)).clamp(2, 64).min(samples / len as usize) as u64;
    let starts: Vec<u64> = (0..count).map(|i| (samples as u64 - len) * i / (count - 1)).collect();
    let all: Vec<usize> = (0..channels).collect();
    // Both inputs give the same samples
    let (mut a, mut b) = (vec![0.0f32; channels * len as usize], vec![0.0f32; channels * len as usize]);
    processed.read(&all, starts[0]..starts[0] + len, &mut a).unwrap();
    frames.read(&all, starts[0]..starts[0] + len, &mut b).unwrap();
    assert!(a == b, "frames and rows give different samples");
    for (name, signal) in [("taken", &taken), ("direct", &direct)] {
        signal.read(&all, starts[0]..starts[0] + len, &mut b).unwrap();
        assert!(a == b, "{name}: different samples");
    }
    ahead.read_ahead(starts[0]..starts[0] + len);
    ahead.read(&all, starts[0]..starts[0] + len, &mut b).unwrap();
    assert!(a == b, "read ahead: different samples");
    let (n, ch) = (len as usize, channels / 2);
    let at = [starts[0] + 5, starts[0] + len / 2];
    let mut cut = Vec::new();
    assert!(pieces.read_pieces(ch, starts[0]..starts[0] + len, &at, 60, &mut cut).unwrap());
    let row = &a[ch * n..(ch + 1) * n];
    let want: Vec<f32> = at.iter().flat_map(|&s| row[(s - starts[0]) as usize..][..60].to_vec()).collect();
    assert_eq!(cut, want, "pieces cut on the device");
    // The recording itself (decode only), then the view layers above it
    let t = Instant::now();
    for &s0 in &starts {
        let mut block = vec![0.0f32; channels * len as usize];
        source.read(&all, s0..s0 + len, &mut block).unwrap();
    }
    println!(
        "{:16} {:>5} windows  {:8.1} ms total  {:6.1} ms per window",
        "source",
        count,
        t.elapsed().as_secs_f64() * 1e3,
        t.elapsed().as_secs_f64() * 1e3 / count as f64
    );
    for (name, signal) in [
        ("raw", &raw),
        ("raw again", &raw),
        ("processed", &processed),
        ("processed again", &processed),
        ("frames", &frames),
        ("frames again", &frames),
        ("cached", &cached),
        ("cached again", &cached),
        ("cached frames", &cached_frames),
        ("direct", &direct),
        ("taken", &taken),
        ("ahead", &ahead),
    ] {
        let t = Instant::now();
        let mut ok = 0;
        let mut first = None;
        for (i, &s0) in starts.iter().enumerate() {
            if name == "ahead"
                && let Some(&next) = starts.get(i + 1)
            {
                signal.read_ahead(next..next + len);
            }
            let mut block = vec![0.0f32; channels * len as usize];
            let w = Instant::now();
            if signal.read(&all, s0..s0 + len, &mut block).is_ok() {
                ok += 1;
            }
            // With DSPK_PREVIEW_TIMING: where a processed window's time goes
            if name.starts_with("processed") && std::env::var_os("DSPK_PREVIEW_TIMING").is_some() {
                let t = concrete.last_timings();
                println!(
                    "    window {:6.1} ms: read {:5.1} upload {:5.1} process {:5.1} readback {:5.1} steps {:?}",
                    w.elapsed().as_secs_f64() * 1e3,
                    t.read,
                    t.upload,
                    t.process,
                    t.readback,
                    t.steps.iter().map(|v| (v * 10.0).round() / 10.0).collect::<Vec<_>>()
                );
            }
            first.get_or_insert(t.elapsed());
        }
        let total = t.elapsed();
        println!(
            "{name:16} {ok}/{count} windows  {:8.1} ms total  {:6.1} ms per window  (first {:6.1} ms)",
            total.as_secs_f64() * 1e3,
            total.as_secs_f64() * 1e3 / count as f64,
            first.unwrap().as_secs_f64() * 1e3
        );
    }
    // What a click costs when windows stay on the device: 20 pieces of 60 samples of one channel
    for name in ["pieces", "pieces again", "pieces, another channel"] {
        let channel = if name == "pieces, another channel" { ch + 1 } else { ch };
        let t = Instant::now();
        for &s0 in &starts {
            let at: Vec<u64> = (0..20).map(|i| s0 + i * (len - 60) / 19).collect();
            assert!(pieces.read_pieces(channel, s0..s0 + len, &at, 60, &mut cut).unwrap());
        }
        println!("{name:24} {count} windows  {:8.1} ms total", t.elapsed().as_secs_f64() * 1e3);
    }
}
