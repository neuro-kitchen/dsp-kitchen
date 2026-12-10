//! The playground's band-pass scripts (`playground/06_pipelines/scripts/`) as script nodes: the
//! scipy one (Python) and the Rust one each equal dspk's own `iir` band-pass on the whole
//! recording, edges included (the same zero-phase filter, the same padding at the ends).

use super::*;

/// The Python node needs the repository's `.venv` (NumPy, SciPy, dspk); the Rust node, `rustc`.
#[test]
fn band_pass_scripts_equal_dspks_own_band_pass() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../..");
    let venv = root.join(".venv");
    if !venv.join("bin/python").is_file() {
        eprintln!("skipped: no .venv at the repository's root (uv sync)");
        return;
    }
    let dir = scratch("band_pass_scripts");
    write_input(&dir);
    std::os::unix::fs::symlink(venv.canonicalize().unwrap(), dir.join(".venv")).unwrap();
    for name in ["scipy_bandpass.py", "bandpass.rs"] {
        std::fs::copy(root.join("playground/06_pipelines/scripts").join(name), dir.join(name)).unwrap();
    }
    let execution = format!(r#", "execution": {{"chunk_samples": {CHUNK}}}"#);
    let own = spec(
        r#""band": {"op": "iir", "band": "bandpass", "cutoff": [300.0, 6000.0]},"#,
        r#"[["in", "band"], ["band", "out"]]"#,
        &execution,
    );
    let expected = whole_recording(&own, targets()[0].clone(), false);
    for script in ["scipy_bandpass.py", "bandpass.rs"] {
        let s = spec(
            &format!(r#""band": {{"op": "script", "path": "{script}"}},"#),
            r#"[["in", "band"], ["band", "out"]]"#,
            &execution,
        );
        let report = run(&s, &dir).unwrap();
        assert!(report.windows > 1, "several windows");
        let err = max_rel_err(&read_all(&dir.join("out.bin")), &expected);
        assert!(err < 1e-4, "{script}: worst error {err:e} of the peak");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
