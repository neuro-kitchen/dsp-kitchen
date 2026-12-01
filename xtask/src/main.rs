//! `cargo xtask <command>`: dsp-kitchen's own tasks.
//!
//! | Command | Does |
//! |---|---|
//! | `build [args]` | the one build: the workspace with the profile and features of `kitchen.toml`'s `[build]` |
//! | `test [args] [-- filters]` | the tests of that build (narrow by test name after `--`, never with `-p`) |
//! | `check-layers` | every crate in its layer, dependencies pointing down only (`kitchen.toml`) |
//!
//! The layer check is lucem's (kitchen's decision 0018, amended: a layer may be a folder): a
//! crate may depend on crates in its own layer or below, never above; outside crates a layer
//! forbids (by name prefix) are refused unless allowed; every crate declares the project's
//! licence or the one `kitchen.toml` names for it; an upward dependency that exists is listed as
//! an exception, with why, and an exception that no longer happens fails the check too.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use serde::Deserialize;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().expect("xtask sits in the workspace root").to_path_buf();
    let result = match args.first().map(String::as_str) {
        Some("build") => cargo(&root, "build", &args[1..]),
        Some("test") => cargo(&root, "test", &args[1..]),
        Some("check-layers") => check(&root),
        _ => Err("usage: cargo xtask <build | test [-- <filters>] | check-layers>".into()),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("xtask: {message}");
            ExitCode::FAILURE
        }
    }
}

#[derive(Debug, Deserialize)]
struct Config {
    project: Project,
    #[serde(default)]
    build: Build,
    #[serde(default)]
    layers: Vec<Layer>,
    #[serde(default)]
    rules: Rules,
}

#[derive(Debug, Deserialize)]
struct Project {
    license: String,
    /// Crates under another licence (a sorter's upstream's), with it.
    #[serde(default)]
    licenses: BTreeMap<String, String>,
}

/// The one build: what `cargo xtask build` and `test` pass, so neither rebuilds what the other
/// built.
#[derive(Debug, Default, Deserialize)]
struct Build {
    /// The profile (`validate`).
    #[serde(default)]
    profile: Option<String>,
    /// Crates left out of both (the Python extension: built by maturin).
    #[serde(default)]
    exclude: Vec<String>,
    /// Crates left out of the tests only (a binary with no tests of its own).
    #[serde(default)]
    exclude_tests: Vec<String>,
    /// Features of both (`crate/feature`).
    #[serde(default)]
    features: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct Layer {
    name: String,
    crates: Vec<String>,
    /// Crates from outside the workspace this layer may not depend on (by name prefix).
    #[serde(default)]
    forbid: Vec<String>,
    /// Outside crates allowed although a `forbid` prefix matches them.
    #[serde(default)]
    allow: Vec<String>,
}

#[derive(Debug, Default, Deserialize)]
struct Rules {
    /// Upward dependencies known and scheduled to go: each names why.
    #[serde(default)]
    exceptions: Vec<Exception>,
}

#[derive(Debug, Deserialize)]
struct Exception {
    #[serde(rename = "crate")]
    name: String,
    depends_on: String,
    why: String,
}

#[derive(Deserialize)]
struct Metadata {
    packages: Vec<Package>,
}

#[derive(Deserialize)]
struct Package {
    name: String,
    license: Option<String>,
    dependencies: Vec<Dependency>,
}

#[derive(Deserialize)]
struct Dependency {
    name: String,
    kind: Option<String>,
}

fn config(root: &Path) -> Result<Config, String> {
    let path: PathBuf = root.join("kitchen.toml");
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    toml::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

/// `cargo <verb> --workspace` with the build's profile, exclusions and features, then `extra`.
fn cargo(root: &Path, verb: &str, extra: &[String]) -> Result<(), String> {
    let build = config(root)?.build;
    let mut args = vec![verb.to_string(), "--workspace".to_string()];
    let excluded = build.exclude.iter().chain(if verb == "test" { build.exclude_tests.iter() } else { [].iter() });
    for e in excluded {
        args.extend(["--exclude".to_string(), e.clone()]);
    }
    if let Some(p) = &build.profile {
        args.extend(["--profile".to_string(), p.clone()]);
    }
    if !build.features.is_empty() {
        args.extend(["--features".to_string(), build.features.join(",")]);
    }
    args.extend(extra.iter().cloned());
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".into());
    eprintln!("xtask: cargo {}", args.join(" "));
    let status = Command::new(cargo).args(&args).current_dir(root).status().map_err(|e| format!("cargo: {e}"))?;
    if status.success() { Ok(()) } else { Err(format!("cargo {verb} failed")) }
}

fn check(root: &Path) -> Result<(), String> {
    let config = config(root)?;
    let layer_of = |name: &str| config.layers.iter().position(|l| l.crates.iter().any(|c| c == name));

    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".into());
    let output = Command::new(cargo)
        .args(["metadata", "--format-version", "1", "--no-deps"])
        .current_dir(root)
        .output()
        .map_err(|e| format!("cargo metadata: {e}"))?;
    if !output.status.success() {
        return Err(format!("cargo metadata failed: {}", String::from_utf8_lossy(&output.stderr)));
    }
    let metadata: Metadata = serde_json::from_slice(&output.stdout).map_err(|e| format!("cargo metadata: {e}"))?;
    let workspace: BTreeMap<&str, &Package> = metadata.packages.iter().map(|p| (p.name.as_str(), p)).collect();

    let mut problems = Vec::new();
    let mut used = BTreeSet::new();
    for layer in &config.layers {
        for name in &layer.crates {
            if !workspace.contains_key(name.as_str()) {
                problems
                    .push(format!("kitchen.toml: layer `{}` names `{name}`, which is not a workspace crate", layer.name));
            }
        }
    }
    for package in workspace.values() {
        let Some(own) = layer_of(&package.name) else {
            problems.push(format!("`{}` is in no layer of kitchen.toml: place it", package.name));
            continue;
        };
        let expected = config.project.licenses.get(&package.name).unwrap_or(&config.project.license);
        let declared = package.license.as_deref().unwrap_or("(none)");
        if declared != expected {
            problems.push(format!("`{}` declares licence `{declared}`, kitchen.toml expects `{expected}`", package.name));
        }
        let layer = &config.layers[own];
        for dependency in &package.dependencies {
            if dependency.kind.as_deref() == Some("dev") {
                continue;
            }
            if !workspace.contains_key(dependency.name.as_str()) {
                let forbidden = layer.forbid.iter().any(|p| dependency.name.starts_with(p.as_str()))
                    && !layer.allow.contains(&dependency.name);
                if forbidden {
                    problems.push(format!(
                        "`{}` (layer `{}`) depends on `{}`, which its layer may not reach",
                        package.name, layer.name, dependency.name
                    ));
                }
                continue;
            }
            let Some(theirs) = layer_of(&dependency.name) else { continue };
            if theirs <= own {
                continue;
            }
            if config.rules.exceptions.iter().any(|e| e.name == package.name && e.depends_on == dependency.name) {
                used.insert((package.name.clone(), dependency.name.clone()));
                continue;
            }
            problems.push(format!(
                "`{}` (layer `{}`) depends on `{}` (layer `{}`), a higher layer",
                package.name, layer.name, dependency.name, config.layers[theirs].name
            ));
        }
    }
    for e in &config.rules.exceptions {
        if !used.contains(&(e.name.clone(), e.depends_on.clone())) {
            problems.push(format!(
                "kitchen.toml: the exception `{}` → `{}` no longer happens: remove it",
                e.name, e.depends_on
            ));
        }
    }
    if problems.is_empty() {
        eprintln!("xtask: {} crates, every one in its layer", workspace.len());
        for e in &config.rules.exceptions {
            eprintln!("  known exception: `{}` → `{}` ({})", e.name, e.depends_on, e.why);
        }
        Ok(())
    } else {
        for p in &problems {
            eprintln!("  {p}");
        }
        Err(format!("{} layer rule(s) broken (kitchen.toml)", problems.len()))
    }
}
