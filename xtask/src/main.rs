//! `cargo xtask <command>`: dsp-kitchen's own tasks.
//!
//! | Command | Does |
//! |---|---|
//! | `build [args]` | the one build: the workspace with the profile and features of `kitchen.toml`'s `[build]` |
//! | `test [args] [-- filters]` | the tests of that build (narrow by test name after `--`, never with `-p`) |
//! | `check-layers` | every crate in its place, dependencies by the layout's rules (`kitchen.toml`) |
//!
//! The layout check (plan 52, after lucem's layer check): where a crate sits follows from its
//! folder (`packages/<package>/<part>/`, `apps/<app>/`, `apps/<app>/plugins/`, `tools/`), and the
//! folder says what it may depend on: packages on packages (earlier packages, earlier parts),
//! apps on packages and their own crates, a plugin on its own app's `api/` only, tools on packages
//! only. Every crate declares the project's licence or the one `kitchen.toml` names for it; a
//! dependency against the rules that exists is listed as an exception, with why, and an exception
//! that no longer happens fails the check too.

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
        Some("clippy") => cargo(&root, "clippy", &args[1..]),
        Some("check-layers") => check(&root),
        Some("check-lines") => check_lines(&root),
        _ => Err("usage: cargo xtask <build | test [-- <filters>] | clippy | check-layers | check-lines>".into()),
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
    layout: Layout,
    #[serde(default)]
    places: BTreeMap<String, Place>,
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

fn config(root: &Path) -> Result<Config, String> {
    let path: PathBuf = root.join("kitchen.toml");
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    toml::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

/// `cargo <verb> --workspace` with the build's profile, exclusions and features, then `extra`.
fn cargo(root: &Path, verb: &str, extra: &[String]) -> Result<(), String> {
    let build = config(root)?.build;
    let has_package = extra.iter().any(|a| a == "-p" || a == "--package");
    let mut args = vec![verb.to_string()];
    if !has_package {
        args.push("--workspace".to_string());
        let excluded = build.exclude.iter().chain(if verb == "test" { build.exclude_tests.iter() } else { [].iter() });
        for e in excluded {
            args.extend(["--exclude".to_string(), e.clone()]);
        }
    }
    if let Some(p) = &build.profile {
        args.extend(["--profile".to_string(), p.clone()]);
    }
    if !has_package && !build.features.is_empty() {
        args.extend(["--features".to_string(), build.features.join(",")]);
    }
    args.extend(extra.iter().cloned());
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".into());
    eprintln!("xtask: cargo {}", args.join(" "));
    let status = Command::new(cargo).args(&args).current_dir(root).status().map_err(|e| format!("cargo: {e}"))?;
    if status.success() { Ok(()) } else { Err(format!("cargo {verb} failed")) }
}

#[derive(Debug, Default, Deserialize)]
struct Layout {
    /// The packages, lowest first: a package sees itself and the ones before it.
    packages: Vec<String>,
    /// The parts of a package, lowest first: a part sees itself and the ones before it.
    parts: Vec<String>,
}

/// Outside crates a place may not depend on (by name prefix), unless allowed.
#[derive(Debug, Default, Deserialize)]
struct Place {
    #[serde(default)]
    forbid: Vec<String>,
    #[serde(default)]
    allow: Vec<String>,
}

#[derive(Debug, Default, Deserialize)]
struct Rules {
    /// Dependencies against the rules, known and scheduled to go: each names why.
    #[serde(default)]
    exceptions: Vec<Exception>,
    /// Maximum lines per Rust source file (default 1000).
    #[serde(default)]
    max_file_lines: Option<usize>,
    /// Pre-existing files over `max_file_lines`.
    #[serde(default)]
    line_exceptions: Vec<String>,
}

fn check_lines(root: &Path) -> Result<(), String> {
    let cfg = config(root)?;
    let max_lines = cfg.rules.max_file_lines.unwrap_or(1000);
    let allowed: BTreeSet<&str> = cfg.rules.line_exceptions.iter().map(String::as_str).collect();
    let mut used = BTreeSet::new();
    let mut problems = Vec::new();
    let mut checked = 0usize;
    for dir in ["packages", "apps", "tools", "xtask"] {
        let base = root.join(dir);
        if base.is_dir() {
            walk_rs(&base, root, max_lines, &allowed, &mut used, &mut problems, &mut checked)?;
        }
    }
    for path in &cfg.rules.line_exceptions {
        if !used.contains(path.as_str()) {
            problems.push(format!("kitchen.toml: line exception `{path}` is now under {max_lines} lines: remove it"));
        }
    }
    if problems.is_empty() {
        eprintln!("xtask: {checked} Rust files checked (max {max_lines} lines, {} known exception(s))", used.len());
        Ok(())
    } else {
        for p in &problems {
            eprintln!("  {p}");
        }
        Err(format!("{} file-size rule(s) broken (max {max_lines} lines)", problems.len()))
    }
}

fn walk_rs(
    dir: &Path,
    root: &Path,
    max_lines: usize,
    allowed: &BTreeSet<&str>,
    used: &mut BTreeSet<String>,
    problems: &mut Vec<String>,
    checked: &mut usize,
) -> Result<(), String> {
    for entry in std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))? {
        let path = entry.map_err(|e| e.to_string())?.path();
        if path.is_dir() {
            if path.file_name().is_some_and(|n| n == "target" || n == ".git") {
                continue;
            }
            walk_rs(&path, root, max_lines, allowed, used, problems, checked)?;
        } else if path.extension().is_some_and(|e| e == "rs") {
            *checked += 1;
            let count = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?.lines().count();
            if count >= max_lines {
                let rel = path.strip_prefix(root).unwrap_or(&path).to_string_lossy().replace('\\', "/");
                if allowed.contains(rel.as_str()) {
                    used.insert(rel);
                } else {
                    problems.push(format!("`{rel}` has {count} lines (limit {max_lines}): split into modules"));
                }
            }
        }
    }
    Ok(())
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
    manifest_path: PathBuf,
    dependencies: Vec<Dependency>,
}

#[derive(Deserialize)]
struct Dependency {
    name: String,
    kind: Option<String>,
}

/// Where a crate sits, read from its folder.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Home {
    /// `packages/<package>/<part>/…`, as indices into `[layout]`.
    Package { package: usize, part: usize },
    /// `apps/<app>/…`; `plugin` under `apps/<app>/plugins/`, `api` under `apps/<app>/api/`.
    App { app: String, plugin: bool, api: bool },
    /// `tools/…`
    Tool,
    /// `benchmarks/…`, `xtask/`: never published, no rule.
    Free,
}

impl Home {
    fn place<'a>(&self, layout: &'a Layout) -> &'a str {
        match self {
            Home::Package { part, .. } => &layout.parts[*part],
            Home::App { .. } => "apps",
            Home::Tool => "tools",
            Home::Free => "free",
        }
    }
}

fn home_of(layout: &Layout, root: &Path, package: &Package) -> Result<Home, String> {
    let dir = package.manifest_path.parent().unwrap_or(root);
    let rel = dir.strip_prefix(root).map_err(|_| format!("`{}` is outside the workspace", package.name))?;
    let parts: Vec<&str> = rel.iter().filter_map(|p| p.to_str()).collect();
    let bad =
        || format!("`{}` sits in `{}`, which is no place of kitchen.toml's [layout]", package.name, rel.display());
    match parts.as_slice() {
        ["packages", pkg, part, ..] => {
            let package = layout.packages.iter().position(|p| p == pkg).ok_or_else(bad)?;
            let part = layout.parts.iter().position(|p| p == part).ok_or_else(bad)?;
            Ok(Home::Package { package, part })
        }
        ["apps", app, rest @ ..] => Ok(Home::App {
            app: app.to_string(),
            plugin: rest.first() == Some(&"plugins"),
            api: rest.first() == Some(&"api"),
        }),
        ["tools", ..] => Ok(Home::Tool),
        ["benchmarks", ..] | ["xtask"] => Ok(Home::Free),
        _ => Err(bad()),
    }
}

/// Whether a crate at `from` may depend on one at `to` (rules 1–4 of kitchen.toml).
fn may_depend(from: &Home, to: &Home) -> bool {
    match (from, to) {
        (Home::Free, _) => true,
        (_, Home::Free) => false,
        (Home::Package { package: a, part: p }, Home::Package { package: b, part: q }) => b < a || (a == b && q <= p),
        (Home::Package { .. }, _) => false,
        (Home::App { app: a, plugin, .. }, Home::App { app: b, api, .. }) => a == b && (!plugin || *api),
        (Home::App { .. }, Home::Package { .. }) => true,
        (Home::App { .. }, Home::Tool) => false,
        (Home::Tool, Home::Package { .. }) => true,
        (Home::Tool, _) => false,
    }
}

fn check(root: &Path) -> Result<(), String> {
    let config = config(root)?;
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
    let root = root.canonicalize().map_err(|e| format!("{}: {e}", root.display()))?;

    let mut problems = Vec::new();
    let mut homes: BTreeMap<&str, Home> = BTreeMap::new();
    for package in &metadata.packages {
        match home_of(&config.layout, &root, package) {
            Ok(home) => {
                homes.insert(package.name.as_str(), home);
            }
            Err(e) => problems.push(e),
        }
    }

    let mut used = BTreeSet::new();
    for package in &metadata.packages {
        let Some(home) = homes.get(package.name.as_str()) else { continue };
        let expected = config.project.licenses.get(&package.name).unwrap_or(&config.project.license);
        let declared = package.license.as_deref().unwrap_or("(none)");
        if declared != expected {
            problems
                .push(format!("`{}` declares licence `{declared}`, kitchen.toml expects `{expected}`", package.name));
        }
        let place = home.place(&config.layout);
        for dependency in &package.dependencies {
            if dependency.kind.as_deref() == Some("dev") {
                continue;
            }
            let Some(theirs) = homes.get(dependency.name.as_str()) else {
                if let Some(rules) = config.places.get(place) {
                    let forbidden = rules.forbid.iter().any(|p| dependency.name.starts_with(p.as_str()))
                        && !rules.allow.contains(&dependency.name);
                    if forbidden {
                        problems.push(format!(
                            "`{}` ({place}) depends on `{}`, which {place} may not reach",
                            package.name, dependency.name
                        ));
                    }
                }
                continue;
            };
            if may_depend(home, theirs) {
                continue;
            }
            if config.rules.exceptions.iter().any(|e| e.name == package.name && e.depends_on == dependency.name) {
                used.insert((package.name.clone(), dependency.name.clone()));
                continue;
            }
            problems.push(format!(
                "`{}` ({place}) depends on `{}` ({}), against the layout's rules",
                package.name,
                dependency.name,
                theirs.place(&config.layout)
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
        eprintln!("xtask: {} crates, every one in its place", homes.len());
        for e in &config.rules.exceptions {
            eprintln!("  known exception: `{}` → `{}` ({})", e.name, e.depends_on, e.why);
        }
        Ok(())
    } else {
        for p in &problems {
            eprintln!("  {p}");
        }
        Err(format!("{} layout rule(s) broken (kitchen.toml)", problems.len()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pkg(package: usize, part: usize) -> Home {
        Home::Package { package, part }
    }
    fn app(name: &str, plugin: bool, api: bool) -> Home {
        Home::App { app: name.into(), plugin, api }
    }

    #[test]
    fn layout_rules() {
        // packages: earlier packages, earlier or same parts
        assert!(may_depend(&pkg(1, 0), &pkg(0, 0)), "synapse lib sees dspk lib");
        assert!(!may_depend(&pkg(0, 0), &pkg(1, 0)), "dspk never sees synapse");
        assert!(may_depend(&pkg(0, 2), &pkg(0, 0)), "domain sees lib");
        assert!(!may_depend(&pkg(0, 0), &pkg(0, 2)), "lib never sees domain");
        assert!(!may_depend(&pkg(0, 0), &app("desktop", false, false)), "a package never knows an app");
        // apps
        assert!(may_depend(&app("desktop", false, false), &pkg(1, 0)));
        assert!(
            may_depend(&app("desktop", false, false), &app("desktop", true, false)),
            "the app's main links its plugins"
        );
        assert!(!may_depend(&app("desktop", false, false), &app("live", false, false)), "an app never sees another");
        assert!(may_depend(&app("desktop", true, false), &app("desktop", false, true)), "a plugin sees its app's api");
        assert!(!may_depend(&app("desktop", true, false), &app("desktop", false, false)), "and nothing else of it");
        // tools
        assert!(may_depend(&Home::Tool, &pkg(1, 1)));
        assert!(!may_depend(&Home::Tool, &app("cli", false, false)));
        assert!(!may_depend(&app("desktop", false, false), &Home::Tool), "tools are programs, never linked");
    }
}
