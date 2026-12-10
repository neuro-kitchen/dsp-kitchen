//! The runs of the open recording, shared by both modes: the sortings its view made (the
//! session's list) and the ones found next to the recording on disk (made earlier, by `dspk sort`
//! or elsewhere), each with its curation state. Picking one shows it in Sort and Curate alike.

use std::path::{Path, PathBuf};

use dspk_app_api::data::store::{AppEvent, Store, file_label};
use dspk_app_api::ui::widgets::MenuSelect;
use dspk_session::command::SessionCommand;
use gpui_kit::component::button::ButtonVariants as _;
use gpui_kit::component::input::{Input, InputState};
use gpui_kit::component::{ActiveTheme as _, Icon, Sizable as _, h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    App, Entity, FontWeight, InteractiveElement as _, IntoElement, ParentElement as _, SharedString,
    StatefulInteractiveElement as _, Styled as _, div, px,
};

use crate::{ID, plugin_data, runs_of, sorting_of, state};

/// How far a run's curation is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Curated {
    /// No edits.
    No,
    /// Edits not saved yet.
    Unsaved,
    /// Edits saved with the sorting.
    Saved,
}

impl Curated {
    pub fn badge(self) -> Option<&'static str> {
        match self {
            Curated::No => None,
            Curated::Unsaved => Some("unsaved"),
            Curated::Saved => Some("curated"),
        }
    }
}

/// A run: its sorting, a short name, its curation state.
#[derive(Debug, Clone, PartialEq)]
pub struct Run {
    pub path: PathBuf,
    pub name: String,
    /// The name read back: sorter, part, when.
    pub label: super::run_name::RunName,
    pub curated: Curated,
}

/// The sortings of the open recording (the session's runs, then the ones on disk beside the
/// recording), else the sorting opened on its own.
pub fn runs(store: &Entity<Store>, cx: &App) -> Vec<Run> {
    let s = store.read(cx);
    let mut paths: Vec<PathBuf> = Vec::new();
    if let Some(view) = s.active_view() {
        paths.extend(runs_of(view));
        paths.extend(sorting_of(view));
        #[cfg(not(target_family = "wasm"))]
        paths.extend(on_disk(&view.recording.path));
    }
    let standalone = state(cx).and_then(|st| st.read(cx).standalone_sorting.clone());
    paths.extend(standalone);
    let mut seen = std::collections::HashSet::new();
    paths.retain(|p| seen.insert(p.clone()));
    let stem = s.active_view().map(|v| stem_of(&v.recording.path)).unwrap_or_default();
    let mut runs: Vec<Run> = paths
        .into_iter()
        .map(|path| {
            let name = name_of(&path, &stem);
            Run { label: super::run_name::RunName::parse(&name), name, curated: curated(&path, cx), path }
        })
        .collect();
    // Newest first (unstamped, older runs last)
    runs.sort_by_key(|r| std::cmp::Reverse(r.label.unix));
    runs
}

/// The sortings of `recording`'s project: those `project.dspk.json` lists (wherever the user keeps
/// results), then the `<recording stem>.*.sorting.zarr` folders in `results/` and the older ones
/// beside the recording.
#[cfg(not(target_family = "wasm"))]
fn on_disk(recording: &Path) -> Vec<PathBuf> {
    use kitchen_services::project::ProjectFile;
    let stem = stem_of(recording);
    if stem.is_empty() || recording.parent().is_none() {
        return Vec::new();
    }
    let layout = crate::sort::project(recording);
    let rec = ProjectFile::relative(&layout, recording);
    let mut found: Vec<PathBuf> = ProjectFile::read(&layout)
        .map(|p| {
            p.results
                .iter()
                .filter(|r| r.kind == "sorting" && (r.from.is_empty() || r.from.contains(&rec)))
                .map(|r| ProjectFile::resolve(&layout, &r.path))
                .collect()
        })
        .unwrap_or_default();
    let head = format!("{stem}.");
    for p in layout.results_where(|n| n.starts_with(&head) && n.ends_with(".sorting.zarr")) {
        if !found.contains(&p) {
            found.push(p);
        }
    }
    found.retain(|p| p.is_dir());
    found
}

fn stem_of(recording: &Path) -> String {
    recording.file_stem().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

/// `rec.kilosort4.0-60s.sorting.zarr` → `kilosort4.0-60s` (the recording's name left out).
fn name_of(path: &Path, stem: &str) -> String {
    let n = file_label(path);
    let n = n.trim_end_matches(".sorting.zarr");
    n.strip_prefix(&format!("{stem}.")).unwrap_or(n).to_string()
}

/// From the loaded curation log when there is one, else from the file saved beside it.
fn curated(path: &Path, cx: &App) -> Curated {
    let log = state(cx).and_then(|st| st.read(cx).curations.get(path).map(|l| (l.ops.len(), l.saved)));
    match log {
        Some((0, _)) => Curated::No,
        Some((n, saved)) if saved < n => Curated::Unsaved,
        Some(_) => Curated::Saved,
        #[cfg(not(target_family = "wasm"))]
        None if path.join(dspk_synapse::curation::CURATION_FILE).exists() => Curated::Saved,
        None => Curated::No,
    }
}

/// What Reuse does with a run (Sort: its parameters for the next run).
pub type Reuse = std::rc::Rc<dyn Fn(PathBuf, &mut gpui_kit::Window, &mut App)>;

/// The run shown now (the active view's linked sorting, else the one opened on its own).
pub fn shown(cx: &App) -> Option<PathBuf> {
    state(cx).and_then(|st| st.read(cx).active_sorting_path(cx))
}

/// Shows run `path`: linked to the active view (Explore, Sort and Curate follow) and kept in
/// its runs; without a recording, opened on its own.
pub fn show(store: &Entity<Store>, path: PathBuf, cx: &mut App) {
    match store.read(cx).active_view().cloned() {
        Some(view) => {
            let data = plugin_data(&view, Some(&path), Some(&path));
            let _ = store.update(cx, |s, cx| {
                s.execute(SessionCommand::SetPluginData { view: view.id.clone(), plugin: ID.into(), data }, cx)
            });
        }
        None => {
            if let Some(st) = state(cx) {
                st.update(cx, |s, cx| s.set_standalone_sorting(path, cx));
            }
        }
    }
}

/// How the runs list is ordered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RunOrder {
    #[default]
    Newest,
    Oldest,
    Sorter,
    CuratedFirst,
}

impl RunOrder {
    pub const ALL: [RunOrder; 4] = [RunOrder::Newest, RunOrder::Oldest, RunOrder::Sorter, RunOrder::CuratedFirst];

    pub fn label(self) -> &'static str {
        match self {
            RunOrder::Newest => "Newest",
            RunOrder::Oldest => "Oldest",
            RunOrder::Sorter => "Sorter",
            RunOrder::CuratedFirst => "Curated first",
        }
    }

    /// Orders `runs` (they come newest first).
    pub fn apply(self, runs: &mut [Run]) {
        match self {
            RunOrder::Newest => {}
            RunOrder::Oldest => runs.sort_by_key(|r| r.label.unix.unwrap_or(i64::MAX)),
            RunOrder::Sorter => runs.sort_by(|a, b| a.label.sorter.cmp(&b.label.sorter)),
            RunOrder::CuratedFirst => runs.sort_by_key(|r| match r.curated {
                Curated::Saved => 0,
                Curated::Unsaved => 1,
                Curated::No => 2,
            }),
        }
    }
}

/// The list's search box and order, kept by the view that shows it.
pub struct ListControls {
    pub query: Entity<InputState>,
    pub order: RunOrder,
    pub set_order: std::rc::Rc<dyn Fn(RunOrder, &mut gpui_kit::Window, &mut App)>,
}

/// Whether `run` matches the words typed (each in its name, sorter, part or date).
fn matches(run: &Run, query: &str) -> bool {
    let hay =
        format!("{} {} {} {}", run.name, run.label.title(), run.label.sorter, run.label.when().unwrap_or_default())
            .to_lowercase();
    query.split_whitespace().all(|w| hay.contains(&w.to_lowercase()))
}

/// The line under a run's title: when, and its parameters (`3 changed`, `defaults`), or
/// `before run ids` for a run made before runs kept a record.
fn subtitle(run: &Run) -> String {
    let when = run.label.when().unwrap_or_else(|| "earlier".into());
    match crate::run_record::changed(&run.path) {
        Some(c) if c.is_empty() => format!("{when} · defaults"),
        Some(c) => format!("{when} · {} changed", c.len()),
        None => format!("{when} · before run ids"),
    }
}

/// The runs as a list (Sort's Runs tab), under Today and Earlier, searched and ordered by
/// `controls`: each with its sorter and part, when it ran and what it changed, its curation
/// (curated green, unsaved amber); click one to show it. On the row shown or under the pointer:
/// `{ }` (its record in Code) and, with `reuse`, Reuse (its sorter and changed parameters for
/// the next run).
pub fn list(
    store: &Entity<Store>,
    reuse: Option<Reuse>,
    controls: Option<&ListControls>,
    cx: &mut App,
) -> impl IntoElement + use<> {
    let t = cx.theme();
    let (muted, accent, success, warning) = (t.muted_foreground, t.accent, t.success, t.warning);
    let shown = shown(cx);
    let all = runs(store, cx);
    let query = controls.map(|c| c.query.read(cx).value().to_string()).unwrap_or_default();
    let mut runs: Vec<Run> = all.iter().filter(|r| matches(r, &query)).cloned().collect();
    let order = controls.map_or(RunOrder::Newest, |c| c.order);
    order.apply(&mut runs);
    let row = |i: usize, run: &Run| {
        let on = shown.as_ref() == Some(&run.path);
        let (store, path) = (store.clone(), run.path.clone());
        let full = run.name.clone();
        let has_record = crate::run_record::read(&run.path).is_some();
        let group: SharedString = format!("spikes-run-row-{i}").into();
        let actions = h_flex()
            .flex_none()
            .gap_0p5()
            .when(!on, |d| d.invisible().group_hover(group.clone(), |s| s.visible()))
            .when(has_record, |d| {
                let (store, doc) = (store.clone(), format!("runs/{}.json", run.name));
                d.child(
                    gpui_kit::component::button::Button::new(("spikes-run-code", i))
                        .xsmall()
                        .ghost()
                        .label("{ }")
                        .tooltip("Its record in Code (dspk-run.json)")
                        .on_click(move |_, _, cx| {
                            cx.stop_propagation();
                            let doc = doc.clone();
                            store.update(cx, |_, cx| cx.emit(AppEvent::OpenInCode(doc)));
                        }),
                )
            })
            .children(reuse.clone().filter(|_| has_record).map(|reuse| {
                let p = run.path.clone();
                gpui_kit::component::button::Button::new(("spikes-run-reuse", i))
                    .xsmall()
                    .ghost()
                    .icon(Icon::new(gpui_kit::assets::IconName::RotateCcw))
                    .tooltip("Reuse: its sorter and changed parameters for the next run")
                    .on_click(move |_, window, cx| {
                        cx.stop_propagation();
                        reuse(p.clone(), window, cx)
                    })
            }));
        let badge = run.curated.badge().map(|b| {
            let tone = if run.curated == Curated::Saved { success } else { warning };
            div()
                .flex_none()
                .px_1p5()
                .rounded_full()
                .border_1()
                .border_color(tone.opacity(0.5))
                .bg(tone.opacity(0.1))
                .text_xs()
                .text_color(tone)
                .child(b)
        });
        h_flex()
            .id(("spikes-run", i))
            .group(group)
            .min_h(px(40.))
            .px_2()
            .py_1()
            .gap_2()
            .rounded_md()
            .cursor_pointer()
            .when(on, |d| d.bg(accent))
            .child(Icon::new(gpui_kit::assets::IconName::Activity).xsmall().text_color(muted))
            .child(
                v_flex()
                    .flex_1()
                    .min_w_0()
                    .child(div().truncate().text_sm().child(run.label.title()))
                    .child(div().truncate().text_xs().text_color(muted).child(subtitle(run))),
            )
            .children(badge)
            .child(actions)
            .tooltip(move |w, cx| gpui_kit::component::tooltip::Tooltip::new(full.clone()).build(w, cx))
            .on_click(move |_, _, cx| show(&store, path.clone(), cx))
    };
    let heading =
        |t: &'static str| div().px_1().pt_2().text_xs().font_weight(FontWeight::SEMIBOLD).text_color(muted).child(t);
    let today: Vec<_> =
        runs.iter().enumerate().filter(|(_, r)| r.label.unix.is_some_and(kitchen_ui::when::is_today)).collect();
    let earlier: Vec<_> =
        runs.iter().enumerate().filter(|(_, r)| !r.label.unix.is_some_and(kitchen_ui::when::is_today)).collect();
    let bar = controls.map(|c| {
        let set = c.set_order.clone();
        h_flex()
            .gap_2()
            .pb_1()
            .child(div().flex_1().min_w_0().child(Input::new(&c.query).small().cleanable(true)))
            .child(MenuSelect::new(
                "spikes-runs-order",
                RunOrder::ALL.iter().map(|o| SharedString::from(o.label())).collect(),
                RunOrder::ALL.iter().position(|o| *o == c.order),
                move |i, window, cx| set(RunOrder::ALL[i], window, cx),
            ))
    });
    v_flex()
        .id("spikes-runs")
        .size_full()
        .overflow_y_scroll()
        .p_3()
        .gap_0p5()
        .children(bar.filter(|_| !all.is_empty()))
        .when(all.is_empty(), |d| {
            d.child(div().px_1().text_xs().text_color(muted).child("None yet: Run on the left. Each run is kept here."))
        })
        .when(!all.is_empty() && runs.is_empty(), |d| {
            d.child(div().px_1().text_xs().text_color(muted).child("No run matches."))
        })
        .when(!today.is_empty(), |d| d.child(heading("TODAY")).children(today.iter().map(|(i, r)| row(*i, r))))
        .when(!earlier.is_empty(), |d| d.child(heading("EARLIER")).children(earlier.iter().map(|(i, r)| row(*i, r))))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_are_searched_and_ordered() {
        let run = |name: &str, unix: Option<i64>, curated| Run {
            path: PathBuf::from(format!("/d/rec.{name}.sorting.zarr")),
            name: name.to_string(),
            label: crate::spikes::run_name::RunName { unix, ..crate::spikes::run_name::RunName::parse(name) },
            curated,
        };
        let mut runs = vec![
            run("kilosort4.0-60s", Some(20), Curated::No),
            run("mountainsort5", Some(10), Curated::Saved),
            run("kilosort4", None, Curated::Unsaved),
        ];
        assert!(matches(&runs[0], "kilo 0-60"));
        assert!(!matches(&runs[1], "kilo"));
        RunOrder::Oldest.apply(&mut runs);
        assert_eq!(
            runs.iter().map(|r| r.name.as_str()).collect::<Vec<_>>(),
            ["mountainsort5", "kilosort4.0-60s", "kilosort4"]
        );
        RunOrder::CuratedFirst.apply(&mut runs);
        assert_eq!(runs[0].curated, Curated::Saved);
        assert_eq!(runs[1].curated, Curated::Unsaved);
    }

    #[test]
    fn a_run_is_named_without_its_recording() {
        let p = Path::new("/d/rec.imec0.kilosort4.0-60s.sorting.zarr");
        assert_eq!(name_of(p, "rec.imec0"), "kilosort4.0-60s");
        assert_eq!(name_of(Path::new("/d/other.sorting.zarr"), "rec"), "other");
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn runs_next_to_the_recording_are_found() {
        let dir = std::env::temp_dir().join(format!("spikes_runs_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        for d in ["rec.kilosort4.sorting.zarr", "rec.ms5.0-60s.sorting.zarr", "other.ms5.sorting.zarr", "rec.dspk.zarr"]
        {
            std::fs::create_dir_all(dir.join(d)).unwrap();
        }
        let found: Vec<String> = on_disk(&dir.join("rec.bin")).iter().map(|p| file_label(p)).collect();
        assert_eq!(found, ["rec.kilosort4.sorting.zarr", "rec.ms5.0-60s.sorting.zarr"]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
