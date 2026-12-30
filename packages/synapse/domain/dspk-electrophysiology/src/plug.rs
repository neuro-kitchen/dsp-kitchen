//! Spike sorting as a part of dspk's core ([`Synapse`]): the document `curation`, the calls
//! `curation.*` and `sorting.*` (a sort is a run like any other), the neural recording formats, and
//! which recording a sorting was made from.
//!
//! ```ignore
//! let synapse = Arc::new(Synapse::default());
//! let core = dspk_core::Core::new(&folder, vec![synapse.clone()])?;
//! // A program that draws reads what is open directly
//! let sorting = synapse.curations().get(&path).map(|open| open.now().sorting());
//! ```

use std::path::{Path, PathBuf};
use std::sync::Arc;

use dspk_core::{Asked, Plug, Recordings, on_the_gpu};
use dspk_ops::base::RecordingSource;
use dspk_synapse::curation::CURATION_FILE;
use kitchen_client::{AppRun, Kind, Method, Reply, RuntimeError};
use kitchen_contract::{Format, Type};
use kitchen_services::project::ProjectFile;
use serde_json::{Value, json};

use crate::curation::document::KIND;
use crate::curation::methods::Host;
use crate::curation::open::Curations;
use crate::sorting::calls::{self, Installed, Programs};
use crate::sorting::{names, record};

/// The type of a sorting.
pub const SORTING: &str = "dspk:sorting";

/// The calls that may read the recording, on the device.
const READ_SIGNAL: [&str; 3] = ["curation.views", "curation.channel", "curation.split"];

/// Spike sorting's part of the core. Its clones share the open curations.
#[derive(Clone)]
pub struct Synapse {
    curations: Curations,
    programs: Arc<dyn Programs>,
}

impl Default for Synapse {
    fn default() -> Self {
        Self::with_programs(Arc::new(Installed))
    }
}

impl Synapse {
    /// With other sorter programs than those installed here.
    pub fn with_programs(programs: Arc<dyn Programs>) -> Self {
        Self { curations: Curations::default(), programs }
    }

    /// The curations open now, for the program that draws them.
    pub fn curations(&self) -> &Curations {
        &self.curations
    }
}

impl Plug for Synapse {
    fn kinds(&self) -> Vec<Arc<dyn Kind>> {
        vec![Arc::new(self.curations.kind())]
    }

    fn methods(&self) -> Vec<Method> {
        self.curations.methods().into_iter().chain(calls::methods()).collect()
    }

    fn start(&self, asked: &Asked, method: &str, body: Value) -> Reply<AppRun> {
        match method {
            calls::START => calls::start(asked, &*self.programs, body),
            _ => Err(RuntimeError::NotFound(format!("no call {method} that starts a run (see `methods`)"))),
        }
    }

    fn call(&self, asked: &Asked, method: &str, body: Value) -> Reply<Value> {
        // The sorting's own first: they are told by their names
        if method.starts_with("sorting.")
            && let Some(answer) = calls::call(asked, &self.curations, &*self.programs, method, body.clone())
        {
            return answer;
        }
        let answer = || self.curations.call(method, body, &Here(asked));
        if READ_SIGNAL.contains(&method) { on_the_gpu(answer) } else { answer() }
    }

    fn formats(&self) -> &'static [&'static dyn dspk::io::Format] {
        dspk_synapse::io::formats()
    }

    fn types(&self) -> Vec<Type> {
        vec![Type::new(SORTING)]
    }

    fn source(&self, path: &Path) -> Option<(Type, Format)> {
        calls::is_sorting(path).then(|| (Type::new(SORTING), Format("zarr".into())))
    }

    fn made_from(&self, path: &Path, folder: &Path, recordings: &Recordings) -> Option<PathBuf> {
        // Of those there, the first one of the folder, as a client's `curation.views` finds it
        let mut named = recordings_named(path).into_iter().filter_map(|(named, _)| named.canonicalize().ok());
        named.find(|named| named.starts_with(folder) && recordings.format(named).is_ok())
    }

    fn describe(&self, path: &Path) -> Reply<Value> {
        let recording = record::recording(path);
        Ok(json!({
            "type": SORTING,
            "format": "zarr",
            "sorter": record::sorter(path),
            "recording": recording.as_deref().and_then(Path::file_name).map(|n| n.to_string_lossy()),
            "curated": path.join(CURATION_FILE).is_file(),
            "document": KIND,
        }))
    }
}

/// The core, as a curation's calls see it.
struct Here<'a>(&'a Asked<'a>);

impl Host for Here<'_> {
    fn resolve(&self, path: &str) -> Reply<PathBuf> {
        self.0.path(Path::new(path))
    }

    fn document(&self, doc: &str) -> Reply<PathBuf> {
        self.0.document(doc)
    }

    fn recording(&self, sorting: &Path, processing: &[String]) -> Reply<Arc<dyn RecordingSource>> {
        let (path, source) = recording_of(sorting, self.0)?;
        self.read(&path, &source, processing)
    }

    fn named_recording(&self, path: &str, source: &str, processing: &[String]) -> Reply<Arc<dyn RecordingSource>> {
        self.read(&self.0.path(Path::new(path))?, source, processing)
    }
}

impl Here<'_> {
    /// Processed when that keeps every channel. A chain that remaps channels would renumber the
    /// units', so then as stored (as `dspk serve` does).
    fn read(&self, path: &Path, source: &str, processing: &[String]) -> Reply<Arc<dyn RecordingSource>> {
        let recordings = self.0.recordings;
        let stored = recordings.stored(path, source)?;
        if processing.is_empty() {
            return Ok(stored);
        }
        let processed = recordings.processed(path, source, processing)?;
        let same = processed.info().channel_count() == stored.info().channel_count();
        Ok(if same { processed } else { stored })
    }
}

/// The files `sorting` may have been made from, those that are there, and which of their signals
/// (`""`: its default), the surest first: the one its record names, the one the project's file
/// names, those it is named after, in the project's folder or beside it.
fn recordings_named(sorting: &Path) -> Vec<(PathBuf, String)> {
    let project = names::project(sorting);
    let mut named = Vec::new();
    if let Some(recorded) = record::recording(sorting) {
        let source = record::source(sorting).unwrap_or_default();
        // The project moved with its recording: by its name there
        let moved = recorded.file_name().map(|name| project.root.join(name));
        named.push((ProjectFile::resolve(&project, &recorded), source.clone()));
        named.extend(moved.map(|path| (path, source)));
    }
    if let Some(file) = ProjectFile::read(&project) {
        let made = file.results.iter().filter(|r| ProjectFile::resolve(&project, &r.path) == sorting);
        named.extend(made.flat_map(|r| &r.from).map(|f| (ProjectFile::resolve(&project, f), String::new())));
    }
    named.extend(named_like(sorting, &project.root).into_iter().map(|path| (path, String::new())));
    named.retain(|(path, _)| path.exists());
    named
}

/// The recording `sorting` was made from, and which of its signals: the first of
/// [`recordings_named`]. One that whoever asks may not name is not read.
fn recording_of(sorting: &Path, asked: &Asked) -> Reply<(PathBuf, String)> {
    let mut refused = None;
    for (path, source) in recordings_named(sorting) {
        match asked.path(&path) {
            Ok(path) if asked.recordings.format(&path).is_ok() => return Ok((path, source)),
            Ok(_) => {}
            Err(e) => refused = Some(e),
        }
    }
    Err(refused.unwrap_or_else(|| {
        RuntimeError::NotFound(format!(
            "the recording of {} is not here: put it in the project's folder. The calls that read no signal \
             (curation.units, curation.unit) need none",
            sorting.file_name().unwrap_or_default().to_string_lossy()
        ))
    }))
}

/// The files in `root` and beside `sorting` that it is named after, the longest name first.
fn named_like(sorting: &Path, root: &Path) -> Vec<PathBuf> {
    let name = sorting.file_name().unwrap_or_default().to_string_lossy().into_owned();
    let mut found = Vec::new();
    for dir in [Some(root), sorting.parent()].into_iter().flatten() {
        let Ok(entries) = std::fs::read_dir(dir) else { continue };
        for path in entries.flatten().map(|e| e.path()) {
            let stem = names::stem_of(&path);
            let named = name.strip_prefix(stem.as_str()).is_some_and(|rest| rest.starts_with('.'));
            if named && path != sorting && !path.to_string_lossy().ends_with(".sorting.zarr") {
                found.push((stem.len(), path));
            }
        }
    }
    found.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    found.into_iter().map(|(_, path)| path).collect()
}

#[cfg(test)]
mod tests {
    use dspk::io::write_raw;
    use dspk_core::Core;
    use dspk_ops::base::{MemoryOrder, SampleFormat};
    use kitchen_client::{Answer, Caller, Request, Runtime as _};

    use super::*;
    use crate::curation::testing::{ana, edits, recording, write_sorting};

    /// A project: `rec.bin`, and in `results/` a sorting of it that says nothing of it.
    struct Project(PathBuf);

    impl Project {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("dspk_plug_{name}_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(dir.join("results")).unwrap();
            write_recording(&dir.join("rec.bin"));
            write_sorting(&dir.join("results/rec.test.sorting.zarr"), 0);
            Self(dir.canonicalize().unwrap())
        }

        fn sorting(&self) -> PathBuf {
            self.0.join("results/rec.test.sorting.zarr")
        }
    }

    impl Drop for Project {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn write_recording(path: &Path) {
        let source = recording();
        write_raw(&*source, path, SampleFormat::F32, MemoryOrder::ChannelMajor, 1.0, 10_000, |_, _| {}).unwrap();
    }

    fn call(core: &Core, caller: &Caller, method: &str, body: Value) -> Reply<Value> {
        match core.local().call_from_client(caller, Request::AppCall { method: method.into(), body })? {
            Answer::AppAnswer { body } => Ok(body),
            other => panic!("not an answer: {other:?}"),
        }
    }

    #[test]
    fn a_curation_is_opened_edited_and_read_through_the_core() {
        let project = Project::new("curation");
        let synapse = Synapse::default();
        let core = Core::new(&project.0, vec![Arc::new(synapse.clone())]).unwrap();
        let (runtime, ana) = (core.local(), ana());
        let Answer::Sources { sources } = runtime.call(&ana, Request::Sources).unwrap() else { panic!("no sources") };
        let found: Vec<_> = sources.iter().map(|s| (s.path.as_str(), s.ty.as_str())).collect();
        assert_eq!(found, [("rec.bin", "signal"), ("results/rec.test.sorting.zarr", SORTING)]);

        let doc = runtime.open_doc(&ana, KIND, "results/rec.test.sorting.zarr").unwrap().info.doc;
        let (_, made) = runtime.apply_edits(&ana, &doc, edits(r#"{"op": "merge", "units": [0, 1]}"#), None).unwrap();
        assert_eq!(made, [json!({ "unit": 3 })]);
        let unit = call(&core, &ana, "curation.unit", json!({ "doc": doc, "unit": 3 })).unwrap();
        assert_eq!((&unit["row"]["spikes"], &unit["merged_from"]), (&json!(14), &json!([0, 1])), "{unit}");
        // The program that draws sees the same, with no JSON
        assert_eq!(synapse.curations().paths(), [project.sorting()]);
    }

    #[test]
    fn a_sortings_recording_is_found() {
        let project = Project::new("recording");
        let core = Core::new(&project.0, vec![Arc::new(Synapse::default())]).unwrap();
        let caller = ana();
        let found = |reach| recording_of(&project.sorting(), &core.asked(&caller, reach));
        use kitchen_client::Reach::{Clients, Everything};
        assert_eq!(found(Clients).unwrap(), (project.0.join("rec.bin"), String::new()), "by its name");

        // The project's file says which, whatever the names
        write_recording(&project.0.join("other.bin"));
        let result = json!({ "path": "results/rec.test.sorting.zarr", "kind": "sorting", "from": ["other.bin"] });
        let file = json!({ "kitchen_project": 1, "name": "p", "results": [result] });
        std::fs::write(project.0.join("project.dspk.json"), file.to_string()).unwrap();
        assert_eq!(found(Clients).unwrap().0, project.0.join("other.bin"));

        // The run's record before all; a client is not led out of the folder by it
        let outside = Project::new("outside");
        let record = json!({ "recording": { "path": outside.0.join("rec.bin"), "source": "main" } });
        std::fs::write(project.sorting().join(record::FILE), record.to_string()).unwrap();
        assert_eq!(found(Everything).unwrap(), (outside.0.join("rec.bin"), "main".into()));
        assert_eq!(found(Clients).unwrap(), (project.0.join("rec.bin"), "main".into()), "the one of its name here");
        std::fs::remove_file(project.0.join("rec.bin")).unwrap();
        std::fs::remove_file(project.0.join("project.dspk.json")).unwrap();
        assert!(matches!(found(Clients), Err(RuntimeError::Forbidden(_))));
        std::fs::remove_file(project.sorting().join(record::FILE)).unwrap();
        assert!(matches!(found(Clients), Err(RuntimeError::NotFound(_))));
    }

    /// What is released of them, in `api.lock.json`.
    #[test]
    fn the_plugs_calls_only_grow() {
        let (file, synapse) = (Path::new(env!("CARGO_MANIFEST_DIR")).join("api.lock.json"), Synapse::default());
        let kinds: Vec<_> = synapse.kinds().iter().map(|kind| kind.describe()).collect();
        dspk_core::api_lock::holds(&file, &synapse.methods(), &kinds);
    }

    /// A server of one recording: a client may name it and its sortings, and nothing beside them.
    #[test]
    fn clients_of_one_recording_name_it_and_its_sortings_only() {
        let project = Project::new("shared");
        write_recording(&project.0.join("other.bin"));
        write_sorting(&project.0.join("results/other.test.sorting.zarr"), 0);
        let core = Core::new(&project.0, vec![Arc::new(Synapse::default())]).unwrap();
        core.share_only(Path::new("rec.bin")).unwrap();
        let (runtime, ana) = (core.local(), ana());
        let ask = |request: Request| runtime.call_from_client(&ana, request);
        let sources = || {
            let Answer::Sources { sources } = ask(Request::Sources).unwrap() else { panic!("no sources") };
            sources.into_iter().map(|s| s.path).collect::<Vec<_>>()
        };
        let listed = || {
            let list = call(&core, &ana, calls::LIST, json!({})).unwrap();
            list["sortings"].as_array().unwrap().iter().map(|s| s["path"].clone()).collect::<Vec<_>>()
        };
        let (ours, theirs) = ("results/rec.test.sorting.zarr", "results/other.test.sorting.zarr");
        assert_eq!((sources(), listed()), (vec!["rec.bin".into(), ours.into()], vec![json!(ours)]));

        let forbidden = |answer: Reply<Answer>| matches!(answer, Err(RuntimeError::Forbidden(_)));
        let open = |kind: &str, path: &str| ask(Request::DocOpen { kind: kind.into(), path: path.into() });
        let describe = |path: &str| ask(Request::SourceDescribe { path: path.into() });
        assert!(describe("rec.bin").is_ok() && describe(ours).is_ok());
        assert!(forbidden(describe("other.bin")) && forbidden(describe(theirs)));
        let (start, size) = (vec![0, 0], vec![1, 1]);
        let (path, array, compression) = ("other.bin".to_string(), String::new(), String::new());
        assert!(forbidden(ask(Request::SourceRange { path, array, start, size, compression })));
        assert!(open(KIND, ours).is_ok());
        assert!(forbidden(open(KIND, theirs)) && forbidden(open("session", ".")));

        // A call's own paths, and a document of the program's by its id
        let units = |body: Value| call(&core, &ana, "curation.units", body);
        assert!(units(json!({ "path": ours })).is_ok());
        assert!(matches!(units(json!({ "path": theirs })), Err(RuntimeError::Forbidden(_))));
        let doc = runtime.open_doc(&ana, KIND, theirs).unwrap().info.doc;
        assert!(matches!(units(json!({ "doc": doc })), Err(RuntimeError::NotFound(_))));
        assert!(matches!(ask(Request::DocGet { doc }), Err(RuntimeError::NotFound(_))));
        let Answer::Docs { docs } = ask(Request::Docs).unwrap() else { panic!("no documents") };
        assert_eq!(docs.iter().map(|d| d.path.as_str()).collect::<Vec<_>>(), [ours]);

        // One made later is its too; the program itself is not limited
        write_sorting(&project.0.join("results/rec.later.sorting.zarr"), 0);
        assert!(sources().contains(&"results/rec.later.sorting.zarr".into()));
        let Answer::Sources { sources } = runtime.call(&ana, Request::Sources).unwrap() else { panic!("no sources") };
        assert_eq!(sources.len(), 5);
    }
}
