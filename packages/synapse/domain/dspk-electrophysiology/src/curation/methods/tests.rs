use dspk_ops::base::DspResult;
use dspk_synapse::curation::{CurationFile, CurationOp};
use kitchen_client::{Document, Kind};

use super::super::service::{self, Service};
use super::super::testing::{Folder, agent, edits, recording, times};
use super::*;

/// A program that serves one sorting.
struct OneSorting {
    path: PathBuf,
    recording: Arc<dyn RecordingSource>,
}

impl Host for OneSorting {
    fn resolve(&self, path: &str) -> Reply<PathBuf> {
        match path {
            "a.sorting.zarr" => Ok(self.path.clone()),
            _ => Ok(self.path.join(path)),
        }
    }

    fn document(&self, doc: &str) -> Reply<PathBuf> {
        if doc == "doc-1" { Ok(self.path.clone()) } else { Err(RuntimeError::NotFound(format!("no document {doc}"))) }
    }

    fn recording(&self, _: &Path, _: &[String]) -> Reply<Arc<dyn RecordingSource>> {
        Ok(self.recording.clone())
    }

    fn named_recording(&self, path: &str, _: &str, _: &[String]) -> Reply<Arc<dyn RecordingSource>> {
        if path == "rec.bin" { Ok(self.recording.clone()) } else { Err(RuntimeError::NotFound(path.into())) }
    }
}

struct Opened {
    folder: Folder,
    curations: Curations,
    document: Box<dyn Document>,
    host: OneSorting,
}

fn opened(name: &str) -> Opened {
    let (folder, curations) = (Folder::new(name), Curations::default());
    let document = curations.kind().open(&folder.0).unwrap();
    let host = OneSorting { path: folder.0.clone(), recording: recording() };
    Opened { folder, curations, document, host }
}

impl Opened {
    fn apply(&mut self, json: &str) {
        self.document.apply(&agent(), &edits(json)).unwrap();
    }

    fn ask(&self, method: &str, mut body: Value) -> Reply<Value> {
        body["doc"] = "doc-1".into();
        self.curations.call(method, body, &self.host)
    }

    fn answer<T: DeserializeOwned>(&self, method: &str, body: Value) -> T {
        // Through text, as a caller elsewhere and the service have it
        serde_json::from_str(&self.ask(method, body).unwrap().to_string()).unwrap()
    }

    /// The old service's answer to the same question, with the document's edits sent.
    fn from_service<T: DeserializeOwned>(&self, method: &str, mut body: Value) -> T {
        let ops: Vec<CurationOp> = self.curations.get(&self.folder.0).unwrap().now().edits().to_vec();
        body["path"] = "".into();
        body["ops"] = serde_json::to_value(ops).unwrap();
        let resolve = |_: &str| -> DspResult<PathBuf> { Ok(self.folder.0.clone()) };
        let caller = service::Caller { name: "test", may_write: false };
        let bytes = body.to_string().into_bytes();
        let answer = Service::default().call(method, &bytes, &resolve, Some(&self.host.recording), caller).unwrap();
        serde_json::from_slice(&answer).unwrap()
    }
}

const EDITS: &str = r#"[{"op": "merge", "units": [0, 1]}, {"op": "label", "units": [3], "label": "good"},
    {"op": "split", "unit": 3, "spikes": [1000, 1400]}]"#;

#[test]
fn units_are_those_of_the_service_for_the_same_edits() {
    let mut open = opened("units");
    for step in 0..3 {
        match step {
            0 => {}
            1 => open.apply(EDITS),
            _ => assert!(open.document.undo()),
        }
        for ask in [
            json!({}),
            json!({"column": "spikes", "descending": true}),
            json!({"column": "snr"}),
            json!({"label": "good", "column": "rate"}),
        ] {
            let page: UnitsPage = open.answer("curation.units", ask.clone());
            let old: service::Units = open.from_service("units", ask.clone());
            assert_eq!((page.labels, page.total, page.units), (old.labels, old.total, old.units), "{ask}");
        }
    }
}

#[test]
fn units_come_a_page_at_a_time() {
    let mut open = opened("pages");
    open.apply(r#"{"op": "label", "units": [0, 2], "label": "noise"}"#);
    let ids = |page: &UnitsPage| page.units.iter().map(|r| r.unit).collect::<Vec<_>>();
    let page: UnitsPage = open.answer("curation.units", json!({"offset": 1, "limit": 1}));
    assert_eq!((ids(&page), page.kept, page.total), (vec![1], 3, 3));
    let page: UnitsPage = open.answer("curation.units", json!({"offset": 1, "label": "noise"}));
    assert_eq!((ids(&page), page.kept, page.total), (vec![2], 2, 3));
    let good: UnitsPage = open.answer("curation.units", json!({"label": "good"}));
    assert_eq!(ids(&good), [1], "the sorter wrote SingleUnit");
    let page: UnitsPage = open.answer("curation.units", json!({"offset": 9}));
    assert_eq!((ids(&page), page.kept), (vec![], 3));
}

#[test]
fn a_unit_says_what_it_is_made_of() {
    let mut open = opened("unit");
    let before: UnitDetail = open.answer("curation.unit", json!({"unit": 0}));
    assert_eq!((before.channel, before.channels.clone(), before.row.spikes), (0, vec![0], 8));
    assert_eq!(before.similar.first().map(|s| s.unit), Some(1), "the other one on its channel: {:?}", before.similar);
    open.apply(EDITS);
    let merged: UnitDetail = open.answer("curation.unit", json!({"unit": 3, "similar": 0}));
    assert_eq!((merged.merged_from.clone(), merged.index, merged.row.spikes), (vec![0, 1], 3, 12));
    assert_eq!((merged.row.label.as_str(), merged.row.snr, merged.similar.len()), ("good", None, 0));
    let gone = open.ask("curation.unit", json!({"unit": 0})).unwrap_err();
    assert!(matches!(&gone, RuntimeError::NotFound(why) if why.contains("into unit 3")), "{gone:?}");
}

/// The channel's units are the service's, named by id.
#[test]
fn a_channels_units_are_named_by_id() {
    let mut open = opened("channel");
    open.apply(EDITS);
    let found: ChannelUnits = open.answer("curation.channel", json!({"units": [4, 3], "channel": 0}));
    // Units 3 and 4 are at 3 and 4 in the sorting too: named the same by the service
    let request = json!({"units": [4, 3], "channel": 0, "spikes_per_unit": SPIKES_PER_UNIT});
    let old: ChannelUnits = open.from_service("channel", json!({ "request": request }));
    assert_eq!((&found.waves, &found.labels), (&old.waves, &old.labels));
    assert_eq!(found.waves.iter().map(|w| w.unit).collect::<Vec<_>>(), [4, 3]);
    assert!(!found.waves[0].mean.is_empty(), "read from the recording");
    let outside = open.ask("curation.channel", json!({"units": [3], "channel": 7})).unwrap_err();
    assert!(outside.to_string().contains("no channel 7"), "{outside}");
}

/// Views answer what was asked, and their projection splits a unit: the answer is an edit's.
#[test]
fn a_lasso_on_the_features_gives_an_edit() {
    let mut open = opened("features");
    let drawn: ViewsDrawn = open.answer("curation.views", json!({"units": [0], "wanted": ["features"]}));
    assert_eq!(drawn.charts.iter().map(|(kind, _)| *kind).collect::<Vec<_>>(), [ViewKind::Features]);
    let features = drawn.features.unwrap();
    let everything = json!([[-1e3, -1e3], [1e3, -1e3], [1e3, 1e3], [-1e3, 1e3]]);
    let all: SplitSpikes =
        open.answer("curation.split", json!({"unit": 0, "polygon": everything, "features": features}));
    assert_eq!(all.spikes, times(0));
    let mut other = features;
    other.after += 1;
    let refused = open.ask("curation.split", json!({"unit": 0, "polygon": everything, "features": other}));
    assert!(matches!(refused, Err(RuntimeError::Invalid(_))));

    // On the amplitudes: the large ones (90), of the whole second
    let large = json!([[0.0, 80.0], [1.0, 80.0], [1.0, 100.0], [0.0, 100.0]]);
    let found: SplitSpikes = open.answer("curation.split", json!({"unit": 0, "polygon": large}));
    assert_eq!(found.spikes, [2000, 4000, 6000, 8000]);
    let mut edit = serde_json::to_value(&found).unwrap();
    edit["op"] = "split".into();
    open.apply(&edit.to_string());
    let part: UnitDetail = open.answer("curation.unit", json!({"unit": 3}));
    assert_eq!(part.row.spikes, 4);
}

/// The whole log, spikes too: what a page that draws the curation itself reads after a change.
#[test]
fn the_log_is_told_whole() {
    let mut open = opened("log");
    open.apply(EDITS);
    let file: CurationFile = open.answer("curation.log", json!({}));
    let ops: Vec<CurationOp> = file.ops.into_iter().map(|e| e.op).collect();
    assert_eq!(ops, open.curations.get(&open.folder.0).unwrap().now().edits());
    assert!(matches!(&ops[2], CurationOp::Split { spikes, .. } if spikes == &[1000, 1400]));
}

/// The recording whoever asks has open is read when they name it.
#[test]
fn a_named_recording_is_read() {
    let open = opened("recording");
    let ask =
        |recording: &str| open.ask("curation.channel", json!({"units": [0], "channel": 0, "recording": recording}));
    assert!(ask("rec.bin").is_ok());
    assert!(matches!(ask("other.bin"), Err(RuntimeError::NotFound(_))));
}

#[test]
fn a_call_names_an_open_document_by_id_or_path() {
    let open = opened("named");
    let call = |method: &str, body: Value| open.curations.call(method, body, &open.host);
    let by_path = call("curation.units", json!({"path": "a.sorting.zarr"})).unwrap();
    assert_eq!(by_path, call("curation.units", json!({"doc": "doc-1"})).unwrap());
    let files: SortingFiles = open.answer("curation.files", json!({}));
    assert!(files.files.iter().any(|(name, _)| name == "zarr.json"));

    let error = |method: &str, body: Value| call(method, body).unwrap_err();
    assert!(
        matches!(error("curation.units", json!({"path": "b"})), RuntimeError::NotFound(why) if why.contains("open it first"))
    );
    assert!(matches!(error("curation.units", json!({"doc": "doc-2"})), RuntimeError::NotFound(_)));
    assert!(matches!(error("curation.melt", json!({"doc": "doc-1"})), RuntimeError::NotFound(_)));
    for body in [json!({}), json!([]), json!({"doc": "doc-1", "path": "a.sorting.zarr"}), json!({"doc": 1})] {
        assert!(matches!(error("curation.units", body), RuntimeError::Invalid(_)));
    }
    let misspelt = error("curation.units", json!({"doc": "doc-1", "colum": "snr"}));
    assert!(misspelt.to_string().contains("unknown field `colum`"), "{misspelt}");
    assert!(matches!(error("curation.units", json!({"doc": "doc-1", "column": "x"})), RuntimeError::Invalid(_)));
    let views = json!({"doc": "doc-1", "units": [0], "wanted": ["acg"]});
    assert!(matches!(error("curation.views", views), RuntimeError::Invalid(_)));

    drop(open.document);
    let closed = open.curations.call("curation.units", json!({"doc": "doc-1"}), &open.host);
    assert!(matches!(closed, Err(RuntimeError::NotFound(_))), "closed");
}

/// Every call listed is described well enough to be made, changes nothing, and is answered.
#[test]
fn the_methods_describe_themselves() {
    let open = opened("methods");
    let methods = open.curations.methods();
    assert_eq!(methods.len(), 7);
    for method in methods {
        assert!(!method.changes && !method.summary.is_empty(), "{}", method.name);
        for name in ["doc", "path"] {
            assert_eq!(method.takes["properties"][name]["type"], "string", "{}: {}", method.name, method.takes);
        }
        assert!(method.gives["properties"].is_object(), "{}: {}", method.name, method.gives);
        let answer = open.ask(&method.name, json!({"units": 1}));
        assert!(!matches!(answer, Err(RuntimeError::NotFound(_))), "{} is answered", method.name);
    }
}
