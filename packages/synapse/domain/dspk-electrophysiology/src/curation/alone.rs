//! [`Alone`]: the runtime of a program with no core. A page opened on files of one's own has no
//! folder a core could keep its store in, and in a browser there is no core at all; its curations
//! are the same documents, edited with the same calls (`doc.*`), of the sortings it handed over
//! ([`Curations::hand`]). Everything else is refused.

use std::path::Path;

use kitchen_client::{Answer, Caller, Documents, Events, Kind, Reach, Reply, Request, Runtime, RuntimeError, Watched};

use super::open::Curations;

/// Documents, and nothing else.
pub struct Alone(Documents);

impl Alone {
    /// The curations of `curations`.
    pub fn new(curations: &Curations) -> Self {
        Self(Documents::new([std::sync::Arc::new(curations.kind()) as std::sync::Arc<dyn Kind>]))
    }
}

impl Runtime for Alone {
    fn call(&self, caller: &Caller, request: Request) -> Reply<Answer> {
        let documents = &self.0;
        match request {
            Request::DocOpen { kind, path } => {
                let state = documents.open(caller, &kind, Path::new(&path), &path, false)?;
                Ok(Answer::Doc { state })
            }
            Request::Docs => Ok(Answer::Docs { docs: documents.docs(Reach::Everything) }),
            Request::DocGet { doc } => Ok(Answer::Doc { state: documents.get(&doc)? }),
            Request::DocApply { doc, edits, if_revision } => {
                let (info, made) = documents.apply(caller, &doc, edits, if_revision)?;
                Ok(Answer::Applied { info, made })
            }
            Request::DocUndo { doc, redo } => Ok(Answer::Doc { state: documents.undo(caller, &doc, redo)? }),
            Request::DocSave { doc } => Ok(Answer::Doc { state: documents.save(caller, &doc)? }),
            Request::DocDiscard { doc } => Ok(Answer::Doc { state: documents.discard(caller, &doc)? }),
            Request::DocClose { doc } => documents.close(caller, &doc).map(|()| Answer::Done),
            _ => Err(RuntimeError::Unsupported("there is no server here: only documents".into())),
        }
    }

    fn subscribe(&self, _: &Caller, watch: Watched) -> Reply<Events> {
        self.0.subscribe(watch, Reach::Everything)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use dspk_synapse::curation::Curation;
    use dspk_synapse::curation::sorting::testing::sorting_of_units;
    use kitchen_client::Change;

    use super::super::document::KIND;
    use super::super::testing::{ana, edits};
    use super::*;

    #[test]
    fn a_handed_sorting_is_curated_and_heard_of() {
        let curations = Curations::default();
        let alone = Alone::new(&curations);
        assert!(alone.open_doc(&ana(), KIND, "a.sorting.zarr").is_err(), "nobody handed it over");
        let base = Arc::new(sorting_of_units(&[(0, 0, 3), (1, 0, 2)]));
        curations.hand(Path::new("a.sorting.zarr"), base, Curation::default());
        let doc = alone.open_doc(&ana(), KIND, "a.sorting.zarr").unwrap().info.doc;
        let watched = Watched { docs: vec![doc.clone()], ..Default::default() };
        let events = alone.subscribe(&ana(), watched).unwrap();
        events.recv().unwrap();

        let merge = edits(r#"{"op": "merge", "units": [0, 1]}"#);
        let (info, made) = alone.apply_edits(&ana(), &doc, merge, None).unwrap();
        assert!(info.unsaved && made[0] == serde_json::json!({ "unit": 2 }));
        assert!(matches!(events.recv().unwrap().change, Change::Doc { info, .. } if info.revision == 1));
        let now = curations.get(Path::new("a.sorting.zarr")).unwrap().now();
        assert_eq!(now.sorting().units.len(), 3);
        assert!(matches!(alone.call(&ana(), Request::Types), Err(RuntimeError::Unsupported(_))));
    }
}
