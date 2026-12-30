//! The form of a file dspk writes as JSON (a session, a curation, a recipe): a whole number in one of
//! its fields, raised when the fields change in a way an older reader would misread.
//!
//! - An older form is read by small steps, each from one form to the next, in memory: the file changes
//!   only when it is saved.
//! - A newer form than this program knows is refused with a sentence, and never written over.
//!
//! To change a form: raise [`Form::version`], add the step from the one before to [`Form::steps`],
//! and keep a file of the old form in the tests. Fields that are only added, with a default, need
//! neither.

use std::path::Path;

use serde_json::{Map, Value};

/// Makes a file of one form (its fields) one of the next.
pub type Step = fn(&mut Map<String, Value>) -> Result<(), String>;

/// A kind of file and its form now.
#[derive(Debug, Clone, Copy)]
pub struct Form {
    /// What it is, in a sentence (`a session`).
    pub what: &'static str,
    /// The field that says its form (`dspk_session`).
    pub field: &'static str,
    /// The form this program writes, from 1.
    pub version: u32,
    /// The steps to it: `steps[0]` from form 1 to form 2; one fewer than `version`.
    pub steps: &'static [Step],
}

/// Why a file of a [`Form`] could not be read.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum FormError {
    /// Made by a newer program.
    #[error(
        "{what} of form {found}, made by a newer dspk (this one reads up to form {reads}): update dspk to open it. \
         The file is left as it is"
    )]
    Newer { what: &'static str, found: u64, reads: u32 },
    /// Not a file of this kind, or one its steps cannot read.
    #[error("{0}")]
    Invalid(String),
}

impl Form {
    /// The form `fields` say.
    fn found(&self, fields: &Map<String, Value>) -> Result<u64, FormError> {
        match fields.get(self.field).and_then(Value::as_u64) {
            Some(0) | None => {
                Err(FormError::Invalid(format!("not {}: no {:?}, the number of its form", self.what, self.field)))
            }
            Some(found) if found > u64::from(self.version) => {
                Err(FormError::Newer { what: self.what, found, reads: self.version })
            }
            Some(found) => Ok(found),
        }
    }

    /// Makes `value`, as read from a file, one of the form now.
    pub fn upgrade(&self, value: &mut Value) -> Result<(), FormError> {
        debug_assert_eq!(self.steps.len() + 1, self.version as usize, "{}: a step per form", self.what);
        let Value::Object(fields) = value else {
            return Err(FormError::Invalid(format!("not {}: no fields", self.what)));
        };
        let found = self.found(fields)?;
        for (i, step) in self.steps.iter().enumerate().skip(found as usize - 1) {
            step(fields).map_err(|why| {
                FormError::Invalid(format!("{} of form {}, which form {} cannot hold: {why}", self.what, i + 1, i + 2))
            })?;
        }
        fields.insert(self.field.into(), self.version.into());
        Ok(())
    }

    /// Whether the attributes of a stored group are of a form this program reads; `Ok` too when they
    /// say none (nothing was written there).
    pub fn check_attributes(&self, attributes: &Map<String, Value>) -> Result<(), FormError> {
        if attributes.contains_key(self.field) { self.found(attributes).map(|_| ()) } else { Ok(()) }
    }

    /// Whether the file at `path` may be written over: refused when it is one of a newer form. One
    /// that is gone, or that is no JSON of this kind, holds nothing this program knows to keep.
    pub fn may_replace(&self, path: &Path) -> Result<(), FormError> {
        let read = std::fs::read(path).ok().and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok());
        match read.as_ref().and_then(Value::as_object).map(|fields| self.found(fields)) {
            Some(Err(newer @ FormError::Newer { .. })) => Err(newer),
            _ => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    /// Form 2 renamed `colour`, form 3 made `size` a list.
    const NOTE: Form = Form {
        what: "a note",
        field: "note",
        version: 3,
        steps: &[
            |fields| {
                let colour = fields.remove("colour").ok_or("no colour")?;
                fields.insert("color".into(), colour);
                Ok(())
            },
            |fields| {
                let size = fields.remove("size").unwrap_or(json!(1));
                fields.insert("size".into(), json!([size, size]));
                Ok(())
            },
        ],
    };

    #[test]
    fn an_older_file_is_read_step_by_step() {
        let now = json!({ "note": 3, "color": "blue", "size": [2, 2] });
        for mut old in [
            json!({ "note": 1, "colour": "blue", "size": 2 }),
            json!({ "note": 2, "color": "blue", "size": 2 }),
            now.clone(),
        ] {
            NOTE.upgrade(&mut old).unwrap();
            assert_eq!(old, now);
        }
        let why = NOTE.upgrade(&mut json!({ "note": 1 })).unwrap_err().to_string();
        assert_eq!(why, "a note of form 1, which form 2 cannot hold: no colour");
        for other in [json!({ "size": 2 }), json!({ "note": 0 }), json!([1])] {
            assert!(NOTE.upgrade(&mut other.clone()).unwrap_err().to_string().starts_with("not a note"), "{other}");
        }
    }

    #[test]
    fn a_newer_file_is_refused_and_not_written_over() {
        let mut newer = json!({ "note": 4 });
        let why = NOTE.upgrade(&mut newer).unwrap_err();
        assert_eq!(why, FormError::Newer { what: "a note", found: 4, reads: 3 });
        assert!(why.to_string().contains("update dspk"), "{why}");
        assert!(NOTE.check_attributes(newer.as_object().unwrap()).is_err());
        assert!(NOTE.check_attributes(&Map::new()).is_ok());

        let path = std::env::temp_dir().join(format!("dspk_form_{}.json", std::process::id()));
        assert!(NOTE.may_replace(&path).is_ok(), "nothing there");
        for (text, may) in [(r#"{"note": 4}"#, false), (r#"{"note": 1}"#, true), ("{half", true)] {
            std::fs::write(&path, text).unwrap();
            assert_eq!(NOTE.may_replace(&path).is_ok(), may, "{text}");
        }
        std::fs::remove_file(&path).unwrap();
    }
}
