//! The units selected here and in the app's side panels are the same: the shared value [`UNITS`], by
//! unit id, the lead first. A selection made here is written to it, one made in a panel is taken
//! from it. What this screen writes comes back to it as its own and is not taken, and the same value
//! written again tells nobody, so it does not go round.

use dspk_app_api::panels::{APP, Values, values};
use serde_json::{Value, json};

use super::selection::units_now;
use super::*;

/// The shared value's name.
pub(crate) const UNITS: &str = "units";

/// Shares the value with the panels (once, when the plugin is installed).
pub(crate) fn define(cx: &mut App) {
    values(cx).define(UNITS, "The units selected in the open sorting, by id, the lead first", json!([]));
}

/// The unit ids `value` holds; what is not one is left out.
fn ids_in(value: &Value) -> Vec<usize> {
    let ids = value.as_array().into_iter().flatten().filter_map(Value::as_u64);
    ids.filter_map(|id| usize::try_from(id).ok()).collect()
}

/// Follows the value for the workspace, until the task is dropped; none in an app that shares none.
pub(super) fn follow(values: &Values, cx: &mut Context<CurationWorkspace>) -> Option<Task<()>> {
    let mut events = values.watch(&[UNITS]).ok()?;
    Some(cx.spawn(async move |this, cx| {
        while let Some(change) = events.next().await {
            if change.by == APP {
                continue;
            }
            let taken = this.update(cx, |w, cx| w.take_shared(ids_in(&change.value), cx));
            if taken.is_err() {
                return;
            }
        }
    }))
}

impl CurationWorkspace {
    /// Writes the selection to the shared value.
    pub(super) fn share_selection(&self, cx: &mut Context<Self>) {
        // An app without the plugin's values (a test's) shares nothing
        let _ = values(cx).set(UNITS, json!(self.selected_ids), APP);
    }

    /// Selects the units `ids` picked in a panel. One a panel's edit has just made is selected once
    /// the sorting shown here has it.
    fn take_shared(&mut self, ids: Vec<usize>, cx: &mut Context<Self>) {
        let Some(sorting) = self.sorting(cx) else { return };
        // Units merged since are the one they went into
        let known = ids.iter().all(|&id| sorting.by_id.contains_key(&(id as i32)));
        let ids = if known { ids_of(&sorting, &units_now(&sorting, &ids)) } else { ids };
        if ids != self.selected_ids {
            self.select_made(ids, cx);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_panel_may_write_anything() {
        assert_eq!(ids_in(&json!([3, "x", -1, 7, null])), [3, 7]);
        assert!(ids_in(&Value::Null).is_empty() && ids_in(&json!({ "a": 1 })).is_empty());
    }
}
