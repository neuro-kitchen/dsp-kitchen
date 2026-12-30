//! The selected units (the first leads): from the table, clicks, Similar units and the keys.

use super::*;

/// The ids of the units at `selected`.
pub(super) fn ids_of(sorting: &SortingData, selected: &[usize]) -> Vec<usize> {
    selected.iter().filter_map(|&u| sorting.units.get(u)).map(|u| u.info.unit_id).collect()
}

/// The units `ids` of `sorting`, by index: a unit merged since is the one it went into, and one that
/// is gone is left out.
pub(super) fn units_now(sorting: &SortingData, ids: &[usize]) -> Vec<usize> {
    let mut now = Vec::new();
    for id in ids {
        let Some(mut unit) = i32::try_from(*id).ok().and_then(|id| sorting.by_id.get(&id).copied()) else { continue };
        while let Some(into) = sorting.units[unit].merged_into.filter(|&into| into != unit) {
            unit = into;
        }
        if sorting.units[unit].merged_into.is_none() && !now.contains(&unit) {
            now.push(unit);
        }
    }
    now
}

impl CurationWorkspace {
    /// Selects the units `ids` an edit made, once the sorting shown has them.
    pub(super) fn select_made(&mut self, ids: Vec<usize>, cx: &mut Context<Self>) {
        self.to_select = Some(ids);
        self.follow_edits(cx);
        if self.to_select.is_none() {
            self.compute(cx);
        }
    }

    /// Keeps the selection on its units after an edit, whoever made it.
    pub(super) fn follow_edits(&mut self, cx: &mut Context<Self>) {
        let Some(sorting) = self.sorting(cx) else { return };
        let lead = self.selected_ids.first().copied();
        // Also merged units have a row: those an unmerge gives back are there once they are their own
        let has = |ids: &Vec<usize>| {
            ids.iter().all(|&id| {
                sorting.by_id.get(&(id as i32)).is_some_and(|&unit| sorting.units[unit].merged_into.is_none())
            })
        };
        let ids = match self.to_select.take_if(|ids| has(ids)) {
            Some(made) => made,
            None => self.selected_ids.clone(),
        };
        self.selected = units_now(&sorting, &ids);
        self.selected_ids = ids_of(&sorting, &self.selected);
        // A lasso is of the unit it was drawn for
        match (&mut self.pending_split, self.selected.first()) {
            (Some((_, unit, _)), Some(&now)) if self.selected_ids.first().copied() == lead => *unit = now,
            (pending, _) => *pending = None,
        }
    }

    /// Rows selected in the table: units already selected keep their place (the first leads).
    pub(super) fn rows_picked(&mut self, rows: &[usize], cx: &mut Context<Self>) {
        let units: Vec<usize> = rows.iter().filter_map(|&r| self.rows.get(r).copied()).collect();
        self.selected.retain(|u| units.contains(u));
        let added: Vec<usize> = units.into_iter().filter(|u| !self.selected.contains(u)).collect();
        self.selected.extend(added);
        self.compute(cx);
    }

    /// The selection shown in the table.
    pub(super) fn select_rows(&mut self, cx: &mut Context<Self>) {
        let rows: Vec<usize> = self.selected.iter().filter_map(|u| self.rows.iter().position(|r| r == u)).collect();
        self.table.update(cx, |t, cx| {
            let mut now = rows.clone();
            now.sort_unstable();
            // As it is already (a click in the table): its anchor stays
            if t.selected_rows() != now {
                t.set_selected_rows(rows, cx);
            }
        });
    }

    pub(super) fn toggle_unit(&mut self, unit: usize, cx: &mut Context<Self>) {
        match self.selected.iter().position(|&u| u == unit) {
            Some(i) => {
                self.selected.remove(i);
            }
            None => self.selected.push(unit),
        }
        self.compute(cx);
    }

    /// The lead and `units` (Similar units' All; an empty list: the lead alone).
    pub(super) fn select_with_lead(&mut self, units: &[usize], cx: &mut Context<Self>) {
        let Some(&lead) = self.selected.first() else { return };
        self.selected = std::iter::once(lead).chain(units.iter().copied().filter(|&u| u != lead)).collect();
        self.compute(cx);
    }

    /// Selects `unit` alone (a click without Ctrl / Shift, as in Phy).
    pub(super) fn pick_unit(&mut self, unit: usize, add: bool, cx: &mut Context<Self>) {
        if add {
            self.toggle_unit(unit, cx);
        } else {
            self.selected = vec![unit];
            self.compute(cx);
        }
    }

    /// The next (`dir` 1) or previous (−1) unit of the table's order, alone.
    pub(super) fn step_unit(&mut self, dir: i64, cx: &mut Context<Self>) {
        let shown = self.table.read(cx).shown_rows();
        let order: Vec<usize> = shown.into_iter().filter_map(|r| self.rows.get(r).copied()).collect();
        if order.is_empty() {
            return;
        }
        let at = self.selected.first().and_then(|u| order.iter().position(|o| o == u));
        let next = match at {
            Some(i) => (i as i64 + dir).clamp(0, order.len() as i64 - 1) as usize,
            None => 0,
        };
        self.selected = vec![order[next]];
        self.compute(cx);
    }

    /// The lead unit with the next (or previous) unit most like it, for a merge decision
    /// (Phy's space / shift+space).
    pub(super) fn step_similar(&mut self, dir: i64, cx: &mut Context<Self>) {
        let (Some(sorting), Some(&lead)) = (self.sorting(cx), self.selected.first()) else { return };
        let list = similar(&sorting, lead, SIMILAR_MAX);
        if list.is_empty() {
            return;
        }
        let at = self.selected.get(1).and_then(|u| list.iter().position(|(o, _)| o == u));
        let next = match at {
            Some(i) => (i as i64 + dir).clamp(0, list.len() as i64 - 1) as usize,
            None => 0,
        };
        self.selected = vec![lead, list[next].0];
        self.compute(cx);
    }
}
