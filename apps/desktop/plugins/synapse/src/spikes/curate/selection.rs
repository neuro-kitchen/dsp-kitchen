//! The selected units (the first leads): from the table, clicks, Similar units and the keys.

use super::*;

impl CurationWorkspace {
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
