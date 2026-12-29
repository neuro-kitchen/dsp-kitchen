//! Which units a log of edits leaves, and which spikes each has, without moving a spike: what an
//! edit is checked against before it is made. [`UnitLedger::record`] follows the rules of
//! [`super::apply`] (an edit it ignores changes nothing here either), at the cost of a few unit
//! numbers per edit instead of a pass over the sorting's spikes.

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use super::{CurationOp, SortingData};

/// The units of a sorting after some edits, by unit id.
#[derive(Debug, Clone, Default)]
pub struct UnitLedger {
    units: BTreeMap<usize, UnitEntry>,
    /// The edits that moved spikes, in order.
    moves: Vec<Move>,
    next_id: usize,
}

#[derive(Debug, Clone)]
struct UnitEntry {
    label: String,
    state: UnitState,
    /// The units merged into it, for a merge that can be taken apart.
    parts: Option<Vec<usize>>,
    /// The sorter's units its spikes can come from (indices into [`SortingData::units`]).
    roots: Vec<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UnitState {
    Alive,
    MergedInto(usize),
    /// A merge that was taken apart.
    TakenApart,
}

#[derive(Debug, Clone)]
enum Move {
    Merge {
        units: Vec<usize>,
        into: usize,
    },
    /// `times`: sorted.
    Split {
        unit: usize,
        times: Arc<[u64]>,
        into: usize,
    },
    Unmerge {
        unit: usize,
    },
}

impl UnitLedger {
    /// The units of `base` after `ops`.
    pub fn new(base: &SortingData, ops: &[CurationOp]) -> Self {
        let mut ledger = Self::default();
        for (index, unit) in base.units.iter().enumerate() {
            let id = unit.info.unit_id;
            let entry = UnitEntry {
                label: unit.info.quality_label.clone(),
                state: UnitState::Alive,
                parts: None,
                roots: vec![index],
            };
            ledger.units.insert(id, entry);
            ledger.next_id = ledger.next_id.max(id + 1);
        }
        ops.iter().for_each(|op| ledger.record(op));
        ledger
    }

    /// The first id past every unit there is or was.
    pub fn next_id(&self) -> usize {
        self.next_id
    }

    /// The ids of the units there are, ascending.
    pub fn alive(&self) -> impl Iterator<Item = usize> + '_ {
        self.units.iter().filter(|(_, u)| u.state == UnitState::Alive).map(|(id, _)| *id)
    }

    /// The labels in use, and how many units have each.
    pub fn labels(&self) -> BTreeMap<String, usize> {
        let mut labels = BTreeMap::new();
        for unit in self.units.values().filter(|u| u.state == UnitState::Alive) {
            *labels.entry(unit.label.clone()).or_default() += 1;
        }
        labels
    }

    /// The units that come back when `unit` is taken apart; `None` when it is not a merge.
    pub fn parts(&self, unit: usize) -> Option<&[usize]> {
        self.units.get(&unit).filter(|u| u.state == UnitState::Alive)?.parts.as_deref()
    }

    /// The spike times of `unit` (`base`: the sorting the ledger was made from), ascending.
    pub fn spikes(&self, base: &SortingData, unit: usize) -> Vec<u64> {
        let Some(entry) = self.units.get(&unit).filter(|u| u.state == UnitState::Alive) else { return Vec::new() };
        let mut times = Vec::new();
        let mut merges = Vec::new();
        for &root in &entry.roots {
            let id = base.units[root].info.unit_id;
            let Some(of_root) = base.by_unit.get(root) else { continue };
            let spikes = of_root.iter().map(|&k| base.times[k as usize]);
            times.extend(spikes.filter(|&t| self.owner(id, t, &mut merges) == unit));
        }
        times.sort_unstable();
        times
    }

    /// The unit that now has the spike the sorter gave to `unit` at time `at`. `merges`: scratch.
    fn owner(&self, mut unit: usize, at: u64, merges: &mut Vec<(usize, usize)>) -> usize {
        // Per merge the spike went through: (the merged unit, the unit it was in before)
        merges.clear();
        for step in &self.moves {
            match step {
                Move::Merge { units, into } if units.contains(&unit) => {
                    merges.push((*into, unit));
                    unit = *into;
                }
                Move::Split { unit: from, times, into } if *from == unit && times.binary_search(&at).is_ok() => {
                    unit = *into;
                }
                Move::Unmerge { unit: merged } if *merged == unit => {
                    if let Some(&(_, before)) = merges.iter().rev().find(|(into, _)| into == merged) {
                        unit = before;
                    }
                }
                _ => {}
            }
        }
        unit
    }

    /// Why `op` cannot be made now, said so that who asked can do something about it. `base`: the
    /// sorting the ledger was made from.
    ///
    /// # Errors
    ///
    /// When it names a unit that is not there, or asks for something that would change nothing or
    /// leave a unit without spikes.
    pub fn check(&self, base: &SortingData, op: &CurationOp) -> Result<(), String> {
        match op {
            CurationOp::Label { units, label } => {
                if units.is_empty() {
                    return Err("a label needs at least one unit".into());
                }
                if label.trim().is_empty() {
                    return Err(format!("the label is empty: use one of {}", super::LABELS.join(", ")));
                }
                units.iter().try_for_each(|&u| self.expect_alive(u).map(|_| ()))
            }
            CurationOp::Merge { units, into } => {
                let mut seen = HashSet::new();
                for &unit in units {
                    self.expect_alive(unit)?;
                    if !seen.insert(unit) {
                        return Err(format!("unit {unit} is named twice in the merge"));
                    }
                }
                if units.len() < 2 {
                    return Err(format!("a merge needs at least two units, this one names {}", units.len()));
                }
                self.expect_free(*into)
            }
            CurationOp::Split { unit, spikes, into } => {
                self.expect_alive(*unit)?;
                if spikes.is_empty() {
                    return Err(format!("the split of unit {unit} names no spikes"));
                }
                let has = self.spikes(base, *unit);
                let missing: Vec<u64> = spikes.iter().copied().filter(|t| has.binary_search(t).is_err()).collect();
                if let Some(first) = missing.first() {
                    return Err(format!(
                        "unit {unit} has no spike at sample {first} ({} of the {} times given are not its own)",
                        missing.len(),
                        spikes.len()
                    ));
                }
                let taken: HashSet<u64> = spikes.iter().copied().collect();
                if has.iter().all(|t| taken.contains(t)) {
                    return Err(format!("these are all the spikes of unit {unit}: nothing would be left in it"));
                }
                self.expect_free(*into)
            }
            CurationOp::Unmerge { unit } => match self.expect_alive(*unit)?.parts {
                Some(_) => Ok(()),
                None => Err(format!("unit {unit} is not a merge: there is nothing to take apart")),
            },
        }
    }

    fn expect_free(&self, id: usize) -> Result<(), String> {
        // Unit ids are 32 bits in a sorting
        if id > i32::MAX as usize {
            return Err(format!("no unit id is left: {id} is past the largest one"));
        }
        if self.units.contains_key(&id) { Err(format!("there is or was a unit {id} already")) } else { Ok(()) }
    }

    fn expect_alive(&self, id: usize) -> Result<&UnitEntry, String> {
        let entry = self.units.get(&id).ok_or_else(|| format!("there is no unit {id} in this sorting"))?;
        match entry.state {
            UnitState::Alive => Ok(entry),
            UnitState::TakenApart => Err(format!("unit {id} was a merge and was taken apart: name its units instead")),
            UnitState::MergedInto(into) => {
                // The unit its spikes are in now (each merge is into a newer unit: it ends)
                let mut now = into;
                while let Some(UnitState::MergedInto(next)) = self.units.get(&now).map(|u| u.state) {
                    now = next;
                }
                Err(format!("unit {id} was merged away, into unit {now}: name unit {now}, or take the merge apart"))
            }
        }
    }

    /// Follows `op`, as [`super::apply`] does: one that makes no sense is ignored.
    pub fn record(&mut self, op: &CurationOp) {
        match op {
            CurationOp::Label { units, label } => {
                for id in units {
                    if let Some(unit) = self.units.get_mut(id).filter(|u| u.state == UnitState::Alive) {
                        unit.label.clone_from(label);
                    }
                }
            }
            CurationOp::Merge { units, into } => {
                self.next_id = self.next_id.max(into.saturating_add(1));
                let units: Vec<usize> = units.iter().copied().filter(|&u| self.is_alive(u)).collect();
                if units.len() < 2 || self.is_named(*into) {
                    return;
                }
                let mut roots: Vec<usize> = units.iter().flat_map(|u| self.units[u].roots.clone()).collect();
                roots.sort_unstable();
                roots.dedup();
                for u in &units {
                    self.set_state(*u, UnitState::MergedInto(*into));
                }
                self.add(*into, Some(units.clone()), roots);
                self.moves.push(Move::Merge { units, into: *into });
            }
            CurationOp::Split { unit, spikes, into } => {
                self.next_id = self.next_id.max(into.saturating_add(1));
                if !self.is_alive(*unit) || self.is_named(*into) || spikes.is_empty() {
                    return;
                }
                let roots = self.units[unit].roots.clone();
                self.add(*into, None, roots);
                let mut times = spikes.clone();
                times.sort_unstable();
                self.moves.push(Move::Split { unit: *unit, times: times.into(), into: *into });
            }
            CurationOp::Unmerge { unit } => {
                let Some(parts) = self.parts(*unit).map(<[usize]>::to_vec) else { return };
                for part in parts {
                    self.set_state(part, UnitState::Alive);
                }
                self.set_state(*unit, UnitState::TakenApart);
                self.moves.push(Move::Unmerge { unit: *unit });
            }
        }
    }

    fn is_alive(&self, id: usize) -> bool {
        self.units.get(&id).is_some_and(|u| u.state == UnitState::Alive)
    }

    /// Whether a sorting after these edits finds a unit by `id`, alive or merged away.
    fn is_named(&self, id: usize) -> bool {
        self.units.get(&id).is_some_and(|u| u.state != UnitState::TakenApart)
    }

    fn set_state(&mut self, id: usize, state: UnitState) {
        if let Some(unit) = self.units.get_mut(&id) {
            unit.state = state;
        }
    }

    fn add(&mut self, id: usize, parts: Option<Vec<usize>>, roots: Vec<usize>) {
        self.units.insert(id, UnitEntry { label: "unsorted".into(), state: UnitState::Alive, parts, roots });
    }
}

#[cfg(test)]
mod tests {
    use super::super::apply;
    use super::super::sorting::testing::sorting_of_units;
    use super::*;

    /// The ledger says of `ops` what `apply` does: units, labels, and every unit's spikes.
    fn assert_as_applied(base: &SortingData, ops: &[CurationOp]) {
        let (ledger, curated) = (UnitLedger::new(base, ops), apply(base, ops));
        let mut alive: Vec<usize> = curated.alive().map(|u| curated.units[u].info.unit_id).collect();
        alive.sort_unstable();
        assert_eq!(ledger.alive().collect::<Vec<_>>(), alive, "{ops:?}");
        for u in curated.alive() {
            let id = curated.units[u].info.unit_id;
            assert_eq!(ledger.spikes(base, id), curated.unit_times(u), "unit {id} after {ops:?}");
            assert_eq!(ledger.units[&id].label, curated.units[u].info.quality_label, "unit {id} after {ops:?}");
        }
        assert_eq!(ledger.next_id(), super::super::next_unit_id(&curated));
    }

    /// Many random edits, each checked first: the ledger and `apply` agree after every one, and
    /// `apply` makes every edit that was let through.
    #[test]
    fn the_ledger_agrees_with_apply() {
        let base = sorting_of_units(&[(2, 0, 9), (5, 0, 7), (6, 1, 8), (9, 1, 6)]);
        let mut seed = 7u64;
        let mut random = |n: usize| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) as usize % n
        };
        let mut made = [0; 4];
        for _ in 0..12 {
            let mut ops: Vec<CurationOp> = Vec::new();
            for _ in 0..14 {
                let ledger = UnitLedger::new(&base, &ops);
                let alive: Vec<usize> = ledger.alive().collect();
                let (unit, into) = (alive[random(alive.len())], ledger.next_id());
                let kind = random(4);
                let op = match kind {
                    0 => CurationOp::Label { units: vec![unit], label: ["good", "mua"][random(2)].into() },
                    1 => CurationOp::Merge { units: vec![unit, alive[random(alive.len())]], into },
                    2 => {
                        let spikes = ledger.spikes(&base, unit).into_iter().filter(|_| random(2) == 0).collect();
                        CurationOp::Split { unit, spikes, into }
                    }
                    _ => CurationOp::Unmerge { unit },
                };
                if ledger.check(&base, &op).is_ok() {
                    ops.push(op);
                    made[kind] += 1;
                    assert_as_applied(&base, &ops);
                }
            }
        }
        assert!(made.iter().all(|&n| n > 0), "every kind of edit was made: {made:?}");
    }

    /// What `apply` ignores in a log written by something else, the ledger ignores too.
    #[test]
    fn edits_that_make_no_sense_are_ignored() {
        let base = sorting_of_units(&[(5, 0, 4), (6, 0, 3), (7, 0, 2)]);
        assert_as_applied(
            &base,
            &[
                CurationOp::Merge { units: vec![5, 99], into: 8 },
                CurationOp::Merge { units: vec![5, 6], into: 7 },
                CurationOp::Merge { units: vec![5, 6], into: 8 },
                CurationOp::Label { units: vec![5], label: "good".into() },
                CurationOp::Merge { units: vec![8, 7], into: 9 },
                CurationOp::Unmerge { unit: 8 },
                CurationOp::Split { unit: 7, spikes: vec![70], into: 8 },
                CurationOp::Unmerge { unit: 9 },
                CurationOp::Unmerge { unit: 8 },
            ],
        );
    }

    #[test]
    fn a_refusal_says_why() {
        let base = sorting_of_units(&[(5, 0, 3), (6, 0, 2), (7, 0, 2)]);
        let ledger = UnitLedger::new(
            &base,
            &[CurationOp::Merge { units: vec![5, 6], into: 8 }, CurationOp::Merge { units: vec![8, 7], into: 9 }],
        );
        let refused = |l: &UnitLedger, op: CurationOp| l.check(&base, &op).unwrap_err();
        let label = |unit: usize| CurationOp::Label { units: vec![unit], label: "good".into() };
        assert!(refused(&ledger, label(5)).contains("into unit 9"), "the unit it is in now");
        assert!(refused(&ledger, label(77)).contains("no unit 77"));
        // Not another unit's id when cut to 32 bits
        assert!(refused(&ledger, label(9 + (1 << 32))).contains("no unit"));
        let start = UnitLedger::new(&base, &[]);
        assert!(refused(&start, CurationOp::Merge { units: vec![], into: 8 }).contains("at least two"));
        assert!(refused(&start, CurationOp::Merge { units: vec![5, 5], into: 8 }).contains("twice"));
        assert!(refused(&start, CurationOp::Merge { units: vec![5, 6], into: 7 }).contains("already"));
        // Unit 5 fires at 0, 10, 20; unit 6 at 30, 40
        let split = |spikes: Vec<u64>| CurationOp::Split { unit: 5, spikes, into: 8 };
        assert!(refused(&start, split(vec![])).contains("no spikes"));
        assert!(refused(&start, split(vec![10, 30])).contains("no spike at sample 30 (1 of the 2"));
        assert!(refused(&start, split(vec![0, 10, 20])).contains("all the spikes"));
        assert!(start.check(&base, &split(vec![20, 0])).is_ok());
        assert!(refused(&start, CurationOp::Unmerge { unit: 5 }).contains("not a merge"));
    }
}
