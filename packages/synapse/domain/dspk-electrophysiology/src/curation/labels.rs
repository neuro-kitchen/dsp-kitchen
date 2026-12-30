//! A unit's label as curation says it. The sorters label units `SingleUnit` and `MultiUnit`,
//! curation (as Phy) `good` and `mua`: the same two things. Every sorting that is curated, drawn or
//! asked about is read through [`read`], so a filter, a colour or a count by label finds the units
//! whoever labelled them. The sorter's files stay as they are.

use dspk_synapse::curation::SortingData;

/// The sorters' labels (in any letter case), and curation's word for each.
const SAME: [(&str, &str); 6] = [
    ("singleunit", "good"),
    ("multiunit", "mua"),
    ("unsorted", "unsorted"),
    ("good", "good"),
    ("mua", "mua"),
    ("noise", "noise"),
];

/// Curation's word for `label`; a label of one's own stays as it is.
pub fn label(label: &str) -> &str {
    let found = SAME.iter().find(|(stored, _)| stored.eq_ignore_ascii_case(label.trim()));
    found.map_or(label, |(_, word)| word)
}

/// `sorting` with its units labelled in curation's words.
pub fn read(mut sorting: SortingData) -> SortingData {
    for unit in &mut sorting.units {
        let word = label(&unit.info.quality_label);
        if word != unit.info.quality_label {
            unit.info.quality_label = word.to_string();
        }
    }
    sorting
}

#[cfg(test)]
mod tests {
    use super::*;
    use dspk_synapse::curation::sorting::testing::sorting_of_units;

    #[test]
    fn the_sorters_labels_are_read_as_curations() {
        for (stored, word) in [
            ("SingleUnit", "good"),
            ("MultiUnit", "mua"),
            ("singleunit", "good"),
            ("Noise", "noise"),
            ("good", "good"),
            ("interneuron", "interneuron"),
            ("", ""),
        ] {
            assert_eq!(label(stored), word, "{stored}");
        }
        let mut sorting = sorting_of_units(&[(5, 0, 3), (6, 0, 2)]);
        sorting.units[0].info.quality_label = "SingleUnit".into();
        sorting.units[1].info.quality_label = "MultiUnit".into();
        let table = super::super::table::UnitTable::new(&read(sorting)).unwrap();
        assert_eq!(table.labels, ["good", "mua"]);
        assert_eq!(table.order("unit", false, Some("good")).unwrap(), [0]);
    }
}
