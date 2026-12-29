//! What the tables show: the units (Curation) and the channels (Sorting), as kitchen-ui's
//! `TableView` draws them.

use std::collections::BTreeMap;
use std::sync::Arc;

use kitchen_table::{CellStyle, Column, RowColorizer, TableData, TableOptions, TableSpec, Toolbar};
pub use kitchen_table::{Selection, SummaryStart, TableEvent, TableView, ThumbnailState};
use kitchen_ui::theme::color;

use crate::sorting::SortingData;

/// The label column of [`units`] (the toolbar filters on it), and the spikes column.
const LABEL: usize = 1;
pub const SPIKES: usize = 2;

/// The units not merged away, one per row, and the unit of each row.
pub fn units(sorting: &SortingData) -> (Arc<TableData>, Vec<usize>) {
    let rows: Vec<usize> = sorting.alive().collect();
    let info = |r: &usize| &sorting.units[*r].info;
    let numbers = |name: &'static str, f: &dyn Fn(usize) -> f64| {
        let values = rows.iter().map(|&r| Some(f(r)).filter(|v| v.is_finite())).collect();
        Column::numbers(name, values)
    };
    let of = |r: usize| &sorting.units[r].info;
    let labels = rows.iter().map(|r| Some(info(r).quality_label.clone().into())).collect();
    let columns = vec![
        numbers("Unit", &|r| of(r).unit_id as f64),
        Column::text("Label", labels),
        numbers("Spikes", &|r| of(r).num_spikes as f64),
        numbers("Rate", &|r| of(r).firing_rate_hz).unit("Hz"),
        numbers("SNR", &|r| of(r).snr as f64),
        numbers("ISI viol.", &|r| of(r).isi_violation_ratio),
        numbers("Presence", &|r| of(r).presence_ratio),
        numbers("Amp. cut", &|r| of(r).amplitude_cutoff),
        numbers("Score", &|r| of(r).composite_score),
    ];
    (Arc::new(TableData::new("units", columns)), rows)
}

pub fn units_options() -> TableOptions {
    TableOptions::default().selection(Selection::Multiple).toolbar(Toolbar::new(LABEL).all("All labels").noun("units"))
}

/// An unknown number (SNR and score after a merge or a split) shows an en dash.
pub fn units_spec() -> TableSpec {
    TableSpec { missing_text: "–".into(), ..TableSpec::default() }
}

/// The channels with units, one per row: each channel and its largest unit.
pub fn channels(sorting: &SortingData) -> (Arc<TableData>, Vec<(usize, usize)>) {
    let mut by: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for u in sorting.alive() {
        by.entry(sorting.units[u].info.primary_channel).or_default().push(u);
    }
    let spikes = |u: usize| sorting.units[u].info.num_spikes;
    let rows: Vec<(usize, usize)> = by
        .iter()
        .map(|(&c, units)| (c, units.iter().copied().max_by_key(|&u| spikes(u)).expect("a channel listed has a unit")))
        .collect();
    let columns = vec![
        Column::numbers("Channel", by.keys().map(|&c| Some(c as f64)).collect()),
        Column::numbers("Units", by.values().map(|u| Some(u.len() as f64)).collect()),
        Column::numbers(
            "Spikes",
            by.values().map(|us| Some(us.iter().map(|&u| spikes(u)).sum::<usize>() as f64)).collect(),
        ),
    ];
    (Arc::new(TableData::new("channels", columns)), rows)
}

pub fn channels_options() -> TableOptions {
    TableOptions::default().selection(Selection::Single).summary(SummaryStart::Folded)
}

/// Colors curation quality labels (`good`, `mua`, `noise`) in the units table.
pub struct UnitColorizer;

impl RowColorizer for UnitColorizer {
    fn cell_style(&self, _row: usize, col: usize, text: &str, _number: Option<f64>) -> CellStyle {
        if col != LABEL {
            return CellStyle::default();
        }
        let fg = match text {
            "good" => Some(color::success()),
            "mua" => Some(color::warning()),
            "noise" => Some(color::text_muted()),
            _ => None,
        };
        CellStyle { text: fg, background: None }
    }
}

/// Narrow columns without row numbers, for the side list of channels.
pub fn channels_spec() -> TableSpec {
    TableSpec { summary: false, row_numbers: false, min_column_width: 72., ..TableSpec::default() }
}
