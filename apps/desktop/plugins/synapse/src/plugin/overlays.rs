//! What Explore draws for a linked sorting: the spikes over the traces (each in its unit's colour
//! over its template's extent) and the units as raster rows.

use std::ops::Range;

use dspk_app_api::data::store::Store;
use dspk_app_api::plugin::{Layers, OverlayMark, OverlayUnit, Raster, RasterRow, TraceOverlay};
use dspk_session::session::ViewDoc;
use gpui_kit::App;

use crate::{OVERLAY_MAX_SEC, sorting_of, state};

/// The active view's sorting over `source`: every spike near the window, on its unit's
/// extent channels, over its template's samples; the traces faint.
pub(super) fn trace_overlay(store: &Store, view: &ViewDoc, window_sec: Range<f64>, cx: &App) -> Option<TraceOverlay> {
    if window_sec.end - window_sec.start > OVERLAY_MAX_SEC {
        return None;
    }
    let source = store.view_source(view);
    let source = source.as_str();
    let state = state(cx)?;
    let state = state.read(cx);
    let path = sorting_of(view)?;
    let sorting = state.sorting(&path)?;
    let start = store.sources()?.get(source).start_time_sec;
    let rate = sorting.sample_rate;
    // A view of a channel subset sorted on its own output: the sorting's channel i is the
    // view's i-th channel
    let map: Option<&Vec<usize>> = view.recording.channels.as_ref().filter(|c| sorting.channels == Some(c.len()));
    let palette = store.palette();
    let units = sorting
        .units
        .iter()
        .enumerate()
        .map(|(i, u)| {
            let mut channels: Vec<usize> = u
                .extent
                .channels
                .iter()
                .filter_map(|&c| match map {
                    Some(m) => m.get(c).copied(),
                    None => Some(c),
                })
                .collect();
            channels.sort_unstable();
            OverlayUnit { color: palette.instance(i as u64), channels }
        })
        .collect();
    let (max_before, max_after) =
        sorting.units.iter().fold((0, 0), |(b, a), u| (b.max(u.extent.before), a.max(u.extent.after)));
    let s0 = (((window_sec.start - start) * rate).max(0.0) as u64).saturating_sub(max_after);
    let s1 = ((window_sec.end - start) * rate).max(0.0) as u64 + max_before;
    let ws = store.workspace;
    let marks = sorting
        .in_range(s0, s1)
        .filter_map(|k| {
            let u = sorting.unit_of[k]? as usize;
            if !state.shown_in(ws, u) {
                return None;
            }
            let e = &sorting.units[u].extent;
            let t = sorting.times[k];
            Some(OverlayMark {
                start_sec: start + t.saturating_sub(e.before) as f64 / rate,
                end_sec: start + (t + e.after) as f64 / rate,
                unit: u as u32,
            })
        })
        .collect();
    Some(TraceOverlay { dim: true, units, marks })
}

/// What Explore can draw for `view`.
pub(super) fn layers(_store: &Store, view: &ViewDoc, _cx: &App) -> Layers {
    // A linked sorting gives both: spike times on the traces, units in a raster
    let linked = sorting_of(view).is_some();
    Layers { spikes: linked, units: linked }
}

/// The active view's sorting as raster rows: units by primary channel (depth along the
/// probe), units not followed left out, spikes in the window.
pub(super) fn raster(store: &Store, view: &ViewDoc, window_sec: Range<f64>, cx: &App) -> Option<Raster> {
    let source = store.view_source(view);
    let source = source.as_str();
    let state = state(cx)?;
    let state = state.read(cx);
    let path = sorting_of(view)?;
    let sorting = state.sorting(&path)?;
    let start = store.sources()?.get(source).start_time_sec;
    let rate = sorting.sample_rate;
    let palette = store.palette();
    let ws = store.workspace;
    let mut order: Vec<usize> = sorting.alive().filter(|&u| state.shown_in(ws, u)).collect();
    order.sort_by_key(|&u| (sorting.units[u].info.primary_channel, u));
    let row_of: std::collections::HashMap<usize, usize> = order.iter().enumerate().map(|(r, &u)| (u, r)).collect();
    let mut rows: Vec<RasterRow> = order
        .iter()
        .map(|&u| RasterRow {
            color: palette.instance(u as u64),
            label: format!("Unit {}", sorting.units[u].info.unit_id),
            times: Vec::new(),
        })
        .collect();
    let s0 = ((window_sec.start - start) * rate).max(0.0) as u64;
    let s1 = ((window_sec.end - start) * rate).max(0.0) as u64;
    for k in sorting.in_range(s0, s1) {
        if let Some(&r) = sorting.unit_of[k].and_then(|u| row_of.get(&(u as usize))) {
            rows[r].times.push(start + sorting.times[k] as f64 / rate);
        }
    }
    Some(Raster { rows })
}
