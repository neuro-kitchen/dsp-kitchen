//! Opening a sorting: attached to a view (a file dialog, a page's picked files, the page's
//! server), or on its own for Curate.

use std::path::PathBuf;

use dspk_app_api::data::store::Store;
use gpui_kit::{App, Context, Entity, PathPromptOptions, Window};

use super::link;
use crate::state;

/// From inside the store: the Spike sorting workspace in Curate mode (the mode is set once the
/// store's update ends: the plugin's state reads the store).
fn curate_here(s: &mut Store, cx: &mut gpui_kit::Context<Store>) {
    cx.defer(|cx| crate::spikes::mode::set(crate::spikes::Mode::Curate, cx));
    s.set_workspace(dspk_app_api::navigation::route::Workspace::Sorting, cx);
}

/// Picks a `.sorting.zarr` folder, or a Phy / Kilosort folder (imported as a `.sorting.zarr`
/// next to it, once), links it to view `view` and opens it in Curation.
pub fn pick_and_attach(store: &Entity<Store>, view: String, cx: &mut App) {
    // A browser page: the folder's files are read into memory, the sorting computed on here
    if dspk_app_api::platform::remote::runs_alone() {
        pick_into_page(store, view, cx);
        return;
    }
    if !dspk_app_api::platform::LOCAL_FILES {
        store.update(cx, |s, cx| s.set_status("Sortings open in the desktop app for now", cx));
        return;
    }
    let rx = cx.prompt_for_paths(PathPromptOptions {
        files: false,
        directories: true,
        multiple: false,
        prompt: Some("Open a sorting (.sorting.zarr or Phy folder)".into()),
    });
    let store = store.clone();
    cx.spawn(async move |cx| {
        let Ok(Ok(Some(paths))) = rx.await else { return };
        let Some(path) = paths.into_iter().next() else { return };
        let path = if neuro_io::phy::PhyFolder::is_phy_folder(&path) {
            let folder = path.clone();
            match cx.background_executor().spawn(async move { dspk_synapse::curation::phy::import_phy(&folder) }).await
            {
                Ok(imported) => {
                    let note = format!("Phy folder imported as {}", dspk_session::paths::short_path(&imported));
                    let _ = store.update(cx, |s, cx| s.set_status(note, cx));
                    imported
                }
                Err(e) => {
                    let _ = store.update(cx, |s, cx| s.set_status(format!("Phy folder not imported: {e:#}"), cx));
                    return;
                }
            }
        } else {
            path
        };
        // A sorting is curated: Curation shows it
        let _ = store.update(cx, |s, cx| {
            link(s, &view, path, cx);
            curate_here(s, cx);
        });
    })
    .detach();
}

/// A browser page: picks a `.sorting.zarr` or Phy folder, reads its files into memory, loads the sorting
/// from them (on a worker thread) and links it to `view` under the folder's name; Curation opens.
fn pick_into_page(store: &Entity<Store>, view: String, cx: &mut App) {
    let Some(state) = state(cx) else { return };
    let store = store.clone();
    cx.spawn(async move |cx| {
        let picked = dspk_app_api::platform::remote::pick_folder_bytes(
            dspk_synapse::curation::sorting::SortingData::reads_picked_file,
        )
        .await;
        let (name, files) = match picked {
            Ok(Some(folder)) => folder,
            Ok(None) => return,
            Err(e) => {
                let _ = store.update(cx, |s, cx| s.set_status(format!("Sorting not read: {e:#}"), cx));
                return;
            }
        };
        let _ = store.update(cx, |s, cx| s.set_status(format!("Reading {name}…"), cx));
        let task_name = name.clone();
        let loaded = cx
            .background_executor()
            .spawn(async move { dspk_synapse::curation::sorting::SortingData::load_picked(&task_name, files) })
            .await;
        let path = PathBuf::from(&name);
        match loaded {
            Ok(data) => {
                let ours = path.clone();
                // Linked once it is open: a view would look for a linked sorting on a disk
                let shown = move |_: &mut crate::SynapseState, cx: &mut Context<crate::SynapseState>| {
                    cx.defer(move |cx| {
                        store.update(cx, |s, cx| {
                            link(s, &view, path, cx);
                            curate_here(s, cx);
                        });
                    });
                };
                let _ = state.update(cx, |st, cx| st.hand(ours, data, shown, cx));
            }
            Err(e) => {
                let _ = store.update(cx, |s, cx| s.set_status(format!("{name}: {e:#}"), cx));
            }
        }
    })
    .detach();
}

/// Opens a sorting directly from Curation's empty state (works with or without an open recording,
/// on desktop, standalone browser, or served browser).
pub fn open_sorting_for_curation(store: &Entity<Store>, window: &mut Window, cx: &mut App) {
    if dspk_app_api::platform::remote::served() {
        store.update(cx, |s, cx| s.set_status("Pick a sorting on the server: Curate", cx));
        dspk_app_api::commands::run_command("file.open_server", window, cx);
        return;
    }
    if let Some(view) = store.read(cx).active_view().map(|v| v.id.clone()) {
        pick_and_attach(store, view, cx);
        return;
    }
    if dspk_app_api::platform::remote::runs_alone() {
        let Some(state) = state(cx) else { return };
        let store = store.clone();
        cx.spawn(async move |cx| {
            let picked = dspk_app_api::platform::remote::pick_folder_bytes(
                dspk_synapse::curation::sorting::SortingData::reads_picked_file,
            )
            .await;
            let (name, files) = match picked {
                Ok(Some(folder)) => folder,
                Ok(None) => return,
                Err(e) => {
                    let _ = store.update(cx, |s, cx| s.set_status(format!("Sorting not read: {e:#}"), cx));
                    return;
                }
            };
            let task_name = name.clone();
            let loaded = cx
                .background_executor()
                .spawn(async move { dspk_synapse::curation::sorting::SortingData::load_picked(&task_name, files) })
                .await;
            let path = PathBuf::from(&name);
            match loaded {
                Ok(data) => {
                    let ours = path.clone();
                    let shown = move |st: &mut crate::SynapseState, cx: &mut Context<crate::SynapseState>| {
                        st.standalone_sorting = Some(path);
                        cx.defer(move |cx| store.update(cx, |s, cx| curate_here(s, cx)));
                    };
                    let _ = state.update(cx, |st, cx| st.hand(ours, data, shown, cx));
                }
                Err(e) => {
                    let _ = store.update(cx, |s, cx| s.set_status(format!("{name}: {e:#}"), cx));
                }
            }
        })
        .detach();
        return;
    }
    if !dspk_app_api::platform::LOCAL_FILES {
        store.update(cx, |s, cx| s.set_status("Sortings open in the desktop app for now", cx));
        return;
    }
    let rx = cx.prompt_for_paths(PathPromptOptions {
        files: false,
        directories: true,
        multiple: false,
        prompt: Some("Open a sorting (.sorting.zarr or Phy folder)".into()),
    });
    let store = store.clone();
    cx.spawn(async move |cx| {
        let Ok(Ok(Some(paths))) = rx.await else { return };
        let Some(path) = paths.into_iter().next() else { return };
        let path = if neuro_io::phy::PhyFolder::is_phy_folder(&path) {
            let folder = path.clone();
            match cx.background_executor().spawn(async move { dspk_synapse::curation::phy::import_phy(&folder) }).await
            {
                Ok(imported) => imported,
                Err(e) => {
                    let _ = store.update(cx, |s, cx| s.set_status(format!("Phy folder not imported: {e:#}"), cx));
                    return;
                }
            }
        } else {
            path
        };
        // Its recording, when its run record names one that is there: opened with it
        let recording = dspk_electrophysiology::sorting::record::recording(&path).filter(|r| r.exists());
        let _ = cx.update(|cx| {
            let Some(st) = state(cx) else { return };
            match recording {
                Some(rec) => {
                    st.update(cx, |st, _| st.opening_with = Some((rec.clone(), path)));
                    store.update(cx, |s, cx| s.open(rec, cx));
                }
                None => {
                    st.update(cx, |st, cx| st.set_standalone_sorting(path, cx));
                    crate::spikes::mode::open_curate(&store, cx);
                }
            }
        });
    })
    .detach();
}

/// A page served by a server: links the sorting at `path` (under the server's data root) to the
/// active view (or opens standalone if no recording is open yet) and opens Curation.
pub fn open_server_sorting(store: &Entity<Store>, path: String, cx: &mut App) {
    let path = PathBuf::from(path);
    let has_view = store.read(cx).active_view().is_some();
    if let Some(st) = state(cx) {
        st.update(cx, |st, cx| {
            if !has_view {
                st.standalone_sorting = Some(path.clone());
            }
            st.load(path.clone(), cx);
        });
    }
    store.update(cx, |s, cx| {
        if let Some(view) = s.active_view().map(|v| v.id.clone()) {
            link(s, &view, path, cx);
        }
        curate_here(s, cx);
    });
}
