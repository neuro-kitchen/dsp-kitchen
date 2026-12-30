//! Lets the user's agents join the app, when Settings says so: the core of the open project is served
//! on this computer ([`dspk_stream::shared`]), where `dspk mcp`, started for the same folder, finds it
//! and works in the same documents.

use dspk_app_views::data::core::Project;
use dspk_app_views::data::store::{AppEvent, Store};
use dspk_stream::shared::{Shared, share};
use gpui_kit::{App, AppContext as _, Context, Entity, Subscription};

/// Whose project is shared.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Wanted {
    of: Project,
    /// Under whose name an agent's edits are recorded.
    by: String,
}

struct Sharing {
    store: Entity<Store>,
    /// What is shared, or could not be: it is not tried again until something changes.
    now: Option<Wanted>,
    shared: Option<Shared>,
    /// It is being started or stopped.
    busy: bool,
    _store: [Subscription; 2],
}

/// Follows the setting and the open project from now until the app quits.
pub fn install(store: &Entity<Store>, cx: &mut App) {
    let sharing = cx.new(|cx| {
        let subs = [
            cx.observe(store, |s: &mut Sharing, _, cx| s.settle(cx)),
            cx.subscribe(store, |s: &mut Sharing, _, _: &AppEvent, cx| s.settle(cx)),
        ];
        Sharing { store: store.clone(), now: None, shared: None, busy: false, _store: subs }
    });
    sharing.update(cx, |s, cx| s.settle(cx));
    // The file that says where the app is goes with it
    cx.on_app_quit(move |cx| {
        let shared = sharing.update(cx, |s, _| s.shared.take());
        async move { drop(shared) }
    })
    .detach();
}

impl Sharing {
    fn wanted(&self, cx: &App) -> Option<Wanted> {
        let store = self.store.read(cx);
        let recording = store.recording.as_ref().and_then(|r| r.path.as_deref());
        let of = store.session.agents_join.then(|| Project::open(recording)).flatten()?;
        Some(Wanted { of, by: kitchen_services::people::who() })
    }

    /// Shares what is to be shared now, one change at a time and off the UI thread.
    fn settle(&mut self, cx: &mut Context<Self>) {
        if self.busy {
            return;
        }
        let want = self.wanted(cx);
        if want == self.now {
            return;
        }
        // The same person in the same project stays shared: who joined is not sent away
        let same_person = self.now.as_ref().map(|n| &n.by) == want.as_ref().map(|w| &w.by);
        let old = self.shared.take();
        self.now = want.clone();
        self.busy = true;
        let work = cx.background_spawn(async move { start(old, want, same_person) });
        cx.spawn(async move |this, cx| {
            let started = work.await;
            let _ = this.update(cx, |s, cx| {
                s.busy = false;
                let said = match started {
                    Ok((shared, new)) => {
                        s.shared = shared;
                        s.shared.as_ref().filter(|_| new).map(|shared| {
                            format!("Agents can join this app: dspk mcp for {}", shared.folder().display())
                        })
                    }
                    Err(e) => Some(format!("Agents cannot join this app: {e}")),
                };
                if let Some(said) = said {
                    s.store.update(cx, |st, cx| st.set_status(said, cx));
                }
                s.settle(cx);
            });
        })
        .detach();
    }
}

/// Shares `want` in place of `old` (blocking); whether it is another than `old`.
fn start(old: Option<Shared>, want: Option<Wanted>, same_person: bool) -> Result<(Option<Shared>, bool), String> {
    let Some(want) = want else { return Ok((None, false)) };
    let core = want.of.core().map_err(|e| e.to_string())?;
    if let Some(old) = old.filter(|old| same_person && old.folder() == core.folder()) {
        return Ok((Some(old), false));
    }
    let shared = share(core.local().clone(), core.folder(), &want.by).map_err(|e| e.to_string())?;
    Ok((Some(shared), true))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two recordings of one project: the sharing goes on, with whoever joined.
    #[test]
    fn another_recording_of_the_project_keeps_the_sharing() {
        let dir = std::env::temp_dir().join(format!("dspk-sharing-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let want = |by: &str| Some(Wanted { of: Project::Folder(dir.clone()), by: by.into() });
        let file = dir.join(".dspk").join(dspk_stream::shared::SHARED_FILE);
        let (first, new) = start(None, want("ana"), true).unwrap();
        assert!(new && file.is_file());
        let told = std::fs::read(&file).unwrap();
        let (kept, new) = start(first, want("ana"), true).unwrap();
        assert!(!new && std::fs::read(&file).unwrap() == told);
        // Somebody else at the keyboard: agents join again, under that name
        let (other, new) = start(kept, want("bo"), false).unwrap();
        assert!(new && std::fs::read(&file).unwrap() != told);
        let (none, _) = start(other, None, true).unwrap();
        assert!(none.is_none() && !file.exists(), "the file goes with the sharing");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
