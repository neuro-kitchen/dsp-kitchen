//! The bars under the toolbar about edits that are not saved. After a refused save the curation, or
//! the sorting, was written by something else since it was read: nothing is overwritten, the user
//! picks what goes on. After a server started again there may be edits that could not be made again:
//! they are kept until the user downloads or discards them.

use super::*;

impl CurationWorkspace {
    /// The bar of a refused save.
    pub(super) fn conflict_bar(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        let (path, st) = (self.sorting_path(cx)?, state(cx)?);
        let said = format!("Not saved: {}", st.read(cx).conflict(&path)?);
        let (discarded, kept) = ((st.clone(), path.clone()), (st, path));
        let bar = bar("curation-conflict", said, cx)
            .child(
                Button::new("curation-conflict-discard")
                    .ghost()
                    .small()
                    .label("Discard and read the file again")
                    .tooltip("Throws away the edits not saved, and goes on from what the files hold now")
                    .on_click(move |_, _, cx| discarded.0.update(cx, |s, cx| s.discard(&discarded.1, cx))),
            )
            .child(
                Button::new("curation-conflict-keep")
                    .ghost()
                    .small()
                    .label("Keep editing")
                    .tooltip("Goes on with these edits: they are still not saved")
                    .on_click(move |_, _, cx| kept.0.update(cx, |s, cx| s.keep_editing(&kept.1, cx))),
            );
        Some(bar.into_any_element())
    }
    /// The bar of edits that could not be made again after a server started again.
    pub(super) fn kept_bar(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        let (path, st) = (self.sorting_path(cx)?, state(cx)?);
        let (why, edits) = st.read(cx).kept(&path)?;
        let said =
            format!("Edits nobody had saved could not be made again: {why}. Their log ({edits} edits) is kept here.");
        let (given, discarded) = ((st.clone(), path.clone()), (st, path));
        let bar = bar("curation-kept", said, cx)
            .child(
                Button::new("curation-kept-download")
                    .ghost()
                    .small()
                    .label("Download them")
                    .tooltip("As a curation file, with the saved edits they were made after")
                    .on_click(move |_, _, cx| given.0.update(cx, |s, cx| s.download_kept(&given.1, cx))),
            )
            .child(
                Button::new("curation-kept-discard")
                    .ghost()
                    .small()
                    .label("Discard them")
                    .tooltip("Goes on with the curation as it is shown")
                    .on_click(move |_, _, cx| discarded.0.update(cx, |s, cx| s.discard_kept(&discarded.1, cx))),
            );
        Some(bar.into_any_element())
    }
}

/// A bar that says `said`; its buttons follow.
fn bar(id: &'static str, said: String, cx: &App) -> gpui_kit::Stateful<gpui_kit::Div> {
    h_flex()
        .id(id)
        .flex_none()
        .gap_2()
        .px_3()
        .py_1()
        .rounded(px(RADIUS_LG))
        .bg(cx.theme().background)
        .border_1()
        .border_color(cx.theme().warning)
        .child(div().flex_1().min_w_0().text_sm().child(SharedString::from(said)))
}
