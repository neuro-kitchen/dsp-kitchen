//! The part of the recording a source feeds into a pipeline run, in the inspector: kitchen's
//! range chooser (Whole, Visible, an epoch, or typed times), kept on the source node in the
//! session (`start_sec` / `end_sec`), read by Write outputs.

use dspk_session::command::SessionCommand;
use dspk_session::graph::NodeKind;
use gpui_kit::component::v_flex;
use gpui_kit::{
    AppContext as _, Context, Entity, IntoElement, ParentElement as _, Render, Styled as _, Subscription, Window, div,
};
use kitchen_ui::range_input::{RangeChanged, RangeInput};

use crate::data::store::{AppEvent, Store};
use crate::ui::theme::color;
use crate::ui::widgets::Section;

pub struct SourceRange {
    store: Entity<Store>,
    id: String,
    range: Entity<RangeInput>,
    _subs: Vec<Subscription>,
}

impl SourceRange {
    pub fn new(store: Entity<Store>, id: String, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let range = cx.new(|cx| RangeInput::new(None, window, cx));
        let subs = vec![
            cx.subscribe(&range, |this, _, _: &RangeChanged, cx| this.save(cx)),
            cx.subscribe(&store, |this, _, e: &AppEvent, cx| {
                if matches!(e, AppEvent::Document(_) | AppEvent::RecordingChanged | AppEvent::WindowMoved) {
                    this.offer(cx);
                }
            }),
        ];
        let this = Self { store, id, range, _subs: subs };
        // What the session keeps for this source
        if let Some((a, b)) = this.saved(cx) {
            this.range.update(cx, |r, cx| r.set_times(a.unwrap_or(0.0), b, cx));
        }
        this.offer(cx);
        this
    }

    /// The source's recording reference.
    fn recording(&self, cx: &gpui_kit::App) -> Option<dspk_session::session::RecordingRef> {
        match self.store.read(cx).doc.graph.node(&self.id).map(|n| &n.kind) {
            Some(NodeKind::Source { recording }) => Some(recording.clone()),
            _ => None,
        }
    }

    fn saved(&self, cx: &gpui_kit::App) -> Option<(Option<f64>, Option<f64>)> {
        self.recording(cx).filter(|r| r.start_sec.is_some() || r.end_sec.is_some()).map(|r| (r.start_sec, r.end_sec))
    }

    /// Gives the chooser the recording's epochs, the window shown and the length.
    fn offer(&self, cx: &mut Context<Self>) {
        let Some(rec) = self.recording(cx) else { return };
        let (epochs, window, length) = dspk_app_api::ui::range::choices(self.store.read(cx), &rec.path);
        self.range.update(cx, |r, cx| {
            r.set_epochs(epochs, cx);
            r.set_window(window, cx);
            r.set_duration(length, cx);
        });
    }

    /// Keeps the chosen times on the source node (one undo step; nothing when unchanged).
    fn save(&mut self, cx: &mut Context<Self>) {
        let Ok((a, b)) = self.range.read(cx).range(cx) else { return };
        let (start, end) = (Some(a).filter(|a| *a > 0.0), b);
        if self.saved(cx).unwrap_or((None, None)) == (start, end) {
            return;
        }
        let mut graph = self.store.read(cx).doc.graph.clone();
        let Some(node) = graph.nodes.iter_mut().find(|n| n.id == self.id) else { return };
        if let NodeKind::Source { recording } = &mut node.kind {
            recording.start_sec = start;
            recording.end_sec = end;
        }
        self.store.update(cx, |s, cx| {
            if let Err(e) = s.execute(SessionCommand::SetGraph { graph }, cx) {
                s.set_status(format!("The part was not kept: {e}"), cx);
            }
        });
        cx.notify();
    }
}

impl Render for SourceRange {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let label = self.range.read(cx).label(cx);
        Section::new("Part of the recording").child(
            v_flex()
                .gap_1()
                .child(self.range.clone())
                .child(div().text_xs().text_color(color::text_muted()).child(format!("Write outputs reads {label}."))),
        )
    }
}
