use super::settings::s_sources_default;
use super::*;
use crate::screens::explore::components::timeline_tab;

// ----------------------------------------------------------------------------
// Timeline
// ----------------------------------------------------------------------------

/// Pixels of a window-box edge that resize instead of move.
const EDGE: f32 = 6.;
const SPEEDS: [f64; 5] = [0.25, 0.5, 1.0, 2.0, 4.0];

#[derive(Debug, Clone, Copy)]
enum TrackDrag {
    /// Moving the window box: seconds between its start and the pointer.
    Window {
        grab: f64,
    },
    Edge {
        left: bool,
    },
    Scrub,
    /// Marking an area (an epoch to be): where the drag began.
    Mark {
        from: f64,
    },
    /// Moving an edge of the marked area.
    MarkEdge {
        left: bool,
    },
}

/// What a right-click on the track was on.
#[derive(Debug, Clone)]
enum TrackHit {
    Marked(f64, f64),
    Epoch(dspk_session::epoch::EpochDoc),
    Nothing,
}

pub struct TimelinePanel {
    store: Entity<Store>,
    dock: DockToggle,
    /// Activity per overview column (and the width it was computed for); kept visible while a
    /// throttled refresh updates it.
    activity: Option<(usize, Rc<Vec<f32>>)>,
    activity_dirty: bool,
    activity_in_flight: bool,
    last_activity_at: Option<web_time::Instant>,
    activity_raw_done: u64,
    focus: FocusHandle,
    track: Rc<Cell<Bounds<Pixels>>>,
    drag: Option<TrackDrag>,
    /// The marked area (s), until saved as an epoch or cleared; a plain drag marks while on.
    marked: Option<(f64, f64)>,
    marking: bool,
    hit: Rc<std::cell::RefCell<TrackHit>>,
    _sub: Subscription,
}

side_panel!(TimelinePanel, "dspk-app.timeline", "Timeline");

impl TimelinePanel {
    pub fn new(store: Entity<Store>, dock: DockToggle, cx: &mut Context<Self>) -> Self {
        let sub = cx.subscribe(&store, |this, store, e: &AppEvent, cx| {
            match e {
                AppEvent::RecordingChanged | AppEvent::PaletteChanged => {
                    this.activity = None;
                    this.activity_dirty = true;
                    this.last_activity_at = None;
                    this.activity_raw_done = 0;
                }
                AppEvent::PyramidProgress(_) => {
                    // Only refresh raw activity when the default raw dataset's pyramid advances,
                    // not on derived processed pyramid pages; keep existing bars visible meanwhile.
                    let raw_done = s_sources_default(&store, cx).map(|ds| ds.signal().progress().done);
                    if raw_done.is_some_and(|d| d != this.activity_raw_done) {
                        this.activity_dirty = true;
                    }
                }
                _ => {}
            }
            if matches!(
                e,
                AppEvent::WindowMoved
                    | AppEvent::PlaybackChanged
                    | AppEvent::RecordingChanged
                    | AppEvent::PyramidProgress(_)
                    | AppEvent::PaletteChanged
            ) {
                this.refresh_activity(cx);
                cx.notify();
            }
        });
        Self {
            store,
            dock,
            activity: None,
            activity_dirty: true,
            activity_in_flight: false,
            last_activity_at: None,
            activity_raw_done: 0,
            focus: cx.focus_handle(),
            track: Rc::new(Cell::new(Bounds::default())),
            drag: None,
            marked: None,
            marking: false,
            hit: Rc::new(std::cell::RefCell::new(TrackHit::Nothing)),
            _sub: sub,
        }
    }

    /// Time under `x` of the track.
    fn time_at(&self, x: Pixels, cx: &App) -> f64 {
        let b = self.track.get();
        let w = b.size.width.as_f32().max(1.0);
        (((x - b.origin.x).as_f32() / w).clamp(0.0, 1.0) as f64) * self.store.read(cx).timeline.total_duration_sec
    }

    fn on_down(&mut self, e: &MouseDownEvent, _: &mut Window, cx: &mut Context<Self>) {
        let b = self.track.get();
        if !b.contains(&e.position) {
            return;
        }
        let tl = self.store.read(cx).timeline.clone();
        let total = tl.total_duration_sec.max(1e-9);
        let w = b.size.width.as_f32();
        let x = (e.position.x - b.origin.x).as_f32();
        let (x0, x1) = (
            (tl.window_start_sec / total) as f32 * w,
            ((tl.window_start_sec + tl.visible_window_sec) / total) as f32 * w,
        );
        let t = self.time_at(e.position.x, cx);
        // The marked area's edges, then a new mark (Shift+drag, or Mark on)
        if let Some((m0, m1)) = self.marked {
            let (mx0, mx1) = ((m0 / total) as f32 * w, (m1 / total) as f32 * w);
            if (x - mx0).abs() <= EDGE || (x - mx1).abs() <= EDGE {
                self.drag = Some(TrackDrag::MarkEdge { left: (x - mx0).abs() <= (x - mx1).abs() });
                cx.stop_propagation();
                return;
            }
        }
        if e.modifiers.shift || self.marking {
            self.marked = Some((t, t));
            self.drag = Some(TrackDrag::Mark { from: t });
            cx.stop_propagation();
            cx.notify();
            return;
        }
        self.drag = Some(if (x - x0).abs() <= EDGE {
            TrackDrag::Edge { left: true }
        } else if (x - x1).abs() <= EDGE {
            TrackDrag::Edge { left: false }
        } else if x > x0 && x < x1 {
            TrackDrag::Window { grab: t - tl.window_start_sec }
        } else {
            self.store.update(cx, |s, cx| s.scrub_to(t, cx));
            TrackDrag::Scrub
        });
        cx.stop_propagation();
    }

    fn on_move(&mut self, e: &MouseMoveEvent, _: &mut Window, cx: &mut Context<Self>) {
        let Some(drag) = self.drag else { return };
        if e.pressed_button != Some(MouseButton::Left) {
            self.drag = None;
            return;
        }
        let t = self.time_at(e.position.x, cx);
        match drag {
            TrackDrag::Mark { from } => {
                self.marked = Some((from.min(t), from.max(t)));
                cx.notify();
                return;
            }
            TrackDrag::MarkEdge { left } => {
                if let Some((a, b)) = self.marked {
                    self.marked = Some(if left { (t.min(b), b) } else { (a, t.max(a)) });
                }
                cx.notify();
                return;
            }
            _ => {}
        }
        self.store.update(cx, |s, cx| {
            let (a, span) = (s.timeline.window_start_sec, s.timeline.visible_window_sec);
            match drag {
                TrackDrag::Window { grab } => s.set_window(t - grab, t - grab + span, cx),
                TrackDrag::Edge { left: true } => s.set_window(t.min(a + span - 0.005), a + span, cx),
                TrackDrag::Edge { left: false } => s.set_window(a, t.max(a + 0.005), cx),
                TrackDrag::Scrub => s.scrub_to(t, cx),
                TrackDrag::Mark { .. } | TrackDrag::MarkEdge { .. } => {}
            }
        });
    }

    fn on_up(&mut self, _: &MouseUpEvent, _: &mut Window, cx: &mut Context<Self>) {
        if matches!(self.drag, Some(TrackDrag::Mark { .. })) && self.marked.is_some_and(|(a, b)| b - a < 1e-4) {
            self.marked = None;
            cx.notify();
        }
        self.drag = None;
    }

    /// What a right-click at `x` is on (read by the track's menu).
    fn on_right(&mut self, e: &MouseDownEvent, _: &mut Window, cx: &mut Context<Self>) {
        let t = self.time_at(e.position.x, cx);
        let s = self.store.read(cx);
        let open = s.recording.as_ref().and_then(|r| r.path.clone());
        let hit = match self.marked {
            Some((a, b)) if t >= a && t <= b => TrackHit::Marked(a, b),
            _ => s
                .doc
                .epochs
                .iter()
                .find(|ep| Some(&ep.recording) == open.as_ref() && t >= ep.start_sec && t <= ep.end_sec)
                .cloned()
                .map_or(TrackHit::Nothing, TrackHit::Epoch),
        };
        *self.hit.borrow_mut() = hit;
    }
}

/// The overview's state beside the time readout: a small bar and "Overview 19 % · 2 min left"
/// while it builds (the bar and the words say it, not the colour alone), "Overview ready" for a
/// few seconds after; hovering explains it.
fn overview_status(s: &Store, cx: &App) -> Option<gpui_kit::AnyElement> {
    let label = s.pyramid_label()?;
    let t = cx.theme();
    let (accent, track, muted) = (t.primary, t.border, t.muted_foreground);
    let detail = s.pyramid_detail();
    let bar = s.pyramid_status().map(|(fraction, _)| {
        div()
            .w(px(48.))
            .h(px(4.))
            .rounded_full()
            .bg(track)
            .overflow_hidden()
            .child(div().h_full().w(relative(fraction as f32)).bg(accent))
    });
    let ready = bar.is_none();
    let el = h_flex()
        .id("building-overview")
        .gap_1p5()
        .items_center()
        .children(bar)
        .children(ready.then(|| Icon::new(IconName::Check).xsmall().text_color(muted)))
        .child(div().text_xs().text_color(if ready { muted } else { t.foreground }).whitespace_nowrap().child(label));
    Some(match detail {
        Some(text) => el
            .tooltip(move |w, cx| gpui_kit::component::tooltip::Tooltip::new(text.clone()).build(w, cx))
            .into_any_element(),
        None => el.into_any_element(),
    })
}

impl TimelinePanel {
    /// The time readout, also visible while the timeline is folded down to its header.
    fn header_extra(&self, cx: &App) -> Option<gpui_kit::AnyElement> {
        let s = self.store.read(cx);
        let muted = cx.theme().muted_foreground;
        Some(
            h_flex()
                .gap_3()
                .child(div().text_xs().text_color(muted).child(s.timeline.format_time_readout()))
                .children(overview_status(s, cx))
                .into_any_element(),
        )
    }

    /// Columns of activity across the track (~2 px each).
    fn columns(&self) -> usize {
        (self.track.get().size.width.as_f32() / 2.0).round().max(1.0) as usize
    }

    /// Computes the activity bars again when the track's width or the raw overview changed: once a
    /// second at most while the raw pyramid builds, so its ticks never thrash the background
    /// thread; the bars shown stay until the new ones are there.
    fn refresh_activity(&mut self, cx: &mut Context<Self>) {
        let columns = self.columns();
        // Not laid out yet (a folded panel)
        if columns <= 1 || self.activity_in_flight {
            return;
        }
        let complete = self.store.read(cx).pyramid_status().is_none();
        let due = self.last_activity_at.is_none_or(|t| t.elapsed().as_secs_f64() >= 1.0 || complete);
        if self.activity.as_ref().is_some_and(|(w, _)| *w == columns) && !(self.activity_dirty && due) {
            return;
        }
        self.activity_dirty = false;
        self.last_activity_at = Some(web_time::Instant::now());
        let kept = self.activity.take().map(|(_, v)| v).unwrap_or_default();
        self.activity = Some((columns, kept));
        let Some(ds) = s_sources_default(&self.store, cx) else { return };
        self.activity_in_flight = true;
        let done_before = ds.signal().progress().done;
        cx.spawn(async move |this, cx| {
            let values =
                cx.background_spawn(async move { crate::data::recording::dataset::activity(&ds, columns) }).await;
            let _ = this.update(cx, |panel, cx| {
                panel.activity_in_flight = false;
                // Another recording since: those bars are not its own
                if panel.activity.as_ref().is_some_and(|(w, _)| *w == columns) {
                    panel.activity = Some((columns, Rc::new(values)));
                    panel.activity_raw_done = done_before;
                    if s_sources_default(&panel.store, cx).is_some_and(|d| d.signal().progress().done != done_before) {
                        panel.activity_dirty = true;
                    }
                }
                // The width, the recording or the overview may have changed meanwhile
                panel.refresh_activity(cx);
                cx.notify();
            });
        })
        .detach();
    }

    /// Play, step, jump, loop, speed; the live source's bar; Mark.
    fn transport(&self, tl: &dspk_session::timeline::TimelineState, cx: &Context<Self>) -> gpui_kit::Div {
        let store = self.store.clone();
        let act = move |f: fn(&mut Store, &mut Context<Store>)| {
            let store = store.clone();
            move |_: &gpui_kit::ClickEvent, _: &mut Window, cx: &mut App| store.update(cx, f)
        };
        use gpui_kit::assets::IconName as Lucide;
        let speed_ix = SPEEDS.iter().position(|v| (*v - tl.playback_speed).abs() < 1e-9);
        let speed = {
            let store = self.store.clone();
            MenuSelect::new(
                "speed",
                SPEEDS.iter().map(|v| SharedString::from(format!("{v}×"))).collect(),
                speed_ix,
                move |i, _, cx| store.update(cx, |s, cx| s.set_speed(SPEEDS[i], cx)),
            )
        };
        h_flex()
            .gap_0p5()
            .child(
                icon_button("jump-start", Lucide::SkipBack, "Start of the recording (Home)")
                    .on_click(act(Store::jump_to_start)),
            )
            .child(icon_button("step-back", Lucide::StepBack, "Step back").on_click(act(|s, cx| s.step(false, cx))))
            .child(
                Button::new("play")
                    .small()
                    .primary()
                    .icon(if tl.is_playing { IconName::Pause } else { IconName::Play })
                    .tooltip(if tl.is_playing { "Pause (Space)" } else { "Play (Space)" })
                    .on_click(act(Store::toggle_play)),
            )
            .child(
                icon_button("step-forward", Lucide::StepForward, "Step forward")
                    .on_click(act(|s, cx| s.step(true, cx))),
            )
            .child(
                icon_button("jump-end", Lucide::SkipForward, "End of the recording (End)")
                    .on_click(act(Store::jump_to_end)),
            )
            .child(
                icon_button(
                    "loop",
                    Lucide::Repeat,
                    if tl.loop_playback { "Looping: on (L)" } else { "Looping: off (L)" },
                )
                .selected(tl.loop_playback)
                .on_click(act(Store::toggle_loop)),
            )
            .child(speed)
            .children(self.store.read(cx).live.as_ref().map(|live| {
                // The live source's bar: its state, Preview / Record / Stop / Mark, Live
                let (state, may_control) = live
                    .control
                    .as_ref()
                    .map_or((crate::ui::widgets::LiveState::Unknown, false), |c| ((c.state)(), (c.may_control)()));
                let store = self.store.clone();
                crate::ui::widgets::live_bar(
                    "live",
                    live.label.clone(),
                    state,
                    live.follow,
                    may_control,
                    move |a, _, cx| store.update(cx, |s, cx| s.live_action(a, cx)),
                )
            }))
            .child({
                let marking = self.marking;
                Button::new("mark-epoch")
                    .small()
                    .ghost()
                    .icon(Icon::new(Lucide::ChartGantt))
                    .label("Mark")
                    .selected(marking)
                    .tooltip("Mark an epoch: drag on the track (or Shift+drag any time), then right-click it → Save")
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.marking = !this.marking;
                        cx.notify();
                    }))
            })
    }

    /// The track's right-click menu, by what was under the pointer ([`Self::on_right`]).
    fn track_menu(
        &self,
        cx: &Context<Self>,
    ) -> impl Fn(PopupMenu, &mut Window, &mut Context<PopupMenu>) -> PopupMenu + 'static + use<> {
        let (hit, store, me) = (self.hit.clone(), self.store.clone(), cx.entity().downgrade());
        move |m: PopupMenu, _, _| match hit.borrow().clone() {
            TrackHit::Marked(a, b) => {
                let (store, me, me2) = (store.clone(), me.clone(), me.clone());
                m.item(PopupMenuItem::new("Save as epoch…").on_click(move |_, _, cx| {
                    store.update(cx, |s, cx| {
                        if let Some(path) = s.recording.as_ref().and_then(|r| r.path.clone()) {
                            let epoch = dspk_session::epoch::EpochDoc {
                                id: String::new(),
                                recording: path,
                                name: String::new(),
                                kind: "stimulus".into(),
                                start_sec: a,
                                end_sec: b,
                                notes: String::new(),
                            };
                            s.open_floating(crate::data::store::Floating::Epoch(epoch), cx);
                        }
                    });
                    let _ = me.update(cx, |p, cx| {
                        p.marked = None;
                        cx.notify();
                    });
                }))
                .item(PopupMenuItem::new("Clear the mark").on_click(move |_, _, cx| {
                    let _ = me2.update(cx, |p, cx| {
                        p.marked = None;
                        cx.notify();
                    });
                }))
            }
            TrackHit::Epoch(e) => {
                let (store, store2, e2) = (store.clone(), store.clone(), e.clone());
                m.label(e.name.clone())
                    .item(PopupMenuItem::new("Edit…").on_click(move |_, _, cx| {
                        store.update(cx, |s, cx| s.open_floating(crate::data::store::Floating::Epoch(e.clone()), cx))
                    }))
                    .item(PopupMenuItem::new("Delete").on_click(move |_, _, cx| {
                        let _ = store2.update(cx, |s, cx| {
                            s.execute(dspk_session::command::SessionCommand::RemoveEpoch { id: e2.id.clone() }, cx)
                        });
                    }))
            }
            TrackHit::Nothing => {
                let store = store.clone();
                m.item(
                    PopupMenuItem::new("New epoch from the visible window…")
                        .on_click(move |_, _, cx| timeline_tab::new_epoch(&store, cx)),
                )
            }
        }
    }

    fn body(&mut self, _: &mut Window, cx: &mut Context<Self>) -> gpui_kit::AnyElement {
        let s = self.store.read(cx);
        let tl = s.timeline.clone();
        let open = s.recording.is_some();
        let t = cx.theme();
        let (muted, border, accent, fg) = (t.muted_foreground, t.border, t.primary, t.foreground);
        let transport = self.transport(&tl, cx);
        // Epochs of the open recording, and the marked area (fractions of the track)
        let open_path = s.recording.as_ref().and_then(|r| r.path.clone());
        let epoch_bands: Vec<(f32, f32, gpui_kit::Hsla, String)> = s
            .doc
            .epochs
            .iter()
            .filter(|e| Some(&e.recording) == open_path.as_ref())
            .map(|e| {
                (
                    ((e.start_sec / tl.total_duration_sec.max(1e-9)) as f32),
                    (((e.end_sec - e.start_sec) / tl.total_duration_sec.max(1e-9)) as f32),
                    timeline_tab::epoch_color(&e.kind),
                    e.name.clone(),
                )
            })
            .collect();
        let marked = self.marked.map(|(a, b)| {
            (((a / tl.total_duration_sec.max(1e-9)) as f32), (((b - a) / tl.total_duration_sec.max(1e-9)) as f32))
        });
        // Activity of the whole recording behind the window box
        let activity = self.activity.as_ref().map(|(_, v)| v.clone()).unwrap_or_default();
        // While the overview builds: which parts are built, as a band along the track's foot
        let built = self.store.read(cx).pyramid_built((self.columns() / 2).max(1));
        let palette = self.store.read(cx).palette();
        let bar = color(palette.text).opacity(0.55);

        let total = tl.total_duration_sec.max(1e-9);
        let (a, b) =
            ((tl.window_start_sec / total) as f32, ((tl.window_start_sec + tl.visible_window_sec) / total) as f32);
        let p = (tl.current_time_sec / total) as f32;
        let (cell, me) = (self.track.clone(), cx.weak_entity());
        let track = div()
            .id("overview")
            .h(px(30.))
            .w_full()
            .relative()
            .rounded_md()
            .border_1()
            .border_color(border)
            .bg(color(self.store.read(cx).palette().background))
            .overflow_hidden()
            .cursor(CursorStyle::PointingHand)
            .on_mouse_down(MouseButton::Left, cx.listener(Self::on_down))
            .on_mouse_move(cx.listener(Self::on_move))
            .on_mouse_up(MouseButton::Left, cx.listener(Self::on_up))
            .child(
                canvas(
                    move |bounds, _, cx| {
                        let before = cell.replace(bounds);
                        if before.size.width != bounds.size.width {
                            cx.defer(move |cx| {
                                let _ = me.update(cx, |p, cx| p.refresh_activity(cx));
                            });
                        }
                    },
                    move |bounds, _, window, _| {
                        let n = activity.len();
                        if n == 0 {
                            return;
                        }
                        let w = bounds.size.width / n as f32;
                        for (i, v) in activity.iter().enumerate() {
                            if !v.is_finite() || *v <= 0.0 {
                                continue;
                            }
                            let h = bounds.size.height * v.min(1.0);
                            let origin = gpui_kit::point(
                                bounds.origin.x + w * i as f32,
                                bounds.origin.y + bounds.size.height - h,
                            );
                            window.paint_quad(gpui_kit::fill(Bounds { origin, size: gpui_kit::size(w, h) }, bar));
                        }
                    },
                )
                .absolute()
                .size_full(),
            )
            .children(built.map(|built| {
                let (have, missing) = (accent.opacity(0.85), border);
                canvas(
                    |_, _, _| {},
                    move |bounds, _, window, _| {
                        let n = built.len().max(1);
                        let (w, h) = (bounds.size.width / n as f32, px(3.));
                        let y = bounds.origin.y + bounds.size.height - h;
                        for (i, b) in built.iter().enumerate() {
                            let origin = gpui_kit::point(bounds.origin.x + w * i as f32, y);
                            window.paint_quad(gpui_kit::fill(
                                Bounds { origin, size: gpui_kit::size(w, h) },
                                if *b { have } else { missing },
                            ));
                        }
                    },
                )
                .absolute()
                .size_full()
            }))
            .child(
                div()
                    .id("overview-window")
                    .absolute()
                    .top_0()
                    .bottom_0()
                    .left(relative(a))
                    .w(relative((b - a).max(0.004)))
                    .min_w(px(6.))
                    .rounded_sm()
                    .bg(accent.opacity(0.28))
                    .cursor(CursorStyle::ResizeLeftRight)
                    .overflow_hidden()
                    .flex()
                    .items_center()
                    .justify_center()
                    .text_xs()
                    .text_color(fg)
                    .child(crate::data::store::duration(tl.visible_window_sec)),
            )
            .children(epoch_bands.into_iter().map(|(a, w, c, name)| {
                div()
                    .absolute()
                    .top_0()
                    .bottom_0()
                    .left(relative(a))
                    .w(relative(w.max(0.002)))
                    .rounded_sm()
                    .bg(c.opacity(0.24))
                    .overflow_hidden()
                    .px_1()
                    .text_xs()
                    .text_color(fg)
                    .child(name)
            }))
            .children(marked.map(|(a, w)| {
                div()
                    .id("marked-area")
                    .absolute()
                    .top_0()
                    .bottom_0()
                    .left(relative(a))
                    .w(relative(w.max(0.002)))
                    .bg(accent.opacity(0.18))
                    .border_x_2()
                    .border_color(fg)
                    .cursor(CursorStyle::ResizeLeftRight)
            }))
            .child(
                div()
                    .absolute()
                    .top_0()
                    .bottom_0()
                    .left(relative(p))
                    .w(px(2.))
                    .bg(color(self.store.read(cx).palette().playhead)),
            )
            .on_mouse_down(MouseButton::Right, cx.listener(Self::on_right))
            .context_menu(self.track_menu(cx));
        let ruler =
            h_flex().justify_between().children((0..=4).map(|q| {
                div().text_xs().text_color(muted).child(crate::data::store::duration(total * q as f64 / 4.0))
            }));

        v_flex()
            .id("timeline-panel")
            .test_support()
            .size_full()
            .gap_1p5()
            .px_3()
            .py_2()
            .when(!open, |d| d.opacity(0.5))
            .child(h_flex().gap_3().child(transport))
            .child(track)
            .child(ruler)
            .into_any_element()
    }
}
