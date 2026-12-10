use super::*;

// ----------------------------------------------------------------------------
// Channels
// ----------------------------------------------------------------------------

pub struct ChannelsPanel {
    explore: Entity<ExploreVm>,
    dock: DockToggle,
    focus: FocusHandle,
    /// One field: a number or site filters the list; a range (`0-31, 40`) + Enter shows those.
    filter: Entity<InputState>,
    range_error: Option<String>,
    /// Groups unfolded, by index (the first one when a recording opens).
    expanded: std::collections::HashSet<usize>,
    _subs: Vec<Subscription>,
}

/// Channels per group when the recording has one group (or no layout): compact chunks of 8.
const CHANNEL_BLOCK: usize = 8;
/// Row height (8 pt grid).
const ROW_H: f32 = 24.;

/// A row of the channel tree.
#[derive(Debug, Clone, Copy)]
enum TreeRow {
    /// Group `g`: channels shown of it, of all, and whether it is unfolded.
    Group {
        g: usize,
        on: usize,
        of: usize,
        open: bool,
    },
    Channel(usize),
}

side_panel!(ChannelsPanel, "dspk-app.channels", "Channels");

/// Whether `text` is a range expression (`0-31, 40`) rather than a filter.
fn is_range(text: &str) -> bool {
    text.contains('-') || text.contains(',')
}

impl ChannelsPanel {
    pub fn new(explore: Entity<ExploreVm>, dock: DockToggle, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let filter = cx.new(|cx| InputState::new(window, cx).placeholder("Find, or show 0-31, 40 ⏎"));
        let store = explore.read(cx).store().clone();
        let store_ev = store.clone();
        let subs = vec![
            cx.observe(&explore, |_, _, cx| cx.notify()),
            cx.subscribe(&explore, |_, _, _: &ExploreEvent, cx| cx.notify()),
            cx.subscribe(&store, move |this, _, e: &AppEvent, cx| {
                if matches!(e, AppEvent::RecordingChanged) {
                    let small = store_ev.read(cx).sources().is_some_and(|s| s.default_entry().channels <= 2);
                    this.expanded = if small { [0].into_iter().collect() } else { Default::default() };
                }
                if matches!(e, AppEvent::SelectionChanged(_) | AppEvent::RecordingChanged | AppEvent::Picked) {
                    cx.notify();
                }
            }),
            cx.subscribe(&filter, |this, state, e: &InputEvent, cx| match e {
                InputEvent::Change => {
                    this.range_error = None;
                    cx.notify();
                }
                InputEvent::PressEnter { .. } => {
                    let text = state.read(cx).value().to_string();
                    if is_range(&text) {
                        this.apply_ranges(&text, cx);
                    }
                }
                _ => {}
            }),
        ];
        let small = store.read(cx).sources().is_some_and(|s| s.default_entry().channels <= 2);
        Self {
            explore,
            dock,
            focus: cx.focus_handle(),
            filter,
            range_error: None,
            expanded: if small { [0].into_iter().collect() } else { Default::default() },
            _subs: subs,
        }
    }

    fn store(&self, cx: &App) -> Entity<Store> {
        self.explore.read(cx).store().clone()
    }

    fn pinned_vm(&self, cx: &App) -> Option<Entity<crate::screens::explore::TraceVm>> {
        self.explore.read(cx).focused.clone().filter(|vm| vm.read(cx).view.pinned_selection)
    }

    fn apply_ranges(&mut self, text: &str, cx: &mut Context<Self>) {
        if let Some(vm) = self.pinned_vm(cx) {
            self.range_error = vm.update(cx, |vm, cx| vm.select_ranges(text, cx)).err();
            cx.notify();
            return;
        }
        let Some(source) = focused_source(&self.explore, cx) else { return };
        let result = self.store(cx).update(cx, |s, cx| s.select_ranges(&source, text, cx));
        self.range_error = result.err();
        cx.notify();
    }

    fn select_all(&self, cx: &mut Context<Self>) {
        if let Some(vm) = self.pinned_vm(cx) {
            vm.update(cx, |vm, cx| vm.select_all(cx));
        } else if let Some(source) = focused_source(&self.explore, cx) {
            self.store(cx).update(cx, |s, cx| s.select_all(&source, cx));
        }
    }

    fn select_none(&self, cx: &mut Context<Self>) {
        if let Some(vm) = self.pinned_vm(cx) {
            vm.update(cx, |vm, cx| vm.select_none(cx));
        } else if let Some(source) = focused_source(&self.explore, cx) {
            self.store(cx).update(cx, |s, cx| s.select_none(&source, cx));
        }
    }

    fn select_invert(&self, cx: &mut Context<Self>) {
        if let Some(vm) = self.pinned_vm(cx) {
            vm.update(cx, |vm, cx| vm.select_invert(cx));
        } else if let Some(source) = focused_source(&self.explore, cx) {
            self.store(cx).update(cx, |s, cx| s.select_invert(&source, cx));
        }
    }
}

impl ChannelsPanel {
    /// `12 / 385` shown
    fn header_extra(&self, cx: &App) -> Option<gpui_kit::AnyElement> {
        let source = focused_source(&self.explore, cx)?;
        let s = self.store(cx);
        let s = s.read(cx);
        let total = s.sources()?.entry(&source).channels;
        let count = match self.pinned_vm(cx) {
            Some(vm) => vm.read(cx).view.selection.len(),
            None => s.selection(&source).len(),
        };
        Some(
            div()
                .text_xs()
                .text_color(cx.theme().muted_foreground)
                .child(format!("{count} / {total}"))
                .into_any_element(),
        )
    }

    /// Shown channels (of the pinned view, else of the source).
    fn shown(&self, source: &str, cx: &App) -> Vec<usize> {
        match self.pinned_vm(cx) {
            Some(vm) => vm.read(cx).view.selection.clone(),
            None => self.store(cx).read(cx).selection(source).to_vec(),
        }
    }

    fn set_shown(&self, source: &str, channels: Vec<usize>, cx: &mut App) {
        match self.pinned_vm(cx) {
            Some(vm) => vm.update(cx, |vm, cx| vm.set_selection(channels, cx)),
            None => self.store(cx).update(cx, |s, cx| s.set_selection(source, channels, cx)),
        }
    }

    fn body(&mut self, _: &mut Window, cx: &mut Context<Self>) -> gpui_kit::AnyElement {
        let store = self.store(cx);
        let muted = cx.theme().muted_foreground;
        let Some(source) = focused_source(&self.explore, cx) else {
            return v_flex()
                .size_full()
                .p_4()
                .text_sm()
                .text_color(muted)
                .child("No recording open.")
                .into_any_element();
        };
        let pinned = self.pinned_vm(cx).is_some();
        let focused_vm = self.explore.read(cx).focused.clone();
        let (total, ds, picked) = {
            let s = store.read(cx);
            let ds = s.sources().map(|ss| ss.get(&source));
            (s.sources().map_or(0, |ss| ss.entry(&source).channels), ds, s.picked_channel)
        };
        let shown_list = self.shown(&source, cx);
        let shown: Rc<Vec<bool>> = Rc::new({
            let mut v = vec![false; total];
            for &c in &shown_list {
                if c < total {
                    v[c] = true;
                }
            }
            v
        });
        let text = self.filter.read(cx).value().trim().to_lowercase();
        let filtering = !text.is_empty() && !is_range(&text);
        let layout = ds.as_ref().and_then(|d| d.layout.clone());
        let labels: Rc<Vec<Option<String>>> =
            Rc::new((0..total).map(|c| layout.as_ref().and_then(|l| l.label(c).map(str::to_string))).collect());
        let matches = |c: usize| {
            !filtering
                || c.to_string().contains(&text)
                || labels[c].as_ref().is_some_and(|s| s.to_lowercase().contains(&text))
        };
        // Groups: the layout's (shanks) when it has several, else blocks of 32 channels
        let groups: Vec<(String, Vec<usize>)> = match &layout {
            Some(l) if l.groups.len() > 1 => l
                .groups
                .iter()
                .map(|g| {
                    (
                        format!("{} {}", l.group_kind, g.name),
                        g.channels.iter().copied().filter(|&c| c < total).collect(),
                    )
                })
                .collect(),
            _ => (0..total)
                .step_by(CHANNEL_BLOCK)
                .map(|a| {
                    let b = (a + CHANNEL_BLOCK).min(total);
                    (format!("{a}–{}", b - 1), (a..b).collect())
                })
                .collect(),
        };
        let mut rows: Vec<TreeRow> = Vec::new();
        for (g, (_, chans)) in groups.iter().enumerate() {
            let visible: Vec<usize> = chans.iter().copied().filter(|&c| matches(c)).collect();
            if visible.is_empty() {
                continue;
            }
            // A search unfolds what it finds
            let open = filtering || self.expanded.contains(&g);
            rows.push(TreeRow::Group { g, on: chans.iter().filter(|&&c| shown[c]).count(), of: chans.len(), open });
            if open {
                rows.extend(visible.into_iter().map(TreeRow::Channel));
            }
        }
        let t = cx.theme();
        let (accent, accent_fg, danger, fg) = (t.accent, t.accent_foreground, t.danger, t.foreground);
        let rows = Rc::new(rows);
        let groups = Rc::new(groups);
        let this = cx.entity().downgrade();
        let (list_rows, list_labels, list_groups, src) = (rows.clone(), labels.clone(), groups.clone(), source.clone());

        let list = uniform_list("channel-rows", rows.len(), move |range, _, _| {
            range
                .map(|i| {
                    let (this, src) = (this.clone(), src.clone());
                    match list_rows[i] {
                        TreeRow::Group { g, on, of, open } => {
                            let chans = list_groups[g].1.clone();
                            let all = on == of;
                            let (t2, s2) = (this.clone(), src.clone());
                            h_flex()
                                .id(("channel-group", g))
                                .h(px(ROW_H + 4.))
                                .pl_2()
                                .pr_1()
                                .gap_2()
                                .cursor_pointer()
                                .child(
                                    gpui_kit::component::Icon::new(if open {
                                        IconName::ChevronDown
                                    } else {
                                        IconName::ChevronRight
                                    })
                                    .xsmall()
                                    .text_color(muted),
                                )
                                .child(
                                    div()
                                        .flex_1()
                                        .text_sm()
                                        .font_weight(gpui_kit::FontWeight::MEDIUM)
                                        .child(list_groups[g].0.clone()),
                                )
                                .child(div().text_xs().text_color(muted).child(format!("{on}/{of}")))
                                .child(
                                    icon_button(
                                        ("group-eye", g),
                                        if on == 0 { IconName::EyeOff } else { IconName::Eye },
                                        if all { "Hide this group" } else { "Show this group" },
                                    )
                                    .xsmall()
                                    .on_click(move |_, _, cx| {
                                        let _ = t2.update(cx, |p, cx| {
                                            let mut next: Vec<usize> =
                                                p.shown(&s2, cx).into_iter().filter(|c| !chans.contains(c)).collect();
                                            if !all {
                                                next.extend(chans.iter().copied());
                                                next.sort_unstable();
                                            }
                                            p.set_shown(&s2, next, cx);
                                        });
                                    }),
                                )
                                .on_click(move |_, _, cx| {
                                    let _ = this.update(cx, |p, cx| {
                                        if !p.expanded.remove(&g) {
                                            p.expanded.insert(g);
                                        }
                                        cx.notify();
                                    });
                                })
                                .into_any_element()
                        }
                        TreeRow::Channel(ch) => {
                            let on = shown[ch];
                            let is_picked = picked == Some(ch);
                            let label = list_labels[ch].clone();
                            let t2 = this.clone();
                            h_flex()
                                .id(("channel", ch))
                                .h(px(ROW_H))
                                .pl(px(32.))
                                .pr_1()
                                .gap_2()
                                .rounded_sm()
                                .cursor_pointer()
                                .when(is_picked, |d| d.bg(accent).text_color(accent_fg))
                                .child(
                                    div()
                                        .w(px(36.))
                                        .text_sm()
                                        .text_color(if on { fg } else { muted })
                                        .child(ch.to_string()),
                                )
                                .child(div().flex_1().min_w_0().truncate().text_xs().text_color(muted).children(label))
                                .child(
                                    icon_button(
                                        ("channel-eye", ch),
                                        if on { IconName::Eye } else { IconName::EyeOff },
                                        if on { "Hide" } else { "Show" },
                                    )
                                    .xsmall()
                                    .on_click(move |_, _, cx| {
                                        let _ = t2.update(cx, |p, cx| {
                                            let mut next = p.shown(&src, cx);
                                            match next.iter().position(|&c| c == ch) {
                                                Some(i) => {
                                                    next.remove(i);
                                                }
                                                None => {
                                                    let at = next.partition_point(|&c| c < ch);
                                                    next.insert(at, ch);
                                                }
                                            }
                                            p.set_shown(&src, next, cx);
                                        });
                                    }),
                                )
                                .on_click(move |_, _, cx| {
                                    let _ = this.update(cx, |p, cx| {
                                        p.store(cx).update(cx, |s, cx| s.pick_channel(Some(ch), cx))
                                    });
                                })
                                .into_any_element()
                        }
                    }
                })
                .collect()
        })
        .flex_1()
        .min_h_0();

        // Every selection action in one menu (few visible choices)
        let menu = {
            let this = cx.entity().downgrade();
            let pin_vm = focused_vm.clone();
            Button::new("channels-menu")
                .ghost()
                .xsmall()
                .icon(IconName::Ellipsis)
                .tooltip("Show all, none, invert; pin to the view")
                .dropdown_menu(move |menu: gpui_kit::component::menu::PopupMenu, _, _| {
                    let item = |label: &'static str, f: fn(&ChannelsPanel, &mut Context<ChannelsPanel>)| {
                        let this = this.clone();
                        gpui_kit::component::menu::PopupMenuItem::new(label).on_click(move |_, _, cx| {
                            let _ = this.update(cx, |p, cx| f(p, cx));
                        })
                    };
                    let mut menu = menu
                        .item(item("Show all", |p, cx| p.select_all(cx)))
                        .item(item("Show none", |p, cx| p.select_none(cx)))
                        .item(item("Invert", |p, cx| p.select_invert(cx)));
                    if let Some(vm) = pin_vm.clone() {
                        menu = menu.separator().item(
                            gpui_kit::component::menu::PopupMenuItem::new(if pinned {
                                "Unpin from this view"
                            } else {
                                "Pin to this view"
                            })
                            .on_click(move |_, _, cx| vm.update(cx, |vm, cx| vm.set_pinned_selection(!pinned, cx))),
                        );
                    }
                    menu
                })
        };

        v_flex()
            .id("channels-panel")
            .test_support()
            .size_full()
            .gap_2()
            .p_2()
            .child(
                h_flex()
                    .gap_1()
                    .child(
                        div().flex_1().child(
                            Input::new(&self.filter)
                                .small()
                                .prefix(gpui_kit::component::Icon::new(IconName::Search).small()),
                        ),
                    )
                    .child(menu),
            )
            .when_some(self.range_error.clone(), |d, e| d.child(div().text_xs().text_color(danger).child(e)))
            .when(pinned, |d| d.child(div().text_xs().text_color(muted).child("Pinned to the focused view")))
            .child(list)
            .into_any_element()
    }
}
