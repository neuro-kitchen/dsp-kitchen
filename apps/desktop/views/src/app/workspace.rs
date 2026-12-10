use super::*;

/// The body of one workspace: Explore's start screen or its views; a workspace a plugin provides
/// (built the first time it is shown); the Pipeline; Analysis; or what a workspace still to come
/// will hold.
pub struct WorkspaceBody {
    pub(super) store: Entity<Store>,
    pub(super) workspace: Workspace,
    pub(super) explore: Entity<ExploreView>,
    pub(super) pipeline: Entity<crate::screens::pipeline::kitchen_host::KitchenPipeline>,
    pub(super) analytics: Entity<crate::screens::analytics::AnalyticsWorkspace>,
    pub(super) plugin_view: Option<AnyView>,
    /// Opens "Open from server" (the start screen of a page offers only that).
    pub(super) open_browser: Rc<dyn Fn(&mut Window, &mut App)>,
    pub(super) _subs: Vec<Subscription>,
}

impl WorkspaceBody {
    /// What shows while no recording is open: how to open one, and the recent ones. Every
    /// workspace shows it (they all work on the open recording); the Code dock stays usable.
    fn start_screen(&self, cx: &mut Context<Self>) -> AnyElement {
        let title = match self.workspace {
            Workspace::Explore => "Open a recording".to_string(),
            w => format!("Open a recording first: {} works on it", w.title()),
        };
        let recent = self.store.read(cx).session.recent.clone();
        let muted = cx.theme().muted_foreground;
        let store = self.store.clone();
        // A recording on its way: say so in place of the start screen (a large one takes a moment)
        if let Some(name) = self.store.read(cx).opening.clone() {
            let opening = EmptyState::new(
                IconName::AudioWaveform,
                format!("Opening {name}…"),
                "Its first views appear in a moment; the overview fills in as you look",
            );
            return div().id("start-screen").test_support().size_full().child(opening).into_any_element();
        }
        // A page that does not know yet whether a server sent it: nothing, rather than a server's
        // Open dialog that a page running alone replaces a moment later
        if !crate::platform::remote::connected() {
            return div().id("start-screen").test_support().size_full().into_any_element();
        }
        // Files on this computer, or (a page served by `dspk serve`) the recordings of its server
        let mut screen = if crate::platform::remote::runs_alone() {
            // A page on its own: a file (the file chooser, as for a PDF), a project (its place),
            // or a recording dropped on the window; read and processed in this browser, never sent
            let note = self.store.read(cx).open_note.clone();
            EmptyState::new(IconName::AudioWaveform, title.clone(), "Drop a recording here (.zarr, .nwb.zarr, .wav), or open it. It is read in this browser and never leaves this computer.")
                .child(
                    h_flex()
                        .gap_2()
                        .child({
                            let store = store.clone();
                            Button::new("start-open")
                                .primary()
                                .icon(IconName::FolderOpen)
                                .label("Open…")
                                .tooltip("The folder of a recording or a project (a .zarr is a folder too): your browser asks once to let this page read it")
                                .on_click(move |_, w, cx| commands::pick_page_files(&store, w, cx))
                        }),
                )
                .children(note.map(|n| div().pt_2().max_w(px(520.)).text_sm().text_color(cx.theme().danger).child(n)))
        } else if !crate::platform::LOCAL_FILES {
            EmptyState::new(IconName::AudioWaveform, title.clone(), "The recordings of this page's server").child({
                let open = self.open_browser.clone();
                Button::new("start-open-server")
                    .primary()
                    .icon(IconName::Server)
                    .label("Open from server…")
                    .on_click(move |_, w, cx| open(w, cx))
            })
        } else {
            EmptyState::new(IconName::AudioWaveform, title.clone(), ".bin · .cbin · .zarr · .nwb.zarr").child(
                h_flex()
                    .gap_2()
                    .children(open_actions(cx).iter().enumerate().map(|(i, &(label, pick))| {
                        let button = Button::new(("start-open", i))
                            .icon(if pick == Pick::File { IconName::File } else { IconName::FolderOpen })
                            .label(label);
                        let button = if i == 0 { button.primary() } else { button.outline() };
                        let store = store.clone();
                        button.on_click(move |_, _, cx| commands::prompt_open(&store, pick, cx))
                    }))
                    .children(crate::plugin::makes_synthetic().then(|| {
                        let store = store.clone();
                        Button::new("start-synthetic")
                            .ghost()
                            .label("Synthetic recording")
                            .on_click(move |_, _, cx| commands::open_synthetic(&store, cx))
                    })),
            )
        };
        if !recent.is_empty() {
            screen = screen.child(
                v_flex().mt_4().w(px(420.)).gap_1().child(div().text_xs().text_color(muted).child("Recent")).children(
                    recent.into_iter().take(6).enumerate().map(|(i, p)| {
                        let label = file_label(&p);
                        let dir = p.parent().map(|d| dspk_session::paths::short_path(&d)).unwrap_or_default();
                        let (open, forget) = (store.clone(), store.clone());
                        let forget_path = p.clone();
                        h_flex()
                            .w_full()
                            .gap_1()
                            .child(
                                Button::new(("recent", i))
                                    .ghost()
                                    .flex_1()
                                    .child(
                                        h_flex()
                                            .w_full()
                                            .gap_2()
                                            .child(div().text_sm().child(label))
                                            .child(div().flex_1().text_xs().text_color(muted).truncate().child(dir)),
                                    )
                                    .on_click(move |_, _, cx| open.update(cx, |s, cx| s.open(p.clone(), cx))),
                            )
                            .child(
                                crate::ui::widgets::icon_button(
                                    ("recent-forget", i),
                                    IconName::Close,
                                    "Remove from the list (the file stays)",
                                )
                                .xsmall()
                                .on_click(move |_, _, cx| {
                                    forget.update(cx, |s, cx| s.forget_recent(Some(&forget_path), cx))
                                }),
                            )
                    }),
                ),
            );
        }
        div().id("start-screen").test_support().size_full().child(screen).into_any_element()
    }
}

impl WorkspaceBody {
    /// "Which recording?": a folder picked in a page holds several recordings and no project
    /// file. A short list of their names (not a file browser); a click opens one.
    fn which_recording(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        let choice = self.store.read(cx).open_choice.clone();
        if choice.is_empty() {
            return None;
        }
        let t = cx.theme();
        let (bg, border, muted) = (t.background, t.border, t.muted_foreground);
        let cancel = self.store.clone();
        let list = v_flex().gap_1().children(choice.into_iter().enumerate().map(|(i, name)| {
            let store = self.store.clone();
            Button::new(("which-recording", i)).ghost().w_full().label(name.clone()).on_click(move |_, _, cx| {
                store.update(cx, |s, cx| {
                    s.ask_which_recording(Vec::new(), cx);
                    s.open_remote(crate::platform::remote::page_profile(), name.clone(), cx)
                })
            })
        }));
        Some(
            div()
                .id("which-recording")
                .test_support()
                .absolute()
                .inset_0()
                .flex()
                .items_center()
                .justify_center()
                .bg(gpui_kit::black().opacity(0.4))
                .child(
                    v_flex()
                        .w(px(440.))
                        .max_h(px(520.))
                        .p_4()
                        .gap_2()
                        .rounded_md()
                        .border_1()
                        .border_color(border)
                        .bg(bg)
                        .child(div().font_weight(gpui_kit::FontWeight::SEMIBOLD).child("Which recording?"))
                        .child(
                            div()
                                .text_sm()
                                .text_color(muted)
                                .child("This folder holds several recordings and no project file."),
                        )
                        .child(div().id("which-recording-list").overflow_y_scroll().child(list))
                        .child(h_flex().justify_end().child(
                            Button::new("which-recording-cancel").ghost().label("Cancel").on_click(move |_, _, cx| {
                                cancel.update(cx, |s, cx| s.ask_which_recording(Vec::new(), cx))
                            }),
                        )),
                )
                .into_any_element(),
        )
    }
}

impl Render for WorkspaceBody {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let body = self.body(window, cx);
        let choice = self.which_recording(cx);
        div().relative().size_full().child(body).children(choice)
    }
}

impl WorkspaceBody {
    fn body(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let workspace = self.workspace;
        // No recording open: every workspace says to open one first
        if self.store.read(cx).recording.is_none() && workspace.planned().is_none() {
            return self.start_screen(cx);
        }
        // A workspace a plugin provides (e.g. Sorting), built once
        if workspace != Workspace::Explore {
            if self.plugin_view.is_none() {
                let store = self.store.clone();
                self.plugin_view = crate::plugin::plugins()
                    .iter()
                    .filter(|p| p.provides(workspace))
                    .find_map(|p| p.workspace(workspace, &store, window, cx));
            }
            if let Some(view) = &self.plugin_view {
                return view.clone().into_any_element();
            }
        }
        match workspace {
            Workspace::Pipeline => return self.pipeline.clone().into_any_element(),
            Workspace::Analysis => return self.analytics.clone().into_any_element(),
            _ => {}
        }
        if let Some(text) = workspace.planned() {
            return div()
                .id("planned-workspace")
                .test_support()
                .size_full()
                .child(EmptyState::new(workspace.icon(), format!("{} is on its way", workspace.title()), text))
                .into_any_element();
        }
        self.explore.clone().into_any_element()
    }
}
