//! The chosen sorter's parameters as controls of their kind (from the sorter's description): a
//! dropdown for choices, a switch for on / off, a field for numbers and lists, "auto" where the
//! sorter decides. Untouched, a parameter keeps its default and is not sent; a changed one is
//! marked and can be reset.

use super::*;
use dspk_electrophysiology::sorting::describe::ParamKind;
use dspk_electrophysiology::sorting::{presets, record};

/// A parameter and the user's value for it.
pub(super) struct ParamInput {
    pub param: Param,
    /// The field of a number, list, text or "auto" parameter.
    text: Option<Entity<InputState>>,
    /// The value picked for a choice or a switch (`None`: the default).
    picked: Option<String>,
}

impl ParamInput {
    fn new(param: &Param, window: &mut Window, cx: &mut App) -> Self {
        let text = matches!(
            param.kind,
            ParamKind::Int | ParamKind::Float | ParamKind::List | ParamKind::Auto | ParamKind::Text
        )
        .then(|| {
            let hint = if param.default.is_empty() { "auto".to_string() } else { param.default.clone() };
            cx.new(|cx| InputState::new(window, cx).placeholder(hint))
        });
        Self { param: param.clone(), text, picked: None }
    }

    /// The value typed or picked, when it is not the default.
    pub fn value(&self, cx: &App) -> Option<String> {
        let v = match (&self.text, &self.picked) {
            (Some(t), _) => t.read(cx).value().trim().to_string(),
            (None, Some(p)) => p.clone(),
            (None, None) => return None,
        };
        (!v.is_empty() && v != self.param.default).then_some(v)
    }

    /// The value to send, checked against its kind (`Err`: why it is refused).
    pub fn checked(&self, cx: &App) -> Result<Option<String>, String> {
        let Some(v) = self.value(cx) else { return Ok(None) };
        let name = &self.param.name;
        let ok = match self.param.kind {
            ParamKind::Int => v.parse::<i64>().is_ok(),
            ParamKind::Float | ParamKind::Auto => v.parse::<f64>().is_ok() || self.param.kind == ParamKind::Auto,
            ParamKind::List => v.split(',').all(|x| x.trim().parse::<f64>().is_ok() || !x.trim().is_empty()),
            _ => true,
        };
        if ok { Ok(Some(v)) } else { Err(format!("{name}: {v:?} is not {}", what(self.param.kind))) }
    }

    pub(super) fn reset(&mut self, window: &mut Window, cx: &mut App) {
        self.picked = None;
        if let Some(t) = &self.text {
            t.update(cx, |t, cx| t.set_value("", window, cx));
        }
    }
}

fn what(kind: ParamKind) -> &'static str {
    match kind {
        ParamKind::Int => "a whole number",
        ParamKind::Float => "a number",
        ParamKind::List => "a list of values, comma-separated",
        _ => "a value",
    }
}

impl SortingWorkspace {
    /// The controls of the chosen sorter's parameters (made again when the sorter changes).
    pub(super) fn sync_inputs(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(Ok(d)) = &self.described else { return };
        let Some(s) = d.sorters.get(self.sorter) else { return };
        if self.inputs_for == s.name {
            return;
        }
        self.inputs_for = s.name.clone();
        let params = s.params.clone();
        self.inputs = params.iter().map(|p| ParamInput::new(p, window, cx)).collect();
    }

    /// The parameters changed from their defaults: (name, value).
    pub(super) fn changed_params(&self, cx: &App) -> Vec<(String, String)> {
        self.inputs.iter().filter_map(|p| p.value(cx).map(|v| (p.param.name.clone(), v))).collect()
    }

    /// One parameter: its name (help on hover, marked when changed), its control, Reset.
    pub(super) fn param_row(&self, i: usize, p: &ParamInput, cx: &mut Context<Self>) -> AnyElement {
        let t = cx.theme();
        let (muted, accent) = (t.muted_foreground, t.primary);
        let me = cx.entity().downgrade();
        let changed = p.value(cx).is_some();
        let help: SharedString =
            if p.param.help.is_empty() { p.param.name.clone().into() } else { p.param.help.clone().into() };
        let name = div()
            .id(SharedString::from(format!("param-name-{i}")))
            .flex_1()
            .min_w_0()
            .truncate()
            .text_sm()
            .when(changed, |d| d.font_weight(FontWeight::SEMIBOLD).text_color(accent))
            .child(p.param.name.replace('_', " "))
            .tooltip(move |w, cx| gpui_kit::component::tooltip::Tooltip::new(help.clone()).build(w, cx));
        let control: AnyElement = match p.param.kind {
            ParamKind::Choice => {
                let current = p.picked.as_ref().unwrap_or(&p.param.default);
                let at = p.param.choices.iter().position(|c| c == current);
                let choices = p.param.choices.clone();
                let me = me.clone();
                MenuSelect::new(
                    SharedString::from(format!("param-choice-{i}")),
                    choices.iter().map(|c| SharedString::from(c.clone())).collect(),
                    at,
                    move |k, _, cx| {
                        let v = choices[k].clone();
                        let _ = me.update(cx, |w, cx| {
                            w.inputs[i].picked = Some(v);
                            cx.notify();
                        });
                    },
                )
                .into_any_element()
            }
            ParamKind::Switch => {
                let on = p.picked.as_ref().unwrap_or(&p.param.default) == "true";
                let me = me.clone();
                gpui_kit::component::switch::Switch::new(SharedString::from(format!("param-switch-{i}")))
                    .checked(on)
                    .on_click(move |on, _, cx| {
                        let _ = me.update(cx, |w, cx| {
                            w.inputs[i].picked = Some(on.to_string());
                            cx.notify();
                        });
                    })
                    .into_any_element()
            }
            _ => match &p.text {
                Some(t) => Input::new(t).small().into_any_element(),
                None => div().into_any_element(),
            },
        };
        let wide = matches!(p.param.kind, ParamKind::List | ParamKind::Text);
        h_flex()
            .gap_2()
            .items_center()
            .min_h(px(28.))
            .child(name)
            .child(
                h_flex()
                    .flex_none()
                    .w(px(if p.param.kind == ParamKind::Switch {
                        40.
                    } else if wide {
                        180.
                    } else {
                        120.
                    }))
                    .justify_end()
                    .child(control),
            )
            .child(div().flex_none().w(px(20.)).when(changed, |d| {
                d.child(
                    Button::new(SharedString::from(format!("param-reset-{i}")))
                        .ghost()
                        .xsmall()
                        .icon(Icon::new(gpui_kit::assets::IconName::Undo2))
                        .tooltip(format!(
                            "Back to the default ({})",
                            if p.param.default.is_empty() { "auto" } else { &p.param.default }
                        ))
                        .on_click(move |_, window, cx| {
                            let _ = me.update(cx, |w, cx| {
                                w.inputs[i].reset(window, cx);
                                cx.notify();
                            });
                        }),
                )
            }))
            .text_color(muted)
            .into_any_element()
    }

    /// Takes run `path`'s sorter and changed parameters for the next run (from its record).
    pub(super) fn reuse(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        let (Some(sorter), Some(changed)) = (record::sorter(&path), record::changed(&path)) else {
            return;
        };
        if let Some(i) = self
            .described
            .as_ref()
            .and_then(|d| d.as_ref().ok())
            .and_then(|d| d.sorters.iter().position(|s| s.name == sorter))
        {
            self.sorter = i;
        }
        self.reusing = Some(changed);
        self.right_tab = super::RightTab::Parameters;
        cx.notify();
    }

    /// Puts the parameters Reuse took in the inputs (once they are the sorter's).
    pub(super) fn apply_reuse(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(changed) = self.reusing.take() else { return };
        for p in &mut self.inputs {
            p.reset(window, cx);
            if let Some((_, v)) = changed.iter().find(|(n, _)| *n == p.param.name) {
                match &p.text {
                    Some(t) => t.update(cx, |t, cx| t.set_value(v.clone(), window, cx)),
                    None => p.picked = Some(v.clone()),
                }
            }
        }
        let n = changed.len();
        self.store.update(cx, |s, cx| {
            s.set_status(format!("Set {n} changed parameter{}", if n == 1 { "" } else { "s" }), cx)
        });
    }

    /// The sorter shown's name.
    pub(super) fn sorter_name(&self) -> Option<String> {
        self.described.as_ref()?.as_ref().ok()?.sorters.get(self.sorter).map(|s| s.name.clone())
    }

    /// Where presets are looked up: the open recording's project, then the library.
    pub(super) fn preset_roots(&self, cx: &App) -> Vec<std::path::PathBuf> {
        let recording = self.store.read(cx).active_view().map(|v| v.recording.path.clone());
        presets::roots(recording.as_deref().filter(|p| remote::parse_uri(p).is_none()))
    }

    /// Puts preset `name`'s parameters in the inputs.
    pub(super) fn apply_preset(&mut self, name: &str, window: &mut Window, cx: &mut Context<Self>) {
        let Some(sorter) = self.sorter_name() else { return };
        if let Some(p) = presets::read_first(&self.preset_roots(cx), &sorter, name) {
            self.reusing = Some(p);
            self.apply_reuse(window, cx);
            self.preset_name.update(cx, |t, cx| t.set_value(name.to_string(), window, cx));
            cx.notify();
        }
    }

    /// Saves the changed parameters as a preset under the name typed.
    pub(super) fn save_preset(&mut self, cx: &mut Context<Self>) {
        let name = self.preset_name.read(cx).value().trim().to_string();
        let (Some(root), Some(sorter)) = (self.preset_roots(cx).into_iter().next(), self.sorter_name()) else { return };
        let changed: Vec<(String, String)> =
            self.inputs.iter().filter_map(|p| Some((p.param.name.clone(), p.value(cx)?))).collect();
        let status = match presets::save(&root, &sorter, &name, &changed) {
            Ok(_) => format!(
                "Saved preset “{name}” ({} parameter{})",
                changed.len(),
                if changed.len() == 1 { "" } else { "s" }
            ),
            Err(e) => format!("The preset was not saved: {e}"),
        };
        self.store.update(cx, |s, cx| s.set_status(status, cx));
        cx.notify();
    }
}
