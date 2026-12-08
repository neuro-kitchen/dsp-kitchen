//! The chosen sorter's parameters as controls of their kind (from the sorter's description): a
//! dropdown for choices, a switch for on / off, a field for numbers and lists, "auto" where the
//! sorter decides. Untouched, a parameter keeps its default and is not sent; a changed one is
//! marked and can be reset.

use super::*;
use crate::sort::ParamKind;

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
        let text = matches!(param.kind, ParamKind::Int | ParamKind::Float | ParamKind::List | ParamKind::Auto | ParamKind::Text)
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

    fn reset(&mut self, window: &mut Window, cx: &mut App) {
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

    /// The right panel: the parameters in groups (options, values, lists), one line each.
    pub(in crate::spikes::sort) fn params_panel(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let muted = cx.theme().muted_foreground;
        let me = cx.entity().downgrade();
        let changed = self.inputs.iter().filter(|p| p.value(cx).is_some()).count();
        let group = |title: &'static str, kinds: &[ParamKind], cx: &mut Context<Self>| {
            let rows: Vec<AnyElement> = self
                .inputs
                .iter()
                .enumerate()
                .filter(|(_, p)| kinds.contains(&p.param.kind))
                .map(|(i, p)| self.param_row(i, p, cx))
                .collect();
            (!rows.is_empty()).then(|| {
                v_flex()
                    .gap_1()
                    .child(div().text_xs().font_weight(FontWeight::SEMIBOLD).text_color(muted).child(title))
                    .children(rows)
            })
        };
        let options = group("OPTIONS", &[ParamKind::Choice, ParamKind::Switch], cx);
        let values = group("VALUES", &[ParamKind::Int, ParamKind::Float, ParamKind::Auto, ParamKind::Text], cx);
        let lists = group("LISTS", &[ParamKind::List], cx);
        v_flex()
            .id("sorting-parameters")
            .size_full()
            .overflow_y_scroll()
            .p_3()
            .gap_4()
            .child(
                h_flex()
                    .gap_2()
                    .items_center()
                    .child(div().flex_1().text_sm().font_weight(FontWeight::SEMIBOLD).child(format!(
                        "Parameters · {}{}",
                        self.inputs.len(),
                        if changed > 0 { format!(" · {changed} changed") } else { String::new() }
                    )))
                    .when(changed > 0, |d| {
                        d.child(Button::new("params-reset-all").ghost().xsmall().label("Reset all").on_click(
                            move |_, window, cx| {
                                let _ = me.update(cx, |w, cx| {
                                    for p in &mut w.inputs {
                                        p.reset(window, cx);
                                    }
                                    cx.notify();
                                });
                            },
                        ))
                    }),
            )
            .children(options)
            .children(values)
            .children(lists)
            .into_any_element()
    }

    /// One parameter: its name (help on hover, marked when changed), its control, Reset.
    fn param_row(&self, i: usize, p: &ParamInput, cx: &mut Context<Self>) -> AnyElement {
        let t = cx.theme();
        let (muted, accent) = (t.muted_foreground, t.primary);
        let me = cx.entity().downgrade();
        let changed = p.value(cx).is_some();
        let help: SharedString = if p.param.help.is_empty() { p.param.name.clone().into() } else { p.param.help.clone().into() };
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
                    .w(px(if p.param.kind == ParamKind::Switch { 40. } else if wide { 180. } else { 120. }))
                    .justify_end()
                    .child(control),
            )
            .child(
                div().flex_none().w(px(20.)).when(changed, |d| {
                    d.child(
                        Button::new(SharedString::from(format!("param-reset-{i}")))
                            .ghost()
                            .xsmall()
                            .icon(Icon::new(gpui_kit::assets::IconName::Undo2))
                            .tooltip(format!("Back to the default ({})", if p.param.default.is_empty() { "auto" } else { &p.param.default }))
                            .on_click(move |_, window, cx| {
                                let _ = me.update(cx, |w, cx| {
                                    w.inputs[i].reset(window, cx);
                                    cx.notify();
                                });
                            }),
                    )
                }),
            )
            .text_color(muted)
            .into_any_element()
    }
}
