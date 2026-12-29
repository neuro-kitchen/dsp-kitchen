//! The Parameters tab's presets row: pick a saved preset, or save the changed parameters under a
//! name ([`dspk_electrophysiology::sorting::presets`]).

use super::*;

impl SortingWorkspace {
    pub(super) fn presets_row(&self, changed: usize, cx: &mut Context<Self>) -> AnyElement {
        let names = match self.sorter_name() {
            Some(sorter) => dspk_electrophysiology::sorting::presets::list_all(&self.preset_roots(cx), &sorter),
            None => Vec::new(),
        };
        let typed = self.preset_name.read(cx).value().trim().to_string();
        let at = names.iter().position(|n| *n == typed);
        let me = cx.entity().downgrade();
        let picks = names.clone();
        let pick = MenuSelect::new(
            "params-presets",
            names.iter().map(|n| SharedString::from(n.clone())).collect(),
            at,
            move |i, window, cx| {
                let name = picks[i].clone();
                let _ = me.update(cx, |w, cx| w.apply_preset(&name, window, cx));
            },
        )
        .placeholder(if names.is_empty() { "No presets yet" } else { "Presets…" });
        let me = cx.entity().downgrade();
        let can_save = changed > 0 && !typed.is_empty();
        let save = Button::new("params-preset-save")
            .ghost()
            .xsmall()
            .label(if at.is_some() { "Replace" } else { "Save" })
            .disabled(!can_save)
            .tooltip(if changed == 0 {
                "Change a parameter first: a preset keeps the changed ones"
            } else {
                "Save the changed parameters under this name"
            })
            .on_click(move |_, _, cx| {
                let _ = me.update(cx, |w, cx| w.save_preset(cx));
            });
        h_flex()
            .gap_2()
            .items_center()
            .child(div().w(px(150.)).flex_none().child(pick))
            .child(div().flex_1().min_w_0().child(Input::new(&self.preset_name).small()))
            .child(save)
            .into_any_element()
    }
}
