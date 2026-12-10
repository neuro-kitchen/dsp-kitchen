use super::*;

/// Phy's keys, as this workspace binds them.
/// Curation's commands and their default keys (phy's): the `[curation]` section of
/// `keybindings.toml`.
pub const CURATION_KEYS: &[(&str, &[&str])] = &[
    ("label_good", &["alt-g"]),
    ("label_mua", &["alt-m"]),
    ("label_noise", &["alt-n"]),
    ("label_unsorted", &["alt-u"]),
    ("next_unit", &["down", "j"]),
    ("previous_unit", &["up", "k"]),
    ("next_similar", &["space"]),
    ("previous_similar", &["shift-space"]),
    ("merge", &["g"]),
    ("split", &["s"]),
    ("undo", &["ctrl-z"]),
    ("redo", &["ctrl-shift-z", "ctrl-y"]),
    ("save", &["ctrl-s"]),
    ("show_keys", &["?", "h"]),
];

/// The keys in use (the defaults, or the file's), read once: (control, alt, shift, key, command).
pub fn curation_keys() -> &'static [(bool, bool, bool, String, &'static str)] {
    static KEYS: std::sync::OnceLock<Vec<(bool, bool, bool, String, &'static str)>> = std::sync::OnceLock::new();
    KEYS.get_or_init(|| {
        use dspk_app_api::data::settings::{parse_key, resolve};
        let mut out = Vec::new();
        for (name, keys) in resolve("curation", CURATION_KEYS, |key| parse_key(key).is_some()) {
            let Some(command) = CURATION_KEYS.iter().map(|(n, _)| *n).find(|n| *n == name) else { continue };
            out.extend(
                keys.iter()
                    .filter_map(|key| parse_key(key))
                    .map(|(cmd, alt, shift, key)| (cmd, alt, shift, key, command)),
            );
        }
        out
    })
}

/// The first key bound to `command`, as keybindings write it (`alt-g`): shown as a chip beside
/// its button.
pub(super) fn key_of(command: &str) -> Option<String> {
    let (cmd, alt, shift, key, _) = curation_keys().iter().find(|b| b.4 == command)?;
    let mods = [(*cmd, "secondary-"), (*alt, "alt-"), (*shift, "shift-")];
    Some(mods.iter().filter(|(on, _)| *on).map(|(_, m)| *m).collect::<String>() + key)
}

/// The command bound to a key press. Shift is not compared for a key that is a symbol (`?` is
/// typed with Shift on most keyboards).
pub(super) fn curation_command(cmd: bool, alt: bool, shift: bool, key: &str) -> Option<&'static str> {
    let symbol = key.chars().count() == 1 && !key.chars().all(char::is_alphanumeric);
    curation_keys()
        .iter()
        .find(|(c, a, s, k, _)| *c == cmd && *a == alt && (symbol || *s == shift) && k == &key.to_lowercase())
        .map(|b| b.4)
}

const KEY_GROUPS: &[(&str, &[(&str, &str)])] = &[
    (
        "Units & Navigation",
        &[
            ("Click / Ctrl+click", "Select a unit / add to selection"),
            ("↓ ↑  (J / K)", "Next / previous unit in table"),
            ("Space / Shift+Space", "Next / previous most similar unit"),
        ],
    ),
    (
        "Classifying & Editing",
        &[
            ("Alt+G · Alt+M · Alt+N", "Label good · mua · noise"),
            ("Alt+U", "Label unsorted"),
            ("G", "Merge selected units"),
            ("S", "Split the lead unit at the lasso (Features, Amplitude)"),
            ("Ctrl+Z / Ctrl+Shift+Z", "Undo / redo curation edit"),
            ("Ctrl+S", "Save curation log into .sorting.zarr"),
        ],
    ),
    (
        "Waveforms, Features & Amplitude",
        &[
            ("Drag lasso", "Select spikes on Features or Amplitude, then click Split"),
            ("Wheel / Double-click", "Zoom plot / reset view"),
        ],
    ),
    (
        "Traces & Raster Strip",
        &[
            ("◀ ▶", "Jump to lead unit's previous / next spike"),
            ("Ctrl+wheel", "Zoom strip in time"),
            ("? or H", "Toggle this shortcuts card"),
        ],
    ),
];

pub(super) fn keys_help(cx: &App) -> impl IntoElement + use<> {
    let t = cx.theme();
    v_flex()
        .absolute()
        .top(px(52.))
        .right(px(16.))
        .w(px(440.))
        .p_4()
        .gap_3()
        .rounded_lg()
        .bg(t.popover)
        .shadow_lg()
        .child(div().text_sm().font_weight(FontWeight::SEMIBOLD).child("Curation shortcuts"))
        .children(KEY_GROUPS.iter().map(|(group, rows)| {
            v_flex()
                .gap_1()
                .child(div().text_xs().font_weight(FontWeight::SEMIBOLD).text_color(t.muted_foreground).child(*group))
                .children(rows.iter().map(|(k, what)| {
                    h_flex()
                        .gap_3()
                        .child(div().w(px(165.)).flex_none().text_xs().font_weight(FontWeight::MEDIUM).child(*k))
                        .child(div().flex_1().min_w_0().text_xs().text_color(t.muted_foreground).child(*what))
                }))
        }))
}

impl CurationWorkspace {
    pub(super) fn on_key(&mut self, e: &KeyDownEvent, _: &mut Window, cx: &mut Context<Self>) {
        let k = &e.keystroke;
        if k.key == "escape" && self.show_keys {
            self.show_keys = false;
            cx.notify();
            cx.stop_propagation();
            return;
        }
        let Some(command) =
            curation_command(k.modifiers.control || k.modifiers.platform, k.modifiers.alt, k.modifiers.shift, &k.key)
        else {
            return;
        };
        match command {
            "label_good" => self.label_selected("good", cx),
            "label_mua" => self.label_selected("mua", cx),
            "label_noise" => self.label_selected("noise", cx),
            "label_unsorted" => self.label_selected("unsorted", cx),
            "next_unit" => self.step_unit(1, cx),
            "previous_unit" => self.step_unit(-1, cx),
            "next_similar" => self.step_similar(1, cx),
            "previous_similar" => self.step_similar(-1, cx),
            "show_keys" => {
                self.show_keys = !self.show_keys;
                cx.notify();
            }
            "merge" => self.merge_selected(cx),
            "split" => self.split_pending(cx),
            "undo" => self.undo(false, cx),
            "redo" => self.undo(true, cx),
            "save" => self.save(cx),
            _ => return,
        }
        cx.stop_propagation();
    }
}
