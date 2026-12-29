//! Running the app's commands (declared once in `dspk-app-views`, for kitchen-shell's menus, keys,
//! search and agents) from a plugin.

use gpui_kit::{App, Window};

/// Runs command `id` (`file.open_server`, …) as its menu entry or key would.
pub fn run_command(id: &str, window: &mut Window, cx: &mut App) {
    window.dispatch_action(Box::new(kitchen_shell::RunCommand { id: id.to_string().into() }), cx);
}
