//! What the app ships: kitchen's icons (every icon comes from kitchen-ui's `FrameIcons`; a new
//! one is added there) and the logo.

/// The neuro-kitchen logo (256 px PNG), for `img(BRAND_LOGO)`: the about dialog.
pub const BRAND_LOGO: &str = "brand/neuro-kitchen-logo.png";
const BRAND_LOGO_PNG: &[u8] = include_bytes!("../../assets/brand/neuro-kitchen-logo.png");

/// What the app ships: kitchen's icons and the logo.
pub fn app_assets() -> kitchen_ui::icons::AppAssets {
    kitchen_ui::icons::AppAssets::new().file(BRAND_LOGO, BRAND_LOGO_PNG)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every icon the core's code names (`IconName::Name`, or through an alias) is in the assets
    /// the apps ship (a plugin checks its own, against the same assets): a name missing from kitchen's icons draws
    /// nothing and logs an error.
    #[test]
    fn every_icon_used_is_bundled() {
        let roots = [
            concat!(env!("CARGO_MANIFEST_DIR"), "/src"),
            concat!(env!("CARGO_MANIFEST_DIR"), "/../views/src"),
        ];
        let used = kitchen_ui::icons::icon_names_used(&roots);
        assert!(used.len() > 20, "icons found in the sources: {used:?}");
        kitchen_ui::icons::assert_icons_bundled(&app_assets(), &roots);
        // The frame's own icons (kitchen-shell: Settings, the search, the theme, the meters)
        let frame: std::collections::BTreeSet<String> =
            ["Palette", "Search", "Settings", "Sun", "Moon", "Close", "Cpu", "MemoryStick", "Server", "Monitor"]
                .iter()
                .map(|s| s.to_string())
                .collect();
        assert_eq!(
            kitchen_ui::icons::missing_icons(&app_assets(), &frame),
            Vec::<String>::new(),
            "the frame's icons are bundled"
        );
    }
}
