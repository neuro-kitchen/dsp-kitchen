//! A run's name with when it was made, as the app shows it (local time, `Today 14:17`).

pub use dspk_electrophysiology::sorting::run_name::RunName;

/// What the app shows of a [`RunName`] beside its title.
pub trait RunNameShown {
    /// `Today 14:17` (none when the name has no stamp).
    fn when(&self) -> Option<String>;
    /// The title and when: what a picker shows.
    fn long(&self) -> String;
}

impl RunNameShown for RunName {
    fn when(&self) -> Option<String> {
        self.unix.map(kitchen_ui::when::when)
    }

    fn long(&self) -> String {
        match self.when() {
            Some(w) => format!("{} · {w}", self.title()),
            None => self.title(),
        }
    }
}
