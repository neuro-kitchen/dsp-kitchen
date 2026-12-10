//! The workspaces of the title bar (Blender style): each is a stage of the work on the open
//! recording, with its own arrangement of views. Explore is built; the others say what they will
//! hold.

use gpui_kit::assets::IconName;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum Workspace {
    /// Traces, heatmaps, channels and the timeline: the entry point.
    #[default]
    Explore,
    /// Spike sorting: Sort and Curate, two modes of one workspace (the synapse plugin's).
    /// Sessions saved when Curation was a workspace of its own open it.
    #[serde(alias = "Curation")]
    Sorting,
    Pipeline,
    /// Signals and units aligned to events: averages, rasters, PETHs. Sessions saved before the
    /// rename say `Analytics`.
    #[serde(alias = "Analytics")]
    Analysis,
}

impl Workspace {
    /// The views in the switcher's order, then Pipeline (the shared corner at the right).
    pub const ALL: [Workspace; 4] = [Workspace::Explore, Workspace::Sorting, Workspace::Analysis, Workspace::Pipeline];

    /// Its id in commands and the title bar (`shell.workspace.<id>`): kept when titles change, so
    /// keybindings keep working.
    pub fn id(self) -> &'static str {
        match self {
            Workspace::Explore => "explore",
            Workspace::Sorting => "sorting",
            Workspace::Pipeline => "pipeline",
            Workspace::Analysis => "analysis",
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            Workspace::Explore => "Explore",
            Workspace::Sorting => "Spike sorting",
            Workspace::Pipeline => "Pipeline",
            Workspace::Analysis => "Analysis",
        }
    }

    /// One line for the tab's tooltip.
    pub fn hint(self) -> &'static str {
        match self {
            Workspace::Explore => "Look at the recording: traces, heatmaps, channels, timeline",
            Workspace::Sorting => {
                "Sort: run the installed sorters on the recording or a part of it, compare runs. Curate: judge a run's units, label, merge, split"
            }
            Workspace::Pipeline => "The processing graph: recordings, operations, views and writes on a canvas",
            Workspace::Analysis => "Signals and units aligned to events: averages, rasters, PETHs",
        }
    }

    /// What a workspace that is not built yet will hold.
    pub fn planned(self) -> Option<&'static str> {
        match self {
            Workspace::Explore => None,
            Workspace::Sorting => Some(
                "Choose the channels and the part of the recording to sort, the sorter and its parameters, \
                 then run it and follow its progress here.",
            ),
            Workspace::Pipeline => Some("Open a recording: its view's processing shows here as a chain of operators."),
            Workspace::Analysis => None,
        }
    }

    pub fn icon(self) -> IconName {
        match self {
            Workspace::Explore => IconName::AudioWaveform,
            Workspace::Sorting => IconName::SlidersHorizontal,
            Workspace::Pipeline => IconName::Workflow,
            Workspace::Analysis => IconName::ChartPie,
        }
    }
}
