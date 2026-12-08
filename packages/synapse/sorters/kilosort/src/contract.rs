//! Kilosort4 and EMUsort on synapse's sorter contract ([`dspk_synapse::sorter::Sorter`]):
//! parameters are their configs as JSON (missing fields: the defaults), plus `templates`, a path
//! to Kilosort4's predefined universal templates (`.npz` with `wPCA`, `wTEMP`) when they are not
//! learned from the data.

use cubecl::prelude::Client;
use dspk_ops::base::{DspResult, ProgressSink, RecordingSource};
use dspk_synapse::SortingOutput;
use dspk_synapse::probe::SensorLayout;
use dspk_synapse::sorter::{Sorter, SorterInfo, SorterInput, describe_config, read_config};

use crate::{RunPlan, UniversalTemplates, run_plan};

/// The `templates` file parameter.
const TEMPLATES_FILE: &[(&str, &str)] =
    &[("templates", "Predefined universal templates (.npz with wPCA, wTEMP) when templates_from_data is false")];

/// The `templates` parameter, read beside the config.
fn with_templates(mut plan: RunPlan, params: &serde_json::Value) -> DspResult<RunPlan> {
    if let Some(path) = params.get("templates").and_then(serde_json::Value::as_str) {
        plan.templates = Some(UniversalTemplates::from_npz(std::path::Path::new(path))?);
    }
    Ok(plan)
}

fn sort(
    client: &Client,
    source: &dyn RecordingSource,
    probe: &SensorLayout,
    plan: &RunPlan,
    progress: &dyn ProgressSink,
) -> DspResult<SortingOutput> {
    Ok(run_plan(client, source, probe, plan, progress)?.to_sorting_output(Some(probe.clone())))
}

/// Kilosort4 on the contract.
#[cfg(feature = "ks4")]
#[derive(Debug, Clone, Copy, Default)]
pub struct Kilosort4Sorter;

#[cfg(feature = "ks4")]
impl Sorter for Kilosort4Sorter {
    fn info(&self) -> SorterInfo {
        let (parameters, defaults) = describe_config::<crate::Kilosort4Config>();
        SorterInfo {
            name: "kilosort4",
            title: "Kilosort4",
            about: "Kilosort4 (Pachitariu et al. 2024): high-density extracellular probes",
            citation: "https://doi.org/10.1038/s41592-024-02232-7",
            version: env!("CARGO_PKG_VERSION"),
            license: "GPL-3.0-only",
            needs_gpu: false,
            parameters,
            defaults,
            files: TEMPLATES_FILE,
            // It band-passes, re-references and whitens the recording itself
            input: SorterInput::Raw,
        }
    }

    fn run(
        &self,
        client: &Client,
        source: &dyn RecordingSource,
        probe: &SensorLayout,
        params: &serde_json::Value,
        progress: &dyn ProgressSink,
    ) -> DspResult<SortingOutput> {
        let config: crate::Kilosort4Config = read_config(params)?;
        let plan = with_templates(RunPlan::kilosort4(&config), params)?;
        sort(client, source, probe, &plan, progress)
    }
}

/// EMUsort on the contract.
#[cfg(feature = "emusort")]
#[derive(Debug, Clone, Copy, Default)]
pub struct EmusortSorter;

#[cfg(feature = "emusort")]
impl Sorter for EmusortSorter {
    fn info(&self) -> SorterInfo {
        let (parameters, defaults) = describe_config::<crate::EmusortConfig>();
        SorterInfo {
            name: "emusort",
            title: "EMUsort",
            about: "EMUsort (O'Connell et al. 2026): high-density intramuscular arrays, motor units",
            citation: "",
            version: env!("CARGO_PKG_VERSION"),
            license: "GPL-3.0-only",
            needs_gpu: false,
            parameters,
            defaults,
            files: TEMPLATES_FILE,
            // It band-passes, re-references and whitens the recording itself
            input: SorterInput::Raw,
        }
    }

    fn run(
        &self,
        client: &Client,
        source: &dyn RecordingSource,
        probe: &SensorLayout,
        params: &serde_json::Value,
        progress: &dyn ProgressSink,
    ) -> DspResult<SortingOutput> {
        let config: crate::EmusortConfig = read_config(params)?;
        let plan = with_templates(RunPlan::emusort(&config, source.info().sample_rate_hz()), params)?;
        sort(client, source, probe, &plan, progress)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "ks4")]
    #[test]
    fn sorter_contract_kilosort4_defaults_round_trip() {
        let info = Kilosort4Sorter.info();
        assert_eq!(info.name, "kilosort4");
        assert!(info.parameters.get("properties").is_some_and(|p| p.get("th_universal").is_some()));
        assert_eq!(read_config::<crate::Kilosort4Config>(&info.defaults).unwrap(), crate::Kilosort4Config::default());
        assert_eq!(
            read_config::<crate::Kilosort4Config>(&serde_json::json!({})).unwrap(),
            crate::Kilosort4Config::default()
        );
    }

    #[cfg(feature = "emusort")]
    #[test]
    fn sorter_contract_emusort_defaults_round_trip() {
        let info = EmusortSorter.info();
        assert_eq!(read_config::<crate::EmusortConfig>(&info.defaults).unwrap(), crate::EmusortConfig::default());
    }
}
