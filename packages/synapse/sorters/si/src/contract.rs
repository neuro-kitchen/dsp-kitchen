//! SpyKING CIRCUS 2 and Tridesclous 2 on synapse's sorter contract
//! ([`dspk_synapse::sorter::Sorter`]): parameters are their configs as JSON (missing fields:
//! SpikeInterface's defaults).

use cubecl::prelude::Client;
use dspk_ops::base::{DspResult, ProgressSink, RecordingSource};
use dspk_synapse::SortingOutput;
use dspk_synapse::probe::SensorLayout;
use dspk_synapse::sorter::{Sorter, SorterInfo, SorterInput, describe_config, read_config};

/// SpyKING CIRCUS 2 on the contract.
#[cfg(feature = "sc2")]
#[derive(Debug, Clone, Copy, Default)]
pub struct Spykingcircus2Sorter;

#[cfg(feature = "sc2")]
impl Sorter for Spykingcircus2Sorter {
    fn info(&self) -> SorterInfo {
        let (parameters, defaults) = describe_config::<crate::Spykingcircus2Config>();
        SorterInfo {
            name: "spykingcircus2",
            title: "SpyKING CIRCUS 2",
            about: "SpyKING CIRCUS 2 (SpikeInterface)",
            citation: "https://doi.org/10.7554/eLife.61834",
            version: env!("CARGO_PKG_VERSION"),
            license: "MIT OR Apache-2.0",
            needs_gpu: false,
            parameters,
            defaults,
            files: &[],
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
        let config: crate::Spykingcircus2Config = read_config(params)?;
        Ok(crate::sc2::run(client, source, probe, &config, progress)?.to_sorting_output(Some(probe.clone())))
    }
}

/// Tridesclous 2 on the contract.
#[cfg(feature = "tdc2")]
#[derive(Debug, Clone, Copy, Default)]
pub struct Tridesclous2Sorter;

#[cfg(feature = "tdc2")]
impl Sorter for Tridesclous2Sorter {
    fn info(&self) -> SorterInfo {
        let (parameters, defaults) = describe_config::<crate::Tridesclous2Config>();
        SorterInfo {
            name: "tridesclous2",
            title: "Tridesclous 2",
            about: "Tridesclous 2 (SpikeInterface)",
            citation: "https://doi.org/10.7554/eLife.61834",
            version: env!("CARGO_PKG_VERSION"),
            license: "MIT OR Apache-2.0",
            needs_gpu: false,
            parameters,
            defaults,
            files: &[],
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
        let config: crate::Tridesclous2Config = read_config(params)?;
        Ok(crate::tdc2::run(client, source, probe, &config, progress)?.to_sorting_output(Some(probe.clone())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "sc2")]
    #[test]
    fn sorter_contract_spykingcircus2_defaults_round_trip() {
        let info = Spykingcircus2Sorter.info();
        assert_eq!(
            read_config::<crate::Spykingcircus2Config>(&info.defaults).unwrap(),
            crate::Spykingcircus2Config::default()
        );
    }

    #[cfg(feature = "tdc2")]
    #[test]
    fn sorter_contract_tridesclous2_defaults_round_trip() {
        let info = Tridesclous2Sorter.info();
        assert_eq!(
            read_config::<crate::Tridesclous2Config>(&info.defaults).unwrap(),
            crate::Tridesclous2Config::default()
        );
    }
}
