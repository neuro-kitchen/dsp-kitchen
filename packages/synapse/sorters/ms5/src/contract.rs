//! MountainSort 5 on synapse's sorter contract ([`dspk_synapse::sorter::Sorter`]): parameters are
//! its config as JSON (missing fields: the published defaults).

use cubecl::prelude::Client;
use dspk_ops::base::{DspResult, ProgressSink, RecordingSource};
use dspk_synapse::SortingOutput;
use dspk_synapse::probe::SensorLayout;
use dspk_synapse::sorter::{Sorter, SorterInfo, SorterInput, describe_config, read_config};

use crate::Mountainsort5Config;

/// MountainSort 5 on the contract.
#[derive(Debug, Clone, Copy, Default)]
pub struct Mountainsort5Sorter;

impl Sorter for Mountainsort5Sorter {
    fn info(&self) -> SorterInfo {
        let (parameters, defaults) = describe_config::<Mountainsort5Config>();
        SorterInfo {
            name: "mountainsort5",
            title: "MountainSort 5",
            about: "MountainSort 5 (Flatiron Institute): isosplit clustering",
            citation: "https://github.com/flatironinstitute/mountainsort5",
            version: env!("CARGO_PKG_VERSION"),
            license: "Apache-2.0",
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
        let config: Mountainsort5Config = read_config(params)?;
        Ok(crate::run(client, source, probe, &config, progress)?.to_sorting_output(Some(probe.clone())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sorter_contract_mountainsort5_defaults_round_trip() {
        let info = Mountainsort5Sorter.info();
        assert_eq!(info.name, "mountainsort5");
        assert_eq!(read_config::<Mountainsort5Config>(&info.defaults).unwrap(), Mountainsort5Config::default());
        let changed: Mountainsort5Config = read_config(&serde_json::json!({"detect_threshold": 6.0})).unwrap();
        assert_eq!(changed.detect_threshold, 6.0);
    }
}
