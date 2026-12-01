//! A `device.toml` source → a [`LiveSource`].

use std::sync::Arc;

use crate::io::live::sensor::{SensorListener, SensorSource};
use crate::io::live::{Generator, LiveSource, Paced};
use dspk_ops::base::{DspError, DspResult};

use crate::live::config::SourceConfig;

/// Opens `config`'s source (a sensor's listener is bound here).
pub fn open_source(config: &SourceConfig) -> DspResult<Box<dyn LiveSource>> {
    Ok(match config {
        SourceConfig::Generator { name, params } => Box::new(Generator::new(name.clone(), params)?),
        SourceConfig::Sensor { transport, allow_remote, .. } => {
            let layout = config.sensor_layout().expect("a sensor has a layout")?;
            let listener = SensorListener::bind(transport, *allow_remote)?;
            tracing::info!("sensor {} listens on {}", layout.name, listener.label());
            Box::new(SensorSource::new(listener, layout))
        }
        SourceConfig::Replay { name, path, looped, block_ms } => {
            let recording =
                crate::io::open(path).map_err(|e| DspError::Io(format!("replay {name}: {}: {e}", path.display())))?;
            let mut paced = Paced::new(Arc::from(recording), *block_ms, *looped);
            paced.rename(name);
            Box::new(paced)
        }
    })
}
