//! One device-memory budget for everything the views keep on the device: processed blocks,
//! pipeline workspaces, uploaded input windows. kitchen-compute's ([`dspk_ops::base::compute::budget`]):
//! the device is shared, so the budget is too (one per process, [`DeviceBudget::global`]). Its
//! limit follows the device (half of its memory, or `DSPK_DEVICE_MEMORY`), holders charge what they
//! keep and make room before they allocate, off screen first, so wgpu never runs out of memory and
//! poisons the device.

pub use dspk_ops::base::compute::budget::{DeviceBudget, Holder, device_limit, next_id, size_class};
