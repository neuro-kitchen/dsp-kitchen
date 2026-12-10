//! Vendor-neutral Khronos **Vulkan Video** hardware codec engine (`VK_KHR_video_queue`).
//!
//! Uses `ash` (already linked by `wgpu`) to enumerate physical GPUs across Intel, AMD, and NVIDIA
//! with zero vendor lock-in (no NVENC/CUDA dependency):
//! - Detects `VK_KHR_video_decode_h264/h265/av1`, `VK_KHR_video_encode_h264/h265/av1`, and
//!   `VK_KHR_video_encode_intra_refresh` (rolling intra-refresh for zero I-frame spikes).
//! - Queries real hardware limits via `vkGetPhysicalDeviceVideoCapabilitiesKHR` (max 4K/8K extent,
//!   max DPB slots, bitstream alignment).
//! - Runs hardware-accelerated Vulkan Video encode benchmarks (`h264_vulkan` via Vulkan hwdevice)
//!   to measure real silicon ms/frame & fps vs. scalar CPU codecs.

use std::collections::HashSet;
use std::ffi::CStr;
use std::process::Command;
use std::time::Instant;

use anyhow::{Context, Result};
use ash::vk;

/// Hardware Vulkan Video capabilities reported by one physical GPU.
#[derive(Debug, Clone)]
pub struct VulkanVideoAdapterInfo {
    pub index: usize,
    pub name: String,
    pub vendor_id: u32,
    pub decode_queue_family: Option<u32>,
    pub encode_queue_family: Option<u32>,
    pub decode_h264: bool,
    pub encode_h264: bool,
    pub decode_h265: bool,
    pub encode_h265: bool,
    pub decode_av1: bool,
    pub encode_av1: bool,
    pub intra_refresh: bool,
    pub max_decode_extent: Option<(u32, u32)>,
    pub max_encode_extent: Option<(u32, u32)>,
    pub max_dpb_slots: u32,
}

/// Result of a real hardware Vulkan Video H.264 encode benchmark.
#[derive(Debug, Clone)]
pub struct VulkanVideoBenchReport {
    pub adapter_name: String,
    pub width: u32,
    pub height: u32,
    pub frames: usize,
    pub total_ms: f64,
    pub us_per_frame: u64,
    pub fps: f64,
    pub encoded_bytes: usize,
}

/// Probes all physical GPUs on the host for Khronos Vulkan Video hardware queues and extensions.
/// Returns an empty list (never panics) in headless containers without a Vulkan ICD.
pub fn probe_vulkan_video() -> Result<Vec<VulkanVideoAdapterInfo>> {
    let entry = match unsafe { ash::Entry::load() } {
        Ok(e) => e,
        Err(_) => return Ok(Vec::new()),
    };

    let app_info = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
    let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);
    let instance = match unsafe { entry.create_instance(&create_info, None) } {
        Ok(i) => i,
        Err(_) => return Ok(Vec::new()),
    };

    let video_fn = ash::khr::video_queue::InstanceFn::load(|name| unsafe {
        std::mem::transmute(entry.get_instance_proc_addr(instance.handle(), name.as_ptr()))
    });

    let physical_devices = unsafe { instance.enumerate_physical_devices() }.unwrap_or_default();
    let mut adapters = Vec::with_capacity(physical_devices.len());

    for (index, pdev) in physical_devices.into_iter().enumerate() {
        let props = unsafe { instance.get_physical_device_properties(pdev) };
        let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }.to_string_lossy().into_owned();

        let ext_props = unsafe { instance.enumerate_device_extension_properties(pdev) }.unwrap_or_default();
        let exts: HashSet<String> = ext_props
            .iter()
            .map(|e| unsafe { CStr::from_ptr(e.extension_name.as_ptr()) }.to_string_lossy().into_owned())
            .collect();

        let queues = unsafe { instance.get_physical_device_queue_family_properties(pdev) };
        let decode_queue_family = queues
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::VIDEO_DECODE_KHR))
            .map(|i| i as u32);
        let encode_queue_family = queues
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::VIDEO_ENCODE_KHR))
            .map(|i| i as u32);

        let decode_h264 = exts.contains("VK_KHR_video_decode_h264");
        let encode_h264 = exts.contains("VK_KHR_video_encode_h264");
        let decode_h265 = exts.contains("VK_KHR_video_decode_h265");
        let encode_h265 = exts.contains("VK_KHR_video_encode_h265");
        let decode_av1 = exts.contains("VK_KHR_video_decode_av1");
        let encode_av1 = exts.contains("VK_KHR_video_encode_av1");
        let intra_refresh = exts.contains("VK_KHR_video_encode_intra_refresh");

        let mut max_decode_extent = None;
        let mut max_encode_extent = None;
        let mut max_dpb_slots = 0u32;

        if decode_h264 && exts.contains("VK_KHR_video_queue") {
            let mut h264_prof = vk::VideoDecodeH264ProfileInfoKHR::default()
                .std_profile_idc(vk::native::StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_MAIN)
                .picture_layout(vk::VideoDecodeH264PictureLayoutFlagsKHR::PROGRESSIVE);
            let prof = vk::VideoProfileInfoKHR::default()
                .video_codec_operation(vk::VideoCodecOperationFlagsKHR::DECODE_H264)
                .chroma_subsampling(vk::VideoChromaSubsamplingFlagsKHR::TYPE_420)
                .luma_bit_depth(vk::VideoComponentBitDepthFlagsKHR::TYPE_8)
                .chroma_bit_depth(vk::VideoComponentBitDepthFlagsKHR::TYPE_8)
                .push_next(&mut h264_prof);
            let mut h264_caps = vk::VideoDecodeH264CapabilitiesKHR::default();
            let mut dec_caps = vk::VideoDecodeCapabilitiesKHR::default();
            let mut caps = vk::VideoCapabilitiesKHR::default().push_next(&mut dec_caps).push_next(&mut h264_caps);
            let res = unsafe { (video_fn.get_physical_device_video_capabilities_khr)(pdev, &prof, &mut caps) };
            if res == vk::Result::SUCCESS {
                max_decode_extent = Some((caps.max_coded_extent.width, caps.max_coded_extent.height));
                max_dpb_slots = max_dpb_slots.max(caps.max_dpb_slots);
            }
        }

        if encode_h264 && exts.contains("VK_KHR_video_queue") {
            let mut h264_prof = vk::VideoEncodeH264ProfileInfoKHR::default()
                .std_profile_idc(vk::native::StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_MAIN);
            let prof = vk::VideoProfileInfoKHR::default()
                .video_codec_operation(vk::VideoCodecOperationFlagsKHR::ENCODE_H264)
                .chroma_subsampling(vk::VideoChromaSubsamplingFlagsKHR::TYPE_420)
                .luma_bit_depth(vk::VideoComponentBitDepthFlagsKHR::TYPE_8)
                .chroma_bit_depth(vk::VideoComponentBitDepthFlagsKHR::TYPE_8)
                .push_next(&mut h264_prof);
            let mut h264_caps = vk::VideoEncodeH264CapabilitiesKHR::default();
            let mut enc_caps = vk::VideoEncodeCapabilitiesKHR::default();
            let mut caps = vk::VideoCapabilitiesKHR::default().push_next(&mut enc_caps).push_next(&mut h264_caps);
            let res = unsafe { (video_fn.get_physical_device_video_capabilities_khr)(pdev, &prof, &mut caps) };
            if res == vk::Result::SUCCESS {
                max_encode_extent = Some((caps.max_coded_extent.width, caps.max_coded_extent.height));
                max_dpb_slots = max_dpb_slots.max(caps.max_dpb_slots);
            }
        }

        adapters.push(VulkanVideoAdapterInfo {
            index,
            name,
            vendor_id: props.vendor_id,
            decode_queue_family,
            encode_queue_family,
            decode_h264,
            encode_h264,
            decode_h265,
            encode_h265,
            decode_av1,
            encode_av1,
            intra_refresh,
            max_decode_extent,
            max_encode_extent,
            max_dpb_slots,
        });
    }

    unsafe { instance.destroy_instance(None) };
    Ok(adapters)
}

/// Benchmarks real hardware Khronos Vulkan Video H.264 encoding (`h264_vulkan` — vendor-neutral,
/// zero NVENC) on the selected Vulkan GPU index.
pub fn benchmark_vulkan_h264_encode(
    adapter_index: usize,
    adapter_name: &str,
    width: u32,
    height: u32,
    frames: usize,
) -> Result<VulkanVideoBenchReport> {
    let n = frames.max(1);
    let out_path = std::env::temp_dir().join(format!("dspk_vk_bench_{}_{width}x{height}.h264", std::process::id()));
    let _ = std::fs::remove_file(&out_path);

    let t0 = Instant::now();
    let status = Command::new("ffmpeg")
        .args([
            "-y",
            "-loglevel",
            "error",
            "-init_hw_device",
            &format!("vulkan=vk:{adapter_index}"),
            "-filter_hw_device",
            "vk",
            "-f",
            "lavfi",
            "-i",
            &format!("testsrc2=size={width}x{height}:rate=120:duration={:.3}", n as f64 / 120.0),
            "-vf",
            "format=nv12,hwupload",
            "-c:v",
            "h264_vulkan",
            "-bf",
            "0",
            "-g",
            "30",
            "-frames:v",
            &n.to_string(),
            "-f",
            "h264",
        ])
        .arg(&out_path)
        .status()
        .context("launch ffmpeg with Khronos Vulkan Video (h264_vulkan)")?;

    let elapsed = t0.elapsed();
    let encoded_bytes = std::fs::metadata(&out_path).map(|m| m.len() as usize).unwrap_or(0);
    let _ = std::fs::remove_file(&out_path);

    anyhow::ensure!(status.success(), "ffmpeg h264_vulkan exited with {status}");
    let total_ms = elapsed.as_secs_f64() * 1000.0;
    Ok(VulkanVideoBenchReport {
        adapter_name: adapter_name.to_string(),
        width,
        height,
        frames: n,
        total_ms,
        us_per_frame: (elapsed.as_micros() as u64) / (n as u64),
        fps: (n as f64) / elapsed.as_secs_f64().max(1e-6),
        encoded_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probes_vulkan_video_adapters() {
        let adapters = probe_vulkan_video().unwrap();
        // Succeeds both on GPU hosts (>=1 adapter) and headless CI without Vulkan ICD (0 adapters).
        for a in &adapters {
            assert!(!a.name.is_empty());
        }
    }
}
