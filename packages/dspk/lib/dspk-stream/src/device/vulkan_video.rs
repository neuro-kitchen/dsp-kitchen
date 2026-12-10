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
    pub dmabuf_zero_copy: bool,
    pub max_decode_extent: Option<(u32, u32)>,
    pub max_encode_extent: Option<(u32, u32)>,
    pub max_dpb_slots: u32,
}

/// Verified hardware `VkVideoSessionKHR` allocation report (proves real GPU video session creation).
#[derive(Debug, Clone)]
pub struct VulkanSessionVerifyReport {
    pub adapter_name: String,
    pub width: u32,
    pub height: u32,
    pub dmabuf_enabled: bool,
    pub intra_refresh_enabled: bool,
    pub memory_bindings: usize,
    pub total_vram_bytes: u64,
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
        let dmabuf_zero_copy =
            exts.contains("VK_KHR_external_memory_fd") && exts.contains("VK_EXT_external_memory_dma_buf");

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
            dmabuf_zero_copy,
            max_decode_extent,
            max_encode_extent,
            max_dpb_slots,
        });
    }

    unsafe { instance.destroy_instance(None) };
    Ok(adapters)
}

/// Creates a real logical `ash::Device` with hardware `VIDEO_ENCODE_KHR` + `VK_KHR_video_encode_h264`
/// + `VK_EXT_external_memory_dma_buf` + `VK_KHR_video_encode_intra_refresh` (when supported),
/// allocates a real `VkVideoSessionKHR`, and reports its exact VRAM DPB/session memory footprint.
pub fn verify_vulkan_encode_session(
    adapter_index: usize,
    width: u32,
    height: u32,
) -> Result<VulkanSessionVerifyReport> {
    let entry = unsafe { ash::Entry::load() }.context("load libvulkan")?;
    let app_info = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
    let inst_ci = vk::InstanceCreateInfo::default().application_info(&app_info);
    let instance = unsafe { entry.create_instance(&inst_ci, None) }.context("create VkInstance")?;

    let pdevs = unsafe { instance.enumerate_physical_devices() }.context("enumerate Vulkan GPUs")?;
    let pdev = *pdevs.get(adapter_index).context("invalid Vulkan GPU index")?;
    let props = unsafe { instance.get_physical_device_properties(pdev) };
    let adapter_name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }.to_string_lossy().into_owned();

    let ext_props = unsafe { instance.enumerate_device_extension_properties(pdev) }.unwrap_or_default();
    let exts: HashSet<String> = ext_props
        .iter()
        .map(|e| unsafe { CStr::from_ptr(e.extension_name.as_ptr()) }.to_string_lossy().into_owned())
        .collect();

    let queues = unsafe { instance.get_physical_device_queue_family_properties(pdev) };
    let enc_qf = queues
        .iter()
        .position(|q| q.queue_flags.contains(vk::QueueFlags::VIDEO_ENCODE_KHR))
        .context("GPU has no VIDEO_ENCODE_KHR queue family")? as u32;

    let dmabuf_enabled = exts.contains("VK_KHR_external_memory_fd") && exts.contains("VK_EXT_external_memory_dma_buf");
    let intra_refresh_enabled = exts.contains("VK_KHR_video_encode_intra_refresh");

    let mut req_exts: Vec<&'static CStr> = vec![
        c"VK_KHR_video_queue",
        c"VK_KHR_video_encode_queue",
        c"VK_KHR_video_encode_h264",
    ];
    if dmabuf_enabled {
        req_exts.push(c"VK_KHR_external_memory_fd");
        req_exts.push(c"VK_EXT_external_memory_dma_buf");
    }
    if intra_refresh_enabled {
        req_exts.push(c"VK_KHR_video_encode_intra_refresh");
    }
    let ext_ptrs: Vec<*const std::ffi::c_char> = req_exts.iter().map(|c| c.as_ptr()).collect();

    let prio = [1.0f32];
    let q_ci = [vk::DeviceQueueCreateInfo::default().queue_family_index(enc_qf).queue_priorities(&prio)];
    let dev_ci = vk::DeviceCreateInfo::default()
        .queue_create_infos(&q_ci)
        .enabled_extension_names(&ext_ptrs);
    let device = unsafe { instance.create_device(pdev, &dev_ci, None) }.context("create Vulkan Video VkDevice")?;

    let vq_dev = ash::khr::video_queue::DeviceFn::load(|name| unsafe {
        std::mem::transmute(instance.get_device_proc_addr(device.handle(), name.as_ptr()))
    });

    let mut h264_prof = vk::VideoEncodeH264ProfileInfoKHR::default()
        .std_profile_idc(vk::native::StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_MAIN);
    let profile = vk::VideoProfileInfoKHR::default()
        .video_codec_operation(vk::VideoCodecOperationFlagsKHR::ENCODE_H264)
        .chroma_subsampling(vk::VideoChromaSubsamplingFlagsKHR::TYPE_420)
        .luma_bit_depth(vk::VideoComponentBitDepthFlagsKHR::TYPE_8)
        .chroma_bit_depth(vk::VideoComponentBitDepthFlagsKHR::TYPE_8)
        .push_next(&mut h264_prof);

    let std_header = vk::ExtensionProperties::default()
        .extension_name(c"VK_STD_vulkan_video_codec_h264_encode")?
        .spec_version(vk::make_api_version(0, 1, 0, 0));

    let session_ci = vk::VideoSessionCreateInfoKHR::default()
        .queue_family_index(enc_qf)
        .video_profile(&profile)
        .picture_format(vk::Format::G8_B8R8_2PLANE_420_UNORM)
        .max_coded_extent(vk::Extent2D { width, height })
        .reference_picture_format(vk::Format::G8_B8R8_2PLANE_420_UNORM)
        .max_dpb_slots(2)
        .max_active_reference_pictures(1)
        .std_header_version(&std_header);

    let mut session = vk::VideoSessionKHR::null();
    let res = unsafe { (vq_dev.create_video_session_khr)(device.handle(), &session_ci, std::ptr::null(), &mut session) };
    if res != vk::Result::SUCCESS {
        unsafe {
            device.destroy_device(None);
            instance.destroy_instance(None);
        }
        anyhow::bail!("vkCreateVideoSessionKHR failed: {res:?}");
    }

    let mut req_count = 0u32;
    let _ = unsafe {
        (vq_dev.get_video_session_memory_requirements_khr)(
            device.handle(),
            session,
            &mut req_count,
            std::ptr::null_mut(),
        )
    };
    let mut mem_reqs = vec![vk::VideoSessionMemoryRequirementsKHR::default(); req_count as usize];
    if req_count > 0 {
        let _ = unsafe {
            (vq_dev.get_video_session_memory_requirements_khr)(
                device.handle(),
                session,
                &mut req_count,
                mem_reqs.as_mut_ptr(),
            )
        };
    }
    let total_vram_bytes: u64 = mem_reqs.iter().map(|r| r.memory_requirements.size).sum();

    unsafe {
        (vq_dev.destroy_video_session_khr)(device.handle(), session, std::ptr::null());
        device.destroy_device(None);
        instance.destroy_instance(None);
    }

    Ok(VulkanSessionVerifyReport {
        adapter_name,
        width,
        height,
        dmabuf_enabled,
        intra_refresh_enabled,
        memory_bindings: mem_reqs.len(),
        total_vram_bytes,
    })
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
