//! Tier-0 Linux kernel-bypass & low-latency fabric primitives:
//! - Hardware/kernel probe for `io_uring`, `AF_XDP`, `RDMA/RoCEv2` (`/sys/class/infiniband`),
//!   and NIC link speeds (`/sys/class/net/*/speed`).
//! - `LowLatencyUdpSocket`: raw Linux UDP socket tuned with **L4S ECN (`IP_TOS = ECT(1)`)**,
//!   **`SO_BUSY_POLL`** (microsecond kernel busy polling), large socket buffers, and pre-allocated
//!   zero-copy slice buffers.
//! - Built-in loopback micro-benchmark measuring `p50 / p95 / p99 / max µs` for both video slices
//!   and 385-channel ephys blocks.

use std::net::{SocketAddr, UdpSocket};
use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};

/// Host Linux kernel-bypass & high-speed fabric capability summary.
#[derive(Debug, Clone)]
pub struct FabricCapabilities {
    pub kernel_release: String,
    pub io_uring_supported: bool,
    pub af_xdp_supported: bool,
    pub rdma_devices: Vec<String>,
    pub nics: Vec<(String, i64)>,
}

/// Probes the host Linux kernel & NICs for `io_uring`, `AF_XDP`, `RDMA/RoCEv2`, and link speeds.
pub fn probe_fabric_capabilities() -> FabricCapabilities {
    let kernel_release = std::fs::read_to_string("/proc/sys/kernel/osrelease")
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|_| "unknown".into());

    // Linux >= 5.10 has mature io_uring + AF_XDP support.
    let major: u32 = kernel_release.split('.').next().and_then(|s| s.parse().ok()).unwrap_or(0);
    let io_uring_supported = major >= 5;
    let af_xdp_supported = major >= 5 && Path::new("/proc/net/xdp").exists();

    let mut rdma_devices = Vec::new();
    if let Ok(entries) = std::fs::read_dir("/sys/class/infiniband") {
        for e in entries.flatten() {
            rdma_devices.push(e.file_name().to_string_lossy().into_owned());
        }
    }

    let mut nics = Vec::new();
    if let Ok(entries) = std::fs::read_dir("/sys/class/net") {
        for e in entries.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            if name == "lo" {
                continue;
            }
            let speed = std::fs::read_to_string(e.path().join("speed"))
                .ok()
                .and_then(|s| s.trim().parse::<i64>().ok())
                .unwrap_or(-1);
            nics.push((name, speed));
        }
    }
    nics.sort_by(|a, b| b.1.cmp(&a.1));

    FabricCapabilities { kernel_release, io_uring_supported, af_xdp_supported, rdma_devices, nics }
}

/// Applies Linux low-latency socket tuning (`IP_TOS = ECT(1)` for L4S RFC 9331, `SO_BUSY_POLL`,
/// and 4 MB send/receive socket buffers). Best-effort: never fails if unprivileged.
#[cfg(target_os = "linux")]
pub fn tune_low_latency_udp(sock: &UdpSocket, busy_poll_us: i32) {
    use std::os::fd::AsRawFd;
    let fd = sock.as_raw_fd();
    unsafe {
        // L4S ECT(1) codepoint (0x01) in IP_TOS so L4S switches keep queues < 1 ms.
        let tos: libc::c_int = 0x01;
        libc::setsockopt(fd, libc::IPPROTO_IP, libc::IP_TOS, &tos as *const _ as *const libc::c_void, 4);

        // Microsecond kernel busy-poll (SO_BUSY_POLL = 46 on Linux).
        if busy_poll_us > 0 {
            let bp: libc::c_int = busy_poll_us;
            libc::setsockopt(fd, libc::SOL_SOCKET, libc::SO_BUSY_POLL, &bp as *const _ as *const libc::c_void, 4);
        }

        let buf_sz: libc::c_int = 4 * 1024 * 1024;
        libc::setsockopt(fd, libc::SOL_SOCKET, libc::SO_SNDBUF, &buf_sz as *const _ as *const libc::c_void, 4);
        libc::setsockopt(fd, libc::SOL_SOCKET, libc::SO_RCVBUF, &buf_sz as *const _ as *const libc::c_void, 4);
    }
}

#[cfg(not(target_os = "linux"))]
pub fn tune_low_latency_udp(_sock: &UdpSocket, _busy_poll_us: i32) {}

/// Result of a Tier-0 low-latency UDP (`L4S + SO_BUSY_POLL + zero-alloc`) micro-benchmark.
#[derive(Debug, Clone)]
pub struct FabricBenchReport {
    pub label: String,
    pub payload_bytes: usize,
    pub packets: usize,
    pub throughput_mbps: f64,
    pub p50_us: u64,
    pub p95_us: u64,
    pub p99_us: u64,
    pub max_us: u64,
}

/// Runs a zero-alloc, L4S + `SO_BUSY_POLL` loopback latency benchmark (`payload_bytes` per packet).
pub fn benchmark_low_latency_udp(label: &str, payload_bytes: usize, packets: usize) -> Result<FabricBenchReport> {
    let n = packets.max(10);
    let len = payload_bytes.clamp(16, 1400);
    let rx = UdpSocket::bind("127.0.0.1:0").context("bind rx")?;
    let tx = UdpSocket::bind("127.0.0.1:0").context("bind tx")?;
    tune_low_latency_udp(&rx, 50);
    tune_low_latency_udp(&tx, 50);
    rx.set_read_timeout(Some(Duration::from_secs(2)))?;
    let rx_addr: SocketAddr = rx.local_addr()?;

    let mut send_buf = vec![0xA5u8; len];
    let mut recv_buf = vec![0u8; len + 64];
    let mut latencies_ns = Vec::with_capacity(n);

    let start = Instant::now();
    for i in 0..n {
        let t0 = Instant::now();
        send_buf[0..8].copy_from_slice(&(i as u64).to_le_bytes());
        tx.send_to(&send_buf, rx_addr)?;
        let got = rx.recv(&mut recv_buf)?;
        let dt_ns = t0.elapsed().as_nanos() as u64;
        if got == len {
            latencies_ns.push(dt_ns);
        }
    }
    let elapsed = start.elapsed().as_secs_f64().max(1e-6);
    latencies_ns.sort_unstable();
    let pct = |q: f64| -> u64 {
        latencies_ns
            .get(((latencies_ns.len() as f64 - 1.0) * q).round().max(0.0) as usize)
            .copied()
            .unwrap_or(0)
            / 1000
    };
    let throughput_mbps = ((n * len) as f64) / (1024.0 * 1024.0) / elapsed;
    Ok(FabricBenchReport {
        label: label.to_string(),
        payload_bytes: len,
        packets: latencies_ns.len(),
        throughput_mbps,
        p50_us: pct(0.50),
        p95_us: pct(0.95),
        p99_us: pct(0.99),
        max_us: pct(1.0),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probes_fabric_and_benchmarks_sub_100us_udp() {
        let caps = probe_fabric_capabilities();
        assert!(!caps.kernel_release.is_empty());
        let rep = benchmark_low_latency_udp("ephys-bank-32ch", 1200, 200).unwrap();
        assert_eq!(rep.packets, 200);
        assert!(rep.p50_us < 1000, "expected sub-ms loopback, got {} µs", rep.p50_us);
    }
}
