use std::sync::LazyLock;

use trg_host::HardwareProfile;

pub(crate) struct Machine {
    pub logical_cores: usize,
    pub physical_cores: usize,
    pub performance_cores: usize,
    pub cache_line: usize,
    pub l2_bytes: usize,
    pub llc_bytes: usize,
    pub numa_nodes: usize,
    pub mem_latency_ns: f64,
    pub bandwidth_knee: usize,
    pub peak_read_bytes_per_ns: f64,
}

impl Machine {
    fn probe() -> Self {
        let hw = if std::env::var_os("FFF_NO_PROBE").is_some() {
            HardwareProfile::fast()
        } else {
            HardwareProfile::probe()
        };
        let logical_cores = hw.logical_cores.max(1);
        let physical_cores = hw.physical_cores.clamp(1, logical_cores);
        let performance_cores = hw.performance_cores.clamp(1, physical_cores);
        Self {
            logical_cores,
            physical_cores,
            performance_cores,
            cache_line: hw.cache_line.clamp(16, 256),
            l2_bytes: hw.l2_bytes,
            llc_bytes: hw.llc_bytes,
            numa_nodes: hw.numa_nodes.max(1),
            mem_latency_ns: hw.mem_latency_ns,
            bandwidth_knee: hw.bandwidth_knee.max(1),
            peak_read_bytes_per_ns: hw.peak_read_bytes_per_ns,
        }
    }

    pub fn read_bytes_per_ns(&self) -> f64 {
        if self.peak_read_bytes_per_ns.is_finite() && self.peak_read_bytes_per_ns > 0.0 {
            let knee = self.bandwidth_knee.max(1) as f64;
            return (self.peak_read_bytes_per_ns / knee).clamp(0.05, 64.0);
        }
        const MLP: f64 = 10.0;
        let latency = if self.mem_latency_ns > 0.0 {
            self.mem_latency_ns
        } else {
            80.0
        };
        (self.cache_line as f64 * MLP / latency).clamp(0.05, 64.0)
    }

    pub fn match_work_per_thread(&self) -> usize {
        let bytes = (self.read_bytes_per_ns() * fork_join_ns() as f64) as usize;
        let lo = self.cache_line.max(1);
        let hi = if self.llc_bytes > 0 {
            self.llc_bytes
        } else {
            8 << 20
        };
        bytes.clamp(lo, hi)
    }

    pub fn scan_thread_cap(&self) -> usize {
        let by_physical = if self.performance_cores > 0 {
            self.performance_cores.min(self.physical_cores.max(1))
        } else {
            self.physical_cores.max(1)
        };
        let by_llc = if self.llc_bytes == 0 {
            by_physical
        } else {
            (self.llc_bytes / (2 * 1024 * 1024)).max(1)
        };
        let by_numa = if self.numa_nodes > 0 {
            (self.physical_cores.max(1) / self.numa_nodes).max(1)
        } else {
            by_physical
        };
        let by_bw = if self.bandwidth_knee > 0 {
            self.bandwidth_knee
        } else {
            by_physical
        };
        by_physical
            .min(by_llc)
            .min(by_numa)
            .min(by_bw)
            .min(self.logical_cores.max(1))
            .clamp(1, 64)
    }
}

static MACHINE: LazyLock<Machine> = LazyLock::new(Machine::probe);

pub(crate) fn machine() -> &'static Machine {
    &MACHINE
}

pub(crate) fn match_work_per_thread() -> usize {
    static W: LazyLock<usize> = LazyLock::new(|| {
        std::env::var("FFF_MATCH_WORK_PER_THREAD")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|v| *v > 0)
            .unwrap_or_else(|| machine().match_work_per_thread())
    });
    *W
}

/// Point-in-time calibration values for paired runs; attributes
/// thread-count differences instead of inferring them.
#[derive(Debug, Clone, Copy)]
pub struct CalibrationSnapshot {
    pub logical_cores: usize,
    pub physical_cores: usize,
    pub llc_bytes: usize,
    pub match_work_per_thread: usize,
    pub scan_cap: usize,
}

/// Capture current calibration (runs probes on first call).
pub fn calibration_snapshot() -> CalibrationSnapshot {
    let m = machine();
    CalibrationSnapshot {
        logical_cores: m.logical_cores,
        physical_cores: m.physical_cores,
        llc_bytes: m.llc_bytes,
        match_work_per_thread: match_work_per_thread(),
        scan_cap: scan_thread_cap(),
    }
}

pub(crate) fn scan_thread_cap() -> usize {
    static C: LazyLock<usize> = LazyLock::new(|| {
        std::env::var("FFF_SCAN_THREAD_CAP")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|v| *v >= 1)
            .unwrap_or_else(|| machine().scan_thread_cap())
    });
    *C
}

pub(crate) fn search_threads() -> usize {
    static N: LazyLock<usize> = LazyLock::new(|| crate::parallelism::search_pool_threads().max(1));
    *N
}

// Run probe + derived caps on open so no measurement fires inside the first query.
pub(crate) fn warm_calibration() {
    crate::governor::warm_hardware();
    let _ = (match_work_per_thread(), scan_thread_cap(), search_threads());
    let _ = (
        crate::dispatch::fork_join_ns(),
        crate::dispatch::bytes_to_amortize(),
        crate::dispatch::sw_chunk_override(),
        crate::dispatch::batch_par_disabled(),
    );
}

fn fork_join_ns() -> usize {
    crate::dispatch::fork_join_ns() as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(cores: usize, physical: usize, llc: usize, numa: usize) -> Machine {
        Machine {
            logical_cores: cores,
            physical_cores: physical,
            performance_cores: 0,
            cache_line: 64,
            l2_bytes: 1 << 20,
            llc_bytes: llc,
            numa_nodes: numa,
            mem_latency_ns: 80.0,
            bandwidth_knee: 0,
            peak_read_bytes_per_ns: 0.0,
        }
    }

    #[test]
    fn cap_respects_topology() {
        let laptop = m(8, 4, 16 << 20, 1);
        assert!(laptop.scan_thread_cap() <= 4);
        assert!(laptop.scan_thread_cap() >= 1);
    }

    #[test]
    fn numa_limits_threads_per_node() {
        let dual = m(64, 32, 64 << 20, 2);
        assert!(dual.scan_thread_cap() <= 32 / 2);
    }

    #[test]
    fn smt_siblings_are_not_extra_threads() {
        let smt = m(16, 8, 32 << 20, 1);
        assert!(smt.scan_thread_cap() <= 8, "got {}", smt.scan_thread_cap());
    }

    #[test]
    fn small_llc_throttles() {
        let tiny = m(8, 8, 2 << 20, 1);
        assert!(
            tiny.scan_thread_cap() <= 1,
            "got {}",
            tiny.scan_thread_cap()
        );
    }

    #[test]
    fn unknown_llc_is_safe() {
        let unknown = m(4, 4, 0, 0);
        assert!((1..=4).contains(&unknown.scan_thread_cap()));
    }

    #[test]
    fn throughput_scales_with_latency() {
        let slow = m(8, 8, 32 << 20, 1);
        let fast = Machine {
            mem_latency_ns: 40.0,
            ..m(8, 8, 32 << 20, 1)
        };
        assert!(
            fast.read_bytes_per_ns() > slow.read_bytes_per_ns(),
            "lower latency should raise throughput"
        );
        let unprobed = Machine {
            mem_latency_ns: 0.0,
            ..m(8, 8, 32 << 20, 1)
        };
        let b = unprobed.read_bytes_per_ns();
        assert!((0.05..=64.0).contains(&b), "default throughput {b}");
    }

    #[test]
    fn derived_values_are_sane_on_any_machine() {
        let real = machine();
        let w = real.match_work_per_thread();
        let hi = if real.llc_bytes > 0 {
            real.llc_bytes
        } else {
            8 << 20
        };
        assert!((real.cache_line.max(1)..=hi).contains(&w), "work {w}");
        let cap = real.scan_thread_cap();
        assert!((1..=64).contains(&cap), "cap {cap}");
        assert!(cap <= real.logical_cores.max(1), "cap exceeds cores");
        assert!(
            real.physical_cores >= 1,
            "physical_cores {}",
            real.physical_cores
        );
        assert!(real.physical_cores <= real.logical_cores.max(1));
        assert!((16..=256).contains(&real.cache_line));
    }
}
