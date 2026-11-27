use std::path::PathBuf;
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock};
use std::time::{Duration, Instant};

use trg_host::{
    Actuator, Claim, FocusGuard, HardwareProfile, Host, HostConfig, Policy, PolicyPreset,
    PriorityClass, Reclaimable, Resource, RunContext, SystemSnap, Task, WorkClass, YieldToken,
};

use crate::shared::{SharedFilePicker, WeakFilePicker};

const SEARCH_GOVERN_MIN_FILES: usize = 4_096;
const POLICY_SYNC_INTERVAL_MS: u64 = 250;
const CAL_FLUSH_INTERVAL_MS: u64 = 30_000;

static TRG_HOST: LazyLock<Host> = LazyLock::new(build_host);
static ACTIVE_GREP_THREADS: AtomicUsize = AtomicUsize::new(0);
static ACTIVE_GREP_COUNT: AtomicUsize = AtomicUsize::new(0);
static LAST_POLICY_SYNC_MS: AtomicU64 = AtomicU64::new(0);
static LAST_CAL_FLUSH_MS: AtomicU64 = AtomicU64::new(0);
static GOVERNED_OPS: AtomicU64 = AtomicU64::new(0);
static ACTIVE_PRESET: AtomicU8 = AtomicU8::new(0);
static POLICY_EPOCH: LazyLock<Instant> = LazyLock::new(Instant::now);

fn build_host() -> Host {
    let preset = env_policy_preset().unwrap_or(PolicyPreset::Interactive);
    ACTIVE_PRESET.store(preset_code(preset), Ordering::Relaxed);

    let mut cfg = HostConfig::new()
        .fast_startup()
        .warm_hardware_in_background(std::env::var_os("FFF_NO_PROBE").is_none())
        .sensor_ttl(Duration::from_millis(25))
        .policy(Policy::from_preset(preset));

    if let Some(cal_path) = calibration_cache_path() {
        cfg = cfg.calibration_path(cal_path).auto_save_calibration(true);
    }

    if std::env::var_os("FFF_NO_PEER_MESH").is_none() {
        cfg = cfg.peer_mesh("fff");
    }

    #[cfg(feature = "mimalloc-collect")]
    {
        cfg = cfg.on_reclaim(Arc::new(|_| {
            crate::file_picker::hint_allocator_collect();
        }));
    }

    if std::env::var_os("FFF_TRG_TRACE").is_some() {
        cfg = cfg.on_trace(Arc::new(|trace| {
            eprintln!("TRG {trace}");
        }));
    }

    let hw = HardwareProfile::fast();
    let search_base = hw.thread_cap_for(WorkClass::Compute).max(1) as f64;
    let grep_base = hw.thread_cap_for(WorkClass::Compute).max(1) as f64;
    let bg_base = hw.background_thread_cap().max(1) as f64;
    let scan_base = bg_base.min(4.0);

    cfg.build([
        Actuator::new("search", Resource::CPU, search_base, 0.25)
            .couples(Resource::MEMORY, 0.0)
            .couples(Resource::IO, 0.0)
            .couples(Resource::POWER, 0.25),
        Actuator::new("grep", Resource::CPU, grep_base, 0.25)
            .couples(Resource::MEMORY, 0.0)
            .couples(Resource::IO, 0.25)
            .couples(Resource::POWER, 0.25),
        Actuator::new("scan", Resource::CPU, scan_base, 0.25)
            .couples(Resource::MEMORY, 0.1)
            .couples(Resource::IO, 0.25)
            .couples(Resource::POWER, 0.5),
        Actuator::new("bigram", Resource::CPU, bg_base, 0.25)
            .couples(Resource::MEMORY, 0.25)
            .couples(Resource::IO, 0.5)
            .couples(Resource::POWER, 0.5),
    ])
}

pub(crate) fn host() -> &'static Host {
    &TRG_HOST
}

pub(crate) fn enter_focus() -> FocusGuard {
    host().enter_focus()
}

pub(crate) fn yield_token() -> YieldToken {
    host().yield_token()
}

#[cfg(test)]
pub(crate) fn should_yield() -> bool {
    yield_token().should_yield()
}

pub(crate) fn memory_critical() -> bool {
    yield_token().memory_critical()
}

pub(crate) fn warm_hardware() {
    if std::env::var_os("FFF_NO_PROBE").is_none() {
        let _ = HardwareProfile::probe();
    }
}

pub(crate) fn flush_calibration() {
    if calibration_cache_path().is_some() {
        let _ = host().flush_calibration();
    }
}

pub(crate) fn register_picker_cache(shared: &SharedFilePicker) {
    host().register_reclaimable(Arc::new(PickerMmapCache {
        id: format!("fff_mmap_cache_{:x}", shared.identity()),
        weak: shared.weaken(),
    }));
}

pub(crate) fn run_search<R>(units: usize, requested_max: usize, f: impl FnOnce(usize) -> R) -> R {
    if requested_max == 1 || units < SEARCH_GOVERN_MIN_FILES {
        let threads = if requested_max == 0 {
            crate::parallelism::effective_core_count().max(1)
        } else {
            requested_max
        };
        return f(threads);
    }
    sync_policy_to_environment();
    let task = Task::interactive("search", "fuzzy_search", units)
        .slo(search_slo())
        .work_class(WorkClass::Elastic);
    let out = host().run(task, |ctx| {
        let threads = resolve_search_threads(requested_max, ctx);
        f(threads)
    });
    maybe_flush_calibration();
    out
}

pub(crate) fn run_grep<R>(op: &str, units: usize, f: impl FnOnce(usize) -> R) -> R {
    sync_policy_to_environment();
    let task = Task::interactive("grep", op, units.max(1))
        .slo(grep_slo())
        .work_class(WorkClass::Elastic);
    let out = host().run(task, |ctx| {
        let threads = ctx.threads.max(1);
        ACTIVE_GREP_COUNT.fetch_add(1, Ordering::AcqRel);
        ACTIVE_GREP_THREADS.store(threads, Ordering::Release);
        let _guard = GrepScopeGuard;
        f(threads)
    });
    maybe_flush_calibration();
    out
}

pub(crate) fn active_grep_threads(pool_threads: usize) -> usize {
    if ACTIVE_GREP_COUNT.load(Ordering::Acquire) == 0 {
        return pool_threads.max(1);
    }
    let cap = ACTIVE_GREP_THREADS.load(Ordering::Acquire);
    if cap == 0 {
        pool_threads.max(1)
    } else {
        pool_threads.min(cap).max(1)
    }
}

pub(crate) fn run_scan<R>(op: &str, max_threads: usize, f: impl FnOnce(usize) -> R) -> R {
    sync_policy_to_environment();
    let task = Task::background("scan", op, 1)
        .work_class(WorkClass::CacheResident {
            working_set_bytes: 2 << 20,
        })
        .qos(PriorityClass::Normal);
    host().run(task, |ctx| {
        let threads = ctx.threads.clamp(1, max_threads.max(1));
        f(threads)
    })
}

pub(crate) fn run_bigram<R>(units: usize, f: impl FnOnce(&RunContext) -> R) -> R {
    sync_policy_to_environment();
    let task = Task::background("bigram", "build_bigram_index", units.max(1))
        .work_class(WorkClass::MemoryBandwidth);
    host().run(task, f)
}

pub(crate) fn run_sniff<R>(units: usize, f: impl FnOnce(&RunContext) -> R) -> R {
    sync_policy_to_environment();
    let task = Task::background("bigram", "sniff_binary", units.max(1))
        .work_class(WorkClass::MemoryBandwidth);
    host().run(task, f)
}

pub(crate) fn refresh_bigram_controls(max_threads: usize) -> (usize, PriorityClass) {
    sync_policy_to_environment();
    if memory_critical() {
        let _ = host().enforce_memory_budget(1_000_000_000.0);
    }
    let claim = Claim::named("build_bigram_index")
        .future_saving(1.0)
        .cancelability(1.0)
        .on("bigram");
    let decision = host().decide(std::slice::from_ref(&claim), &[]);
    let max_t = max_threads.max(1);
    let base = HardwareProfile::fast().background_thread_cap().max(1) as f64;
    let effort = decision.effort_of("bigram").unwrap_or(base);
    let ratio = if !effort.is_finite() || effort <= 0.0 {
        0.0
    } else {
        (effort / base).clamp(0.0, 1.0)
    };
    let threads = if ratio <= 0.0 {
        1
    } else {
        ((max_t as f64) * ratio).round().clamp(1.0, max_t as f64) as usize
    };
    let preset = ACTIVE_PRESET.load(Ordering::Relaxed);
    let qos = if preset == preset_code(PolicyPreset::Efficiency) || ratio < 0.35 {
        PriorityClass::Idle
    } else {
        PriorityClass::Efficient
    };
    (threads, qos)
}

pub(crate) fn safe_cache_cap_bytes(desired_bytes: u64) -> u64 {
    if desired_bytes == 0 {
        return 0;
    }
    static EFFECTIVE_RAM_BYTES: LazyLock<Option<u64>> = LazyLock::new(|| {
        let sys = SystemSnap::capture();
        match (sys.mem_total_bytes, sys.cgroup_mem_limit_bytes) {
            (Some(t), Some(l)) => Some(t.min(l)),
            (Some(t), None) => Some(t),
            (None, Some(l)) => Some(l),
            (None, None) => None,
        }
    });
    let Some(eff_total) = *EFFECTIVE_RAM_BYTES else {
        return desired_bytes;
    };
    let reserve = trg::reserve_geometric(
        eff_total as f64,
        HardwareProfile::current().memory_quantum_bytes() as f64,
    ) as u64;
    let headroom = eff_total.saturating_sub(reserve);
    // Keep at most 25% of post-reserve RAM for persistent mmap caching.
    let cap = headroom / 4;
    desired_bytes.min(cap.max(1024 * 1024))
}

pub(crate) fn rescan_interval_scale() -> f64 {
    sync_policy_to_environment();
    let claim = Claim::named("watcher_rescan")
        .freshness_risk(1.0)
        .cancelability(1.0)
        .on("scan");
    let decision = host().decide(std::slice::from_ref(&claim), &[]);
    let base = (HardwareProfile::fast().background_thread_cap().max(1) as f64).min(4.0);
    let effort = decision.effort_of("scan").unwrap_or(base);
    if !effort.is_finite() || effort <= 0.0 {
        4.0
    } else {
        (base / effort).clamp(1.0, 4.0)
    }
}

struct PickerMmapCache {
    id: String,
    weak: WeakFilePicker,
}

impl Reclaimable for PickerMmapCache {
    fn id(&self) -> &str {
        &self.id
    }

    fn resident_bytes(&self) -> usize {
        let Some(shared) = self.weak.upgrade() else {
            return 0;
        };
        let Some(guard) = shared.try_read() else {
            return 0;
        };
        guard
            .as_ref()
            .map(|p| p.cache_budget().cached_bytes.load(Ordering::Relaxed) as usize)
            .unwrap_or(0)
    }

    fn trim_to(&self, target_bytes: usize) -> usize {
        let Some(shared) = self.weak.upgrade() else {
            return 0;
        };
        // Non-blocking exclusive lock ensures no concurrent grep holds slices into evicted mmaps.
        let Some(guard) = shared.try_write() else {
            return 0;
        };
        let Some(picker) = guard.as_ref() else {
            return 0;
        };
        let budget = picker.cache_budget();
        let before = budget.cached_bytes.load(Ordering::Relaxed) as usize;
        if before <= target_bytes {
            return 0;
        }
        for file in picker.get_files() {
            file.invalidate_mmap(budget);
            if (budget.cached_bytes.load(Ordering::Relaxed) as usize) <= target_bytes {
                break;
            }
        }
        let after = budget.cached_bytes.load(Ordering::Relaxed) as usize;
        before.saturating_sub(after)
    }
}

struct GrepScopeGuard;

impl Drop for GrepScopeGuard {
    fn drop(&mut self) {
        if ACTIVE_GREP_COUNT.fetch_sub(1, Ordering::AcqRel) == 1 {
            ACTIVE_GREP_THREADS.store(0, Ordering::Release);
        }
    }
}

fn resolve_search_threads(requested_max: usize, ctx: &RunContext) -> usize {
    let governed = ctx.threads.max(1);
    let base = HardwareProfile::fast()
        .thread_cap_for(WorkClass::Compute)
        .max(1) as f64;
    if requested_max == 0 {
        governed
    } else if ctx.effort.is_finite() && ctx.effort < base * 0.85 {
        requested_max.min(governed)
    } else {
        requested_max
    }
}

fn sync_policy_to_environment() {
    if env_policy_preset().is_some() {
        return;
    }
    let now_ms = POLICY_EPOCH.elapsed().as_millis() as u64;
    let prev = LAST_POLICY_SYNC_MS.load(Ordering::Relaxed);
    if prev != 0 && now_ms.saturating_sub(prev) < POLICY_SYNC_INTERVAL_MS {
        return;
    }
    if LAST_POLICY_SYNC_MS
        .compare_exchange(prev, now_ms.max(1), Ordering::AcqRel, Ordering::Relaxed)
        .is_err()
    {
        return;
    }
    let sys = SystemSnap::capture();
    let want = if sys.ac_power == Some(false)
        || sys.battery_saver == Some(true)
        || sys.thermal_headroom_ratio.is_some_and(|r| r < 0.25)
    {
        PolicyPreset::Efficiency
    } else {
        PolicyPreset::Interactive
    };
    let code = preset_code(want);
    if ACTIVE_PRESET.swap(code, Ordering::Relaxed) != code {
        host().set_policy(Policy::from_preset(want));
    }
}

fn env_policy_preset() -> Option<PolicyPreset> {
    static PRESET: LazyLock<Option<PolicyPreset>> = LazyLock::new(|| {
        let raw = std::env::var("FFF_POLICY").ok()?;
        match raw.trim().to_ascii_lowercase().as_str() {
            "interactive" => Some(PolicyPreset::Interactive),
            "balanced" => Some(PolicyPreset::Balanced),
            "efficiency" => Some(PolicyPreset::Efficiency),
            "background" => Some(PolicyPreset::Background),
            "batch" => Some(PolicyPreset::Batch),
            _ => None,
        }
    });
    *PRESET
}

fn search_slo() -> Duration {
    static SLO: LazyLock<Duration> =
        LazyLock::new(|| env_ms_duration("FFF_SLO_MS").unwrap_or(Duration::from_millis(16)));
    *SLO
}

fn grep_slo() -> Duration {
    static SLO: LazyLock<Duration> =
        LazyLock::new(|| env_ms_duration("FFF_GREP_SLO_MS").unwrap_or(Duration::from_millis(25)));
    *SLO
}

fn env_ms_duration(var: &str) -> Option<Duration> {
    std::env::var(var)
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|ms| ms.is_finite() && *ms > 0.0)
        .map(|ms| Duration::from_secs_f64((ms * 1e-3).clamp(1e-4, 60.0)))
}

fn calibration_cache_path() -> Option<PathBuf> {
    if cfg!(test) || std::env::var_os("FFF_NO_CAL_CACHE").is_some() {
        return None;
    }
    if let Ok(explicit) = std::env::var("FFF_CAL_PATH") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    #[cfg(windows)]
    let base = std::env::var_os("LOCALAPPDATA").map(PathBuf::from);
    #[cfg(target_os = "macos")]
    let base = std::env::var_os("HOME").map(|h| PathBuf::from(h).join("Library/Caches"));
    #[cfg(all(unix, not(target_os = "macos")))]
    let base = std::env::var_os("XDG_CACHE_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")));
    base.map(|dir| dir.join("fff").join("trg_calibration.txt"))
}

fn maybe_flush_calibration() {
    if calibration_cache_path().is_none() {
        return;
    }
    let ops = GOVERNED_OPS.fetch_add(1, Ordering::Relaxed) + 1;
    if ops < 4 {
        return;
    }
    let now_ms = POLICY_EPOCH.elapsed().as_millis() as u64;
    let prev = LAST_CAL_FLUSH_MS.load(Ordering::Relaxed);
    if prev != 0 && now_ms.saturating_sub(prev) < CAL_FLUSH_INTERVAL_MS {
        return;
    }
    if LAST_CAL_FLUSH_MS
        .compare_exchange(prev, now_ms.max(1), Ordering::AcqRel, Ordering::Relaxed)
        .is_ok()
    {
        let _ = host().flush_calibration();
    }
}

const fn preset_code(preset: PolicyPreset) -> u8 {
    match preset {
        PolicyPreset::Interactive => 1,
        PolicyPreset::Balanced => 2,
        PolicyPreset::Efficiency => 3,
        PolicyPreset::Background => 4,
        PolicyPreset::Batch => 5,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn focus_guard_toggles_yield_and_recovers() {
        let local = HostConfig::new().fast_startup().build([Actuator::new(
            "scan",
            Resource::CPU,
            0.5,
            0.25,
        )]);
        assert!(!local.yield_token().should_yield());
        {
            let _g = local.enter_focus();
            assert!(local.yield_token().should_yield());
        }
        assert!(!local.yield_token().should_yield());

        let _global = enter_focus();
        assert!(should_yield());
    }

    #[test]
    fn closed_loop_search_and_grep_govern_threads() {
        let fast = run_search(100, 0, |t| t);
        assert!(fast >= 1);

        let governed = run_search(10_000, 0, |t| t);
        assert!(governed >= 1);

        let grep_t = run_grep("grep", 10_000, |t| {
            let active = active_grep_threads(64);
            assert!((1..=64).contains(&active));
            t
        });
        assert!(grep_t >= 1);
    }

    #[test]
    fn bigram_refresh_and_cache_cap_stay_bounded() {
        let (t, qos) = refresh_bigram_controls(4);
        assert!((1..=4).contains(&t));
        assert!(matches!(
            qos,
            PriorityClass::Efficient | PriorityClass::Idle
        ));

        let cap = safe_cache_cap_bytes(512 * 1024 * 1024);
        assert!(cap > 0 && cap <= 512 * 1024 * 1024);
        assert_eq!(safe_cache_cap_bytes(0), 0);

        let scale = rescan_interval_scale();
        assert!((1.0..=4.0).contains(&scale));
    }
}
