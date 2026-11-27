use std::sync::LazyLock;

use trg_host::{FocusGuard, HardwareProfile, PriorityClass, apply_thread_qos};

/// Dedicated thread pool for background work (scan, warmup, bigram build).
pub static BACKGROUND_THREAD_POOL: LazyLock<rayon::ThreadPool> = LazyLock::new(|| {
    let bg_threads = bg_threads_override()
        .unwrap_or_else(|| HardwareProfile::fast().background_thread_cap().clamp(2, 8));
    rayon::ThreadPoolBuilder::new()
        .num_threads(bg_threads)
        .thread_name(|i| format!("fff-bg-{i}"))
        .start_handler(|_| {
            // Keep Normal QoS so initial walks stay on fast cores; chunks demote per task.
            let _ = apply_thread_qos(PriorityClass::Normal);
        })
        .build()
        .expect("failed to create background rayon pool")
});

/// Process-stable logical core count (cgroup-capped) for pool sizing; TRG scales active width dynamically.
pub fn effective_core_count() -> usize {
    static N: LazyLock<usize> = LazyLock::new(|| HardwareProfile::fast().logical_cores.max(1));
    *N
}

/// Grep pool: full effective cores, since I/O latency wants width to overlap stalls.
/// `FFF_SEARCH_THREADS` forces a size.
pub static SEARCH_THREAD_POOL: LazyLock<rayon::ThreadPool> = LazyLock::new(|| {
    let threads = search_threads_override().unwrap_or_else(|| effective_core_count().max(1));
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads.max(1))
        .thread_name(|i| format!("fff-search-{i}"))
        .start_handler(|_| {
            let _ = apply_thread_qos(PriorityClass::Interactive);
            maybe_pin_search_thread();
        })
        .build()
        .expect("failed to create search rayon pool")
});

/// Search pool size, for non-owned call sites that must not read ambient threads.
pub fn search_pool_threads() -> usize {
    SEARCH_THREAD_POOL.current_num_threads().max(1)
}

/// Threads the background pool was built with. Test helper.
#[cfg(test)]
pub fn bg_pool_threads() -> usize {
    BACKGROUND_THREAD_POOL.current_num_threads().max(1)
}

pub(crate) struct QueryActiveGuard {
    _focus: FocusGuard,
}

impl QueryActiveGuard {
    pub(crate) fn new() -> Self {
        Self {
            _focus: crate::governor::enter_focus(),
        }
    }
}

// Per-picker search epoch; group loops abandon their slice when it moves.
pub(crate) fn begin_search(counter: &std::sync::atomic::AtomicU64) -> u64 {
    counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
}

// Bails a slice when a newer query moves the epoch; disabled costs one bool check.
#[derive(Copy, Clone)]
pub(crate) struct AbortToken<'a> {
    epoch: u64,
    enabled: bool,
    counter: Option<&'a std::sync::atomic::AtomicU64>,
}

impl<'a> AbortToken<'a> {
    #[allow(dead_code)]
    pub(crate) fn disabled() -> Self {
        Self {
            epoch: 0,
            enabled: false,
            counter: None,
        }
    }

    pub(crate) fn live(counter: &'a std::sync::atomic::AtomicU64) -> Self {
        Self {
            epoch: begin_search(counter),
            enabled: cancel_enabled(),
            counter: Some(counter),
        }
    }

    pub(crate) fn aborted(&self) -> bool {
        self.enabled
            && self
                .counter
                .is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed) != self.epoch)
    }
}

/// Runs on `BACKGROUND_THREAD_POOL`, or inline inside a rayon worker where
/// nested `install()` deadlocks. Sorts must route here too, degrading to serial.
pub fn run_on_bg_pool<R>(f: impl FnOnce() -> R + Send) -> R
where
    R: Send,
{
    if rayon::current_thread_index().is_some() {
        f()
    } else {
        BACKGROUND_THREAD_POOL.install(f)
    }
}

/// Same guard for `SEARCH_THREAD_POOL`; every grep entry must route through here.
/// Unconditional `install` deadlocks from a pool worker and inherits the wrong pool.
pub fn run_on_search_pool<R>(f: impl FnOnce() -> R + Send) -> R
where
    R: Send,
{
    if rayon::current_thread_index().is_some() {
        f()
    } else {
        SEARCH_THREAD_POOL.install(f)
    }
}

// One join and at most `width` workers. Results stay in job order.
pub(crate) fn map_search_width<T, F>(n: usize, width: usize, f: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize) -> T + Sync,
{
    if n == 0 {
        return Vec::new();
    }
    let width = width.max(1).min(n);
    if width == 1 {
        return (0..n).map(f).collect();
    }
    run_on_search_pool(|| {
        let f = &f;
        let mut bags: Vec<Vec<T>> = (0..width).map(|_| Vec::new()).collect();
        rayon::scope(|s| {
            for (w, bag) in bags.iter_mut().enumerate() {
                s.spawn(move |_| {
                    let mut i = w;
                    while i < n {
                        bag.push(f(i));
                        i += width;
                    }
                });
            }
        });
        let mut iters = bags.into_iter().map(Vec::into_iter).collect::<Vec<_>>();
        let mut out = Vec::with_capacity(n);
        loop {
            let mut progressed = false;
            for it in &mut iters {
                if let Some(v) = it.next() {
                    out.push(v);
                    progressed = true;
                }
            }
            if !progressed {
                break;
            }
        }
        out
    })
}

#[cfg(test)]
pub fn default_max_threads() -> usize {
    effective_core_count().max(1)
}

fn bg_threads_override() -> Option<usize> {
    std::env::var("FFF_BG_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|n| *n >= 1)
}

fn search_threads_override() -> Option<usize> {
    std::env::var("FFF_SEARCH_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|n| *n >= 1)
}

fn affinity_mask() -> Option<usize> {
    static M: LazyLock<Option<usize>> = LazyLock::new(|| {
        let raw = std::env::var("FFF_AFFINITY").ok()?;
        #[cfg(windows)]
        {
            static LOGGED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
            LOGGED.get_or_init(|| {
                eprintln!("AFFINITY probe active (mask from FFF_AFFINITY)");
            });
        }
        parse_affinity_mask(raw.trim())
    });
    *M
}

pub(crate) fn maybe_pin_search_thread() {
    let Some(mask) = affinity_mask() else {
        return;
    };
    #[cfg(windows)]
    // SAFETY: pseudo-handle valid, mask nonzero; failure ignored (best-effort).
    unsafe {
        SetThreadAffinityMask(GetCurrentThread(), mask);
    }
    #[cfg(not(windows))]
    let _ = mask;
}

fn cancel_enabled() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var_os("FFF_NO_CANCEL").is_none());
    *ON
}

fn parse_affinity_mask(s: &str) -> Option<usize> {
    if s.is_empty() {
        return None;
    }
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        if hex.is_empty() {
            return None;
        }
        usize::from_str_radix(hex, 16).ok().filter(|m| *m != 0)
    } else {
        s.parse::<usize>().ok().filter(|m| *m != 0)
    }
}

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetCurrentThread() -> usize;
    fn SetThreadAffinityMask(h: usize, mask: usize) -> usize;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guards_run_outside_pools() {
        assert!(run_on_bg_pool(|| 1 + 1) == 2);
        assert!(run_on_search_pool(|| 2 + 2) == 4);
    }

    #[test]
    fn abort_token_fires_only_on_newer_search() {
        let counter = std::sync::atomic::AtomicU64::new(0);
        let t = AbortToken::disabled();
        let _ = begin_search(&counter);
        assert!(!t.aborted());
        let live = AbortToken::live(&counter);
        assert!(!live.aborted());
        let _ = begin_search(&counter);
        assert!(live.aborted());
        assert!(!AbortToken::disabled().aborted());
    }

    #[test]
    fn pool_sizes_sane() {
        assert!(search_pool_threads() >= 1);
        assert!(search_pool_threads() <= effective_core_count().max(1));
        assert!(bg_pool_threads() >= 1);
        assert!(default_max_threads() >= 1);
    }

    #[test]
    fn parses_affinity_masks() {
        assert_eq!(parse_affinity_mask("0xff"), Some(0xff));
        assert_eq!(parse_affinity_mask("0XFFF"), Some(0xfff));
        assert_eq!(parse_affinity_mask("255"), Some(255));
        assert_eq!(parse_affinity_mask(""), None);
        assert_eq!(parse_affinity_mask("bogus"), None);
        assert_eq!(parse_affinity_mask("0x"), None);
    }
}
