//! The threads a view's host work is split over. On the desktop and a server: rayon's own. In a
//! browser built with threads: a pool of web workers the page starts ([`start_browser_pool`]),
//! used once every worker runs, and never from the page's own thread (which may not wait). Else
//! one thread.

#[cfg(all(target_family = "wasm", target_feature = "atomics"))]
mod browser {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// At most this many workers: each holds a stack, and the page draws on others.
    const MAX_WORKERS: usize = 8;

    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    static READY: AtomicUsize = AtomicUsize::new(0);

    /// Starts the workers (once; from the page's thread). They become usable when all run.
    pub fn start_browser_pool() {
        if POOL.get().is_some() {
            return;
        }
        let cores = wasm_thread::available_parallelism().map_or(1, |n| n.get());
        // The page's thread and its drawing keep two cores
        let workers = cores.saturating_sub(2).min(MAX_WORKERS);
        if workers < 2 {
            return;
        }
        // `build`, not `build_global`: that one waits for the workers, which start only after the
        // page's thread returns to the browser
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .start_handler(|_| {
                READY.fetch_add(1, Ordering::Release);
            })
            .spawn_handler(|thread| wasm_thread::Builder::new().spawn(move || thread.run()).map(drop))
            .build();
        match pool {
            Ok(pool) => drop(POOL.set(pool)),
            Err(e) => tracing::warn!("could not start the browser's worker pool: {e}"),
        }
    }

    pub fn pool() -> Option<&'static rayon::ThreadPool> {
        let pool = POOL.get()?;
        let usable = wasm_thread::is_web_worker_thread() && READY.load(Ordering::Acquire) >= pool.current_num_threads();
        usable.then_some(pool)
    }
}

#[cfg(all(target_family = "wasm", target_feature = "atomics"))]
pub use browser::start_browser_pool;

/// Nothing to start here: rayon starts its own threads, or this build has none.
#[cfg(not(all(target_family = "wasm", target_feature = "atomics")))]
pub fn start_browser_pool() {}

/// Threads [`run`] has here, now.
pub(crate) fn threads() -> usize {
    #[cfg(not(target_family = "wasm"))]
    return rayon::current_num_threads();
    #[cfg(all(target_family = "wasm", target_feature = "atomics"))]
    return browser::pool().map_or(1, rayon::ThreadPool::current_num_threads);
    #[cfg(all(target_family = "wasm", not(target_feature = "atomics")))]
    return 1;
}

/// Runs `parallel` (rayon calls inside it use the pool), or `serial` where there is one thread.
pub(crate) fn run<R: Send>(parallel: impl FnOnce() -> R + Send, serial: impl FnOnce() -> R) -> R {
    #[cfg(not(target_family = "wasm"))]
    {
        let _ = serial;
        parallel()
    }
    #[cfg(all(target_family = "wasm", target_feature = "atomics"))]
    match browser::pool() {
        Some(pool) => pool.install(parallel),
        None => serial(),
    }
    #[cfg(all(target_family = "wasm", not(target_feature = "atomics")))]
    {
        let _ = parallel;
        serial()
    }
}
