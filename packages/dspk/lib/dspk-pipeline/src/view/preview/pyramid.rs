use super::*;

impl Preview {
    /// Attaches a resumable min/max [`Pyramid`] (mmapped `drv/<drv_uuid>_drv_<source>.minmax` or
    /// in-memory) to hold the final op's zoomed-out overview.
    pub fn attach_pyramid(&self, pyramid: Arc<Pyramid>) {
        let _ = self.pyramid.set(pyramid);
    }

    /// The attached processed pyramid, if any.
    pub fn pyramid(&self) -> Option<&Arc<Pyramid>> {
        self.pyramid.get()
    }

    /// Whether the processed pyramid is built completely and its background GPU builder has
    /// finished releasing its device workspace.
    pub fn is_pyramid_complete(&self) -> bool {
        !self.building_pyramid.load(Ordering::SeqCst) && self.pyramid.get().is_some_and(|p| p.is_complete())
    }

    /// Steers the background GPU pyramid builder toward `sample` and starts it if needed.
    pub fn focus_pyramid(&self, sample: u64) {
        self.focus.store(sample, Ordering::Relaxed);
        self.start_pyramid_builder(false);
    }

    /// Registers a listener notified whenever pages of the processed pyramid complete.
    pub fn watch(&self, on_progress: OnProgress) {
        self.listeners.lock().unwrap_or_else(|e| e.into_inner()).push(on_progress);
    }

    /// Progress of the processed pyramid (`None` when no pyramid is attached).
    pub fn pyramid_progress(&self) -> Option<Progress> {
        let p = self.pyramid.get()?;
        Some(Progress { filled: 0..0, done: p.done_samples(), total: p.samples() })
    }

    /// Built-column map of the processed pyramid (`None` when no pyramid is attached).
    pub fn pyramid_built(&self, columns: usize) -> Option<Vec<bool>> {
        Some(self.pyramid.get()?.built_columns(columns))
    }

    /// Starts the background GPU pyramid builder if a pyramid is attached and not yet complete.
    /// `soon == false`: debounced by [`FREEZE_AFTER_SECS`] so rapid parameter drags in a zoomed-in
    /// view don't thrash the GPU or disk; `soon == true`: starts promptly for zoomed-out views.
    pub(super) fn start_pyramid_builder(&self, soon: bool) {
        #[cfg(target_family = "wasm")]
        let _ = soon;
        let Some(pyramid) = self.pyramid.get().cloned() else { return };
        if pyramid.is_complete() {
            return;
        }
        *self.last_view.lock().unwrap_or_else(|e| e.into_inner()) = Instant::now();
        #[cfg(not(target_family = "wasm"))]
        {
            let Some(me) = self.me.get().cloned() else { return };
            if self.building_pyramid.swap(true, Ordering::SeqCst) {
                return;
            }
            let focus = self.focus.clone();
            let cancel = self.pyramid_cancel.clone();
            let listeners = self.listeners.clone();
            let building = self.building_pyramid.clone();
            let spawned = std::thread::Builder::new().name("dspk-drv-pyramid".into()).spawn(move || {
                // Debounce in small steps so cancellation (e.g. a chain edited and replaced)
                // stops promptly without thrashing the GPU or disk
                let delay = if soon { YIELD_TO_VIEWS_SECS } else { FREEZE_AFTER_SECS };
                let t0 = Instant::now();
                while t0.elapsed().as_secs_f64() < delay {
                    if cancel.load(Ordering::Relaxed) || me.strong_count() == 0 {
                        building.store(false, Ordering::SeqCst);
                        return;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(50));
                }
                Self::build_pyramid(&me, pyramid, focus, cancel, listeners, &building);
                building.store(false, Ordering::SeqCst);
            });
            if spawned.is_err() {
                self.building_pyramid.store(false, Ordering::SeqCst);
            }
        }
    }

    /// Fills `pyramid` progressively outward from `focus` on the GPU, committing each completed
    /// page directly into the mmapped file and notifying `listeners`. Never discards completed
    /// pages on pause, VRAM pressure, or cancellation.
    #[cfg(not(target_family = "wasm"))]
    pub(super) fn build_pyramid(
        me: &Weak<Preview>,
        pyramid: Arc<Pyramid>,
        focus: Arc<AtomicU64>,
        cancel: Arc<AtomicBool>,
        listeners: Arc<Mutex<Vec<OnProgress>>>,
        building: &AtomicBool,
    ) {
        let (source, group, stages, budget) = {
            let Some(p) = me.upgrade() else { return };
            (p.recipe.0.clone(), p.recipe.1.clone(), p.recipe.2.clone(), p.budget.clone())
        };
        // One background GPU pyramid pass at a time
        let _one = FREEZING.lock().unwrap_or_else(|e| e.into_inner());
        if cancel.load(Ordering::Relaxed) || me.strong_count() == 0 || pyramid.is_complete() {
            return;
        }
        // Quarter of a view's block so interactive zoomed-in views always have headroom
        let quarter = (budget.limit() / (4 * Self::BUFFERS_PER_BLOCK) / 4) as usize;
        let Ok(builder) = Preview::new(source, group, stages) else { return };
        let builder = Arc::new(builder.with_budget(budget.clone()).with_max_values(quarter.max(1 << 20)));
        Preview::register(&builder);
        let Ok(client) = Self::client() else { return };
        let rows = builder.out_channels.len();
        let base = pyramid.base();
        let pages = pyramid.pages();
        let page_samples = pyramid.page_samples();
        let total = pyramid.samples();
        let fit = (builder.max_values / builder.group.len().max(1))
            .saturating_sub(builder.halo.0 + builder.halo.1 + 2 * READ_GRID as usize) as u64;
        let max_pages = (fit / page_samples).max(1);

        loop {
            if cancel.load(Ordering::Relaxed) || me.strong_count() == 0 || pyramid.is_complete() {
                break;
            }
            // Dynamically pick the unbuilt page nearest the current viewport center
            let mid = (focus.load(Ordering::Relaxed) / page_samples).min(pages.saturating_sub(1));
            let mut next_page = None;
            for d in 0..pages {
                if mid + d < pages && !pyramid.page_built(mid + d) {
                    next_page = Some(mid + d);
                    break;
                }
                if d > 0
                    && let Some(p) = mid.checked_sub(d)
                    && !pyramid.page_built(p)
                {
                    next_page = Some(p);
                    break;
                }
            }
            let Some(first_page) = next_page else { break };
            // Batch consecutive unbuilt pages up to `max_pages`
            let mut last_page = first_page;
            while last_page + 1 < pages
                && (last_page + 1 - first_page) < max_pages
                && !pyramid.page_built(last_page + 1)
            {
                last_page += 1;
            }
            let seg_start = pyramid.page_range(first_page).start;
            let seg_end = pyramid.page_range(last_page).end;
            let seg_samples = (seg_end - seg_start) as usize;
            let need = (Self::BUFFERS_PER_BLOCK as usize
                * builder.group.len()
                * size_class(seg_samples + builder.halo.0 + builder.halo.1 + 2 * READ_GRID as usize)
                * 4) as u64;

            // Yield while a zoomed-in view is actively drawing or VRAM is tight (never discarding
            // pages already committed to the mmapped file)
            let mut stop = false;
            loop {
                if cancel.load(Ordering::Relaxed) || me.strong_count() == 0 {
                    stop = true;
                    break;
                }
                let viewing = VIEW_AT
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .is_some_and(|t| t.elapsed().as_secs_f64() < YIELD_TO_VIEWS_SECS);
                if !viewing && budget.fits(need, Some(&client)) {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            if stop || cancel.load(Ordering::Relaxed) || me.strong_count() == 0 {
                break;
            }
            let total_buckets = (seg_end - seg_start).div_ceil(base) as usize;
            let Ok(part) =
                cubecl::future::block_on(builder.reduce_buckets_async(seg_start..seg_end, base, total_buckets))
            else {
                std::thread::sleep(std::time::Duration::from_millis(200));
                continue;
            };
            // Commit each page into the mmapped pyramid (persisting its ready bit immediately)
            let mut bucket_off = 0usize;
            for page in first_page..=last_page {
                let count = pyramid.page_buckets(page);
                let mut page_rows = Vec::with_capacity(rows * count);
                for r in 0..rows {
                    let row_start = r * total_buckets + bucket_off;
                    page_rows.extend_from_slice(&part[row_start..row_start + count]);
                }
                let _ = pyramid.build_page_from_buckets(page, &page_rows);
                bucket_off += count;
            }
            let progress = Progress { filled: seg_start..seg_end, done: pyramid.done_samples(), total };
            let snapshot: Vec<OnProgress> = listeners.lock().unwrap_or_else(|e| e.into_inner()).clone();
            if pyramid.is_complete() {
                drop(builder);
                let _ = cubecl::future::block_on(client.sync());
                drop(client);
                drop(_one);
                building.store(false, Ordering::SeqCst);
                for cb in snapshot {
                    cb(progress.clone());
                }
                return;
            }
            for cb in snapshot {
                cb(progress.clone());
            }
        }
        drop(builder);
        let _ = cubecl::future::block_on(client.sync());
        drop(client);
        drop(_one);
        building.store(false, Ordering::SeqCst);
    }

    /// Reduces `range` on the GPU into `count` exact level-0 buckets of `base` samples (before
    /// `finish`, so empty buckets remain [`EMPTY`], as [`Pyramid::build_page_from_buckets`] expects).
    #[cfg(not(target_family = "wasm"))]
    pub(super) async fn reduce_buckets_async(
        &self,
        range: Range<u64>,
        base: u64,
        count: usize,
    ) -> DspResult<Vec<[f32; 2]>> {
        let nch = self.group.len();
        let columns = Columns::Buckets { origin: range.start, size: base, count };
        if self.fits_one_block(range.end - range.start) {
            self.block_async(range.clone(), false).await?;
            let (client, rows, read) = {
                let state = self.state.lock().unwrap();
                let b = state
                    .block
                    .as_ref()
                    .filter(|b| b.range.start <= range.start && range.end <= b.range.end)
                    .ok_or_else(|| DspError::ComputeError("the builder block was replaced".into()))?;
                (b.client.clone(), b.device.clone(), b.read.clone())
            };
            return self.reduce(client, rows, read, range, columns, count).await;
        }
        let tile = self
            .tile_samples()
            .ok_or_else(|| DspError::InvalidConfig("the chain's settling halo alone fills a preview tile".into()))?
            as u64;
        let client = Self::client()?;
        let mut timings = PreviewTimings::default();
        let mut acc = vec![EMPTY; nch * count];
        let mut start = range.start;
        while start < range.end {
            let want = start..(start + tile).min(range.end);
            let read = self.read_range(&want);
            self.make_room(&read, 0, Some(&client));
            let (mut ws, capacity) = {
                let mut state = self.state.lock().unwrap();
                self.workspace(&mut state, (read.end - read.start) as usize)?
            };
            let processed = self.process(&mut ws, &read, false, None, &mut timings).await?;
            let c = ws.client().clone();
            self.state.lock().unwrap().workspace = Some((ws, capacity));
            let part = self.reduce(c, processed, read, want.clone(), columns, count).await?;
            for (a, p) in acc.iter_mut().zip(part) {
                *a = merge(*a, p);
            }
            start = want.end;
        }
        Ok(acc)
    }
}
