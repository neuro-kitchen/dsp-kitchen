use super::*;

impl Preview {
    /// Pieces of `channel`'s processed row, `len` samples from each of `starts` (inside `window`),
    /// cut on the device into `out`; the processed window stays there (charged to the budget, the
    /// oldest let go, all of them when others need room). `false`: this chain does not give
    /// `channel`, the window is too large, or this is a browser (which cannot wait for the device).
    pub fn read_pieces(
        &self,
        channel: usize,
        window: Range<u64>,
        starts: &[u64],
        len: usize,
        out: &mut Vec<f32>,
    ) -> DspResult<bool> {
        let Some(row) = self.out_channels.iter().position(|&c| c == channel) else { return Ok(false) };
        if cfg!(target_family = "wasm") || !self.fits_one_block(window.end - window.start) {
            return Ok(false);
        }
        if starts.iter().any(|&s| s < window.start || s + len as u64 > window.end) {
            return Err(DspError::InvalidConfig("a piece outside its window".into()));
        }
        let (rows, samples) = (self.out_channels.len(), (window.end - window.start) as usize);
        let client = Self::client()?;
        let bytes = (rows * samples * 4) as u64;
        // One at a time: two readers of one window make it once
        let _making = self.making.lock().unwrap();
        let kept = {
            let state = self.state.lock().unwrap();
            state.windows.iter().find(|(r, _)| *r == window).map(|(_, h)| h.clone())
        };
        let handle = match kept {
            Some(h) => h,
            None => {
                *VIEW_AT.lock().unwrap_or_else(|e| e.into_inner()) = Some(Instant::now());
                let Some(made) = cubecl::future::reader::try_read_sync(self.rows_on_device(window.clone())) else {
                    return Ok(false);
                };
                let h = made?;
                let mut state = self.state.lock().unwrap();
                while !state.windows.is_empty() && (state.windows.len() as u64 + 1) * bytes > self.windows_limit() {
                    state.windows.remove(0);
                }
                state.windows.push((window.clone(), h.clone()));
                self.charge(&mut state);
                h
            }
        };
        out.clear();
        let at: Vec<u32> = starts
            .iter()
            .flat_map(|&s| (0..len as u64).map(move |k| s + k))
            .map(|s| (s - window.start) as u32)
            .collect();
        let of = vec![row as u32; at.len()];
        out.extend(dspk_ops::core::layout::gather_points(&client, &handle, &of, &at, rows * samples, samples));
        Ok(true)
    }

    /// What [`Self::read_ahead`] read, when it is `read`.
    pub(super) fn take_ahead(&self, read: &Range<u64>) -> Option<DspResult<HostInput>> {
        #[cfg(not(target_family = "wasm"))]
        {
            let (_, handle) = self.ahead.lock().unwrap_or_else(|e| e.into_inner()).take_if(|(r, _)| r == read)?;
            // A reader that panicked: read it here
            handle.join().ok()
        }
        #[cfg(target_family = "wasm")]
        {
            let _ = read;
            None
        }
    }

    /// The chain's input rows over `read` on the device (`[group, read]`): a prefix's output
    /// cropped there, the cached upload of this window, or the recording read (or taken from
    /// `preread`) and uploaded now (kept in the cache when the preview has one, `keep`).
    pub(super) async fn device_input(
        &self,
        ws: &mut ChainWorkspace<f32>,
        read: &Range<u64>,
        keep: bool,
        preread: Option<DspResult<HostInput>>,
        timings: &mut PreviewTimings,
    ) -> DspResult<Handle> {
        let n = (read.end - read.start) as usize;
        match &self.input {
            Input::Prefix(prefix) => {
                let t = Instant::now();
                let rows = prefix.rows_on_device(read.clone()).await?;
                timings.upload += ms(t);
                Ok(rows)
            }
            Input::Recording { cache, .. } => {
                let key = (Arc::as_ptr(&self.source) as *const () as usize, self.group.clone(), read.clone());
                if let Some(input) = cache.as_ref().and_then(|c| c.get(&key)) {
                    timings.input_reused = true;
                    return Ok(input);
                }
                let t = Instant::now();
                let (bytes, format, form) = match preread.or_else(|| self.take_ahead(read)) {
                    Some(res) => res?,
                    None => self.host_input(read)?,
                };
                timings.read += ms(t);
                let t = Instant::now();
                let input = match form {
                    HostForm::Frames => {
                        ws.upload_frames_owned(bytes, format, &self.group, self.source.info().channel_count(), n)
                    }
                    _ => ws.upload_stored_owned(bytes, format, n),
                }
                .map_err(DspError::from)?;
                timings.upload += ms(t);
                if keep && let Some(cache) = cache {
                    // The input is sized to the workspace's capacity (a size class)
                    let held = (self.group.len() * size_class(n) * 4) as u64;
                    cache.put(key, input.clone(), held, ws.client());
                }
                Ok(input)
            }
        }
    }

    /// Runs the chain (without its trailing pointwise ops) over `read`: the processed rows, in a
    /// buffer of their own (the workspace's are reused by the next block).
    pub(super) async fn process(
        &self,
        ws: &mut ChainWorkspace<f32>,
        read: &Range<u64>,
        keep: bool,
        preread: Option<DspResult<HostInput>>,
        timings: &mut PreviewTimings,
    ) -> DspResult<Handle> {
        let (n, nch) = ((read.end - read.start) as usize, self.group.len());
        let input = self.device_input(ws, read, keep, preread, timings).await?;
        // Fixed launch choices: a preview never stops to benchmark kernels for a window size it
        // has not seen (zooming meets a new size at every step), and its numbers do not depend on
        // what a tuner picked
        let _pinned = dspk_ops::base::compute::pin_tuned_choices();
        let t = Instant::now();
        let out = if measuring() {
            #[cfg(not(target_family = "wasm"))]
            let client = ws.client().clone();
            let mut last = Instant::now();
            let mut steps = Vec::new();
            let out = ws.process_handle_with(&input, n, |_| {
                #[cfg(not(target_family = "wasm"))]
                cubecl::future::block_on(client.sync()).ok();
                steps.push(ms(last));
                last = Instant::now();
            });
            timings.steps = steps;
            out
        } else {
            ws.process_handle(&input, n)
        };
        let taken = match self.output_way {
            BlockOutput::Taken => ws.take_output(size_class(n)),
            BlockOutput::Auto | BlockOutput::Original => None,
        };
        let own = taken.unwrap_or_else(|| {
            let own = buffer::empty::<f32>(ws.client(), nch * size_class(n));
            buffer::copy::<f32>(ws.client(), &out, &own, nch * n);
            own
        });
        timings.process += ms(t);
        Ok(own)
    }

    /// This preview's output rows (after its trailing ops) over `range` exactly, on the device
    /// (`[out rows, range]`): what a branch reads as its input. Boxed: a prefix may itself be a
    /// branch of another prefix (the async functions call each other through it).
    pub(super) fn rows_on_device(
        &self,
        range: Range<u64>,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = DspResult<Handle>> + Send + '_>> {
        Box::pin(self.rows_on_device_inner(range))
    }

    pub(super) async fn rows_on_device_inner(&self, range: Range<u64>) -> DspResult<Handle> {
        self.block_async(range.clone(), false).await?;
        let (client, rows, read) = {
            let state = self.state.lock().unwrap();
            let b =
                state.block.as_ref().filter(|b| b.range.start <= range.start && range.end <= b.range.end).ok_or_else(
                    || DspError::ComputeError("the prefix's block was replaced while it was read".into()),
                )?;
            (b.client.clone(), b.device.clone(), b.read.clone())
        };
        let (nch, len) = (self.group.len(), (range.end - range.start) as usize);
        let cropped = buffer::empty::<f32>(&client, nch * len);
        dspk_ops::core::layout::crop_rows::<f32>(
            &client,
            &rows,
            &cropped,
            nch,
            (read.end - read.start) as usize,
            (range.start - read.start) as usize,
            len,
        );
        Ok(match self.trailing_run(&client) {
            Some(run) => {
                let out = buffer::empty::<f32>(&client, nch * len);
                run.apply::<f32>(&client, &cropped, &out, nch * len);
                out
            }
            None => cropped,
        })
    }

    /// The processed block holding `range` (made now when the cached one does not hold it, by
    /// [`Self::warm_async`], waited for here). `slack`: with half a window more on each side, so
    /// small pans reuse it (a view's reads); a reader that asks for exactly what it needs passes
    /// `false`. In a browser nothing may wait for the device: there a block that was not made
    /// ready first is an error.
    pub(super) fn with_block<R>(&self, range: Range<u64>, slack: bool, f: impl FnOnce(&Block) -> R) -> DspResult<R> {
        let holds = |b: &Block| {
            b.data.as_ref().is_some_and(|(region, _)| region.start <= range.start && range.end <= region.end)
        };
        // One block made at a time per preview (two threads asking for one window make it once)
        let _making = self.making.lock().unwrap();
        if let Some(b) = self.state.lock().unwrap().block.as_ref().filter(|b| holds(b)) {
            self.budget.touch(self.id);
            return Ok(f(b));
        }
        *VIEW_AT.lock().unwrap_or_else(|e| e.into_inner()) = Some(Instant::now());
        cubecl::future::reader::try_read_sync(self.warm_async(range.clone(), slack)).ok_or_else(|| {
            DspError::ComputeError(
                "the processed block was not made ready before it was read (a browser cannot wait for the device)"
                    .into(),
            )
        })??;
        let state = self.state.lock().unwrap();
        let b = state
            .block
            .as_ref()
            .filter(|b| holds(b))
            .ok_or_else(|| DspError::ComputeError("the processed block was replaced while it was read".into()))?;
        Ok(f(b))
    }

    /// Makes the block holding `range` ready on the device (processing it when the kept one does
    /// not hold it). Nothing is read back.
    pub(super) async fn block_async(&self, range: Range<u64>, slack: bool) -> DspResult<()> {
        let (want, read, client) = {
            let mut state = self.state.lock().unwrap();
            if state.block.as_ref().is_some_and(|b| b.range.start <= range.start && range.end <= b.range.end) {
                drop(state);
                self.budget.touch(self.id);
                return Ok(());
            }
            let (want, read) = self.plan(range, slack);
            // The block this replaces goes first (its memory is free for the new one)
            let client = match state.block.take() {
                Some(b) => {
                    if let Some((_, data)) = b.data {
                        state.spare = data;
                    }
                    Some(b.client)
                }
                None => None,
            };
            self.charge(&mut state);
            (want, read, client)
        };
        // Room in the budget before anything is allocated: other views release what they keep
        let client = match client {
            Some(c) => c,
            None => Self::client()?,
        };
        self.make_room(&read, 0, Some(&client));
        let (mut ws, capacity) = {
            let mut state = self.state.lock().unwrap();
            self.workspace(&mut state, (read.end - read.start) as usize)?
        };
        let mut timings = PreviewTimings { tiles: 1, ..Default::default() };
        let processed = self.process(&mut ws, &read, true, None, &mut timings).await;
        let client = ws.client().clone();
        if measuring() {
            timings.device_reserved = client.memory_report(cubecl::MemoryScope::Device).usage().bytes_reserved;
        }
        let mut state = self.state.lock().unwrap();
        state.workspace = Some((ws, capacity));
        state.block = Some(Block { range: want, read, device: processed?, client, data: None });
        state.timings = timings;
        self.charge(&mut state);
        Ok(())
    }

    /// Makes the block holding `range` ready with its samples on the host, reading the device's
    /// answer back without blocking (a browser hands it back only asynchronously). The desktop
    /// and a server wait for it ([`Self::read`]), a browser's engine awaits it before reading.
    pub async fn warm_async(&self, range: Range<u64>, slack: bool) -> DspResult<()> {
        self.block_async(range.clone(), slack).await?;
        let (handle, client, read, want) = {
            let state = self.state.lock().unwrap();
            let Some(b) = state.block.as_ref().filter(|b| b.range.start <= range.start && range.end <= b.range.end)
            else {
                return Err(DspError::ComputeError("the processed block was replaced while it was made".into()));
            };
            if b.data.as_ref().is_some_and(|(region, _)| region.start <= range.start && range.end <= region.end) {
                return Ok(());
            }
            (b.device.clone(), b.client.clone(), b.read.clone(), b.range.clone())
        };
        // Only what is read comes back (and half of it more on each side for pans), not the block
        let len = range.end - range.start;
        let region = if slack {
            range.start.saturating_sub(len / 2).max(want.start)..(range.end + len / 2).min(want.end)
        } else {
            range.clone()
        };
        let t = Instant::now();
        let host = std::mem::take(&mut self.state.lock().unwrap().spare);
        let data = self.download_region(&client, &handle, &read, &region, host).await?;
        let mut state = self.state.lock().unwrap();
        state.timings.readback = ms(t);
        // Still the block read back (not replaced meanwhile)
        let current = state.block.as_ref().is_some_and(|b| b.range == want && b.read == read);
        drop(state);
        if current {
            // Its whole tiles are kept: computed anyway
            self.keep_tiles_of_block(&region, &data);
            let mut state = self.state.lock().unwrap();
            if let Some(b) = state.block.as_mut().filter(|b| b.range == want && b.read == read) {
                b.data = Some((region, data));
            }
        }
        Ok(())
    }

    /// Samples `region` of every row of a block's device buffer (rows over `read`), after the
    /// chain's trailing ops, channel-major: cropped on the device and read back in one transfer
    /// of `rows × region` values.
    pub(super) async fn download_region(
        &self,
        client: &Client,
        rows: &Handle,
        read: &Range<u64>,
        region: &Range<u64>,
        mut host: Vec<f32>,
    ) -> DspResult<Vec<f32>> {
        let (nch, n) = (self.group.len(), (read.end - read.start) as usize);
        let m = (region.end - region.start) as usize;
        if nch == 0 || m == 0 {
            return Ok(Vec::new());
        }
        let cropped = buffer::empty::<f32>(client, nch * m);
        dspk_ops::core::layout::crop_rows::<f32>(
            client,
            rows,
            &cropped,
            nch,
            n,
            (region.start - read.start) as usize,
            m,
        );
        let out = match self.trailing_run(client) {
            Some(run) => {
                let out = buffer::empty::<f32>(client, nch * m);
                run.apply::<f32>(client, &cropped, &out, nch * m);
                out
            }
            None => cropped,
        };
        buffer::download_prefix_into_async::<f32>(client, out, nch * m, &mut host)
            .await
            .map_err(DspError::ComputeError)?;
        Ok(host)
    }

    /// Reduces rows over `read` (`rows`, on `client`) to `columns` over the interior `valid`, the
    /// chain's trailing ops applied on the way, and reads the columns back (before `finish`).
    pub(super) async fn reduce(
        &self,
        client: Client,
        rows: Handle,
        read: Range<u64>,
        valid: Range<u64>,
        columns: Columns,
        width: usize,
    ) -> DspResult<Vec<[f32; 2]>> {
        let nch = self.group.len();
        let n = (read.end - read.start) as usize;
        let run = self.trailing_run(&client);
        let map = run.as_ref().map(|r| PointwiseMap { codes: r.codes(), params: r.params(), count: r.count() });
        let Some(out) = envelope_launch_mapped::<f32>(&client, &rows, nch, n, read.start, valid, columns, map)? else {
            return Ok(vec![EMPTY; nch * width]);
        };
        let pairs = buffer::download_prefix_async::<f32>(&client, out, nch * width * 2)
            .await
            .map_err(DspError::ComputeError)?;
        Ok(pairs.as_chunks::<2>().0.to_vec())
    }

    /// Answers zoomed-out columns from the attached pyramid (when covered or wider than
    /// [`PREVIEW_MAX_TILES`]) or the kept [`State::columns`] ring, without acquiring the GPU lock.
    pub(super) fn cached_or_pyramid_columns(
        &self,
        range: &Range<u64>,
        width: usize,
    ) -> DspResult<Option<Vec<[f32; 2]>>> {
        let len = range.end - range.start;
        // 1. Covered by the pyramid at >= base resolution.
        if let Some(pyramid) = self.pyramid.get()
            && len >= pyramid.base() * width as u64
            && pyramid.covers(range.start, range.end)
        {
            let rows: Vec<usize> = (0..self.out_channels.len()).collect();
            let mut out = vec![[f32::NAN; 2]; rows.len() * width];
            if pyramid.envelope(&rows, range.start, range.end, width, &mut out)? {
                let mut state = self.state.lock().unwrap();
                state.put_columns(range.clone(), width, out.clone());
                state.columns_complete = true;
                return Ok(Some(out));
            }
        }
        // 2. Cached complete columns in the ring buffer.
        {
            let mut state = self.state.lock().unwrap();
            if let Some(v) = state.get_columns(range, width) {
                state.columns_complete = true;
                drop(state);
                self.budget.touch(self.id);
                return Ok(Some(v));
            }
        }
        // 3. Past the GPU tile budget: serve from the pyramid (falling back to level 0 when
        //    columns are finer than `base` so high-channel / wide views have no blank dead zone).
        if !self.exact_now(len) {
            if let Some(pyramid) = self.pyramid.get() {
                let rows: Vec<usize> = (0..self.out_channels.len()).collect();
                let mut out = vec![[f32::NAN; 2]; rows.len() * width];
                pyramid.envelope_clamped(&rows, range.start, range.end, width, &mut out)?;
                let complete = pyramid.covers(range.start, range.end);
                let mut state = self.state.lock().unwrap();
                if complete {
                    state.put_columns(range.clone(), width, out.clone());
                }
                state.columns_complete = complete;
                return Ok(Some(out));
            }
            self.state.lock().unwrap().columns_complete = false;
            return Ok(Some(vec![[f32::NAN; 2]; self.group.len() * width]));
        }
        Ok(None)
    }

    /// `[min, max]` of each of `width` even columns of samples `range`, for every row of the group
    /// (row after row, NaN where a column holds no sample):
    /// - Served from the attached [`Pyramid`] when covered or wider than [`PREVIEW_MAX_TILES`]
    ///   while the background GPU builder fills unbuilt pages outward from the viewport center.
    /// - Computed on the GPU (1 block or up to [`PREVIEW_MAX_TILES`] tiles) otherwise.
    pub async fn columns_async(&self, range: Range<u64>, width: usize) -> DspResult<Vec<[f32; 2]>> {
        self.columns_async_with_cancel(range, width, None).await
    }

    pub(super) async fn columns_async_with_cancel(
        &self,
        range: Range<u64>,
        width: usize,
        cancel: Option<&AtomicBool>,
    ) -> DspResult<Vec<[f32; 2]>> {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(DspError::ComputeError("a newer view replaced this one".into()));
        }
        let len = range.end - range.start;
        let one_block = self.fits_one_block(len);
        self.focus.store((range.start + range.end) / 2, Ordering::Relaxed);
        self.start_pyramid_builder(!one_block);
        // A browser has no builder thread: a window past the preview's tiles builds the pyramid
        // pages nearest it for a moment, then is drawn from what is built
        #[cfg(target_family = "wasm")]
        if !self.exact_now(len) && self.pyramid.get().is_some_and(|p| !p.covers(range.start, range.end)) {
            self.fill_pyramid_near(&range, PYRAMID_FILL_MS).await;
        }

        if let Some(out) = self.cached_or_pyramid_columns(&range, width)? {
            return Ok(out);
        }

        self.state.lock().unwrap().columns_complete = true;
        // The newest range at this width (this view's zoom or pan supersedes its earlier requests)
        {
            let mut latest = self.latest.lock().unwrap();
            latest.retain(|(w, _)| *w != width);
            latest.push((width, range.clone()));
        }
        // One computation per range and width: the same asked by another view waits for it
        let key = (range.clone(), width);
        loop {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(DspError::ComputeError("a newer view replaced this one".into()));
            }
            let busy = {
                let mut flights = self.in_flight.lock().unwrap();
                let busy = flights.iter().any(|(k, _)| *k == key);
                if !busy {
                    flights.push((key.clone(), Vec::new()));
                }
                busy
            };
            if !busy {
                break;
            }
            InFlight { preview: self, key: &key }.await;
            if let Some(v) = self.state.lock().unwrap().get_columns(&range, width) {
                return Ok(v);
            }
        }
        let _flight = Flight { preview: self, key: key.clone() };
        *VIEW_AT.lock().unwrap_or_else(|e| e.into_inner()) = Some(Instant::now());
        let nch = self.group.len();
        let columns = Columns::Even { start: range.start, len, width };
        let mut acc = if one_block {
            self.block_async(range.clone(), true).await?;
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(DspError::ComputeError("a newer view replaced this one".into()));
            }
            let (client, rows, read) = {
                let state = self.state.lock().unwrap();
                let b = state
                    .block
                    .as_ref()
                    .filter(|b| b.range.start <= range.start && range.end <= b.range.end)
                    .ok_or_else(|| {
                        DspError::ComputeError("the processed block was replaced while it was reduced".into())
                    })?;
                (b.client.clone(), b.device.clone(), b.read.clone())
            };
            let t = Instant::now();
            let acc = self.reduce(client, rows, read, range.clone(), columns, width).await?;
            self.state.lock().unwrap().timings.readback = ms(t);
            acc
        } else {
            let tile = self
                .tile_samples()
                .ok_or_else(|| DspError::InvalidConfig("the chain's settling halo alone fills a preview tile".into()))?
                as u64;
            // Room for two tiles in flight (one reduced while the next runs) and their workspace
            let first = self.read_range(&(range.start..(range.start + tile).min(range.end)));
            let client = Self::client()?;
            self.make_room(&first, 1, Some(&client));
            let mut timings = PreviewTimings::default();
            let mut acc = vec![EMPTY; nch * width];
            // The tile launched last, whose columns are read back after the next one is launched
            let mut pending: Option<(Client, Handle, Range<u64>, Range<u64>)> = None;
            #[cfg(not(target_family = "wasm"))]
            let mut prefetched: Option<(Range<u64>, std::thread::JoinHandle<DspResult<HostInput>>)> = None;
            let mut start = range.start;
            loop {
                let next = (start < range.end).then(|| start..(start + tile).min(range.end));
                // This view zoomed or panned since: what this computes is not drawn, stop here
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed))
                    || self.latest.lock().unwrap().iter().any(|(w, r)| *w == width && *r != range)
                {
                    tracing::debug!(
                        ?range,
                        width,
                        "a processed view stopped: a newer request of the same view replaced it"
                    );
                    return Err(DspError::ComputeError("a newer view replaced this one".into()));
                }
                if let Some(want) = &next {
                    let read = self.read_range(want);
                    // Room for this tile before anything of it is allocated; with no room for two
                    // in flight, the last one is read back first
                    self.make_room(&read, 1, Some(&client));
                    let two = 2 * Self::BUFFERS_PER_BLOCK * self.block_bytes(&read);
                    if !self.budget.fits(two, Some(&client))
                        && let Some((c, rows, read, valid)) = pending.take()
                    {
                        let t = Instant::now();
                        let part = self.reduce(c, rows, read, valid, columns, width).await?;
                        timings.readback += ms(t);
                        for (a, p) in acc.iter_mut().zip(part) {
                            *a = merge(*a, p);
                        }
                    }
                    #[cfg(not(target_family = "wasm"))]
                    let preread = match prefetched.take() {
                        Some((r, handle)) if r == read => Some(
                            handle
                                .join()
                                .unwrap_or_else(|_| Err(DspError::ComputeError("prefetch thread panicked".into()))),
                        ),
                        _ => None,
                    };
                    #[cfg(target_family = "wasm")]
                    let preread = None;
                    let (mut ws, capacity) = {
                        let mut state = self.state.lock().unwrap();
                        self.workspace(&mut state, (read.end - read.start) as usize)?
                    };
                    let processed = self.process(&mut ws, &read, false, preread, &mut timings).await;
                    let client = ws.client().clone();
                    self.state.lock().unwrap().workspace = Some((ws, capacity));
                    let launched = (client, processed?, read, want.clone());
                    // Start reading the subsequent tile on a background thread before blocking on
                    // the previous tile's GPU reduction.
                    #[cfg(not(target_family = "wasm"))]
                    if want.end < range.end && !cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                        let after = want.end..(want.end + tile).min(range.end);
                        prefetched = self.spawn_prefetch(self.read_range(&after));
                    }
                    // The previous tile's columns, while this one runs on the device
                    if let Some((client, rows, read, valid)) = pending.replace(launched) {
                        let t = Instant::now();
                        let part = self.reduce(client, rows, read, valid, columns, width).await?;
                        timings.readback += ms(t);
                        for (a, p) in acc.iter_mut().zip(part) {
                            *a = merge(*a, p);
                        }
                    }
                    timings.tiles += 1;
                    start = want.end;
                } else {
                    if let Some((client, rows, read, valid)) = pending.take() {
                        let t = Instant::now();
                        let part = self.reduce(client, rows, read, valid, columns, width).await?;
                        timings.readback += ms(t);
                        for (a, p) in acc.iter_mut().zip(part) {
                            *a = merge(*a, p);
                        }
                    }
                    break;
                }
            }
            if measuring() {
                timings.device_reserved = client.memory_report(cubecl::MemoryScope::Device).usage().bytes_reserved;
            }
            let mut state = self.state.lock().unwrap();
            state.timings = timings;
            self.charge(&mut state);
            drop(state);
            acc
        };
        finish(&mut acc);
        self.state.lock().unwrap().put_columns(range, width, acc.clone());
        Ok(acc)
    }

    /// [`Self::columns_async`], answered from the last one when it was for this range and width,
    /// else made now, waited for (the desktop, a server; in a browser it is made first).
    pub fn columns(&self, range: Range<u64>, width: usize) -> DspResult<Vec<[f32; 2]>> {
        self.columns_cancellable(range, width, None)
    }

    /// [`Self::columns`] with cooperative cancellation: updates `latest` before waiting on
    /// `making` so an in-flight stale request stops immediately, and serves pyramid/cached
    /// columns without acquiring `making`.
    pub fn columns_cancellable(
        &self,
        range: Range<u64>,
        width: usize,
        cancel: Option<&AtomicBool>,
    ) -> DspResult<Vec<[f32; 2]>> {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(DspError::ComputeError("a newer view replaced this one".into()));
        }
        // Publish the newest range for this width BEFORE acquiring `making` so any running tile
        // loop sees it and aborts instead of serializing behind it
        {
            let mut latest = self.latest.lock().unwrap();
            latest.retain(|(w, _)| *w != width);
            latest.push((width, range.clone()));
        }
        let len = range.end - range.start;
        let one_block = self.fits_one_block(len);
        self.focus.store((range.start + range.end) / 2, Ordering::Relaxed);
        self.start_pyramid_builder(!one_block);
        // Fast path: covered pyramid, cached columns, or zoomed-out pyramid reads need no GPU lock
        if let Some(out) = self.cached_or_pyramid_columns(&range, width)? {
            return Ok(out);
        }
        let _making = self.making.lock().unwrap();
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(DspError::ComputeError("a newer view replaced this one".into()));
        }
        cubecl::future::reader::try_read_sync(self.columns_async_with_cancel(range, width, cancel))
            .ok_or_else(|| DspError::ComputeError("the processed columns were not made ready before they were read (a browser cannot wait for the device)".into()))?
    }

    /// The processed rows of `channels` over `samples`, channel-major into `out` (row `k` of
    /// `out` is `channels[k]`). Channels the chain does not give (outside the group) are left
    /// untouched in `out` and their positions `k` returned, for the caller to fill.
    ///
    /// `slack`: process half a window more on each side, so small pans reuse the block (a
    /// view's reads); a reader that asks for exactly what it needs passes `false`.
    pub fn read(&self, channels: &[usize], samples: Range<u64>, slack: bool, out: &mut [f32]) -> DspResult<Vec<usize>> {
        let n = (samples.end - samples.start) as usize;
        let rows: Vec<Option<usize>> = channels.iter().map(|c| self.out_channels.iter().position(|g| g == c)).collect();
        if rows.iter().any(Option::is_some) {
            self.with_block(samples.clone(), slack, |b| {
                let Some((region, data)) = b.data.as_ref() else { return };
                let (m, a) = ((region.end - region.start) as usize, (samples.start - region.start) as usize);
                for (k, row) in rows.iter().enumerate() {
                    if let Some(r) = row {
                        out[k * n..(k + 1) * n].copy_from_slice(&data[r * m + a..r * m + a + n]);
                    }
                }
            })?;
        }
        Ok(rows.iter().enumerate().filter(|(_, r)| r.is_none()).map(|(k, _)| k).collect())
    }
}

/// Waits until the columns `key` stop being computed ([`Preview::in_flight`]).
struct InFlight<'a> {
    preview: &'a Preview,
    key: &'a (Range<u64>, usize),
}

impl std::future::Future for InFlight<'_> {
    type Output = ();

    fn poll(self: std::pin::Pin<&mut Self>, cx: &mut std::task::Context<'_>) -> std::task::Poll<()> {
        let mut flights = self.preview.in_flight.lock().unwrap();
        match flights.iter_mut().find(|(k, _)| k == self.key) {
            Some((_, waiting)) => {
                waiting.push(cx.waker().clone());
                std::task::Poll::Pending
            }
            None => std::task::Poll::Ready(()),
        }
    }
}

/// The columns `key` being computed: done when dropped (finished, failed or cancelled), waking
/// the requests waiting for them.
struct Flight<'a> {
    preview: &'a Preview,
    key: (Range<u64>, usize),
}

impl Drop for Flight<'_> {
    fn drop(&mut self) {
        let waiting = {
            let mut flights = self.preview.in_flight.lock().unwrap();
            let at = flights.iter().position(|(k, _)| *k == self.key);
            at.map(|i| flights.swap_remove(i).1).unwrap_or_default()
        };
        for w in waiting {
            w.wake();
        }
    }
}
