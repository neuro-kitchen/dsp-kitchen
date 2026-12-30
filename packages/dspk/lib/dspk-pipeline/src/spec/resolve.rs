use super::*;

/// The chain of a valid spec, in order: the `read` node, the processing nodes, the `write` node.
#[derive(Debug, Clone)]
pub struct Chain<'a> {
    pub read: (&'a str, &'a Node),
    pub stages: Vec<(&'a str, &'a Node)>,
    pub write: (&'a str, &'a Node),
}

impl PipelineSpec {
    /// Parses JSON.
    pub fn from_json(text: &str) -> Result<Self, PipelineError> {
        let error = match serde_json::from_str(text) {
            Ok(spec) => return Ok(spec),
            Err(e) => PipelineError::Parse(e.to_string()),
        };
        // One made by a newer dspk may name a version this one's nodes have no field for: say that
        let Ok(mut value) = serde_json::from_str::<serde_json::Value>(text) else { return Err(error) };
        crate::check_pins(&mut value).map_err(PipelineError::Invalid)?;
        serde_json::from_value(value).map_err(|_| error)
    }

    /// Parses TOML.
    pub fn from_toml(text: &str) -> Result<Self, PipelineError> {
        toml::from_str(text).map_err(|e| PipelineError::Parse(e.to_string()))
    }

    /// Reads a spec file: `.toml` as TOML, anything else as JSON.
    pub fn load(path: &Path) -> Result<Self, PipelineError> {
        let text = std::fs::read_to_string(path).map_err(|e| PipelineError::Io(format!("{}: {e}", path.display())))?;
        match path.extension().and_then(|e| e.to_str()) {
            Some("toml") => Self::from_toml(&text),
            _ => Self::from_json(&text),
        }
    }

    /// The canonical form: pretty JSON with every default written out.
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("a spec always serializes")
    }

    /// JSON Schema of the spec (editors validate and complete spec files against it).
    pub fn json_schema() -> String {
        serde_json::to_string_pretty(&schemars::schema_for!(PipelineSpec)).expect("a schema always serializes")
    }

    /// Checks the version and the graph; returns the chain from `read` to `write`.
    pub fn chain(&self) -> Result<Chain<'_>, PipelineError> {
        let invalid = |msg: String| Err(PipelineError::Invalid(msg));
        if self.dspk_pipeline != SPEC_VERSION {
            return invalid(format!(
                "spec version {} is not supported (this dspk reads version {SPEC_VERSION})",
                self.dspk_pipeline
            ));
        }
        let of_op = |want: fn(&Node) -> bool| {
            self.nodes.iter().filter(|(_, n)| want(n)).map(|(id, _)| id.as_str()).collect::<Vec<_>>()
        };
        let reads = of_op(|n| matches!(n, Node::Read { .. }));
        let writes = of_op(|n| matches!(n, Node::Write { .. }));
        if reads.len() != 1 || writes.len() != 1 {
            return invalid(format!(
                "version 1 runs one chain: exactly one read and one write node (found {} read, {} write)",
                reads.len(),
                writes.len()
            ));
        }
        let mut next: BTreeMap<&str, &str> = BTreeMap::new();
        let mut has_input: BTreeSet<&str> = BTreeSet::new();
        for (from, to) in &self.edges {
            for id in [from, to] {
                if !self.nodes.contains_key(id) {
                    return invalid(format!("edge [{from:?}, {to:?}]: no node {id:?}"));
                }
            }
            if from == to {
                return invalid(format!("edge [{from:?}, {to:?}] connects a node to itself"));
            }
            if next.insert(from, to).is_some() {
                return invalid(format!(
                    "node {from:?} has more than one output (branching is not supported in version 1)"
                ));
            }
            if !has_input.insert(to) {
                return invalid(format!("node {to:?} has more than one input (merging is not supported in version 1)"));
            }
        }
        let (read, write) = (reads[0], writes[0]);
        if let Node::Read { path, inputs, source, .. } = &self.nodes[read] {
            match (path, inputs) {
                (Some(_), None) => {}
                (None, Some(list)) if !list.is_empty() => {
                    if source.is_some() {
                        return invalid(
                            "read: `source` goes with `path`; give each merge part its own `source`".into(),
                        );
                    }
                    if list.iter().any(|i| matches!(i, Input::Merge { merge } if merge.is_empty())) {
                        return invalid("read: a merge needs at least one recording".into());
                    }
                }
                (None, Some(_)) => return invalid("read: inputs is empty".into()),
                _ => return invalid("read: give exactly one of `path` and `inputs`".into()),
            }
        }
        if has_input.contains(read) {
            return invalid(format!("the read node {read:?} cannot have an input"));
        }
        if next.contains_key(write) {
            return invalid(format!("the write node {write:?} cannot have an output"));
        }
        let mut order = vec![read];
        while let Some(&to) = next.get(order.last().expect("starts with read")) {
            order.push(to);
            if order.len() > self.nodes.len() {
                return invalid("the edges form a cycle".into());
            }
        }
        if order.last() != Some(&write) {
            return invalid(format!("no path of edges leads from {read:?} to {write:?}"));
        }
        if order.len() != self.nodes.len() {
            let unused: Vec<&str> = self.nodes.keys().map(String::as_str).filter(|id| !order.contains(id)).collect();
            return invalid(format!("nodes not on the chain from {read:?} to {write:?}: {unused:?}"));
        }
        let node =
            |id: &'_ str| (self.nodes.get_key_value(id).map(|(k, _)| k.as_str()).expect("checked"), &self.nodes[id]);
        Ok(Chain {
            read: node(read),
            stages: order[1..order.len() - 1].iter().map(|id| node(id)).collect(),
            write: node(write),
        })
    }
}

impl PipelineSpec {
    /// How many `write` nodes the spec has (more than one: a branched spec).
    pub fn writes(&self) -> usize {
        self.nodes.values().filter(|n| matches!(n, Node::Write { .. })).count()
    }

    /// The spec as one single-chain spec per `write` (its path from the `read`), named
    /// `<name> · <write id>`; a spec with one write is itself. Every node has one input; every
    /// node lies on a path from the read to a write.
    pub fn branches(&self) -> Result<Vec<PipelineSpec>, PipelineError> {
        if self.writes() <= 1 {
            return Ok(vec![self.clone()]);
        }
        let invalid = |msg: String| Err(PipelineError::Invalid(msg));
        let mut input: BTreeMap<&str, &str> = BTreeMap::new();
        for (from, to) in &self.edges {
            for id in [from, to] {
                if !self.nodes.contains_key(id) {
                    return invalid(format!("edge [{from:?}, {to:?}]: no node {id:?}"));
                }
            }
            if input.insert(to, from).is_some() {
                return invalid(format!("node {to:?} has more than one input (merging is not supported in version 1)"));
            }
        }
        let mut used: BTreeSet<&str> = BTreeSet::new();
        let mut out = Vec::new();
        for (id, node) in &self.nodes {
            if !matches!(node, Node::Write { .. }) {
                continue;
            }
            // The write's path back to the read
            let mut path = vec![id.as_str()];
            while let Some(&from) = input.get(path.last().expect("non-empty")) {
                path.push(from);
                if path.len() > self.nodes.len() {
                    return invalid("the edges form a cycle".into());
                }
            }
            path.reverse();
            if !matches!(self.nodes[path[0]], Node::Read { .. }) {
                return invalid(format!("write {id:?} is not reached from the read"));
            }
            used.extend(path.iter().copied());
            let nodes = path.iter().map(|n| (n.to_string(), self.nodes[*n].clone())).collect();
            let edges = path.windows(2).map(|w| (w[0].to_string(), w[1].to_string())).collect();
            let name = Some(format!("{} · {id}", self.name.clone().unwrap_or_else(|| "pipeline".into())));
            out.push(PipelineSpec {
                dspk_pipeline: self.dspk_pipeline,
                name,
                nodes,
                edges,
                execution: self.execution.clone(),
            });
        }
        if let Some(unused) = self.nodes.keys().find(|k| !used.contains(k.as_str())) {
            return invalid(format!("node {unused:?} leads to no write"));
        }
        // Each branch on its own is a valid chain
        for b in &out {
            b.chain()?;
        }
        Ok(out)
    }
}

/// One concrete input after glob expansion: the recordings it reads (one, or a merge) and its stem.
#[derive(Debug, Clone)]
struct Concrete {
    parts: Vec<MergePart>,
    merged: bool,
}

impl PipelineSpec {
    /// One spec per input, globs expanded against `base_dir` (sorted), `{stem}` / `{index}` in the
    /// write path filled in. Each is a valid single-input spec: what the executor runs and writes
    /// next to that output as provenance.
    pub fn expand_inputs(&self, base_dir: &Path) -> Result<Vec<PipelineSpec>, PipelineError> {
        let chain = self.chain()?;
        let (read_id, write_id) = (chain.read.0.to_string(), chain.write.0.to_string());
        let Node::Read { path, inputs, source, .. } = chain.read.1 else { unreachable!("chain starts with read") };
        let Node::Write { path: out_path, .. } = chain.write.1 else { unreachable!("chain ends with write") };
        let items: Vec<Input> = match (path, inputs) {
            (Some(p), None) => vec![Input::Path(p.clone())],
            (None, Some(list)) => list.clone(),
            _ => unreachable!("checked by chain"),
        };
        let mut concrete = Vec::new();
        for item in items {
            match item {
                Input::Path(p) => {
                    for path in expand_glob(base_dir, &p)? {
                        concrete.push(Concrete {
                            parts: vec![MergePart { path, source: source.clone(), channels: None }],
                            merged: false,
                        });
                    }
                }
                Input::Merge { merge } => concrete.push(Concrete { parts: merge, merged: true }),
            }
        }
        let template = out_path.to_string_lossy().to_string();
        if concrete.len() > 1 && !template.contains("{stem}") && !template.contains("{index}") {
            return Err(PipelineError::Invalid(format!(
                "{} inputs would all write {template:?}: put {{stem}} or {{index}} in the write path",
                concrete.len()
            )));
        }
        Ok(concrete
            .into_iter()
            .enumerate()
            .map(|(index, input)| {
                let stem = input
                    .parts
                    .iter()
                    .map(|p| p.path.file_stem().unwrap_or_default().to_string_lossy().to_string())
                    .collect::<Vec<_>>()
                    .join("+");
                let mut one = self.clone();
                // What is written beside the output says every version, version 1 too
                one.nodes.values_mut().for_each(Node::pin_first);
                if let Some(Node::Read { path, inputs, source, .. }) = one.nodes.get_mut(&read_id) {
                    if input.merged {
                        (*path, *inputs, *source) = (None, Some(vec![Input::Merge { merge: input.parts }]), None);
                    } else {
                        let part = input.parts.into_iter().next().expect("one part");
                        (*path, *inputs, *source) = (Some(part.path), None, part.source);
                    }
                }
                if let Some(Node::Write { path, .. }) = one.nodes.get_mut(&write_id) {
                    *path = PathBuf::from(template.replace("{stem}", &stem).replace("{index}", &index.to_string()));
                }
                one
            })
            .collect())
    }
}

impl PipelineSpec {
    /// Replaces what the read node reads (e.g. paths given on a command line): one plain path
    /// becomes `path`, anything else `inputs`. The read node's `source` is kept with a single path.
    pub fn set_inputs(&mut self, new: Vec<Input>) -> Result<(), PipelineError> {
        let id = self.chain()?.read.0.to_string();
        let Some(Node::Read { path, inputs, source, .. }) = self.nodes.get_mut(&id) else { unreachable!("read node") };
        match new.as_slice() {
            [] => return Err(PipelineError::Invalid("read: no inputs given".into())),
            [Input::Path(p)] => (*path, *inputs) = (Some(p.clone()), None),
            _ => (*path, *inputs, *source) = (None, Some(new), None),
        }
        Ok(())
    }

    /// Replaces the write node's path (`{stem}` / `{index}` still apply).
    pub fn set_output(&mut self, new: PathBuf) -> Result<(), PipelineError> {
        let id = self.chain()?.write.0.to_string();
        let Some(Node::Write { path, .. }) = self.nodes.get_mut(&id) else { unreachable!("write node") };
        *path = new;
        Ok(())
    }
}

/// `pattern` itself when it has no wildcard, else its matches (sorted) relative to `base_dir`.
fn expand_glob(base_dir: &Path, pattern: &Path) -> Result<Vec<PathBuf>, PipelineError> {
    let text = pattern.to_string_lossy();
    if !text.contains(['*', '?', '[']) {
        return Ok(vec![pattern.to_path_buf()]);
    }
    let full = base_dir.join(pattern);
    let mut found: Vec<PathBuf> = glob::glob(&full.to_string_lossy())
        .map_err(|e| PipelineError::Invalid(format!("read: bad pattern {text:?}: {e}")))?
        .filter_map(Result::ok)
        .collect();
    found.sort();
    if found.is_empty() {
        return Err(PipelineError::Invalid(format!("read: no file matches {text:?} (in {})", base_dir.display())));
    }
    Ok(found)
}

impl Node {
    /// A `remap`'s map: its `pairs`, or its file read (relative to `base_dir`; `None`: a file is
    /// not read and `Ok(None)` returned). `None` for other nodes.
    pub fn channel_map(&self, base_dir: Option<&Path>) -> Result<Option<ChannelMap>, PipelineError> {
        let Node::Remap { base, pairs, path } = self else { return Ok(None) };
        match (path, pairs.is_empty()) {
            (Some(_), false) => Err(PipelineError::Invalid("remap: give pairs or path, not both".into())),
            (None, true) => Err(PipelineError::Invalid("remap: give pairs or path".into())),
            (None, false) => Ok(Some(ChannelMap { base: *base, pairs: pairs.clone() })),
            (Some(p), true) => match base_dir {
                Some(dir) => dspk::io::read_channel_map(&dir.join(p))
                    .map(Some)
                    .map_err(|e| PipelineError::Invalid(format!("remap: {e}"))),
                None => Ok(None),
            },
        }
    }

    /// How a `whiten` node is fitted (`None` for other nodes).
    pub fn whiten_fit(&self) -> Option<crate::WhitenFit> {
        match self {
            Node::Whiten { epsilon, fit_s, chunks } => {
                Some(crate::WhitenFit { epsilon: *epsilon, fit_s: *fit_s, chunks: *chunks })
            }
            _ => None,
        }
    }

    /// The dspk-ops stage of a processing node (`None` for `read`, `write`, `remap` and
    /// `resample`, which the executor runs itself, and `whiten`, fitted before a run:
    /// [`Node::whiten_fit`]).
    pub fn stage(&self) -> Result<Option<Stage>, PipelineError> {
        let filter = |design: FilterDesign, mode: Mode, start: Start| {
            Ok(Some(Stage::Filter(FilterSpec { design, mode: mode.into(), start: start.into() })))
        };
        // The version the step was made with is one this dspk has the code of; an op with more than one
        // chooses it here
        self.check_version().map_err(PipelineError::Invalid)?;
        match self {
            Node::Read { .. } | Node::Write { .. } | Node::Script { .. } => Ok(None),
            #[cfg(any(test, feature = "test-ops"))]
            Node::TestGain { gain, .. } => {
                let alpha = if self.version() == 1 { *gain } else { gain * gain };
                Ok(Some(Stage::Scale { alpha, beta: 0.0 }))
            }
            Node::Crossings { level, release, direction, min_duration_ms, refractory_ms } => {
                if !level.is_finite() || release.is_some_and(|r| !r.is_finite()) {
                    return Err(PipelineError::Invalid("crossings: level and release must be finite".into()));
                }
                if let Some(r) = release {
                    let (bad, rule) = match direction {
                        Direction::Rising => (r > level, "at most the level (rising: it ends below the level)"),
                        Direction::Falling => (r < level, "at least the level (falling: it ends above the level)"),
                        Direction::Both => (r.abs() > level.abs(), "in magnitude at most the level's"),
                    };
                    if bad {
                        return Err(PipelineError::Invalid(format!(
                            "crossings: the release ({r}) must be {rule}, which is {level}; change the release first"
                        )));
                    }
                }
                if !(*min_duration_ms >= 0.0 && *refractory_ms >= 0.0) {
                    return Err(PipelineError::Invalid(
                        "crossings: min_duration_ms and refractory_ms must be at least 0".into(),
                    ));
                }
                Ok(None)
            }
            Node::Remap { .. } => {
                if let Some(map) = self.channel_map(None)? {
                    map.order().map_err(|e| PipelineError::Invalid(e.to_string()))?;
                }
                Ok(None)
            }
            Node::Resample { up, down, .. } => {
                if *up == 0 || *down == 0 {
                    return Err(PipelineError::Invalid(format!(
                        "resample: up and down must be at least 1, got {up} / {down}"
                    )));
                }
                Ok(None)
            }
            Node::Scale { alpha, beta } => Ok(Some(Stage::Scale { alpha: *alpha, beta: *beta })),
            Node::SubtractBaseline { baseline } => Ok(Some(Stage::SubtractBaseline { baseline: *baseline })),
            Node::Clamp { min, max } => {
                if min > max {
                    return Err(PipelineError::Invalid(format!("clamp: min {min} is above max {max}")));
                }
                Ok(Some(Stage::Clamp { min: *min, max: *max }))
            }
            Node::Iir { band, cutoff, order, design, ripple_db, mode, start } => {
                let band = match (band, cutoff.as_slice()) {
                    (Band::Lowpass, [f]) => FilterBand::Lowpass(*f),
                    (Band::Highpass, [f]) => FilterBand::Highpass(*f),
                    (Band::Bandpass, [lo, hi]) => FilterBand::Bandpass(*lo, *hi),
                    (Band::Bandstop, [lo, hi]) => FilterBand::Bandstop(*lo, *hi),
                    (b, c) => {
                        return Err(PipelineError::Invalid(format!(
                            "iir {b:?}: wrong number of cutoff frequencies ({})",
                            c.len()
                        )));
                    }
                };
                let order = *order;
                let design = match (design, ripple_db) {
                    (Design::Butterworth, None) => FilterDesign::Butterworth { order, band },
                    (Design::Bessel, None) => FilterDesign::Bessel { order, band },
                    (Design::Chebyshev1, Some(ripple_db)) => {
                        FilterDesign::Chebyshev1 { order, ripple_db: *ripple_db, band }
                    }
                    (Design::Chebyshev1, None) => {
                        return Err(PipelineError::Invalid("iir chebyshev1 needs ripple_db".into()));
                    }
                    (d, Some(_)) => {
                        return Err(PipelineError::Invalid(format!(
                            "iir: ripple_db applies to chebyshev1 only, not {d:?}"
                        )));
                    }
                };
                filter(design, *mode, *start)
            }
            Node::Notch { freq, q, mode, start } => {
                filter(FilterDesign::Notch { freq_hz: *freq, q: *q }, *mode, *start)
            }
            Node::Sos { sections, mode, start } => {
                let sos = Sos::new(
                    sections.iter().map(|r| Section { b: [r[0], r[1], r[2]], a: [r[3], r[4], r[5]] }).collect(),
                );
                sos.validate().map_err(|e| PipelineError::Invalid(format!("sos: {e}")))?;
                filter(FilterDesign::Sos(sos), *mode, *start)
            }
            Node::Fir { taps, centered, edge } => {
                if taps.is_empty() {
                    return Err(PipelineError::Invalid("fir: taps is empty".into()));
                }
                if *centered && taps.len() % 2 == 0 {
                    return Err(PipelineError::Invalid(format!(
                        "fir: centered needs an odd number of taps, got {}",
                        taps.len()
                    )));
                }
                Ok(Some(Stage::Fir { taps: taps.clone(), centered: *centered, edge: (*edge).into() }))
            }
            Node::Car {} => Ok(Some(Stage::CommonAverageReference)),
            Node::Rectify {} => Ok(Some(Stage::Elementwise(Elementwise::Abs))),
            Node::Square {} => Ok(Some(Stage::Elementwise(Elementwise::Square))),
            Node::Sqrt {} => Ok(Some(Stage::Elementwise(Elementwise::Sqrt))),
            Node::Log10 {} => Ok(Some(Stage::Elementwise(Elementwise::Log10))),
            // Fitted on the data before a run (`crate::fit_whitening`)
            Node::Whiten { epsilon, fit_s, chunks } => {
                if !(epsilon.is_finite() && *epsilon > 0.0) || !(fit_s.is_finite() && *fit_s > 0.0) || *chunks == 0 {
                    return Err(PipelineError::Invalid(format!(
                        "whiten: epsilon and fit_s positive, chunks at least 1; got {epsilon}, {fit_s}, {chunks}"
                    )));
                }
                Ok(None)
            }
            Node::Laplacian { grid: [rows, cols] } => {
                if *rows == 0 || *cols == 0 || rows * cols < 2 {
                    return Err(PipelineError::Invalid(format!(
                        "laplacian: a grid of at least two electrodes, got {rows} × {cols}"
                    )));
                }
                Ok(Some(Stage::SurfaceLaplacian(SurfaceLaplacian::from_grid_2d(*rows, *cols))))
            }
            Node::Cmr {} => Ok(Some(Stage::CommonMedianReference)),
            Node::GaussianSmooth { sigma_samples, edge } => {
                Ok(Some(Stage::GaussianSmooth { sigma_samples: *sigma_samples, edge: (*edge).into() }))
            }
            Node::Median { width, edge } => Ok(Some(Stage::Median { width: *width, edge: (*edge).into() })),
            Node::TeagerKaiser { edge } => Ok(Some(Stage::TeagerKaiser { edge: (*edge).into() })),
        }
    }
}
