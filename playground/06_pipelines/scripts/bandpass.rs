// kitchen: name = Band-pass (Rust)
// kitchen: family = Filter
// kitchen: description = Zero-phase Butterworth band-pass, written in Rust (std only)
// kitchen: halo = 3000
// kitchen: input x: signal
// kitchen: param low = 300.0 (1..20000) Hz
// kitchen: param high = 6000.0 (1..20000) Hz
// kitchen: param order = 5 (1..10)
// kitchen: param sample_rate = 30000.0 (1..1000000) Hz
// kitchen: output signal: signal
//
// The same filter as scipy_bandpass.py, without scipy: a Butterworth design (analog prototype,
// band-pass transform, bilinear transform) into second-order sections, then run forward and
// backward with odd padding and steady-state initial conditions, as scipy's `sosfiltfilt` does.
// dspk fills `sample_rate` with the recording's and hands every window with 3000 samples of
// context on each side. The app compiles the file once and runs it window by window.

/// A complex number (std has none).
#[derive(Clone, Copy, Debug)]
struct C(f64, f64);

impl C {
    fn add(self, o: C) -> C {
        C(self.0 + o.0, self.1 + o.1)
    }
    fn sub(self, o: C) -> C {
        C(self.0 - o.0, self.1 - o.1)
    }
    fn mul(self, o: C) -> C {
        C(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0)
    }
    fn div(self, o: C) -> C {
        let d = o.0 * o.0 + o.1 * o.1;
        C((self.0 * o.0 + self.1 * o.1) / d, (self.1 * o.0 - self.0 * o.1) / d)
    }
    fn scale(self, k: f64) -> C {
        C(self.0 * k, self.1 * k)
    }
    fn abs(self) -> f64 {
        self.0.hypot(self.1)
    }
    fn sqrt(self) -> C {
        let r = self.abs();
        let re = ((r + self.0) / 2.0).max(0.0).sqrt();
        let im = ((r - self.0) / 2.0).max(0.0).sqrt();
        C(re, if self.1 < 0.0 { -im } else { im })
    }
}

/// One second-order section: `[b0, b1, b2, a1, a2]` (a0 = 1).
type Section = [f64; 5];

/// A Butterworth band-pass of `order` between `low` and `high` Hz at `fs`, as sections.
fn butter_bandpass(order: usize, low: f64, high: f64, fs: f64) -> Vec<Section> {
    let fs2 = 2.0 * fs;
    let (wl, wh) = (fs2 * (std::f64::consts::PI * low / fs).tan(), fs2 * (std::f64::consts::PI * high / fs).tan());
    let (bw, w0) = (wh - wl, (wl * wh).sqrt());
    let mut poles = Vec::with_capacity(2 * order);
    for k in 0..order {
        // The analog prototype's pole, then its two band-pass poles, then the bilinear transform
        let m = -(order as f64) + 1.0 + 2.0 * k as f64;
        let theta = std::f64::consts::PI * m / (2.0 * order as f64);
        let p = C(-theta.cos(), -theta.sin()).scale(bw / 2.0);
        let root = p.mul(p).sub(C(w0 * w0, 0.0)).sqrt();
        for s in [p.add(root), p.sub(root)] {
            poles.push(C(fs2, 0.0).add(s).div(C(fs2, 0.0).sub(s)));
        }
    }
    // Sections, each with zeros at +1 and -1 (b = [1, 0, -1]): a conjugate pair of poles each, and
    // the real poles (a wide band turns the prototype's real pole into two) two by two
    let complex = poles.iter().filter(|p| p.1 > 1e-12);
    let mut sections: Vec<Section> =
        complex.map(|p| [1.0, 0.0, -1.0, -2.0 * p.0, p.0 * p.0 + p.1 * p.1]).collect();
    let real: Vec<f64> = poles.iter().filter(|p| p.1.abs() <= 1e-12).map(|p| p.0).collect();
    for pair in real.chunks(2) {
        if let [r1, r2] = pair {
            sections.push([1.0, 0.0, -1.0, -(r1 + r2), r1 * r2]);
        }
    }
    // A Butterworth band-pass passes its centre (w0, mapped back) with gain 1
    let centre = 2.0 * (w0 / fs2).atan();
    let z = C(centre.cos(), centre.sin());
    let z2 = z.mul(z);
    let mut gain = 1.0;
    for s in &sections {
        let num = z2.scale(s[0]).add(z.scale(s[1])).add(C(s[2], 0.0));
        let den = z2.add(z.scale(s[3])).add(C(s[4], 0.0));
        gain *= num.div(den).abs();
    }
    for c in &mut sections[0][..3] {
        *c /= gain;
    }
    sections
}

/// Runs `x` through the sections (direct form II transposed), from the states `zi`.
fn sosfilt(sections: &[Section], x: &mut [f64], mut zi: Vec<[f64; 2]>) {
    for (s, z) in sections.iter().zip(zi.iter_mut()) {
        for v in x.iter_mut() {
            let y = s[0] * *v + z[0];
            z[0] = s[1] * *v - s[3] * y + z[1];
            z[1] = s[2] * *v - s[4] * y;
            *v = y;
        }
    }
}

/// Each section's state for a step of height 1 at its input (scipy's `sosfilt_zi`).
fn steady_states(sections: &[Section]) -> Vec<[f64; 2]> {
    let mut scale = 1.0;
    sections
        .iter()
        .map(|s| {
            let [b0, b1, b2, a1, a2] = *s;
            // (I - companion(a)ᵀ) zi = b[1:] - a[1:] b0
            let (r0, r1) = (b1 - a1 * b0, b2 - a2 * b0);
            let det = (1.0 + a1) + a2;
            let zi = [(r0 + r1) / det, (r1 * (1.0 + a1) - a2 * r0) / det];
            let out = [zi[0] * scale, zi[1] * scale];
            scale *= (b0 + b1 + b2) / (1.0 + a1 + a2);
            out
        })
        .collect()
}

/// Samples after which the impulse response holds at most 1e-3 of its magnitude (dspk's padding).
fn settling(sections: &[Section], fs: f64, low: f64) -> usize {
    let len = ((20.0 * fs / low).ceil() as usize).clamp(64, 10_000_000);
    let mut h = vec![0.0; len];
    h[0] = 1.0;
    sosfilt(sections, &mut h, vec![[0.0; 2]; sections.len()]);
    let total: f64 = h.iter().map(|v| v.abs()).sum();
    let mut tail = total;
    for (t, v) in h.iter().enumerate() {
        if tail <= 1e-3 * total {
            return t;
        }
        tail -= v.abs();
    }
    len
}

/// Zero-phase filtering of one channel with odd padding of `pad` samples.
fn filtfilt(sections: &[Section], zi: &[[f64; 2]], row: &[f32], pad: usize) -> Vec<f32> {
    let n = row.len();
    let pad = pad.min(n.saturating_sub(1));
    let (first, last) = (row[0] as f64, row[n - 1] as f64);
    let mut x: Vec<f64> = Vec::with_capacity(n + 2 * pad);
    x.extend((1..=pad).rev().map(|i| 2.0 * first - row[i] as f64));
    x.extend(row.iter().map(|&v| v as f64));
    x.extend((1..=pad).map(|i| 2.0 * last - row[n - 1 - i] as f64));
    let start = x[0];
    sosfilt(sections, &mut x, zi.iter().map(|z| [z[0] * start, z[1] * start]).collect());
    x.reverse();
    let start = x[0];
    sosfilt(sections, &mut x, zi.iter().map(|z| [z[0] * start, z[1] * start]).collect());
    x.reverse();
    x[pad..pad + n].iter().map(|&v| v as f32).collect()
}

pub fn run(inputs: &Inputs, params: &Params) -> Result<Array, String> {
    let x = inputs.get("x")?;
    let [channels, samples] = x.shape[..] else { return Err(format!("a signal is [channels, samples], not {:?}", x.shape)) };
    let (low, high, fs) = (params.number("low")?, params.number("high")?, params.number("sample_rate")?);
    let order = params.number("order")?.round().max(1.0) as usize;
    if !(0.0 < low && low < high && high < fs / 2.0) {
        return Err(format!("the band {low}–{high} Hz must lie between 0 and {} Hz", fs / 2.0));
    }
    let sections = butter_bandpass(order, low, high, fs);
    if sections.len() != order {
        return Err(format!("the design gave {} sections for order {order}", sections.len()));
    }
    let zi = steady_states(&sections);
    let pad = settling(&sections, fs, low);
    // The channels are independent: spread them over the cores (std's scoped threads)
    let mut out = vec![0.0f32; channels * samples];
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(channels.max(1));
    let per = channels.div_ceil(threads).max(1) * samples.max(1);
    std::thread::scope(|scope| {
        for (rows_in, rows_out) in x.data.chunks(per).zip(out.chunks_mut(per)) {
            let (sections, zi) = (&sections, &zi);
            scope.spawn(move || {
                for (row, dst) in rows_in.chunks(samples).zip(rows_out.chunks_mut(samples)) {
                    dst.copy_from_slice(&filtfilt(sections, zi, row, pad));
                }
            });
        }
    });
    x.like(out)
}
