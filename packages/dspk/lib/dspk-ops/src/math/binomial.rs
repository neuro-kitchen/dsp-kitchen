//! The binomial upper tail as SciPy computes it, and SpikeInterface's interpolation of it at a
//! non-integer number of trials (`curation/auto_merge.py` `binom_sf`, MIT; see `NOTICE.md`): the
//! regularised incomplete beta, `ln Γ`, and SciPy's quadratic interpolating spline.

/// Upstream `binom_sf`: `binom.sf(x, ·, p)` at the integers `⌊n − 2⌋ .. ⌈n + 3⌉` (non-negative),
/// interpolated at `n` by SciPy's quadratic interpolating spline.
pub fn binom_sf_interp(x: i64, n: f64, p: f64) -> f64 {
    let xs: Vec<f64> =
        ((n - 2.0).floor() as i64..(n + 3.0).ceil() as i64).filter(|&v| v >= 0).map(|v| v as f64).collect();
    let ys: Vec<f64> = xs.iter().map(|&ni| binom_sf(x, ni, p)).collect();
    quadratic_spline(&xs, &ys, n)
}

/// `scipy.stats.binom.sf(x, n, p)` = `P(X > x)` for integer `n`.
pub fn binom_sf(x: i64, n: f64, p: f64) -> f64 {
    if x < 0 {
        return 1.0;
    }
    if x as f64 >= n {
        return 0.0;
    }
    // P(X > x) = I_p(x + 1, n − x)
    betainc(x as f64 + 1.0, n - x as f64, p)
}

/// Regularised incomplete beta `I_x(a, b)` (continued fraction, Numerical Recipes `betai`).
fn betainc(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let ln_front = ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (1.0 - x).ln();
    if x < (a + 1.0) / (a + b + 2.0) {
        (ln_front.exp() * betacf(a, b, x) / a).clamp(0.0, 1.0)
    } else {
        (1.0 - ln_front.exp() * betacf(b, a, 1.0 - x) / b).clamp(0.0, 1.0)
    }
}

fn betacf(a: f64, b: f64, x: f64) -> f64 {
    const TINY: f64 = 1e-300;
    let (qab, qap, qam) = (a + b, a + 1.0, a - 1.0);
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < TINY {
        d = TINY;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..200_000 {
        let m = m as f64;
        let m2 = 2.0 * m;
        let aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        h *= d * c;
        let aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < 1e-15 {
            break;
        }
    }
    h
}

/// `ln Γ(x)` (Lanczos, g = 7, n = 9), `x > 0`.
pub fn ln_gamma(x: f64) -> f64 {
    const G: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        return (std::f64::consts::PI / (std::f64::consts::PI * x).sin()).ln() - ln_gamma(1.0 - x);
    }
    let x = x - 1.0;
    let mut a = G[0];
    let t = x + 7.5;
    for (i, g) in G.iter().enumerate().skip(1) {
        a += g / (x + i as f64);
    }
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
}

/// SciPy `interp1d(xs, ys, kind="quadratic")(at)`: the degree-2 interpolating B-spline with
/// `make_interp_spline`'s knots for k = 2 (end knots tripled, the midpoints between the inner points
/// in between).
pub fn quadratic_spline(xs: &[f64], ys: &[f64], at: f64) -> f64 {
    let n = xs.len();
    if n < 3 {
        // Too few points for a quadratic (n tiny): linear
        if n == 1 {
            return ys[0];
        }
        let f = (at - xs[0]) / (xs[1] - xs[0]);
        return ys[0] + f * (ys[1] - ys[0]);
    }
    let mids: Vec<f64> = xs.windows(2).map(|w| 0.5 * (w[0] + w[1])).collect();
    let mut knots = vec![xs[0]; 3];
    knots.extend_from_slice(&mids[1..mids.len() - 1]);
    knots.extend([xs[n - 1]; 3]);
    // Collocation matrix: B_j(x_i)
    let mut a = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            a[i * n + j] = bspline_basis(&knots, j, 2, xs[i], i == n - 1);
        }
    }
    let coef = solve(&mut a, ys.to_vec(), n);
    (0..n).map(|j| coef[j] * bspline_basis(&knots, j, 2, at, at >= xs[n - 1])).sum()
}

/// Cox–de Boor basis `B_{j,k}(x)`; `last`: the right end belongs to the last interval.
fn bspline_basis(t: &[f64], j: usize, k: usize, x: f64, last: bool) -> f64 {
    if k == 0 {
        let inside =
            (t[j] <= x && x < t[j + 1]) || (last && x == t[j + 1] && t[j] < t[j + 1] && t[j + 1] == t[t.len() - 1]);
        return if inside { 1.0 } else { 0.0 };
    }
    let mut v = 0.0;
    let d1 = t[j + k] - t[j];
    if d1 > 0.0 {
        v += (x - t[j]) / d1 * bspline_basis(t, j, k - 1, x, last);
    }
    let d2 = t[j + k + 1] - t[j + 1];
    if d2 > 0.0 {
        v += (t[j + k + 1] - x) / d2 * bspline_basis(t, j + 1, k - 1, x, last);
    }
    v
}

/// Gaussian elimination with partial pivoting (small systems).
fn solve(a: &mut [f64], mut b: Vec<f64>, n: usize) -> Vec<f64> {
    for col in 0..n {
        let piv = (col..n).max_by(|&r, &s| a[r * n + col].abs().total_cmp(&a[s * n + col].abs())).unwrap_or(col);
        if piv != col {
            for c in 0..n {
                a.swap(col * n + c, piv * n + c);
            }
            b.swap(col, piv);
        }
        let d = a[col * n + col];
        for r in col + 1..n {
            let f = a[r * n + col] / d;
            if f != 0.0 {
                for c in col..n {
                    a[r * n + c] -= f * a[col * n + c];
                }
                b[r] -= f * b[col];
            }
        }
    }
    for r in (0..n).rev() {
        let mut v = b[r];
        for c in r + 1..n {
            v -= a[r * n + c] * b[c];
        }
        b[r] = v / a[r * n + r];
    }
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference values from SciPy 1.16 (`binom.sf`, and upstream's `binom_sf` interpolation).
    #[test]
    fn binomial_tail_matches_scipy() {
        assert!((binom_sf(3, 10.0, 0.2) - 0.120_873_881_6).abs() < 1e-9, "{}", binom_sf(3, 10.0, 0.2));
        assert!((binom_sf(0, 5.0, 0.5) - 0.968_75).abs() < 1e-12);
        assert_eq!(binom_sf(-1, 5.0, 0.5), 1.0);
        // A large n, small p: Poisson-like; sf(9; 1e6, 1e-5) ≈ P(Poisson(10) > 9) = 0.54207
        assert!((binom_sf(9, 1e6, 1e-5) - 0.542_070_911_061_030_4).abs() < 1e-9, "{}", binom_sf(9, 1e6, 1e-5));
        // Upstream's interpolated `binom_sf` at non-integer n (SciPy `interp1d(kind="quadratic")`)
        for (x, n, p, want) in [
            (5, 1234.6, 0.004, 0.373_210_018_512_101_2),
            (40, 98765.3, 3e-4, 0.027_436_597_478_162_36),
            (0, 2.5, 0.3, 0.590_050_312_5),
        ] {
            let got = binom_sf_interp(x, n, p);
            assert!((got - want).abs() < 1e-9 * want.max(1e-3), "binom_sf({x}, {n}, {p}) = {got}, scipy {want}");
        }
        // The quadratic spline reproduces a quadratic exactly
        let xs = [1.0, 2.0, 3.0, 4.0, 5.0];
        let ys: Vec<f64> = xs.iter().map(|x| x * x - 3.0 * x).collect();
        assert!((quadratic_spline(&xs, &ys, 2.5) - (6.25 - 7.5)).abs() < 1e-12);
        assert!((quadratic_spline(&xs, &ys, 5.0) - 10.0).abs() < 1e-12);
    }
}
