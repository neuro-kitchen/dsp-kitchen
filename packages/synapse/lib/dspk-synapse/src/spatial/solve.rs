//! Small dense linear systems of the localizers' least-squares steps.

/// Pivot magnitude below which the system counts as singular.
const MIN_PIVOT: f64 = 1e-12;

/// `x` of `a · x = b` by Gauss–Jordan elimination with partial pivoting; `None` when singular.
pub(super) fn solve<const N: usize>(mut a: [[f64; N]; N], mut b: [f64; N]) -> Option<[f64; N]> {
    for col in 0..N {
        let mut pivot = col;
        let mut max_val = a[col][col].abs();
        for row in (col + 1)..N {
            let v = a[row][col].abs();
            if v > max_val {
                max_val = v;
                pivot = row;
            }
        }
        if max_val < MIN_PIVOT {
            return None;
        }
        if pivot != col {
            a.swap(col, pivot);
            b.swap(col, pivot);
        }
        let diag = a[col][col];
        for c in col..N {
            a[col][c] /= diag;
        }
        b[col] /= diag;

        for row in 0..N {
            if row != col {
                let factor = a[row][col];
                for c in col..N {
                    a[row][c] -= factor * a[col][c];
                }
                b[row] -= factor * b[col];
            }
        }
    }
    Some(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solves_with_pivoting_and_refuses_singular_systems() {
        // The first pivot is 0: rows must be swapped
        let x = solve([[0.0, 2.0, 1.0], [1.0, 1.0, 0.0], [3.0, 0.0, 1.0]], [7.0, 3.0, 6.0]).unwrap();
        for (got, want) in x.iter().zip([1.0, 2.0, 3.0]) {
            assert!((got - want).abs() < 1e-12, "{x:?}");
        }
        assert_eq!(solve([[1.0, 2.0], [2.0, 4.0]], [1.0, 2.0]), None);
    }
}
