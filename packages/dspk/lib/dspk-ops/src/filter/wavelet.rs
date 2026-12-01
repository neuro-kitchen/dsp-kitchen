//! The discrete wavelet transform (Haar): a multi-level decomposition of a signal into
//! approximation and detail coefficients, energy-preserving (orthonormal). Feature extraction of
//! spike waveforms (Wave_Clus) uses it, as can any transient detector.

/// Computes a multi-level 1D Haar Discrete Wavelet Transform (DWT) of `signal`.
pub fn haar_dwt(signal: &[f32], levels: usize) -> Vec<f32> {
    if signal.is_empty() {
        return Vec::new();
    }
    let mut coeffs = signal.to_vec();
    let mut len = coeffs.len();
    let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;

    for _ in 0..levels.max(1) {
        let half = len / 2;
        if half == 0 {
            break;
        }
        let mut temp = vec![0.0f32; half * 2];
        for i in 0..half {
            let a = coeffs[2 * i];
            let b = coeffs[2 * i + 1];
            temp[i] = (a + b) * inv_sqrt2;
            temp[half + i] = (a - b) * inv_sqrt2;
        }
        coeffs[..half * 2].copy_from_slice(&temp);
        len = half;
    }
    coeffs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_haar_dwt_preserves_energy() {
        let sig = vec![1.0f32, -2.0, 4.0, -1.0, 3.0, 0.5, -1.5, 2.0];
        let e_in: f32 = sig.iter().map(|v| v * v).sum();
        let coeffs = haar_dwt(&sig, 3);
        let e_out: f32 = coeffs.iter().map(|v| v * v).sum();
        assert!((e_in - e_out).abs() < 1e-4);
    }
}
