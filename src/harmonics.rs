//! Frequency-domain harmonic physics: sub-octave odd-partial proof,
//! body-resonance-coupled `H1` outlier rejection, and wire-stiffness
//! inharmonicity (`B`) de-stretching. Zero heap allocation on hot paths.

/// Minimum plausible guitar-string inharmonicity coefficient `B`.
pub const B_MIN: f64 = 0.0;
/// Maximum plausible guitar-string inharmonicity coefficient `B`.
pub const B_MAX: f64 = 0.0006;
/// Exponential moving average smoothing factor for wire stiffness `B`.
const B_EMA_ALPHA: f64 = 0.35;

/// Returns the maximum PSD power within `±2` bins of `f0`.
pub fn psd_peak_near(psd: &[f64], df: f64, f0: f64) -> f64 {
    if !f0.is_finite() || f0 <= 0.0 || !df.is_finite() || df <= 0.0 || psd.is_empty() {
        return 0.0;
    }
    let est = f0 / df;
    if !est.is_finite() || est < 0.0 || est >= psd.len() as f64 {
        return 0.0;
    }
    let k_est = est.round() as usize;
    let lo = k_est.saturating_sub(2);
    let hi = (k_est + 2).min(psd.len() - 1);
    let mut max_p = 0.0_f64;
    for &v in &psd[lo..=hi] {
        if v.is_finite() && v > max_p {
            max_p = v;
        }
    }
    max_p
}

/// Checks raw PSD odd harmonics (`H1`, `H3`, `H5`) against both the local valley
/// median (`nf_loc`, `±3..4` bins) and the skirt-free inter-harmonic floor
/// (`nf_ih = median(3.5·f0, 4.5·f0, 5.5·f0)`), guarding against `46..=64 Hz`
/// mains hum and `3:2` perfect-fifth false positives.
pub fn has_psd_sub_octave_support(psd: &[f64], df: f64, f0: f64, p2: f64) -> bool {
    if !f0.is_finite()
        || f0 < 23.0
        || !df.is_finite()
        || df <= 0.0
        || !p2.is_finite()
        || p2 <= 0.0
        || psd.len() < 16
    {
        return false;
    }
    let in_mains_band = (46.0..=64.0).contains(&f0);
    let mut odd_ok_count = 0u8;
    let mut odd_power_sum = 0.0_f64;
    let mut h3_ok = false;
    let mut ih_vals = [0.0_f64; 3];
    for (slot, m) in ih_vals.iter_mut().zip([3.5_f64, 4.5, 5.5]) {
        let idx = (m * f0 / df).round();
        if idx.is_finite() && idx >= 0.0 && (idx as usize) < psd.len() {
            let v = psd[idx as usize];
            if v.is_finite() && v > 0.0 {
                *slot = v;
            }
        }
    }
    ih_vals.sort_unstable_by(f64::total_cmp);
    let nf_ih = ih_vals[1].max(1e-18);

    let mut h5_ok = false;
    let mut strong_h1 = false;
    for (h, min_rel, tol_cents) in [(1usize, 1e-4_f64, 25.0_f64), (3, 3e-5, 28.0), (5, 5e-6, 32.0)] {
        if h == 1 && in_mains_band {
            continue;
        }
        let exp = h as f64 * f0;
        let est = exp / df;
        if !est.is_finite() || est < 3.0 || est > (psd.len() - 3) as f64 {
            continue;
        }
        let k_est = est.round() as usize;
        if k_est < 3 || k_est + 2 >= psd.len() {
            continue;
        }
        let lo = k_est.saturating_sub(2);
        let hi = (k_est + 2).min(psd.len() - 3);
        let mut kb = lo;
        for k in (lo + 1)..=hi {
            if psd[k] > psd[kb] {
                kb = k;
            }
        }
        if kb < 2 {
            continue;
        }
        let p = psd[kb];
        if !p.is_finite()
            || p <= 0.0
            || p <= psd[kb - 1]
            || p < psd[kb + 1]
            || p <= psd[kb - 2]
            || p <= psd[kb + 2]
        {
            continue;
        }
        let left = (psd[kb - 1] / p).max(1e-12).ln();
        let right = (psd[kb + 1] / p).max(1e-12).ln();
        let denom = left + right;
        let offset = if denom.abs() > 1e-12 {
            0.5 * (left - right) / denom
        } else {
            0.0
        };
        let f_peak = (kb as f64 + offset) * df;
        if !f_peak.is_finite() || f_peak <= 0.0 {
            continue;
        }
        let cents = (f_peak / exp).log2().abs() * 1200.0;
        if !cents.is_finite() || cents > tol_cents {
            continue;
        }
        let mut vals = [0.0_f64; 4];
        let mut m = 0usize;
        for off in [-4isize, -3, 3, 4] {
            let idx = kb as isize + off;
            if idx >= 0 && (idx as usize) < psd.len() {
                let v = psd[idx as usize];
                if v.is_finite() && v >= 0.0 {
                    vals[m] = v;
                    m += 1;
                }
            }
        }
        let nf_loc = if m == 0 {
            1e-18
        } else {
            vals[..m].sort_unstable_by(f64::total_cmp);
            let med = if m % 2 == 1 {
                vals[m / 2]
            } else {
                0.5 * (vals[m / 2 - 1] + vals[m / 2])
            };
            med.max(1e-18)
        };
        let verified = match h {
            1 => p >= nf_loc * 6.0 && p >= p2 * min_rel,
            3 | 5 => p >= nf_ih * 10.0 && p >= nf_loc * 2.0 && p >= p2 * min_rel,
            _ => false,
        };
        if !verified {
            continue;
        }
        odd_ok_count += 1;
        odd_power_sum += p;
        if h == 3 {
            h3_ok = true;
        } else if h == 5 {
            h5_ok = true;
        } else if h == 1 && p >= nf_loc * 10.0 && p >= p2 * 0.004 {
            strong_h1 = true;
        }
    }
    if in_mains_band {
        h3_ok && h5_ok && odd_power_sum > 0.25 * p2
    } else {
        strong_h1 || odd_ok_count >= 2
    }
}

/// Checks raw PSD non-multiple-of-3 partials (`H1`, `H2`, `H4`, `H5`) below a
/// candidate `p3 = 3 * f0` peak so a strong `6E` 3rd harmonic (`232–247 Hz`) cannot
/// impersonate `2B`, while a genuine `2B` pluck (`H1+H2+H3` only) stays unpenalized.
pub fn has_psd_sub_twelfth_support(psd: &[f64], df: f64, f0: f64, p3: f64) -> bool {
    if !f0.is_finite()
        || f0 < 40.0
        || !df.is_finite()
        || df <= 0.0
        || !p3.is_finite()
        || p3 <= 0.0
        || psd.len() < 16
    {
        return false;
    }
    let in_mains_band = (46.0..=64.0).contains(&f0);
    let mut ih_vals = [0.0_f64; 3];
    for (slot, m) in ih_vals.iter_mut().zip([2.5_f64, 3.5, 4.5]) {
        let idx = (m * f0 / df).round();
        if idx.is_finite() && idx >= 0.0 && (idx as usize) < psd.len() {
            let v = psd[idx as usize];
            if v.is_finite() && v > 0.0 {
                *slot = v;
            }
        }
    }
    ih_vals.sort_unstable_by(f64::total_cmp);
    let nf_ih = ih_vals[1].max(1e-18);

    let mut ok_count = 0u8;
    let mut power_sum = 0.0_f64;
    for (h, min_rel, tol_cents) in [
        (1usize, 1e-3_f64, 28.0_f64),
        (2, 1e-3, 28.0),
        (4, 5e-4, 32.0),
        (5, 5e-4, 32.0),
    ] {
        if h == 1 && in_mains_band {
            continue;
        }
        let exp = h as f64 * f0;
        let est = exp / df;
        if !est.is_finite() || est < 3.0 || est > (psd.len() - 3) as f64 {
            continue;
        }
        let k_est = est.round() as usize;
        if k_est < 3 || k_est + 2 >= psd.len() {
            continue;
        }
        let lo = k_est.saturating_sub(2);
        let hi = (k_est + 2).min(psd.len() - 3);
        let mut kb = lo;
        for k in (lo + 1)..=hi {
            if psd[k] > psd[kb] {
                kb = k;
            }
        }
        if kb < 2 {
            continue;
        }
        let p = psd[kb];
        if !p.is_finite()
            || p <= 0.0
            || p <= psd[kb - 1]
            || p < psd[kb + 1]
            || p <= psd[kb - 2]
            || p <= psd[kb + 2]
        {
            continue;
        }
        let f_peak = interpolate_peak_hz(psd, df, kb, p);
        if !f_peak.is_finite() || f_peak <= 0.0 {
            continue;
        }
        let cents = (f_peak / exp).log2().abs() * 1200.0;
        if !cents.is_finite() || cents > tol_cents {
            continue;
        }
        let mut vals = [0.0_f64; 4];
        let mut m = 0usize;
        for off in [-4isize, -3, 3, 4] {
            let idx = kb as isize + off;
            if idx >= 0 && (idx as usize) < psd.len() {
                let v = psd[idx as usize];
                if v.is_finite() && v >= 0.0 {
                    vals[m] = v;
                    m += 1;
                }
            }
        }
        let nf_loc = if m == 0 {
            1e-18
        } else {
            vals[..m].sort_unstable_by(f64::total_cmp);
            let med = if m % 2 == 1 {
                vals[m / 2]
            } else {
                0.5 * (vals[m / 2 - 1] + vals[m / 2])
            };
            med.max(1e-18)
        };
        if p >= nf_loc * 3.0 && (h == 1 || p >= nf_ih * 8.0) && p >= p3 * min_rel {
            ok_count += 1;
            power_sum += p;
        }
    }
    ok_count >= 2 && power_sum >= 0.08 * p3
}

/// Zero-allocation weighted fundamental estimator that excludes a
/// body-resonance-coupled `H1` outlier when `H2` and `H3`/`H4` agree.
#[derive(Clone, Copy, Debug, Default)]
pub struct HarmonicConsensus {
    harm_hz: [f64; 6],
    harm_w: [f64; 6],
    total_hz: f64,
    total_w: f64,
}

impl HarmonicConsensus {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn push(&mut self, harmonic: usize, f_est: f64, weight: f64) {
        if !f_est.is_finite() || f_est <= 0.0 || !weight.is_finite() || weight <= 0.0 {
            return;
        }
        let weighted = weight * f_est;
        self.total_hz += weighted;
        self.total_w += weight;
        if (1..=6).contains(&harmonic) {
            let slot = harmonic - 1;
            self.harm_hz[slot] += weighted;
            self.harm_w[slot] += weight;
        }
    }

    /// Resolves the consensus fundamental frequency in Hz.
    /// Excludes `H1` only when `|H1 - H2| > 6¢` AND at least one of `H3`/`H4`
    /// agrees with `H2` within `4.5¢` while disagreeing with `H1` by `> 6¢`.
    #[inline]
    pub fn resolve(&self) -> f64 {
        if self.total_w <= 0.0 {
            return 0.0;
        }
        if self.harm_w[0] > 0.0 && self.harm_w[1] > 0.0 && self.total_w > self.harm_w[0] {
            let f1 = self.harm_hz[0] / self.harm_w[0];
            let f2 = self.harm_hz[1] / self.harm_w[1];
            let d12 = (f1 / f2).log2().abs() * 1200.0;
            if d12 > 6.0 {
                let upper_agrees_with_f2 = (2..=3).any(|hi| {
                    if self.harm_w[hi] <= 0.0 {
                        return false;
                    }
                    let fu = self.harm_hz[hi] / self.harm_w[hi];
                    (fu / f2).log2().abs() * 1200.0 <= 4.5
                        && (f1 / fu).log2().abs() * 1200.0 > 6.0
                });
                if upper_agrees_with_f2 {
                    return (self.total_hz - self.harm_hz[0]) / (self.total_w - self.harm_w[0]);
                }
            }
        }
        self.total_hz / self.total_w
    }
}

#[derive(Clone, Copy)]
struct PartialObs {
    n: f64,
    hz: f64,
    power: f64,
}

fn interpolate_peak_hz(psd: &[f64], df: f64, k: usize, p: f64) -> f64 {
    if k == 0 || k + 1 >= psd.len() || p <= 0.0 || !p.is_finite() {
        return k as f64 * df;
    }
    let left_raw = psd[k - 1];
    let right_raw = psd[k + 1];
    if !left_raw.is_finite() || left_raw <= 0.0 || !right_raw.is_finite() || right_raw <= 0.0 {
        return k as f64 * df;
    }
    let left = (left_raw / p).max(1e-12).ln();
    let right = (right_raw / p).max(1e-12).ln();
    let denom = left + right;
    let shift = if denom.abs() > 1e-12 {
        (0.5 * (left - right) / denom).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    (k as f64 + shift) * df
}

fn psd_peak_near_bin(psd: &[f64], df: f64, center_hz: f64, half_bins: usize) -> (usize, f64, f64) {
    if !center_hz.is_finite()
        || center_hz <= 0.0
        || !df.is_finite()
        || df <= 0.0
        || psd.len() < 3
    {
        return (0, center_hz, 0.0);
    }
    let center_f = (center_hz / df).round();
    if !center_f.is_finite() || center_f < 1.0 {
        return (0, center_hz, 0.0);
    }
    let center = center_f as usize;
    if center >= psd.len() - 1 {
        return (0, center_hz, 0.0);
    }
    let lo = center.saturating_sub(half_bins).max(1);
    let hi = (center + half_bins).min(psd.len() - 2);
    if lo > hi {
        return (0, center_hz, 0.0);
    }
    let mut best_k = lo;
    let mut best_p = 0.0_f64;
    for (k, &p) in psd.iter().enumerate().take(hi + 1).skip(lo) {
        if p.is_finite() && p > best_p {
            best_p = p;
            best_k = k;
        }
    }
    if best_p <= 0.0 {
        return (best_k, center_hz, 0.0);
    }
    let hz = interpolate_peak_hz(psd, df, best_k, best_p);
    (best_k, hz, best_p)
}

fn local_noise_floor(psd: &[f64], k: usize, min_bin: usize) -> f64 {
    let mut vals = [0.0_f64; 4];
    let mut n = 0_usize;
    for offset in [-4_isize, -3, 3, 4] {
        let idx = k as isize + offset;
        if idx >= min_bin as isize && (idx as usize) < psd.len() {
            let v = psd[idx as usize];
            if v.is_finite() && v >= 0.0 {
                vals[n] = v;
                n += 1;
            }
        }
    }
    if n == 0 {
        return 1e-18;
    }
    vals[..n].sort_unstable_by(f64::total_cmp);
    vals[n / 2].max(1e-18)
}

fn fit_stiffness_ols(obs: &[PartialObs], skip_idx: Option<usize>) -> Option<(f64, f64, f64)> {
    let mut w_sum = 0.0_f64;
    let mut wx = 0.0_f64;
    let mut wy = 0.0_f64;
    let mut count = 0_usize;
    for (i, item) in obs.iter().enumerate() {
        if skip_idx == Some(i) {
            continue;
        }
        let x = item.n * item.n;
        let f_over_n = item.hz / item.n;
        let y = f_over_n * f_over_n;
        let w = item.power;
        w_sum += w;
        wx += w * x;
        wy += w * y;
        count += 1;
    }
    if count < 3 || w_sum <= 0.0 {
        return None;
    }
    let x_bar = wx / w_sum;
    let y_bar = wy / w_sum;
    let mut sxx = 0.0_f64;
    let mut sxy = 0.0_f64;
    for (i, item) in obs.iter().enumerate() {
        if skip_idx == Some(i) {
            continue;
        }
        let x = item.n * item.n;
        let f_over_n = item.hz / item.n;
        let y = f_over_n * f_over_n;
        let dx = x - x_bar;
        sxx += item.power * dx * dx;
        sxy += item.power * dx * (y - y_bar);
    }
    if !sxx.is_finite() || sxx <= 1e-18 {
        return None;
    }
    let slope = sxy / sxx;
    let intercept = y_bar - slope * x_bar;
    if !intercept.is_finite() || intercept <= 1e-12 || !slope.is_finite() {
        return None;
    }
    let mut max_res_c = 0.0_f64;
    for (i, item) in obs.iter().enumerate() {
        if skip_idx == Some(i) {
            continue;
        }
        let x = item.n * item.n;
        let pred_sq = intercept + slope * x;
        if pred_sq <= 0.0 {
            return None;
        }
        let pred_hz = item.n * pred_sq.sqrt();
        let res_c = (1200.0 * (item.hz / pred_hz).log2()).abs();
        if res_c > max_res_c {
            max_res_c = res_c;
        }
    }
    Some((intercept, slope, max_res_c))
}

/// Zero-allocation wire-stiffness inharmonicity (`B`) estimator and de-stretcher
/// implementing $f_n = n f_1 \sqrt{1 + B n^2}$ over high-SNR sustain frames.
#[derive(Clone, Copy, Debug, Default)]
pub struct StiffnessEstimator {
    b_ema: f64,
    valid: bool,
}

impl StiffnessEstimator {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        self.b_ema = 0.0;
        self.valid = false;
    }

    pub fn is_valid(&self) -> bool {
        self.valid
    }

    pub fn b_ema(&self) -> f64 {
        self.b_ema
    }

    /// Updates `B` when `can_update` holds and returns the multiplicative
    /// de-stretching factor (`0.995..=1.0`) to apply to the measured pitch.
    pub fn destretch(
        &mut self,
        psd: &[f64],
        df: f64,
        approx_f0_hz: f64,
        min_bin: usize,
        can_update: bool,
        bass_band: bool,
    ) -> f64 {
        if !approx_f0_hz.is_finite() || approx_f0_hz <= 0.0 || !df.is_finite() || df <= 0.0 {
            return 1.0;
        }

        let max_n = if bass_band { 8_usize } else { 5_usize };
        let h2_near_hum = bass_band
            && approx_f0_hz < 35.0
            && ((48.0..=52.0).contains(&(2.0 * approx_f0_hz))
                || (58.0..=62.5).contains(&(2.0 * approx_f0_hz)));
        let start_n = if h2_near_hum { 3_usize } else { 1_usize };

        let mut obs = [PartialObs {
            n: 0.0,
            hz: 0.0,
            power: 0.0,
        }; 8];
        let mut obs_len = 0_usize;
        for n in start_n..=max_n {
            let nf = n as f64;
            let exp_hz = approx_f0_hz * nf;
            let k_est = (exp_hz / df).round();
            if !k_est.is_finite()
                || k_est < min_bin as f64
                || k_est >= (psd.len().saturating_sub(2)) as f64
            {
                continue;
            }
            let (k, hz, power) = psd_peak_near_bin(psd, df, exp_hz, 2);
            if k < min_bin || power <= 0.0 || !hz.is_finite() || hz <= 0.0 {
                continue;
            }
            let snr = power / local_noise_floor(psd, k, min_bin);
            if snr <= 10.0 {
                continue;
            }
            let dev_c = (1200.0 * (hz / exp_hz).log2()).abs();
            if dev_c > 22.0 {
                continue;
            }
            obs[obs_len] = PartialObs {
                n: nf,
                hz,
                power,
            };
            obs_len += 1;
        }

        let valid_obs = &obs[..obs_len];
        if can_update && valid_obs.len() >= 3 {
            let mut best_fit = fit_stiffness_ols(valid_obs, None).filter(|f| f.2 < 3.0);
            if best_fit.is_none() && valid_obs.len() >= 4 {
                for skip in 0..valid_obs.len() {
                    if let Some(fit) = fit_stiffness_ols(valid_obs, Some(skip)) {
                        if fit.2 < 3.0 && best_fit.is_none_or(|b| fit.2 < b.2) {
                            best_fit = Some(fit);
                        }
                    }
                }
            }
            if let Some((intercept, slope, _)) = best_fit {
                let b_raw = slope / intercept;
                if b_raw.is_finite() && (-0.0001..=B_MAX * 1.5).contains(&b_raw) {
                    let b_clamped = b_raw.clamp(B_MIN, B_MAX);
                    self.b_ema = if self.valid {
                        self.b_ema + B_EMA_ALPHA * (b_clamped - self.b_ema)
                    } else {
                        b_clamped
                    };
                    self.valid = true;
                }
            }
        }

        if !self.valid || self.b_ema <= 1e-8 || valid_obs.is_empty() {
            return 1.0;
        }

        let mut num_b = 0.0_f64;
        let mut num_raw = 0.0_f64;
        for item in valid_obs {
            let f_over_n = item.hz / item.n;
            let w = item.power.sqrt() * item.n.min(4.0 / item.n);
            let stretch = (1.0 + self.b_ema * item.n * item.n).sqrt();
            num_b += w * (f_over_n / stretch);
            num_raw += w * f_over_n;
        }
        if num_raw <= 0.0 {
            return 1.0;
        }
        (num_b / num_raw).clamp(0.995, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cents_scale(c: f64) -> f64 {
        2.0_f64.powf(c / 1200.0)
    }

    #[test]
    fn harmonic_consensus_rejects_flat_and_sharp_body_coupled_h1() {
        // 4D-like: H1 -13.5c (heavy), H2 +1.0c, H3 +2.2c -> excludes H1
        let d3 = 146.832_384;
        let mut c = HarmonicConsensus::new();
        c.push(1, d3 * cents_scale(-13.5), 1.0);
        c.push(2, d3 * cents_scale(1.0), 0.4);
        c.push(3, d3 * cents_scale(2.2), 0.13);
        let cents_d3 = 1200.0 * (c.resolve() / d3).log2();
        assert!((cents_d3 - 1.3).abs() < 0.5, "got {cents_d3:+.2}c");

        // 3G-like: H1 +10.2c, H2 +1.8c, H3 +3.0c, H4 +2.5c -> excludes H1
        let g3 = 195.997_718;
        let mut cg = HarmonicConsensus::new();
        cg.push(1, g3 * cents_scale(10.2), 1.0);
        cg.push(2, g3 * cents_scale(1.8), 0.9);
        cg.push(3, g3 * cents_scale(3.0), 0.46);
        cg.push(4, g3 * cents_scale(2.5), 0.15);
        let cents_g3 = 1200.0 * (cg.resolve() / g3).log2();
        assert!((cents_g3 - 2.2).abs() < 0.6, "got {cents_g3:+.2}c");
    }

    #[test]
    fn harmonic_consensus_keeps_h1_when_h2_is_outlier() {
        // 5A-like: H1 -14.4c, H2 -20.8c, H3 -15.0c -> keeps H1
        let a2 = 110.0;
        let mut c = HarmonicConsensus::new();
        c.push(1, a2 * cents_scale(-14.4), 1.0);
        c.push(2, a2 * cents_scale(-20.8), 0.4);
        c.push(3, a2 * cents_scale(-15.0), 0.45);
        let got = 1200.0 * (c.resolve() / a2).log2();
        assert!((-16.5..=-14.5).contains(&got), "expected H1 kept near -15.8c, got {got:+.2}c");
    }

    #[test]
    fn stiffness_estimator_recovers_b_and_destretches_partials() {
        let df = 48_000.0 / 8192.0;
        let f0 = 82.406_889;
        let b_true = 0.0003_f64;
        let mut psd = [1e-8_f64; 513];
        for n in 1..=5 {
            let fn_hz = n as f64 * f0 * (1.0 + b_true * (n * n) as f64).sqrt();
            let exact = fn_hz / df;
            let k = exact.round() as usize;
            let amp = match n {
                1 => 0.4,
                2 => 1.0,
                3 => 0.5,
                4 => 0.25,
                _ => 0.12,
            };
            let p = amp * amp;
            for off in -2isize..=2 {
                let idx = (k as isize + off) as usize;
                let dist = idx as f64 - exact;
                psd[idx] = p * (-2.2 * dist * dist).exp() + 1e-8;
            }
        }
        let mut est = StiffnessEstimator::new();
        let factor = est.destretch(&psd, df, f0, 9, true, false);
        assert!(est.is_valid(), "expected stiffness fit to succeed");
        assert!(
            (est.b_ema() - b_true).abs() < 0.00012,
            "expected B near {b_true}, got {}",
            est.b_ema()
        );
        assert!(factor < 1.0 && factor > 0.995, "unexpected destretch factor {factor}");
    }

    #[test]
    fn sub_octave_support_rejects_bare_3_to_2_fifth() {
        let df = 48_000.0 / 8192.0;
        let mut psd = [0.0; 513];
        psd[38] = 1.0; // 222.656 Hz
        psd[57] = 1.0; // 333.984 Hz
        assert!(!has_psd_sub_octave_support(&psd, df, 111.328, 1.0));
    }

    #[test]
    fn sub_twelfth_support_accepts_6e_and_rejects_pure_2b() {
        let df = 48_000.0 / 8192.0;
        let add_peak = |psd: &mut [f64; 513], hz: f64, amp: f64| {
            let exact = hz / df;
            let k = exact.round() as usize;
            let p = amp * amp;
            for off in -2isize..=2 {
                let idx = (k as isize + off).clamp(0, 512) as usize;
                let dist = idx as f64 - exact;
                psd[idx] += p * (-2.2 * dist * dist).exp();
            }
        };
        // Low 6E with weak H1 and strong H2/H3/H4/H5.
        let mut e6 = [1e-10; 513];
        add_peak(&mut e6, 82.4, 0.15);
        add_peak(&mut e6, 164.8, 0.6);
        add_peak(&mut e6, 247.2, 1.0);
        add_peak(&mut e6, 329.6, 0.4);
        add_peak(&mut e6, 412.0, 0.9);
        assert!(has_psd_sub_twelfth_support(&e6, df, 82.4, 1.0));

        // Pure 2B pluck (only H1=246.9, H2=493.9, H3=740.8).
        let mut b2 = [1e-10; 513];
        add_peak(&mut b2, 246.94, 1.0);
        add_peak(&mut b2, 493.88, 0.5);
        add_peak(&mut b2, 740.82, 0.25);
        assert!(!has_psd_sub_twelfth_support(&b2, df, 82.31, 1.0));
    }
}
