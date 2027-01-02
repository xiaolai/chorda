//! Frequency-domain harmonic physics: sub-octave odd-partial proof,
//! body-resonance-coupled `H1` outlier rejection, and wire-stiffness
//! inharmonicity (`B`) de-stretching. Zero heap allocation on hot paths.

/// Minimum plausible guitar-string inharmonicity coefficient `B`.
pub const B_MIN: f64 = 0.0;
/// Maximum plausible guitar-string inharmonicity coefficient `B`.
pub const B_MAX: f64 = 0.0006;
/// Exponential moving average smoothing factor for wire stiffness `B`.
const B_EMA_ALPHA: f64 = 0.15;
/// Slew-limit factor applied to `stretch_factor` per hop.
const STIFFNESS_SF_ALPHA: f64 = 0.15;
/// Maximum `stretch_factor` change permitted per hop.
const STIFFNESS_SF_MAX_STEP: f64 = 0.0002;
/// Minimum partial SNR required to enter the stiffness OLS fit.
const STIFFNESS_MIN_SNR: f64 = 15.0;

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

/// A log-parabolic-interpolated spectral peak with positive-growth rise estimate.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SpectralPeak {
    pub hz: f64,
    pub amp: f64,
    pub rise: f64,
}

/// Result of scoring a candidate fundamental against observed spectral peaks
/// via the unified Harmonic-Comb / Explained-Energy + Harmonic-GCD model.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CombScore {
    pub hz: f64,
    pub score: f64,
    /// Sub-/inter-harmonic fit multiplier in `(0.0, 1.0]` for fresh acquisition.
    /// Kept separate from `score` so an already-locked sustaining string is never
    /// crushed by a softer lower residual ringing underneath it.
    pub harmonic_fit: f64,
    pub amplitude: f64,
    pub count: u8,
    pub odd_score: f64,
    pub gcd: u8,
    pub has_h1: bool,
    pub has_h2: bool,
    pub h1_amp: f64,
    pub h2_amp: f64,
    pub h3_amp: f64,
}

#[inline]
fn gcd_u8(mut a: u8, mut b: u8) -> u8 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Scores candidate fundamental `f0` uniformly across harmonics `h = 1..=6`:
/// - One strongest peak per harmonic slot (prevents split-lobe double counting)
/// - `HarmonicConsensus` across `h = 1..=6` (excludes body-coupled `H1` outliers)
/// - Explained-energy completeness weighting (penalizes unexplained loud peaks)
/// - Salience-matched sub-/inter-harmonic penalty in `(0.25*f0, 2.8*f0)`
/// - Exact harmonic-slot GCD across audible partials (`>= 4%` of max matched amp)
///   so higher-target fundamentals automatically dominate spurious sub-harmonics.
pub fn score_harmonic_comb(
    peaks: &[SpectralPeak],
    f0: f64,
    total_salience: f64,
    rise_weight: f64,
) -> CombScore {
    if !f0.is_finite() || f0 <= 0.0 || peaks.is_empty() {
        return CombScore::default();
    }
    let mut slots: [Option<SpectralPeak>; 6] = [None; 6];
    for &q in peaks {
        if !q.hz.is_finite() || q.hz <= 0.0 || !q.amp.is_finite() || q.amp <= 0.0 {
            continue;
        }
        let h_f = (q.hz / f0).round();
        if !(1.0..=6.0).contains(&h_f) {
            continue;
        }
        let h = h_f as usize;
        let tol = if h <= 4 { 0.012 } else { 0.015 };
        if (q.hz / h_f - f0).abs() > tol * f0 {
            continue;
        }
        let slot = &mut slots[h - 1];
        if slot.is_none_or(|prev| q.amp > prev.amp) {
            *slot = Some(q);
        }
    }

    let mut consensus = HarmonicConsensus::new();
    let mut weighted_salience = 0.0_f64;
    let mut raw_salience = 0.0_f64;
    let mut odd_score = 0.0_f64;
    let mut max_matched_amp = 0.0_f64;
    let mut count = 0_u8;

    for (idx, maybe_q) in slots.iter().enumerate() {
        let Some(q) = *maybe_q else {
            continue;
        };
        let h = (idx + 1) as f64;
        count = count.saturating_add(1);
        max_matched_amp = max_matched_amp.max(q.amp);
        let w_q = q.amp + rise_weight * q.rise.max(0.0);
        let psi = 1.0 / h.sqrt();
        raw_salience += w_q;
        weighted_salience += w_q * psi;
        if (idx + 1) % 2 == 1 {
            odd_score += w_q * psi;
        }
        if idx < 4 {
            let w_hz = q.amp * h.min(4.0 / h);
            consensus.push(idx + 1, q.hz / h, w_hz);
        }
    }

    if count == 0 {
        return CombScore::default();
    }

    // Adaptive significance floor: ignore flat crowded noise beds (e.g. -30 dB uniform
    // interference) while still preserving ultra-weak (-35..-40 dB) wound-string H1/H3
    // partials that stand cleanly above a quiet room floor.
    let mut sig_floor = max_matched_amp * 0.008;
    if peaks.len() >= 12 {
        let mut amps = [0.0_f64; 32];
        let m = peaks.len().min(32);
        for (dst, q) in amps.iter_mut().zip(peaks.iter().take(m)) {
            *dst = q.amp;
        }
        amps[..m].sort_unstable_by(f64::total_cmp);
        let q25 = amps[m / 4];
        sig_floor = sig_floor.max(q25 * 2.5);
    }
    let mut gcd = 0_u8;
    for (idx, maybe_q) in slots.iter().enumerate() {
        if let Some(q) = *maybe_q {
            if q.amp >= sig_floor {
                let h = (idx + 1) as u8;
                gcd = if gcd == 0 { h } else { gcd_u8(gcd, h) };
            }
        }
    }
    let has_h1 = slots[0].is_some_and(|q| q.amp >= sig_floor);
    let has_h2 = slots[1].is_some_and(|q| q.amp >= sig_floor);
    let h1_amp = slots[0].map_or(0.0, |q| q.amp);
    let h2_amp = slots[1].map_or(0.0, |q| q.amp);
    let h3_amp = slots[2].map_or(0.0, |q| q.amp);

    // A single vibrating string cannot emit non-integer sub-/inter-harmonics below 3*f0.
    // Using the same salience scale (amp + rise_weight*rise) keeps the penalty invariant
    // across attack and sustain frames.
    let mut unexplained_sub_salience = 0.0_f64;
    for &q in peaks {
        if !q.hz.is_finite() || q.hz <= 0.0 || !q.amp.is_finite() || q.amp < sig_floor {
            continue;
        }
        let r = q.hz / f0;
        if r > 0.25 && r < 2.8 {
            let near_int = (r - r.round()).abs() <= 0.025 * r.round().max(1.0);
            if !near_int {
                unexplained_sub_salience += q.amp + rise_weight * q.rise.max(0.0);
            }
        }
    }
    let completeness = 0.5 + 0.5 * (raw_salience / total_salience.max(1e-12)).min(1.0);
    let harmonic_fit = 1.0 / (1.0 + 14.0 * (unexplained_sub_salience / raw_salience.max(1e-12)));
    CombScore {
        hz: consensus.resolve(),
        score: weighted_salience * completeness,
        harmonic_fit,
        amplitude: max_matched_amp,
        count,
        odd_score,
        gcd,
        has_h1,
        has_h2,
        h1_amp,
        h2_amp,
        h3_amp,
    }
}

/// Detects pure-sine 50/60 Hz mains hum while preserving Baritone `B1` (`61.7 Hz`),
/// which carries substantial 2nd/3rd harmonics (`(p2 + p3) / p1 >= 0.04`).
pub fn is_mains_hum(psd: &[f64], df: f64, hz: f64) -> bool {
    if !hz.is_finite() || !((48.2..=51.8).contains(&hz) || (58.2..=61.8).contains(&hz)) {
        return false;
    }
    let (_, _, p1) = psd_peak_near_bin(psd, df, hz, 2);
    if p1 <= 0.0 {
        return false;
    }
    let p2 = psd_peak_near(psd, df, hz * 2.0);
    let p3 = psd_peak_near(psd, df, hz * 3.0);
    if (p2 + p3) / p1 >= 0.04 {
        return false;
    }
    let (_, f15, p15) = psd_peak_near_bin(psd, df, hz * 1.5, 2);
    let has_15_partial = p15 > 0.04 * p1
        && f15 > 0.0
        && (1200.0 * (f15 / (hz * 1.5)).log2()).abs() <= 35.0;
    !has_15_partial
}

/// Returns `true` when the built-in in-tune chime bands (`1046.5 Hz`, `2093 Hz`)
/// carry at least 45% of total spectral power (bins `3..psd.len()`).
pub fn is_chime_dominated(psd: &[f64], df: f64) -> bool {
    if !df.is_finite() || df <= 0.0 || psd.len() <= 3 {
        return false;
    }
    let mut chime_power = 0.0_f64;
    let mut total_power = 0.0_f64;
    for (k, &p) in psd.iter().enumerate().skip(3) {
        if !p.is_finite() || p <= 0.0 {
            continue;
        }
        total_power += p;
        if crate::is_chime_freq(k as f64 * df) {
            chime_power += p;
        }
    }
    total_power > 0.0 && chime_power / total_power >= 0.45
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

/// Estimates a spectral peak's frequency in Hz using Phase-Vocoder instantaneous
/// frequency when `inst_hz` supplies a finite reading within `±0.55 * df` of bin `k`,
/// otherwise falling back to 3-point log-parabolic interpolation.
pub fn interpolate_peak_hz(
    psd: &[f64],
    df: f64,
    k: usize,
    p: f64,
    inst_hz: Option<&[f64; 513]>,
) -> f64 {
    let center_hz = k as f64 * df;
    if let Some(inst) = inst_hz {
        if let Some(&pv_hz) = inst.get(k) {
            if pv_hz.is_finite() && pv_hz > 0.0 && (pv_hz - center_hz).abs() <= 0.55 * df {
                return pv_hz;
            }
        }
    }
    if k == 0 || k + 1 >= psd.len() || p <= 0.0 || !p.is_finite() {
        return center_hz;
    }
    let left_raw = psd[k - 1];
    let right_raw = psd[k + 1];
    if !left_raw.is_finite() || left_raw <= 0.0 || !right_raw.is_finite() || right_raw <= 0.0 {
        return center_hz;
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
    psd_peak_near_bin_pv(psd, df, center_hz, half_bins, None)
}

fn psd_peak_near_bin_pv(
    psd: &[f64],
    df: f64,
    center_hz: f64,
    half_bins: usize,
    inst_hz: Option<&[f64; 513]>,
) -> (usize, f64, f64) {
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
    let hz = interpolate_peak_hz(psd, df, best_k, best_p, inst_hz);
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
/// implementing $f_n = n f_1 \sqrt{1 + B n^2}$ over high-SNR sustain partials `n = 2..=6`
/// (excluding body-coupled `H1`) with slew-limited `stretch_factor`.
#[derive(Clone, Copy, Debug)]
pub struct StiffnessEstimator {
    b_ema: f64,
    smoothed_factor: f64,
    valid: bool,
    enabled: bool,
}

impl Default for StiffnessEstimator {
    fn default() -> Self {
        Self::new()
    }
}

impl StiffnessEstimator {
    /// Defaulted OFF based on 4-WAV empirical A/B measurement (v0.4.0):
    /// enabling stiffness worsened raw `|delta_cents|` p99 on 3/4 WAVs
    /// (`20a5`: 13.980->14.036, `336b`: 16.534->16.537, `031f`: 15.958->15.979)
    /// and p95 on `336b` (9.865->9.959) and `ce82` (9.074->9.088).
    pub const DEFAULT_ENABLED: bool = false;

    pub fn new() -> Self {
        Self {
            b_ema: 0.0,
            smoothed_factor: 1.0,
            valid: false,
            enabled: Self::DEFAULT_ENABLED,
        }
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
        if !enabled {
            self.smoothed_factor = 1.0;
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn reset(&mut self) {
        self.b_ema = 0.0;
        self.smoothed_factor = 1.0;
        self.valid = false;
    }

    pub fn is_valid(&self) -> bool {
        self.valid
    }

    pub fn b_ema(&self) -> f64 {
        self.b_ema
    }

    pub fn stretch_factor(&self) -> f64 {
        self.smoothed_factor
    }

    /// Updates `B` when `can_update` holds and returns the slew-limited multiplicative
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
        self.destretch_pv(psd, None, df, approx_f0_hz, min_bin, can_update, bass_band)
    }

    /// Variant of [`Self::destretch`] accepting optional Phase-Vocoder `inst_hz`.
    #[allow(clippy::too_many_arguments)]
    pub fn destretch_pv(
        &mut self,
        psd: &[f64],
        inst_hz: Option<&[f64; 513]>,
        df: f64,
        approx_f0_hz: f64,
        min_bin: usize,
        can_update: bool,
        bass_band: bool,
    ) -> f64 {
        if !self.enabled
            || !approx_f0_hz.is_finite()
            || approx_f0_hz <= 0.0
            || !df.is_finite()
            || df <= 0.0
        {
            return 1.0;
        }

        // Exclude body-coupled H1 across all bands; fit n = 2..=6 (skip H2 near mains hum).
        let h2_near_hum = bass_band
            && approx_f0_hz < 35.0
            && ((48.0..=52.0).contains(&(2.0 * approx_f0_hz))
                || (58.0..=62.5).contains(&(2.0 * approx_f0_hz)));
        let start_n = if h2_near_hum { 3_usize } else { 2_usize };
        let max_n = 6_usize;

        let mut obs = [PartialObs {
            n: 0.0,
            hz: 0.0,
            power: 0.0,
        }; 6];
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
            let (k, hz, power) = psd_peak_near_bin_pv(psd, df, exp_hz, 2, inst_hz);
            if k < min_bin || power <= 0.0 || !hz.is_finite() || hz <= 0.0 {
                continue;
            }
            let snr = power / local_noise_floor(psd, k, min_bin);
            if snr < STIFFNESS_MIN_SNR {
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

        let target_factor = if !self.valid || self.b_ema <= 1e-8 || valid_obs.is_empty() {
            1.0
        } else {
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
                1.0
            } else {
                (num_b / num_raw).clamp(0.995, 1.0)
            }
        };

        let delta = (STIFFNESS_SF_ALPHA * (target_factor - self.smoothed_factor))
            .clamp(-STIFFNESS_SF_MAX_STEP, STIFFNESS_SF_MAX_STEP);
        self.smoothed_factor = (self.smoothed_factor + delta).clamp(0.995, 1.0);
        self.smoothed_factor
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
        let df: f64 = 48_000.0 / 8192.0;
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
        est.set_enabled(true);
        let factor = est.destretch(&psd, df, f0, 9, true, false);
        assert!(est.is_valid(), "expected stiffness fit to succeed");
        assert!(
            (est.b_ema() - b_true).abs() < 0.00012,
            "expected B near {b_true}, got {}",
            est.b_ema()
        );
        assert!((0.9998..1.0).contains(&factor), "unexpected slew-limited destretch factor {factor}");
    }

    #[test]
    fn comb_scorer_prefers_true_fundamental_via_completeness_and_gcd() {
        let e6 = [
            SpectralPeak { hz: 82.4, amp: 0.08, rise: 0.0 },
            SpectralPeak { hz: 164.8, amp: 0.45, rise: 0.0 },
            SpectralPeak { hz: 247.2, amp: 0.8, rise: 0.0 },
            SpectralPeak { hz: 329.6, amp: 0.3, rise: 0.0 },
            SpectralPeak { hz: 412.0, amp: 1.0, rise: 0.5 },
        ];
        let total = e6.iter().map(|q| q.amp + 3.0 * q.rise).sum::<f64>();
        let c_true = score_harmonic_comb(&e6, 82.4, total, 3.0);
        let c_h5_half = score_harmonic_comb(&e6, 206.0, total, 3.0);
        let c_h3 = score_harmonic_comb(&e6, 247.2, total, 3.0);
        assert_eq!(c_true.gcd, 1);
        assert!(c_true.has_h1);
        assert_eq!(c_h5_half.gcd, 2);
        assert!(c_true.score * c_true.harmonic_fit > c_h5_half.score * c_h5_half.harmonic_fit * 2.0);
        assert!(c_true.score * c_true.harmonic_fit > c_h3.score * c_h3.harmonic_fit * 1.5);
    }

    #[test]
    fn mains_hum_and_chime_detection_work_cleanly() {
        let df: f64 = 48_000.0 / 8192.0;
        let mut hum = [0.0; 513];
        hum[(50.0 / df).round() as usize] = 1.0;
        assert!(is_mains_hum(&hum, df, 50.0));
        hum[(100.0 / df).round() as usize] = 0.2;
        assert!(!is_mains_hum(&hum, df, 50.0));

        let mut chime = [0.0; 513];
        chime[(1046.5 / df).round() as usize] = 0.8;
        chime[(2093.0 / df).round() as usize] = 0.2;
        assert!(is_chime_dominated(&chime, df));
        chime[(82.4 / df).round() as usize] = 3.0;
        assert!(!is_chime_dominated(&chime, df));
    }
}
