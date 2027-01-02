//! Zero-allocation pitch envelope estimator combining an interquartile mean (IQM),
//! Kirchhoff-Carrier RMS^2 pluck-relaxation asymptote OLS, zero-lag peg-turn bypass,
//! and trimmed excursion half-width (`spread_cents`).

const ENVELOPE_CAP: usize = 12;
const RAMP_WINDOW_LEN: usize = 3;
const BYPASS_MIN_LEN: usize = 6;
const BYPASS_MIN_NET_CENTS: f64 = 3.5;
const BYPASS_MIN_EFFICIENCY: f64 = 0.90;
const BYPASS_ATTACK_SLEW: f64 = 0.40;
const BYPASS_RELEASE_SLEW: f64 = 0.10;
const ASYMPTOTE_MIN_LEN: usize = 6;
const ASYMPTOTE_MIN_DECAY: f64 = 0.25;
const ASYMPTOTE_MIN_VAR_E: f64 = 0.008;
const ASYMPTOTE_MIN_K: f64 = 1.5;
const ASYMPTOTE_MAX_K: f64 = 25.0;
const ASYMPTOTE_MIN_R2: f64 = 0.85;
const ASYMPTOTE_MAX_PULL: f64 = 10.0;
const ASYMPTOTE_MAX_WEIGHT: f64 = 0.55;
const ASYMPTOTE_W_SLEW: f64 = 0.20;
const SPREAD_MAX_CENTS: f64 = 25.0;
const SPREAD_EXPAND_ALPHA: f64 = 0.45;
const SPREAD_CONTRACT_ALPHA: f64 = 0.22;

/// Robust center and excursion half-width produced per locked hop.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct EnvelopeReading {
    pub center_cents: f64,
    pub spread_cents: f64,
    #[allow(dead_code)]
    pub asymptote_weight: f64,
}

/// Fixed-capacity, allocation-free sliding pitch envelope buffer.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PitchEnvelope {
    cents: [f64; ENVELOPE_CAP],
    rms_sq: [f64; ENVELOPE_CAP],
    len: usize,
    pos: usize,
    smoothed_spread: f64,
    smoothed_w: f64,
    smoothed_bypass: f64,
    last_c0: f64,
    has_spread: bool,
}

impl Default for PitchEnvelope {
    fn default() -> Self {
        Self::new()
    }
}

impl PitchEnvelope {
    pub(crate) const fn new() -> Self {
        Self {
            cents: [0.0; ENVELOPE_CAP],
            rms_sq: [0.0; ENVELOPE_CAP],
            len: 0,
            pos: 0,
            smoothed_spread: 0.0,
            smoothed_w: 0.0,
            smoothed_bypass: 0.0,
            last_c0: 0.0,
            has_spread: false,
        }
    }

    pub(crate) fn reset(&mut self) {
        *self = Self::new();
    }

    /// Pushes one locked `(cents, rms)` observation and returns a robust
    /// `(center_cents, spread_cents)` envelope.
    ///
    /// Uses an internal continuous slew-blended monotonic path-efficiency bypass
    /// so peg turns track smoothly without binary window snaps.
    pub(crate) fn push(&mut self, raw_cents: f64, rms: f64, peak_rms: f64) -> EnvelopeReading {
        if !raw_cents.is_finite() {
            return EnvelopeReading {
                center_cents: 0.0,
                spread_cents: if self.has_spread {
                    self.smoothed_spread
                } else {
                    0.0
                },
                asymptote_weight: 0.0,
            };
        }

        let norm_e = if rms.is_finite() && peak_rms.is_finite() && peak_rms > 0.0 && rms >= 0.0 {
            let ratio = (rms / peak_rms).clamp(0.0, 1.0);
            ratio * ratio
        } else {
            0.0
        };

        self.cents[self.pos] = raw_cents;
        self.rms_sq[self.pos] = norm_e;
        self.pos = (self.pos + 1) % ENVELOPE_CAP;
        if self.len < ENVELOPE_CAP {
            self.len += 1;
        }

        // Gather full window oldest -> newest into stack buffers.
        let win_len = self.len;
        let mut sorted = [0.0_f64; ENVELOPE_CAP];
        let mut win_c = [0.0_f64; ENVELOPE_CAP];
        let mut win_e = [0.0_f64; ENVELOPE_CAP];
        let start = (self.pos + ENVELOPE_CAP - win_len) % ENVELOPE_CAP;
        for i in 0..win_len {
            let idx = (start + i) % ENVELOPE_CAP;
            let c = self.cents[idx];
            win_c[i] = c;
            win_e[i] = self.rms_sq[idx];
            sorted[i] = c;
        }

        insertion_sort(&mut sorted[..win_len]);

        // Continuous monotonic path-efficiency bypass (zero binary window snaps).
        // Excludes single-hop outlier spikes (max_step <= 0.65 * net) and downward
        // energy-coupled pluck relaxations so OLS asymptote handles hard plucks.
        let mut target_bypass = 0.0_f64;
        if win_len >= BYPASS_MIN_LEN {
            let k_start = win_len - BYPASS_MIN_LEN;
            let signed_net = win_c[win_len - 1] - win_c[k_start];
            let net = signed_net.abs();
            let mut path_len = 0.0_f64;
            let mut max_step = 0.0_f64;
            for i in (k_start + 1)..win_len {
                let step = (win_c[i] - win_c[i - 1]).abs();
                path_len += step;
                if step > max_step {
                    max_step = step;
                }
            }
            let e_drop = win_e[k_start] - win_e[win_len - 1];
            let is_pluck_relax = signed_net < 0.0 && e_drop >= 0.15;
            if !is_pluck_relax
                && net >= BYPASS_MIN_NET_CENTS
                && max_step <= 0.65 * net
                && path_len > 1e-9
                && net / path_len >= BYPASS_MIN_EFFICIENCY
            {
                target_bypass = 1.0;
            }
        }
        let slew = if target_bypass > self.smoothed_bypass {
            BYPASS_ATTACK_SLEW
        } else {
            BYPASS_RELEASE_SLEW
        };
        self.smoothed_bypass += slew * (target_bypass - self.smoothed_bypass);
        if self.smoothed_bypass < 1e-4 {
            self.smoothed_bypass = 0.0;
        }

        // Full-window 25% trimmed mean (IQM) for symmetric beating robustness.
        let iqm_full = trimmed_mean(&sorted[..win_len]);

        // Short 3-hop IQM used smoothly when turning a peg quickly.
        let short_len = win_len.min(RAMP_WINDOW_LEN);
        let mut short_sorted = [0.0_f64; RAMP_WINDOW_LEN];
        short_sorted[..short_len].copy_from_slice(&win_c[win_len - short_len..win_len]);
        insertion_sort(&mut short_sorted[..short_len]);
        let iqm_short = trimmed_mean(&short_sorted[..short_len]);

        let iqm = (1.0 - self.smoothed_bypass) * iqm_full + self.smoothed_bypass * iqm_short;

        // Energy-relaxation asymptote OLS: c(t) = c0 + k * e(t).
        let mut center_cents = iqm;
        let mut target_w = 0.0_f64;
        let mut asymptote_c0 = iqm_full;
        if target_bypass == 0.0 && win_len >= ASYMPTOTE_MIN_LEN {
            let e_oldest = win_e[0];
            let e_newest = win_e[win_len - 1];
            if e_oldest - e_newest >= ASYMPTOTE_MIN_DECAY {
                let n_f = win_len as f64;
                let mut mean_e = 0.0_f64;
                let mut mean_c = 0.0_f64;
                for i in 0..win_len {
                    mean_e += win_e[i];
                    mean_c += win_c[i];
                }
                mean_e /= n_f;
                mean_c /= n_f;

                let mut s_ee = 0.0_f64;
                let mut s_ec = 0.0_f64;
                let mut s_cc = 0.0_f64;
                for i in 0..win_len {
                    let de = win_e[i] - mean_e;
                    let dc = win_c[i] - mean_c;
                    s_ee += de * de;
                    s_ec += de * dc;
                    s_cc += dc * dc;
                }

                let var_e = s_ee / n_f;
                if var_e >= ASYMPTOTE_MIN_VAR_E && s_ee > 1e-12 && s_cc > 1e-12 {
                    let k = s_ec / s_ee;
                    let c0 = mean_c - k * mean_e;
                    let r2 = (s_ec * s_ec) / (s_ee * s_cc);
                    let pull = raw_cents - c0;
                    if k.is_finite()
                        && c0.is_finite()
                        && r2.is_finite()
                        && k > ASYMPTOTE_MIN_K
                        && k <= ASYMPTOTE_MAX_K
                        && r2 >= ASYMPTOTE_MIN_R2
                        && pull > 0.0
                        && pull <= ASYMPTOTE_MAX_PULL
                    {
                        target_w = (ASYMPTOTE_MAX_WEIGHT * r2).clamp(0.0, ASYMPTOTE_MAX_WEIGHT);
                        asymptote_c0 = c0;
                    }
                }
            }
        }
        // Slew-limit asymptote weight both up and down so gate transitions never snap.
        if target_w > 0.0 {
            self.last_c0 = asymptote_c0;
        }
        self.smoothed_w += ASYMPTOTE_W_SLEW * (target_w - self.smoothed_w);
        if self.smoothed_w < 1e-4 {
            self.smoothed_w = 0.0;
        }
        let asymptote_weight = self.smoothed_w * (1.0 - self.smoothed_bypass);
        if asymptote_weight > 0.0 {
            let anchor = iqm_full.min(raw_cents);
            center_cents = (1.0 - asymptote_weight) * anchor + asymptote_weight * self.last_c0;
        }

        // Trimmed half-range + active relaxation residual.
        let (sp_lo, sp_hi) = if win_len >= 6 {
            (1, win_len - 2)
        } else {
            (0, win_len - 1)
        };
        let trimmed_half_range = 0.5 * (sorted[sp_hi] - sorted[sp_lo]).max(0.0);
        let residual = (raw_cents - center_cents).abs();
        let raw_spread = (trimmed_half_range + residual).clamp(0.0, SPREAD_MAX_CENTS);

        let spread_cents = if !self.has_spread {
            self.smoothed_spread = raw_spread;
            self.has_spread = true;
            raw_spread
        } else {
            let alpha = if raw_spread > self.smoothed_spread {
                SPREAD_EXPAND_ALPHA
            } else {
                SPREAD_CONTRACT_ALPHA
            };
            self.smoothed_spread =
                (self.smoothed_spread + alpha * (raw_spread - self.smoothed_spread))
                    .clamp(0.0, SPREAD_MAX_CENTS);
            self.smoothed_spread
        };

        EnvelopeReading {
            center_cents,
            spread_cents,
            asymptote_weight,
        }
    }
}

#[inline]
fn trimmed_mean(sorted: &[f64]) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    let trim = n / 4;
    let hi = n - trim;
    let mut sum = 0.0_f64;
    for &v in &sorted[trim..hi] {
        sum += v;
    }
    sum / (hi - trim).max(1) as f64
}

#[inline]
fn insertion_sort(slice: &mut [f64]) {
    for i in 1..slice.len() {
        let key = slice[i];
        let mut j = i;
        while j > 0 && slice[j - 1] > key {
            slice[j] = slice[j - 1];
            j -= 1;
        }
        slice[j] = key;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symmetric_beating_iqm_reduces_variance_and_reports_spread() {
        let mut env = PitchEnvelope::new();
        let mut last = EnvelopeReading {
            center_cents: 0.0,
            spread_cents: 0.0,
            asymptote_weight: 0.0,
        };
        for i in 0..24 {
            let c = 2.5 * (i as f64 * std::f64::consts::FRAC_PI_3).sin();
            last = env.push(c, 0.08, 0.10);
        }
        assert!(
            last.center_cents.abs() <= 0.4,
            "expected beating center near 0c, got {}",
            last.center_cents
        );
        assert!(
            (1.8..=4.5).contains(&last.spread_cents),
            "expected spread ~2.0..4.5c, got {}",
            last.spread_cents
        );
    }

    #[test]
    fn single_outlier_spike_is_rejected_by_iqm_and_trimmed_spread() {
        let mut env = PitchEnvelope::new();
        for _ in 0..10 {
            env.push(-5.0, 0.08, 0.10);
        }
        let spiked = env.push(18.0, 0.08, 0.10);
        assert!(
            (spiked.center_cents - (-5.0)).abs() < 0.01,
            "single spike pulled IQM center to {}",
            spiked.center_cents
        );
        // Next normal hop recovers cleanly without blowing up spread.
        let after = env.push(-5.0, 0.08, 0.10);
        assert!((after.center_cents - (-5.0)).abs() < 0.01);
        assert!(
            after.spread_cents < 12.0,
            "single outlier permanently blew up spread: {}",
            after.spread_cents
        );
    }

    #[test]
    fn hard_pluck_rms_squared_asymptote_pulls_toward_resting_pitch() {
        let mut env = PitchEnvelope::new();
        let c0 = -8.0_f64;
        let k = 14.0_f64;
        let tau = 0.25_f64;
        let peak_rms = 0.12_f64;
        let mut early = None;
        let mut late = None;

        for hop in 0..24 {
            let t = hop as f64 * 0.02;
            let rms = peak_rms * (-t / tau).exp();
            let e = (rms / peak_rms).powi(2);
            let raw = c0 + k * e;
            let r = env.push(raw, rms, peak_rms);
            if hop == 11 {
                early = Some((raw, r));
            }
            if hop == 23 {
                late = Some((raw, r));
            }
        }

        let (early_raw, early_r) = early.expect("early sample");
        let (late_raw, late_r) = late.expect("late sample");
        assert!(
            early_r.asymptote_weight > 0.35,
            "expected asymptote OLS to activate on decaying pluck, got w={}",
            early_r.asymptote_weight
        );
        assert!(
            early_r.center_cents < early_raw - 0.5 && early_r.center_cents >= c0 - 0.05,
            "expected center ({}) to anticipate resting {} ahead of raw ({})",
            early_r.center_cents,
            c0,
            early_raw
        );
        assert!(
            late_r.spread_cents < early_r.spread_cents,
            "expected spread to contract during decay: early={} late={} (late_raw={})",
            early_r.spread_cents,
            late_r.spread_cents,
            late_raw
        );
    }

    #[test]
    fn peg_turn_bypass_eliminates_window_lag() {
        let mut env = PitchEnvelope::new();
        for _ in 0..10 {
            env.push(-20.0, 0.08, 0.10);
        }
        let mut last = EnvelopeReading {
            center_cents: 0.0,
            spread_cents: 0.0,
            asymptote_weight: 0.0,
        };
        for step in 1..=10 {
            let raw = -20.0 + 3.0 * step as f64;
            last = env.push(raw, 0.08, 0.10);
            assert_eq!(last.asymptote_weight, 0.0);
        }
        let target = -20.0 + 30.0;
        assert!(
            (target - last.center_cents).abs() <= 5.5,
            "internal path-efficiency bypass lagged too far: raw={target} center={}",
            last.center_cents
        );
    }

    #[test]
    fn tightening_peg_during_decay_never_triggers_asymptote() {
        let mut env = PitchEnvelope::new();
        let peak_rms = 0.12_f64;
        for hop in 0..12 {
            let t = hop as f64 * 0.02;
            let rms = peak_rms * (-t / 0.25).exp();
            let e = (rms / peak_rms).powi(2);
            // Pitch rises as energy falls (k < 0), mimicking a user tightening the peg.
            let raw = 5.0 - 15.0 * e;
            let r = env.push(raw, rms, peak_rms);
            assert_eq!(
                r.asymptote_weight, 0.0,
                "tightening peg falsely triggered asymptote at hop {hop}"
            );
        }
    }
}
