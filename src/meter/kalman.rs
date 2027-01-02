//! Two-state constant-velocity Pitch Kalman filter (`[cents, velocity_cps]`)
//! with physics-derived measurement variance `R_t`, Mahalanobis NIS adaptive
//! process variance `Q_v`, and principled uncertainty `spread_cents`.
//! Zero heap allocation.

const VEL_DECAY_TAU_S: f64 = 0.20;
const BASE_ACCEL_Q: f64 = 14.0;
const POS_FLOOR_Q: f64 = 0.03;
const NIS_MANEUVER_THRESH: f64 = 4.0;
const Q_SCALE_MAX: f64 = 800.0;
const INNOV_EMA_TAU_S: f64 = 0.08;
const SPREAD_MAX_CENTS: f64 = 25.0;

/// Per-hop state estimate emitted by [`PitchKalman::update`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct KalmanReading {
    pub cents: f64,
    pub velocity_cps: f64,
    pub std_dev_cents: f64,
    pub spread_cents: f64,
    pub ready: bool,
}

/// Zero-allocation 2-state `[c, v]` Kalman filter operating directly on raw `instant_cents`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PitchKalman {
    c: f64,
    v: f64,
    p00: f64,
    p01: f64,
    p11: f64,
    q_scale: f64,
    high_nis_streak: u8,
    prev_innov_sign: f64,
    innov_ema: f64,
    hops: u32,
    init: bool,
}

impl Default for PitchKalman {
    fn default() -> Self {
        Self::new()
    }
}

impl PitchKalman {
    pub(crate) const fn new() -> Self {
        Self {
            c: 0.0,
            v: 0.0,
            p00: 16.0,
            p01: 0.0,
            p11: 64.0,
            q_scale: 1.0,
            high_nis_streak: 0,
            prev_innov_sign: 0.0,
            innov_ema: 0.0,
            hops: 0,
            init: false,
        }
    }

    pub(crate) fn reset(&mut self) {
        *self = Self::new();
    }

    /// Inflates position covariance (`p00 += delta_var`) without wiping state
    /// (used for same-string falling-RMS micro-reacquisitions).
    pub(crate) fn inflate_covariance(&mut self, delta_var: f64) {
        if delta_var.is_finite() && delta_var > 0.0 {
            self.p00 = (self.p00 + delta_var).min(625.0);
        }
    }

    pub(crate) fn cents(&self) -> f64 {
        self.c
    }

    /// Clamps the filter's position estimate within `prev ± max_step` (zeroing
    /// velocity if clamped) to prevent noisy decaying hops from teleporting display cents.
    pub(crate) fn clamp_step(&mut self, prev: f64, max_step: f64) -> f64 {
        if !prev.is_finite() || !max_step.is_finite() || max_step <= 0.0 {
            return self.c;
        }
        let lo = prev - max_step;
        let hi = prev + max_step;
        if self.c < lo {
            self.c = lo;
            self.v = 0.0;
        } else if self.c > hi {
            self.c = hi;
            self.v = 0.0;
        }
        self.c
    }

    /// Updates the filter with one raw `instant_cents` observation and returns
    /// smoothed pitch, rate (`cents/s`), posterior std-dev, and `spread_cents`.
    pub(crate) fn update(
        &mut self,
        z: f64,
        rms: f64,
        noise_gate_rms: f32,
        confidence: f32,
        harmonic_fit: f32,
        dt_sec: f64,
    ) -> KalmanReading {
        if !z.is_finite() {
            return KalmanReading {
                cents: self.c,
                velocity_cps: self.v,
                std_dev_cents: self.p00.max(0.0).sqrt(),
                spread_cents: (self.p00.max(0.0).sqrt() + 0.5 * self.innov_ema)
                    .clamp(0.0, SPREAD_MAX_CENTS),
                ready: self.hops >= 4,
            };
        }

        let dt = dt_sec.max(1e-4);
        let r_t = measurement_variance(rms, noise_gate_rms, confidence, harmonic_fit);

        if !self.init {
            self.c = z;
            self.v = 0.0;
            self.p00 = r_t.max(1.0);
            self.p01 = 0.0;
            self.p11 = 49.0;
            self.q_scale = 1.0;
            self.high_nis_streak = 0;
            self.prev_innov_sign = 0.0;
            self.innov_ema = 0.0;
            self.hops = 1;
            self.init = true;
            let sd = self.p00.sqrt();
            return KalmanReading {
                cents: self.c,
                velocity_cps: 0.0,
                std_dev_cents: sd,
                spread_cents: sd.clamp(0.0, SPREAD_MAX_CENTS),
                ready: false,
            };
        }

        // Prediction step with gently damped constant-velocity transition.
        let rho = (-dt / VEL_DECAY_TAU_S).exp();
        let c_pred = self.c + self.v * dt;
        let v_pred = rho * self.v;

        let innov = z - c_pred;
        // Estimate preliminary innovation covariance for Mahalanobis NIS adaptation.
        let q_a_base = BASE_ACCEL_Q * self.q_scale;
        let q00_b = q_a_base * (dt * dt * dt / 3.0) + POS_FLOOR_Q * dt;
        let q01_b = q_a_base * (dt * dt / 2.0);
        let q11_b = q_a_base * dt;

        let mut p00_p = self.p00 + 2.0 * dt * self.p01 + dt * dt * self.p11 + q00_b;
        let p01_p = rho * (self.p01 + dt * self.p11) + q01_b;
        let mut p11_p = rho * rho * self.p11 + q11_b;

        let s_base = (p00_p + r_t).max(1e-9);
        let nis = (innov * innov) / s_base;
        let sign = if innov > 0.0 {
            1.0
        } else if innov < 0.0 {
            -1.0
        } else {
            0.0
        };
        if nis > NIS_MANEUVER_THRESH {
            // Only count consecutive SAME-sign innovations as a maneuver so
            // alternating beating jitter (+1.3c, -1.3c) never triggers Q boost.
            if sign != 0.0 && sign == self.prev_innov_sign {
                self.high_nis_streak = self.high_nis_streak.saturating_add(1);
            } else {
                self.high_nis_streak = 1;
            }
            self.prev_innov_sign = sign;
        } else {
            self.high_nis_streak = 0;
            self.prev_innov_sign = 0.0;
        }

        // Adaptive Q_v with 2-hop persistence: single-hop outlier spikes are
        // Huber-attenuated while sustained maneuvers (steps / peg turns) unlock
        // rapid tracking via direct position/velocity covariance boost (avoiding
        // dt^3/3 sluggishness at 10 ms hops).
        let mut r_eff = r_t;
        if self.high_nis_streak >= 3 {
            let maneuver = (nis / NIS_MANEUVER_THRESH).clamp(1.0, 12.0);
            let boost = (nis.min(200.0) * 14.0).clamp(15.0, Q_SCALE_MAX);
            self.q_scale = boost.max(self.q_scale * 0.9);
            p00_p += 0.20 * maneuver;
            p11_p += 250.0 * maneuver * dt;
        } else if self.high_nis_streak == 1 && nis > 25.0 {
            // Single isolated >5-sigma outlier spike: inflate effective R_t (Student-t / Huber weight).
            r_eff = r_t * (nis / 4.0);
        } else if nis <= 2.5 {
            self.q_scale = (self.q_scale * 0.70 + 0.30).max(1.0);
        }

        // Measurement update.
        let s = (p00_p + r_eff).max(1e-9);
        let k0 = p00_p / s;
        let k1 = p01_p / s;

        self.c = c_pred + k0 * innov;
        self.v = (v_pred + k1 * innov).clamp(-600.0, 600.0);

        // Joseph-safe symmetric covariance clamp.
        self.p00 = ((1.0 - k0) * p00_p).clamp(1e-4, 625.0);
        self.p01 = (1.0 - k0) * p01_p;
        self.p11 = (p11_p - k1 * p01_p).clamp(1e-2, 40_000.0);

        let alpha_innov = 1.0 - (-dt / INNOV_EMA_TAU_S).exp();
        self.innov_ema += alpha_innov * (innov.abs() - self.innov_ema);
        self.hops = self.hops.saturating_add(1);

        let std_dev_cents = self.p00.sqrt();
        let spread_cents = (std_dev_cents + 0.5 * self.innov_ema).clamp(0.0, SPREAD_MAX_CENTS);
        KalmanReading {
            cents: self.c,
            velocity_cps: self.v,
            std_dev_cents,
            spread_cents,
            ready: self.hops >= 4,
        }
    }
}

/// Physics-derived measurement variance `R_t` in `cents^2`.
#[inline]
fn measurement_variance(rms: f64, noise_gate_rms: f32, confidence: f32, harmonic_fit: f32) -> f64 {
    let gate = f64::from(noise_gate_rms).max(1e-6);
    let snr = (rms.max(0.0) / gate).max(1.0);
    let snr_var = (2.5 / snr).powi(2);
    let conf = f64::from(confidence).clamp(0.10, 1.0);
    let fit = f64::from(harmonic_fit).clamp(0.25, 1.0);
    // Use `fit` linearly (not squared) because `score_harmonic_comb`'s 28x penalty
    // reduces clean multi-harmonic tones with tiny window sidelobes to ~0.40–0.80.
    ((0.18 + snr_var) / (conf * conf * fit)).clamp(0.18, 100.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_response_2c_and_15c_reaches_90pct_within_120ms() {
        for step in [2.0_f64, 15.0] {
            let mut k = PitchKalman::new();
            for _ in 0..30 {
                k.update(0.0, 0.08, 0.0018, 0.9, 1.0, 0.01);
            }
            let mut t_90_ms = None;
            for hop in 1..=20 {
                let r = k.update(step, 0.08, 0.0018, 0.9, 1.0, 0.01);
                if t_90_ms.is_none() && r.cents >= 0.9 * step {
                    t_90_ms = Some(hop * 10);
                }
            }
            let ms = t_90_ms.expect("expected to reach 90% of step");
            assert!(ms <= 120, "step +{step}c 90% took {ms} ms (> 120 ms)");
        }
    }

    #[test]
    fn single_outlier_spike_is_attenuated_and_recovers() {
        let mut k = PitchKalman::new();
        for _ in 0..20 {
            k.update(-4.0, 0.08, 0.0018, 0.85, 1.0, 0.02);
        }
        let spiked = k.update(18.0, 0.08, 0.0018, 0.85, 1.0, 0.02);
        assert!(
            spiked.cents < 6.0,
            "single spike moved Kalman too far: {}",
            spiked.cents
        );
        let after = k.update(-4.0, 0.08, 0.0018, 0.85, 1.0, 0.02);
        assert!(
            (after.cents - (-4.0)).abs() < 3.0,
            "failed to recover cleanly after spike: {}",
            after.cents
        );
    }

    #[test]
    fn covariance_inflation_speeds_post_reacq_convergence() {
        let mut k = PitchKalman::new();
        for _ in 0..20 {
            k.update(0.0, 0.08, 0.0018, 0.8, 1.0, 0.01);
        }
        let before_sd = k.p00.sqrt();
        k.inflate_covariance(9.0);
        let after_sd = k.p00.sqrt();
        assert!(after_sd > before_sd + 2.0);
        let moved = k.update(3.0, 0.06, 0.0018, 0.8, 1.0, 0.01);
        assert!(moved.cents > 2.5, "inflated covariance should track new pitch fast: {}", moved.cents);
    }
}
