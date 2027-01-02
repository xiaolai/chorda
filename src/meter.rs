//! Pluck-to-meter stabilization using a 2-state `PitchKalman` filter,
//! Schmitt-trigger confirmation hysteresis, confirmed-only late-decay hold,
//! and tuned latch state machine. Zero heap allocation on hot paths.

mod kalman;

use kalman::PitchKalman;

/// Maximum number of strings tracked by the tuned completion bitmask.
pub const MAX_METER_STRINGS: usize = 12;

/// Tunable parameters controlling meter feel and confirmation thresholds.
#[derive(Clone, Copy, Debug)]
pub struct MeterConfig {
    pub hop_dt_us: u64,
    pub in_tune_confirm_us: u64,
    pub unlatch_hysteresis_cents: f64,
    pub unlatch_hold_us: u64,
    pub confirm_stay_hysteresis_cents: f64,
    pub confirm_max_rate_cps: f64,
    pub stay_max_rate_cps: f64,
    pub chime_cooldown_us: u64,
    pub decay_freeze_min_hold_us: u64,
    pub decay_freeze_rms_ratio: f64,
    pub decay_unfreeze_rms_ratio: f64,
    pub decay_unfreeze_cents: f64,
    pub decay_unfreeze_gate_mult: f64,
    /// Duration (in microseconds) to ride through brief pick-attack `Identifying`
    /// gaps without dropping lock ballistics (default `80 ms`).
    pub transient_id_hold_us: u64,
    /// Pin `display_cents` to `0.0` (and `spread_cents` to `0.0`) while confirmed green.
    /// Defaults to `false` for honest sub-cent readout.
    pub pin_zero_when_confirmed: bool,
}

impl Default for MeterConfig {
    fn default() -> Self {
        Self {
            hop_dt_us: 20_000,
            in_tune_confirm_us: 140_000,
            unlatch_hysteresis_cents: 2.0,
            unlatch_hold_us: 400_000,
            confirm_stay_hysteresis_cents: 0.6,
            confirm_max_rate_cps: 16.0,
            stay_max_rate_cps: 28.0,
            chime_cooldown_us: 1_500_000,
            decay_freeze_min_hold_us: 400_000,
            decay_freeze_rms_ratio: 0.18,
            decay_unfreeze_rms_ratio: 0.45,
            decay_unfreeze_cents: 5.5,
            decay_unfreeze_gate_mult: 1.5,
            transient_id_hold_us: 80_000,
            pin_zero_when_confirmed: false,
        }
    }
}

/// Per-hop locked observation fed into [`DisplayMeter::update`].
#[derive(Clone, Copy, Debug)]
pub struct MeterInput {
    /// Optional tracker-smoothed cents relative to target (retained for compatibility).
    pub raw_cents: f64,
    /// Unsmoothed instantaneous cents from the raw spectrum (fed directly into `PitchKalman`).
    pub instant_cents: f64,
    pub rms: f64,
    pub tolerance_cents: f64,
    pub noise_gate_rms: f32,
    /// Spectral dominance confidence in `[0.0, 1.0]` used to scale Kalman `R_t`.
    pub confidence: f32,
    /// Harmonic-comb fit quality in `[0.0, 1.0]` used to scale Kalman `R_t`.
    pub harmonic_fit: f32,
    pub string_index: Option<usize>,
    pub string_count: usize,
    pub chromatic_midi: Option<i32>,
    pub acquired: bool,
}

/// Stabilized meter output emitted for each locked hop.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeterReading {
    pub display_cents: f64,
    pub spread_cents: f64,
    pub settled: bool,
    pub in_tune_confirmed: bool,
    pub in_tune_progress: f32,
    pub decay_frozen: bool,
    pub chime_triggered: bool,
    pub tuned_mask: u16,
}

/// Stateful, zero-allocation pluck-to-meter stabilizer shared across host apps.
#[derive(Clone, Copy, Debug)]
pub struct DisplayMeter {
    cfg: MeterConfig,
    kalman: PitchKalman,
    lock_peak_rms: f64,
    prev_rms: f64,
    lock_hold_us: u64,
    decay_frozen: bool,
    frozen_cents: f64,
    frozen_display_cents: f64,
    frozen_in_tune_confirmed: bool,
    in_tune_confirmed_hold: bool,
    prev_instant_cents: f64,
    prev_instant_valid: bool,
    away_streak: u8,
    in_tune_accum_us: u64,
    out_of_tune_accum_us: u64,
    chime_cooldown_rem_us: u64,
    tuned_mask: u16,
    active_string: Option<usize>,
    chromatic_note_midi: Option<i32>,
    transient_id_elapsed_us: u64,
    last_reading: Option<MeterReading>,
    has_active_lock: bool,
}

impl Default for DisplayMeter {
    fn default() -> Self {
        Self::new(MeterConfig::default())
    }
}

impl DisplayMeter {
    pub fn new(cfg: MeterConfig) -> Self {
        Self {
            cfg,
            kalman: PitchKalman::new(),
            lock_peak_rms: 0.0,
            prev_rms: 0.0,
            lock_hold_us: 0,
            decay_frozen: false,
            frozen_cents: 0.0,
            frozen_display_cents: 0.0,
            frozen_in_tune_confirmed: false,
            in_tune_confirmed_hold: false,
            prev_instant_cents: 0.0,
            prev_instant_valid: false,
            away_streak: 0,
            in_tune_accum_us: 0,
            out_of_tune_accum_us: 0,
            chime_cooldown_rem_us: 0,
            tuned_mask: 0,
            active_string: None,
            chromatic_note_midi: None,
            transient_id_elapsed_us: 0,
            last_reading: None,
            has_active_lock: false,
        }
    }

    pub fn config(&self) -> MeterConfig {
        self.cfg
    }

    pub fn set_pin_zero_when_confirmed(&mut self, pin: bool) {
        self.cfg.pin_zero_when_confirmed = pin;
    }

    pub fn set_hop_dt_us(&mut self, hop_dt_us: u64) {
        self.cfg.hop_dt_us = hop_dt_us.max(1);
    }

    pub fn has_active_lock(&self) -> bool {
        self.has_active_lock
    }

    /// Holds an already-confirmed green reading steady through self-chime playback;
    /// otherwise clears the active lock so the host emits `Muted`.
    pub fn on_chime_dominated(&mut self) -> Option<MeterReading> {
        if self.has_active_lock {
            if let Some(held) = self.last_reading.filter(|r| r.in_tune_confirmed) {
                return Some(MeterReading {
                    chime_triggered: false,
                    tuned_mask: self.tuned_mask,
                    ..held
                });
            }
        }
        self.clear_lock();
        None
    }

    /// Rides through brief pick-attack `Identifying` transients (`<= transient_id_hold_us`)
    /// without wiping ballistics or dropping `has_active_lock` gate hysteresis.
    pub fn on_identifying(&mut self) -> Option<MeterReading> {
        self.on_identifying_with_rms(self.prev_rms)
    }

    /// Same as [`Self::on_identifying`], but updates `prev_rms` (and `lock_peak_rms`)
    /// while unfrozen so a transient RMS swell during `Identifying` cannot leave a stale
    /// `prev_rms` that falsely triggers `rising_onset` and wipes Kalman state on re-lock.
    pub fn on_identifying_with_rms(&mut self, rms: f64) -> Option<MeterReading> {
        if self.has_active_lock && self.transient_id_elapsed_us < self.cfg.transient_id_hold_us {
            if let Some(mut held) = self.last_reading {
                self.transient_id_elapsed_us = self
                    .transient_id_elapsed_us
                    .saturating_add(self.cfg.hop_dt_us);
                if !self.decay_frozen && rms.is_finite() && rms >= 0.0 {
                    self.prev_rms = rms;
                    self.lock_peak_rms = self.lock_peak_rms.max(rms);
                }
                let keep_green = self.decay_frozen && self.frozen_in_tune_confirmed;
                held.chime_triggered = false;
                held.settled = self.decay_frozen;
                held.in_tune_confirmed = keep_green;
                held.in_tune_progress = if keep_green { 1.0 } else { 0.0 };
                if keep_green && (self.decay_frozen || self.cfg.pin_zero_when_confirmed) {
                    held.spread_cents = 0.0;
                }
                held.tuned_mask = self.tuned_mask;
                return Some(held);
            }
        }
        self.clear_lock();
        None
    }

    /// Advances the chime cooldown timer by one hop. Call once per hop even when unlocked.
    pub fn tick_hop(&mut self) {
        self.chime_cooldown_rem_us = self.chime_cooldown_rem_us.saturating_sub(self.cfg.hop_dt_us);
    }

    pub fn tuned_mask(&self) -> u16 {
        self.tuned_mask
    }

    pub fn clear_tuned_mask(&mut self) {
        self.tuned_mask = 0;
    }

    pub fn is_frozen(&self) -> bool {
        self.decay_frozen
    }

    pub fn frozen_cents(&self) -> f64 {
        self.frozen_cents
    }

    pub fn reset_ballistics(&mut self, peak_rms: f64) {
        self.kalman.reset();
        self.lock_peak_rms = peak_rms;
        self.prev_rms = peak_rms;
        self.decay_frozen = false;
        self.frozen_cents = 0.0;
        self.frozen_display_cents = 0.0;
        self.frozen_in_tune_confirmed = false;
        self.in_tune_confirmed_hold = false;
        self.prev_instant_cents = 0.0;
        self.prev_instant_valid = false;
        self.away_streak = 0;
    }

    /// Clears active lock ballistics while preserving `tuned_mask` and `chime_cooldown_rem_us`.
    pub fn clear_lock(&mut self) {
        self.lock_hold_us = 0;
        self.in_tune_accum_us = 0;
        self.out_of_tune_accum_us = 0;
        self.active_string = None;
        self.chromatic_note_midi = None;
        self.transient_id_elapsed_us = 0;
        self.last_reading = None;
        self.has_active_lock = false;
        self.reset_ballistics(0.0);
    }

    /// Full reset including `tuned_mask` and chime cooldown.
    pub fn reset_all(&mut self) {
        *self = Self::new(self.cfg);
    }

    /// Re-evaluates direction (`1=flat`, `2=sharp`, `3=in_tune`), display cents, and
    /// confirmation status when `tolerance_cents` changes while locked.
    pub fn recompute_tolerance(
        &mut self,
        raw_cents: f64,
        active_string: Option<usize>,
        settled: bool,
        tolerance_cents: f64,
    ) -> (u8, f64, bool) {
        let eff_c = if self.decay_frozen {
            self.frozen_cents
        } else {
            raw_cents
        };
        let dir = if eff_c.abs() <= tolerance_cents {
            3
        } else if eff_c < 0.0 {
            1
        } else {
            2
        };
        let is_latched = active_string
            .is_some_and(|i| i < MAX_METER_STRINGS && (self.tuned_mask & (1_u16 << i)) != 0);
        let confirmed = settled
            && (eff_c.abs() <= tolerance_cents
                || (is_latched
                    && eff_c.abs() <= tolerance_cents + self.cfg.unlatch_hysteresis_cents));
        self.in_tune_confirmed_hold = confirmed;
        let display_cents = if self.decay_frozen {
            self.frozen_in_tune_confirmed = confirmed;
            self.frozen_display_cents = if confirmed && self.cfg.pin_zero_when_confirmed {
                0.0
            } else {
                self.frozen_cents
            };
            self.frozen_display_cents
        } else if confirmed && self.cfg.pin_zero_when_confirmed {
            0.0
        } else {
            self.kalman.cents()
        };
        (dir, display_cents, confirmed)
    }

    /// Processes a single locked hop and returns the stabilized meter reading.
    pub fn update(&mut self, input: MeterInput) -> MeterReading {
        let dt_sec = self.cfg.hop_dt_us as f64 / 1_000_000.0;
        let tol = input.tolerance_cents;

        let had_active_lock = self.has_active_lock;
        let prev_rms_snap = self.prev_rms;
        let prev_disp_snap = self.last_reading.map(|r| r.display_cents);
        let rising_onset =
            had_active_lock && prev_rms_snap > 0.0 && input.rms > prev_rms_snap * 1.35;
        let same_as_prev_lock = had_active_lock
            && if input.chromatic_midi.is_some() {
                self.chromatic_note_midi == input.chromatic_midi
            } else {
                self.active_string.is_some() && self.active_string == input.string_index
            };
        let mut bounded_decay_hop = false;

        if input.acquired {
            let same_string = same_as_prev_lock;
            let falling_rms = had_active_lock && !rising_onset;
            if same_string && falling_rms && !self.decay_frozen {
                // Micro-reacquisition on the same decaying string: bound variance inflation
                // and gate outlier jumps instead of wiping Kalman state or teleporting display.
                self.kalman.inflate_covariance(2.5);
                bounded_decay_hop = true;
                self.in_tune_accum_us = self
                    .in_tune_accum_us
                    .saturating_sub(self.cfg.hop_dt_us.saturating_mul(2));
            } else {
                self.lock_hold_us = 0;
                self.in_tune_accum_us = 0;
                self.out_of_tune_accum_us = 0;
                self.active_string = input.string_index;
                self.chromatic_note_midi = input.chromatic_midi;
                self.reset_ballistics(input.rms);
            }
        } else if same_as_prev_lock && !rising_onset && !self.decay_frozen {
            bounded_decay_hop = true;
        } else if input.chromatic_midi.is_some() {
            if self.chromatic_note_midi != input.chromatic_midi {
                self.chromatic_note_midi = input.chromatic_midi;
                self.in_tune_accum_us = 0;
                self.reset_ballistics(input.rms);
            }
        } else if self.active_string.is_some() && self.active_string != input.string_index {
            self.active_string = input.string_index;
            self.in_tune_accum_us = 0;
            self.out_of_tune_accum_us = 0;
            self.reset_ballistics(input.rms);
        } else if self.active_string.is_none() {
            self.active_string = input.string_index;
        }

        self.lock_peak_rms = self.lock_peak_rms.max(input.rms);

        if self.decay_frozen {
            let repluck = self.lock_peak_rms > 0.0
                && input.rms >= self.lock_peak_rms * self.cfg.decay_unfreeze_rms_ratio;
            let peg_turn = (input.instant_cents - self.frozen_display_cents).abs()
                > self.cfg.decay_unfreeze_cents
                && input.rms > f64::from(input.noise_gate_rms) * self.cfg.decay_unfreeze_gate_mult;
            if repluck {
                self.reset_ballistics(input.rms);
                self.in_tune_accum_us = 0;
                self.out_of_tune_accum_us = 0;
            } else if peg_turn {
                self.decay_frozen = false;
                self.frozen_cents = 0.0;
                self.frozen_display_cents = 0.0;
                self.frozen_in_tune_confirmed = false;
                self.kalman.reset();
                self.in_tune_confirmed_hold = false;
                self.in_tune_accum_us = 0;
            }
        }

        self.lock_hold_us = self.lock_hold_us.saturating_add(self.cfg.hop_dt_us);

        if self.decay_frozen {
            let reading = MeterReading {
                display_cents: self.frozen_display_cents,
                spread_cents: 0.0,
                settled: true,
                in_tune_confirmed: self.frozen_in_tune_confirmed,
                in_tune_progress: if self.frozen_in_tune_confirmed {
                    1.0
                } else {
                    0.0
                },
                decay_frozen: true,
                chime_triggered: false,
                tuned_mask: self.tuned_mask,
            };
            self.transient_id_elapsed_us = 0;
            self.has_active_lock = true;
            self.prev_rms = input.rms;
            self.last_reading = Some(reading);
            return reading;
        }

        // Track monotonic outward departure on raw instant_cents so a fast peg
        // turn blocks latch/chime immediately while alternating beating stays unaffected.
        let instant_abs = input.instant_cents.abs();
        if self.prev_instant_valid {
            let moved_away = input.instant_cents.signum() == self.prev_instant_cents.signum()
                || self.prev_instant_cents.abs() < 0.1;
            if moved_away && instant_abs > self.prev_instant_cents.abs() + 0.25 {
                self.away_streak = self.away_streak.saturating_add(1);
            } else {
                self.away_streak = 0;
            }
        } else {
            self.away_streak = 0;
        }
        self.prev_instant_cents = input.instant_cents;
        self.prev_instant_valid = true;
        let instant_ramping_out =
            self.away_streak >= 3 || (self.away_streak >= 2 && instant_abs > tol);

        // Feed unsmoothed instant_cents directly into PitchKalman so upstream smoothing
        // never conceals peg turns or delays step response. On non-rising same-string
        // hops, bound single-hop innovation/slew so decaying noise spikes cannot teleport.
        let decay_max_step = (18.0 * (dt_sec / 0.01)).clamp(15.0, 20.0);
        let z_obs = if bounded_decay_hop {
            if let Some(prev_d) = prev_disp_snap {
                input
                    .instant_cents
                    .clamp(prev_d - decay_max_step, prev_d + decay_max_step)
            } else {
                input.instant_cents
            }
        } else {
            input.instant_cents
        };
        let mut k = self.kalman.update(
            z_obs,
            input.rms,
            input.noise_gate_rms,
            input.confidence,
            input.harmonic_fit,
            dt_sec,
        );
        if bounded_decay_hop {
            if let Some(prev_d) = prev_disp_snap {
                k.cents = self.kalman.clamp_step(prev_d, decay_max_step);
            }
        }
        let c = k.cents;
        let rate = k.velocity_cps.abs();
        let std_dev = k.std_dev_cents;

        let settled = k.ready
            && !instant_ramping_out
            && rate <= self.cfg.confirm_max_rate_cps
            && std_dev <= tol.max(1.5);
        let in_zone_steady = settled && c.abs() <= tol;

        let is_chromatic = input.chromatic_midi.is_some();
        let valid_string_bit = if !is_chromatic {
            input
                .string_index
                .filter(|&i| i < input.string_count && i < MAX_METER_STRINGS)
                .map(|i| 1_u16 << i)
        } else {
            None
        };
        let mut is_latched = valid_string_bit.is_some_and(|bit| (self.tuned_mask & bit) != 0);
        // Keep visual green stay tight to tol + confirm_stay_hysteresis_cents so
        // honest sub-cent readout never shows green far outside tolerance, while
        // tuned_mask retains the wider unlatch_hysteresis_cents latch band.
        let stay_margin = self.cfg.confirm_stay_hysteresis_cents;
        let reconfirm_us = (self.cfg.in_tune_confirm_us / 2).max(40_000);
        let required_confirm_us = if is_latched {
            reconfirm_us
        } else {
            self.cfg.in_tune_confirm_us
        };

        let confirmed = if !self.in_tune_confirmed_hold {
            if in_zone_steady {
                self.in_tune_accum_us = self
                    .in_tune_accum_us
                    .saturating_add(self.cfg.hop_dt_us)
                    .min(self.cfg.in_tune_confirm_us);
            } else {
                // Leaky decay (-2 * dt) prevents brief shimmer from cliff-resetting dwell.
                self.in_tune_accum_us = self
                    .in_tune_accum_us
                    .saturating_sub(self.cfg.hop_dt_us.saturating_mul(2));
            }
            in_zone_steady && self.in_tune_accum_us >= required_confirm_us
        } else {
            let stay_ok = !instant_ramping_out
                && c.abs() <= tol + stay_margin
                && rate <= self.cfg.stay_max_rate_cps;
            if !stay_ok {
                self.in_tune_accum_us = 0;
            } else if in_zone_steady {
                self.in_tune_accum_us = self
                    .in_tune_accum_us
                    .saturating_add(self.cfg.hop_dt_us)
                    .min(self.cfg.in_tune_confirm_us);
            }
            stay_ok
        };
        self.in_tune_confirmed_hold = confirmed;

        let mut chime_triggered = false;
        if let Some(bit) = valid_string_bit {
            if !is_latched {
                self.out_of_tune_accum_us = 0;
                if in_zone_steady && self.in_tune_accum_us >= self.cfg.in_tune_confirm_us {
                    self.tuned_mask |= bit;
                    is_latched = true;
                    if self.chime_cooldown_rem_us == 0 {
                        chime_triggered = true;
                        self.chime_cooldown_rem_us = self.cfg.chime_cooldown_us;
                    }
                }
            } else if settled
                && c.abs() > tol + self.cfg.unlatch_hysteresis_cents
                && input.confidence >= 0.55
                && input.harmonic_fit >= 0.45
                && input.rms > f64::from(input.noise_gate_rms) * 2.0
            {
                self.out_of_tune_accum_us =
                    self.out_of_tune_accum_us.saturating_add(self.cfg.hop_dt_us);
                if self.out_of_tune_accum_us >= self.cfg.unlatch_hold_us {
                    self.tuned_mask &= !bit;
                    is_latched = false;
                    self.out_of_tune_accum_us = 0;
                }
            } else {
                self.out_of_tune_accum_us = 0;
            }
        }

        let display_cents = if confirmed && self.cfg.pin_zero_when_confirmed {
            0.0
        } else {
            c
        };
        let in_tune_progress = if confirmed {
            1.0
        } else {
            (self.in_tune_accum_us as f32 / required_confirm_us.max(1) as f32).clamp(0.0, 1.0)
        };

        // Confirmed-only late-decay freeze: never freeze an out-of-tune reading.
        if confirmed
            && (is_latched || self.in_tune_accum_us >= self.cfg.in_tune_confirm_us)
            && settled
            && self.lock_hold_us >= self.cfg.decay_freeze_min_hold_us
            && self.lock_peak_rms > 0.0
            && input.rms < self.lock_peak_rms * self.cfg.decay_freeze_rms_ratio
        {
            self.decay_frozen = true;
            self.frozen_cents = c;
            self.frozen_display_cents = display_cents;
            self.frozen_in_tune_confirmed = true;
        }

        let spread_cents = if self.decay_frozen || (confirmed && self.cfg.pin_zero_when_confirmed) {
            0.0
        } else {
            k.spread_cents
        };
        let reading = MeterReading {
            display_cents,
            spread_cents,
            settled,
            in_tune_confirmed: confirmed,
            in_tune_progress,
            decay_frozen: self.decay_frozen,
            chime_triggered,
            tuned_mask: self.tuned_mask,
        };
        self.transient_id_elapsed_us = 0;
        self.has_active_lock = true;
        self.prev_rms = input.rms;
        self.last_reading = Some(reading);
        reading
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inp(raw_cents: f64, rms: f64, tol: f64, acquired: bool) -> MeterInput {
        MeterInput {
            raw_cents,
            instant_cents: raw_cents,
            rms,
            tolerance_cents: tol,
            noise_gate_rms: 0.0022,
            confidence: 0.85,
            harmonic_fit: 1.0,
            string_index: Some(4),
            string_count: 6,
            chromatic_midi: None,
            acquired,
        }
    }

    #[test]
    fn codex_p1_peg_turn_ramp_never_latches_or_chimes() {
        let mut meter = DisplayMeter::default();
        // 6 hops at 0c (120 ms < 140 ms dwell), then rising +0.6c/hop (+30 cps > 16 cps).
        for i in 0..6 {
            let r = meter.update(inp(0.0, 0.12, 3.0, i == 0));
            assert!(!r.chime_triggered, "hop {i} chimed too early");
            assert_eq!(r.tuned_mask, 0, "hop {i} latched too early");
        }
        for step in 1..=7 {
            let raw = 0.6 * step as f64;
            let r = meter.update(inp(raw, 0.12, 3.0, false));
            assert!(!r.chime_triggered, "step {step} (raw={raw:+.1}c) falsely chimed!");
            assert_eq!(r.tuned_mask, 0, "step {step} (raw={raw:+.1}c) falsely latched!");
            if raw > 3.0 {
                assert!(
                    !r.in_tune_confirmed,
                    "step {step} (raw={raw:+.1}c) stayed confirmed while ramping outside tol"
                );
            }
        }
    }

    #[test]
    fn shimmer_inside_tolerance_confirms_with_honest_cents_and_freezes_only_confirmed() {
        let mut meter = DisplayMeter::default();
        let mut saw_confirmed = false;
        let mut drops = 0usize;
        for hop in 0..30 {
            let c = if hop % 2 == 0 { 0.4 } else { -0.4 };
            let r = meter.update(inp(c, 0.05, 2.0, hop == 0));
            if r.in_tune_confirmed {
                saw_confirmed = true;
            } else if saw_confirmed {
                drops += 1;
            }
        }
        assert!(saw_confirmed, "expected ±0.4c shimmer to confirm");
        assert_eq!(drops, 0, "confirmation must not strobe during ±0.4c shimmer");
        assert_ne!(meter.tuned_mask() & (1 << 4), 0, "expected string 4 latched");

        // Confirmed quiet decay freezes honestly.
        let r_freeze = meter.update(inp(0.2, 0.005, 2.0, false));
        assert!(r_freeze.decay_frozen);
        assert!(r_freeze.display_cents.abs() < 0.5);

        // Out-of-tune reading NEVER freezes even at quiet rms.
        meter.clear_lock();
        for hop in 0..30 {
            let r = meter.update(inp(-6.0, 0.12, 3.0, hop == 0));
            assert!(!r.in_tune_confirmed);
        }
        let r_out = meter.update(inp(-6.0, 0.01, 3.0, false));
        assert!(!r_out.decay_frozen, "out-of-tune reading must never freeze");
    }

    #[test]
    fn pin_zero_defaults_false_and_can_be_toggled() {
        let mut meter = DisplayMeter::default();
        assert!(!meter.config().pin_zero_when_confirmed);
        let mut confirmed = None;
        for hop in 0..20 {
            let r = meter.update(inp(1.8, 0.08, 3.0, hop == 0));
            if hop < 6 {
                assert!(!r.in_tune_confirmed, "hop {hop} flashed green before 140ms dwell");
            }
            if r.in_tune_confirmed {
                confirmed = Some(r);
                assert!(
                    (r.display_cents - 1.8).abs() < 0.25,
                    "expected honest ~+1.8c readout when pin_zero=false, got {}",
                    r.display_cents
                );
            }
        }
        assert!(confirmed.is_some());

        meter.set_pin_zero_when_confirmed(true);
        let pinned = meter.update(inp(1.8, 0.08, 3.0, false));
        assert!(pinned.in_tune_confirmed);
        assert_eq!(pinned.display_cents, 0.0);
        assert_eq!(pinned.spread_cents, 0.0);
    }

    #[test]
    fn tightening_tolerance_while_frozen_restores_physical_cents() {
        let mut meter = DisplayMeter::new(MeterConfig {
            pin_zero_when_confirmed: true,
            ..Default::default()
        });
        for hop in 0..30 {
            meter.update(inp(4.5, 0.12, 5.0, hop == 0));
        }
        let rf = meter.update(inp(4.5, 0.01, 5.0, false));
        assert!(rf.decay_frozen);
        assert!(rf.in_tune_confirmed);
        assert_eq!(rf.display_cents, 0.0);

        let (dir, disp, confirmed) = meter.recompute_tolerance(4.5, Some(4), true, 2.0);
        assert_eq!(dir, 2);
        assert!(!confirmed);
        assert!((disp - 4.5).abs() < 0.05);
    }

    #[test]
    fn instant_fft_beating_noise_confirms_and_stays_confirmed() {
        let mut meter = DisplayMeter::default();
        let mut confirmed_count = 0usize;
        for hop in 0..25 {
            let instant = if hop % 2 == 1 { 3.5 } else { 0.8 };
            let r = meter.update(MeterInput {
                raw_cents: 1.7,
                instant_cents: instant,
                rms: 0.08,
                tolerance_cents: 3.0,
                noise_gate_rms: 0.0018,
                confidence: 0.8,
                harmonic_fit: 1.0,
                string_index: Some(1),
                string_count: 6,
                chromatic_midi: None,
                acquired: hop == 0,
            });
            if r.in_tune_confirmed {
                confirmed_count += 1;
            }
        }
        assert!(
            confirmed_count >= 5,
            "expected settled beating near +2.1c to confirm, got {confirmed_count}"
        );
        // Once confirmed near 0c, a zero-crossing shimmer (+0.40 -> -0.64) must stay green
        // so an arriving self-chime never rips the lock to muted.
        let mut meter2 = DisplayMeter::default();
        for hop in 0..12 {
            meter2.update(inp(0.40, 0.08, 3.0, hop == 0));
        }
        let r1 = meter2.update(inp(0.40, 0.08, 3.0, false));
        let r2 = meter2.update(inp(-0.64, 0.08, 3.0, false));
        assert!(r1.in_tune_confirmed && r2.in_tune_confirmed);
    }

    #[test]
    fn transient_hold_adapts_to_80ms_at_10ms_and_20ms_hops() {
        for hop_dt_us in [10_000_u64, 20_000] {
            let mut meter = DisplayMeter::new(MeterConfig {
                hop_dt_us,
                ..Default::default()
            });
            for h in 0..4 {
                meter.update(inp(0.0, 0.08, 3.0, h == 0));
            }
            let max_hops = (80_000 / hop_dt_us) as usize;
            for h in 0..max_hops {
                assert!(
                    meter.on_identifying().is_some(),
                    "hop_dt_us={hop_dt_us} dropped early at hop {h}"
                );
            }
            assert!(
                meter.on_identifying().is_none(),
                "hop_dt_us={hop_dt_us} failed to expire after 80ms"
            );
        }
    }

    #[test]
    fn same_string_falling_rms_reacq_inflates_covariance_instead_of_resetting() {
        let mut meter = DisplayMeter::new(MeterConfig {
            hop_dt_us: 10_000,
            ..Default::default()
        });
        for h in 0..25 {
            meter.update(inp(0.5, 0.08, 3.0, h == 0));
        }
        assert!(meter.update(inp(0.5, 0.06, 3.0, false)).in_tune_confirmed);
        let r = meter.update(inp(0.6, 0.05, 3.0, true));
        assert!(r.in_tune_progress > 0.5, "expected dwell preserved on falling-RMS reacq, got {}", r.in_tune_progress);
    }

    #[test]
    fn decaying_same_string_spike_is_slew_clamped_and_unlatch_requires_400ms_quality() {
        let mut meter = DisplayMeter::new(MeterConfig {
            hop_dt_us: 10_000,
            ..Default::default()
        });
        // Latch string 4 near 0c at steady RMS.
        for h in 0..30 {
            meter.update(inp(0.0, 0.06, 3.0, h == 0));
        }
        assert_ne!(meter.tuned_mask() & (1 << 4), 0);

        // Decaying spike (+130c) must NOT teleport > 18c in a single 10 ms hop.
        let jumped = meter.update(MeterInput {
            raw_cents: 130.0,
            instant_cents: 130.0,
            rms: 0.05,
            tolerance_cents: 3.0,
            noise_gate_rms: 0.0018,
            confidence: 0.85,
            harmonic_fit: 0.9,
            string_index: Some(4),
            string_count: 6,
            chromatic_midi: None,
            acquired: true,
        });
        assert!(
            jumped.display_cents <= 18.01,
            "decaying reacq teleported to {}c (> 18c)",
            jumped.display_cents
        );

        // Low harmonic_fit (0.30 < 0.45) or low confidence (0.40 < 0.55) or low rms (0.003 <= 2*0.0018)
        // must NEVER clear the latched bit even across 600 ms.
        for (conf, fit, rms) in [(0.85, 0.30, 0.05), (0.40, 0.90, 0.05), (0.85, 0.90, 0.003)] {
            let mut m = DisplayMeter::new(MeterConfig {
                hop_dt_us: 10_000,
                ..Default::default()
            });
            for h in 0..30 {
                m.update(inp(0.0, 0.06, 3.0, h == 0));
            }
            for _ in 0..60 {
                m.update(MeterInput {
                    raw_cents: 12.0,
                    instant_cents: 12.0,
                    rms,
                    tolerance_cents: 3.0,
                    noise_gate_rms: 0.0018,
                    confidence: conf,
                    harmonic_fit: fit,
                    string_index: Some(4),
                    string_count: 6,
                    chromatic_midi: None,
                    acquired: false,
                });
            }
            assert_ne!(
                m.tuned_mask() & (1 << 4),
                0,
                "unlatched despite conf={conf} fit={fit} rms={rms}"
            );
        }

        // Sustained high-confidence/high-fit/settled +12c at rms=0.05 unlatches after >= 400 ms.
        let mut m2 = DisplayMeter::new(MeterConfig {
            hop_dt_us: 10_000,
            ..Default::default()
        });
        for h in 0..30 {
            m2.update(inp(0.0, 0.06, 3.0, h == 0));
        }
        let mut unlatched_at = None;
        for h in 1..=70 {
            let r = m2.update(MeterInput {
                raw_cents: 12.0,
                instant_cents: 12.0,
                rms: 0.05,
                tolerance_cents: 3.0,
                noise_gate_rms: 0.0018,
                confidence: 0.85,
                harmonic_fit: 0.90,
                string_index: Some(4),
                string_count: 6,
                chromatic_midi: None,
                acquired: false,
            });
            if (r.tuned_mask & (1 << 4)) == 0 && unlatched_at.is_none() {
                unlatched_at = Some(h * 10);
            }
        }
        let ms = unlatched_at.expect("expected sustained clean detune to unlatch");
        assert!(ms >= 400, "unlatched too early at {ms} ms (< 400 ms)");
    }

    #[test]
    fn on_identifying_with_rms_prevents_stale_rising_onset_teleport() {
        let mut meter = DisplayMeter::new(MeterConfig {
            hop_dt_us: 10_000,
            ..Default::default()
        });
        for _ in 0..10 {
            meter.update(inp(5.0, 0.005, 3.0, false));
        }
        // RMS swells and begins decaying across 60 ms of Identifying ride-through.
        for rms in [0.007, 0.009, 0.011, 0.012, 0.0118, 0.0108] {
            assert!(meter.on_identifying_with_rms(rms).is_some());
        }
        // Same-string reacquisition on falling RMS (0.0092 <= 0.0108 * 1.35) must stay clamped.
        let r = meter.update(inp(36.3, 0.0092, 3.0, true));
        assert!(
            (r.display_cents - 5.0).abs() <= 18.5,
            "expected slew-clamped reacquisition, got {}",
            r.display_cents
        );
    }
}
