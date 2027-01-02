//! Pluck-to-meter stabilization, damping, deadband detent, Schmitt-trigger
//! confirmation hysteresis, confirmed-only late-decay hold, and tuned latch
//! state machine. Zero heap allocation on hot paths.

mod envelope;

use envelope::PitchEnvelope;

/// Maximum number of strings tracked by the tuned completion bitmask.
pub const MAX_METER_STRINGS: usize = 12;
const STABILITY_RING_CAP: usize = 8;
const STABILITY_MIN_LEN: usize = 4;

/// Tunable parameters controlling meter feel and confirmation thresholds.
#[derive(Clone, Copy, Debug)]
pub struct MeterConfig {
    pub hop_dt_us: u64,
    pub in_tune_confirm_us: u64,
    pub unlatch_hysteresis_cents: f64,
    pub unlatch_hold_us: u64,
    pub confirm_stay_hysteresis_cents: f64,
    pub confirm_stay_max_step_cents: f64,
    pub chime_cooldown_us: u64,
    pub stability_max_slope_cps: f64,
    pub stability_max_recent_slope_cps: f64,
    pub stability_max_step_cps: f64,
    pub one_euro_min_cutoff: f64,
    pub one_euro_beta: f64,
    pub one_euro_d_cutoff: f64,
    pub detent_step: f64,
    pub detent_accum_us: u64,
    pub decay_freeze_min_hold_us: u64,
    pub decay_freeze_rms_ratio: f64,
    pub decay_unfreeze_rms_ratio: f64,
    pub decay_unfreeze_cents: f64,
    pub decay_unfreeze_gate_mult: f64,
    pub transient_id_hold_hops: u8,
}

impl Default for MeterConfig {
    fn default() -> Self {
        Self {
            hop_dt_us: 20_000,
            in_tune_confirm_us: 200_000,
            unlatch_hysteresis_cents: 2.0,
            unlatch_hold_us: 220_000,
            confirm_stay_hysteresis_cents: 0.6,
            confirm_stay_max_step_cents: 2.0,
            chime_cooldown_us: 1_500_000,
            stability_max_slope_cps: 16.0,
            stability_max_recent_slope_cps: 18.0,
            stability_max_step_cps: 65.0,
            one_euro_min_cutoff: 0.75,
            one_euro_beta: 0.06,
            one_euro_d_cutoff: 1.0,
            detent_step: 0.25,
            detent_accum_us: 80_000,
            decay_freeze_min_hold_us: 400_000,
            decay_freeze_rms_ratio: 0.18,
            decay_unfreeze_rms_ratio: 0.45,
            decay_unfreeze_cents: 5.5,
            decay_unfreeze_gate_mult: 1.5,
            transient_id_hold_hops: 4,
        }
    }
}

/// Per-hop locked observation fed into [`DisplayMeter::update`].
#[derive(Clone, Copy, Debug)]
pub struct MeterInput {
    /// Display/smoothed cents relative to target (used for One-Euro needle & frozen readout).
    pub raw_cents: f64,
    /// Unsmoothed instantaneous cents from the raw spectrum (used for settlement, peg-turn
    /// rejection, and latch/chime accumulation so upstream tracker smoothing cannot mask ramps).
    pub instant_cents: f64,
    pub rms: f64,
    pub tolerance_cents: f64,
    pub noise_gate_rms: f32,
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

#[inline]
fn smoothing_alpha(cutoff_hz: f64, dt: f64) -> f64 {
    let tau = 1.0 / (2.0 * std::f64::consts::PI * cutoff_hz);
    1.0 / (1.0 + tau / dt)
}

/// Stateful, zero-allocation pluck-to-meter stabilizer shared across host apps.
#[derive(Clone, Copy, Debug)]
pub struct DisplayMeter {
    cfg: MeterConfig,
    cents_ring: [f64; STABILITY_RING_CAP],
    cents_ring_len: usize,
    cents_ring_pos: usize,
    oe_x: f64,
    oe_dx: f64,
    oe_init: bool,
    disp_oe_x: f64,
    disp_oe_dx: f64,
    disp_oe_init: bool,
    envelope: PitchEnvelope,
    detent_weight: f64,
    lock_peak_rms: f64,
    lock_hold_us: u64,
    decay_frozen: bool,
    frozen_cents: f64,
    frozen_display_cents: f64,
    frozen_in_tune_confirmed: bool,
    in_tune_confirmed_hold: bool,
    last_step_abs: f64,
    last_recent_drift_cps: f64,
    prev_instant_cents: f64,
    prev_instant_valid: bool,
    away_streak: u8,
    in_tune_accum_us: u64,
    out_of_tune_accum_us: u64,
    chime_cooldown_rem_us: u64,
    tuned_mask: u16,
    active_string: Option<usize>,
    chromatic_note_midi: Option<i32>,
    transient_id_hops: u8,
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
            cents_ring: [0.0; STABILITY_RING_CAP],
            cents_ring_len: 0,
            cents_ring_pos: 0,
            oe_x: 0.0,
            oe_dx: 0.0,
            oe_init: false,
            disp_oe_x: 0.0,
            disp_oe_dx: 0.0,
            disp_oe_init: false,
            envelope: PitchEnvelope::new(),
            detent_weight: 0.0,
            lock_peak_rms: 0.0,
            lock_hold_us: 0,
            decay_frozen: false,
            frozen_cents: 0.0,
            frozen_display_cents: 0.0,
            frozen_in_tune_confirmed: false,
            in_tune_confirmed_hold: false,
            last_step_abs: 0.0,
            last_recent_drift_cps: 0.0,
            prev_instant_cents: 0.0,
            prev_instant_valid: false,
            away_streak: 0,
            in_tune_accum_us: 0,
            out_of_tune_accum_us: 0,
            chime_cooldown_rem_us: 0,
            tuned_mask: 0,
            active_string: None,
            chromatic_note_midi: None,
            transient_id_hops: 0,
            last_reading: None,
            has_active_lock: false,
        }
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

    /// Rides through brief pick-attack `Identifying` transients (`<= transient_id_hold_hops`)
    /// without wiping ballistics or dropping `has_active_lock` gate hysteresis.
    pub fn on_identifying(&mut self) -> Option<MeterReading> {
        if self.has_active_lock && self.transient_id_hops < self.cfg.transient_id_hold_hops {
            if let Some(mut held) = self.last_reading {
                self.transient_id_hops = self.transient_id_hops.saturating_add(1);
                let keep_green = self.decay_frozen && self.frozen_in_tune_confirmed;
                held.chime_triggered = false;
                held.settled = self.decay_frozen;
                held.in_tune_confirmed = keep_green;
                held.in_tune_progress = if keep_green { 1.0 } else { 0.0 };
                if keep_green {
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
        self.cents_ring = [0.0; STABILITY_RING_CAP];
        self.cents_ring_len = 0;
        self.cents_ring_pos = 0;
        self.oe_x = 0.0;
        self.oe_dx = 0.0;
        self.oe_init = false;
        self.disp_oe_x = 0.0;
        self.disp_oe_dx = 0.0;
        self.disp_oe_init = false;
        self.envelope.reset();
        self.detent_weight = 0.0;
        self.lock_peak_rms = peak_rms;
        self.decay_frozen = false;
        self.frozen_cents = 0.0;
        self.frozen_display_cents = 0.0;
        self.frozen_in_tune_confirmed = false;
        self.in_tune_confirmed_hold = false;
        self.last_step_abs = 0.0;
        self.last_recent_drift_cps = 0.0;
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
        self.transient_id_hops = 0;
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
                || (is_latched && eff_c.abs() <= tolerance_cents + self.cfg.unlatch_hysteresis_cents));
        self.in_tune_confirmed_hold = confirmed;
        let display_cents = if self.decay_frozen {
            self.frozen_in_tune_confirmed = confirmed;
            if !confirmed {
                self.frozen_display_cents = self.frozen_cents;
            }
            self.frozen_display_cents
        } else {
            self.oe_x
        };
        (dir, display_cents, confirmed)
    }

    /// Processes a single locked hop and returns the stabilized meter reading.
    pub fn update(&mut self, input: MeterInput) -> MeterReading {
        let dt_sec = self.cfg.hop_dt_us as f64 / 1_000_000.0;
        let tol = input.tolerance_cents;

        if input.acquired {
            self.lock_hold_us = 0;
            self.in_tune_accum_us = 0;
            self.out_of_tune_accum_us = 0;
            self.active_string = input.string_index;
            self.chromatic_note_midi = input.chromatic_midi;
            self.reset_ballistics(input.rms);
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
                self.cents_ring_len = 0;
                self.cents_ring_pos = 0;
                self.oe_init = false;
                self.disp_oe_init = false;
                self.envelope.reset();
                self.detent_weight = 0.0;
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
            self.transient_id_hops = 0;
            self.has_active_lock = true;
            self.last_reading = Some(reading);
            return reading;
        }

        // Track instantaneous departure away from 0c so upstream tracker smoothing
        // can never mask a fast peg turn while alternating beating stays unaffected.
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
        let instant_ramping_out = self.away_streak >= 3
            || (self.away_streak >= 2 && instant_abs > tol);

        let settled = self.push_and_check_settled(input.raw_cents, tol, dt_sec);
        let smooth_c = self.filter_one_euro(input.raw_cents, dt_sec);
        let env = self
            .envelope
            .push(input.raw_cents, input.rms, self.lock_peak_rms);
        let display_c = self.filter_display_one_euro(env.center_cents, dt_sec);
        let eff_abs = smooth_c.abs();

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
        let stay_margin = if is_latched {
            self.cfg.unlatch_hysteresis_cents
        } else {
            self.cfg.confirm_stay_hysteresis_cents
        };

        let in_zone_steady = settled
            && !instant_ramping_out
            && input.raw_cents.abs() <= tol
            && eff_abs <= tol
            && display_c.abs() <= tol;
        let reconfirm_us = (self.cfg.in_tune_confirm_us / 2).max(self.cfg.detent_accum_us);
        let required_confirm_us = if is_latched {
            reconfirm_us
        } else {
            self.cfg.in_tune_confirm_us
        };

        // Synchronize visual confirmation with the dwell hold so transient pass-throughs
        // cannot flash green before settling for `required_confirm_us`, while brief
        // in-tolerance shimmer leaks rather than cliff-resetting accumulated dwell.
        let confirmed = if !self.in_tune_confirmed_hold {
            if in_zone_steady {
                self.in_tune_accum_us = self
                    .in_tune_accum_us
                    .saturating_add(self.cfg.hop_dt_us)
                    .min(self.cfg.in_tune_confirm_us);
            } else if !instant_ramping_out && input.raw_cents.abs() <= tol && eff_abs <= tol {
                self.in_tune_accum_us = self
                    .in_tune_accum_us
                    .saturating_sub(self.cfg.hop_dt_us.saturating_mul(2));
            } else {
                self.in_tune_accum_us = 0;
            }
            in_zone_steady && self.in_tune_accum_us >= required_confirm_us
        } else {
            let stay_recent_slope_max = (self.cfg.stability_max_recent_slope_cps * 1.6).max(28.0);
            let inside_tol = eff_abs <= tol && input.raw_cents.abs() <= tol;
            let stay_ok = eff_abs <= tol + stay_margin
                && input.raw_cents.abs() <= tol + stay_margin + 0.5
                && !instant_ramping_out
                && self.last_step_abs <= self.cfg.confirm_stay_max_step_cents
                && (inside_tol || self.last_recent_drift_cps <= stay_recent_slope_max);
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

        // Latch & chime trigger strictly on unlatched strings reaching the full
        // `in_tune_confirm_us` dwell with steady, non-ramping in-tolerance readings.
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
            } else if eff_abs > tol + self.cfg.unlatch_hysteresis_cents {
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

        // Engage detent ramp smoothly during dwell, then pin dead-center 0.0c on
        // every confirmed green hop so the needle never creeps or wobbles while green.
        let detent_engage =
            confirmed || (in_zone_steady && self.in_tune_accum_us >= self.cfg.detent_accum_us);
        let display_cents = if confirmed {
            self.detent_weight = 1.0;
            0.0
        } else {
            self.step_detent(detent_engage)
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
            self.frozen_cents = input.raw_cents;
            self.frozen_display_cents = display_cents;
            self.frozen_in_tune_confirmed = true;
        }

        let spread_cents = if confirmed || self.decay_frozen {
            0.0
        } else {
            env.spread_cents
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
        self.transient_id_hops = 0;
        self.has_active_lock = true;
        self.last_reading = Some(reading);
        reading
    }

    fn push_and_check_settled(&mut self, cents: f64, tol_cents: f64, dt_sec: f64) -> bool {
        self.cents_ring[self.cents_ring_pos] = cents;
        self.cents_ring_pos = (self.cents_ring_pos + 1) % STABILITY_RING_CAP;
        if self.cents_ring_len < STABILITY_RING_CAP {
            self.cents_ring_len += 1;
        }
        if self.cents_ring_len < STABILITY_MIN_LEN {
            self.last_step_abs = 0.0;
            self.last_recent_drift_cps = 0.0;
            return false;
        }
        let oldest_idx = if self.cents_ring_len < STABILITY_RING_CAP {
            0
        } else {
            self.cents_ring_pos
        };
        let newest_idx = (self.cents_ring_pos + STABILITY_RING_CAP - 1) % STABILITY_RING_CAP;
        let mut min_c = f64::INFINITY;
        let mut max_c = f64::NEG_INFINITY;
        for i in 0..self.cents_ring_len {
            let idx = (oldest_idx + i) % STABILITY_RING_CAP;
            let v = self.cents_ring[idx];
            if v < min_c {
                min_c = v;
            }
            if v > max_c {
                max_c = v;
            }
        }
        let oldest = self.cents_ring[oldest_idx];
        let newest = self.cents_ring[newest_idx];
        let dt_window = (self.cents_ring_len - 1) as f64 * dt_sec;
        let max_span = (tol_cents * 1.5).max(3.5);
        let full_drift_cps = (newest - oldest).abs() / dt_window;
        let back_3 = self.cents_ring[(newest_idx + STABILITY_RING_CAP - 3) % STABILITY_RING_CAP];
        let back_1 = self.cents_ring[(newest_idx + STABILITY_RING_CAP - 1) % STABILITY_RING_CAP];
        let recent_drift_cps = (newest - back_3).abs() / (3.0 * dt_sec);
        let last_step_abs = (newest - back_1).abs();
        let last_step_cps = last_step_abs / dt_sec;
        self.last_step_abs = last_step_abs;
        self.last_recent_drift_cps = recent_drift_cps;
        (max_c - min_c) <= max_span
            && full_drift_cps <= self.cfg.stability_max_slope_cps
            && recent_drift_cps <= self.cfg.stability_max_recent_slope_cps
            && last_step_cps <= self.cfg.stability_max_step_cps
    }

    fn filter_one_euro(&mut self, cents: f64, dt_sec: f64) -> f64 {
        if !self.oe_init {
            self.oe_x = cents;
            self.oe_dx = 0.0;
            self.oe_init = true;
            return cents;
        }
        let raw_dx = (cents - self.oe_x) / dt_sec;
        let a_d = smoothing_alpha(self.cfg.one_euro_d_cutoff, dt_sec);
        self.oe_dx += a_d * (raw_dx - self.oe_dx);
        let cutoff = self.cfg.one_euro_min_cutoff + self.cfg.one_euro_beta * self.oe_dx.abs();
        let a_x = smoothing_alpha(cutoff, dt_sec);
        self.oe_x += a_x * (cents - self.oe_x);
        self.oe_x
    }

    fn filter_display_one_euro(&mut self, cents: f64, dt_sec: f64) -> f64 {
        if !self.disp_oe_init {
            self.disp_oe_x = cents;
            self.disp_oe_dx = 0.0;
            self.disp_oe_init = true;
            return cents;
        }
        let raw_dx = (cents - self.disp_oe_x) / dt_sec;
        let a_d = smoothing_alpha(self.cfg.one_euro_d_cutoff, dt_sec);
        self.disp_oe_dx += a_d * (raw_dx - self.disp_oe_dx);
        let cutoff = self.cfg.one_euro_min_cutoff + self.cfg.one_euro_beta * self.disp_oe_dx.abs();
        let a_x = smoothing_alpha(cutoff, dt_sec);
        self.disp_oe_x += a_x * (cents - self.disp_oe_x);
        self.disp_oe_x
    }

    fn step_detent(&mut self, engage: bool) -> f64 {
        if engage {
            self.detent_weight = (self.detent_weight + self.cfg.detent_step).min(1.0);
        } else {
            self.detent_weight = (self.detent_weight - self.cfg.detent_step).max(0.0);
        }
        self.disp_oe_x * (1.0 - self.detent_weight)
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
            string_index: Some(4),
            string_count: 6,
            chromatic_midi: None,
            acquired,
        }
    }

    #[test]
    fn codex_p1_peg_turn_ramp_never_latches_or_chimes() {
        let mut meter = DisplayMeter::default();
        // 6 hops at 0c, then 7 hops rising +0.6c/hop up to +4.2c (outside tol=3.0c).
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
    fn shimmer_inside_tolerance_confirms_without_strobing_and_freezes_only_confirmed() {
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

        // Confirmed quiet decay freezes at dead-center 0.0c.
        let r_freeze = meter.update(inp(0.2, 0.005, 2.0, false));
        assert!(r_freeze.decay_frozen);
        assert!(r_freeze.display_cents.abs() < 0.1);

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
    fn tightening_tolerance_while_frozen_restores_physical_cents() {
        let mut meter = DisplayMeter::default();
        for hop in 0..30 {
            meter.update(inp(4.5, 0.12, 5.0, hop == 0));
        }
        let rf = meter.update(inp(4.5, 0.01, 5.0, false));
        assert!(rf.decay_frozen);
        assert!(rf.in_tune_confirmed);
        assert!(rf.display_cents.abs() < 0.2);

        let (dir, disp, confirmed) = meter.recompute_tolerance(4.5, Some(4), true, 2.0);
        assert_eq!(dir, 2);
        assert!(!confirmed);
        assert!((disp - 4.5).abs() < 0.01);
    }

    #[test]
    fn visual_confirmation_waits_for_dwell_and_pins_zero_display_cents() {
        let mut meter = DisplayMeter::default();
        let mut first_confirm_hop = None;
        for hop in 0..20 {
            let r = meter.update(inp(1.8, 0.08, 3.0, hop == 0));
            if hop < 10 {
                assert!(!r.in_tune_confirmed, "hop {hop} flashed green before 200ms dwell");
            }
            if r.in_tune_confirmed {
                if first_confirm_hop.is_none() {
                    first_confirm_hop = Some(hop);
                }
                assert_eq!(r.display_cents, 0.0, "hop {hop} wobbled while confirmed green");
                assert_eq!(r.in_tune_progress, 1.0);
            } else if hop >= 4 {
                assert!(r.in_tune_progress > 0.0 && r.in_tune_progress < 1.0);
            }
        }
        assert!(first_confirm_hop.is_some(), "expected steady +1.8c to confirm");
    }

    #[test]
    fn instant_fft_beating_noise_does_not_starve_settled_confirm_or_drop_before_chime() {
        let mut meter = DisplayMeter::default();
        let mut confirmed_count = 0usize;
        for hop in 0..20 {
            let instant = if hop % 2 == 1 { 3.5 } else { 0.8 };
            let r = meter.update(MeterInput {
                raw_cents: 1.7,
                instant_cents: instant,
                rms: 0.08,
                tolerance_cents: 3.0,
                noise_gate_rms: 0.0018,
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
            "expected settled +1.7c with ±1.8c instant beating noise to confirm, got {confirmed_count}"
        );

        // Once confirmed near 0c, a zero-crossing shimmer (+0.40 -> -0.64) must stay green
        // so an arriving self-chime never rips the lock to muted.
        let r1 = meter.update(MeterInput {
            raw_cents: 0.40,
            instant_cents: 0.40,
            rms: 0.08,
            tolerance_cents: 3.0,
            noise_gate_rms: 0.0018,
            string_index: Some(1),
            string_count: 6,
            chromatic_midi: None,
            acquired: false,
        });
        assert!(r1.in_tune_confirmed, "expected stay confirmed at +0.40c");
        let r2 = meter.update(MeterInput {
            raw_cents: -0.64,
            instant_cents: -0.70,
            rms: 0.08,
            tolerance_cents: 3.0,
            noise_gate_rms: 0.0018,
            string_index: Some(1),
            string_count: 6,
            chromatic_midi: None,
            acquired: false,
        });
        assert!(r2.in_tune_confirmed, "expected stay confirmed on +0.40 -> -0.64 zero-crossing shimmer");
    }
}
