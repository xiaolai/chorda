//! Fretted string tuning, independent of audio I/O, FFT backend and UI.
//! See the crate README for the analysis window and streaming contract.
#![forbid(unsafe_code)]

mod auto;
mod chromatic;
pub mod frontend;
pub mod harmonics;
pub mod meter;
mod pitch;
mod source;
pub use auto::{tuning, AutoTuner, CapoStatus};
pub use chromatic::{Chromatic, ChromaticHop};
pub use frontend::{AnalyzedFrame, DcBlocker, HighPass2, PcmFrontend};
use harmonics::{interpolate_peak_hz, score_harmonic_comb, SpectralPeak as Peak};
pub use meter::{DisplayMeter, MeterConfig, MeterInput, MeterReading};
use source::Sources;

const BINS: usize = 512;
const EXTREME_DETUNE_CENTS: f64 = 150.0;
const EXTREME_DETUNE_HOLD_HOPS: u8 = 3;
const ACQ_HOLD_US: u64 = 60_000;
const SETTLED_US: u64 = 200_000;
const NOISE_CLASSIFY_US: u64 = 120_000;
const LEGACY_HOP_DT_US: u64 = 20_000;
const MIDPOINT_HYSTERESIS_EXIT_CENTS: f64 = 285.0;
const MIDPOINT_HYSTERESIS_MARGIN_CENTS: f64 = 60.0;
const MIN_ACQ_HARMONIC_FIT: f32 = 0.30;
const MIN_ACQ_CONFIDENCE: f32 = 0.25;
const MPM_MIN_CLARITY: f64 = 0.88;
const MPM_SEED_MIN_HZ: f64 = 24.0;
const MPM_SEED_MAX_HZ: f64 = 110.0;

/// Input for one 20 ms hop. Targets are positive Hz, in the caller's string order.
pub struct Hop<'a, const N: usize = 6> {
    /// Bins 0..=512 of a Hann power spectrum. One neighbour is needed for interpolation.
    pub power: &'a [f64; BINS + 1],
    pub bin_hz: f64,
    pub rms: f64,
    pub targets_hz: [f64; N],
    /// Optional manually selected string index (0..N), NOT a capo fret.
    pub manual: Option<usize>,
    pub tolerance_cents: f64,
    pub noise_gate_rms: f32,
}

/// Current unfiltered measurement. Available during acquisition as well as lock.
#[derive(Clone, Copy, Debug)]
pub struct Measurement {
    pub hz: f64,
    pub confidence: f32,
    pub harmonic_fit: f32,
    pub harmonics: u8,
    pub score: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Decision {
    Silent,
    Noise,
    Muted,
    Identifying,
    WrongString {
        target: usize,
    },
    Locked {
        index: usize,
        hz: f64,
        cents: f64,
        /// 1: flat, 2: sharp, 3: in tune.
        direction: u8,
        acquired: bool,
    },
}

/// Monotonic stream-scoped attack timestamp. Owned solely by `Tracker::now`.
/// Survives `release()` and capo remaps. `PluckId(0)` is reserved as unassigned.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct PluckId(pub(crate) u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PluckOrigin {
    /// Direct spectral winner (no masked `Sources` handoff).
    Direct,
    /// Masked new onset confirmed by `Sources` over ringing residual(s).
    SourceHandoff,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PluckPhase {
    /// Onset recorded; confirming consecutive hops before publishing `Locked`.
    /// `hops` stays in `1..=2`. Reaches `Locked` on the 3rd compatible hop.
    Acquiring { hops: u8 },
    /// Currently published live pluck (or foreign/disputed-suppressed while
    /// tracking for capo survey vote).
    Locked,
    /// Latched manual-string mismatch: emits `Decision::WrongString { target }`
    /// on every continuous wrong-string hop with `smoothed_hz = None` (zero
    /// oscillation back to `Identifying` and zero stale arrow reuse) until
    /// pitch changes, silence/bleed releases, or `manual_string` changes.
    WrongString { target: usize },
}

/// Strictly monotonic settlement receipt carried on the single live `Pluck`.
/// Transition API exposes NO method to move backwards to `Unsettled`.
/// `Survey<N>` holds the sole mutable historical `SettledRecord`; this enum
/// is a write-once provenance token, NOT a mirror copy of Survey data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Settlement {
    /// Not yet committed to `Survey` (`held < SETTLED`, voting, or manual string).
    Unsettled,
    /// Committed once into `Survey` via `commit_settled(id, hz, primary)`.
    Settled { tick: u64, slot: Option<usize> },
    /// Post-settlement in-place adjustment(s) performed via `Survey` lookup by `PluckId`.
    Refined {
        tick: u64,
        slot: Option<usize>,
        refinements: u8,
        retuned: bool,
    },
}

impl Settlement {
    /// Strictly forward transition: Unsettled -> Settled.
    pub(crate) fn mark_settled(&mut self, tick: u64, slot: Option<usize>) -> bool {
        if !matches!(self, Settlement::Unsettled) {
            return false;
        }
        *self = Settlement::Settled { tick, slot };
        true
    }

    /// Strictly forward transition: Settled|Refined -> Refined.
    pub(crate) fn mark_refined(&mut self, retuned: bool) {
        match *self {
            Settlement::Unsettled => debug_assert!(false, "cannot refine an unsettled pluck"),
            Settlement::Settled { tick, slot } => {
                *self = Settlement::Refined {
                    tick,
                    slot,
                    refinements: u8::from(!retuned),
                    retuned,
                };
            }
            Settlement::Refined {
                tick,
                slot,
                refinements,
                retuned: was_retuned,
            } => {
                *self = Settlement::Refined {
                    tick,
                    slot,
                    refinements: if retuned {
                        refinements
                    } else {
                        refinements.saturating_add(1)
                    },
                    retuned: was_retuned || retuned,
                };
            }
        }
    }

    /// Update attributed slot in place WITHOUT rolling back settlement state.
    pub(crate) fn reattribute_slot(&mut self, new_slot: Option<usize>) {
        match self {
            Settlement::Unsettled => {}
            Settlement::Settled { slot, .. } | Settlement::Refined { slot, .. } => {
                *slot = new_slot;
            }
        }
    }

    pub(crate) fn is_settled(&self) -> bool {
        !matches!(self, Settlement::Unsettled)
    }
}

/// THE single canonical live pluck object from onset to release.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Pluck {
    pub(crate) id: PluckId,
    pub(crate) origin: PluckOrigin,
    pub(crate) phase: PluckPhase,
    /// `None` only when foreign to the confirmed capo or transiently during remap.
    pub(crate) slot: Option<usize>,
    /// Last accepted raw/fused pitch (f64). NEVER overwritten by an incompatible
    /// raw alias (`|hz / self.hz - 1| >= 0.012`).
    pub(crate) hz: f64,
    /// Published smoothed frequency once `phase == PluckPhase::Locked`.
    /// Stored at `f32` precision to match published frames on the next hop.
    pub(crate) smoothed_hz: Option<f32>,
    /// Consecutive hops of compatible evidence (`held >= SETTLED` triggers settlement).
    pub(crate) held: u8,
    /// Last unconditioned/resolved observation Hz used for Survey settlement stability.
    pub(crate) obs_hz: f64,
    /// Monotonic settlement write-receipt token.
    pub(crate) settlement: Settlement,
}

/// Consecutive hops required to settle a reading into `Survey`.
pub(crate) const SETTLED: u8 = 10;

/// Isolated 1..=2 hop competing hypothesis.
/// NEVER mutates, overwrites, shadows, or clears `active` while unconfirmed.
/// NEVER calls `Survey` observe / refine / retune.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Candidate {
    pub(crate) onset: PluckId,
    pub(crate) origin: PluckOrigin,
    pub(crate) slot: Option<usize>,
    pub(crate) hz: f64,
    pub(crate) obs_hz: f64,
    pub(crate) hops: u8,
    pub(crate) stable_hops: u8,
}

/// Value-copy outcome emitted by `Tracker::advance` so `AutoTuner` never holds
/// `&mut Pluck` across `Survey` calls.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StepOutcome {
    pub(crate) id: PluckId,
    pub(crate) origin: PluckOrigin,
    pub(crate) phase: PluckPhase,
    pub(crate) slot: Option<usize>,
    pub(crate) smoothed_hz: Option<f64>,
    pub(crate) held: u8,
    pub(crate) settlement: Settlement,
    pub(crate) acquired: bool,
    pub(crate) challenger_active: bool,
    pub(crate) wrong_string: Option<usize>,
}

/// One tracker per input stream. Construct a fresh tracker when changing tunings.
pub struct Tracker {
    background: [f32; BINS],
    sources: Sources,
    now: PluckId,
    manual_string: Option<usize>,
    /// THE single live pluck (if any).
    active: Option<Pluck>,
    /// Isolated transient contender (never shadows or mutates `active`).
    challenger: Option<Candidate>,
    /// Consecutive non-matching hops against `active` (retires chaotic immortal `active` at `acq_hold_hops()`).
    miss_streak: u8,
    extreme_detune_hops: u8,
    extreme_detune_slot: Option<usize>,
    hop_dt_us: u64,
    noise_streak_us: u64,
    ignore_chime: bool,
    pub noise_floor_rms: f32,
    pub measurement: Option<Measurement>,
}

impl Tracker {
    pub fn new(noise_floor_rms: f32) -> Self {
        Self {
            background: [0.0; BINS],
            sources: Sources::default(),
            now: PluckId(0),
            manual_string: None,
            active: None,
            challenger: None,
            miss_streak: 0,
            extreme_detune_hops: 0,
            extreme_detune_slot: None,
            hop_dt_us: LEGACY_HOP_DT_US,
            noise_streak_us: 0,
            ignore_chime: false,
            noise_floor_rms,
            measurement: None,
        }
    }

    pub(crate) fn set_hop_dt_us(&mut self, hop_dt_us: u64) {
        self.hop_dt_us = hop_dt_us.max(1);
    }

    #[inline]
    pub(crate) fn acq_hold_hops(&self) -> u8 {
        if self.hop_dt_us >= LEGACY_HOP_DT_US {
            3
        } else {
            ACQ_HOLD_US.div_ceil(self.hop_dt_us).clamp(3, 6) as u8
        }
    }

    #[inline]
    pub(crate) fn extreme_detune_hold_hops(&self) -> u8 {
        if self.hop_dt_us >= LEGACY_HOP_DT_US {
            EXTREME_DETUNE_HOLD_HOPS
        } else {
            ACQ_HOLD_US.div_ceil(self.hop_dt_us).clamp(3, 6) as u8
        }
    }

    #[inline]
    pub(crate) fn settled_hops(&self) -> u8 {
        if self.hop_dt_us >= LEGACY_HOP_DT_US {
            SETTLED
        } else {
            SETTLED_US
                .div_ceil(self.hop_dt_us)
                .clamp(SETTLED as u64, 20) as u8
        }
    }

    /// Gate `is_chime_freq` bin masking strictly behind active host chime playback.
    pub fn set_ignore_chime(&mut self, ignore: bool) {
        self.ignore_chime = ignore;
    }

    pub fn ignore_chime(&self) -> bool {
        self.ignore_chime
    }

    fn begin(&mut self, manual_string: Option<usize>) {
        self.now.0 += 1;
        if self.manual_string != manual_string {
            self.release();
            self.manual_string = manual_string;
        }
    }

    /// Suppress a ringing tail without forgetting `sources` residual masks.
    fn suppress_tail(&mut self) {
        self.active = None;
        self.challenger = None;
        self.miss_streak = 0;
        self.extreme_detune_hops = 0;
        self.extreme_detune_slot = None;
        self.measurement = None;
    }

    /// Forget pitch continuity after an externally blanked interval.
    pub fn release(&mut self) {
        self.active = None;
        self.challenger = None;
        self.miss_streak = 0;
        self.extreme_detune_hops = 0;
        self.extreme_detune_slot = None;
        self.noise_streak_us = 0;
        self.sources = Sources::default();
        self.measurement = None;
    }

    fn locked_pair(&self) -> Option<(usize, f32)> {
        let p = self.active?;
        if p.phase != PluckPhase::Locked {
            return None;
        }
        Some((p.slot?, p.smoothed_hz?))
    }

    /// Clear the live lock (`Acquiring { hops: 0 }`, `smoothed_hz = None`)
    /// without reminting `PluckId`, clearing `active`, or rolling back `Settlement`.
    fn clear_live_lock(&mut self, clear_challenger: bool) {
        if let Some(p) = &mut self.active {
            p.phase = PluckPhase::Acquiring { hops: 0 };
            p.smoothed_hz = None;
        }
        if clear_challenger {
            self.challenger = None;
        }
    }

    /// The host identifies speaker leakage at the measured Hz. Rejected
    /// frames never contribute to the three-hop acquisition counter.
    pub fn process(&mut self, hop: Hop<'_>, is_bleed: impl FnOnce(f64) -> bool) -> Decision {
        let manual_string = hop.manual;
        self.hop_dt_us = LEGACY_HOP_DT_US;
        self.begin(manual_string);
        let previous_hz = self.locked_pair().map_or(0.0, |(_, hz)| f64::from(hz));
        let measurement = self.measure_ex(
            hop.power,
            None,
            hop.bin_hz,
            &hop.targets_hz,
            previous_hz,
            manual_string.is_none().then_some(hop.noise_gate_rms),
            None,
            self.ignore_chime,
            hop.rms,
        );
        self.finish_process(
            measurement,
            hop.rms,
            &hop.targets_hz,
            manual_string,
            hop.tolerance_cents,
            hop.noise_gate_rms,
            is_bleed,
        )
    }

    /// Processes a `PcmFrontend` [`AnalyzedFrame`] with Phase-Vocoder `inst_hz`,
    /// adaptive notch filtering, fixed `2×`-pad Bass FFT, and MPM/NSDF seeding.
    #[allow(clippy::too_many_arguments)]
    pub fn process_analyzed<const N: usize>(
        &mut self,
        frame: &AnalyzedFrame,
        targets_hz: [f64; N],
        manual: Option<usize>,
        tolerance_cents: f64,
        noise_gate_rms: f32,
        ignore_chime: bool,
        is_bleed: impl FnOnce(f64) -> bool,
    ) -> Decision {
        assert!((1..=12).contains(&N));
        self.hop_dt_us = frame.hop_dt_us.max(1);
        self.begin(manual);
        let previous_hz = self.locked_pair().map_or(0.0, |(_, hz)| f64::from(hz));
        let mpm_seed = frame.mpm_hz.filter(|&hz| {
            frame.mpm_clarity >= MPM_MIN_CLARITY
                && (MPM_SEED_MIN_HZ..=MPM_SEED_MAX_HZ).contains(&hz)
        });
        let min_target = targets_hz.iter().copied().fold(f64::INFINITY, f64::min);
        let max_target = targets_hz.iter().copied().fold(0.0_f64, f64::max);
        let use_bass = frame.use_bass_band && min_target < 65.0 && max_target <= 260.0;
        let (psd, inst_hz, df): (&[f64; BINS + 1], Option<&[f64; BINS + 1]>, f64) = if use_bass {
            (&frame.bass_power, None, frame.bass_bin_hz)
        } else {
            (&frame.power, Some(&frame.inst_hz), frame.bin_hz)
        };
        let measurement = self.measure_ex(
            psd,
            inst_hz,
            df,
            &targets_hz,
            previous_hz,
            manual.is_none().then_some(noise_gate_rms),
            mpm_seed,
            ignore_chime,
            frame.rms,
        );
        self.finish_process(
            measurement,
            frame.rms,
            &targets_hz,
            manual,
            tolerance_cents,
            noise_gate_rms,
            is_bleed,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_process(
        &mut self,
        measurement: Option<Note>,
        rms: f64,
        targets_hz: &[f64],
        manual_string: Option<usize>,
        tolerance_cents: f64,
        noise_gate_rms: f32,
        is_bleed: impl FnOnce(f64) -> bool,
    ) -> Decision {
        self.measurement = None;
        let note = match self.gate_rms(rms, noise_gate_rms, measurement, false) {
            Ok(note) => note,
            Err(rejected) => return rejected,
        };
        if is_bleed(note.hz) {
            self.release();
            return Decision::Muted;
        }
        if self.sources.is_tail(note.index) {
            self.suppress_tail();
            return Decision::Identifying;
        }
        let confidence = (note.amplitude / (rms * std::f64::consts::SQRT_2)).min(1.0) as f32;
        let harmonic_fit = note.harmonic_fit as f32;
        let prev_locked = self.locked_pair();
        let prev_locked_slot = prev_locked.map(|(s, _)| s);
        let prev_locked_hz = prev_locked.map_or(0.0, |(_, hz)| f64::from(hz));
        let is_fresh_acq = prev_locked_slot != Some(note.index)
            || (note.hz / prev_locked_hz - 1.0).abs() >= 0.012;
        let source_confirmed = note.from_source || self.sources.owner() == Some(note.index);
        if is_fresh_acq
            && !source_confirmed
            && (harmonic_fit < MIN_ACQ_HARMONIC_FIT || confidence < MIN_ACQ_CONFIDENCE)
        {
            self.noise_streak_us = self.noise_streak_us.saturating_add(self.hop_dt_us);
            return if self.active.is_none()
                && (self.hop_dt_us >= LEGACY_HOP_DT_US
                    || self.noise_streak_us >= NOISE_CLASSIFY_US)
            {
                Decision::Noise
            } else {
                Decision::Identifying
            };
        }
        self.noise_streak_us = 0;
        let raw_cents = 1200.0 * (note.hz / targets_hz[note.index]).log2();
        let ext_hold = self.extreme_detune_hold_hops();
        if manual_string.is_none()
            && prev_locked_slot != Some(note.index)
            && raw_cents.abs() > EXTREME_DETUNE_CENTS
        {
            if self.extreme_detune_slot == Some(note.index) {
                self.extreme_detune_hops = self.extreme_detune_hops.saturating_add(1);
            } else {
                self.extreme_detune_slot = Some(note.index);
                self.extreme_detune_hops = 1;
            }
            if self.extreme_detune_hops < ext_hold {
                return Decision::Identifying;
            }
        } else {
            self.extreme_detune_hops = 0;
            self.extreme_detune_slot = None;
        }
        self.measurement = Some(Measurement {
            hz: note.hz,
            confidence,
            harmonic_fit,
            harmonics: note.count,
            score: note.score as f32,
        });
        let outcome = self.advance(Some(note.index), note.hz, note.hz, false, false, false);
        self.project_decision(outcome, targets_hz, tolerance_cents, false)
    }

    fn gate_rms<T>(
        &mut self,
        rms: f64,
        noise_gate_rms: f32,
        measurement: Option<T>,
        sustained: bool,
    ) -> Result<T, Decision> {
        if measurement.is_none() {
            self.noise_floor_rms += 0.06 * (rms as f32 - self.noise_floor_rms);
        }
        let gate = if noise_gate_rms > 0.0041 {
            noise_gate_rms as f64
        } else {
            let open = (self.noise_floor_rms as f64).clamp(
                0.0005,
                if self.locked_pair().is_some() {
                    0.001
                } else {
                    0.004
                },
            );
            // Let a pluck decay 12 dB below the adaptive opening level.
            if sustained {
                open * 0.25
            } else {
                open
            }
        };
        measurement.filter(|_| rms >= gate).ok_or_else(|| {
            if rms < gate {
                self.release();
                Decision::Silent
            } else {
                let next_streak = self.noise_streak_us.saturating_add(self.hop_dt_us);
                self.release();
                self.noise_streak_us = next_streak;
                if self.hop_dt_us < LEGACY_HOP_DT_US && next_streak < NOISE_CLASSIFY_US {
                    Decision::Identifying
                } else {
                    Decision::Noise
                }
            }
        })
    }

    /// Advance the single live `Pluck` / isolated `Candidate` state machine.
    /// Guarantees:
    /// - `active.hz` never jumps by >= 1.2% without replacing `active` with a new `PluckId`.
    /// - `challenger` never mutates, shadows, or clears `active` until confirmed at 3 hops.
    /// - Slot changes on continuous pitch reattribute in place without reminting `PluckId`.
    /// - `WrongString` latches `PluckPhase::WrongString { target }` with `smoothed_hz = None`
    ///   and clears `challenger` (zero oscillation, zero stale arrow reuse).
    fn advance(
        &mut self,
        slot: Option<usize>,
        hz: f64,
        obs_hz: f64,
        suppress_lock: bool,
        check_obs_jump: bool,
        retire_chaotic: bool,
    ) -> StepOutcome {
        let manual_string = self.manual_string;
        let handoff = slot
            .and_then(|i| self.sources.onset(i))
            .filter(|id| self.active.is_none_or(|p| id.0 > p.id.0));

        let Some(mut p) = self.active else {
            let (id, origin) = match handoff {
                Some(hid) => (hid, PluckOrigin::SourceHandoff),
                None => (self.now, PluckOrigin::Direct),
            };
            let created = Pluck {
                id,
                origin,
                phase: PluckPhase::Acquiring {
                    hops: u8::from(!suppress_lock),
                },
                slot,
                hz,
                smoothed_hz: None,
                held: u8::from(manual_string.is_none()),
                obs_hz,
                settlement: Settlement::Unsettled,
            };
            self.active = Some(created);
            self.challenger = None;
            self.miss_streak = 0;
            return Self::outcome(created, None, false);
        };

        // Check a confirmed masked handoff whose onset strictly post-dates `active`.
        if let Some(hid) = handoff {
            let ref_hz = p.smoothed_hz.map_or(p.hz, f64::from);
            let same_continuous_slot = p.phase == PluckPhase::Locked
                && p.slot == slot
                && slot.is_some()
                && (hz / ref_hz - 1.0).abs() < 0.012
                && (hz / p.hz - 1.0).abs() < 0.012;
            if same_continuous_slot && !suppress_lock {
                if let Some(target) = manual_string {
                    if slot != Some(target) {
                        return self.latch_wrong_string(p, target);
                    }
                }
                if p.origin == PluckOrigin::Direct
                    && !p.settlement.is_settled()
                    && hid.0.saturating_sub(p.id.0) <= 4
                {
                    let prev_obs_hz = p.obs_hz;
                    p.origin = PluckOrigin::SourceHandoff;
                    p.hz = hz;
                    p.obs_hz = obs_hz;
                    if manual_string.is_none() {
                        if (obs_hz / prev_obs_hz - 1.0).abs() < 0.01 {
                            p.held = p.held.saturating_add(1);
                        } else {
                            p.held = 1;
                        }
                    }
                    self.active = Some(p);
                    self.challenger = None;
                    self.miss_streak = 0;
                    return Self::outcome(p, p.smoothed_hz.map(f64::from), false);
                }
                let renewed = Pluck {
                    id: hid,
                    origin: PluckOrigin::SourceHandoff,
                    phase: PluckPhase::Locked,
                    slot,
                    hz,
                    smoothed_hz: Some(hz as f32),
                    held: u8::from(manual_string.is_none()),
                    obs_hz,
                    settlement: Settlement::Unsettled,
                };
                self.active = Some(renewed);
                self.challenger = None;
                self.miss_streak = 0;
                return Self::outcome(renewed, Some(hz), true);
            }
            return self.stage_challenger(
                p,
                slot,
                hz,
                obs_hz,
                Some(hid),
                suppress_lock,
                retire_chaotic,
            );
        }

        // Keep `delta < 0.012` against `smoothed_hz` alongside `raw_delta` to bound
        // instantaneous slew against alpha=0.55 spike jumps over `smoothed_hz`.
        let ref_hz = p.smoothed_hz.map_or(p.hz, f64::from);
        let delta = (hz / ref_hz - 1.0).abs();
        let raw_delta = (hz / p.hz - 1.0).abs();
        let obs_jump = check_obs_jump
            && (obs_hz / p.obs_hz - 1.0).abs() >= 0.012
            && (hz / obs_hz - 1.0).abs() >= 0.012;
        let manual_retarget =
            manual_string.is_some_and(|target| slot != p.slot && slot != Some(target))
                && !matches!(
                    p.phase,
                    PluckPhase::WrongString { target }
                        if manual_string == Some(target) && slot.is_some_and(|s| s != target)
                );
        if delta < 0.012 && raw_delta < 0.012 && !obs_jump && !manual_retarget {
            // Continuous pitch trajectory: drop any transient challenger and keep `active.id`.
            self.challenger = None;
            self.miss_streak = 0;
            let prev_obs_hz = p.obs_hz;
            p.hz = hz;
            p.obs_hz = obs_hz;
            p.slot = slot;
            if manual_string.is_none() {
                if (obs_hz / prev_obs_hz - 1.0).abs() < 0.01 {
                    p.held = p.held.saturating_add(1);
                } else {
                    // Restart 10-hop stability count on >=1% pitch move without
                    // rolling back monotonic `Settlement`.
                    p.held = 1;
                }
            }
            let mut acquired = false;
            let mut out_hz = None;
            if suppress_lock {
                p.phase = PluckPhase::Acquiring { hops: 0 };
                p.smoothed_hz = None;
            } else {
                match p.phase {
                    PluckPhase::Acquiring { hops } => {
                        let acq_hold = self.acq_hold_hops();
                        let next_hops = hops.saturating_add(1);
                        if next_hops >= acq_hold {
                            if let Some(target) = manual_string {
                                if slot.is_some_and(|s| s != target) {
                                    return self.latch_wrong_string(p, target);
                                }
                            }
                            p.phase = PluckPhase::Locked;
                            p.smoothed_hz = Some(hz as f32);
                            out_hz = Some(hz);
                            acquired = true;
                        } else {
                            p.phase = PluckPhase::Acquiring {
                                hops: next_hops.min(acq_hold.saturating_sub(1)),
                            };
                        }
                    }
                    PluckPhase::WrongString { target } => {
                        if manual_string == Some(target) && slot.is_some_and(|s| s != target) {
                            return self.latch_wrong_string(p, target);
                        }
                        p.phase = PluckPhase::Acquiring { hops: 1 };
                        p.smoothed_hz = None;
                    }
                    PluckPhase::Locked => {
                        let smoothed = match p.smoothed_hz {
                            Some(prev) => {
                                let prev = f64::from(prev);
                                let alpha = if (hz / prev - 1.0).abs() > 0.004 {
                                    0.55
                                } else {
                                    0.18
                                };
                                prev + alpha * (hz - prev)
                            }
                            None => hz,
                        };
                        p.smoothed_hz = Some(smoothed as f32);
                        out_hz = Some(smoothed);
                    }
                }
            }
            self.active = Some(p);
            return Self::outcome(p, out_hz, acquired);
        }

        // Discontinuous pitch (or manual mismatch): route to isolated challenger.
        // `active` stays untouched until challenger confirms at 3 hops.
        self.stage_challenger(p, slot, hz, obs_hz, None, suppress_lock, retire_chaotic)
    }

    #[allow(clippy::too_many_arguments)]
    fn stage_challenger(
        &mut self,
        active: Pluck,
        slot: Option<usize>,
        hz: f64,
        obs_hz: f64,
        handoff: Option<PluckId>,
        suppress_lock: bool,
        retire_chaotic: bool,
    ) -> StepOutcome {
        let mut cand = match self.challenger {
            Some(mut c) if c.slot == slot && (hz / c.hz - 1.0).abs() < 0.012 => {
                let mut reset_stable = false;
                if let Some(hid) = handoff {
                    if c.origin == PluckOrigin::Direct && hid.0 > active.id.0 {
                        c.onset = hid;
                        c.origin = PluckOrigin::SourceHandoff;
                    } else if hid.0 > c.onset.0 {
                        c = Candidate {
                            onset: hid,
                            origin: PluckOrigin::SourceHandoff,
                            slot,
                            hz,
                            obs_hz,
                            hops: 0,
                            stable_hops: 0,
                        };
                        reset_stable = true;
                    }
                }
                c.stable_hops = if reset_stable || (obs_hz / c.obs_hz - 1.0).abs() >= 0.01 {
                    1
                } else {
                    c.stable_hops.saturating_add(1)
                };
                c.obs_hz = obs_hz;
                c.hops = c.hops.saturating_add(1);
                c.hz = hz;
                c
            }
            _ => Candidate {
                onset: handoff.unwrap_or(self.now),
                origin: if handoff.is_some() {
                    PluckOrigin::SourceHandoff
                } else {
                    PluckOrigin::Direct
                },
                slot,
                hz,
                obs_hz,
                hops: 1,
                stable_hops: 1,
            },
        };
        // Promote at 3 hops even when `slot` is `None` (foreign capo candidate)
        // so `active.held` advances to SETTLED and triggers a Survey vote, while
        // keeping `phase = Acquiring { hops: 0 }` and `smoothed_hz = None` when
        // `suppress_lock` is true.
        let acq_hold = self.acq_hold_hops();
        if cand.hops >= acq_hold && (!suppress_lock || cand.slot.is_none()) {
            if let Some(target) = self.manual_string {
                if cand.slot.is_some_and(|s| s != target) {
                    let rejected = Pluck {
                        id: cand.onset,
                        origin: cand.origin,
                        phase: PluckPhase::WrongString { target },
                        slot: cand.slot,
                        hz: cand.hz,
                        smoothed_hz: None,
                        held: 0,
                        obs_hz,
                        settlement: Settlement::Unsettled,
                    };
                    return self.latch_wrong_string(rejected, target);
                }
            }
            let (phase, smoothed_hz, out_hz, acquired) = if suppress_lock {
                (PluckPhase::Acquiring { hops: 0 }, None, None, false)
            } else {
                (PluckPhase::Locked, Some(cand.hz as f32), Some(cand.hz), true)
            };
            let promoted = Pluck {
                id: cand.onset,
                origin: cand.origin,
                phase,
                slot: cand.slot,
                hz: cand.hz,
                smoothed_hz,
                held: if self.manual_string.is_none() {
                    cand.stable_hops
                } else {
                    0
                },
                obs_hz,
                settlement: Settlement::Unsettled,
            };
            self.active = Some(promoted);
            self.challenger = None;
            self.miss_streak = 0;
            return Self::outcome(promoted, out_hz, acquired);
        }
        self.miss_streak = self.miss_streak.saturating_add(1);
        if retire_chaotic && self.miss_streak >= acq_hold && cand.hops == 1 {
            // Retire chaotic immortal `active` in `AutoTuner` (where `Survey`
            // tickets live) only when the challenger is not building a coherent
            // 2-hop run (`cand.hops == 1`). Plain `Tracker::process` passes
            // `retire_chaotic = false` to preserve `smoothed_hz` continuity.
            let replaced = Pluck {
                id: cand.onset,
                origin: cand.origin,
                phase: PluckPhase::Acquiring {
                    hops: u8::from(!suppress_lock),
                },
                slot: cand.slot,
                hz: cand.hz,
                smoothed_hz: None,
                held: u8::from(self.manual_string.is_none()),
                obs_hz,
                settlement: Settlement::Unsettled,
            };
            if let Some(target) = self.manual_string {
                if cand.slot.is_some_and(|s| s != target) {
                    return self.latch_wrong_string(replaced, target);
                }
            }
            self.active = Some(replaced);
            self.challenger = None;
            self.miss_streak = 0;
            return Self::outcome(replaced, None, false);
        }
        cand.hops = cand.hops.min(acq_hold.saturating_sub(1));
        self.challenger = Some(cand);
        // Live lock identity (`id`, `slot`, `hz`, `smoothed_hz`, `phase`, `settlement`)
        // stays untouched on a 1..=2 hop challenger. Reset unsettled `held` and any
        // incomplete `Acquiring` counter so incompatible blips cannot accumulate
        // toward settlement or skip the 3-consecutive-hop acquisition rule.
        let mut active_out = active;
        let mut modified = false;
        if !active_out.settlement.is_settled() {
            active_out.held = 0;
            modified = true;
        }
        if matches!(active_out.phase, PluckPhase::Acquiring { .. }) {
            active_out.phase = PluckPhase::Acquiring { hops: 0 };
            modified = true;
        }
        if modified {
            self.active = Some(active_out);
        }
        StepOutcome {
            id: active_out.id,
            origin: active_out.origin,
            phase: PluckPhase::Acquiring { hops: cand.hops },
            slot: active_out.slot,
            smoothed_hz: active_out.smoothed_hz.map(f64::from),
            held: active_out.held,
            settlement: active_out.settlement,
            acquired: false,
            challenger_active: true,
            wrong_string: None,
        }
    }

    fn outcome(p: Pluck, out_hz: Option<f64>, acquired: bool) -> StepOutcome {
        StepOutcome {
            id: p.id,
            origin: p.origin,
            phase: p.phase,
            slot: p.slot,
            smoothed_hz: out_hz,
            held: p.held,
            settlement: p.settlement,
            acquired,
            challenger_active: false,
            wrong_string: None,
        }
    }

    fn latch_wrong_string(&mut self, mut p: Pluck, target: usize) -> StepOutcome {
        p.phase = PluckPhase::WrongString { target };
        p.smoothed_hz = None;
        p.held = 0;
        self.active = Some(p);
        self.challenger = None;
        self.miss_streak = 0;
        StepOutcome {
            id: p.id,
            origin: p.origin,
            phase: p.phase,
            slot: None,
            smoothed_hz: None,
            held: 0,
            settlement: p.settlement,
            acquired: false,
            challenger_active: false,
            wrong_string: Some(target),
        }
    }

    fn record_settlement(&mut self, id: PluckId, tick: u64, slot: Option<usize>) {
        if let Some(p) = self.active.as_mut().filter(|p| p.id == id) {
            p.settlement.mark_settled(tick, slot);
        }
    }

    fn record_refinement(&mut self, id: PluckId, retuned: bool) {
        if let Some(p) = self.active.as_mut().filter(|p| p.id == id) {
            p.settlement.mark_refined(retuned);
        }
    }

    fn reattribute_active(&mut self, id: PluckId, slot: Option<usize>) {
        if let Some(p) = self.active.as_mut().filter(|p| p.id == id) {
            p.slot = slot;
            p.settlement.reattribute_slot(slot);
        }
    }

    fn project_decision(
        &self,
        outcome: StepOutcome,
        targets_hz: &[f64],
        tolerance_cents: f64,
        disputed: bool,
    ) -> Decision {
        if let Some(target) = outcome.wrong_string {
            return Decision::WrongString { target };
        }
        if disputed || outcome.phase != PluckPhase::Locked {
            return Decision::Identifying;
        }
        let (Some(slot), Some(hz)) = (outcome.slot, outcome.smoothed_hz) else {
            return Decision::Identifying;
        };
        let cents = 1200.0 * (hz / targets_hz[slot]).log2();
        let direction = if cents.abs() <= tolerance_cents {
            3
        } else if cents < 0.0 {
            1
        } else {
            2
        };
        Decision::Locked {
            index: slot,
            hz,
            cents,
            direction,
            acquired: outcome.acquired,
        }
    }

    #[cfg(test)]
    pub(crate) fn active(&self) -> Option<Pluck> {
        self.active
    }

    #[cfg(test)]
    pub(crate) fn challenger(&self) -> Option<Candidate> {
        self.challenger
    }
}

#[inline]
pub fn is_chime_freq(hz: f64) -> bool {
    (hz - 1046.5).abs() < 35.0 || (hz - 2093.0).abs() < 55.0
}

#[derive(Default)]
struct Note {
    index: usize,
    hz: f64,
    score: f64,
    harmonic_fit: f64,
    from_source: bool,
    count: u8,
    amplitude: f64,
}

fn nearest_target_cents(targets: &[f64], f: f64) -> f64 {
    let mut best = f64::INFINITY;
    for &t in targets {
        let d = (f / t).log2().abs() * 1200.0;
        if d < best {
            best = d;
        }
    }
    best
}

// Hann main-lobe maxima, refined via Phase Vocoder inst_hz or canonical log-parabolic
// interpolation. Measure growth separately from level so that a newly plucked string
// can beat louder sustain.
impl Tracker {
    #[allow(clippy::too_many_arguments)]
    fn measure_ex(
        &mut self,
        psd: &[f64],
        inst_hz: Option<&[f64; BINS + 1]>,
        df: f64,
        targets: &[f64],
        previous_hz: f64,
        attack_gate: Option<f32>,
        mpm_seed: Option<f64>,
        ignore_chime: bool,
        rms: f64,
    ) -> Option<Note> {
        let previous_slot = self.locked_pair().map(|(s, _)| s);
        let min_target = targets.iter().copied().fold(f64::INFINITY, f64::min);
        let min_bin = if df > 0.0 && min_target.is_finite() {
            ((min_target * 0.72).max(20.0) / df).floor().max(3.0) as usize
        } else {
            3
        }
        .min(BINS - 1);

        let mut peaks = [Peak::default(); 32];
        let mut n = 0;
        let mut total = 0.0;
        let mut strongest = 0.0_f64;
        for (k, &power) in psd[..BINS].iter().enumerate().skip(min_bin) {
            if !(ignore_chime && is_chime_freq(k as f64 * df)) {
                total += power;
                strongest = strongest.max(power);
            }
        }
        // Reject diffuse spectra unless high-clarity MPM already locks a low pitch.
        for k in min_bin..BINS {
            let p = psd[k];
            let amp = p.sqrt();
            let old = self.background[k] as f64;
            self.background[k] = (old + 0.02 * (amp - old)) as f32;
            if p < strongest * 0.0001
                || p <= psd[k - 1]
                || p < psd[k + 1]
                || (ignore_chime && is_chime_freq(k as f64 * df))
            {
                continue;
            }
            // Keep adapting every bin. A low-frequency noise bed must not
            // fill the peak buffer before we reach the upper partials.
            let slot = if n < peaks.len() {
                n += 1;
                n - 1
            } else {
                let (i, weakest) = peaks
                    .iter()
                    .enumerate()
                    .min_by(|a, b| a.1.amp.total_cmp(&b.1.amp))
                    .unwrap();
                if amp <= weakest.amp {
                    continue;
                }
                i
            };
            let hz = interpolate_peak_hz(psd, df, k, p, inst_hz);
            peaks[slot] = Peak {
                hz,
                amp,
                rise: (amp - 1.2 * old).max(0.0),
            };
        }
        if strongest <= total * 0.045 {
            if let Some(f_mpm) = mpm_seed {
                let mut index = 0;
                let mut distance = f64::INFINITY;
                for (j, &target) in targets.iter().enumerate() {
                    let d = (f_mpm / target).log2().abs() * 1200.0;
                    if d < distance {
                        distance = d;
                        index = j;
                    }
                }
                if distance <= 260.0 && rms > 0.0 {
                    return Some(Note {
                        index,
                        hz: f_mpm,
                        score: rms * std::f64::consts::SQRT_2 / (1.0 + (distance / 165.0).powi(2)),
                        harmonic_fit: 1.0,
                        from_source: false,
                        count: 1,
                        amplitude: rms * std::f64::consts::SQRT_2,
                    });
                }
            }
            return None;
        }
        let peaks = &peaks[..n];
        let rise_weight = 8.0_f64;
        let total_salience = peaks
            .iter()
            .map(|q| q.amp + rise_weight * q.rise.max(0.0))
            .sum::<f64>();
        let mut best = Note::default();

        let mut eval_candidate = |f: f64, from_divisor: bool, peak_hz: f64| {
            let mut index = 0;
            let mut distance = f64::INFINITY;
            for (j, target) in targets.iter().enumerate() {
                let d = (f / target).log2().abs() * 1200.0;
                if d < distance {
                    distance = d;
                    index = j;
                }
            }
            if distance > 260.0 {
                return;
            }
            // Midpoint string-switch hysteresis: during a continuous pitch glide,
            // keep the locked string across the equidistant midpoint unless a fresh pluck arrives.
            if let Some(prev_idx) = previous_slot {
                if prev_idx != index
                    && prev_idx < targets.len()
                    && previous_hz > 0.0
                    && (f - previous_hz).abs() < 0.035 * previous_hz
                {
                    let d_prev = (f / targets[prev_idx]).log2().abs() * 1200.0;
                    if d_prev <= MIDPOINT_HYSTERESIS_EXIT_CENTS
                        && d_prev <= distance + MIDPOINT_HYSTERESIS_MARGIN_CENTS
                    {
                        index = prev_idx;
                        distance = d_prev;
                    }
                }
            }
            let comb = score_harmonic_comb(peaks, f, total_salience, rise_weight);
            if comb.count == 0 {
                return;
            }
            // Octave-up guard (e.g. flat 6E ~78 Hz whose dominant H2 = 156 Hz sits > +75c
            // above S4 D3): when `f` matches an upper target at large detune and `0.5 * f`
            // matches a lower open target within ±200c with corroborated fundamental +
            // odd 3rd partial energy (or agreeing MPM seed), reject the 2x fundamental.
            let half = 0.5 * f;
            if distance > 75.0 && comb.h1_amp > 0.0 {
                let matches_lower = targets.iter().enumerate().any(|(j, &t)| {
                    j != index
                        && t < targets[index] * 0.85
                        && (half / t).log2().abs() * 1200.0 <= 200.0
                });
                if matches_lower {
                    let mpm_agrees = mpm_seed.is_some_and(|m| (m / half - 1.0).abs() <= 0.035);
                    let half_tol = (0.04 * half).max(0.45 * df);
                    let h3_half_tol = (0.04 * (1.5 * f)).max(0.45 * df);
                    let has_half_h1 = peaks.iter().any(|q| {
                        (q.hz - half).abs() <= half_tol && q.amp >= 0.020 * comb.h1_amp
                    });
                    let has_half_h3 = peaks.iter().any(|q| {
                        (q.hz - 1.5 * f).abs() <= h3_half_tol && q.amp >= 0.020 * comb.h1_amp
                    });
                    if mpm_agrees || (has_half_h1 && has_half_h3) {
                        return;
                    }
                }
            }
            // Reject spurious subharmonic steals where 3*f (H3) dominates H1 and H2
            // (e.g. soft sympathetic E2 full@-24dB or missing-fund E2@-12..-24dB beneath
            // B3 = 3*E2, including late in B3's faster decay), while preserving genuine
            // weak-H1 fundamentals whose H2 stays strong relative to H3.
            if comb.h3_amp > 0.0
                && ((comb.h1_amp < 0.20 * comb.h3_amp && comb.h2_amp < 0.30 * comb.h3_amp)
                    || (comb.h1_amp < 0.05 * comb.h3_amp && comb.h2_amp < 0.55 * comb.h3_amp))
            {
                return;
            }
            // Only grant locked continuity when the partials actually support f directly
            // (gcd == 1) and no louder unexplained lower pitch is present (e.g. A3 = 220 Hz
            // arriving underneath a locked Ukulele A4 = 440 Hz).
            let has_louder_lower = peaks.iter().any(|q| {
                q.hz > 0.25 * f && q.hz < 0.85 * f && q.amp > comb.amplitude * 1.15
            });
            let keeps_locked = previous_hz > 0.0
                && (f - previous_hz).abs() < 0.035 * previous_hz
                && comb.gcd == 1
                && !has_louder_lower;
            let mut score = comb.score;
            if !keeps_locked {
                // Reject virtual missing fundamentals whose 1st AND 2nd harmonics are both
                // absent (e.g. B3 + E4 cannot conjure a phantom E2 via {H3, H4, H6}).
                if !comb.has_h1 && !comb.has_h2 {
                    return;
                }
                score *= comb.harmonic_fit;
                // Harmonic-GCD parsimony: if every audible matched partial shares a
                // common factor g > 1, then g*f explains the exact same peaks more cleanly.
                if comb.gcd > 1 {
                    if nearest_target_cents(targets, f * f64::from(comb.gcd)) <= 260.0 {
                        return;
                    }
                    // Above the top string (e.g. lone 656 Hz = 2*E4), keep alive with a
                    // penalty so any full gcd==1 series still wins decisively.
                    score *= 0.45;
                }
                // Reject a bare 2-peak missing-H1 sub-harmonic (e.g. 3:2 fifth {H2,H3}).
                if !comb.has_h1
                    && from_divisor
                    && comb.count < 3
                    && nearest_target_cents(targets, peak_hz) <= 260.0
                {
                    return;
                }
            }
            // Continuity bonus: when another open string is an octave above, only odd
            // partials distinguish a sustained low note from a newly plucked octave.
            if (comb.hz - previous_hz).abs() < 0.035 * previous_hz {
                let octave = targets[index] * 2.0;
                if targets.iter().any(|&t| (t - octave).abs() < 0.012 * octave) {
                    score += 0.6 * comb.odd_score;
                } else {
                    score *= 1.6;
                }
            }
            // Tuning is a prior for choosing a string, never a term in its measured Hz.
            score /= 1.0 + (distance / 165.0).powi(2);
            if score > best.score {
                best = Note {
                    index,
                    hz: comb.hz,
                    score,
                    harmonic_fit: comb.harmonic_fit,
                    from_source: false,
                    count: comb.count,
                    amplitude: comb.amplitude,
                };
            }
        };

        for p in peaks {
            // Propose candidate fundamentals across prime partial divisors {1, 2, 3, 5}.
            // Every valid series with an audible H1, H2, H3, or H5 is discovered once, while
            // composite divisors (4, 6) are avoided so lone high peaks never alias downward.
            for divisor in [1usize, 2, 3, 5] {
                eval_candidate(p.hz / divisor as f64, divisor >= 2, p.hz);
            }
        }
        // Fuse high-clarity MPM/NSDF fundamental as an explicit candidate seed.
        if let Some(f_mpm) = mpm_seed {
            eval_candidate(f_mpm, true, f_mpm);
            if best.score == 0.0 && rms > 0.0 {
                let mut index = 0;
                let mut distance = f64::INFINITY;
                for (j, &target) in targets.iter().enumerate() {
                    let d = (f_mpm / target).log2().abs() * 1200.0;
                    if d < distance {
                        distance = d;
                        index = j;
                    }
                }
                if distance <= 260.0 {
                    best = Note {
                        index,
                        hz: f_mpm,
                        score: rms * std::f64::consts::SQRT_2 / (1.0 + (distance / 165.0).powi(2)),
                        harmonic_fit: 1.0,
                        from_source: false,
                        count: 1,
                        amplitude: rms * std::f64::consts::SQRT_2,
                    };
                }
            }
        }
        if let Some(gate) = attack_gate {
            let floor = if gate > 0.0041 {
                gate
            } else {
                self.noise_floor_rms.clamp(0.0005, 0.001)
            };
            if let Some(note) = self.sources.follow(
                peaks,
                targets,
                f64::from(floor) * std::f64::consts::SQRT_2,
                (self.now, self.locked_pair()),
                &best,
            ) {
                return Some(note);
            }
        } else {
            self.sources = Sources::default();
        }
        (best.score > 0.0).then_some(best)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hop(power: &[f64; 513]) -> Hop<'_> {
        Hop {
            power,
            bin_hz: 48_000.0 / 8192.0,
            rms: 0.10,
            targets_hz: [82.4, 110.0, 146.8, 196.0, 246.9, 329.6],
            manual: None,
            tolerance_cents: 4.0,
            noise_gate_rms: 0.004,
        }
    }

    #[test]
    fn strong_high_partial_survives_a_crowded_low_band() {
        let mut tracker = Tracker::new(0.0012);
        let mut psd = [0.0; BINS + 1];
        for k in (10..106).step_by(3) {
            psd[k] = 0.001;
        }
        psd[112] = 1.0;
        for _ in 0..2 {
            assert_eq!(tracker.process(hop(&psd), |_| false), Decision::Identifying);
        }
        assert!(matches!(
            tracker.process(hop(&psd), |_| false),
            Decision::Locked { index: 5, .. }
        ));
        assert!(tracker.background[112] > 0.0);
    }

    #[test]
    fn bleed_breaks_acquisition_and_manual_mismatch_has_no_direction() {
        let mut tracker = Tracker::new(0.0012);
        let mut psd = [0.0; BINS + 1];
        psd[19] = 1.0;
        for expected in [
            Decision::Identifying,
            Decision::Identifying,
            Decision::Muted,
            Decision::Identifying,
            Decision::Identifying,
            Decision::WrongString { target: 2 },
        ] {
            let mut input = hop(&psd);
            input.manual = Some(2);
            assert_eq!(
                tracker.process(input, |_| expected == Decision::Muted),
                expected
            );
            assert_eq!(tracker.measurement.is_none(), expected == Decision::Muted);
            if expected == (Decision::WrongString { target: 2 }) {
                let a = tracker.active().unwrap();
                assert_eq!(a.phase, PluckPhase::WrongString { target: 2 });
                assert_eq!(a.smoothed_hz, None);
                assert_eq!(tracker.locked_pair(), None);
                assert!(tracker.challenger().is_none());
            }
        }
    }

    #[test]
    fn wrong_string_stays_latched_without_oscillation_until_release() {
        let mut tracker = Tracker::new(0.0012);
        let mut psd = [0.0; BINS + 1];
        psd[19] = 1.0;
        let expected = [
            Decision::Identifying,
            Decision::Identifying,
            Decision::WrongString { target: 2 },
            Decision::WrongString { target: 2 },
            Decision::WrongString { target: 2 },
            Decision::WrongString { target: 2 },
            Decision::WrongString { target: 2 },
            Decision::WrongString { target: 2 },
            Decision::WrongString { target: 2 },
            Decision::WrongString { target: 2 },
        ];
        for (i, want) in expected.into_iter().enumerate() {
            let mut input = hop(&psd);
            input.manual = Some(2);
            assert_eq!(tracker.process(input, |_| false), want, "hop {i}");
            assert_eq!(tracker.locked_pair(), None, "hop {i} must never leak a lock");
        }
        // Silence releases the latch cleanly.
        let silent_psd = [0.0; BINS + 1];
        let mut silent = hop(&silent_psd);
        silent.rms = 0.0;
        silent.manual = Some(2);
        assert_eq!(tracker.process(silent, |_| false), Decision::Silent);
        assert!(tracker.active().is_none());
        assert!(tracker.challenger().is_none());
    }

    #[test]
    fn plain_tracker_repick_after_long_sustain_renews_id_and_acquires() {
        let targets = hop(&[0.; 513]).targets_hz;
        let add = |power: &mut [f64; 513], i: usize, amp: f64, cents: f64| {
            for h in 1..=3 {
                let bin = targets[i] * 2.0_f64.powf(cents / 1200.) * h as f64 / (48000. / 8192.);
                for (k, value) in power
                    .iter_mut()
                    .enumerate()
                    .skip(bin.round() as usize - 1)
                    .take(3)
                {
                    *value += (amp / h as f64).powi(2) * (-0.4 * (k as f64 - bin).powi(2)).exp();
                }
            }
        };
        for cents in [10.0, 19.0, 20.0] {
            let mut tracker = Tracker::new(0.0012);
            let mut sustain = [0.; 513];
            add(&mut sustain, 2, 0.04, 0.0);
            for _ in 0..48 {
                tracker.process(hop(&sustain), |_| false);
            }
            let old_id = tracker.active().unwrap().id;
            assert!(tracker.active().unwrap().held >= SETTLED);
            let mut repick = [0.; 513];
            add(&mut repick, 2, 0.12, cents);
            let mut saw_renew = false;
            for _ in 0..12 {
                let d = tracker.process(hop(&repick), |_| false);
                if matches!(d, Decision::Locked { index: 2, acquired: true, .. })
                    && tracker.active().unwrap().id > old_id
                {
                    saw_renew = true;
                    break;
                }
            }
            assert!(
                saw_renew,
                "confirmed +{cents}c re-pick after sustained plain lock must mint a new PluckId and emit acquired=true"
            );
        }
    }

    #[test]
    fn interrupted_acquisition_resets_acquiring_hops() {
        let mut tracker = Tracker::new(0.0012);
        let seq = [19usize, 19, 25, 19];
        let mut last = Decision::Silent;
        for (i, bin) in seq.into_iter().enumerate() {
            let mut psd = [0.0; BINS + 1];
            psd[bin] = 1.0;
            last = tracker.process(hop(&psd), |_| false);
            assert_eq!(last, Decision::Identifying, "hop {i} (bin {bin}) must not lock");
        }
        assert_eq!(last, Decision::Identifying);
        // Two more consecutive hops of bin 19 complete the 3-hop acquisition.
        let mut psd = [0.0; BINS + 1];
        psd[19] = 1.0;
        assert_eq!(tracker.process(hop(&psd), |_| false), Decision::Identifying);
        assert!(matches!(
            tracker.process(hop(&psd), |_| false),
            Decision::Locked { index: 1, acquired: true, .. }
        ));
    }

    #[test]
    fn fundamental_only_recovery_clears_residual_tail_after_transfer_stops() {
        let targets = hop(&[0.; 513]).targets_hz;
        let add = |power: &mut [f64; 513], i: usize, amp: f64| {
            for h in 1..=3 {
                let bin = targets[i] * h as f64 / (48000. / 8192.);
                for (k, value) in power
                    .iter_mut()
                    .enumerate()
                    .skip(bin.round() as usize - 1)
                    .take(3)
                {
                    *value += (amp / h as f64).powi(2) * (-0.4 * (k as f64 - bin).powi(2)).exp();
                }
            }
        };
        let mut tracker = Tracker::new(0.0012);
        let mut power = [0.; 513];
        add(&mut power, 5, 0.16); // E4
        let mut saw_d3 = false;
        for n in 0..48 {
            if n == 18 {
                add(&mut power, 2, 0.04); // quieter D3 transfer
            }
            let d = tracker.process(hop(&power), |_| false);
            if n >= 28 && matches!(d, Decision::Locked { index: 2, .. }) {
                saw_d3 = true;
            }
        }
        assert!(saw_d3, "quieter D3 transfer must acquire before stopping D3");
        // Stop D3; the lingering E4 tail must stay suppressed while residual holds.
        power.fill(0.0);
        add(&mut power, 5, 0.16);
        for _ in 0..21 {
            let d = tracker.process(hop(&power), |_| false);
            assert!(
                !matches!(d, Decision::Locked { .. }),
                "stopped D3 must suppress E4 tail: {d:?}"
            );
        }
        // Strong fundamental-only E4 stroke (bin 56 ≈ 328 Hz) must recover.
        power.fill(0.0);
        power[56] = 1.0;
        let mut recovered = false;
        for _ in 0..10 {
            if matches!(tracker.process(hop(&power), |_| false), Decision::Locked { index: 5, .. }) {
                recovered = true;
                break;
            }
        }
        assert!(recovered, "strong fundamental-only E4 recovery must not stay permanently suppressed as residual");
    }

    #[test]
    fn fading_unmasked_pluck_preserves_residual_mask() {
        let mut tracker = Tracker::new(0.0012);
        let mut power = [0.0; 513];
        power[56] = 0.04 * 0.04; // E4 (~328 Hz)
        for _ in 0..18 {
            tracker.process(hop(&power), |_| false);
        }
        // Loud D3 (bins 25 & 50) takes over unmasked for 30 hops.
        power[25] = 0.16 * 0.16;
        power[50] = 0.08 * 0.08;
        let mut saw_d3 = false;
        for _ in 0..30 {
            if matches!(tracker.process(hop(&power), |_| false), Decision::Locked { index: 2, .. }) {
                saw_d3 = true;
            }
        }
        assert!(saw_d3, "D3 must acquire before fade");
        // D3 fades for 1 hop then stops; unchanged E4 tail must stay suppressed.
        power[25] = 0.01 * 0.01;
        power[50] = 0.005 * 0.005;
        tracker.process(hop(&power), |_| false);
        power[25] = 0.0;
        power[50] = 0.0;
        for i in 0..10 {
            let d = tracker.process(hop(&power), |_| false);
            assert!(
                !matches!(d, Decision::Locked { .. }),
                "unchanged E4 tail must stay suppressed after D3 fades and stops (hop {i}): {d:?}"
            );
        }

        // Same scenario with an unrelated 1-hop A2 transient (bin 19, 0.10) during D3 fade:
        // the transient must NOT wipe E4's residual suppression mask.
        let mut t2 = Tracker::new(0.0012);
        let mut p2 = [0.0; 513];
        p2[56] = 0.04 * 0.04;
        for _ in 0..18 {
            t2.process(hop(&p2), |_| false);
        }
        p2[25] = 0.16 * 0.16;
        p2[50] = 0.08 * 0.08;
        let mut saw_d3_2 = false;
        for _ in 0..30 {
            if matches!(t2.process(hop(&p2), |_| false), Decision::Locked { index: 2, .. }) {
                saw_d3_2 = true;
            }
        }
        assert!(saw_d3_2, "D3 must acquire before fade+transient");
        p2[25] = 0.01 * 0.01;
        p2[50] = 0.005 * 0.005;
        p2[19] = 0.10 * 0.10; // 1-hop unrelated A2 transient
        t2.process(hop(&p2), |_| false);
        p2[19] = 0.0;
        p2[25] = 0.0;
        p2[50] = 0.0;
        for i in 0..10 {
            let d = t2.process(hop(&p2), |_| false);
            assert!(
                !matches!(d, Decision::Locked { .. }),
                "1-hop A2 transient must not clear E4 residual mask (hop {i}): {d:?}"
            );
        }
    }

    #[test]
    fn follows_a_turn_then_releases_on_silence() {
        let mut tracker = Tracker::new(0.0012);
        let mut psd = [0.0; BINS + 1];
        psd[19] = 1.0;
        for (offset, expected) in [(-8.0, 1), (8.0, 2), (0.0, 3)] {
            let mut result = Decision::Silent;
            for _ in 0..12 {
                let mut input = hop(&psd);
                input.bin_hz = 110.0 * 2.0_f64.powf(offset / 1200.0) / 19.0;
                result = tracker.process(input, |_| false);
            }
            let Decision::Locked {
                index,
                direction,
                cents,
                ..
            } = result
            else {
                panic!("lost pitch: {result:?}");
            };
            assert_eq!((index, direction), (1, expected));
            assert!((cents - offset).abs() < 1.0);
        }
        let mut silence = hop(&[0.0; BINS + 1]);
        silence.rms = 0.0;
        assert_eq!(tracker.process(silence, |_| false), Decision::Silent);
    }

    #[test]
    fn low_string_cannot_claim_an_octave_up_pluck() {
        let mut tracker = Tracker::new(0.0012);
        for (bin, index) in [(13, 0), (26, 2)] {
            let mut psd = [0.0; BINS + 1];
            psd[bin] = 1.0;
            let mut result = Decision::Silent;
            for _ in 0..4 {
                let mut input = hop(&psd);
                input.targets_hz[0] = 73.4;
                input.bin_hz = 73.4 / 13.0;
                result = tracker.process(input, |_| false);
            }
            assert!(
                matches!(result, Decision::Locked { index: i, direction: 3, .. } if i == index)
            );
        }
    }

    // In both playing orders, the last attack owns
    // the live reading, even 12 dB below a sustained string.
    #[test]
    fn transfers_to_quieter_strings_without_a_silent_gap() {
        let targets = hop(&[0.; 513]).targets_hz;
        let add = |power: &mut [f64; 513], i: usize, amp: f64, cents: f64| {
            for h in 1..=3 {
                let bin = targets[i] * 2.0_f64.powf(cents / 1200.) * h as f64 / (48000. / 8192.);
                for (k, value) in power
                    .iter_mut()
                    .enumerate()
                    .skip(bin.round() as usize - 1)
                    .take(3)
                {
                    *value += (amp / h as f64).powi(2) * (-0.4 * (k as f64 - bin).powi(2)).exp();
                }
            }
        };
        for cents in [-20., 0., 20.] {
            for first in 0..6 {
                for second in (0..6).filter(|&s| s != first) {
                    let mut tracker = Tracker::new(0.0012);
                    let mut smart = AutoTuner::new(0.0012);
                    for i in 0..6 {
                        let mut power = [0.; 513];
                        add(&mut power, i, 0.16, -cents);
                        for _ in 0..12 {
                            smart.process(hop(&power), |_| false);
                        }
                    }
                    assert_eq!(smart.detected_capo(), Some(0));
                    let mut power = [0.; 513];
                    add(&mut power, first, 0.16, -cents);
                    for n in 0..48 {
                        if n == 18 {
                            add(&mut power, second, 0.04, cents);
                        }
                        let plain = tracker.process(hop(&power), |_| false);
                        let auto = smart.process(hop(&power), |_| false);
                        if n >= 28 {
                            for d in [plain, auto] {
                                assert!(
                                    matches!(d, Decision::Locked { index, cents:offset, .. } if index == second && (offset-cents).abs() < 4.),
                                    "{first} -> {second}: {d:?}"
                                );
                            }
                        }
                    }
                    let cell = smart.string_cents(second).expect("new reading");
                    assert!(
                        (cell - cents).abs() < 4.,
                        "{first} -> {second}, {cents}: {cell}"
                    );
                    // A small change is inside the continuity tolerance;
                    // only renewed partials distinguish it from the first pluck.
                    let mut cell = cell;
                    if cents == 0. {
                        power.fill(0.);
                        add(&mut power, first, 0.16, -cents);
                        add(&mut power, second, 0.12, 10.);
                        for _ in 0..25 {
                            smart.process(hop(&power), |_| false);
                        }
                        cell = smart.string_cents(second).unwrap();
                        assert!(
                            (cell - 10.).abs() < 4.,
                            "repeat {first} -> {second}: {cell}"
                        );
                    }
                    // A stopped second string does not mean the first was struck again.
                    power.fill(0.);
                    add(&mut power, first, 0.16, -cents);
                    for _ in 0..21 {
                        let plain = tracker.process(hop(&power), |_| false);
                        let auto = smart.process(hop(&power), |_| false);
                        for d in [plain, auto] {
                            assert!(
                                !matches!(d, Decision::Locked { .. }),
                                "tail after {first} -> {second}: {d:?}"
                            );
                        }
                    }
                    assert_eq!(smart.string_cents(second), Some(cell));
                    // A genuine new stroke must recover without a timer or reset.
                    add(&mut power, first, 0.50, -cents);
                    let mut decision = Decision::Silent;
                    for _ in 0..8 {
                        decision = tracker.process(hop(&power), |_| false);
                    }
                    assert!(matches!(decision, Decision::Locked { index, .. } if index == first));
                }
            }
        }
    }

    #[test]
    fn inv_no_aba_theft_and_no_pending_shadow() {
        let mut tracker = Tracker::new(0.0012);
        let targets = [82.4, 110.0, 146.8, 196.0, 246.9, 329.6];
        for _ in 0..5 {
            tracker.begin(None);
            tracker.advance(Some(2), 146.8, 146.8, false, false, false);
        }
        let a = tracker.active().unwrap();
        assert_eq!(a.phase, PluckPhase::Locked);
        let mut settled = a;
        settled.settlement.mark_settled(5, Some(2));
        tracker.active = Some(settled);

        // 1-hop and 2-hop competitor B in isolated challenger leaves active untouched.
        for expected_hops in 1..=2 {
            tracker.begin(None);
            let out = tracker.advance(Some(0), 82.4, 82.4, false, false, false);
            assert_eq!(out.phase, PluckPhase::Acquiring { hops: expected_hops });
            assert_eq!(tracker.active().unwrap().id, a.id);
            assert_eq!(tracker.active().unwrap().phase, PluckPhase::Locked);
            assert_eq!(tracker.active().unwrap().held, a.held);
            assert_eq!(tracker.active().unwrap().hz, a.hz);
            assert!(tracker.active().unwrap().settlement.is_settled());
            assert_eq!(tracker.challenger().unwrap().hops, expected_hops);
        }

        // Next hop returns to A (within 1.2%): drops challenger, keeps A's ID, held, settlement!
        tracker.begin(None);
        let out = tracker.advance(Some(2), 146.9, 146.9, false, false, false);
        assert_eq!(out.id, a.id);
        assert_eq!(out.phase, PluckPhase::Locked);
        assert_eq!(out.held, a.held + 1);
        assert!(out.settlement.is_settled());
        assert!(tracker.challenger().is_none());

        // A >=1% pitch move restarts `held = 1` without rolling back monotonic Settlement.
        tracker.begin(None);
        let moved = tracker.advance(Some(2), 148.5, 148.5, false, false, false);
        assert_eq!(moved.id, a.id);
        assert_eq!(moved.held, 1);
        assert!(moved.settlement.is_settled());

        // Also verify an unsettled Locked active keeps phase == Locked on a 1-hop challenger (kills M15).
        let mut unsettled = Tracker::new(0.0012);
        for _ in 0..4 {
            unsettled.begin(None);
            unsettled.advance(Some(2), 146.8, 146.8, false, false, false);
        }
        assert_eq!(unsettled.active().unwrap().phase, PluckPhase::Locked);
        unsettled.begin(None);
        let chall = unsettled.advance(Some(0), 82.4, 82.4, false, false, false);
        assert_eq!(chall.phase, PluckPhase::Acquiring { hops: 1 });
        assert_eq!(unsettled.active().unwrap().phase, PluckPhase::Locked);

        let d = tracker.project_decision(out, &targets, 4.0, false);
        assert!(matches!(d, Decision::Locked { index: 2, acquired: false, .. }));
    }

    #[test]
    fn inv_no_slot_remint_and_no_cross_pluck_hz_corruption() {
        let mut tracker = Tracker::new(0.0012);
        for _ in 0..4 {
            tracker.begin(None);
            tracker.advance(Some(2), 146.8, 146.8, false, false, false);
        }
        let orig = tracker.active().unwrap();
        tracker.record_settlement(orig.id, 4, Some(2));

        // Continuous pitch (< 1.2%) with changed slot reattributes in place, NO remint.
        tracker.begin(None);
        let out = tracker.advance(Some(3), 147.2, 147.2, false, false, false);
        assert_eq!(out.id, orig.id);
        assert_eq!(out.slot, Some(3));
        assert!(out.settlement.is_settled());
        assert_eq!(out.held, orig.held + 1);

        // Discontinuous raw alias (D3 -> E2, 43%) cannot overwrite active.hz.
        tracker.begin(None);
        let out = tracker.advance(Some(2), 82.4, 82.4, false, false, false);
        assert_eq!(out.phase, PluckPhase::Acquiring { hops: 1 });
        assert_eq!(tracker.active().unwrap().id, orig.id);
        assert_eq!(tracker.active().unwrap().hz, 147.2);
        assert!(tracker.active().unwrap().settlement.is_settled());

        // 3 consecutive hops of E2 promote challenger with new strictly larger PluckId and held=3.
        tracker.begin(None);
        tracker.advance(Some(0), 82.4, 82.4, false, false, false);
        tracker.begin(None);
        tracker.advance(Some(0), 82.4, 82.4, false, false, false);
        tracker.begin(None);
        let promoted = tracker.advance(Some(0), 82.4, 82.4, false, false, false);
        assert!(promoted.id > orig.id);
        assert_eq!(promoted.phase, PluckPhase::Locked);
        assert_eq!(promoted.slot, Some(0));
        assert_eq!(promoted.held, 3);
        assert_eq!(promoted.settlement, Settlement::Unsettled);
        assert!(promoted.acquired);
        assert!(tracker.challenger().is_none());
    }

    #[test]
    fn inv_monotonic_settlement_and_wrong_string_clean_release() {
        let mut s = Settlement::Unsettled;
        assert!(!s.is_settled());
        assert!(s.mark_settled(10, Some(1)));
        assert!(!s.mark_settled(11, Some(2)));
        assert_eq!(s, Settlement::Settled { tick: 10, slot: Some(1) });
        s.reattribute_slot(Some(3));
        assert_eq!(s, Settlement::Settled { tick: 10, slot: Some(3) });
        s.mark_refined(false);
        assert_eq!(
            s,
            Settlement::Refined {
                tick: 10,
                slot: Some(3),
                refinements: 1,
                retuned: false,
            }
        );
        s.mark_refined(true);
        assert_eq!(
            s,
            Settlement::Refined {
                tick: 10,
                slot: Some(3),
                refinements: 1,
                retuned: true,
            }
        );

        // WrongString via challenger promotion latches WrongString, clears smoothed_hz/lock/challenger.
        let mut tracker = Tracker::new(0.0012);
        tracker.begin(Some(2));
        for _ in 0..3 {
            tracker.begin(Some(2));
            tracker.advance(Some(2), 146.8, 146.8, false, false, false);
        }
        assert!(tracker.active().is_some());
        for _ in 0..2 {
            tracker.begin(Some(2));
            let o = tracker.advance(Some(0), 82.4, 82.4, false, false, false);
            assert_eq!(o.wrong_string, None);
            assert!(tracker.active().is_some());
            assert!(tracker.challenger().is_some());
        }
        tracker.begin(Some(2));
        let o = tracker.advance(Some(0), 82.4, 82.4, false, false, false);
        assert_eq!(o.wrong_string, Some(2));
        let latched = tracker.active().unwrap();
        assert_eq!(latched.phase, PluckPhase::WrongString { target: 2 });
        assert_eq!(latched.smoothed_hz, None);
        assert_eq!(tracker.locked_pair(), None);
        assert!(tracker.challenger().is_none());

        // Stale Sources::onset (id <= active.id) must never steal or renew active (kills M1).
        let mut stale = Tracker::new(0.0012);
        for _ in 0..4 {
            stale.begin(None);
            stale.advance(Some(2), 146.8, 146.8, false, false, false);
        }
        let active = stale.active().unwrap();
        let mut s = Sources::default();
        s.seed_onset_for_test(active.id, 2, 146.8);
        stale.sources = s;
        stale.begin(None);
        let kept = stale.advance(Some(2), 146.8, 146.8, false, false, false);
        assert_eq!(kept.id, active.id);
        assert_eq!(kept.origin, PluckOrigin::Direct);
        assert_eq!(kept.held, active.held + 1);
    }

    #[test]
    fn plain_mode_3_hop_chaotic_attack_preserves_locked_incumbent() {
        // Reproduces 389415 plain @27560: 3 chaotic non-matching hops (B3/G3/B3) must
        // NOT retire Locked E2 in plain `Tracker::process` (retire_chaotic = false),
        // keeping `smoothed_hz` intact for `measure()` continuity (kills M-W3a).
        let mut tracker = Tracker::new(0.0012);
        let mut psd = [0.0; BINS + 1];
        psd[42] = 1.0;
        psd[84] = 0.5;
        let run = |t: &mut Tracker, hz: f64| {
            let mut h = hop(&psd);
            h.bin_hz = hz / 42.0;
            t.process(h, |_| false)
        };
        let mut locked = Decision::Silent;
        for _ in 0..8 {
            locked = run(&mut tracker, 82.0);
        }
        assert!(matches!(locked, Decision::Locked { index: 0, .. }), "got {locked:?}");
        let orig_id = tracker.active().unwrap().id;
        let orig_smoothed = tracker.active().unwrap().smoothed_hz;
        for hz in [248.17, 203.35, 247.56] {
            let d = run(&mut tracker, hz);
            assert_eq!(d, Decision::Identifying);
            let a = tracker.active().unwrap();
            assert_eq!(a.id, orig_id);
            assert_eq!(a.phase, PluckPhase::Locked);
            assert_eq!(a.smoothed_hz, orig_smoothed);
        }
        let resumed = run(&mut tracker, 82.4);
        assert!(
            matches!(resumed, Decision::Locked { index: 0, acquired: false, .. }),
            "returning E2 must resume Locked immediately, got {resumed:?}"
        );
        assert_eq!(tracker.active().unwrap().id, orig_id);
    }

    #[test]
    fn wrong_string_stays_latched_across_non_target_midpoint_wobble() {
        // Codex #4003 P1: UKULELE manual=Some(1) latches WrongString on 415 Hz;
        // alternating 416 Hz <-> 415 Hz (0.24%) across the G4/A4 midpoint must stay
        // latched on WrongString { target: 1 } without oscillating (kills M-W3d).
        let targets = tuning::frequencies(tuning::UKULELE, 440.0);
        let mut tracker = Tracker::new(0.0012);
        let mut run = |hz: f64| {
            tracker.begin(Some(1));
            let slot = {
                let mut best = (0usize, f64::MAX);
                for (i, &t) in targets.iter().enumerate() {
                    let c = (1200.0 * (hz / t).log2()).abs();
                    if c < best.1 {
                        best = (i, c);
                    }
                }
                Some(best.0)
            };
            let out = tracker.advance(slot, hz, hz, false, false, false);
            let decision = if let Some(target) = out.wrong_string {
                Decision::WrongString { target }
            } else {
                tracker.project_decision(out, &targets, 5.0, false)
            };
            (slot, decision)
        };
        let mut latched = Decision::Silent;
        for _ in 0..12 {
            latched = run(415.0).1;
        }
        assert_eq!(latched, Decision::WrongString { target: 1 });
        for i in 0..6 {
            let hz = if i % 2 == 0 { 416.0 } else { 415.0 };
            let (slot, d) = run(hz);
            let expected_slot = if i % 2 == 0 { Some(3) } else { Some(0) };
            assert_eq!(slot, expected_slot);
            assert_eq!(
                d,
                Decision::WrongString { target: 1 },
                "hop {i} at {hz} Hz oscillated instead of staying latched"
            );
        }
    }

    fn hann_spectrum(harmonics: &[(f64, f64)], noise_floor_power: f64) -> [f64; BINS + 1] {
        let df = 48_000.0 / 8192.0;
        let sinc = |x: f64| {
            if x.abs() < 1e-12 {
                1.0
            } else {
                let px = std::f64::consts::PI * x;
                px.sin() / px
            }
        };
        let mut psd = [noise_floor_power; BINS + 1];
        for &(freq, db) in harmonics {
            let amp = 10.0_f64.powf(db / 20.0);
            let center = freq / df;
            let lo = (center.floor() as isize - 8).max(0) as usize;
            let hi = (center.ceil() as usize + 8).min(BINS);
            for (k, bin) in psd.iter_mut().enumerate().take(hi + 1).skip(lo) {
                let d = k as f64 - center;
                let w = 0.5 * sinc(d) + 0.25 * sinc(d - 1.0) + 0.25 * sinc(d + 1.0);
                *bin += (amp * w).powi(2);
            }
        }
        psd
    }

    #[test]
    fn weak_h1_low_e_never_aliases_to_d3_or_g3_across_detuning() {
        let profiles: &[(&str, &[(f64, f64)])] = &[
            (
                "h1=-35dB_h3=-25dB_h4=-22dB_h5=-35dB",
                &[(1.0, -35.0), (2.0, 0.0), (3.0, -25.0), (4.0, -22.0), (5.0, -35.0)],
            ),
            (
                "h1=-16dB_h3=-22dB_h4=-14dB_no_h5",
                &[(1.0, -16.0), (2.0, 0.0), (3.0, -22.0), (4.0, -14.0)],
            ),
        ];
        for &(label, rel) in profiles {
            for cents in [-150.0, -100.0, -70.0, 0.0, 60.0, 100.0, 130.0, 150.0, 180.0] {
                let f0 = 82.4 * 2.0_f64.powf(cents / 1200.0);
                let mut hs = [(0.0_f64, 0.0_f64); 5];
                for (i, &(h, db)) in rel.iter().enumerate() {
                    hs[i] = (h * f0, db);
                }
                let psd = hann_spectrum(&hs[..rel.len()], 1e-6);
                let mut tracker = Tracker::new(0.0012);
                let mut locked_hops = 0usize;
                for h_idx in 0..12 {
                    let d = tracker.process(hop(&psd), |_| false);
                    if let Decision::Locked { index, .. } = d {
                        locked_hops += 1;
                        assert_eq!(
                            index, 0,
                            "profile={label} cents={cents} hop={h_idx}: expected 6E (0), got {d:?}"
                        );
                    }
                }
                assert!(
                    locked_hops > 0,
                    "profile={label} cents={cents}: never locked onto 6E"
                );
            }
        }
    }

    #[test]
    fn detuned_upper_strings_never_invent_phantom_sub_octaves() {
        let targets = hop(&[0.0; BINS + 1]).targets_hz;
        let cases: &[(&str, usize, f64)] = &[
            ("2B -185c", 4, 246.9 * 2.0_f64.powf(-185.0 / 1200.0)),
            ("2B -150c", 4, targets[4] * 2.0_f64.powf(-150.0 / 1200.0)),
            ("1E -200c", 5, targets[5] * 2.0_f64.powf(-200.0 / 1200.0)),
            ("3G -180c", 3, targets[3] * 2.0_f64.powf(-180.0 / 1200.0)),
            ("4D +30c", 2, targets[2] * 2.0_f64.powf(30.0 / 1200.0)),
        ];
        for &(label, want_idx, f0) in cases {
            let hs = [(f0, 0.0), (2.0 * f0, -6.0), (3.0 * f0, -12.0), (4.0 * f0, -18.0)];
            let psd = hann_spectrum(&hs, 1e-6);
            let mut tracker = Tracker::new(0.0012);
            let mut locked_hops = 0usize;
            for h_idx in 0..12 {
                let d = tracker.process(hop(&psd), |_| false);
                if let Decision::Locked { index, .. } = d {
                    locked_hops += 1;
                    assert_eq!(
                        index, want_idx,
                        "case={label} ({f0:.2} Hz) hop={h_idx}: expected {want_idx}, got {d:?}"
                    );
                }
            }
            assert!(locked_hops > 0, "case={label} ({f0:.2} Hz): never locked");
        }
    }

    #[test]
    fn drop_d_weak_h1_d2_locks_d2_not_d3() {
        let targets = [73.416192, 110.0, 146.832384, 195.9977, 246.94165, 329.627557];
        for cents in [-25.0_f64, 0.0, 25.0] {
            let f0 = targets[0] * 2.0_f64.powf(cents / 1200.0);
            let hs = [
                (f0, 20.0 * 0.15_f64.log10()),
                (2.0 * f0, 0.0),
                (3.0 * f0, 20.0 * 0.2_f64.log10()),
                (4.0 * f0, 20.0 * 0.3_f64.log10()),
            ];
            let psd = hann_spectrum(&hs, 1e-6);
            let mut tracker = Tracker::new(0.0012);
            let mut locked_hops = 0usize;
            for h_idx in 0..20 {
                let mut h = hop(&psd);
                h.targets_hz = targets;
                let d = tracker.process(h, |_| false);
                if let Decision::Locked { index, .. } = d {
                    locked_hops += 1;
                    assert_eq!(
                        index, 0,
                        "drop-d weak-H1 D2 cents={cents} hop={h_idx}: expected D2 (0), got {d:?}"
                    );
                }
            }
            assert!(
                locked_hops > 0,
                "drop-d weak-H1 D2 cents={cents}: never locked onto D2"
            );
        }
    }

    #[test]
    fn sharp_weak_h1_a2_plus_100c_locks_a2_not_b3() {
        let targets = hop(&[0.0; BINS + 1]).targets_hz;
        let f0 = 110.0 * 2.0_f64.powf(100.0 / 1200.0);
        let hs = [
            (f0, 20.0 * 0.15_f64.log10()),
            (2.0 * f0, 0.0),
            (3.0 * f0, 20.0 * 0.2_f64.log10()),
            (4.0 * f0, 20.0 * 0.3_f64.log10()),
        ];
        let psd = hann_spectrum(&hs, 1e-6);
        let mut tracker = Tracker::new(0.0012);
        let mut locked_hops = 0usize;
        for h_idx in 0..20 {
            let mut h = hop(&psd);
            h.targets_hz = targets;
            let d = tracker.process(h, |_| false);
            if let Decision::Locked { index, .. } = d {
                locked_hops += 1;
                assert_eq!(
                    index, 1,
                    "sharp weak-H1 A2 +100c ({f0:.2} Hz) hop={h_idx}: expected A2 (1), got {d:?}"
                );
            }
        }
        assert!(
            locked_hops > 0,
            "sharp weak-H1 A2 +100c ({f0:.2} Hz): never locked onto A2"
        );
    }

    #[test]
    fn perfect_fifth_pair_never_fabricates_phantom_sub_octave() {
        let targets = hop(&[0.0; BINS + 1]).targets_hz;
        let df = 48_000.0 / 8192.0;
        // 3:2 fifth (222.656 Hz + 333.984 Hz equal-amplitude peaks, zero H1/H5).
        let mut fifth_psd = [0.0; BINS + 1];
        fifth_psd[38] = 1.0; // 38 * df = 222.656 Hz
        fifth_psd[57] = 1.0; // 57 * df = 333.984 Hz
        for manual in [None, Some(1)] {
            let mut tracker = Tracker::new(0.0012);
            for h_idx in 0..12 {
                let mut h = hop(&fifth_psd);
                h.targets_hz = targets;
                h.manual = manual;
                let d = tracker.process(h, |_| false);
                if let Decision::Locked { hz, .. } = d {
                    assert!(
                        hz > 150.0,
                        "manual={manual:?} hop={h_idx}: 3:2 fifth fabricated phantom sub-octave {d:?}"
                    );
                }
            }
        }
        // Single bin-29 peak (169.922 Hz, 247.18c from D3): must never fold to unsupported 84.961 Hz.
        let mut bin29_psd = [0.0; BINS + 1];
        bin29_psd[29] = 1.0;
        let mut tracker = Tracker::new(0.0012);
        for h_idx in 0..12 {
            let mut h = hop(&bin29_psd);
            h.bin_hz = df;
            h.targets_hz = targets;
            let d = tracker.process(h, |_| false);
            if let Decision::Locked { hz, .. } = d {
                assert!(
                    hz > 150.0,
                    "hop={h_idx}: bin-29 single peak folded to unsupported sub-octave {d:?}"
                );
            }
        }
    }

    #[test]
    fn body_coupled_flat_h1_on_d3_and_sharp_h1_on_g3_track_concordant_upper_harmonics() {
        let targets = hop(&[0.0; BINS + 1]).targets_hz;
        let cents_scale = |c: f64| 2.0_f64.powf(c / 1200.0);

        // Case 1: D3 with body-coupled flat H1 (-13.5c, 5x stronger than H2), H2 (+1.0c), H3 (+2.2c).
        let d3 = 146.832_384_f64;
        let d3_hs = [
            (d3 * cents_scale(-13.5), 0.0),
            (2.0 * d3 * cents_scale(1.0), 20.0 * 0.2_f64.log10()),
            (3.0 * d3 * cents_scale(2.2), 20.0 * 0.1_f64.log10()),
        ];
        let d3_psd = hann_spectrum(&d3_hs, 1e-6);
        let mut tracker = Tracker::new(0.0012);
        let mut d3_locked = None;
        for _ in 0..20 {
            let mut h = hop(&d3_psd);
            h.targets_hz = targets;
            if let Decision::Locked { index, hz, .. } = tracker.process(h, |_| false) {
                assert_eq!(index, 2, "expected D3 (2), got index {index}");
                d3_locked = Some(hz);
            }
        }
        let d3_hz = d3_locked.expect("D3 must lock");
        let d3_c = 1200.0 * (d3_hz / d3).log2();
        assert!(
            d3_c.abs() <= 3.5,
            "body-coupled flat H1 pulled D3 off true H2/H3 pitch: {d3_c:+.2}c ({d3_hz:.2} Hz)"
        );

        // Case 2: G3 with body-coupled sharp H1 (+10.2c), H2 (+1.8c), H3 (+3.0c), H4 (+2.5c).
        let g3 = 195.997_718_f64;
        let g3_hs = [
            (g3 * cents_scale(10.2), 0.0),
            (2.0 * g3 * cents_scale(1.8), 20.0 * 0.45_f64.log10()),
            (3.0 * g3 * cents_scale(3.0), 20.0 * 0.35_f64.log10()),
            (4.0 * g3 * cents_scale(2.5), 20.0 * 0.15_f64.log10()),
        ];
        let g3_psd = hann_spectrum(&g3_hs, 1e-6);
        let mut tracker2 = Tracker::new(0.0012);
        let mut g3_locked = None;
        for _ in 0..20 {
            let mut h = hop(&g3_psd);
            h.targets_hz = targets;
            if let Decision::Locked { index, hz, .. } = tracker2.process(h, |_| false) {
                assert_eq!(index, 3, "expected G3 (3), got index {index}");
                g3_locked = Some(hz);
            }
        }
        let g3_hz = g3_locked.expect("G3 must lock");
        let g3_c = 1200.0 * (g3_hz / g3).log2();
        assert!(
            g3_c.abs() <= 3.5,
            "body-coupled sharp H1 pulled G3 off true H2/H3/H4 pitch: {g3_c:+.2}c ({g3_hz:.2} Hz)"
        );
    }

    #[test]
    fn unmatched_upper_harmonics_keep_h1_pitch() {
        let targets = hop(&[0.0; BINS + 1]).targets_hz;
        let cents_scale = |c: f64| 2.0_f64.powf(c / 1200.0);
        // 5A-like spectrum: H1 and H3 agree near -14.5c while H2 is shifted -6.3c below them (-20.8c).
        let a2 = 110.0;
        let hs = [
            (a2 * cents_scale(-14.4), 0.0),
            (2.0 * a2 * cents_scale(-20.8), 20.0 * 0.2_f64.log10()),
            (3.0 * a2 * cents_scale(-15.0), 20.0 * 0.34_f64.log10()),
        ];
        let psd = hann_spectrum(&hs, 1e-6);
        let mut tracker = Tracker::new(0.0012);
        let mut locked = None;
        for _ in 0..20 {
            let mut h = hop(&psd);
            h.targets_hz = targets;
            if let Decision::Locked { index, hz, .. } = tracker.process(h, |_| false) {
                assert_eq!(index, 1, "expected A2 (1), got index {index}");
                locked = Some(hz);
            }
        }
        let hz = locked.expect("A2 must lock");
        let c = 1200.0 * (hz / a2).log2();
        // With H1 kept, weighted consensus sits near -15.5c (not pulled down near -19c).
        assert!(
            (-17.5..=-13.5).contains(&c),
            "expected H1 kept for 5A consensus near -15.5c, got {c:+.2}c"
        );
    }

    #[test]
    fn midpoint_hysteresis_prevents_d3_g3_ping_pong_on_continuous_glide() {
        let targets = hop(&[0.0; BINS + 1]).targets_hz;
        let mut tracker = Tracker::new(0.0012);
        // Lock on D3 (146.8 Hz) first, then glide smoothly up through the equidistant
        // midpoint between D3 (+250c) and G3 (-250c) near 169.8 Hz.
        let mut hz = 146.8_f64;
        for _ in 0..8 {
            let psd = hann_spectrum(&[(hz, 0.0), (2.0 * hz, -6.0), (3.0 * hz, -12.0)], 1e-6);
            let mut h = hop(&psd);
            h.targets_hz = targets;
            let _ = tracker.process(h, |_| false);
        }
        assert_eq!(tracker.locked_pair().map(|(s, _)| s), Some(2));
        while hz < 170.5 {
            hz *= 1.02;
            let psd = hann_spectrum(&[(hz, 0.0), (2.0 * hz, -6.0), (3.0 * hz, -12.0)], 1e-6);
            let mut h = hop(&psd);
            h.targets_hz = targets;
            let d = tracker.process(h, |_| false);
            if let Decision::Locked { index, .. } = d {
                assert_eq!(index, 2, "midpoint glide at {hz:.1} Hz ping-ponged to slot {index}");
            }
        }
    }

    #[test]
    fn extreme_detune_attack_blip_requires_three_confirming_hops() {
        let targets = hop(&[0.0; BINS + 1]).targets_hz;
        let mut tracker = Tracker::new(0.0012);
        // Single 1-hop S4 +204c attack transient (165.2 Hz) must return Identifying, not Locked S4.
        let blip_psd = hann_spectrum(&[(165.2, 0.0), (330.4, -18.0)], 1e-6);
        let mut h = hop(&blip_psd);
        h.targets_hz = targets;
        assert_eq!(tracker.process(h, |_| false), Decision::Identifying);
        assert_eq!(tracker.process(hop(&blip_psd), |_| false), Decision::Identifying);
    }

    #[test]
    fn missing_h1_6e_with_dominant_h5_and_h3_locks_s6_never_s2_or_s3() {
        let targets = hop(&[0.0; BINS + 1]).targets_hz;
        // (a) Dominant H5 (412 Hz) with missing H1: never phantom H5/2 (S3 = 206 Hz).
        let mut tracker = Tracker::new(0.0012);
        let h5_dom = hann_spectrum(
            &[(164.8, -10.0), (247.2, -11.0), (329.6, -15.0), (412.0, 0.0)],
            1e-8,
        );
        let mut locked = None;
        for _ in 0..6 {
            let mut h = hop(&h5_dom);
            h.targets_hz = targets;
            if let Decision::Locked { index, hz, .. } = tracker.process(h, |_| false) {
                locked = Some((index, hz));
            }
        }
        assert_eq!(locked.map(|(i, _)| i), Some(0), "expected S6 (0), got {locked:?}");

        // (b) 6E -120c (76.8 Hz) with dominant H3 (230.4 Hz) + H2/H4/H5: never hijack to S2.
        let mut tracker2 = Tracker::new(0.0012);
        let h3_dom = hann_spectrum(
            &[
                (76.8, -14.0),
                (153.6, -4.0),
                (230.4, 0.0),
                (307.2, -5.0),
                (384.0, -8.0),
            ],
            1e-8,
        );
        let mut locked2 = None;
        for _ in 0..6 {
            let mut h = hop(&h3_dom);
            h.targets_hz = targets;
            if let Decision::Locked { index, hz, .. } = tracker2.process(h, |_| false) {
                locked2 = Some((index, hz));
            }
        }
        assert_eq!(locked2.map(|(i, _)| i), Some(0), "expected S6 (0), got {locked2:?}");

        // (c) Pure 2B pluck (246.94 Hz + 493.88 Hz + 740.82 Hz) locks S2 cleanly.
        let mut tracker3 = Tracker::new(0.0012);
        let pure_2b = hann_spectrum(&[(246.94, 0.0), (493.88, -6.0), (740.82, -12.0)], 1e-8);
        let mut locked3 = None;
        for _ in 0..6 {
            let mut h = hop(&pure_2b);
            h.targets_hz = targets;
            if let Decision::Locked { index, .. } = tracker3.process(h, |_| false) {
                locked3 = Some(index);
            }
        }
        assert_eq!(locked3, Some(4), "expected pure 2B to lock S2 (4), got {locked3:?}");
    }

    #[test]
    fn octave_up_guard_prefers_flat_6e_over_sharp_d3_but_keeps_true_sharp_d3() {
        let targets = tuning::frequencies(tuning::GUITAR, 440.0);
        let df = 48_000.0 / 4096.0;
        let sinc = |x: f64| {
            if x.abs() < 1e-12 {
                1.0
            } else {
                let px = std::f64::consts::PI * x;
                px.sin() / px
            }
        };
        let make_psd = |hs: &[(f64, f64)]| {
            let mut psd = [1e-7; BINS + 1];
            for &(freq, db) in hs {
                let amp = 10.0_f64.powf(db / 20.0);
                let center = freq / df;
                let lo = (center.floor() as isize - 6).max(0) as usize;
                let hi = (center.ceil() as usize + 6).min(BINS);
                for (k, bin) in psd.iter_mut().enumerate().take(hi + 1).skip(lo) {
                    let d = k as f64 - center;
                    let w = 0.5 * sinc(d) + 0.25 * sinc(d - 1.0) + 0.25 * sinc(d + 1.0);
                    *bin += (amp * w).powi(2);
                }
            }
            psd
        };
        // ce82-like flat 6E (78.4 Hz): dominant H2=156.8 Hz (+115c of D3), weak H1=-26 dB, H3=-25 dB.
        let flat_6e = make_psd(&[
            (78.4, -26.0),
            (156.8, 0.0),
            (235.2, -25.0),
            (313.6, -30.0),
        ]);
        let mut tracker = Tracker::new(0.0012);
        let mut locked = None;
        for _ in 0..8 {
            let h = Hop {
                power: &flat_6e,
                bin_hz: df,
                rms: 0.10,
                targets_hz: targets,
                manual: None,
                tolerance_cents: 3.0,
                noise_gate_rms: 0.0018,
            };
            if let Decision::Locked { index, hz, .. } = tracker.process(h, |_| false) {
                locked = Some((index, hz));
            }
        }
        assert_eq!(locked.map(|(i, _)| i), Some(0), "expected S6 (0), got {locked:?}");

        // Genuine D3 tuned +115c (156.8 Hz) has NO 78.4 Hz or 235.2 Hz sub-series -> stays S4 (2).
        let true_d3 = make_psd(&[(156.8, 0.0), (313.6, -8.0), (470.4, -14.0)]);
        let mut tracker2 = Tracker::new(0.0012);
        let mut locked2 = None;
        for _ in 0..8 {
            let h = Hop {
                power: &true_d3,
                bin_hz: df,
                rms: 0.10,
                targets_hz: targets,
                manual: None,
                tolerance_cents: 3.0,
                noise_gate_rms: 0.0018,
            };
            if let Decision::Locked { index, hz, .. } = tracker2.process(h, |_| false) {
                locked2 = Some((index, hz));
            }
        }
        assert_eq!(locked2.map(|(i, _)| i), Some(2), "expected true sharp D3 (2), got {locked2:?}");
    }

    #[test]
    fn hop_scaling_adapts_hold_and_noise_hysteresis_at_10ms_vs_20ms() {
        let mut t10 = Tracker::new(0.0012);
        t10.set_hop_dt_us(10_000);
        assert_eq!(t10.acq_hold_hops(), 6);
        assert_eq!(t10.extreme_detune_hold_hops(), 6);
        assert_eq!(t10.settled_hops(), 20);
        for i in 0..11 {
            let err = t10.gate_rms(0.01, 0.0018, None::<()>, false).unwrap_err();
            assert_eq!(err, Decision::Identifying, "10ms hop {i} (<120ms) flashed Noise");
        }
        assert_eq!(
            t10.gate_rms(0.01, 0.0018, None::<()>, false).unwrap_err(),
            Decision::Noise
        );

        let mut t20 = Tracker::new(0.0012);
        t20.set_hop_dt_us(20_000);
        assert_eq!(t20.acq_hold_hops(), 3);
        assert_eq!(t20.extreme_detune_hold_hops(), 3);
        assert_eq!(t20.settled_hops(), 10);
        assert_eq!(
            t20.gate_rms(0.01, 0.0018, None::<()>, false).unwrap_err(),
            Decision::Noise
        );
    }
}
