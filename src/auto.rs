use crate::{
    pitch::{spectrum_in_range_pv, Spectrum},
    AnalyzedFrame, Decision, Hop, Measurement, Tracker, BINS, EXTREME_DETUNE_CENTS,
    LEGACY_HOP_DT_US, MIN_ACQ_CONFIDENCE, MIN_ACQ_HARMONIC_FIT, MPM_MIN_CLARITY,
    MPM_SEED_MAX_HZ, MPM_SEED_MIN_HZ, NOISE_CLASSIFY_US,
};

mod survey;
pub use survey::CapoStatus;
use survey::Survey;

/// Open MIDI notes in physical order, from the last string to string 1.
pub mod tuning {
    pub const GUITAR: [u8; 6] = [40, 45, 50, 55, 59, 64];
    pub const DROP_D: [u8; 6] = [38, 45, 50, 55, 59, 64];
    pub const DADGAD: [u8; 6] = [38, 45, 50, 55, 57, 62];
    pub const GUITAR_7: [u8; 7] = [35, 40, 45, 50, 55, 59, 64];
    pub const GUITAR_8: [u8; 8] = [30, 35, 40, 45, 50, 55, 59, 64];
    pub const GUITAR_12: [u8; 12] = [52, 40, 57, 45, 62, 50, 67, 55, 59, 59, 64, 64];
    pub const BASS: [u8; 4] = [28, 33, 38, 43];
    pub const BASS_5: [u8; 5] = [23, 28, 33, 38, 43];
    pub const BASS_6: [u8; 6] = [23, 28, 33, 38, 43, 48];
    pub const BASS_VI: [u8; 6] = [28, 33, 38, 43, 47, 52];
    pub const UKULELE: [u8; 4] = [67, 60, 64, 69];
    pub const UKULELE_LOW_G: [u8; 4] = [55, 60, 64, 69];
    pub const UKULELE_BARITONE: [u8; 4] = [50, 55, 59, 64];

    pub fn frequencies<const N: usize>(notes: [u8; N], a4: f64) -> [f64; N] {
        notes.map(|n| a4 * 2.0_f64.powf((n as f64 - 69.0) / 12.0))
    }
}

/// Single-note tuner. Supply the *unshifted* targets on every hop.
/// Play open strings separately; a uniform transposition is interpreted as a capo.
pub struct AutoTuner<const N: usize> {
    tracker: Tracker,
    survey: Survey<N>,
    pitch: Option<Spectrum>,
    ringing: Option<f64>,
    attack: u8,
    auto_capo: bool,
}

impl<const N: usize> AutoTuner<N> {
    pub fn new(noise_floor_rms: f32) -> Self {
        assert!((1..=12).contains(&N));
        Self {
            tracker: Tracker::new(noise_floor_rms),
            survey: Survey::new(),
            pitch: None,
            ringing: None,
            attack: 0,
            auto_capo: true,
        }
    }

    /// Fixed-target tuner without automatic capo transposition.
    /// Caller supplies already-shifted target frequencies on every hop.
    pub fn new_fixed(noise_floor_rms: f32) -> Self {
        let mut tuner = Self::new(noise_floor_rms);
        tuner.auto_capo = false;
        tuner
    }

    /// Toggle automatic capo detection. Changing mode resets `Survey` and
    /// pitch continuity while preserving `noise_floor_rms` and `targets_hz`.
    pub fn set_auto_capo(&mut self, enabled: bool) {
        if self.auto_capo == enabled {
            return;
        }
        let floor = self.tracker.noise_floor_rms;
        let base = self.survey.base;
        *self = Self::new(floor);
        self.auto_capo = enabled;
        self.survey.base = base;
    }

    pub fn is_auto_capo(&self) -> bool {
        self.auto_capo
    }

    /// Current capo hypothesis counts, masks, runner-up and margin.
    pub fn capo_status(&self) -> CapoStatus {
        self.survey.status()
    }

    /// Applied auto-detected capo offset (Chorda has no manual capo input).
    pub fn capo(&self) -> u8 {
        self.survey.confirmed.unwrap_or(0)
    }

    /// Unknown during acquisition and while a possible move is unresolved.
    pub fn detected_capo(&self) -> Option<u8> {
        self.survey
            .confirmed
            .filter(|_| self.survey.disputed.is_none())
    }

    // The shift vote is stricter (45 cents). A near-half-step outlier can
    // still be shown once the other strings establish the tuning.
    fn offset(hz: f64, target: f64) -> Option<f64> {
        let cents = (hz / target).log2() * 1200.0;
        (cents.abs() <= 55.0).then_some(cents)
    }

    /// Latest settled offset for this physical string, including plucks heard
    /// before confirmation. An unplayed string is not a zero-cent observation.
    pub fn string_cents(&self, index: usize) -> Option<f64> {
        self.survey.cents(index, self.detected_capo()?)
    }

    /// Independent current estimate, even when not near any open string.
    pub fn pitch_hz(&self) -> Option<f64> {
        self.pitch
            .as_ref()
            .map(|s| s.primary)
            .or_else(|| self.tracker.measurement.map(|m| m.hz))
    }

    /// Current adaptive noise-floor estimate (RMS).
    pub fn noise_floor_rms(&self) -> f32 {
        self.tracker.noise_floor_rms
    }

    /// Latest unfiltered measurement (including `confidence` and `harmonic_fit`).
    pub fn measurement(&self) -> Option<Measurement> {
        self.tracker.measurement
    }

    /// Gate `is_chime_freq` bin masking strictly behind active host chime playback.
    pub fn set_ignore_chime(&mut self, ignore: bool) {
        self.tracker.set_ignore_chime(ignore);
    }

    pub fn ignore_chime(&self) -> bool {
        self.tracker.ignore_chime()
    }

    /// Clear active lock and pitch continuity while preserving `Survey` capo history.
    pub fn release(&mut self) {
        self.tracker.release();
        self.pitch = None;
        self.ringing = None;
        self.attack = 0;
    }

    pub fn process(&mut self, hop: Hop<'_, N>, is_bleed: impl FnOnce(f64) -> bool) -> Decision {
        let ignore_chime = self.tracker.ignore_chime();
        self.process_inner(
            hop.power,
            None,
            hop.bin_hz,
            hop.rms,
            hop.targets_hz,
            hop.manual,
            hop.tolerance_cents,
            hop.noise_gate_rms,
            None,
            ignore_chime,
            LEGACY_HOP_DT_US,
            is_bleed,
        )
    }

    /// Processes a `PcmFrontend` [`AnalyzedFrame`] with Phase-Vocoder `inst_hz`,
    /// adaptive notch filtering, fixed `2×`-pad Bass FFT, and MPM/NSDF seeding.
    #[allow(clippy::too_many_arguments)]
    pub fn process_analyzed(
        &mut self,
        frame: &AnalyzedFrame,
        targets_hz: [f64; N],
        manual: Option<usize>,
        tolerance_cents: f64,
        noise_gate_rms: f32,
        ignore_chime: bool,
        is_bleed: impl FnOnce(f64) -> bool,
    ) -> Decision {
        let mpm_seed = frame.mpm_hz.filter(|&hz| {
            frame.mpm_clarity >= MPM_MIN_CLARITY
                && (MPM_SEED_MIN_HZ..=MPM_SEED_MAX_HZ).contains(&hz)
        });
        let min_target = targets_hz.iter().copied().fold(f64::INFINITY, f64::min);
        let max_target = targets_hz.iter().copied().fold(0.0_f64, f64::max);
        let capo_factor = if self.auto_capo { 2.0 } else { 1.0 };
        let use_bass =
            frame.use_bass_band && min_target < 65.0 && max_target * capo_factor <= 300.0;
        let (psd, inst_hz, df): (&[f64; BINS + 1], Option<&[f64; BINS + 1]>, f64) = if use_bass {
            (&frame.bass_power, None, frame.bass_bin_hz)
        } else {
            (&frame.power, Some(&frame.inst_hz), frame.bin_hz)
        };
        self.process_inner(
            psd,
            inst_hz,
            df,
            frame.rms,
            targets_hz,
            manual,
            tolerance_cents,
            noise_gate_rms,
            mpm_seed,
            ignore_chime,
            frame.hop_dt_us,
            is_bleed,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn process_inner(
        &mut self,
        power: &[f64; BINS + 1],
        inst_hz: Option<&[f64; BINS + 1]>,
        bin_hz: f64,
        rms: f64,
        mut targets_hz: [f64; N],
        manual_string: Option<usize>,
        tolerance_cents: f64,
        noise_gate_rms: f32,
        mpm_seed: Option<f64>,
        ignore_chime: bool,
        hop_dt_us: u64,
        is_bleed: impl FnOnce(f64) -> bool,
    ) -> Decision {
        if self.survey.base != targets_hz {
            let auto_capo = self.auto_capo;
            *self = Self::new(self.tracker.noise_floor_rms);
            self.auto_capo = auto_capo;
            self.tracker.set_ignore_chime(ignore_chime);
            self.survey.base = targets_hz;
        }
        self.tracker.set_hop_dt_us(hop_dt_us);
        if self.auto_capo {
            self.survey.tick(manual_string);
        }
        self.tracker.begin(manual_string);
        self.tracker.measurement = None;
        let last = self.pitch.take();
        let ringing = self.ringing.take();
        let low_target = self.survey.base.iter().any(|&t| t < 60.0);
        let min_hz = 23.0;
        let very_low = self.survey.base.iter().any(|&t| t < 36.0);
        let max_order = if (!self.auto_capo && low_target) || very_low {
            10
        } else {
            6
        };
        let max_target = self.survey.base.iter().copied().fold(0.0_f64, f64::max);
        let capo_factor = if self.auto_capo { 2.0 } else { 1.0 };
        let spectrum_cap = if bin_hz > 0.0 {
            510.0 * bin_hz
        } else {
            1200.0
        };
        let max_hz = (max_target * capo_factor * 1.17)
            .max(1200.0)
            .min(spectrum_cap.max(1200.0));
        let pitch = spectrum_in_range_pv(
            power,
            inst_hz,
            bin_hz,
            noise_gate_rms,
            min_hz,
            max_hz,
            max_order,
            ignore_chime,
        );
        let prior = self.tracker.active;
        let old = prior.map(|s| s.obs_hz);
        let sustaining = old.is_some();
        let held = prior.map_or(0, |s| s.held);
        let observation = match self
            .tracker
            .gate_rms(rms, noise_gate_rms, pitch, sustaining)
        {
            Ok(hz) => hz,
            Err(rejected) => {
                // Allow a high-clarity MPM low-string seed through if the spectrum
                // missed it (e.g. B0 near the lower edge of the main FFT).
                if let Some(f_mpm) = mpm_seed {
                    if rms >= f64::from(noise_gate_rms).min(0.004) {
                        let slot = {
                            let mut best = (0usize, f64::INFINITY);
                            for (i, &t) in targets_hz.iter().enumerate() {
                                let d = (f_mpm / t).log2().abs() * 1200.0;
                                if d < best.1 {
                                    best = (i, d);
                                }
                            }
                            best
                        };
                        if slot.1 <= 260.0 {
                            self.tracker.measurement = Some(Measurement {
                                hz: f_mpm,
                                confidence: 0.9,
                                harmonic_fit: 1.0,
                                harmonics: 1,
                                score: (rms * std::f64::consts::SQRT_2) as f32,
                            });
                            let outcome = self.tracker.advance(
                                Some(slot.0),
                                f_mpm,
                                f_mpm,
                                false,
                                false,
                                self.auto_capo,
                            );
                            return self.tracker.project_decision(
                                outcome,
                                &targets_hz,
                                tolerance_cents,
                                false,
                            );
                        }
                    }
                }
                return rejected;
            }
        };
        let hz = observation.primary;
        let mut is_bleed = Some(is_bleed);
        if self.auto_capo && is_bleed.take().is_some_and(|f| f(hz)) {
            self.tracker.release();
            return Decision::Muted;
        }
        // 200 ms of stable evidence (scaled cleanly across 10 ms / 20 ms hops).
        let settled_hops = self.tracker.settled_hops();
        // Measure once against the current fret across ALL instruments (N = 1..=12).
        let previous_pair = self.tracker.locked_pair();
        let previous = previous_pair.map_or(0.0, |(_, hz)| f64::from(hz));
        let fret = if self.auto_capo { self.capo() } else { 0 };
        let scale = 2.0_f64.powf(fret as f64 / 12.0);
        let scaled_targets: [f64; N] = std::array::from_fn(|i| targets_hz[i] * scale);
        // Keep `Sources` off during manual string selection.
        let mut note = self.tracker.measure_ex(
            power,
            inst_hz,
            bin_hz,
            &scaled_targets,
            previous,
            (manual_string.is_none() && (!self.auto_capo || self.detected_capo().is_some()))
                .then_some(noise_gate_rms),
            mpm_seed,
            ignore_chime,
            rms,
        );
        // If a low-order comb candidate fails harmonic_fit while the wide-order
        // target-free observation recovers a much lower missing-fundamental bass
        // note (e.g. HPF-filtered A0/B0 with only H6..H10 audible), prefer it.
        if let Some(n) = note.as_ref() {
            let source_confirmed = n.from_source || self.tracker.sources.owner() == Some(n.index);
            if !source_confirmed
                && (n.harmonic_fit as f32) < MIN_ACQ_HARMONIC_FIT
                && (observation.harmonic_fit as f32) >= MIN_ACQ_HARMONIC_FIT
                && observation.primary < 65.0
                && observation.primary < n.hz * 0.6
            {
                note = None;
            }
        }
        if let Some(n) = note
            .as_ref()
            .filter(|n| self.tracker.sources.is_tail(n.index))
        {
            if !self.auto_capo && is_bleed.take().is_some_and(|f| f(n.hz)) {
                self.release();
                return Decision::Muted;
            }
            self.tracker.suppress_tail();
            self.pitch = Some(observation);
            return Decision::Identifying;
        }
        let hz = note
            .as_ref()
            .filter(|n| {
                let ratio = hz / n.hz;
                (self.tracker.sources.masked_age().is_some()
                    || self.tracker.sources.rejects(hz, &self.survey.base, scale))
                    && (self
                        .survey
                        .base
                        .iter()
                        .any(|t| Self::offset(hz, *t * scale).is_some())
                        || (ratio >= 1.9 && (ratio / ratio.round() - 1.).abs() < 0.012))
            })
            .map_or(hz, |n| n.hz);
        // Distinguish an upper string that was already sounding from an upper
        // string newly plucked over low residual energy. Only the former may
        // be explained away by the onset of a lower harmonic series.
        let sustained = |upper: f64| {
            last.as_ref().is_some_and(|p| {
                (p.primary / upper - 1.).abs() < 0.012 && !p.supports_lower(hz, upper)
            }) && (previous / upper - 1.).abs() < 0.012
        };
        let mut note = note.filter(|n| {
            let continuing = ringing.is_some_and(|p| (n.hz / p - 1.).abs() < 0.012)
                && last
                    .as_ref()
                    .is_some_and(|p| (hz / p.primary - 1.).abs() < 0.012);
            if (sustained(n.hz) || continuing) && observation.supports_lower(hz, n.hz) {
                self.ringing = Some(n.hz);
                false
            } else {
                true
            }
        });

        // Only resolve harmonic ambiguity if the current spectrum still
        // supports the same lock. Never prime a new attack from the last note.
        let mut hz = note.as_ref().map_or(hz, |note| {
            if (note.hz - previous).abs() >= 0.012 * previous || held == 0 {
                return hz;
            }
            let r = note.hz / hz;
            let bin = |p: f64| {
                power
                    .get((p / bin_hz).round() as usize)
                    .copied()
                    .unwrap_or(0.0)
            };
            let subharmonic = r > 1.9
                && (r / r.round() - 1.0).abs() < 0.018
                && (r > 2.5 || bin(note.hz) > bin(hz));
            let overtone = (2.0 * r - 1.0).abs() < 0.012
                && held >= settled_hops
                && old.is_some_and(|p| (p / previous - 1.0).abs() < 0.012);
            if (subharmonic || overtone)
                && Self::offset(note.hz, self.survey.base[note.index] * scale).is_some()
            {
                note.hz
            } else {
                hz
            }
        });
        // Once the string is identified, fuse agreeing estimates before
        // smoothing. Keep the raw peak separate for independent capo votes.
        if let Some(n) = note.as_mut() {
            if self.tracker.sources.owner() == Some(n.index)
                && Self::offset(hz, self.survey.base[n.index] * scale).is_some()
            {
                if (n.hz / hz - 1.).abs() < 0.012 {
                    hz = (n.hz + hz) * 0.5;
                }
                n.hz = hz;
            }
        }
        // Select target matching AD's exact gating & pre-capo provisional slot persistence.
        let (slot, step_hz, suppress_lock, gate_kind) = self.select_target(
            &scaled_targets,
            note.as_ref(),
            hz,
            previous,
            power,
            bin_hz,
            manual_string,
            sustaining,
            prior.and_then(|p| p.slot.map(|s| (s, p.hz))),
        );
        if !self.auto_capo && is_bleed.take().is_some_and(|f| f(step_hz)) {
            self.release();
            return Decision::Muted;
        }
        // Populate measurement metadata for host telemetry & Kalman weighting.
        let (conf, fit, harm_count, score_val, from_source) = match note.as_ref() {
            Some(n) => (
                (n.amplitude / (rms * std::f64::consts::SQRT_2)).min(1.0) as f32,
                n.harmonic_fit as f32,
                n.count,
                n.score as f32,
                n.from_source,
            ),
            None => (
                (observation.amplitude / (rms * std::f64::consts::SQRT_2)).min(1.0) as f32,
                observation.harmonic_fit as f32,
                observation.harmonics,
                observation.score as f32,
                false,
            ),
        };
        let prev_slot = previous_pair.map(|(s, _)| s);
        let prev_obs = prior.map_or(hz, |p| p.obs_hz);
        let is_fresh_acq = prev_slot != slot
            || (step_hz / previous.max(1e-9) - 1.0).abs() >= 0.012
            || (hz / prev_obs.max(1e-9) - 1.0).abs() >= 0.012;
        let source_confirmed =
            from_source || slot.is_some_and(|s| self.tracker.sources.owner() == Some(s));
        // Pre-capo discovery runs before `Sources` can activate: allow a crisp high-dominance
        // clean pluck (`conf >= 0.85`) over a ringing neighbor while still rejecting scrapes.
        let pre_capo_clean_dyad = self.auto_capo
            && manual_string.is_none()
            && self.detected_capo().is_none()
            && conf >= 0.85
            && harm_count >= 1;
        if is_fresh_acq
            && !source_confirmed
            && !pre_capo_clean_dyad
            && slot.is_some()
            && !suppress_lock
            && (fit < MIN_ACQ_HARMONIC_FIT || conf < MIN_ACQ_CONFIDENCE)
        {
            self.tracker.noise_streak_us = self
                .tracker
                .noise_streak_us
                .saturating_add(self.tracker.hop_dt_us);
            self.pitch = Some(observation);
            return if self.tracker.active.is_none()
                && (self.tracker.hop_dt_us >= LEGACY_HOP_DT_US
                    || self.tracker.noise_streak_us >= NOISE_CLASSIFY_US)
            {
                Decision::Noise
            } else {
                Decision::Identifying
            };
        }
        self.tracker.noise_streak_us = 0;
        // Unified EXTREME_DETUNE_CENTS hold across all instruments (wall-clock scaled).
        let ext_hold = self.tracker.extreme_detune_hold_hops();
        if let Some(s) = slot {
            let raw_cents = 1200.0 * (step_hz / scaled_targets[s]).log2();
            if manual_string.is_none()
                && !suppress_lock
                && prev_slot != Some(s)
                && raw_cents.abs() > EXTREME_DETUNE_CENTS
            {
                if self.tracker.extreme_detune_slot == Some(s) {
                    self.tracker.extreme_detune_hops =
                        self.tracker.extreme_detune_hops.saturating_add(1);
                } else {
                    self.tracker.extreme_detune_slot = Some(s);
                    self.tracker.extreme_detune_hops = 1;
                }
                if self.tracker.extreme_detune_hops < ext_hold {
                    self.pitch = Some(observation);
                    return Decision::Identifying;
                }
            } else {
                self.tracker.extreme_detune_hops = 0;
                self.tracker.extreme_detune_slot = None;
            }
        }
        self.tracker.measurement = Some(Measurement {
            hz: step_hz,
            confidence: conf,
            harmonic_fit: fit,
            harmonics: harm_count,
            score: score_val,
        });

        let voting = self.tracker.sources.voting();
        let mut outcome = self.tracker.advance(
            slot,
            step_hz,
            hz,
            suppress_lock,
            self.auto_capo && self.survey.confirmed.is_none(),
            self.auto_capo,
        );
        let direct =
            outcome.origin == crate::PluckOrigin::Direct && self.tracker.sources.owner().is_none();
        if let Some(target) = outcome.wrong_string {
            self.pitch = Some(observation);
            return Decision::WrongString { target };
        }
        // Monotonic settlement via `held >= SETTLED` (never `== SETTLED`) so a
        // transient `Sources` voting window can never permanently drop history writes.
        // Retune fires ONLY on `direct && settled && held == SETTLED` after a >=1%
        // pitch turn reset `held` (never on passive decay).
        if self.auto_capo && !voting && !outcome.challenger_active && manual_string.is_none() {
            if outcome.held >= settled_hops && !outcome.settlement.is_settled() {
                if let Some(tick) = self
                    .survey
                    .commit_settled(outcome.id, hz, observation.primary)
                {
                    self.tracker.record_settlement(outcome.id, tick, outcome.slot);
                    outcome.settlement.mark_settled(tick, outcome.slot);
                }
            } else if direct && outcome.held == settled_hops && outcome.settlement.is_settled() {
                if self.survey.retune_by_id(outcome.id, hz) {
                    self.tracker.record_refinement(outcome.id, true);
                    outcome.settlement.mark_refined(true);
                }
            } else if outcome.settlement.is_settled() && self.survey.refine_by_id(outcome.id, hz) {
                self.tracker.record_refinement(outcome.id, false);
                outcome.settlement.mark_refined(false);
            }
        }
        self.pitch = Some(observation);
        if self.auto_capo && self.capo() != fret {
            // A remapped target ends the live lock, not the pluck identity or
            // monotonic settlement receipt. Start hop 1 of acquisition against
            // the newly confirmed fret on this same hop (matching AD timing).
            self.tracker.reattribute_active(outcome.id, None);
            self.tracker.clear_live_lock(true);
            self.tracker.sources = Default::default();
            let new_scale = 2.0_f64.powf(self.capo() as f64 / 12.0);
            for t in &mut targets_hz {
                *t *= new_scale;
            }
            let (new_slot, new_hz, new_sup, new_gate) = self.select_target(
                &targets_hz,
                None,
                hz,
                0.0,
                power,
                bin_hz,
                manual_string,
                sustaining,
                None,
            );
            if new_gate == GateKind::Normal && !new_sup {
                if let Some(p) = self.tracker.active.as_mut() {
                    if p.settlement.is_settled() && (new_hz / hz - 1.0).abs() < 0.012 {
                        p.hz = new_hz;
                        p.obs_hz = hz;
                    }
                }
                let saved_held = self.tracker.active.map(|p| p.held);
                let remapped = self.tracker.advance(new_slot, new_hz, hz, false, false, false);
                if let (Some(p), Some(h)) = (self.tracker.active.as_mut(), saved_held) {
                    p.held = h;
                }
                if let Some(target) = remapped.wrong_string {
                    return Decision::WrongString { target };
                }
                return self.tracker.project_decision(
                    remapped,
                    &targets_hz,
                    tolerance_cents,
                    false,
                );
            }
            return Decision::Identifying;
        }
        if self.auto_capo && !outcome.challenger_active && outcome.settlement.is_settled() {
            self.survey.reattribute_by_id(outcome.id, outcome.slot);
        }
        match gate_kind {
            GateKind::ForeignOrDisputed => {
                let disputed_now = self.auto_capo
                    && manual_string.is_none()
                    && self.survey.confirmed.is_some()
                    && self.survey.disputed.is_some();
                if disputed_now || !outcome.challenger_active {
                    self.tracker.sources.interrupt();
                    self.tracker.clear_live_lock(false);
                }
                return Decision::Identifying;
            }
            GateKind::AttackWait => {
                if !outcome.challenger_active {
                    self.tracker.clear_live_lock(false);
                }
                return Decision::Identifying;
            }
            GateKind::TooFar => {
                if !outcome.challenger_active {
                    self.tracker.clear_live_lock(slot.is_some());
                }
                return Decision::Identifying;
            }
            GateKind::Normal => {}
        }
        let new_scale = 2.0_f64.powf(self.capo() as f64 / 12.0);
        for t in &mut targets_hz {
            *t *= new_scale;
        }
        let disputed = self.auto_capo
            && manual_string.is_none()
            && self.survey.confirmed.is_some()
            && self.survey.disputed.is_some();
        if disputed && !suppress_lock {
            self.tracker.sources.interrupt();
        }
        self.tracker
            .project_decision(outcome, &targets_hz, tolerance_cents, disputed)
    }

    #[allow(clippy::too_many_arguments)]
    fn select_target(
        &mut self,
        targets: &[f64; N],
        note: Option<&crate::Note>,
        hz: f64,
        previous: f64,
        power: &[f64; crate::BINS + 1],
        bin_hz: f64,
        manual_string: Option<usize>,
        sustaining: bool,
        prior_slot: Option<(usize, f64)>,
    ) -> (Option<usize>, f64, bool, GateKind) {
        // Before we know the transposition, slots are provisional.
        // An alias switching rank cannot displace a compatible assignment
        // on a still-continuous trajectory (must be < 1.2% from prior.hz).
        if self.auto_capo && self.survey.confirmed.is_none() && manual_string.is_none() {
            if let Some((slot, slot_hz)) = prior_slot {
                if (hz / slot_hz - 1.0).abs() < 0.012
                    && note.as_ref().is_none_or(|n| n.index != slot)
                    && 1200. * (hz / targets[slot]).log2().abs() <= 260.
                {
                    return (Some(slot), hz, false, GateKind::Normal);
                }
            }
        }
        if let Some(note) = note {
            // Don't acquire a lower subharmonic just because it fits an
            // open target. An existing lock can survive a stronger overtone.
            if note.hz >= hz * (1.0 - 0.012) || (note.hz - previous).abs() < 0.012 * previous {
                let slot = manual_string
                    .filter(|&i| targets.get(i) == Some(&targets[note.index]))
                    .unwrap_or(note.index);
                // A high pluck can outrank a body resonance, but not
                // a low string with a stronger second partial.
                let dominant_high = note.hz > 2.5 * hz
                    && note.amplitude.powi(2)
                        >= power
                            .get((2.0 * hz / bin_hz).round() as usize)
                            .copied()
                            .unwrap_or(0.0);
                let same_pitch = (note.hz / hz - 1.0).abs() < 0.012;
                let accept_note = if self.auto_capo {
                    self.survey.confirmed.is_none()
                        || manual_string.is_some()
                        || (self.survey.disputed.is_none()
                            && (dominant_high || same_pitch)
                            && Self::offset(note.hz, targets[slot]).is_some())
                } else {
                    // In fixed mode, only override `hz` with a higher harmonic
                    // when its power exceeds the 3-bin neighborhood around `hz`
                    // (accepts real plucks over weak hum, rejects H2/H3 of low strings).
                    let f0_bin = (hz / bin_hz).round() as usize;
                    let lo = f0_bin.saturating_sub(1).min(crate::BINS);
                    let hi = f0_bin.saturating_add(1).min(crate::BINS);
                    let f0_peak = power[lo..=hi].iter().copied().fold(0.0, f64::max);
                    let dominant_over_low = dominant_high && note.amplitude.powi(2) >= f0_peak;
                    same_pitch || dominant_over_low
                };
                if accept_note {
                    return (Some(slot), note.hz, false, GateKind::Normal);
                }
            }
        }
        // A new pluck can lock before it has lasted long enough to vote.
        // Don't tell the player to retune against a possibly obsolete fret.
        if self.auto_capo && manual_string.is_none() && self.survey.confirmed.is_some() {
            let foreign = !targets.iter().any(|&t| Self::offset(hz, t).is_some());
            if self.survey.disputed.is_some() || foreign {
                return (None, hz, true, GateKind::ForeignOrDisputed);
            }
        }
        // Ignore short attack resonances before the normal three-hop lock.
        self.attack = if sustaining {
            self.attack.saturating_sub(1)
        } else {
            4
        };
        if self.attack > 0 {
            return (None, hz, true, GateKind::AttackWait);
        }
        let mut nearest = 0;
        let mut distance = f64::INFINITY;
        for (i, target) in targets.iter().enumerate() {
            let cents = (hz / *target).log2().abs() * 1200.0;
            if cents < distance || (cents == distance && manual_string == Some(i)) {
                nearest = i;
                distance = cents;
            }
        }
        if distance > 260.0 {
            return (None, hz, true, GateKind::TooFar);
        }
        (Some(nearest), hz, false, GateKind::Normal)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GateKind {
    Normal,
    ForeignOrDisputed,
    AttackWait,
    TooFar,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{pitch::spectrum_in_range, PluckPhase, Settlement};

    fn pluck<const N: usize>(
        tuner: &mut AutoTuner<N>,
        base: [u8; N],
        midi: u8,
        manual: Option<usize>,
        bleed: bool,
    ) -> Decision {
        let hz = tuning::frequencies([midi], 440.0)[0];
        feed(tuner, base, [hz; 12], manual, bleed)
    }

    fn feed<const N: usize>(
        tuner: &mut AutoTuner<N>,
        base: [u8; N],
        pitches: impl IntoIterator<Item = f64>,
        manual: Option<usize>,
        bleed: bool,
    ) -> Decision {
        let mut power = [0.0; 513];
        power[80] = 1.0;
        power[160] = 0.5;
        let mut result = Decision::Silent;
        for hz in pitches {
            result = tuner.process(
                Hop {
                    power: &power,
                    bin_hz: hz / 80.0,
                    rms: if hz == 0.0 { 0.0 } else { 0.1 },
                    targets_hz: tuning::frequencies(base, 440.0),
                    manual,
                    tolerance_cents: 5.0,
                    noise_gate_rms: 0.004,
                },
                |_| bleed,
            );
            tuner.survey.assert_single_record_invariants();
        }
        result
    }

    #[test]
    fn one_pass_per_fret_suspends_old_guidance_and_recovers() {
        let mut tuner = AutoTuner::new(0.0012);
        let base = tuning::GUITAR;
        for k in [0, 2, 5, 0] {
            let moving = tuner.detected_capo().is_some();
            for (i, &note) in base.iter().enumerate() {
                let result = pluck(&mut tuner, base, note + k, None, false);
                if moving && i < 4 {
                    assert_eq!(tuner.detected_capo(), None);
                    assert!(!matches!(result, Decision::Locked { .. }));
                }
            }
            assert_eq!(tuner.detected_capo(), Some(k));
            for i in 0..6 {
                assert!(tuner.string_cents(i).unwrap().abs() < 0.01);
            }
        }
        // A single foreign note cannot move the capo or prevent recovery.
        for _ in 0..6 {
            pluck(&mut tuner, base, 42, None, false);
            assert_eq!(tuner.detected_capo(), None);
            assert_eq!(tuner.capo(), 0);
        }
        for note in base.into_iter().rev() {
            pluck(&mut tuner, base, note, None, false);
        }
        assert_eq!(tuner.detected_capo(), Some(0));
    }

    #[test]
    fn cents_follow_settled_plucks_including_those_before_confirmation() {
        let base = tuning::GUITAR;
        let mut tuner = AutoTuner::new(0.0012);
        let hz = tuning::frequencies(base.map(|m| m + 2), 440.0);
        let mut first = [hz[0] * 2.0_f64.powf(-5.0 / 1200.0); 32];
        first[..6].fill(hz[0] * 2.0_f64.powf(7.0 / 1200.0));
        first[24..].fill(hz[0]); // Drift during decay must not erase the settled reading.
        feed(&mut tuner, base, first, None, false);
        for &note in &base[1..5] {
            pluck(&mut tuner, base, note + 2, None, false);
        }
        assert_eq!(tuner.detected_capo(), Some(2));
        assert!((tuner.string_cents(0).unwrap() + 5.0).abs() < 0.1);
        assert_eq!(tuner.string_cents(5), None);
        let sharp = hz[5] * 2.0_f64.powf(51.0 / 1200.0);
        feed(&mut tuner, base, [sharp; 12], None, false);
        assert!((tuner.string_cents(5).unwrap() - 51.0).abs() < 0.1);

        // No guidance even in the three-hop lock window before the new vote.
        let other = tuning::frequencies([40], 440.0)[0];
        let early = feed(&mut tuner, base, [other; 5], None, false);
        assert_eq!(early, Decision::Identifying);
        feed(&mut tuner, base, [0.0; 750], None, false);
        assert_eq!(tuner.string_cents(0), None);
        assert_eq!(tuner.detected_capo(), Some(2));
    }

    #[test]
    fn four_strings_move_and_remove_without_compounding() {
        let base = tuning::UKULELE;
        let mut tuner = AutoTuner::new(0.0012);
        for k in [2, 5, 0] {
            for note in base {
                pluck(&mut tuner, base, note + k, None, false);
            }
            assert_eq!(tuner.detected_capo(), Some(k));
            let result = pluck(&mut tuner, base, base[0] + k, None, false);
            assert!(matches!(
                result,
                Decision::Locked {
                    index: 0,
                    direction: 3,
                    ..
                }
            ));
        }
        pluck(&mut tuner, tuning::BASS, 28, None, false);
        assert_eq!(tuner.detected_capo(), None);
        for k in [0, 3, 0] {
            for note in tuning::BASS.into_iter().rev() {
                pluck(&mut tuner, tuning::BASS, note + k, None, false);
            }
            assert_eq!(tuner.detected_capo(), Some(k));
            assert!(tuner.string_cents(0).unwrap().abs() < 0.01);
        }
    }

    #[test]
    fn ringing_d_does_not_turn_a_fresh_g_into_a_virtual_low_g() {
        let mut tuner = AutoTuner::new(0.0012);
        let base = tuning::GUITAR;
        for note in [40, 45, 50, 59] {
            pluck(&mut tuner, base, note, None, false);
        }
        // G3 plus the ringing D string's second partial also fit G2.
        let mut power = [0.0; 513];
        power[40] = 1.0;
        power[60] = 0.25;
        for _ in 0..16 {
            let hop = Hop {
                power: &power,
                bin_hz: 196.0 / 40.0,
                rms: 0.1,
                targets_hz: tuning::frequencies(base, 440.0),
                manual: None,
                tolerance_cents: 5.0,
                noise_gate_rms: 0.004,
            };
            tuner.process(hop, |_| false);
        }
        assert_eq!(tuner.detected_capo(), Some(0));
        assert!(tuner.string_cents(3).unwrap().abs() < 0.1);
        // The ambiguous spectrum has a 98 Hz winner without any tuning prior.
        // Resolving it as G3 must not change the independent observation.
        assert_eq!(tuner.pitch_hz(), Some(98.0));
    }

    #[test]
    fn body_resonance_does_not_displace_the_first_string_on_the_last_pluck() {
        let mut tuner = AutoTuner::new(0.0012);
        // The nylon B at +12 briefly exposes a low G before settling.
        for note in [52, 57, 62, 67, 43, 71, 76] {
            pluck(&mut tuner, tuning::GUITAR, note, None, false);
        }
        assert_eq!(tuner.detected_capo(), Some(12));
        for i in 0..6 {
            assert!(tuner.string_cents(i).unwrap().abs() < 0.01);
        }
    }

    #[test]
    fn low_e_after_capo_removal_cannot_lock_its_third_partial_as_flat() {
        let mut tuner = AutoTuner::new(0.0012);
        let base = tuning::GUITAR;
        for note in base {
            pluck(&mut tuner, base, note + 5, None, false);
        }
        // A sharp low E with a dominant second partial and a third near C4.
        let mut power = [0.0; 513];
        power[14] = 0.0007;
        power[28] = 0.0049;
        power[42] = 0.001;
        for _ in 0..12 {
            let hop = Hop {
                power: &power,
                bin_hz: 84.6 / 14.0,
                rms: 0.06,
                targets_hz: tuning::frequencies(base, 440.0),
                manual: None,
                tolerance_cents: 5.0,
                noise_gate_rms: 0.004,
            };
            assert_eq!(tuner.process(hop, |_| false), Decision::Identifying);
        }
        assert_eq!(tuner.detected_capo(), None);
    }

    #[test]
    fn overlapping_bass_pitches_do_not_invent_an_intermediate_fret() {
        let mut tuner = AutoTuner::new(0.0012);
        let base = tuning::BASS;
        for note in base {
            pluck(&mut tuner, base, note, None, false);
        }
        assert_eq!(tuner.detected_capo(), Some(0));
        for note in [38, 43, 48] {
            pluck(&mut tuner, base, note, None, false);
        }
        // Old 33 plus fresh 38, 43, 48 would falsely confirm fret 5.
        assert_eq!(tuner.detected_capo(), None);
        assert_eq!(
            pluck(&mut tuner, base, 48, None, false),
            Decision::Identifying
        );
        pluck(&mut tuner, base, 53, None, false);
        assert_eq!(tuner.detected_capo(), Some(10));
    }

    #[test]
    fn one_outlier_does_not_block_fresh_agreement_on_the_same_fret() {
        let mut tuner = AutoTuner::new(0.0012);
        let base = tuning::GUITAR;
        for note in base {
            pluck(&mut tuner, base, note + 5, None, false);
        }
        let sharp = |midi| tuning::frequencies([midi], 440.0)[0] * 2.0_f64.powf(65.0 / 1200.0);
        assert_eq!(
            feed(&mut tuner, base, [sharp(45); 20], None, false),
            Decision::Identifying
        );
        assert_eq!(tuner.detected_capo(), None);
        for &note in &base[1..] {
            pluck(&mut tuner, base, note + 5, None, false);
        }
        assert_eq!(tuner.detected_capo(), Some(5));
        assert_eq!(tuner.string_cents(0), None);
        // Same outlier again, followed by a pitch shared with the old fret.
        feed(&mut tuner, base, [sharp(40); 12], None, false);
        pluck(&mut tuner, base, 45, None, false);
        assert_eq!(tuner.detected_capo(), None);
    }

    #[test]
    fn reversing_order_after_removal_uses_the_entire_new_set() {
        let mut tuner = AutoTuner::new(0.0012);
        let base = tuning::UKULELE_LOW_G;
        for note in base {
            pluck(&mut tuner, base, note + 4, None, false);
        }
        assert_eq!(tuner.detected_capo(), Some(4));
        for note in base.into_iter().rev() {
            pluck(&mut tuner, base, note, None, false);
        }
        assert_eq!(tuner.detected_capo(), Some(0));
    }

    #[test]
    fn ambiguous_repeated_and_down_tuned_notes_do_not_shift_targets() {
        for notes in [[33, 38, 43, 33, 38, 43], [27, 32, 37, 42, 27, 32]] {
            let mut tuner = AutoTuner::new(0.0012);
            for note in notes {
                pluck(&mut tuner, tuning::BASS, note, None, false);
                assert_eq!(tuner.detected_capo(), None);
            }
        }
    }

    #[test]
    fn manual_and_monitor_notes_cannot_vote() {
        let mut tuner = AutoTuner::new(0.0012);
        for note in [69, 62] {
            pluck(&mut tuner, tuning::UKULELE, note, None, false);
        }
        pluck(&mut tuner, tuning::UKULELE, 66, Some(2), false);
        assert_eq!(
            pluck(&mut tuner, tuning::UKULELE, 71, None, true),
            Decision::Muted
        );
        assert_eq!(tuner.pitch_hz(), None);
        assert_eq!(tuner.detected_capo(), None);
    }

    #[test]
    fn manual_selection_expires_only_its_reading_and_cannot_prime_an_auto_vote() {
        let base = tuning::UKULELE;
        let mut tuner = AutoTuner::new(0.0012);
        for note in [69, 62] {
            pluck(&mut tuner, base, note, None, false);
        }
        let hz = tuning::frequencies([66], 440.0)[0];
        feed(&mut tuner, base, [hz; 9], Some(2), false);
        feed(&mut tuner, base, [hz; 9], None, false);
        assert_eq!(tuner.detected_capo(), None);
        feed(&mut tuner, base, [hz], None, false);
        assert_eq!(tuner.detected_capo(), Some(2));
        pluck(&mut tuner, base, 71, None, false);
        feed(&mut tuner, base, [0.0], Some(1), false);
        assert_eq!(tuner.string_cents(1), None);
        pluck(&mut tuner, base, 62, Some(1), false);
        pluck(&mut tuner, base, 62, None, false);
        assert_eq!(tuner.detected_capo(), Some(2));
        assert!((0..4).all(|i| tuner.string_cents(i).is_some()));
    }

    #[test]
    fn a_higher_pluck_is_not_acquired_as_a_lower_open_string() {
        let mut tuner = AutoTuner::new(0.0012);
        let result = pluck(&mut tuner, tuning::GUITAR, 52, None, false);
        assert!(matches!(result, Decision::Locked { index: 2, .. }));
        assert!((tuner.pitch_hz().unwrap() - 164.81).abs() < 0.01);
    }

    #[test]
    fn overlapping_e_strings_follow_the_new_attack_in_both_directions() {
        let base = tuning::GUITAR;
        let mut tuner = AutoTuner::new(0.0012);
        for note in base {
            pluck(&mut tuner, base, note, None, false);
        }
        let targets = tuning::frequencies(base, 440.);
        let mut power = [0.; 513];
        power[56] = 1.;
        let mut decision = Decision::Silent;
        for frame in 0..44 {
            if frame == 6 {
                // The high E sustains while three lower partials enter together.
                power[14] = 0.09;
                power[28] = 0.0625;
                power[42] = 0.01;
            }
            if frame == 9 {
                // Three hops of clear lower evidence must suffice for lock.
                assert!(
                    matches!(decision, Decision::Locked { index: 0, .. }),
                    "frame 9: {decision:?}, active={:?}, chal={:?}, owner={:?}, src_onset={:?}",
                    tuner.tracker.active(),
                    tuner.tracker.challenger(),
                    tuner.tracker.sources.owner(),
                    tuner.tracker.sources.onset(0),
                );
            }
            if frame == 22 {
                assert!(matches!(decision, Decision::Locked { index: 0, .. }));
                // Re-pluck the high string. Its upper partials rise and then
                // fade; the lower series has been ringing throughout.
                power[112] = 1.;
                power[168] = 0.25;
            }
            if frame == 28 {
                power[112] = 0.;
                power[168] = 0.;
            }
            decision = tuner.process(
                Hop {
                    power: &power,
                    bin_hz: targets[0] / 14.,
                    rms: 0.1,
                    targets_hz: targets,
                    manual: None,
                    tolerance_cents: 4.,
                    noise_gate_rms: 0.004,
                },
                |_| false,
            );
        }
        assert!(
            matches!(decision, Decision::Locked { index: 5, .. }),
            "{decision:?}"
        );
    }

    #[test]
    fn only_the_disputed_attack_can_retract_its_own_move() {
        let base = tuning::GUITAR;
        let mut tuner = AutoTuner::new(0.0012);
        for note in base {
            pluck(&mut tuner, base, note, None, false);
        }
        let e = |cents: f64| tuning::frequencies(base, 440.)[0] * 2.0_f64.powf(cents / 1200.);
        feed(&mut tuner, base, [e(58.); 10], None, false);
        assert_eq!(tuner.detected_capo(), None);
        feed(&mut tuner, base, [e(50.); 10], None, false);
        assert_eq!(tuner.detected_capo(), Some(0));
        assert!((tuner.string_cents(0).unwrap() - 50.73).abs() < 0.1);
        pluck(&mut tuner, base, 42, None, false);
        pluck(&mut tuner, base, 45, None, false);
        assert_eq!(tuner.detected_capo(), None);
    }

    #[test]
    fn a_single_pluck_cannot_fill_both_adjacent_targets() {
        let base = [40, 45, 46, 55, 59, 64];
        let mut tuner = AutoTuner::new(0.0012);
        for note in [40, 45, 55, 59, 64] {
            pluck(&mut tuner, base, note, None, false);
        }
        let low = tuning::frequencies(base, 440.)[1];
        let hz = low * 2.0_f64.powf(49. / 1200.);
        feed(&mut tuner, base, [hz; 12], None, false);
        assert!((tuner.string_cents(1).unwrap() - 49.).abs() < 0.1);
        assert_eq!(tuner.string_cents(2), None);
        feed(&mut tuner, base, [0.], Some(2), false);
        assert!(tuner.string_cents(1).is_some());
    }

    #[test]
    fn manual_selection_disambiguates_a_unison() {
        let mut tuner = AutoTuner::new(0.0012);
        let selected = pluck(&mut tuner, tuning::GUITAR_12, 64, Some(11), false);
        assert!(matches!(
            selected,
            Decision::Locked {
                index: 11,
                direction: 3,
                ..
            }
        ));
        assert_eq!(
            pluck(&mut tuner, tuning::GUITAR_12, 59, Some(11), false),
            Decision::WrongString { target: 11 }
        );
    }

    #[test]
    fn inv_no_missed_settlement_when_voting_blocks_hop_10() {
        // CGEffex-style delayed settlement: held reaches >= 10 while voting is active,
        // then clears on hop 11. `held >= SETTLED` MUST commit once on hop 11.
        let base = tuning::GUITAR;
        let targets = tuning::frequencies(base, 440.0);
        let mut tuner = AutoTuner::new(0.0012);
        for note in base {
            pluck(&mut tuner, base, note, None, false);
        }
        let e4_sharp = targets[5] * 2.0_f64.powf(30.0 / 1200.0);
        let mut power = [0.0; 513];
        power[80] = 1.0;
        power[160] = 0.5;
        // Feed 9 hops so held == 9 and Unsettled.
        feed(&mut tuner, base, [e4_sharp; 9], None, false);
        let p = tuner.tracker.active().unwrap();
        assert_eq!(p.held, 9);
        assert!(!p.settlement.is_settled());
        // Simulate hop 10 arriving while `voting == true`: skip commit, held becomes 10.
        let out = tuner.tracker.advance(Some(5), e4_sharp, e4_sharp, false, false, true);
        assert_eq!(out.held, 10);
        assert!(!out.settlement.is_settled());
        // Hop 11 arrives with `!voting`: MUST commit once even though held == 11 > 10.
        let make_hop = |hz: f64| Hop {
            power: &power,
            bin_hz: hz / 80.0,
            rms: 0.1,
            targets_hz: targets,
            manual: None,
            tolerance_cents: 5.0,
            noise_gate_rms: 0.004,
        };
        tuner.process(make_hop(e4_sharp), |_| false);
        let p = tuner.tracker.active().unwrap();
        assert_eq!(p.phase, PluckPhase::Locked);
        assert!(p.held >= 11);
        assert!(matches!(p.settlement, Settlement::Settled { .. }));
        assert!((tuner.string_cents(5).unwrap() - 30.0).abs() < 0.1);
        // Hop 12 must refine in place without committing a duplicate record.
        tuner.process(make_hop(e4_sharp * 1.0005), |_| false);
        assert!(matches!(
            tuner.tracker.active().unwrap().settlement,
            Settlement::Refined { refinements: 1, retuned: false, .. }
        ));
        tuner.survey.assert_single_record_invariants();
    }

    #[test]
    fn inv_challenger_hop_never_commits_under_active_id() {
        // Active is Unsettled with held >= 10 (e.g., blocked by voting).
        // A 1-hop competing foreign pitch enters challenger and MUST NOT call
        // Survey::commit_settled with the competing pitch under active.id.
        let base = tuning::GUITAR;
        let targets = tuning::frequencies(base, 440.0);
        let mut tuner = AutoTuner::new(0.0012);
        for note in base {
            pluck(&mut tuner, base, note, None, false);
        }
        assert_eq!(tuner.detected_capo(), Some(0));
        let e4 = targets[5] * 2.0_f64.powf(30.0 / 1200.0);
        feed(&mut tuner, base, [e4; 9], None, false);
        let out = tuner.tracker.advance(Some(5), e4, e4, false, false, true);
        assert_eq!(out.held, 10);
        assert!(!out.settlement.is_settled());
        let active_id = out.id;
        // Send 1 hop of a foreign pitch (F#2 = MIDI 42, > 1.2% away from E4).
        let foreign = tuning::frequencies([42], 440.0)[0];
        let mut power = [0.0; 513];
        power[80] = 1.0;
        power[160] = 0.5;
        let settled_before_chall = tuner.tracker.active().unwrap();
        let d = tuner.process(
            Hop {
                power: &power,
                bin_hz: foreign / 80.0,
                rms: 0.1,
                targets_hz: targets,
                manual: None,
                tolerance_cents: 5.0,
                noise_gate_rms: 0.004,
            },
            |_| false,
        );
        assert_eq!(d, Decision::Identifying);
        assert_eq!(tuner.detected_capo(), Some(0), "challenger hop must not dispute capo");
        assert_eq!(tuner.tracker.active().unwrap().id, active_id);
        assert!(!tuner.tracker.active().unwrap().settlement.is_settled());
        assert!(tuner.tracker.challenger().is_some());
        tuner.survey.assert_single_record_invariants();

        // Fix #3: returning to the incumbent E4 after 1 foreign challenger hop must
        // immediately resume Locked in 1 hop with the original PluckId and smoothed_hz.
        let mut t_ret = AutoTuner::new(0.0012);
        for note in base {
            pluck(&mut t_ret, base, note, None, false);
        }
        let e4_settled = t_ret.tracker.active().unwrap();
        let e4_smoothed = e4_settled.smoothed_hz;
        assert_eq!(e4_settled.phase, PluckPhase::Locked);
        let d_foreign = t_ret.process(
            Hop {
                power: &power,
                bin_hz: foreign / 80.0,
                rms: 0.1,
                targets_hz: targets,
                manual: None,
                tolerance_cents: 5.0,
                noise_gate_rms: 0.004,
            },
            |_| false,
        );
        assert_eq!(d_foreign, Decision::Identifying);
        assert_eq!(t_ret.tracker.active().unwrap().phase, PluckPhase::Locked);
        assert_eq!(t_ret.tracker.active().unwrap().smoothed_hz, e4_smoothed);
        let d_back = t_ret.process(
            Hop {
                power: &power,
                bin_hz: targets[5] / 80.0,
                rms: 0.1,
                targets_hz: targets,
                manual: None,
                tolerance_cents: 5.0,
                noise_gate_rms: 0.004,
            },
            |_| false,
        );
        assert!(
            matches!(d_back, Decision::Locked { index: 5, acquired: false, .. }),
            "expected immediate 1-hop E4 resume, got {d_back:?}"
        );
        assert_eq!(t_ret.tracker.active().unwrap().id, e4_settled.id);
        let _ = settled_before_chall;

        // Also test a Settled active with held == SETTLED: a 1-hop challenger 1.5% away
        // must NOT retune the settled record under active.id (kills M7 in auto.rs).
        let mut t2 = AutoTuner::new(0.0012);
        for note in base {
            pluck(&mut t2, base, note, None, false);
        }
        let settled_before = t2.string_cents(5).unwrap();
        let mut p2 = t2.tracker.active().unwrap();
        p2.held = 10;
        t2.tracker.active = Some(p2);
        let shifted = targets[5] * 1.015;
        t2.process(
            Hop {
                power: &power,
                bin_hz: shifted / 80.0,
                rms: 0.1,
                targets_hz: targets,
                manual: None,
                tolerance_cents: 5.0,
                noise_gate_rms: 0.004,
            },
            |_| false,
        );
        assert!(t2.tracker.challenger().is_some());
        assert!(
            (t2.string_cents(5).unwrap() - settled_before).abs() < 0.01,
            "1-hop challenger must never retune settled record under active.id"
        );
        t2.survey.assert_single_record_invariants();
    }

    #[test]
    fn provisional_slot_does_not_mislabel_new_ukulele_pluck() {
        let base = tuning::UKULELE;
        let targets = tuning::frequencies(base, 440.0);
        let mut tuner = AutoTuner::new(0.0012);
        assert_eq!(tuner.detected_capo(), None);
        // Play G4 (slot 0) then immediately A4 (slot 3, +12.2%, within 260¢ of G4) with no silence.
        let g4 = feed(&mut tuner, base, [targets[0]; 8], None, false);
        assert!(matches!(g4, Decision::Locked { index: 0, .. }), "expected G4 lock, got {g4:?}");
        let a4 = feed(&mut tuner, base, [targets[3]; 8], None, false);
        assert!(
            matches!(a4, Decision::Locked { index: 3, cents, .. } if cents.abs() < 1.0),
            "A4 must lock slot 3 near 0¢, not slot 0 at +200¢: {a4:?}"
        );
    }

    #[test]
    fn challenger_promotion_uses_stable_hops_not_total_hops() {
        let base = tuning::UKULELE;
        let mut tuner = AutoTuner::new(0.0012);
        for note in base {
            pluck(&mut tuner, base, note, None, false);
        }
        assert_eq!(tuner.detected_capo(), Some(0));
        // 2 hops at 410 Hz + 1 hop at 414.5 Hz (1.10% jump: <1.2% continuity, >=1.0% stability).
        feed(&mut tuner, base, [410.0, 410.0], None, false);
        feed(&mut tuner, base, [414.5; 9], None, false);
        assert_eq!(
            tuner.detected_capo(),
            Some(0),
            "only 9 stable hops at 414.5 Hz must NOT dispute capo yet"
        );
        feed(&mut tuner, base, [414.5], None, false);
        assert_eq!(
            tuner.detected_capo(),
            None,
            "10th stable hop at 414.5 Hz must dispute capo"
        );
    }

    #[test]
    fn mixed_spectrum_challenger_requires_10_stable_obs_hz_hops_for_capo_and_survey() {
        let base = tuning::GUITAR;
        let targets = tuning::frequencies(base, 440.0);

        // (a) Before capo confirmation (E2, A2, G3, D3 settled), 2 mixed hops with E2
        // sub-harmonic bleed + 8 clean E4 hops must NOT confirm the 5th capo vote yet.
        let mut tuner_a = AutoTuner::new(0.0012);
        for &i in &[0usize, 1, 3, 2] {
            pluck(&mut tuner_a, base, base[i], None, false);
        }
        assert_eq!(tuner_a.detected_capo(), None);
        let mut mixed_a = [0.0; 513];
        mixed_a[100] = 1.0;
        mixed_a[25] = 0.1225;
        let mut clean_a = [0.0; 513];
        clean_a[100] = 1.0;
        let bin_hz_a = targets[5] / 100.0;
        for _ in 0..2 {
            tuner_a.process(
                Hop {
                    power: &mixed_a,
                    bin_hz: bin_hz_a,
                    rms: 0.1,
                    targets_hz: targets,
                    manual: None,
                    tolerance_cents: 5.0,
                    noise_gate_rms: 0.004,
                },
                |_| false,
            );
        }
        for _ in 0..9 {
            tuner_a.process(
                Hop {
                    power: &clean_a,
                    bin_hz: bin_hz_a,
                    rms: 0.1,
                    targets_hz: targets,
                    manual: None,
                    tolerance_cents: 5.0,
                    noise_gate_rms: 0.004,
                },
                |_| false,
            );
        }
        assert_eq!(
            tuner_a.detected_capo(),
            None,
            "5th capo vote must require 10 consecutive stable obs_hz hops (9th still unsettled)"
        );
        tuner_a.process(
            Hop {
                power: &clean_a,
                bin_hz: bin_hz_a,
                rms: 0.1,
                targets_hz: targets,
                manual: None,
                tolerance_cents: 5.0,
                noise_gate_rms: 0.004,
            },
            |_| false,
        );
        assert_eq!(tuner_a.detected_capo(), Some(0));

        // (b) Open guitar confirmed with first 5 strings (E2, A2, D3, G3, B3),
        // bin_hz = 5.5, 2 mixed hops (power[20]=0.0625, power[60]=1) + 8 clean 330 Hz hops
        // must NOT create the E4 Survey reading yet.
        let mut tuner_b = AutoTuner::new(0.0012);
        for &i in &[0usize, 1, 2, 3, 4] {
            pluck(&mut tuner_b, base, base[i], None, false);
        }
        assert_eq!(tuner_b.detected_capo(), Some(0));
        assert_eq!(tuner_b.string_cents(5), None);
        let mut mixed_b = [0.0; 513];
        mixed_b[20] = 0.0625;
        mixed_b[60] = 1.0;
        let mut clean_b = [0.0; 513];
        clean_b[60] = 1.0;
        for _ in 0..2 {
            tuner_b.process(
                Hop {
                    power: &mixed_b,
                    bin_hz: 5.5,
                    rms: 0.1,
                    targets_hz: targets,
                    manual: None,
                    tolerance_cents: 5.0,
                    noise_gate_rms: 0.004,
                },
                |_| false,
            );
        }
        for _ in 0..9 {
            tuner_b.process(
                Hop {
                    power: &clean_b,
                    bin_hz: 5.5,
                    rms: 0.1,
                    targets_hz: targets,
                    manual: None,
                    tolerance_cents: 5.0,
                    noise_gate_rms: 0.004,
                },
                |_| false,
            );
        }
        assert_eq!(
            tuner_b.string_cents(5),
            None,
            "E4 Survey reading must require 10 consecutive stable 330 Hz obs_hz hops (9th still unsettled)"
        );
        tuner_b.process(
            Hop {
                power: &clean_b,
                bin_hz: 5.5,
                rms: 0.1,
                targets_hz: targets,
                manual: None,
                tolerance_cents: 5.0,
                noise_gate_rms: 0.004,
            },
            |_| false,
        );
        assert!(tuner_b.string_cents(5).is_some());
    }

    #[test]
    fn too_far_challenger_preserves_incumbent_ukulele_lock() {
        let base = tuning::UKULELE;
        let targets = tuning::frequencies(base, 440.0);
        for (init_hz, init_hops, far_hz, expected_slot) in [
            (440.0, 8usize, 220.0, 3usize),
            (targets[0], 12usize, targets[0] / 2.0, 0usize),
        ] {
            let mut tuner = AutoTuner::new(0.0012);
            assert_eq!(tuner.detected_capo(), None);
            let locked = feed(&mut tuner, base, vec![init_hz; init_hops], None, false);
            assert!(
                matches!(locked, Decision::Locked { index, .. } if index == expected_slot),
                "expected initial lock on slot {expected_slot}, got {locked:?}"
            );
            let id_before = tuner.tracker.active().unwrap().id;
            let smoothed_before = tuner.tracker.active().unwrap().smoothed_hz;
            let far = feed(&mut tuner, base, [far_hz], None, false);
            assert_eq!(far, Decision::Identifying);
            assert_eq!(tuner.tracker.active().unwrap().phase, PluckPhase::Locked);
            assert_eq!(tuner.tracker.active().unwrap().smoothed_hz, smoothed_before);
            let resumed = feed(&mut tuner, base, [init_hz], None, false);
            assert!(
                matches!(resumed, Decision::Locked { index, acquired: false, .. } if index == expected_slot),
                "return after 1-hop TooFar ({far_hz} Hz) must resume slot {expected_slot} immediately: {resumed:?}"
            );
            assert_eq!(tuner.tracker.active().unwrap().id, id_before);
        }
    }

    #[test]
    fn manual_mode_slotless_challenger_emits_identifying_not_wrong_string() {
        let base = tuning::UKULELE;
        let mut tuner = AutoTuner::new(0.0012);
        let locked = feed(&mut tuner, base, [440.0; 8], Some(3), false);
        assert!(matches!(locked, Decision::Locked { index: 3, .. }), "got {locked:?}");
        for hop_i in 0..4 {
            let d = feed(&mut tuner, base, [220.0], Some(3), false);
            assert_eq!(
                d,
                Decision::Identifying,
                "unassignable slot=None pitch on hop {hop_i} must emit Identifying, not WrongString"
            );
        }
    }

    #[test]
    fn chaotic_3_hop_transient_retires_active_without_stealing_lock() {
        let base = tuning::GUITAR;
        let targets = tuning::frequencies(base, 440.0);
        let mut tuner = AutoTuner::new(0.0012);
        for note in base {
            pluck(&mut tuner, base, note, None, false);
        }
        assert_eq!(tuner.detected_capo(), Some(0));
        let orig = tuner.tracker.active().unwrap();
        let orig_cell = tuner.string_cents(5);
        assert!(orig.settlement.is_settled());
        assert!(orig_cell.is_some());

        // 2 distinct non-matching hops (X, Y) then returning to E4 must preserve active lock.
        let mut t2 = AutoTuner::new(0.0012);
        for note in base {
            pluck(&mut t2, base, note, None, false);
        }
        let orig2 = t2.tracker.active().unwrap();
        assert_eq!(feed(&mut t2, base, [targets[1]], None, false), Decision::Identifying);
        assert_eq!(feed(&mut t2, base, [targets[2]], None, false), Decision::Identifying);
        assert_eq!(t2.tracker.active().unwrap().id, orig2.id);
        assert_eq!(t2.tracker.active().unwrap().phase, PluckPhase::Locked);
        assert_eq!(t2.tracker.active().unwrap().held, orig2.held);
        assert_eq!(t2.tracker.active().unwrap().settlement, orig2.settlement);
        let resumed = feed(&mut t2, base, [targets[5]], None, false);
        assert!(matches!(resumed, Decision::Locked { index: 5, acquired: false, .. }));
        assert_eq!(t2.tracker.active().unwrap().id, orig2.id);

        // 3 distinct non-matching hops (X, Y, Z) retire active with strictly larger PluckId
        // in Acquiring { hops: 1 } while leaving the settled Survey record intact.
        assert_eq!(feed(&mut tuner, base, [targets[1]], None, false), Decision::Identifying);
        assert_eq!(feed(&mut tuner, base, [targets[2]], None, false), Decision::Identifying);
        assert_eq!(feed(&mut tuner, base, [targets[3]], None, false), Decision::Identifying);
        let replaced = tuner.tracker.active().unwrap();
        assert!(replaced.id > orig.id);
        assert_eq!(replaced.phase, PluckPhase::Acquiring { hops: 1 });
        assert_eq!(replaced.smoothed_hz, None);
        assert_eq!(replaced.slot, Some(3));
        assert!(!replaced.settlement.is_settled());
        assert_eq!(tuner.string_cents(5), orig_cell);
        tuner.survey.assert_single_record_invariants();

        // Coherent 2-hop candidate (X, Y, Y, Y) in AutoTuner (retire_chaotic=true) must
        // NOT retire active early on hop 3 (cand.hops == 2); hop 4 promotes Y (kills M30).
        let mut t3 = AutoTuner::new(0.0012);
        for note in base {
            pluck(&mut t3, base, note, None, false);
        }
        let orig3 = t3.tracker.active().unwrap();
        assert_eq!(feed(&mut t3, base, [targets[1]], None, false), Decision::Identifying);
        assert_eq!(feed(&mut t3, base, [targets[2]], None, false), Decision::Identifying);
        assert_eq!(feed(&mut t3, base, [targets[2]], None, false), Decision::Identifying);
        assert_eq!(t3.tracker.active().unwrap().id, orig3.id);
        assert_eq!(t3.tracker.challenger().map(|c| c.hops), Some(2));
        let promoted = feed(&mut t3, base, [targets[2]], None, false);
        assert!(matches!(promoted, Decision::Locked { index: 2, acquired: true, .. }));
        assert!(t3.tracker.active().unwrap().id > orig3.id);
        t3.survey.assert_single_record_invariants();
    }

    #[test]
    fn miss_streak_3_in_manual_mode_latches_wrong_string_or_identifying() {
        let base = tuning::GUITAR;
        let targets = tuning::frequencies(base, 440.0);
        // 3 distinct non-matching wrong-slot hops latch WrongString.
        let mut t1 = AutoTuner::new(0.0012);
        let locked = feed(&mut t1, base, [targets[5]; 8], Some(5), false);
        assert!(matches!(locked, Decision::Locked { index: 5, .. }));
        assert_eq!(feed(&mut t1, base, [targets[1]], Some(5), false), Decision::Identifying);
        assert_eq!(feed(&mut t1, base, [targets[2]], Some(5), false), Decision::Identifying);
        assert_eq!(
            feed(&mut t1, base, [targets[3]], Some(5), false),
            Decision::WrongString { target: 5 }
        );
        assert_eq!(
            t1.tracker.active().unwrap().phase,
            PluckPhase::WrongString { target: 5 }
        );
        // 3 distinct non-matching slot=None hops emit Identifying (never WrongString).
        let mut t2 = AutoTuner::new(0.0012);
        let locked2 = feed(&mut t2, base, [targets[5]; 8], Some(5), false);
        assert!(matches!(locked2, Decision::Locked { index: 5, .. }));
        for hz in [460.0, 540.0, 620.0] {
            assert_eq!(feed(&mut t2, base, [hz], Some(5), false), Decision::Identifying);
        }
        assert_eq!(t2.tracker.active().unwrap().phase, PluckPhase::Acquiring { hops: 0 });
    }

    #[test]
    fn attack_wait_preserves_challenger_without_premature_lock() {
        // Now that all instruments (including N = 4 UKULELE) use score_harmonic_comb,
        // verify UKULELE locks 446.5 Hz cleanly AND verify GateKind::AttackWait directly
        // preserves an in-flight challenger without premature lock when note = None.
        let base = tuning::UKULELE;
        let targets = tuning::frequencies(base, 440.0);
        let power = [0.0; 513];
        let mut tuner = AutoTuner::new(0.0012);
        let (slot0, hz0, sup0, gate0) = tuner.select_target(
            &targets,
            None,
            440.0,
            0.0,
            &power,
            48_000.0 / 8192.0,
            None,
            false,
            None,
        );
        assert_eq!(gate0, GateKind::AttackWait);
        assert!(sup0);
        tuner.tracker.begin(None);
        tuner.tracker.advance(slot0, hz0, hz0, sup0, false, false);
        let init_id = tuner.tracker.active().unwrap().id;
        for hop_i in 0..3 {
            let (slot, hz, sup, gate) = tuner.select_target(
                &targets,
                None,
                446.5,
                0.0,
                &power,
                48_000.0 / 8192.0,
                None,
                true,
                tuner.tracker.active().and_then(|p| p.slot.map(|s| (s, p.hz))),
            );
            assert_eq!(gate, GateKind::AttackWait);
            assert!(sup);
            tuner.tracker.begin(None);
            let out = tuner.tracker.advance(slot, hz, hz, sup, false, false);
            assert_ne!(out.phase, PluckPhase::Locked, "hop {hop_i} must not lock prematurely");
            if hop_i < 2 {
                assert_eq!(
                    tuner.tracker.challenger().map(|c| c.hops),
                    Some(hop_i as u8 + 1),
                    "AttackWait must not wipe challenger on hop {hop_i}"
                );
            }
        }
        let active = tuner.tracker.active().unwrap();
        assert!(active.id > init_id);
        assert_eq!(active.slot, None);
        assert_eq!(active.phase, PluckPhase::Acquiring { hops: 0 });
        assert_eq!(active.smoothed_hz, None);
        assert_eq!(active.held, 3);
        assert!(tuner.tracker.challenger().is_none());
    }

    #[test]
    fn attack_wait_chime_challenger_preserves_established_e4_lock() {
        let base = tuning::GUITAR;
        let targets = tuning::frequencies(base, 440.0);
        let bin_hz = 48000.0 / 8192.0;
        let mut tuner = AutoTuner::new(0.0012);
        let mut chime = [0.0; 513];
        chime[179] = 1.0;
        chime[358] = 0.5;
        let mut e4 = [0.0; 513];
        e4[56] = 1.0;
        e4[112] = 0.5;
        let step = |t: &mut AutoTuner<6>, p: &[f64; 513]| {
            t.process(
                Hop {
                    power: p,
                    bin_hz,
                    rms: 0.1,
                    targets_hz: targets,
                    manual: None,
                    tolerance_cents: 5.0,
                    noise_gate_rms: 0.004,
                },
                |_| false,
            )
        };
        assert_eq!(step(&mut tuner, &chime), Decision::Identifying);
        let mut locked = Decision::Silent;
        for _ in 0..12 {
            locked = step(&mut tuner, &e4);
        }
        assert!(matches!(locked, Decision::Locked { index: 5, .. }), "got {locked:?}");
        let orig_id = tuner.tracker.active().unwrap().id;
        let orig_smoothed = tuner.tracker.active().unwrap().smoothed_hz;
        assert_eq!(step(&mut tuner, &chime), Decision::Identifying);
        assert_eq!(tuner.tracker.active().unwrap().phase, PluckPhase::Locked);
        assert_eq!(tuner.tracker.active().unwrap().smoothed_hz, orig_smoothed);
        let resumed = step(&mut tuner, &e4);
        assert!(
            matches!(resumed, Decision::Locked { index: 5, acquired: false, .. }),
            "expected immediate E4 lock resumption after 1-hop chime AttackWait, got {resumed:?}"
        );
        assert_eq!(tuner.tracker.active().unwrap().id, orig_id);
    }

    #[test]
    fn smoothed_slew_guard_rejects_spike_over_smoothed_hz() {
        // Reproduces fs_381393 plain @40695 h=2052: raw_delta = 0.011999 < 0.012
        // while smoothed delta = 0.013515 >= 0.012. Restoring `delta < 0.012` must
        // route the +21c spike to challenger instead of updating smoothed_hz (kills M-W3b).
        let targets = tuning::frequencies(tuning::GUITAR, 440.0);
        let mut tracker = crate::Tracker::new(0.0012);
        for _ in 0..4 {
            tracker.begin(None);
            tracker.advance(Some(1), 109.6580, 109.6580, false, false, false);
        }
        tracker.begin(None);
        tracker.advance(Some(1), 109.8223, 109.8223, false, false, false);
        let mut p = tracker.active.unwrap();
        p.smoothed_hz = Some(109.658_f32);
        p.hz = 109.8223;
        tracker.active = Some(p);
        let before_smoothed = p.smoothed_hz;
        tracker.begin(None);
        let out = tracker.advance(Some(1), 111.1401, 111.1401, false, false, false);
        assert_eq!(out.phase, PluckPhase::Acquiring { hops: 1 });
        assert!(out.challenger_active);
        assert_eq!(tracker.project_decision(out, &targets, 5.0, false), Decision::Identifying);
        assert!(tracker.challenger().is_some());
        assert_eq!(tracker.active().unwrap().smoothed_hz, before_smoothed);
    }

    #[test]
    fn capo_remap_preserves_settled_pluck_id_on_harmonic_spectrum() {
        // Codex #4003 P1: GUITAR settles MIDI 47, 52, 57, 61, then sustains
        // bin_hz = 48000/8192, power[16] = 0.1225, power[32] = 1.0 (obs_hz = 93.75 Hz,
        // pre-capo measure() prefers 187.5 Hz). On the 5th vote confirming capo 2,
        // aligning active.hz/obs_hz on remap must preserve PluckId and settlement
        // across capo confirmation and the next 4 identical hops (kills M-W3c).
        let base = tuning::GUITAR;
        let targets = tuning::frequencies(base, 440.0);
        let mut tuner = AutoTuner::new(0.0012);
        for midi in [47u8, 52, 57, 61] {
            pluck(&mut tuner, base, midi, None, false);
        }
        assert_eq!(tuner.detected_capo(), None);
        let bin_hz = 48000.0 / 8192.0;
        let mut power = [0.0; 513];
        power[16] = 0.1225;
        power[32] = 1.0;
        let mut confirm_id = None;
        for _ in 0..40 {
            tuner.process(
                Hop {
                    power: &power,
                    bin_hz,
                    rms: 0.1,
                    targets_hz: targets,
                    manual: None,
                    tolerance_cents: 5.0,
                    noise_gate_rms: 0.004,
                },
                |_| false,
            );
            if tuner.detected_capo() == Some(2) {
                let a = tuner.tracker.active().unwrap();
                assert!(a.settlement.is_settled(), "active must stay settled on capo confirm");
                confirm_id = Some(a.id);
                break;
            }
        }
        let id = confirm_id.expect("capo 2 must confirm on harmonic spectrum");
        for hop_i in 0..4 {
            tuner.process(
                Hop {
                    power: &power,
                    bin_hz,
                    rms: 0.1,
                    targets_hz: targets,
                    manual: None,
                    tolerance_cents: 5.0,
                    noise_gate_rms: 0.004,
                },
                |_| false,
            );
            let a = tuner.tracker.active().unwrap();
            assert_eq!(
                a.id, id,
                "post-remap hop {hop_i} must keep original PluckId without reminting"
            );
            assert!(
                a.settlement.is_settled(),
                "post-remap hop {hop_i} must keep settled state"
            );
        }
    }

    fn assert_fixed_detuned<const N: usize>(base: [u8; N]) {
        let mut tuner = AutoTuner::<N>::new_fixed(0.0012);
        assert!(!tuner.is_auto_capo());
        let shifted = base.map(|m| m + 2);
        let targets = tuning::frequencies(shifted, 440.0);
        for (i, &target) in targets.iter().enumerate() {
            for detune in [-150.0_f64, 150.0_f64] {
                tuner.tracker.release();
                let hz = target * 2.0_f64.powf(detune / 1200.0);
                let mut power = [0.0; 513];
                power[80] = 1.0;
                power[160] = 0.5;
                let mut decision = Decision::Silent;
                for _ in 0..12 {
                    decision = tuner.process(
                        Hop {
                            power: &power,
                            bin_hz: hz / 80.0,
                            rms: 0.1,
                            targets_hz: targets,
                            manual: None,
                            tolerance_cents: 5.0,
                            noise_gate_rms: 0.004,
                        },
                        |_| false,
                    );
                }
                let min_abs = targets
                    .iter()
                    .map(|&t| (1200.0 * (hz / t).log2()).abs())
                    .fold(f64::INFINITY, f64::min);
                match decision {
                    Decision::Locked { index, cents, .. } => {
                        let expected_cents = 1200.0 * (hz / targets[index]).log2();
                        assert!(
                            (expected_cents.abs() - min_abs).abs() < 1e-6,
                            "N={N} i={i} detune={detune} chose non-nearest index={index} ({expected_cents} vs min {min_abs})"
                        );
                        // Unison pairs always resolve to the first matching index in auto mode.
                        let first_twin = targets.iter().position(|&t| t == targets[index]).unwrap();
                        assert_eq!(index, first_twin, "N={N} i={i} detune={detune}");
                        assert!(
                            (cents - expected_cents).abs() < 1.0,
                            "N={N} i={i} detune={detune} got {cents}, want {expected_cents}"
                        );
                    }
                    other => panic!("N={N} i={i} detune={detune}: {other:?}"),
                }
                assert_eq!(tuner.capo(), 0);
                assert_eq!(tuner.detected_capo(), None);
                assert_eq!(tuner.capo_status(), CapoStatus::default());
            }
        }
    }

    #[test]
    fn new_fixed_tunes_detuned_strings_across_1_to_12_without_transposition() {
        assert_fixed_detuned([69_u8]);
        assert_fixed_detuned([43_u8, 50, 57]);
        assert_fixed_detuned(tuning::UKULELE);
        assert_fixed_detuned(tuning::BASS_5);
        assert_fixed_detuned(tuning::GUITAR);
        assert_fixed_detuned(tuning::GUITAR_7);
        assert_fixed_detuned(tuning::GUITAR_8);
        assert_fixed_detuned(tuning::GUITAR_12);
    }

    #[test]
    fn new_fixed_manual_mode_disambiguates_unison_12_string_and_reports_wrong_string() {
        let mut tuner = AutoTuner::<12>::new_fixed(0.0012);
        let selected = pluck(&mut tuner, tuning::GUITAR_12, 64, Some(11), false);
        assert!(matches!(
            selected,
            Decision::Locked {
                index: 11,
                direction: 3,
                ..
            }
        ));
        assert_eq!(
            pluck(&mut tuner, tuning::GUITAR_12, 59, Some(11), false),
            Decision::WrongString { target: 11 }
        );
        let b_twin = pluck(&mut tuner, tuning::GUITAR_12, 59, Some(9), false);
        assert!(matches!(
            b_twin,
            Decision::Locked {
                index: 9,
                direction: 3,
                ..
            }
        ));
    }

    #[test]
    fn set_auto_capo_preserves_mode_across_target_changes_and_resets_survey() {
        let mut tuner = AutoTuner::new(0.0012);
        assert!(tuner.is_auto_capo());
        let base = tuning::UKULELE;
        for note in base {
            pluck(&mut tuner, base, note + 3, None, false);
        }
        assert_eq!(tuner.detected_capo(), Some(3));
        assert_eq!(tuner.capo_status().confirmed, Some(3));

        // Disabling resets Survey so targets stay unshifted and persists across target swaps.
        tuner.set_auto_capo(false);
        assert!(!tuner.is_auto_capo());
        assert_eq!(tuner.detected_capo(), None);
        assert_eq!(tuner.capo(), 0);
        assert_eq!(tuner.capo_status(), CapoStatus::default());

        let new_targets = tuning::BASS;
        let locked = pluck(&mut tuner, new_targets, new_targets[0], None, false);
        assert!(!tuner.is_auto_capo(), "target change must preserve auto_capo=false");
        assert!(matches!(locked, Decision::Locked { index: 0, direction: 3, .. }));

        // Re-enabling resets Survey + tracker cleanly.
        tuner.set_auto_capo(true);
        assert!(tuner.is_auto_capo());
        assert_eq!(tuner.detected_capo(), None);
        assert_eq!(tuner.capo_status(), CapoStatus::default());
        for note in new_targets {
            pluck(&mut tuner, new_targets, note + 2, None, false);
        }
        assert_eq!(tuner.detected_capo(), Some(2));
        assert_eq!(tuner.capo_status().confirmed, Some(2));
    }

    #[test]
    fn bass_quarter_fft_tracks_a0_b0_e1_including_150hz_hpf() {
        let bin_hz = 2.9296875_f64; // 48 kHz / 4 / 4096
        let targets = tuning::frequencies([21_u8, 23, 28, 33, 38, 43], 440.0); // A0, B0, E1, A1, D2, G2
        let mut tuner = AutoTuner::<6>::new_fixed(0.0012);
        for (idx, (midi, hpf)) in [(21_u8, false), (21, true), (23, false), (23, true), (28, false), (28, true)]
            .into_iter()
            .enumerate()
        {
            let expected_idx = targets
                .iter()
                .position(|&t| (t - tuning::frequencies([midi], 440.0)[0]).abs() < 1e-6)
                .unwrap();
            let hz = targets[expected_idx];
            let mut power = [0.0; 513];
            for h in 1..=10 {
                let f = hz * h as f64;
                if hpf && f < 150.0 {
                    continue;
                }
                let bin = f / bin_hz;
                let k = bin.round() as usize;
                if (3..512).contains(&k) {
                    power[k] += 1.0;
                    power[k + 1] += (-1.2 * (k as f64 + 1.0 - bin).powi(2)).exp() * 0.25;
                    power[k - 1] += (-1.2 * (k as f64 - 1.0 - bin).powi(2)).exp() * 0.25;
                }
            }
            tuner.tracker.release();
            let mut d = Decision::Silent;
            for _ in 0..12 {
                d = tuner.process(
                    Hop {
                        power: &power,
                        bin_hz,
                        rms: 0.1,
                        targets_hz: targets,
                        manual: None,
                        tolerance_cents: 5.0,
                        noise_gate_rms: 0.004,
                    },
                    |_| false,
                );
            }
            assert!(
                matches!(d, Decision::Locked { index, cents, .. } if index == expected_idx && cents.abs() < 20.0),
                "case {idx} (midi={midi}, hpf={hpf}): got {d:?}"
            );
        }
    }

    #[test]
    fn new_fixed_guitar_low_e_detuned_to_d2_never_misassigns_to_d3() {
        let targets = tuning::frequencies(tuning::GUITAR, 440.0);
        let d2 = targets[0] * 2.0_f64.powf(-200.0 / 1200.0);
        let (power, bin_hz, rms) = crate::chromatic::tests::hann_8192_spectrum_at(
            48_000.0,
            &[(d2, 0.10), (d2 * 2.0, 0.08)],
            0,
        );
        for manual in [None, Some(0)] {
            let mut tuner = AutoTuner::<6>::new_fixed(0.0012);
            let mut d = Decision::Silent;
            for hop_i in 0..12 {
                d = tuner.process(
                    Hop {
                        power: &power,
                        bin_hz,
                        rms,
                        targets_hz: targets,
                        manual,
                        tolerance_cents: 5.0,
                        noise_gate_rms: 0.004,
                    },
                    |_| false,
                );
                assert!(
                    !matches!(d, Decision::WrongString { .. }),
                    "manual={manual:?} hop={hop_i} unexpected WrongString: {d:?}"
                );
                if let Decision::Locked { index, cents, .. } = d {
                    assert_eq!(index, 0, "manual={manual:?} hop={hop_i} misassigned: {d:?}");
                    assert!(
                        (cents - (-200.0)).abs() < 3.0,
                        "manual={manual:?} hop={hop_i} expected ~-200c, got {cents}"
                    );
                }
            }
            match d {
                Decision::Locked { index, cents, .. } => {
                    assert_eq!(index, 0, "manual={manual:?} must lock string 0 (E2), not D3");
                    assert!(
                        (cents - (-200.0)).abs() < 3.0,
                        "manual={manual:?} expected ~-200c, got {cents}"
                    );
                }
                other => panic!("manual={manual:?} expected Locked index 0, got {other:?}"),
            }
        }
    }

    #[test]
    fn new_fixed_drop_d_low_d_detuned_to_c2_never_locks_third_harmonic() {
        let targets = tuning::frequencies(tuning::DROP_D, 440.0);
        let c2 = targets[0] * 2.0_f64.powf(-200.0 / 1200.0);
        let (power, bin_hz, rms) = crate::chromatic::tests::hann_8192_spectrum_at(
            48_000.0,
            &[(c2, 0.10), (c2 * 2.0, 0.02), (c2 * 3.0, 0.08)],
            0,
        );
        for manual in [None, Some(0)] {
            let mut tuner = AutoTuner::<6>::new_fixed(0.0012);
            let mut d = Decision::Silent;
            for hop_i in 0..12 {
                d = tuner.process(
                    Hop {
                        power: &power,
                        bin_hz,
                        rms,
                        targets_hz: targets,
                        manual,
                        tolerance_cents: 5.0,
                        noise_gate_rms: 0.004,
                    },
                    |_| false,
                );
                assert!(
                    !matches!(d, Decision::WrongString { .. }),
                    "manual={manual:?} hop={hop_i} unexpected WrongString: {d:?}"
                );
                if let Decision::Locked { index, cents, .. } = d {
                    assert_eq!(index, 0, "manual={manual:?} hop={hop_i} locked harmonic: {d:?}");
                    assert!(
                        (cents - (-200.0)).abs() < 3.0,
                        "manual={manual:?} hop={hop_i} expected ~-200c, got {cents}"
                    );
                }
            }
            assert!(
                matches!(d, Decision::Locked { index: 0, cents, .. } if (cents - (-200.0)).abs() < 3.0),
                "manual={manual:?} expected final Locked index 0 near -200c, got {d:?}"
            );
        }
    }

    #[test]
    fn new_fixed_bass_tracks_a0_detuned_minus_250_cents_on_quarter_fft() {
        let bin_hz = 2.9296875_f64; // 48 kHz / 4 / 4096
        let targets = tuning::frequencies([21_u8, 23, 28, 33, 38, 43], 440.0); // A0..G2
        let a0_m250 = targets[0] * 2.0_f64.powf(-250.0 / 1200.0); // ~23.80 Hz
        // Exact 2.9296875 Hz (÷4 4096-pt) Hann bins matching the host contract.
        const WIN: usize = 2048;
        const FFT: usize = 4096;
        let sr = 12_000.0_f64;
        let mut samples = [0.0_f64; WIN];
        let mut win_sum = 0.0_f64;
        let mut rms_sq = 0.0_f64;
        for (n, dst) in samples.iter_mut().enumerate() {
            let w = 0.5 * (1.0 - (2.0 * std::f64::consts::PI * n as f64 / (WIN - 1) as f64).cos());
            let t = n as f64 / sr;
            let x = 0.10 * (2.0 * std::f64::consts::PI * a0_m250 * t).sin()
                + 0.08 * (2.0 * std::f64::consts::PI * a0_m250 * 2.0 * t).sin();
            *dst = x * w;
            win_sum += w;
            rms_sq += x * x;
        }
        let scale = 4.0 / (win_sum * win_sum);
        let mut q_power = [0.0_f64; 513];
        for (k, out) in q_power.iter_mut().enumerate().skip(3) {
            let angle = -2.0 * std::f64::consts::PI * k as f64 / FFT as f64;
            let (sin_d, cos_d) = angle.sin_cos();
            let (mut re, mut im, mut c, mut s) = (0.0_f64, 0.0_f64, 1.0_f64, 0.0_f64);
            for &x in &samples {
                re += x * c;
                im += x * s;
                let next_c = c * cos_d - s * sin_d;
                s = s * cos_d + c * sin_d;
                c = next_c;
            }
            *out = (re * re + im * im) * scale;
        }
        let q_rms = (rms_sq / WIN as f64).sqrt();
        for manual in [None, Some(0)] {
            let mut tuner = AutoTuner::<6>::new_fixed(0.0012);
            let mut d = Decision::Silent;
            for hop_i in 0..12 {
                d = tuner.process(
                    Hop {
                        power: &q_power,
                        bin_hz,
                        rms: q_rms,
                        targets_hz: targets,
                        manual,
                        tolerance_cents: 5.0,
                        noise_gate_rms: 0.004,
                    },
                    |_| false,
                );
                assert!(
                    !matches!(d, Decision::WrongString { .. }),
                    "manual={manual:?} hop={hop_i} unexpected WrongString: {d:?}"
                );
                if let Decision::Locked { index, cents, .. } = d {
                    assert_eq!(index, 0, "manual={manual:?} hop={hop_i} wrong index: {d:?}");
                    assert!(
                        (cents - (-250.0)).abs() < 10.0,
                        "manual={manual:?} hop={hop_i} expected ~-250c, got {cents}"
                    );
                }
            }
            assert!(
                matches!(d, Decision::Locked { index: 0, cents, .. } if (cents - (-250.0)).abs() < 10.0),
                "manual={manual:?} expected final Locked index 0 near -250c, got {d:?}"
            );
        }
    }

    #[test]
    fn new_fixed_guitar_g3_locks_over_weak_50hz_hum() {
        let targets = tuning::frequencies(tuning::GUITAR, 440.0);
        let g3 = targets[3]; // 195.998 Hz
        let hop_samples = 960_usize; // 20 ms @ 48 kHz
        let mut tuner = AutoTuner::<6>::new_fixed(0.0012);
        let mut d = Decision::Silent;
        for hop_i in 0..12 {
            let (power, bin_hz, rms) = crate::chromatic::tests::hann_8192_spectrum_at(
                48_000.0,
                &[(g3, 0.10), (50.0, 0.03)],
                hop_i * hop_samples,
            );
            d = tuner.process(
                Hop {
                    power: &power,
                    bin_hz,
                    rms,
                    targets_hz: targets,
                    manual: None,
                    tolerance_cents: 5.0,
                    noise_gate_rms: 0.004,
                },
                |_| false,
            );
            if let Decision::Locked { index, cents, .. } = d {
                assert_eq!(index, 3, "hop={hop_i} expected G3 (index 3), got {d:?}");
                assert!(cents.abs() < 2.0, "hop={hop_i} expected ~0c, got {cents}");
            }
        }
        assert!(
            matches!(d, Decision::Locked { index: 3, cents, .. } if cents.abs() < 2.0),
            "expected final G3 lock near 0c over 50 Hz hum, got {d:?}"
        );
    }

    #[test]
    fn noise_floor_rms_adapts_upward_and_downward() {
        let mut tuner = AutoTuner::<4>::new(0.0012);
        let initial = tuner.noise_floor_rms();
        assert!((initial - 0.0012).abs() < 1e-7);

        let silent = [0.0; 513];
        let targets = tuning::frequencies(tuning::UKULELE, 440.0);
        for _ in 0..5 {
            let d = tuner.process(
                Hop {
                    power: &silent,
                    bin_hz: 48_000.0 / 8192.0,
                    rms: 0.010,
                    targets_hz: targets,
                    manual: None,
                    tolerance_cents: 5.0,
                    noise_gate_rms: 0.004,
                },
                |_| false,
            );
            assert_eq!(d, Decision::Noise);
        }
        let raised = tuner.noise_floor_rms();
        assert!(
            raised > initial,
            "expected noise_floor_rms to rise above {initial}, got {raised}"
        );

        for _ in 0..5 {
            let d = tuner.process(
                Hop {
                    power: &silent,
                    bin_hz: 48_000.0 / 8192.0,
                    rms: 0.0002,
                    targets_hz: targets,
                    manual: None,
                    tolerance_cents: 5.0,
                    noise_gate_rms: 0.004,
                },
                |_| false,
            );
            assert_eq!(d, Decision::Silent);
        }
        let lowered = tuner.noise_floor_rms();
        assert!(
            lowered < raised,
            "expected noise_floor_rms to drop below {raised}, got {lowered}"
        );
    }

    #[test]
    fn release_clears_active_lock_and_preserves_confirmed_capo() {
        let base = tuning::GUITAR;
        let mut tuner = AutoTuner::<6>::new(0.0012);
        for note in base {
            pluck(&mut tuner, base, note + 2, None, false);
        }
        assert_eq!(tuner.detected_capo(), Some(2));
        assert!(tuner.pitch_hz().is_some());
        assert!(tuner.tracker.active().is_some());
        let saved_cents = tuner.string_cents(0);
        assert!(saved_cents.is_some());

        tuner.release();
        assert_eq!(tuner.pitch_hz(), None);
        assert_eq!(tuner.ringing, None);
        assert_eq!(tuner.attack, 0);
        assert!(tuner.tracker.active().is_none());
        assert_eq!(tuner.detected_capo(), Some(2));
        assert_eq!(tuner.capo(), 2);
        assert_eq!(tuner.string_cents(0), saved_cents);

        let hz = tuning::frequencies([base[5] + 2], 440.0)[0];
        let after = feed(&mut tuner, base, [hz], None, false);
        assert_eq!(after, Decision::Identifying);
        assert_eq!(tuner.detected_capo(), Some(2));
    }

    #[test]
    fn auto_capo_four_string_bass_at_or_above_36hz_keeps_max_order_6() {
        let base = tuning::BASS; // E1 = 41.20 Hz >= 36.0 Hz
        let targets = tuning::frequencies(base, 440.0);
        let e1 = targets[0];
        assert!((36.0..60.0).contains(&e1));
        let bin_hz = 48_000.0 / 8192.0;
        let mut power = [0.0; 513];
        for h in 7..=10 {
            let k = (e1 * h as f64 / bin_hz).round() as usize;
            power[k] = 1.0;
        }

        let mut auto_tuner = AutoTuner::<4>::new(0.0012);
        auto_tuner.process(
            Hop {
                power: &power,
                bin_hz,
                rms: 0.1,
                targets_hz: targets,
                manual: None,
                tolerance_cents: 5.0,
                noise_gate_rms: 0.004,
            },
            |_| false,
        );
        let auto_hz = auto_tuner
            .pitch_hz()
            .expect("auto_capo should still detect an upper subharmonic");
        assert!(
            (auto_hz - e1).abs() > 10.0,
            "auto_capo E1 >= 36 Hz must keep max_order=6 (got {auto_hz} Hz near E1={e1} Hz)"
        );

        let mut fixed_tuner = AutoTuner::<4>::new_fixed(0.0012);
        fixed_tuner.process(
            Hop {
                power: &power,
                bin_hz,
                rms: 0.1,
                targets_hz: targets,
                manual: None,
                tolerance_cents: 5.0,
                noise_gate_rms: 0.004,
            },
            |_| false,
        );
        let fixed_hz = fixed_tuner
            .pitch_hz()
            .expect("fixed mode should recover E1 from harmonics 7..=10");
        assert!(
            (fixed_hz - e1).abs() < 1.0,
            "fixed mode low_target must use max_order=10 (got {fixed_hz} Hz, want {e1} Hz)"
        );
    }

    #[test]
    fn auto_capo_below_36hz_enables_max_order_10() {
        let base = tuning::BASS_5; // B0 = 30.87 Hz < 36.0 Hz
        let targets = tuning::frequencies(base, 440.0);
        let b0 = targets[0];
        assert!(b0 < 36.0);
        let (power, bin_hz, rms) = crate::chromatic::tests::hann_8192_spectrum_at(
            48_000.0,
            &[
                (b0 * 7.0, 0.10),
                (b0 * 8.0, 0.10),
                (b0 * 9.0, 0.10),
                (b0 * 10.0, 0.10),
            ],
            0,
        );
        let order6 = spectrum_in_range(&power, bin_hz, 0.004, 24.0, 1200.0, 6, false)
            .expect("max_order=6 should still see an upper subharmonic");
        assert!(
            (order6.primary - b0).abs() > 10.0,
            "test setup must require max_order > 6 to recover B0 (got {} Hz)",
            order6.primary
        );

        let mut tuner = AutoTuner::<5>::new(0.0012);
        tuner.process(
            Hop {
                power: &power,
                bin_hz,
                rms,
                targets_hz: targets,
                manual: None,
                tolerance_cents: 5.0,
                noise_gate_rms: 0.004,
            },
            |_| false,
        );
        let recovered = tuner
            .pitch_hz()
            .expect("auto_capo B0 < 36 Hz must recover missing fundamental");
        assert!(
            (recovered - b0).abs() < 1.0,
            "auto_capo below 36 Hz must enable max_order=10 (got {recovered} Hz, want {b0} Hz)"
        );
    }

    #[test]
    fn new_fixed_bleed_checks_selected_g3_pitch_over_50hz_hum() {
        let targets = tuning::frequencies(tuning::GUITAR, 440.0);
        let g3 = targets[3]; // 195.998 Hz
        let (power, bin_hz, rms) = crate::chromatic::tests::hann_8192_spectrum_at(
            48_000.0,
            &[(g3, 0.10), (50.0, 0.03)],
            0,
        );
        let raw = spectrum_in_range(&power, bin_hz, 0.004, 24.0, 1200.0, 6, false)
            .expect("spectrum must produce raw subharmonic");
        assert!(
            raw.primary < 60.0,
            "precondition: raw spectrum estimate should be near 50 Hz hum, got {} Hz",
            raw.primary
        );

        let mut tuner = AutoTuner::<6>::new_fixed(0.0012);
        let mut seen_hz = None;
        let d = tuner.process(
            Hop {
                power: &power,
                bin_hz,
                rms,
                targets_hz: targets,
                manual: None,
                tolerance_cents: 5.0,
                noise_gate_rms: 0.004,
            },
            |f| {
                seen_hz = Some(f);
                (f - 196.0).abs() < 5.0
            },
        );
        let reported = seen_hz.expect("is_bleed must be called on non-silent hop");
        assert!(
            (reported - g3).abs() < 2.0,
            "is_bleed must receive selected G3 (~{g3} Hz), got {reported} Hz"
        );
        assert_eq!(d, Decision::Muted);
        assert_eq!(tuner.pitch_hz(), None);
        assert!(tuner.tracker.active().is_none());
    }

    #[test]
    fn mandolin_standard_auto_capo_11_and_12_confirm_and_lock_all_strings() {
        const MANDOLIN: [u8; 4] = [55, 62, 69, 76]; // G3, D4, A4, E5
        let cases = [
            (44_100.0_f64, 440.0_f64, 11_u8),
            (44_100.0, 440.0, 12),
            (48_000.0, 440.0, 11),
            (48_000.0, 440.0, 12),
            (48_000.0, 466.0, 12),
            (44_100.0, 466.0, 12),
        ];
        for (sr, a4, capo) in cases {
            let targets = tuning::frequencies(MANDOLIN, a4);
            let mut tuner = AutoTuner::<4>::new(0.0012);
            let mut spectra = Vec::with_capacity(4);
            for (i, &note) in MANDOLIN.iter().enumerate() {
                let shifted = note + capo;
                let base_hz = tuning::frequencies([shifted], a4)[0];
                // Offset string 3 slightly (+12c) so string_cents(3) checks non-zero accuracy too.
                let hz = if i == 3 {
                    base_hz * 2.0_f64.powf(12.0 / 1200.0)
                } else {
                    base_hz
                };
                let spec = crate::chromatic::tests::hann_8192_spectrum_at(
                    sr,
                    &[(hz, 0.10), (hz * 2.0, 0.05)],
                    0,
                );
                spectra.push((hz, spec));
            }
            for (_hz, (power, bin_hz, rms)) in &spectra {
                for _ in 0..16 {
                    tuner.process(
                        Hop {
                            power,
                            bin_hz: *bin_hz,
                            rms: *rms,
                            targets_hz: targets,
                            manual: None,
                            tolerance_cents: 5.0,
                            noise_gate_rms: 0.004,
                        },
                        |_| false,
                    );
                }
            }
            assert_eq!(
                tuner.detected_capo(),
                Some(capo),
                "sr={sr} a4={a4} capo={capo} failed to confirm: status={:?}",
                tuner.capo_status()
            );
            let s3_cents = tuner
                .string_cents(3)
                .expect("string_cents(3) must be settled after capo confirmation");
            assert!(
                (s3_cents - 12.0).abs() < 1.0,
                "sr={sr} a4={a4} capo={capo} string_cents(3)={s3_cents}, expected ~12.0"
            );
            for (i, &(hz, (ref power, bin_hz, rms))) in spectra.iter().enumerate() {
                let expected = 1200.0 * (hz / (targets[i] * 2.0_f64.powf(capo as f64 / 12.0))).log2();
                let mut d = Decision::Silent;
                for _ in 0..12 {
                    d = tuner.process(
                        Hop {
                            power,
                            bin_hz,
                            rms,
                            targets_hz: targets,
                            manual: None,
                            tolerance_cents: 5.0,
                            noise_gate_rms: 0.004,
                        },
                        |_| false,
                    );
                }
                match d {
                    Decision::Locked { index, cents, .. } => {
                        assert_eq!(
                            index, i,
                            "sr={sr} a4={a4} capo={capo} string {i} locked wrong index {index}"
                        );
                        assert!(
                            (cents - expected).abs() < 1.0,
                            "sr={sr} a4={a4} capo={capo} string {i} cents={cents}, expected {expected}"
                        );
                    }
                    other => panic!(
                        "sr={sr} a4={a4} capo={capo} string {i} expected Locked, got {other:?}"
                    ),
                }
            }
        }
    }

    #[test]
    fn mandolin_standard_fixed_capo_12_locks_e6_at_44k1_48k() {
        const SHIFTED: [u8; 4] = [67, 74, 81, 88]; // G4, D5, A5, E6
        for sr in [44_100.0_f64, 48_000.0_f64] {
            let targets = tuning::frequencies(SHIFTED, 440.0);
            let mut tuner = AutoTuner::<4>::new_fixed(0.0012);
            for (i, &target) in targets.iter().enumerate() {
                let detunes: &[f64] = if i == 3 {
                    &[-150.0, 0.0, 150.0]
                } else {
                    &[0.0]
                };
                for &detune in detunes {
                    tuner.release();
                    let hz = target * 2.0_f64.powf(detune / 1200.0);
                    let (power, bin_hz, rms) = crate::chromatic::tests::hann_8192_spectrum_at(
                        sr,
                        &[(hz, 0.10), (hz * 2.0, 0.05)],
                        0,
                    );
                    let mut d = Decision::Silent;
                    for _ in 0..12 {
                        d = tuner.process(
                            Hop {
                                power: &power,
                                bin_hz,
                                rms,
                                targets_hz: targets,
                                manual: None,
                                tolerance_cents: 5.0,
                                noise_gate_rms: 0.004,
                            },
                            |_| false,
                        );
                    }
                    match d {
                        Decision::Locked { index, cents, .. } => {
                            assert_eq!(
                                index, i,
                                "sr={sr} string {i} detune={detune} locked wrong index {index}"
                            );
                            assert!(
                                (cents - detune).abs() < 1.0,
                                "sr={sr} string {i} detune={detune} got cents={cents}"
                            );
                        }
                        other => panic!(
                            "sr={sr} string {i} detune={detune} expected Locked, got {other:?}"
                        ),
                    }
                }
            }
        }
    }

    #[test]
    fn high_register_6_string_no_oob_and_c6_target_locks() {
        // High-register 6-string tuning including C6 (1046.50 Hz) and E6 (1318.51 Hz).
        let targets = tuning::frequencies([64_u8, 69, 74, 79, 84, 88], 440.0);
        let c6 = targets[4];
        let e6 = targets[5];
        let (c6_power, c6_bin_hz, c6_rms) = crate::chromatic::tests::hann_8192_spectrum_at(
            48_000.0,
            &[(c6, 0.10), (c6 * 2.0, 0.05)],
            0,
        );
        let (e6_power, e6_bin_hz, e6_rms) = crate::chromatic::tests::hann_8192_spectrum_at(
            44_100.0,
            &[(e6, 0.10), (e6 * 2.0, 0.05)],
            0,
        );

        let mut fixed = AutoTuner::<6>::new_fixed(0.0012);
        for (expected_idx, power, bin_hz, rms) in [
            (4_usize, &c6_power, c6_bin_hz, c6_rms),
            (5_usize, &e6_power, e6_bin_hz, e6_rms),
        ] {
            fixed.release();
            let mut d = Decision::Silent;
            for _ in 0..12 {
                d = fixed.process(
                    Hop {
                        power,
                        bin_hz,
                        rms,
                        targets_hz: targets,
                        manual: None,
                        tolerance_cents: 5.0,
                        noise_gate_rms: 0.004,
                    },
                    |_| false,
                );
            }
            match d {
                Decision::Locked { index, cents, .. } => {
                    assert_eq!(index, expected_idx, "expected index {expected_idx}, got {d:?}");
                    assert!(cents.abs() < 1.0, "index {expected_idx} expected ~0c, got {cents}");
                }
                other => panic!("expected Locked index {expected_idx}, got {other:?}"),
            }
        }

        // Also ensure auto_capo path never panics on high-register 6-string spectra
        // (and when max_target=800 Hz allows Sources, 2*hz/bin_hz > 512 is bounds-checked).
        let mut auto = AutoTuner::<6>::new(0.0012);
        for (power, bin_hz, rms) in [
            (&c6_power, c6_bin_hz, c6_rms),
            (&e6_power, e6_bin_hz, e6_rms),
        ] {
            for _ in 0..12 {
                let _ = auto.process(
                    Hop {
                        power,
                        bin_hz,
                        rms,
                        targets_hz: targets,
                        manual: None,
                        tolerance_cents: 5.0,
                        noise_gate_rms: 0.004,
                    },
                    |_| false,
                );
            }
        }

        let mid_hi = tuning::frequencies([55_u8, 60, 64, 69, 74, 79], 440.0); // max G5 = 783.99 < 900
        let (hi_power, hi_bin_hz, hi_rms) = crate::chromatic::tests::hann_8192_spectrum_at(
            44_100.0,
            &[(1500.0, 0.10)],
            0,
        );
        let mut mid_hi_tuner = AutoTuner::<6>::new(0.0012);
        for _ in 0..12 {
            let _ = mid_hi_tuner.process(
                Hop {
                    power: &hi_power,
                    bin_hz: hi_bin_hz,
                    rms: hi_rms,
                    targets_hz: mid_hi,
                    manual: None,
                    tolerance_cents: 5.0,
                    noise_gate_rms: 0.004,
                },
                |_| false,
            );
        }
    }
}
