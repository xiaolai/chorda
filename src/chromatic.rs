//! Allocation-free chromatic pitch tracker reusing `Tracker`'s gate and
//! continuity state machine without `Sources` or `Survey`.
use crate::{
    pitch::{spectrum_in_range_pv, Spectrum},
    AnalyzedFrame, Decision, Measurement, PluckPhase, Tracker, BINS, MIN_ACQ_CONFIDENCE,
    MIN_ACQ_HARMONIC_FIT, MPM_MIN_CLARITY,
};

// Symmetric interpolation margins for the documented 23.5..=1600.0 Hz range so
// boundary Hann-FFT peaks stay locked without dropouts or octave-halving.
const MIN_HZ: f64 = 23.0;
const MAX_HZ: f64 = 1608.0;
const MAX_ORDER: u8 = 10;
const A4_MIN_HZ: f64 = 415.0;
const A4_MAX_HZ: f64 = 466.0;

/// Input for one 20 ms chromatic analysis hop.
pub struct ChromaticHop<'a> {
    /// Bins 0..=512 of a Hann power spectrum.
    pub power: &'a [f64; BINS + 1],
    pub bin_hz: f64,
    pub rms: f64,
    /// Reference A4 frequency in Hz, clamped to `415.0..=466.0` inside `process()`.
    pub a4_hz: f64,
    pub tolerance_cents: f64,
    /// Explicit gate override when `> 0.0041`, otherwise adaptive noise floor.
    pub noise_gate_rms: f32,
    /// Skip `is_chime_freq` bins only while the host chime is active so C6
    /// (1046.5 Hz) continues to tune normally when quiet.
    pub ignore_chime: bool,
}

/// Single-note chromatic tuner with 12-TET MIDI attribution.
pub struct Chromatic {
    tracker: Tracker,
    pitch: Option<f64>,
    midi: Option<i32>,
    pub noise_floor_rms: f32,
    pub measurement: Option<Measurement>,
}

impl Chromatic {
    pub fn new(noise_floor_rms: f32) -> Self {
        Self {
            tracker: Tracker::new(noise_floor_rms),
            pitch: None,
            midi: None,
            noise_floor_rms,
            measurement: None,
        }
    }

    /// Forget pitch continuity after an externally blanked interval.
    pub fn release(&mut self) {
        self.tracker.release();
        self.pitch = None;
        self.midi = None;
        self.measurement = None;
    }

    /// Current tracked pitch in Hz (smoothed when locked, raw during acquisition).
    pub fn pitch_hz(&self) -> Option<f64> {
        self.pitch
    }

    /// Nearest 12-TET MIDI note number for `pitch_hz()` under the latest `a4_hz`.
    pub fn midi(&self) -> Option<i32> {
        self.midi
    }

    #[inline]
    fn hz_to_midi(hz: f64, a4_hz: f64) -> i32 {
        (69.0 + 12.0 * (hz / a4_hz).log2()).round() as i32
    }

    /// Process one hop. `is_bleed` marks speaker leakage at the measured Hz;
    /// rejected frames clear acquisition and return `Decision::Muted`.
    pub fn process(
        &mut self,
        hop: ChromaticHop<'_>,
        is_bleed: impl FnOnce(f64) -> bool,
    ) -> Decision {
        let spec = spectrum_in_range_pv(
            hop.power,
            None,
            hop.bin_hz,
            hop.noise_gate_rms,
            MIN_HZ,
            MAX_HZ,
            MAX_ORDER,
            hop.ignore_chime,
        );
        self.finish_process(
            spec,
            hop.rms,
            hop.a4_hz,
            hop.tolerance_cents,
            hop.noise_gate_rms,
            is_bleed,
        )
    }

    /// Processes a `PcmFrontend` [`AnalyzedFrame`] using Phase-Vocoder `inst_hz`,
    /// direct MPM/NSDF estimates below `100 Hz` (`clarity >= 0.88`), and optional
    /// Bass FFT fallback.
    pub fn process_analyzed(
        &mut self,
        frame: &AnalyzedFrame,
        a4_hz: f64,
        tolerance_cents: f64,
        noise_gate_rms: f32,
        ignore_chime: bool,
        is_bleed: impl FnOnce(f64) -> bool,
    ) -> Decision {
        let mut spec = spectrum_in_range_pv(
            &frame.power,
            Some(&frame.inst_hz),
            frame.bin_hz,
            noise_gate_rms,
            MIN_HZ,
            MAX_HZ,
            MAX_ORDER,
            ignore_chime,
        );
        if frame.use_bass_band
            && spec.as_ref().is_none_or(|s| s.primary < 100.0)
            && frame.bass_bin_hz > 0.0
        {
            if let Some(bass_spec) = spectrum_in_range_pv(
                &frame.bass_power,
                None,
                frame.bass_bin_hz,
                noise_gate_rms,
                MIN_HZ,
                160.0,
                MAX_ORDER,
                ignore_chime,
            ) {
                spec = Some(bass_spec);
            }
        }
        // Direct time-domain MPM/NSDF below 100 Hz when clarity >= 0.88.
        let mpm_direct = frame
            .mpm_hz
            .filter(|&hz| frame.mpm_clarity >= MPM_MIN_CLARITY && (MIN_HZ..100.0).contains(&hz));
        if let Some(mpm_hz) = mpm_direct {
            let harmonics = spec.as_ref().map_or(1, |s| s.harmonics);
            let score = spec.as_ref().map_or(frame.rms * std::f64::consts::SQRT_2, |s| s.score);
            return self.finish_direct(
                mpm_hz,
                frame.mpm_clarity as f32,
                1.0,
                harmonics,
                score as f32,
                frame.rms,
                a4_hz,
                tolerance_cents,
                noise_gate_rms,
                is_bleed,
            );
        }
        self.finish_process(spec, frame.rms, a4_hz, tolerance_cents, noise_gate_rms, is_bleed)
    }

    fn finish_process(
        &mut self,
        spec: Option<Spectrum>,
        rms: f64,
        a4_hz: f64,
        tolerance_cents: f64,
        noise_gate_rms: f32,
        is_bleed: impl FnOnce(f64) -> bool,
    ) -> Decision {
        self.tracker.noise_floor_rms = self.noise_floor_rms;
        self.tracker.begin(None);
        let sustaining = self.tracker.active.is_some();
        let obs = match self
            .tracker
            .gate_rms(rms, noise_gate_rms, spec, sustaining)
        {
            Ok(obs) => obs,
            Err(rejected) => {
                self.noise_floor_rms = self.tracker.noise_floor_rms;
                self.pitch = None;
                self.midi = None;
                self.measurement = None;
                return rejected;
            }
        };
        let conf = (obs.amplitude / (rms * std::f64::consts::SQRT_2)).min(1.0) as f32;
        let fit = obs.harmonic_fit as f32;
        self.finish_common(
            obs.primary,
            conf,
            fit,
            obs.harmonics,
            obs.score as f32,
            rms,
            a4_hz,
            tolerance_cents,
            is_bleed,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_direct(
        &mut self,
        raw_hz: f64,
        conf: f32,
        fit: f32,
        harmonics: u8,
        score: f32,
        rms: f64,
        a4_hz: f64,
        tolerance_cents: f64,
        noise_gate_rms: f32,
        is_bleed: impl FnOnce(f64) -> bool,
    ) -> Decision {
        self.tracker.noise_floor_rms = self.noise_floor_rms;
        self.tracker.begin(None);
        let sustaining = self.tracker.active.is_some();
        if let Err(rejected) = self
            .tracker
            .gate_rms(rms, noise_gate_rms, Some(raw_hz), sustaining)
        {
            self.noise_floor_rms = self.tracker.noise_floor_rms;
            self.pitch = None;
            self.midi = None;
            self.measurement = None;
            return rejected;
        }
        self.finish_common(
            raw_hz,
            conf,
            fit,
            harmonics,
            score,
            rms,
            a4_hz,
            tolerance_cents,
            is_bleed,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_common(
        &mut self,
        raw_hz: f64,
        confidence: f32,
        harmonic_fit: f32,
        harmonics: u8,
        score: f32,
        _rms: f64,
        a4_hz: f64,
        tolerance_cents: f64,
        is_bleed: impl FnOnce(f64) -> bool,
    ) -> Decision {
        let a4_hz = if a4_hz.is_finite() {
            a4_hz.clamp(A4_MIN_HZ, A4_MAX_HZ)
        } else {
            440.0
        };
        if is_bleed(raw_hz) {
            self.release();
            self.noise_floor_rms = self.tracker.noise_floor_rms;
            return Decision::Muted;
        }
        let raw_slot = Self::hz_to_midi(raw_hz, a4_hz).clamp(0, 127) as usize;
        let prev_locked = self.tracker.locked_pair();
        let is_fresh_acq = prev_locked.is_none_or(|(s, prev_hz)| {
            s != raw_slot || (raw_hz / f64::from(prev_hz) - 1.0).abs() >= 0.012
        });
        if is_fresh_acq
            && (harmonic_fit < MIN_ACQ_HARMONIC_FIT || confidence < MIN_ACQ_CONFIDENCE)
        {
            self.noise_floor_rms = self.tracker.noise_floor_rms;
            return if self.tracker.active.is_none() {
                self.pitch = None;
                self.midi = None;
                self.measurement = None;
                Decision::Noise
            } else {
                Decision::Identifying
            };
        }
        let measurement = Measurement {
            hz: raw_hz,
            confidence,
            harmonic_fit,
            harmonics,
            score,
        };
        self.tracker.measurement = Some(measurement);
        self.measurement = Some(measurement);
        self.noise_floor_rms = self.tracker.noise_floor_rms;

        let outcome = self
            .tracker
            .advance(Some(raw_slot), raw_hz, raw_hz, false, false, false);
        if outcome.phase != PluckPhase::Locked {
            self.pitch = Some(raw_hz);
            self.midi = Some(Self::hz_to_midi(raw_hz, a4_hz));
            return Decision::Identifying;
        }
        let Some(hz) = outcome.smoothed_hz else {
            self.pitch = Some(raw_hz);
            self.midi = Some(Self::hz_to_midi(raw_hz, a4_hz));
            return Decision::Identifying;
        };
        let midi = Self::hz_to_midi(hz, a4_hz);
        let target_hz = a4_hz * 2.0_f64.powf((midi as f64 - 69.0) / 12.0);
        let cents = 1200.0 * (hz / target_hz).log2();
        let direction = if cents.abs() <= tolerance_cents {
            3
        } else if cents < 0.0 {
            1
        } else {
            2
        };
        self.pitch = Some(hz);
        self.midi = Some(midi);
        Decision::Locked {
            index: midi.clamp(0, 127) as usize,
            hz,
            cents,
            direction,
            acquired: outcome.acquired,
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn tone_power(hz: f64, bin_hz: f64, harmonics: &[usize]) -> [f64; BINS + 1] {
        let mut power = [0.0; BINS + 1];
        for (idx, &h) in harmonics.iter().enumerate() {
            let f = hz * h as f64;
            let bin = (f / bin_hz).round() as usize;
            if (3..BINS).contains(&bin) {
                power[bin] += 1.0 / (idx as f64 + 1.0);
            }
        }
        power
    }

    fn exact_tone(hz: f64) -> ([f64; BINS + 1], f64) {
        let mut power = [0.0; BINS + 1];
        power[80] = 1.0;
        power[160] = 0.5;
        (power, hz / 80.0)
    }

    /// Exact 4096-sample Hann / 8192-point FFT power spectrum (bins 0..=512)
    /// scaled by `4 / sum(window)^2` matching the documented host contract.
    pub(crate) fn hann_8192_spectrum_at(
        sample_rate: f64,
        sines: &[(f64, f64)],
        start_sample: usize,
    ) -> ([f64; BINS + 1], f64, f64) {
        const WIN: usize = 4096;
        const FFT: usize = 8192;
        let mut samples = [0.0_f64; WIN];
        let mut win_sum = 0.0_f64;
        let mut rms_sq = 0.0_f64;
        for (n, dst) in samples.iter_mut().enumerate() {
            let w = 0.5 * (1.0 - (2.0 * std::f64::consts::PI * n as f64 / (WIN - 1) as f64).cos());
            let t = (start_sample + n) as f64 / sample_rate;
            let mut x = 0.0_f64;
            for &(hz, amp) in sines {
                x += amp * (2.0 * std::f64::consts::PI * hz * t).sin();
            }
            *dst = x * w;
            win_sum += w;
            rms_sq += x * x;
        }
        let scale = 4.0 / (win_sum * win_sum);
        let mut power = [0.0_f64; BINS + 1];
        for (k, out) in power.iter_mut().enumerate().skip(3) {
            let angle = -2.0 * std::f64::consts::PI * k as f64 / FFT as f64;
            let (mut re, mut im) = (0.0_f64, 0.0_f64);
            // Recurrence avoids 2M trig calls while staying accurate to <1e-12.
            let (sin_d, cos_d) = angle.sin_cos();
            let (mut c, mut s) = (1.0_f64, 0.0_f64);
            for &x in &samples {
                re += x * c;
                im += x * s;
                let next_c = c * cos_d - s * sin_d;
                s = s * cos_d + c * sin_d;
                c = next_c;
            }
            *out = (re * re + im * im) * scale;
        }
        (power, sample_rate / FFT as f64, (rms_sq / WIN as f64).sqrt())
    }

    fn hann_8192_spectrum(sample_rate: f64, sines: &[(f64, f64)]) -> ([f64; BINS + 1], f64, f64) {
        hann_8192_spectrum_at(sample_rate, sines, 0)
    }

    #[allow(clippy::too_many_arguments)]
    fn step(
        tuner: &mut Chromatic,
        power: &[f64; BINS + 1],
        bin_hz: f64,
        rms: f64,
        a4_hz: f64,
        noise_gate_rms: f32,
        ignore_chime: bool,
        bleed: bool,
    ) -> Decision {
        tuner.process(
            ChromaticHop {
                power,
                bin_hz,
                rms,
                a4_hz,
                tolerance_cents: 5.0,
                noise_gate_rms,
                ignore_chime,
            },
            |_| bleed,
        )
    }

    #[test]
    fn covers_low_and_high_frequency_edges_and_hpf_missing_fundamentals() {
        let mut tuner = Chromatic::new(0.0012);
        // Low edge: 23.5 Hz (within 23.5..=1600.0).
        let (p_lo, df_lo) = exact_tone(23.5);
        assert_eq!(step(&mut tuner, &p_lo, df_lo, 0.1, 440.0, 0.004, false, false), Decision::Identifying);
        assert_eq!(step(&mut tuner, &p_lo, df_lo, 0.1, 440.0, 0.004, false, false), Decision::Identifying);
        let locked_lo = step(&mut tuner, &p_lo, df_lo, 0.1, 440.0, 0.004, false, false);
        assert!(
            matches!(locked_lo, Decision::Locked { index: 18, acquired: true, .. }),
            "expected F#0 edge lock, got {locked_lo:?}"
        );
        tuner.release();
        assert_eq!(tuner.pitch_hz(), None);
        assert_eq!(tuner.midi(), None);
        assert!(tuner.measurement.is_none());

        // High edge: G6 = 1568 Hz.
        let (p_hi, df_hi) = exact_tone(1568.0);
        let mut d = Decision::Silent;
        for _ in 0..3 {
            d = step(&mut tuner, &p_hi, df_hi, 0.1, 440.0, 0.004, false, false);
        }
        assert!(
            matches!(d, Decision::Locked { index: 91, direction: 3, .. }),
            "expected G6 (MIDI 91) lock, got {d:?}"
        );

        // Phone-mic 150 Hz HPF missing-fundamental A0 (27.5 Hz) and B0 (30.87 Hz).
        let bin_hz = 48_000.0 / 8192.0;
        for (hz, expected_midi) in [(27.5, 21usize), (30.8677, 23usize)] {
            tuner.release();
            let mut hpf_power = [0.0; BINS + 1];
            for h in 1..=10 {
                let f = hz * h as f64;
                if f < 150.0 {
                    continue;
                }
                let bin = f / bin_hz;
                let k = bin.round() as usize;
                // Spread across adjacent bin in Hann-like lobe so interpolation hits exact f.
                hpf_power[k] += 1.0;
                if k + 1 < BINS {
                    hpf_power[k + 1] += (-1.2 * (k as f64 + 1.0 - bin).powi(2)).exp() * 0.25;
                }
                if k > 3 {
                    hpf_power[k - 1] += (-1.2 * (k as f64 - 1.0 - bin).powi(2)).exp() * 0.25;
                }
            }
            let mut out = Decision::Silent;
            for _ in 0..4 {
                out = step(&mut tuner, &hpf_power, bin_hz, 0.1, 440.0, 0.004, false, false);
            }
            assert!(
                matches!(out, Decision::Locked { index, .. } if index == expected_midi),
                "expected MIDI {expected_midi} for {hz} Hz under 150 Hz HPF, got {out:?}"
            );
            assert_eq!(tuner.midi(), Some(expected_midi as i32));
        }

        // Below the 23.0 Hz lower margin (for 23.5 Hz) pure tones return Noise;
        // above the 1608 Hz upper interpolation margin, 1700 Hz rejects cleanly.
        tuner.release();
        let mut sub = [0.0; BINS + 1];
        sub[10] = 1.0; // 20.0 Hz pure peak
        assert_eq!(
            step(&mut tuner, &sub, 2.0, 0.1, 440.0, 0.004, false, false),
            Decision::Noise
        );
        let mut over = [0.0; BINS + 1];
        over[(1700.0 / bin_hz).round() as usize] = 1.0;
        assert_eq!(
            step(&mut tuner, &over, bin_hz, 0.1, 440.0, 0.004, false, false),
            Decision::Noise
        );
        assert_eq!(tuner.pitch_hz(), None);
    }

    #[test]
    fn hann_8192_lower_edge_23_5hz_locks_continuously_without_dropouts() {
        for sr in [48_000.0_f64, 44_100.0_f64] {
            let hop_samples = (sr * 0.020).round() as usize;
            for hz in [23.5_f64, 23.55_f64] {
                let mut tuner = Chromatic::new(0.0012);
                let mut acquired = false;
                for hop_i in 0..20 {
                    let (power, bin_hz, rms) =
                        hann_8192_spectrum_at(sr, &[(hz, 0.1)], hop_i * hop_samples);
                    let d = step(&mut tuner, &power, bin_hz, rms, 440.0, 0.004, false, false);
                    assert_ne!(
                        d,
                        Decision::Noise,
                        "sr={sr} hz={hz} hop={hop_i} dropped to Noise"
                    );
                    if let Decision::Locked { index, hz: out_hz, .. } = d {
                        acquired = true;
                        assert_eq!(index, 18, "sr={sr} hz={hz} hop={hop_i} got index {index}");
                        assert!(
                            (out_hz - hz).abs() < 1.0,
                            "sr={sr} hz={hz} hop={hop_i} got {out_hz} Hz"
                        );
                    } else if acquired {
                        panic!("sr={sr} hz={hz} hop={hop_i} lost lock: {d:?}");
                    }
                }
                assert!(acquired, "sr={sr} hz={hz} never acquired lock");
            }
        }
    }

    #[test]
    fn hann_8192_1600hz_locks_at_1600hz_and_chime_sidelobes_never_lock() {
        // Codex R1 P1 #1: 4096-Hann / 8192-FFT 1600 Hz sine interpolates slightly above
        // 1600.0 Hz (1600.00647 Hz @ 48 kHz, 1600.01594 Hz @ 44.1 kHz); must lock ~1600 Hz.
        for sr in [48_000.0, 44_100.0] {
            let (power, bin_hz, rms) = hann_8192_spectrum(sr, &[(1600.0, 0.1)]);
            let mut tuner = Chromatic::new(0.0012);
            let mut d = Decision::Silent;
            for _ in 0..3 {
                d = step(&mut tuner, &power, bin_hz, rms, 440.0, 0.004, false, false);
            }
            match d {
                Decision::Locked { index, hz, .. } => {
                    assert_eq!(index, 91, "sr={sr} must lock MIDI 91, not octave-low MIDI 79");
                    assert!((hz - 1600.0).abs() < 1.0, "sr={sr} got {hz} Hz");
                }
                other => panic!("sr={sr} expected 1600 Hz lock, got {other:?}"),
            }
            // Direct strict max_hz=1600.0 call must reject instead of halving to ~800 Hz.
            assert!(
                crate::pitch::spectrum_in_range(&power, bin_hz, 0.004, 23.5, 1600.0, 10, false)
                    .is_none(),
                "sr={sr} strict max_hz=1600.0 must not halve to 800 Hz"
            );
        }

        // Codex R1 P1 #2: pure 0.1-amp 1046.5 Hz Hann-8192 chime with ignore_chime=true
        // must return Noise with zero lock on Hann sidelobes (~140.16 Hz).
        for sr in [48_000.0, 44_100.0] {
            let (chime, bin_hz, rms) = hann_8192_spectrum(sr, &[(1046.5, 0.1)]);
            let mut tuner = Chromatic::new(0.0012);
            for hop_i in 0..5 {
                let d = step(&mut tuner, &chime, bin_hz, rms, 440.0, 0.004, true, false);
                assert_eq!(
                    d,
                    Decision::Noise,
                    "sr={sr} hop {hop_i} must not lock on chime sidelobe: {d:?}"
                );
                assert_eq!(tuner.pitch_hz(), None);
            }

            // Simultaneous non-chime note (A4 = 440 Hz) still tracks cleanly with chime active.
            let (mix, mix_df, mix_rms) =
                hann_8192_spectrum(sr, &[(1046.5, 0.1), (440.0, 0.1)]);
            let mut mix_d = Decision::Silent;
            for _ in 0..3 {
                mix_d = step(&mut tuner, &mix, mix_df, mix_rms, 440.0, 0.004, true, false);
            }
            assert!(
                matches!(mix_d, Decision::Locked { index: 69, .. }),
                "sr={sr} A4 must lock through active chime: {mix_d:?}"
            );
        }
    }

    #[test]
    fn respects_and_clamps_a4_reference() {
        for (req_a4, eff_a4) in [(415.0, 415.0), (440.0, 440.0), (466.0, 466.0), (400.0, 415.0), (500.0, 466.0)] {
            let mut tuner = Chromatic::new(0.0012);
            let (power, bin_hz) = exact_tone(eff_a4);
            let mut d = Decision::Silent;
            for _ in 0..3 {
                d = step(&mut tuner, &power, bin_hz, 0.1, req_a4, 0.004, false, false);
            }
            match d {
                Decision::Locked { index, cents, direction, .. } => {
                    assert_eq!(index, 69, "req={req_a4}");
                    assert!(cents.abs() < 0.01, "req={req_a4} cents={cents}");
                    assert_eq!(direction, 3);
                }
                other => panic!("req={req_a4}: {other:?}"),
            }
            assert_eq!(tuner.midi(), Some(69));
        }
    }

    #[test]
    fn rejects_one_and_two_hop_octave_jumps_and_smooths_peg_turns() {
        let mut tuner = Chromatic::new(0.0012);
        let (a4, df4) = exact_tone(440.0);
        let (a5, df5) = exact_tone(880.0);
        for _ in 0..4 {
            step(&mut tuner, &a4, df4, 0.1, 440.0, 0.004, false, false);
        }
        // 1-hop and 2-hop octave jumps must emit Identifying and immediately resume A4.
        assert_eq!(step(&mut tuner, &a5, df5, 0.1, 440.0, 0.004, false, false), Decision::Identifying);
        let resumed1 = step(&mut tuner, &a4, df4, 0.1, 440.0, 0.004, false, false);
        assert!(matches!(resumed1, Decision::Locked { index: 69, acquired: false, .. }));

        assert_eq!(step(&mut tuner, &a5, df5, 0.1, 440.0, 0.004, false, false), Decision::Identifying);
        assert_eq!(step(&mut tuner, &a5, df5, 0.1, 440.0, 0.004, false, false), Decision::Identifying);
        let resumed2 = step(&mut tuner, &a4, df4, 0.1, 440.0, 0.004, false, false);
        assert!(matches!(resumed2, Decision::Locked { index: 69, acquired: false, .. }));

        // Fast peg turn (> 0.4%, < 1.2%) uses alpha = 0.55; slow drift (<= 0.4%) uses alpha = 0.18.
        let fast_hz = 440.0 * 1.008;
        let (pf, dff) = exact_tone(fast_hz);
        let fast_d = step(&mut tuner, &pf, dff, 0.1, 440.0, 0.004, false, false);
        let Decision::Locked { hz: smoothed_fast, .. } = fast_d else {
            panic!("expected Locked, got {fast_d:?}");
        };
        let expected_fast = 440.0 + 0.55 * (fast_hz - 440.0);
        assert!((smoothed_fast - expected_fast).abs() < 0.05, "got {smoothed_fast} vs {expected_fast}");

        let slow_hz = smoothed_fast * 1.002;
        let (ps, dfs) = exact_tone(slow_hz);
        let slow_d = step(&mut tuner, &ps, dfs, 0.1, 440.0, 0.004, false, false);
        let Decision::Locked { hz: smoothed_slow, .. } = slow_d else {
            panic!("expected Locked, got {slow_d:?}");
        };
        let expected_slow = smoothed_fast + 0.18 * (slow_hz - smoothed_fast);
        assert!((smoothed_slow - expected_slow).abs() < 0.05, "got {smoothed_slow} vs {expected_slow}");

        // Smooth glide across the semitone boundary (A4 -> A#4) reattributes MIDI in place without acquired=true.
        let mut hz = smoothed_slow;
        let mut saw_midi_70 = false;
        for _ in 0..16 {
            hz *= 1.005;
            let (p, df) = exact_tone(hz);
            let d = step(&mut tuner, &p, df, 0.1, 440.0, 0.004, false, false);
            if let Decision::Locked { index, acquired, cents, .. } = d {
                assert!(!acquired, "smooth glide must reattribute in place");
                assert!(cents.abs() <= 50.1, "index {index} cents {cents} out of semitone bounds");
                if index == 70 {
                    saw_midi_70 = true;
                }
            } else {
                panic!("smooth glide dropped lock: {d:?}");
            }
        }
        assert!(saw_midi_70, "expected in-place glide to MIDI 70");
    }

    #[test]
    fn c6_tunes_when_quiet_and_is_masked_when_ignore_chime_is_true() {
        let bin_hz = 48_000.0 / 8192.0;
        let c6 = tone_power(1046.5, bin_hz, &[1]);
        let mut quiet = Chromatic::new(0.0012);
        let mut d = Decision::Silent;
        for _ in 0..3 {
            d = step(&mut quiet, &c6, bin_hz, 0.1, 440.0, 0.004, false, false);
        }
        assert!(matches!(d, Decision::Locked { index: 84, .. }), "C6 must tune when quiet: {d:?}");

        let mut chiming = Chromatic::new(0.0012);
        assert_eq!(step(&mut chiming, &c6, bin_hz, 0.1, 440.0, 0.004, true, false), Decision::Noise);

        // Non-chime note (A4 = 440 Hz) still tunes even with a loud chime present when ignore_chime=true.
        let mut mix = tone_power(440.0, bin_hz, &[1, 2]);
        for (k, &v) in c6.iter().enumerate() {
            mix[k] += v * 4.0;
        }
        let mut mixed = Decision::Silent;
        for _ in 0..3 {
            mixed = step(&mut chiming, &mix, bin_hz, 0.1, 440.0, 0.004, true, false);
        }
        assert!(
            matches!(mixed, Decision::Locked { index: 69, .. }),
            "A4 must tune through chime when ignore_chime=true: {mixed:?}"
        );
    }

    #[test]
    fn bleed_resets_acquisition_and_adaptive_floor_allows_decay() {
        let mut tuner = Chromatic::new(0.0012);
        let (a4, df4) = exact_tone(440.0);
        // Bleed breaks acquisition before hop 3 and clears state.
        assert_eq!(step(&mut tuner, &a4, df4, 0.1, 440.0, 0.004, false, false), Decision::Identifying);
        assert_eq!(step(&mut tuner, &a4, df4, 0.1, 440.0, 0.004, false, false), Decision::Identifying);
        assert_eq!(step(&mut tuner, &a4, df4, 0.1, 440.0, 0.004, false, true), Decision::Muted);
        assert_eq!(tuner.pitch_hz(), None);
        assert_eq!(tuner.midi(), None);
        assert!(tuner.measurement.is_none());
        assert_eq!(step(&mut tuner, &a4, df4, 0.1, 440.0, 0.004, false, false), Decision::Identifying);
        assert_eq!(step(&mut tuner, &a4, df4, 0.1, 440.0, 0.004, false, false), Decision::Identifying);
        assert!(matches!(
            step(&mut tuner, &a4, df4, 0.1, 440.0, 0.004, false, false),
            Decision::Locked { index: 69, acquired: true, .. }
        ));

        // Adaptive noise floor EMA (0.06) and 0.25x sustain decay headroom.
        let mut floor_tuner = Chromatic::new(0.0012);
        let empty = [0.0; BINS + 1];
        step(&mut floor_tuner, &empty, df4, 0.003, 440.0, 0.004, false, false);
        let expected_floor = 0.0012_f32 + 0.06 * (0.003 - 0.0012);
        assert!((floor_tuner.noise_floor_rms - expected_floor).abs() < 1e-6);

        let mut decay = Chromatic::new(0.001);
        for _ in 0..3 {
            step(&mut decay, &a4, df4, 0.05, 440.0, 0.004, false, false);
        }
        // Locked open=0.001 -> sustained gate=0.00025; 0.0004 stays locked, 0.0002 releases.
        assert!(matches!(
            step(&mut decay, &a4, df4, 0.0004, 440.0, 0.004, false, false),
            Decision::Locked { index: 69, .. }
        ));
        assert_eq!(step(&mut decay, &a4, df4, 0.0002, 440.0, 0.004, false, false), Decision::Silent);
        assert_eq!(decay.pitch_hz(), None);

        // Explicit gate override (> 0.0041) suppresses lower RMS.
        assert_eq!(step(&mut decay, &a4, df4, 0.015, 440.0, 0.02, false, false), Decision::Silent);
    }
}
