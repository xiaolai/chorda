//! Fretted string tuning, independent of audio I/O, FFT backend and UI.
//! See the crate README for the analysis window and streaming contract.
#![forbid(unsafe_code)]

mod auto;
mod pitch;
pub use auto::{tuning, AutoTuner};

const BINS: usize = 512;

/// Input for one 20 ms hop. Targets are positive Hz, in the caller's string order.
pub struct Hop<'a, const N: usize = 6> {
    /// Bins 0..=512 of a Hann power spectrum. One neighbour is needed for interpolation.
    pub power: &'a [f64; BINS + 1],
    pub bin_hz: f64,
    pub rms: f64,
    pub targets_hz: [f64; N],
    pub manual: Option<usize>,
    pub tolerance_cents: f64,
    pub noise_gate_rms: f32,
}

/// Current unfiltered measurement. Available during acquisition as well as lock.
#[derive(Clone, Copy, Debug)]
pub struct Measurement {
    pub hz: f64,
    pub confidence: f32,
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

/// One tracker per input stream. Construct a fresh tracker when changing tunings.
pub struct Tracker {
    background: [f32; BINS],
    pending: Option<(usize, f64, u8)>,
    locked: Option<(usize, f32)>,
    pub noise_floor_rms: f32,
    pub measurement: Option<Measurement>,
}

impl Tracker {
    pub fn new(noise_floor_rms: f32) -> Self {
        Self {
            background: [0.0; BINS],
            pending: None,
            locked: None,
            noise_floor_rms,
            measurement: None,
        }
    }

    /// Forget pitch continuity after an externally blanked interval.
    pub fn release(&mut self) {
        self.locked = None;
        self.pending = None;
        self.measurement = None;
    }

    /// The host identifies speaker leakage at the measured Hz. Rejected
    /// frames never contribute to the three-hop acquisition counter.
    pub fn process(&mut self, hop: Hop<'_>, is_bleed: impl FnOnce(f64) -> bool) -> Decision {
        let previous_hz = self.locked.map_or(0.0, |(_, hz)| hz as f64);
        let measurement = self.measure(hop.power, hop.bin_hz, &hop.targets_hz, previous_hz);
        self.measurement = None;
        let note = match self.gate(&hop, measurement, false) {
            Ok(note) => note,
            Err(rejected) => return rejected,
        };
        if is_bleed(note.hz) {
            self.release();
            return Decision::Muted;
        }
        self.measurement = Some(Measurement {
            hz: note.hz,
            confidence: (note.amplitude / (hop.rms * 2.0_f64.sqrt())).min(1.0) as f32,
            harmonics: note.count,
            score: note.score as f32,
        });
        self.confirm(&hop, note.index, note.hz)
    }

    fn gate<T, const N: usize>(
        &mut self,
        hop: &Hop<'_, N>,
        measurement: Option<T>,
        sustained: bool,
    ) -> Result<T, Decision> {
        if measurement.is_none() {
            self.noise_floor_rms += 0.06 * (hop.rms as f32 - self.noise_floor_rms);
        }
        let gate = if hop.noise_gate_rms > 0.0041 {
            hop.noise_gate_rms as f64
        } else {
            let open = (self.noise_floor_rms as f64)
                .clamp(0.0005, if self.locked.is_some() { 0.001 } else { 0.004 });
            // Let a pluck decay 12 dB below the adaptive opening level.
            if sustained {
                open * 0.25
            } else {
                open
            }
        };
        measurement.filter(|_| hop.rms >= gate).ok_or_else(|| {
            self.release();
            if hop.rms < gate {
                Decision::Silent
            } else {
                Decision::Noise
            }
        })
    }

    fn confirm<const N: usize>(&mut self, hop: &Hop<'_, N>, slot: usize, pitch: f64) -> Decision {
        let pending = self.pending.take();
        let previous_hz = self.locked.map_or(0.0, |(_, hz)| hz as f64);
        let changed = self.locked.map(|(index, _)| index) != Some(slot);
        let acquire = changed || (pitch / previous_hz - 1.0).abs() > 0.012;
        if acquire {
            let count = match pending {
                Some((index, hz, count)) if index == slot && (pitch / hz - 1.0).abs() < 0.012 => {
                    count + 1
                }
                _ => 1,
            };
            self.pending = Some((slot, pitch, count.min(2)));
            if count < 3 {
                return Decision::Identifying;
            }
        }
        if let Some(target) = hop.manual {
            if slot != target {
                self.locked = None;
                return Decision::WrongString { target };
            }
        }
        let hz = if acquire {
            pitch
        } else {
            let alpha = if (pitch / previous_hz - 1.0).abs() > 0.004 {
                0.55
            } else {
                0.18
            };
            previous_hz + alpha * (pitch - previous_hz)
        };
        let cents = 1200.0 * (hz / hop.targets_hz[slot]).log2();
        let direction = if cents.abs() <= hop.tolerance_cents {
            3
        } else if cents < 0.0 {
            1
        } else {
            2
        };
        // Match the precision of the published frame on the next hop.
        self.locked = Some((slot, hz as f32));
        Decision::Locked {
            index: slot,
            hz,
            cents,
            direction,
            acquired: acquire,
        }
    }
}

#[inline]
pub fn is_chime_freq(hz: f64) -> bool {
    (hz - 1046.5).abs() < 35.0 || (hz - 2093.0).abs() < 55.0
}

#[derive(Default, Clone, Copy)]
struct Peak {
    hz: f64,
    amp: f64,
    rise: f64,
}

#[derive(Default)]
struct Note {
    index: usize,
    hz: f64,
    score: f64,
    count: u8,
    amplitude: f64,
}

// Hann main-lobe maxima, interpolated on the log spectrum. Measure growth
// separately from level so that a newly plucked string can beat louder sustain.
impl Tracker {
    fn measure(
        &mut self,
        psd: &[f64],
        df: f64,
        targets: &[f64; 6],
        previous_hz: f64,
    ) -> Option<Note> {
        let mut peaks = [Peak::default(); 32];
        let mut n = 0;
        let mut total = 0.0;
        let mut strongest = 0.0_f64;
        for (k, &power) in psd[..BINS].iter().enumerate().skip(9) {
            if !is_chime_freq(k as f64 * df) {
                total += power;
                strongest = strongest.max(power);
            }
        }
        // Reject diffuse spectra; don't need silence before the first pluck.
        for k in 9..BINS {
            let p = psd[k];
            let amp = p.sqrt();
            let old = self.background[k] as f64;
            self.background[k] = (old + 0.02 * (amp - old)) as f32;
            if p < strongest * 0.0009
                || p <= psd[k - 1]
                || p < psd[k + 1]
                || is_chime_freq(k as f64 * df)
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
            let left = (psd[k - 1] / p).max(1e-12).ln();
            let right = (psd[k + 1] / p).max(1e-12).ln();
            let hz = (k as f64 + 0.5 * (left - right) / (left + right)) * df;
            peaks[slot] = Peak {
                hz,
                amp,
                rise: (amp - 1.2 * old).max(0.0),
            };
        }
        if strongest <= total * 0.045 {
            return None;
        }
        let peaks = &peaks[..n];
        let mut best = Note::default();
        for p in peaks {
            // The second or third partial may be much louder than the fundamental.
            for divisor in 1..=3 {
                let f = p.hz / divisor as f64;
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
                    continue;
                }
                let mut note = Note {
                    index,
                    ..Note::default()
                };
                let mut weight = 0.0;
                let mut odd_score = 0.0;
                for q in peaks {
                    let h = (q.hz / f).round();
                    if !(1.0..=6.0).contains(&h) || (q.hz / h - f).abs() > 0.012 * f {
                        continue;
                    }
                    // Division by h reduces peak-location error, but upper
                    // partials stretch on stiff strings. Prefer the second.
                    let w = q.amp * h.min(4.0 / h);
                    note.hz += w * q.hz / h;
                    weight += w;
                    note.amplitude = note.amplitude.max(q.amp);
                    let score = (q.amp + 8.0 * q.rise) / h.sqrt();
                    note.score += score;
                    if h as u8 % 2 == 1 {
                        odd_score += score;
                    }
                    note.count += 1;
                }
                note.hz /= weight;
                // When another open string is an octave above, only odd
                // partials distinguish the sustained low note from a new pluck.
                if (note.hz - previous_hz).abs() < 0.035 * previous_hz {
                    let octave = targets[index] * 2.0;
                    if targets.iter().any(|&t| (t - octave).abs() < 0.012 * octave) {
                        note.score += 0.6 * odd_score;
                    } else {
                        note.score *= 1.6;
                    }
                }
                // Tuning is a prior for choosing a string, never a term in its measured Hz.
                note.score /= 1.0 + (distance / 165.0).powi(2);
                if note.score > best.score {
                    best = note;
                }
            }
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
}
