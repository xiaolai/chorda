use crate::{pitch::fundamental, Decision, Hop, Tracker};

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
    base: [f64; N],
    confirmed: Option<u8>,
    pitch: Option<f64>,
    held: u8,
    attack: u8,
    recent: [(f64, u16); N],
}

impl<const N: usize> AutoTuner<N> {
    pub fn new(noise_floor_rms: f32) -> Self {
        assert!((1..=12).contains(&N));
        Self {
            tracker: Tracker::new(noise_floor_rms),
            base: [0.0; N],
            confirmed: None,
            pitch: None,
            held: 0,
            attack: 0,
            recent: [(0.0, 0); N],
        }
    }

    /// Applied offset, not a claim about the physical presence of a clamp.
    pub fn capo(&self) -> u8 {
        self.confirmed.unwrap_or(0)
    }

    /// Last unambiguous observation; None until enough strings have been heard.
    pub fn detected_capo(&self) -> Option<u8> {
        self.confirmed
    }

    /// Independent current estimate, even when not near any open string.
    pub fn pitch_hz(&self) -> Option<f64> {
        self.pitch
    }

    pub fn process(&mut self, mut hop: Hop<'_, N>, is_bleed: impl FnOnce(f64) -> bool) -> Decision {
        if self.base != hop.targets_hz {
            *self = Self::new(self.tracker.noise_floor_rms);
            self.base = hop.targets_hz;
        }
        for (_, ttl) in &mut self.recent {
            *ttl = ttl.saturating_sub(1);
        }
        let pitch = fundamental(hop.power, hop.bin_hz);
        let sustaining = self.pitch.is_some();
        let continuing = self
            .pitch
            .take()
            .zip(pitch)
            .is_some_and(|(old, hz)| (hz / old - 1.0).abs() < 0.01);
        let hz = match self.tracker.gate(&hop, pitch, sustaining) {
            Ok(hz) => hz,
            Err(rejected) => return rejected,
        };
        if is_bleed(hz) {
            self.tracker.release();
            return Decision::Muted;
        }
        self.pitch = Some(hz);
        self.held = if continuing {
            self.held.saturating_add(1)
        } else {
            1
        };
        if hop.manual.is_none() && self.held == 6 {
            self.observe(hz);
        }
        let scale = 2.0_f64.powf(self.capo() as f64 / 12.0);
        for t in &mut hop.targets_hz {
            *t *= scale;
        }
        // The six-string tracker separates a fresh pluck from ringing strings.
        // Its search starts at bin 9, so keep bass on the full-range estimator.
        if N == 6 && self.base.iter().all(|&t| t >= 9.0 * hop.bin_hz) {
            let previous = self.tracker.locked.map_or(0.0, |(_, hz)| hz as f64);
            let targets = std::array::from_fn(|i| hop.targets_hz[i]);
            if let Some(note) = self
                .tracker
                .measure(hop.power, hop.bin_hz, &targets, previous)
            {
                // Don't acquire a lower subharmonic just because it fits an
                // open target. An existing lock can survive a stronger overtone.
                if note.hz >= hz * (1.0 - 0.012) || (note.hz - previous).abs() < 0.012 * previous {
                    let slot = hop
                        .manual
                        .filter(|&i| targets.get(i) == Some(&targets[note.index]))
                        .unwrap_or(note.index);
                    return self.tracker.confirm(&hop, slot, note.hz);
                }
            }
        }
        // Ignore short attack resonances before the normal three-hop lock.
        self.attack = if sustaining {
            self.attack.saturating_sub(1)
        } else {
            4
        };
        if self.attack > 0 {
            self.tracker.release();
            return Decision::Identifying;
        }

        let mut nearest = 0;
        let mut distance = f64::INFINITY;
        for (i, target) in hop.targets_hz.iter().enumerate() {
            let cents = (hz / *target).log2().abs() * 1200.0;
            if cents < distance || (cents == distance && hop.manual == Some(i)) {
                nearest = i;
                distance = cents;
            }
        }
        if distance > 260.0 {
            self.tracker.release();
            return Decision::Identifying;
        }
        self.tracker.confirm(&hop, nearest, hz)
    }

    // One vote per distinct sustained pitch, not per frame or repeated pluck.
    fn observe(&mut self, hz: f64) {
        let start = self
            .recent
            .iter()
            .position(|&(old, ttl)| ttl > 0 && (hz / old).log2().abs() < 0.5 / 12.0)
            .unwrap_or(0);
        self.recent[start..].rotate_left(1);
        self.recent[N - 1] = (hz, 750); // 15 s at a 20 ms hop
        let distinct = self
            .base
            .iter()
            .enumerate()
            .filter(|(i, t)| !self.base[..*i].contains(t))
            .count();
        let required = distinct.saturating_sub(1).max(3);
        if self.recent.iter().filter(|x| x.1 > 0).count() < required {
            return;
        }
        // Absolute octaves matter. Include down-tunings as competing explanations,
        // but never apply a negative capo. Unisons cannot add votes.
        let mut votes = [0_u16; 25];
        for &(p, ttl) in &self.recent {
            if ttl == 0 {
                continue;
            }
            for (i, &open) in self.base.iter().enumerate() {
                if self.base[..i].contains(&open) {
                    continue;
                }
                let offset = (p / open).log2() * 12.0;
                let k = offset.round();
                if k.abs() <= 12.0 && (offset - k).abs() <= 0.45 {
                    votes[(k + 12.0) as usize] |= 1 << i;
                }
            }
        }
        let scores = votes.map(u16::count_ones);
        let best = *scores.iter().max().unwrap();
        if best < required as u32 {
            return;
        }
        let mut winners = scores.iter().enumerate().filter(|(_, n)| **n == best);
        let (index, _) = winners.next().unwrap();
        if index >= 12 && winners.next().is_none() {
            let k = (index - 12) as u8;
            if k != self.capo() {
                self.tracker.release();
            }
            // A partial match during a move must not discard the votes
            // needed to recognize the complete new set.
            self.confirmed = Some(k);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pluck<const N: usize>(
        tuner: &mut AutoTuner<N>,
        base: [u8; N],
        midi: u8,
        manual: Option<usize>,
        bleed: bool,
    ) -> Decision {
        let mut power = [0.0; 513];
        power[80] = 1.0;
        power[160] = 0.5;
        let hz = tuning::frequencies([midi], 440.0)[0];
        let mut result = Decision::Silent;
        for _ in 0..12 {
            result = tuner.process(
                Hop {
                    power: &power,
                    bin_hz: hz / 80.0,
                    rms: 0.1,
                    targets_hz: tuning::frequencies(base, 440.0),
                    manual,
                    tolerance_cents: 5.0,
                    noise_gate_rms: 0.004,
                },
                |_| bleed,
            );
        }
        result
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
    fn a_higher_pluck_is_not_acquired_as_a_lower_open_string() {
        let mut tuner = AutoTuner::new(0.0012);
        let result = pluck(&mut tuner, tuning::GUITAR, 52, None, false);
        assert!(matches!(result, Decision::Locked { index: 2, .. }));
        assert!((tuner.pitch_hz().unwrap() - 164.81).abs() < 0.01);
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
}
