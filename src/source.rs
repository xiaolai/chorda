//! Source ownership when a new pluck starts over ringing strings.
use super::{harmonics::SpectralPeak as Peak, Note, PluckId};

const MAX_STRINGS: usize = 12;

#[derive(Default)]
struct Attack {
    id: PluckId,
    previous: usize,
    frames: u8,
    votes: [f64; MAX_STRINGS],
    masks: [u8; MAX_STRINGS],
    level: f64,
}

// Only partials that rose at the attack can identify this stroke.
// The reference follows their pitch, not whichever bin is loudest next.
struct Voice {
    id: PluckId,
    index: usize,
    mask: u8,
    hz: f64,
    frames: u8,
    masked: bool,
}

#[derive(Default)]
pub(super) struct Sources {
    envelope: [[f32; 4]; MAX_STRINGS],
    voice: Option<Voice>,
    residual: u16,
    level: f64,
    age: u8,
    attack: Option<Attack>,
}

impl Sources {
    // An off-target attack breaks pitch continuity. Only the ringing
    // mask and its level references survive until attribution.
    pub(super) fn interrupt(&mut self) {
        if self.residual == 0 {
            *self = Self::default();
        } else {
            self.voice = None;
            self.attack = None;
            self.age = 0;
        }
    }

    pub(super) fn is_tail(&self, index: usize) -> bool {
        self.residual & (1 << index) != 0
    }

    pub(super) fn rejects(&self, hz: f64, targets: &[f64], scale: f64) -> bool {
        targets
            .iter()
            .enumerate()
            .any(|(i, t)| self.is_tail(i) && (hz / (t * scale) - 1.).abs() < 0.032)
    }

    pub(super) fn owner(&self) -> Option<usize> {
        self.voice.as_ref().map(|v| v.index)
    }

    pub(super) fn onset(&self, slot: usize) -> Option<PluckId> {
        self.voice
            .as_ref()
            .filter(|v| v.index == slot && v.frames == 1)
            .map(|v| v.id)
    }

    #[cfg(test)]
    pub(super) fn seed_onset_for_test(&mut self, id: PluckId, index: usize, hz: f64) {
        self.voice = Some(Voice {
            id,
            index,
            mask: 0b0011,
            hz,
            frames: 1,
            masked: true,
        });
    }

    pub(super) fn voting(&self) -> bool {
        self.attack
            .as_ref()
            .is_some_and(|a| a.level > self.level * 1.6 || self.voice.is_some())
    }

    pub(super) fn masked_age(&self) -> Option<u8> {
        self.voice.as_ref().filter(|v| v.masked).map(|v| v.frames)
    }

    // A new family of peaks can emerge well below the old string's RMS.
    // Measure positive growth at each partial against its own envelope;
    // no fundamental is required (it can coincide with the old string).
    pub(super) fn follow(
        &mut self,
        peaks: &[Peak],
        targets: &[f64],
        gate: f64,
        (now, locked): (PluckId, Option<(usize, f32)>),
        best: &Note,
    ) -> Option<Note> {
        let n_strings = targets.len().min(MAX_STRINGS);
        let targets = &targets[..n_strings];
        let level = peaks.iter().map(|p| p.amp * p.amp).sum::<f64>().sqrt();
        // Apply the same amplitude contrast used for peak retention to
        // the *growth* of each component, not the loudest shared peak.
        let contrast = gate.max(0.03 * level);
        let mut families = [[Peak::default(); 4]; MAX_STRINGS];
        let mut onset = [(0., 0u8); MAX_STRINGS];
        let prior = self.envelope;
        for (i, &target) in targets.iter().enumerate() {
            let family = &mut families[i];
            for p in peaks {
                let h = (p.hz / target).round();
                if (1.0..=4.0).contains(&h) && (p.hz / (target * h) - 1.).abs() < 0.032 {
                    let q = &mut family[h as usize - 1];
                    if p.amp > q.amp {
                        q.hz = p.hz / h;
                        q.amp = p.amp;
                    }
                }
            }
            for (p, history) in family.iter_mut().zip(&mut self.envelope[i]) {
                let old = f64::from(*history);
                p.rise = p.amp - 1.6 * old;
                if self.attack.is_none() {
                    *history = (old + 0.2 * (p.amp - old)) as f32;
                }
            }
            for seed in family.iter().filter(|p| p.rise > contrast) {
                let mut score = 0.;
                let mut mask = 0u8;
                for (j, q) in family.iter().enumerate() {
                    if q.rise > contrast && (q.hz / seed.hz - 1.).abs() < 0.012 {
                        score += q.rise / ((j + 1) as f64).sqrt();
                        mask |= 1 << j;
                    }
                }
                if mask.count_ones() >= 2 && score > onset[i].0 {
                    onset[i] = (score, mask);
                }
            }
        }
        // Only the winning onset can re-arm a ringing string. Growth at
        // shared partials of a third string is not another stroke.
        // A strong fundamental-only re-attack with no other string sounding
        // also clears residual suppression so solo recovery is never blanked.
        let strongest = onset[..n_strings].iter().map(|x| x.0).fold(0., f64::max);
        for (i, family) in families[..n_strings].iter().enumerate() {
            let solo_reattack = self.attack.is_none()
                && self.is_tail(i)
                && family[0].amp > gate
                && family[0].rise > contrast
                && families[..n_strings].iter().enumerate().all(|(j, other)| {
                    j == i
                        || other.iter().enumerate().all(|(k, p)| {
                            if p.amp < gate {
                                return true;
                            }
                            let partial_hz = p.hz * (k + 1) as f64;
                            let ratio = partial_hz / family[0].hz;
                            k >= 1 && ratio >= 0.968 && (ratio / ratio.round() - 1.).abs() < 0.032
                        })
                });
            if (strongest > 0. && onset[i].0 == strongest)
                || family.iter().all(|p| p.amp < gate)
                || solo_reattack
            {
                self.residual &= !(1 << i);
            }
        }
        // Do not commit the first transient: an alias often crosses the
        // input floor before the root. Compare all families over one Hann
        // window, relative to the energy of the incumbent.
        if let Some((old, _)) = locked {
            self.age = self.age.saturating_add(1);
            if self.age >= 8
                && self.attack.is_none()
                && families[old].iter().any(|p| p.amp > gate)
                && strongest > level * 0.045
            {
                self.envelope = prior;
                self.attack = Some(Attack {
                    id: now,
                    previous: old,
                    level,
                    ..Attack::default()
                });
            }
        } else {
            self.age = 0;
        }
        if let Some(a) = &mut self.attack {
            a.frames += 1;
            for (i, (growth, mask)) in onset[..n_strings].iter().enumerate() {
                a.votes[i] += growth;
                a.masks[i] |= mask;
            }
            if a.frames == 4 {
                // B2: Incumbent-only harmonic-family inhibition. Redirect a winning
                // 2x..=4x candidate back to `a.previous` (NEVER arbitrary other strings)
                // when `low_h1` is rising or dominant with `cand` riding `h=3`, preventing
                // 3*E2≈B3 / 3*A2≈E4 self-theft without hijacking genuine transfers from
                // decaying E2 to newly plucked A2/D3/G3/B3/E4.
                let harmonic_alias_root = |cand: usize| -> Option<usize> {
                    let low = a.previous;
                    if low == cand || low >= n_strings {
                        return None;
                    }
                    let ratio = targets[cand] / targets[low];
                    let mult = ratio.round();
                    if !(2.0..=4.0).contains(&mult) || (ratio / mult - 1.).abs() >= 0.032 {
                        return None;
                    }
                    let low_h1 = families[low][0];
                    let cand_h1 = families[cand][0];
                    if low_h1.amp <= gate {
                        return None;
                    }
                    let cand_has_h3 =
                        a.masks[cand] & 0b0100 != 0 && families[cand][2].amp > gate;
                    let low_h1_rising = low_h1.rise > contrast || a.masks[low] & 1 != 0;
                    let lower_mask = (1u8 << (mult as u8 - 1)) - 1;
                    let low_overtone_theft = low_h1.amp >= cand_h1.amp
                        && ((a.votes[low] >= a.votes[cand] * 0.5
                            && a.masks[low] & lower_mask != 0)
                            || (cand_has_h3 && a.level < self.level * 0.85 && a.votes[low] > 0.0));
                    let direct_alias =
                        low_h1_rising && (!cand_has_h3 || low_h1.amp >= cand_h1.amp);
                    (direct_alias || low_overtone_theft).then_some(low)
                };
                let (top_i, top_score) = a.votes[..n_strings]
                    .iter()
                    .enumerate()
                    .max_by(|x, y| x.1.total_cmp(y.1))
                    .unwrap();
                let (i, score) = match harmonic_alias_root(top_i) {
                    Some(root) => (root, &a.votes[root]),
                    None => (top_i, top_score),
                };
                let remains = families[a.previous]
                    .iter()
                    .any(|q| q.amp > gate && q.rise < 0.);
                let current = families[i]
                    .iter()
                    .enumerate()
                    .filter(|(h, q)| a.masks[i] & (1 << h) != 0 && q.amp > gate)
                    .count();
                // Even components alone also fit a higher octave. Require
                // odd support before displacing a ringing fundamental.
                // A re-pick renews the settlement, not ownership of
                // frequencies that were shared before the first attack.
                // A changing balance between partials during decay is not
                // another clean pluck. Require a level rebound unless a
                // masked source has its own independently rising partials.
                let distinct = if i == a.previous {
                    a.level.max(level) > self.level * 1.6
                        || self
                            .voice
                            .as_ref()
                            .is_some_and(|v| v.masked && v.index == i)
                } else {
                    remains
                };
                if distinct && current >= 2 && a.masks[i] & 0b0101 != 0 && *score > a.level * 0.14 {
                    self.voice = Some(Voice {
                        id: a.id,
                        index: i,
                        mask: self
                            .voice
                            .as_ref()
                            .filter(|v| v.index == i)
                            .map_or(a.masks[i], |v| v.mask),
                        hz: 0.,
                        frames: 0,
                        masked: best.index == a.previous || a.masks[i] & 1 == 0,
                    });
                    self.residual |= 1 << a.previous;
                    self.residual &= !(1 << i);
                }
                self.age = 0;
                self.attack = None;
            }
        }
        if self.attack.is_none() {
            self.level = level.max(self.level + 0.2 * (level - self.level));
        }
        let voice = self.voice.as_ref()?;
        let index = voice.index;
        if best.index != index && !self.is_tail(best.index) {
            // When a voice fades, a partial of an older string can win
            // the spectral ranking without any new excitation of its own.
            if voice.frames >= 20
                && self.attack.is_none()
                && onset[best.index].0 == 0.
                && targets.iter().enumerate().any(|(slot, t)| {
                    let ratio = best.hz / t;
                    self.is_tail(slot) && ratio >= 1.9 && (ratio / ratio.round() - 1.).abs() < 0.032
                })
            {
                self.residual |= 1 << best.index;
                self.voice = None;
                return None;
            }
            // Keep active residual masks across an unconfirmed non-tail
            // transient (silence/release and confirmed re-attacks clear them).
            self.voice = None;
            return None;
        }
        let residual = self.residual;
        let voice = self.voice.as_mut()?;
        // Use the accepted trajectory, not the last individual peak, as
        // the reference for a settled source. A short chain of overlapping
        // bins must not drag a fading note onto a ringing neighbour.
        let reference = locked
            .filter(|&(i, _)| i == index && voice.frames >= 20)
            .map_or(voice.hz, |(_, hz)| f64::from(hz));
        let mut note = Note {
            index,
            harmonic_fit: 1.0,
            from_source: true,
            ..Note::default()
        };
        for (j, p) in families[index].iter().enumerate() {
            if voice.mask & (1 << j) == 0 || p.amp <= gate * 0.25 {
                continue;
            }
            if voice.frames >= 3 && (p.hz / reference - 1.).abs() > 0.012 {
                continue;
            }
            // B1a (narrowed S1): Exclude harmonics (h >= 2 ONLY — NEVER h = 1, e.g. E4 = 4*E2!)
            // colliding within ±3.2% of a ringing residual string's fundamental.
            // Keeps p.amp weighting so h.min(4/h) does not perturb Kyster E2->E4 -30.
            let h = (j + 1) as f64;
            if j >= 1 {
                let partial_hz = p.hz * h;
                if targets.iter().enumerate().any(|(slot, &t)| {
                    slot != index
                        && residual & (1 << slot) != 0
                        && (partial_hz / t - 1.).abs() < 0.032
                }) {
                    continue;
                }
            }
            note.hz += p.amp * p.hz;
            note.score += p.amp;
            note.count += 1;
            note.amplitude = note.amplitude.max(p.amp);
        }
        if note.count == 0 {
            // B3 (S3): Never self-blacklist a still-sounding string when ANY audible
            // partial (not just h=1, which may dip briefly during a pick scrape)
            // is unexplained as an integer harmonic of another residual tail.
            let unexplained_partial = families[index].iter().enumerate().any(|(j, q)| {
                let h = (j + 1) as f64;
                let pq = q.hz * h;
                q.amp > gate
                    && !targets.iter().enumerate().any(|(slot, &t)| {
                        let ratio = pq / t;
                        slot != index
                            && residual & (1 << slot) != 0
                            && ratio >= 0.968
                            && (ratio / ratio.round() - 1.).abs() < 0.032
                    })
            });
            if self.residual != 0 && voice.frames >= 20 && !unexplained_partial {
                self.residual |= 1 << index;
            }
            self.voice = None;
            return None;
        }
        note.hz /= note.score;
        // A still-ringing open string can be a partial of this note.
        // Never reintroduce its peak via the full-spectrum estimate.
        let residual_collides = targets.iter().enumerate().any(|(slot, &hz)| {
            let h = (hz / note.hz).round();
            slot != index
                && residual & (1 << slot) != 0
                && h >= 2.
                && (hz / (h * note.hz) - 1.).abs() < 0.032
        });
        if best.index == index
            && voice.mask & 1 != 0
            && !residual_collides
            && (best.hz / note.hz - 1.).abs() < 0.006
        {
            note.hz = best.hz;
        }
        voice.hz = note.hz;
        voice.frames = voice.frames.saturating_add(1);
        if !voice.masked && best.index == index {
            return (residual != 0 && residual_collides).then_some(note);
        }
        if !voice.masked && voice.frames > 20 {
            self.voice = None;
            return None;
        }
        voice.masked = true;
        Some(note)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TARGETS: [f64; 6] = [82.4069, 110.0, 146.8324, 195.9977, 246.9417, 329.6276];

    fn peak(hz: f64, amp: f64) -> Peak {
        Peak { hz, amp, rise: 0.0 }
    }

    #[test]
    fn b1a_excludes_residual_partial_only_for_h_ge_2() {
        // -12¢ puts B3/3 ≈ +10¢ inside ±1.2% of reference so B1a exclusion (not the
        // reference gate) is what prevents B3 residual from pulling E2 sharp (kills M11).
        let e2_flat = TARGETS[0] * 2.0_f64.powf(-12.0 / 1200.0);
        let mut s = Sources {
            residual: 1 << 4, // ringing B3 colliding with E2's h=3
            voice: Some(Voice {
                id: PluckId(1),
                index: 0,
                mask: 0b1111,
                hz: e2_flat,
                frames: 5,
                masked: true,
            }),
            ..Default::default()
        };
        let best = Note {
            index: 0,
            hz: e2_flat,
            score: 1.0,
            harmonic_fit: 1.0,
            from_source: false,
            count: 4,
            amplitude: 0.2,
        };
        let peaks = [
            peak(e2_flat, 0.12),
            peak(e2_flat * 2.0, 0.10),
            peak(TARGETS[4], 0.30),
            peak(e2_flat * 4.0 * 2.0_f64.powf(15.0 / 1200.0), 0.08),
        ];
        let out = s
            .follow(&peaks, &TARGETS, 0.004, (PluckId(6), Some((0, e2_flat as f32))), &best)
            .expect("E2 must remain tracked");
        let err_cents = (out.hz / e2_flat).log2() * 1200.0;
        assert!(err_cents < 5.0, "B3 residual pulled E2 sharp: {err_cents:.2}¢");

        // A unison-tuned residual string must NEVER exclude h=1 (kills M10).
        let mut unison_targets = TARGETS;
        unison_targets[1] = TARGETS[0];
        let mut s_uni = Sources {
            residual: 1 << 0,
            voice: Some(Voice {
                id: PluckId(1),
                index: 1,
                mask: 0b0001,
                hz: TARGETS[0],
                frames: 5,
                masked: true,
            }),
            ..Default::default()
        };
        let uni_best = Note {
            index: 1,
            hz: TARGETS[0],
            score: 1.0,
            harmonic_fit: 1.0,
            from_source: false,
            count: 1,
            amplitude: 0.15,
        };
        assert!(s_uni
            .follow(
                &[peak(TARGETS[0], 0.15)],
                &unison_targets,
                0.004,
                (PluckId(6), Some((1, TARGETS[0] as f32))),
                &uni_best,
            )
            .is_some());

        // E4 h=1 (= 4*E2) must NEVER be excluded when E2 is residual.
        let mut s2 = Sources {
            residual: 1 << 0,
            voice: Some(Voice {
                id: PluckId(1),
                index: 5,
                mask: 0b0011,
                hz: TARGETS[5],
                frames: 5,
                masked: true,
            }),
            ..Default::default()
        };
        let e4_best = Note {
            index: 5,
            hz: TARGETS[5],
            score: 1.0,
            harmonic_fit: 1.0,
            from_source: false,
            count: 2,
            amplitude: 0.15,
        };
        let e4_peaks = [peak(TARGETS[5], 0.15), peak(TARGETS[5] * 2.0, 0.08)];
        let e4_note = s2
            .follow(
                &e4_peaks,
                &TARGETS,
                0.004,
                (PluckId(6), Some((5, TARGETS[5] as f32))),
                &e4_best,
            )
            .expect("E4 h=1 must survive residual E2");
        assert_eq!(e4_note.count, 2);
        assert!((e4_note.hz - TARGETS[5]).abs() < 1e-6);
    }

    #[test]
    fn b2_incumbent_only_alias_blocks_b3_theft_and_allows_new_b3() {
        // Case 1: re-picked E2 (9631 51.620s shape) where 3*E2≈B3 wins attack votes.
        let mut s = Sources::default();
        let e2 = TARGETS[0];
        let b3 = TARGETS[4];
        let best_e2 = Note {
            index: 0,
            hz: e2,
            score: 1.0,
            harmonic_fit: 1.0,
            from_source: false,
            count: 3,
            amplitude: 0.14,
        };
        for t in 1..=10 {
            let decay = [
                peak(e2, 0.11),
                peak(e2 * 2.0, 0.05),
                peak(e2 * 3.0, 0.03),
                peak(e2 * 6.0, 0.005),
            ];
            s.follow(
                &decay,
                &TARGETS,
                0.004,
                (PluckId(t), Some((0, e2 as f32))),
                &best_e2,
            );
        }
        for t in 11..=16 {
            let repick = [
                peak(e2, 0.13),
                peak(e2 * 2.0, 0.11),
                peak(e2 * 3.0, 0.12),
                peak(e2 * 6.0, 0.08),
            ];
            s.follow(
                &repick,
                &TARGETS,
                0.004,
                (PluckId(t), Some((0, e2 as f32))),
                &best_e2,
            );
        }
        assert!(!s.is_tail(0), "re-picked E2 must never be blacklisted by B3 alias");
        assert_ne!(s.owner(), Some(4), "B3 alias must never steal E2");

        // Case 2: genuine new B3 over decaying E2 (harley 0->4 -6dB shape).
        let mut s2 = Sources::default();
        let best_e2_d = Note {
            index: 0,
            hz: e2,
            score: 1.0,
            harmonic_fit: 1.0,
            from_source: false,
            count: 3,
            amplitude: 0.09,
        };
        let best_b3 = Note {
            index: 4,
            hz: b3,
            score: 1.0,
            harmonic_fit: 1.0,
            from_source: false,
            count: 2,
            amplitude: 0.07,
        };
        for t in 1..=10 {
            let ringing = [peak(e2, 0.08), peak(e2 * 2.0, 0.04), peak(e2 * 3.0, 0.015)];
            s2.follow(
                &ringing,
                &TARGETS,
                0.004,
                (PluckId(t), Some((0, e2 as f32))),
                &best_e2_d,
            );
        }
        for t in 11..=16 {
            let mix = [
                peak(e2, 0.06),
                peak(e2 * 2.0, 0.07),
                peak(b3, 0.055),
                peak(b3 * 4.0, 0.08),
            ];
            s2.follow(
                &mix,
                &TARGETS,
                0.004,
                (PluckId(t), Some((0, e2 as f32))),
                &best_b3,
            );
        }
        assert_eq!(s2.owner(), Some(4), "genuine new B3 must not be redirected to E2");
        assert!(!s2.is_tail(4), "new B3 must not be marked residual");
    }

    #[test]
    fn b3_pick_scrape_on_a2_with_unrelated_residual_does_not_self_blacklist() {
        let mut s = Sources {
            residual: 1 << 2, // unrelated D3 residual
            voice: Some(Voice {
                id: PluckId(1),
                index: 1, // A2
                mask: 0b0111,
                hz: TARGETS[1],
                frames: 25,
                masked: false,
            }),
            ..Default::default()
        };
        let best_a2 = Note {
            index: 1,
            hz: TARGETS[1],
            score: 1.0,
            harmonic_fit: 1.0,
            from_source: false,
            count: 3,
            amplitude: 0.08,
        };
        // Keep unrelated D3 residual ringing while a pick scrape shifts A2 down ~2.0%
        // (inside ±3.2% family, outside ±1.2% ref) so note.count == 0 even though A2's
        // own partials remain audible and unexplained by D3.
        let scraped = [
            peak(TARGETS[1] * 0.98, 0.063),
            peak(TARGETS[1] * 2.0 * 0.98, 0.055),
            peak(TARGETS[2], 0.02),
        ];
        let _ = s.follow(
            &scraped,
            &TARGETS,
            0.004,
            (PluckId(30), Some((1, TARGETS[1] as f32))),
            &best_a2,
        );
        assert!(
            !s.is_tail(1),
            "A2 must not self-blacklist during a pick scrape"
        );

        // Complement: when ALL audible partials are integer harmonics of residual E2,
        // B3 MUST still be blacklisted after >= 20 frames (kills M14).
        let mut s_tail = Sources {
            residual: 1 << 0, // residual E2
            voice: Some(Voice {
                id: PluckId(1),
                index: 4, // B3 ≈ 3*E2
                mask: 0b0011,
                hz: TARGETS[4],
                frames: 25,
                masked: false,
            }),
            ..Default::default()
        };
        let best_b3 = Note {
            index: 4,
            hz: TARGETS[4],
            score: 1.0,
            harmonic_fit: 1.0,
            from_source: false,
            count: 2,
            amplitude: 0.06,
        };
        // Only peaks explained by E2 harmonics (3*E2, 6*E2) shifted >1.2% from reference.
        let tail_only = [peak(TARGETS[0] * 3.0 * 1.02, 0.05), peak(TARGETS[0], 0.08)];
        let _ = s_tail.follow(
            &tail_only,
            &TARGETS,
            0.004,
            (PluckId(30), Some((4, TARGETS[4] as f32))),
            &best_b3,
        );
        assert!(
            s_tail.is_tail(4),
            "harmonic-only tail of residual E2 must still blacklist B3"
        );
    }

    #[test]
    fn unmasked_handoff_returns_residual_filtered_estimate_when_best_collides() {
        let e2_m7 = TARGETS[0] * 2.0_f64.powf(-7.0 / 1200.0);
        let b3_p10 = TARGETS[4] * 2.0_f64.powf(10.0 / 1200.0);
        let mut s = Sources {
            residual: 1 << 4, // ringing B3 colliding with E2's h=3
            voice: Some(Voice {
                id: PluckId(1),
                index: 0,
                mask: 0b1111,
                hz: e2_m7,
                frames: 5,
                masked: false,
            }),
            ..Default::default()
        };
        let contaminated_best = Note {
            index: 0,
            hz: TARGETS[0] * 2.0_f64.powf(-1.85 / 1200.0),
            score: 1.0,
            harmonic_fit: 1.0,
            from_source: false,
            count: 3,
            amplitude: 0.16,
        };
        let peaks = [
            peak(e2_m7, 0.16),
            peak(e2_m7 * 2.0, 0.09),
            peak(b3_p10, 0.12),
            peak(e2_m7 * 4.0, 0.04),
        ];
        let filtered = s
            .follow(
                &peaks,
                &TARGETS,
                0.004,
                (PluckId(10), Some((0, e2_m7 as f32))),
                &contaminated_best,
            )
            .expect("unmasked E2 colliding with residual B3 must return filtered estimate");
        let cents = 1200.0 * (filtered.hz / TARGETS[0]).log2();
        assert!(
            (cents - (-7.0)).abs() < 2.0,
            "expected filtered E2 within 2c of -7c, got {cents:.2}c"
        );
    }
}
