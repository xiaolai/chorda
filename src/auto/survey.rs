// A settled attack owns one timestamp, even as its frequency is refined.
// The next survey can start without evicting the last readings on other strings.
#[derive(Clone, Copy)]
struct Pluck {
    tick: u64,
    hz: f64,
    // Keep the unconditioned peak when continuity preferred a harmonic.
    alternative: Option<f64>,
}

pub(super) struct Survey<const N: usize> {
    pub base: [f64; N],
    pub confirmed: Option<u8>,
    pub disputed: Option<u64>,
    tick: u64,
    votes: [Option<Pluck>; N],
    readings: [Option<Pluck>; N],
}

impl<const N: usize> Survey<N> {
    pub fn new() -> Self {
        Self {
            base: [0.; N],
            confirmed: None,
            disputed: None,
            tick: 0,
            votes: [None; N],
            readings: [None; N],
        }
    }

    pub fn tick(&mut self, manual: Option<usize>) {
        self.tick += 1;
        for entry in self.votes.iter_mut().chain(&mut self.readings) {
            if entry.is_some_and(|p| self.tick - p.tick >= 750) {
                *entry = None;
            }
        }
        if let (Some(i), Some(k)) = (manual, self.confirmed) {
            for entry in self.votes.iter_mut().chain(&mut self.readings) {
                if entry.is_some_and(|p| p.reading(&self.base, k).is_some_and(|(j, _)| j == i)) {
                    *entry = None;
                }
            }
        }
    }

    pub fn cents(&self, i: usize, k: u8) -> Option<f64> {
        let p = self.readings.get(i)?.as_ref()?;
        Some(1200. * (p.hz / (self.base[i] * 2.0_f64.powf(k as f64 / 12.))).log2())
    }

    pub fn observe(&mut self, hz: f64, primary: f64) {
        let sample = Pluck {
            tick: self.tick,
            hz,
            alternative: (hz != primary).then_some(primary),
        };
        let start = self
            .votes
            .iter()
            .position(|v| v.is_some_and(|p| (p.hz / hz).log2().abs() < 0.5 / 12.))
            .or_else(|| self.votes.iter().position(Option::is_none))
            .unwrap_or(0);
        self.votes[start..].rotate_left(1);
        self.votes[N - 1] = Some(sample);
        self.resolve(sample);
    }

    pub fn refine(&mut self, hz: f64, age: u8) {
        let tick = self.tick - u64::from(age);
        // A complete pass retires its votes, not the corresponding readings.
        let active = self.votes[N - 1].as_mut().filter(|p| p.tick == tick);
        let Some(sample) =
            active.or_else(|| self.readings.iter_mut().flatten().find(|p| p.tick == tick))
        else {
            return;
        };
        if (hz / sample.hz - 1.).abs() < 0.01 {
            sample.hz += (hz - sample.hz) / f64::from(age + 1);
            let revised = *sample;
            self.resolve(revised);
        }
    }

    fn resolve(&mut self, sample: Pluck) {
        let distinct = self
            .base
            .iter()
            .enumerate()
            .filter(|(i, t)| !self.base[..*i].contains(t))
            .count();
        let required = distinct.saturating_sub(1).max(3);
        let played = self.votes.iter().flatten().count();
        if let Some(k) = self.winner(played, required) {
            if self.confirmed != Some(k) || played >= distinct {
                self.readings.fill(None);
            }
            self.confirmed = Some(k);
            self.disputed = None;
            for &p in self.votes.iter().flatten() {
                if let Some((i, reading)) = p.reading(&self.base, k) {
                    self.readings[i] = Some(reading);
                }
            }
            if played >= distinct {
                self.votes.fill(None);
                // A foreign last attack can be the start of a move.
                if sample.reading(&self.base, k).is_none() {
                    self.votes[N - 1] = Some(sample);
                }
            }
        }
        if let Some(k) = self.confirmed {
            for cell in &mut self.readings {
                if cell.is_some_and(|p| p.tick == sample.tick) {
                    *cell = None;
                }
            }
            if let Some((i, reading)) = sample.reading(&self.base, k) {
                self.readings[i] = Some(reading);
                if self.disputed == Some(sample.tick) {
                    self.disputed = None;
                }
            } else {
                self.disputed.get_or_insert(sample.tick);
            }
        }
    }

    fn winner(&self, played: usize, required: usize) -> Option<u8> {
        if played < required {
            return None;
        }
        // Negative shifts compete but cannot be applied as a capo.
        let mut votes = [0_u16; 25];
        // Even an ambiguous spectrum contributes at most one string per shift.
        for (index, mask) in votes.iter_mut().enumerate() {
            let scale = 2.0_f64.powf((index as f64 - 12.) / 12.);
            for p in self.votes.iter().flatten() {
                if let Some((i, _)) = p.assign(&self.base, scale, 45.) {
                    *mask |= 1 << i;
                }
            }
        }
        let scores = votes.map(u16::count_ones);
        let best = *scores.iter().max().unwrap();
        let mut winners = scores.iter().enumerate().filter(|(_, n)| **n == best);
        let (index, _) = winners.next()?;
        (best >= required as u32 && index >= 12 && winners.next().is_none())
            .then(|| (index - 12) as u8)
    }
}

// Wider than the voting tolerance. Only one physical target may own a pluck.
// Exact unisons use the first index; equidistant distinct targets abstain.
impl Pluck {
    fn reading(self, base: &[f64], k: u8) -> Option<(usize, Self)> {
        self.assign(base, 2.0_f64.powf(k as f64 / 12.), 55.)
    }

    fn assign(self, base: &[f64], scale: f64, tolerance: f64) -> Option<(usize, Self)> {
        let limit = 2.0_f64.powf(tolerance / 1200.);
        [Some(self.hz), self.alternative]
            .into_iter()
            .flatten()
            .find_map(|hz| {
                let unshifted = hz / scale;
                let mut best = f64::INFINITY;
                let mut slot = None;
                for (i, &open) in base.iter().enumerate() {
                    let distance = (unshifted / open).max(open / unshifted);
                    if distance > limit || base[..i].contains(&open) {
                        continue;
                    }
                    if (distance - best).abs() < 1e-12 {
                        slot = None;
                    } else if distance < best {
                        best = distance;
                        slot = Some(i);
                    }
                }
                slot.map(|i| (i, Pluck { hz, ..self }))
            })
    }
}

#[test]
fn an_alias_can_contest_another_fret_but_cannot_supply_two_strings() {
    let mut survey = Survey::new();
    survey.base = crate::tuning::frequencies(crate::tuning::GUITAR, 440.);
    let [low, a, d, g, b, high] = survey.base;
    for hz in [a, d, g] {
        survey.tick(None);
        survey.observe(hz, hz);
    }
    survey.tick(None);
    survey.observe(high, low);
    assert_eq!(survey.confirmed, None);
    survey.tick(None);
    survey.observe(b, b);
    assert_eq!(survey.confirmed, Some(0));
    assert!(survey.cents(5, 0).is_some());
    assert!(survey.cents(0, 0).is_none());

    let mut shifted = Survey::new();
    shifted.base = survey.base;
    for hz in [a, d, g, b] {
        shifted.tick(None);
        shifted.observe(hz * 2., hz * 2.);
    }
    shifted.tick(None);
    shifted.observe(low, high * 2.);
    assert_eq!(shifted.confirmed, Some(12));
    assert!(shifted.cents(5, 12).is_some());
}
