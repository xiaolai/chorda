// A settled attack owns one timestamp, even as its frequency is refined.
// The next survey can start without evicting the last readings on other strings.
#[derive(Clone, Copy)]
struct Pluck {
    tick: u64,
    hz: f64,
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
                if entry.is_some_and(|p| owner(&self.base, k, p.hz) == Some(i)) {
                    *entry = None;
                }
            }
        }
    }

    pub fn cents(&self, i: usize, k: u8) -> Option<f64> {
        let p = self.readings.get(i)?.as_ref()?;
        Some(1200. * (p.hz / (self.base[i] * 2.0_f64.powf(k as f64 / 12.))).log2())
    }

    pub fn observe(&mut self, hz: f64) {
        let sample = Pluck {
            tick: self.tick,
            hz,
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
        if let Some(k) = (played >= required)
            .then(|| self.winner(required))
            .flatten()
        {
            if self.confirmed != Some(k) || played >= distinct {
                self.readings.fill(None);
            }
            self.confirmed = Some(k);
            self.disputed = None;
            for &p in self.votes.iter().flatten() {
                if let Some(i) = owner(&self.base, k, p.hz) {
                    self.readings[i] = Some(p);
                }
            }
            if played >= distinct {
                self.votes.fill(None);
                // A foreign last attack can be the start of a move.
                if owner(&self.base, k, sample.hz).is_none() {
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
            if let Some(i) = owner(&self.base, k, sample.hz) {
                self.readings[i] = Some(sample);
                if self.disputed == Some(sample.tick) {
                    self.disputed = None;
                }
            } else {
                self.disputed.get_or_insert(sample.tick);
            }
        }
    }

    fn winner(&self, required: usize) -> Option<u8> {
        // Negative shifts compete but cannot be applied as a capo.
        let mut votes = [0_u16; 25];
        for p in self.votes.iter().flatten() {
            for (i, &open) in self.base.iter().enumerate() {
                if self.base[..i].contains(&open) {
                    continue;
                }
                let offset = (p.hz / open).log2() * 12.0;
                let k = offset.round();
                if k.abs() <= 12.0 && (offset - k).abs() <= 0.45 {
                    votes[(k + 12.0) as usize] |= 1 << i;
                }
            }
        }
        let scores = votes.map(u16::count_ones);
        let best = *scores.iter().max().unwrap();
        let mut winners = scores.iter().enumerate().filter(|(_, n)| **n == best);
        let (index, _) = winners.next()?;
        (best >= required as u32 && index >= 12 && winners.next().is_none())
            .then_some(index.saturating_sub(12) as u8)
    }
}

// Wider than the voting tolerance. Only one physical target may own a pluck.
// Exact unisons use the first index; equidistant distinct targets abstain.
fn owner(base: &[f64], k: u8, hz: f64) -> Option<usize> {
    let unshifted = hz / 2.0_f64.powf(k as f64 / 12.);
    let mut best = f64::INFINITY;
    let mut slot = None;
    for (i, &open) in base.iter().enumerate() {
        let cents = (unshifted / open).log2().abs() * 1200.;
        if cents > 55. || base[..i].contains(&open) {
            continue;
        }
        if (cents - best).abs() < 1e-9 {
            slot = None;
        } else if cents < best {
            best = cents;
            slot = Some(i);
        }
    }
    slot
}
