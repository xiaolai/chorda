use crate::PluckId;

// Fixed capacity for N <= 12 (max N active readings + N move votes).
const MAX_RECORDS: usize = 24;

/// Snapshot of capo hypothesis evidence for host diagnostics and UI.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CapoStatus {
    pub confirmed: Option<u8>,
    pub disputed: bool,
    pub runner_up: u8,
    pub matched_count: u8,
    pub unmatched_count: u8,
    pub observation_count: u8,
    pub margin: i32,
    pub matched_mask: u16,
    pub distinguishing_mask: u16,
}

// Identity comes from the attack (`PluckId`). Only expiry and refinement windows
// use the tick at which the reading settled. Every finalized `PluckId` resides in
// at most one `records[idx]` slot; `votes` and `readings` hold index pointers only.
#[derive(Clone, Copy, Debug)]
struct SettledRecord {
    id: PluckId,
    tick: u64,
    hz: f64,
    // Keep the unconditioned peak when continuity preferred a harmonic.
    alternative: Option<f64>,
    // Once retuned after a real pitch turn, never reopen initial refinement/dispute.
    retuned: bool,
}

pub(super) struct Survey<const N: usize> {
    pub base: [f64; N],
    pub confirmed: Option<u8>,
    pub disputed: Option<PluckId>,
    tick: u64,
    records: [Option<SettledRecord>; MAX_RECORDS],
    votes: [Option<u8>; N],
    readings: [Option<u8>; N],
}

impl<const N: usize> Survey<N> {
    pub fn new() -> Self {
        Self {
            base: [0.; N],
            confirmed: None,
            disputed: None,
            tick: 0,
            records: [None; MAX_RECORDS],
            votes: [None; N],
            readings: [None; N],
        }
    }

    pub fn tick(&mut self, manual_string: Option<usize>) {
        self.tick += 1;
        for entry in self.votes.iter_mut().chain(&mut self.readings) {
            if entry.is_some_and(|idx| {
                self.records[idx as usize].is_some_and(|p| self.tick - p.tick >= 750)
            }) {
                *entry = None;
            }
        }
        if let Some(i) = manual_string {
            // Clear the direct slot pointer even if a retune drifted past the ±55¢
            // assignment limit (and remove any matching vote referencing that record).
            if i < N {
                if let Some(idx) = self.readings[i].take() {
                    for v in &mut self.votes {
                        if *v == Some(idx) {
                            *v = None;
                        }
                    }
                }
            }
            if let Some(k) = self.confirmed {
                for entry in self.votes.iter_mut().chain(&mut self.readings) {
                    if entry.is_some_and(|idx| {
                        self.records[idx as usize]
                            .and_then(|p| p.reading(&self.base, k))
                            .is_some_and(|(j, _)| j == i)
                    }) {
                        *entry = None;
                    }
                }
            }
        }
        self.gc_unreferenced();
    }

    pub fn cents(&self, i: usize, k: u8) -> Option<f64> {
        let idx = (*self.readings.get(i)?)? as usize;
        let rec = self.records[idx]?;
        let hz = rec.reading(&self.base, k).map_or(rec.hz, |(_, h)| h);
        Some(1200. * (hz / (self.base[i] * 2.0_f64.powf(k as f64 / 12.))).log2())
    }

    pub fn find_idx(&self, id: PluckId) -> Option<u8> {
        self.records
            .iter()
            .position(|r| r.is_some_and(|rec| rec.id == id))
            .map(|i| i as u8)
    }

    fn gc_unreferenced(&mut self) {
        let mut used = 0_u32;
        for &idx in self.votes.iter().chain(&self.readings).flatten() {
            used |= 1_u32 << idx;
        }
        for (i, slot) in self.records.iter_mut().enumerate() {
            if used & (1_u32 << i) == 0 {
                *slot = None;
            }
        }
    }

    fn alloc_record(&mut self, rec: SettledRecord) -> u8 {
        if let Some(existing) = self.find_idx(rec.id) {
            return existing;
        }
        let free = self
            .records
            .iter()
            .position(Option::is_none)
            .expect("MAX_RECORDS covers N votes + N readings");
        self.records[free] = Some(rec);
        free as u8
    }

    /// Commit a finalized pluck ONCE into the single-record store.
    /// Returns `Some(tick)` on first commit, `None` if `id` was already committed.
    pub fn commit_settled(&mut self, id: PluckId, hz: f64, primary: f64) -> Option<u64> {
        if self.find_idx(id).is_some() {
            return None;
        }
        let start = self
            .votes
            .iter()
            .position(|v| {
                v.and_then(|idx| self.records[idx as usize])
                    .is_some_and(|p| (p.hz / hz).log2().abs() < 0.5 / 12.)
            })
            .or_else(|| self.votes.iter().position(Option::is_none))
            .unwrap_or(0);
        self.votes[start..].rotate_left(1);
        self.votes[N - 1] = None;
        self.gc_unreferenced();
        let idx = self.alloc_record(SettledRecord {
            id,
            tick: self.tick,
            hz,
            alternative: (hz != primary).then_some(primary),
            retuned: false,
        });
        self.votes[N - 1] = Some(idx);
        self.resolve(idx);
        Some(self.tick)
    }

    /// Update an already-settled record during its initial `age <= 10` window.
    pub fn refine_by_id(&mut self, id: PluckId, hz: f64) -> bool {
        let Some(idx) = self.find_idx(id) else {
            return false;
        };
        let live = self.votes[N - 1] == Some(idx) || self.readings.contains(&Some(idx));
        if !live {
            return false;
        }
        let Some(rec) = self.records[idx as usize].as_mut() else {
            return false;
        };
        let age = self.tick - rec.tick;
        if age <= 10 && !rec.retuned && (hz / rec.hz - 1.).abs() < 0.01 {
            rec.hz += (hz - rec.hz) / (age + 1) as f64;
            self.resolve(idx);
            return true;
        }
        false
    }

    /// Update a settled record in place after a real pitch turn (`held == SETTLED`,
    /// `< 3.2%`, direct only) without casting a second capo vote.
    pub fn retune_by_id(&mut self, id: PluckId, hz: f64) -> bool {
        let Some(idx) = self.find_idx(id) else {
            return false;
        };
        let live = self.votes.contains(&Some(idx)) || self.readings.contains(&Some(idx));
        if !live {
            return false;
        }
        let Some(rec) = self.records[idx as usize].as_mut() else {
            return false;
        };
        if (hz / rec.hz - 1.).abs() < 0.032 {
            rec.hz = hz;
            rec.tick = self.tick;
            rec.retuned = true;
            return true;
        }
        false
    }

    /// Reconcile `readings` slot pointer when a settled pluck changes slot without reminting.
    pub fn reattribute_by_id(&mut self, id: PluckId, new_slot: Option<usize>) {
        let (Some(idx), Some(k)) = (self.find_idx(id), self.confirmed) else {
            return;
        };
        let Some(rec) = self.records[idx as usize] else {
            return;
        };
        let Some((mapped_slot, _)) = rec.reading(&self.base, k) else {
            return;
        };
        if new_slot != Some(mapped_slot) {
            return;
        }
        for (i, cell) in self.readings.iter_mut().enumerate() {
            if *cell == Some(idx) && i != mapped_slot {
                *cell = None;
            }
        }
        let replace = match self.readings[mapped_slot] {
            None => true,
            Some(existing_idx) => self.records[existing_idx as usize]
                .is_none_or(|existing| existing.id.0 < rec.id.0),
        };
        if replace {
            self.readings[mapped_slot] = Some(idx);
        }
        self.gc_unreferenced();
    }

    fn resolve(&mut self, sample_idx: u8) {
        let Some(sample) = self.records[sample_idx as usize] else {
            return;
        };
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
            for &idx in self.votes.iter().flatten() {
                if let Some(p) = self.records[idx as usize] {
                    if let Some((i, _)) = p.reading(&self.base, k) {
                        self.readings[i] = Some(idx);
                    }
                }
            }
            if played >= distinct {
                self.votes.fill(None);
                // A foreign last attack can be the start of a move.
                if sample.reading(&self.base, k).is_none() {
                    self.votes[N - 1] = Some(sample_idx);
                }
            }
        }
        if let Some(k) = self.confirmed {
            for cell in &mut self.readings {
                if *cell == Some(sample_idx) {
                    *cell = None;
                }
            }
            if let Some((i, _)) = sample.reading(&self.base, k) {
                self.readings[i] = Some(sample_idx);
                if self.disputed == Some(sample.id) {
                    self.disputed = None;
                }
            } else {
                self.disputed.get_or_insert(sample.id);
            }
        }
        self.gc_unreferenced();
    }

    fn masks_for<'a>(
        base: &[f64; N],
        records: &[Option<SettledRecord>; MAX_RECORDS],
        slots: impl IntoIterator<Item = &'a Option<u8>> + Clone,
    ) -> [u16; 25] {
        // Negative shifts compete but cannot be applied as a capo.
        let mut votes = [0_u16; 25];
        // Even an ambiguous spectrum contributes at most one string per shift.
        for (index, mask) in votes.iter_mut().enumerate() {
            let scale = 2.0_f64.powf((index as f64 - 12.) / 12.);
            for &idx in slots.clone().into_iter().flatten() {
                if let Some(p) = records[idx as usize] {
                    if let Some((i, _)) = p.assign(base, scale, 45.) {
                        *mask |= 1 << i;
                    }
                }
            }
        }
        votes
    }

    pub fn status(&self) -> CapoStatus {
        let votes_count = self.votes.iter().flatten().count();
        let (observation_count, masks) = if votes_count > 0 {
            (
                votes_count as u8,
                Self::masks_for(&self.base, &self.records, &self.votes),
            )
        } else if self.confirmed.is_some() {
            let readings_count = self.readings.iter().flatten().count();
            if readings_count == 0 {
                return CapoStatus {
                    confirmed: self.confirmed,
                    disputed: self.disputed.is_some(),
                    ..CapoStatus::default()
                };
            }
            (
                readings_count as u8,
                Self::masks_for(&self.base, &self.records, &self.readings),
            )
        } else {
            return CapoStatus::default();
        };
        let scores = masks.map(u16::count_ones);
        let lead_idx = if let Some(k) = self.confirmed.filter(|_| self.disputed.is_none()) {
            12 + usize::from(k)
        } else {
            let max_nonneg = scores[12..].iter().copied().max().unwrap_or(0);
            self.confirmed
                .map(|k| 12 + usize::from(k))
                .filter(|&i| scores[i] == max_nonneg)
                .unwrap_or_else(|| {
                    (12..25)
                        .find(|&i| scores[i] == max_nonneg)
                        .unwrap_or(12)
                })
        };
        let mut runner_up = 0_u8;
        let mut runner_score = 0_u32;
        let mut saw_runner = false;
        for fret in 0..=12_u8 {
            let idx = 12 + usize::from(fret);
            if idx == lead_idx {
                continue;
            }
            if !saw_runner || scores[idx] > runner_score {
                runner_up = fret;
                runner_score = scores[idx];
                saw_runner = true;
            }
        }
        let mut best_other_all_idx = if lead_idx == 0 { 1 } else { 0 };
        for i in 0..25 {
            if i == lead_idx {
                continue;
            }
            if scores[i] > scores[best_other_all_idx] {
                best_other_all_idx = i;
            }
        }
        let matched_mask = masks[lead_idx];
        let matched_count = scores[lead_idx] as u8;
        let unmatched_count = observation_count.saturating_sub(matched_count);
        let margin = scores[lead_idx] as i32 - scores[best_other_all_idx] as i32;
        let distinguishing_mask = matched_mask & !masks[12 + usize::from(runner_up)];
        CapoStatus {
            confirmed: self.confirmed,
            disputed: self.disputed.is_some(),
            runner_up,
            matched_count,
            unmatched_count,
            observation_count,
            margin,
            matched_mask,
            distinguishing_mask,
        }
    }

    fn winner(&self, played: usize, required: usize) -> Option<u8> {
        if played < required {
            return None;
        }
        let votes = Self::masks_for(&self.base, &self.records, &self.votes);
        let scores = votes.map(u16::count_ones);
        let best = *scores.iter().max().unwrap();
        let mut winners = scores.iter().enumerate().filter(|(_, n)| **n == best);
        let (index, _) = winners.next()?;
        (best >= required as u32 && index >= 12 && winners.next().is_none())
            .then(|| (index - 12) as u8)
    }

    #[cfg(test)]
    pub(super) fn assert_single_record_invariants(&self) {
        let mut used = 0_u32;
        for &idx in self.votes.iter().chain(&self.readings).flatten() {
            assert!((idx as usize) < MAX_RECORDS, "index out of bounds: {idx}");
            assert!(self.records[idx as usize].is_some(), "dangling index {idx}");
            used |= 1_u32 << idx;
        }
        let mut seen = [PluckId(0); MAX_RECORDS];
        let mut seen_len = 0;
        for (i, slot) in self.records.iter().enumerate() {
            if let Some(rec) = slot {
                assert_ne!(used & (1_u32 << i), 0, "leaked record at slot {i}");
                assert!(
                    !seen[..seen_len].contains(&rec.id),
                    "duplicate PluckId {:?}",
                    rec.id
                );
                seen[seen_len] = rec.id;
                seen_len += 1;
            }
        }
    }
}

// Wider than the voting tolerance. Only one physical target may own a pluck.
// Exact unisons use the first index; equidistant distinct targets abstain.
impl SettledRecord {
    fn reading(self, base: &[f64], k: u8) -> Option<(usize, f64)> {
        self.assign(base, 2.0_f64.powf(k as f64 / 12.), 55.)
    }

    fn assign(self, base: &[f64], scale: f64, tolerance: f64) -> Option<(usize, f64)> {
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
                slot.map(|i| (i, hz))
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{tuning, AutoTuner, Decision, Hop, PluckPhase};

    #[test]
    fn an_alias_can_contest_another_fret_but_cannot_supply_two_strings() {
        let mut survey = Survey::new();
        survey.base = tuning::frequencies(tuning::GUITAR, 440.);
        let [low, a, d, g, b, high] = survey.base;
        for hz in [a, d, g] {
            survey.tick(None);
            survey.commit_settled(PluckId(survey.tick), hz, hz);
            survey.assert_single_record_invariants();
        }
        survey.tick(None);
        survey.commit_settled(PluckId(survey.tick), high, low);
        survey.assert_single_record_invariants();
        assert_eq!(survey.confirmed, None);
        survey.tick(None);
        survey.commit_settled(PluckId(survey.tick), b, b);
        survey.assert_single_record_invariants();
        assert_eq!(survey.confirmed, Some(0));
        assert!(survey.cents(5, 0).is_some());
        assert!(survey.cents(0, 0).is_none());

        let mut shifted = Survey::new();
        shifted.base = survey.base;
        for hz in [a, d, g, b] {
            shifted.tick(None);
            shifted.commit_settled(PluckId(shifted.tick), hz * 2., hz * 2.);
            shifted.assert_single_record_invariants();
        }
        shifted.tick(None);
        shifted.commit_settled(PluckId(shifted.tick), low, high * 2.);
        shifted.assert_single_record_invariants();
        assert_eq!(shifted.confirmed, Some(12));
        assert!(shifted.cents(5, 12).is_some());
    }

    #[test]
    fn single_record_gc_and_retune_does_not_cast_second_vote() {
        let mut survey = Survey::new();
        survey.base = tuning::frequencies(tuning::GUITAR, 440.);
        let [e, a, d, g, b, _] = survey.base;
        // Commit 3 strings (capo unconfirmed yet) and retune `a` in place.
        for (i, hz) in [e, a, d].into_iter().enumerate() {
            survey.tick(None);
            assert!(survey.commit_settled(PluckId(i as u64 + 1), hz, hz).is_some());
        }
        // Duplicate commit for same PluckId is a no-op.
        assert_eq!(survey.commit_settled(PluckId(2), a * 1.02, a * 1.02), None);
        for _ in 0..12 {
            survey.tick(None);
        }
        let target_a = a * 1.02;
        assert!(survey.retune_by_id(PluckId(2), target_a));
        assert_eq!(survey.confirmed, None, "retune must not cast a second vote");
        assert_eq!(
            survey.votes.iter().flatten().count(),
            3,
            "retune must not insert a duplicate vote entry"
        );
        survey.assert_single_record_invariants();

        // Advance with g and b to confirm capo 0; then verify retune_by_id
        // updates the cell in place without triggering resolve()/disputed (kills M8).
        for (i, hz) in [g, b].into_iter().enumerate() {
            survey.tick(None);
            survey.commit_settled(PluckId(i as u64 + 10), hz, hz);
        }
        assert_eq!(survey.confirmed, Some(0));
        let a_cents = survey.cents(1, 0).unwrap();
        assert!((a_cents - 1200. * 1.02_f64.log2()).abs() < 0.01);
        assert_eq!(survey.disputed, None);
        // Move a by +3.1% from 1.02*a (wait: 1.02*1.031 = 1.0516 -> >50¢, triggers disputed if resolve runs!).
        let a_sharp = a * 1.02 * 1.031;
        assert!(survey.retune_by_id(PluckId(2), a_sharp));
        assert_eq!(
            survey.disputed, None,
            "retune_by_id must not call resolve() or cast a capo dispute"
        );
        survey.assert_single_record_invariants();
        for _ in 0..760 {
            survey.tick(None);
        }
        assert!(survey.records.iter().all(Option::is_none));
        survey.assert_single_record_invariants();
    }

    #[test]
    fn clean_repick_replaces_owner_without_mutating_the_first_reading() {
        let targets_hz = tuning::frequencies(tuning::GUITAR, 440.);
        let mut tuner = AutoTuner::new(0.0012);
        tuner.survey.base = targets_hz;
        tuner.survey.confirmed = Some(0);
        let play = |t: &mut AutoTuner<6>, amp: f64, cents: f64, bleed: bool| {
            let mut power = [0.; 513];
            power[19] = amp * amp;
            power[38] = 0.6 * amp * amp;
            t.process(
                Hop {
                    power: &power,
                    bin_hz: targets_hz[1] * 2.0f64.powf(cents / 1200.) / 19.,
                    rms: amp,
                    targets_hz,
                    manual: None,
                    tolerance_cents: 4.,
                    noise_gate_rms: 0.004,
                },
                |_| bleed,
            )
        };
        for _ in 0..12 {
            play(&mut tuner, 0.04, 0., false);
        }
        let first = tuner.tracker.active().unwrap().id;
        assert_eq!(first, PluckId(1));
        assert_eq!(
            tuner.survey.records[tuner.survey.readings[1].unwrap() as usize]
                .unwrap()
                .id,
            first
        );
        let cell = tuner.string_cents(1);
        for _ in 0..3 {
            play(&mut tuner, 0.20, 10., false);
            assert_eq!(cell, tuner.string_cents(1));
        }
        let result = play(&mut tuner, 0.20, 10., false);
        let again = tuner.tracker.active().unwrap().id;
        assert_eq!(again, PluckId(13));
        assert!(matches!(result, Decision::Locked { acquired: true, cents, .. } if (cents - 10.).abs() < 0.1));
        assert_eq!(tuner.tracker.active().unwrap().phase, PluckPhase::Locked);
        for _ in 0..12 {
            play(&mut tuner, 0.20, 10., false);
        }
        assert_eq!(
            tuner.survey.records[tuner.survey.readings[1].unwrap() as usize]
                .unwrap()
                .id,
            again
        );
        let cell = tuner.string_cents(1);
        tuner.survey.refine_by_id(first, targets_hz[1]);
        assert_eq!(cell, tuner.string_cents(1));
        tuner.survey.assert_single_record_invariants();
        assert_eq!(play(&mut tuner, 0.20, 10., true), Decision::Muted);
        assert!(tuner.tracker.active().is_none());
        play(&mut tuner, 0.20, 10., false);
        assert_ne!(tuner.tracker.active().unwrap().id, again);
        assert_eq!(play(&mut tuner, 0., 0., false), Decision::Silent);
        assert!(tuner.tracker.active().is_none());
        assert_eq!(cell, tuner.string_cents(1));
    }

    #[test]
    fn manual_selection_clears_out_of_range_retuned_reading() {
        let mut survey = Survey::new();
        let freqs = tuning::frequencies(tuning::UKULELE, 440.0);
        survey.base = freqs;
        // Confirm capo 0 on ukulele (slot 0 = G4).
        for (i, &hz) in freqs.iter().enumerate() {
            survey.tick(None);
            survey.commit_settled(PluckId(i as u64 + 1), hz, hz);
        }
        assert_eq!(survey.confirmed, Some(0));
        // Replace slot 0 with +40¢, then retune to +59¢ (beyond ±55¢ reading limit).
        let g4_p40 = survey.base[0] * 2.0_f64.powf(40.0 / 1200.0);
        let g4_p59 = survey.base[0] * 2.0_f64.powf(59.0 / 1200.0);
        survey.tick(None);
        survey.commit_settled(PluckId(10), g4_p40, g4_p40);
        for _ in 0..11 {
            survey.tick(None);
        }
        assert!(survey.retune_by_id(PluckId(10), g4_p59));
        assert!((survey.cents(0, 0).unwrap() - 59.0).abs() < 0.01);
        // Manual selection of slot 0 must clear it despite >55¢ drift.
        survey.tick(Some(0));
        assert_eq!(survey.cents(0, 0), None);
        survey.assert_single_record_invariants();
    }

    #[test]
    fn reattribute_replaces_older_reading_on_occupied_slot() {
        let mut survey = Survey::new();
        let freqs = tuning::frequencies([40, 45, 46, 55, 59, 64], 440.0);
        survey.base = freqs;
        // Settle 40, 46, 55, 59, 64 first, then 45 at +40¢ (completes pass, retires votes).
        for (seq, &i) in [0usize, 2, 3, 4, 5].iter().enumerate() {
            survey.tick(None);
            survey.commit_settled(PluckId(seq as u64 + 1), freqs[i], freqs[i]);
        }
        let p1_id = PluckId(10);
        let hz_p40 = freqs[1] * 2.0_f64.powf(40.0 / 1200.0);
        let hz_p59 = freqs[1] * 2.0_f64.powf(59.0 / 1200.0);
        survey.tick(None);
        survey.commit_settled(p1_id, hz_p40, hz_p40);
        assert_eq!(survey.confirmed, Some(0));
        assert!((survey.cents(2, 0).unwrap()).abs() < 0.01);
        for _ in 0..10 {
            survey.tick(None);
        }
        assert!(survey.retune_by_id(p1_id, hz_p59));
        survey.reattribute_by_id(p1_id, Some(2));
        assert_eq!(survey.cents(1, 0), None);
        let slot2 = survey.cents(2, 0).expect("newer reading must survive on occupied slot 2");
        assert!(
            (slot2 - (-41.0)).abs() < 0.1,
            "expected newer -41¢ reading on slot 2, got {slot2}"
        );
        survey.assert_single_record_invariants();
    }

    #[test]
    fn post_retune_refinement_does_not_dispute_capo_or_discard_reading() {
        let mut survey = Survey::new();
        let freqs = tuning::frequencies(tuning::UKULELE, 440.0);
        survey.base = freqs;
        // Confirm capo 0 on ukulele: C4(1), E4(2), A4(3), then G4(0) at +40¢.
        for (seq, &i) in [1usize, 2, 3].iter().enumerate() {
            survey.tick(None);
            survey.commit_settled(PluckId(seq as u64 + 1), freqs[i], freqs[i]);
        }
        let g4_p40 = freqs[0] * 2.0_f64.powf(40.0 / 1200.0);
        let g4_p59 = freqs[0] * 2.0_f64.powf(59.0 / 1200.0);
        survey.tick(None);
        survey.commit_settled(PluckId(10), g4_p40, g4_p40);
        assert_eq!(survey.confirmed, Some(0));
        for _ in 0..10 {
            survey.tick(None);
        }
        assert!(survey.retune_by_id(PluckId(10), g4_p59));
        // Next unchanged hops must NOT reopen initial refinement or dispute capo.
        for _ in 0..2 {
            survey.tick(None);
            assert!(!survey.refine_by_id(PluckId(10), g4_p59));
            assert_eq!(survey.confirmed, Some(0));
            assert_eq!(survey.disputed, None);
            let c = survey.cents(0, 0).expect("retuned G4 reading must stay intact");
            assert!((c - 59.0).abs() < 0.05, "expected +59¢, got {c}");
        }
        survey.assert_single_record_invariants();
    }

    #[test]
    fn capo_status_reports_counts_masks_runner_up_margin_and_dispute() {
        let mut survey = Survey::new();
        let freqs = tuning::frequencies(tuning::GUITAR, 440.0);
        survey.base = freqs;
        assert_eq!(survey.status(), CapoStatus::default());

        // Partial acquisition: [E2, A2, D3, G3] -> capo 0 leads 4 vs runner-up 5 (3 matches).
        for (i, &hz) in freqs[..4].iter().enumerate() {
            survey.tick(None);
            survey.commit_settled(PluckId(i as u64 + 1), hz, hz);
        }
        let partial = survey.status();
        assert_eq!(partial.confirmed, None);
        assert!(!partial.disputed);
        assert_eq!(partial.observation_count, 4);
        assert_eq!(partial.matched_count, 4);
        assert_eq!(partial.unmatched_count, 0);
        assert_eq!(partial.runner_up, 5);
        assert_eq!(partial.margin, 1);
        assert_eq!(partial.matched_mask, 0b001111);
        assert_eq!(partial.distinguishing_mask, 0b001000);

        // Complete pass confirms capo 0 and falls back to readings cleanly.
        for (i, &hz) in freqs[4..].iter().enumerate() {
            survey.tick(None);
            survey.commit_settled(PluckId(i as u64 + 10), hz, hz);
        }
        let full = survey.status();
        assert_eq!(full.confirmed, Some(0));
        assert!(!full.disputed);
        assert_eq!(full.observation_count, 6);
        assert_eq!(full.matched_count, 6);
        assert_eq!(full.unmatched_count, 0);
        assert_eq!(full.matched_mask, 0b111111);
        assert_eq!(full.runner_up, 5);
        // Fret 5 matches 45, 50, 55, and 64 (B3+5 = E4) -> margin 6 - 4 = 2.
        assert_eq!(full.margin, 2);
        assert_eq!(full.distinguishing_mask, 0b101000);

        // Foreign note (F#2 = MIDI 42) disputes capo 0.
        let fsharp2 = tuning::frequencies([42], 440.0)[0];
        survey.tick(None);
        survey.commit_settled(PluckId(20), fsharp2, fsharp2);
        let disp = survey.status();
        assert_eq!(disp.confirmed, Some(0));
        assert!(disp.disputed);
        assert_eq!(disp.observation_count, 1);
        assert_eq!(disp.matched_count, 1);
        assert_eq!(disp.unmatched_count, 0);
        // Negative shift ties at 1 with capo 2 so margin is 0.
        assert_eq!(disp.margin, 0);

        // Negative shift (down-tuned -2 semitones across 4 strings) produces negative margin.
        let mut down = Survey::new();
        down.base = freqs;
        for (i, m) in [38_u8, 43, 48, 53].into_iter().enumerate() {
            let hz = tuning::frequencies([m], 440.0)[0];
            down.tick(None);
            down.commit_settled(PluckId(i as u64 + 1), hz, hz);
        }
        let down_status = down.status();
        assert_eq!(down_status.confirmed, None);
        assert!(down_status.margin < 0, "expected negative margin, got {}", down_status.margin);
        survey.assert_single_record_invariants();
        down.assert_single_record_invariants();
    }
}
