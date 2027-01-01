//! Target-free pitch evidence from a single Hann-windowed spectrum.
pub(crate) struct Spectrum {
    pub primary: f64,
    pub amplitude: f64,
    pub harmonics: u8,
    pub score: f64,
    audible: [f64; 24],
    bin_hz: f64,
}

impl Spectrum {
    // Look below the shared upper peak for the root and another independent
    // partial. Apply the same test to both frames, regardless of which
    // fundamental won the previous frame.
    pub fn supports_lower(&self, lower: f64, upper: f64) -> bool {
        let ratio = upper / lower;
        let order = ratio.round();
        if !(3.0..=10.0).contains(&order) || (ratio / order - 1.).abs() >= 0.018 {
            return false;
        }
        let mut partials = 0_u16;
        for hz in self.audible {
            let h = (hz / lower).round();
            if h >= 1. && h < order && (hz - h * lower).abs() <= (hz * 0.012).max(0.4 * self.bin_hz)
            {
                partials |= 1 << (h as u32 - 1);
            }
        }
        partials & 1 != 0 && partials.count_ones() >= 2
    }
}

#[cfg(test)]
pub(crate) fn spectrum(power: &[f64; 513], bin_hz: f64, attack_rms: f32) -> Option<Spectrum> {
    spectrum_in_range(power, bin_hz, attack_rms, 24.0, 1200.0, 6, false)
}

pub(crate) fn spectrum_in_range(
    power: &[f64; 513],
    bin_hz: f64,
    attack_rms: f32,
    min_hz: f64,
    max_hz: f64,
    max_order: u8,
    skip_chime: bool,
) -> Option<Spectrum> {
    let strongest;
    let total;
    if skip_chime {
        let mut max_p = 0.0_f64;
        let mut sum_p = 0.0_f64;
        for (k, &p) in power.iter().enumerate().skip(3) {
            if crate::is_chime_freq(k as f64 * bin_hz) {
                continue;
            }
            max_p = max_p.max(p);
            sum_p += p;
        }
        strongest = max_p;
        total = sum_p;
    } else {
        let band = &power[3..];
        strongest = band.iter().copied().fold(0.0, f64::max);
        total = band.iter().sum::<f64>();
    }
    if strongest <= 0.045 * total {
        return None;
    }

    // Retain prominent local maxima, not the side lobes of a single Hann peak.
    let mut peaks = [(0.0, 0.0); 24];
    let mut len = 0;
    for k in 3..512 {
        if skip_chime && crate::is_chime_freq(k as f64 * bin_hz) {
            continue;
        }
        let p = power[k];
        if p < strongest * 0.001 || p <= power[k - 1] || p < power[k + 1] {
            continue;
        }
        let left = (power[k - 1] / p).max(1e-12).ln();
        let right = (power[k + 1] / p).max(1e-12).ln();
        let hz = (k as f64 + 0.5 * (left - right) / (left + right)) * bin_hz;
        let peak = (hz, p.sqrt());
        if len < peaks.len() {
            peaks[len] = peak;
            len += 1;
        } else {
            let weakest = peaks.iter_mut().min_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
            if peak.1 > weakest.1 {
                *weakest = peak;
            }
        }
    }
    // A component must clear the input gate on its own, not on the RMS
    // of a different string already ringing.
    let audible = peaks.map(|(hz, amp)| {
        if amp >= f64::from(attack_rms) * std::f64::consts::SQRT_2 {
            hz
        } else {
            0.
        }
    });
    let peaks = &peaks[..len];

    // A visible partial can propose a missing fundamental. Gently penalize
    // high orders: a sub-octave also explains every peak at twice the order.
    let mut best = 0.0;
    let mut answer = None;
    for &(peak, _) in peaks {
        for order in 1..=max_order {
            let seed = peak / order as f64;
            if !(min_hz..=max_hz).contains(&seed) {
                continue;
            }
            let mut score = 0.0;
            let mut sum = 0.0;
            let mut weight = 0.0;
            let mut matched = 0_u8;
            let mut amplitude = 0.0_f64;
            for &(hz, amp) in peaks {
                let h = (hz / seed).round();
                if !(1.0..=10.0).contains(&h)
                    || (hz - h * seed).abs() > (hz * 0.012).max(0.4 * bin_hz)
                {
                    continue;
                }
                matched += 1;
                amplitude = amplitude.max(amp);
                score += amp / (1.0 + 0.12 * h);
                // The first few partials refine weak, poorly resolved bass
                // fundamentals. Higher partials tend to stretch sharp.
                let w = amp * h.min(4.0 / h);
                weight += w;
                sum += w * hz / h;
            }
            // High harmonic orders need at least two aligned partials so a
            // lone upper peak never collapses to a sub-octave.
            if order >= 7 && matched < 2 {
                continue;
            }
            if score > best {
                best = score;
                answer = Some((sum / weight, amplitude, matched, score));
            }
        }
    }
    answer.map(|(primary, amplitude, harmonics, score)| Spectrum {
        primary,
        amplitude,
        harmonics,
        score,
        audible,
        bin_hz,
    })
}

#[test]
fn recovers_missing_low_fundamental() {
    let mut power = [0.0; 513];
    assert!(spectrum(&power, 6., 0.004).is_none());
    power[10] = 1.0;
    power[15] = 0.25;
    assert!((spectrum(&power, 6., 0.004).unwrap().primary - 30.0).abs() < 0.01);
}

#[test]
fn spectrum_in_range_recovers_hpf_missing_fundamental_and_guards_high_orders() {
    let bin_hz = 48_000.0 / 8192.0;
    // A0 (27.5 Hz) through a 150 Hz HPF: only partials h=6..=10 survive.
    let mut power = [0.0; 513];
    for h in 6..=10 {
        let bin = (27.5 * h as f64 / bin_hz).round() as usize;
        power[bin] = 1.0;
    }
    let spec = spectrum_in_range(&power, bin_hz, 0.004, 23.5, 1600.0, 10, false)
        .expect("must recover A0 under 150 Hz HPF");
    assert!((spec.primary - 27.5).abs() < 0.5, "got {} Hz", spec.primary);
    assert!(spec.harmonics >= 4);

    // Lone high peak (G6 = 1568 Hz) must stay at 1568 Hz, never sub-octave-halve.
    let mut high = [0.0; 513];
    let g6_bin = 1568.0 / bin_hz;
    let k = g6_bin.round() as usize;
    high[k] = 1.0;
    let spec_hi = spectrum_in_range(&high, bin_hz, 0.004, 23.5, 1600.0, 10, false)
        .expect("must detect G6");
    assert!((spec_hi.primary - k as f64 * bin_hz).abs() < 1.0);
    assert_eq!(spec_hi.harmonics, 1);

    // Chime masking skips 1046.5 Hz only when skip_chime=true.
    let mut c6 = [0.0; 513];
    c6[(1046.5 / bin_hz).round() as usize] = 1.0;
    assert!(spectrum_in_range(&c6, bin_hz, 0.004, 23.5, 1600.0, 10, false).is_some());
    assert!(spectrum_in_range(&c6, bin_hz, 0.004, 23.5, 1600.0, 10, true).is_none());
}
