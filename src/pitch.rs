//! Target-free pitch evidence from a single Hann-windowed spectrum.
pub(crate) struct Candidates {
    pub primary: f64,
    pub continuation: Option<f64>,
    partials: u16,
}

impl Candidates {
    // A shared upper partial alone cannot overrule two independently
    // resolved lower peaks belonging to a new harmonic series.
    pub fn explains_upper(&self, upper: f64) -> bool {
        let ratio = upper / self.primary;
        let order = ratio.round();
        order >= 3.
            && (ratio / order - 1.).abs() < 0.018
            && (self.partials & ((1 << ((order as u32 - 1).min(10))) - 1)).count_ones() >= 2
    }
}

// Preserve the best acoustic explanation and the best spectrally supported
// continuation separately. The prior cannot alter the primary score or Hz.
pub(crate) fn candidates(power: &[f64; 513], bin_hz: f64, previous: f64) -> Option<Candidates> {
    let band = &power[3..];
    let strongest = band.iter().copied().fold(0.0, f64::max);
    if strongest <= 0.045 * band.iter().sum::<f64>() {
        return None;
    }

    // Retain prominent local maxima, not the side lobes of a single Hann peak.
    let mut peaks = [(0.0, 0.0); 24];
    let mut len = 0;
    for k in 3..512 {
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
    let peaks = &peaks[..len];

    // A visible partial can propose a missing fundamental. Gently penalize
    // high orders: a sub-octave also explains every peak at twice the order.
    let mut best = 0.0;
    let mut answer = None;
    let mut previous_score = 0.;
    let mut continuation = None;
    for &(peak, _) in peaks {
        for order in 1..=6 {
            let seed = peak / order as f64;
            if !(24.0..=1200.0).contains(&seed) {
                continue;
            }
            let mut score = 0.0;
            let mut sum = 0.0;
            let mut weight = 0.0;
            let mut partials = 0_u16;
            for &(hz, amp) in peaks {
                let h = (hz / seed).round();
                if !(1.0..=10.0).contains(&h)
                    || (hz - h * seed).abs() > (hz * 0.012).max(0.4 * bin_hz)
                {
                    continue;
                }
                partials |= 1 << (h as u32 - 1);
                score += amp / (1.0 + 0.12 * h);
                // The first few partials refine weak, poorly resolved bass
                // fundamentals. Higher partials tend to stretch sharp.
                let w = amp * h.min(4.0 / h);
                weight += w;
                sum += w * hz / h;
            }
            let frequency = sum / weight;
            if (frequency - previous).abs() < 0.012 * previous && score > previous_score {
                previous_score = score;
                continuation = Some(frequency);
            }
            if score > best {
                best = score;
                answer = Some((frequency, partials));
            }
        }
    }
    answer.map(|(primary, partials)| Candidates {
        primary,
        continuation,
        partials,
    })
}

#[test]
fn recovers_missing_low_fundamental() {
    let mut power = [0.0; 513];
    assert!(candidates(&power, 6., 0.).is_none());
    power[10] = 1.0;
    power[15] = 0.25;
    assert!((candidates(&power, 6., 0.).unwrap().primary - 30.0).abs() < 0.01);
}
