//! Target-free pitch evidence from a single Hann-windowed spectrum.
pub(crate) struct Spectrum {
    pub primary: f64,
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

pub(crate) fn spectrum(power: &[f64; 513], bin_hz: f64, attack_rms: f32) -> Option<Spectrum> {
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
        for order in 1..=6 {
            let seed = peak / order as f64;
            if !(24.0..=1200.0).contains(&seed) {
                continue;
            }
            let mut score = 0.0;
            let mut sum = 0.0;
            let mut weight = 0.0;
            for &(hz, amp) in peaks {
                let h = (hz / seed).round();
                if !(1.0..=10.0).contains(&h)
                    || (hz - h * seed).abs() > (hz * 0.012).max(0.4 * bin_hz)
                {
                    continue;
                }
                score += amp / (1.0 + 0.12 * h);
                // The first few partials refine weak, poorly resolved bass
                // fundamentals. Higher partials tend to stretch sharp.
                let w = amp * h.min(4.0 / h);
                weight += w;
                sum += w * hz / h;
            }
            if score > best {
                best = score;
                answer = Some(sum / weight);
            }
        }
    }
    answer.map(|primary| Spectrum {
        primary,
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
