// All ordered pairs of capo positions, first-pass directions and second-pass rotations.
use chorda::{tuning::*, AutoTuner, Decision, Hop};

fn sweep<const N: usize>(base: [u8; N]) {
    let mut power = [0.; 513];
    power[80] = 1.;
    power[160] = 0.5;
    for prev in 0..=12 {
        for next in 0..=12 {
            for order in 0..4 * N {
                let mut tuner = AutoTuner::new(0.0012);
                for (phase, k) in [prev, next].into_iter().enumerate() {
                    for j in 0..N {
                        let i = if order >> phase & 1 == 0 {
                            j
                        } else {
                            N - 1 - j
                        };
                        let i = if phase == 0 { i } else { (i + order / 4) % N };
                        let detune = i as f64 * 4. - 13. + phase as f64 * 7.;
                        let hz = frequencies([base[i] + k], 440.)[0] * 2.0_f64.powf(detune / 1200.);
                        for frame in 0..=12 {
                            let decision = tuner.process(
                                Hop {
                                    power: &power,
                                    bin_hz: hz / 80.,
                                    rms: if frame == 0 { 0. } else { 0.1 },
                                    targets_hz: frequencies(base, 440.),
                                    manual: None,
                                    tolerance_cents: 5.,
                                    noise_gate_rms: 0.004,
                                },
                                |_| false,
                            );
                            if phase == 1 {
                                if let Some(fret) = tuner.detected_capo() {
                                    assert!(fret == prev || fret == next, "{prev}->{next}: {fret}");
                                }
                                if let Decision::Locked { cents, .. } = decision {
                                    assert!(
                                        cents.abs() <= 55.,
                                        "{base:?} {prev}->{next} {i}: {cents}"
                                    );
                                }
                            }
                        }
                    }
                }
                assert_eq!(
                    tuner.detected_capo(),
                    Some(next),
                    "{base:?} {prev}->{next} {order}"
                );
                for i in 0..N {
                    let delta = tuner.string_cents(i).unwrap() - (i as f64 * 4. - 6.);
                    assert!(
                        delta.abs() <= 2.,
                        "{base:?} {prev}->{next} {order} {i}: {delta}"
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "44,616 transitions; run with cargo test --release -- --include-ignored"]
fn move_capo() {
    sweep(GUITAR);
    sweep(GUITAR_7);
    sweep(DROP_D);
    sweep(DADGAD);
    sweep(BASS);
    sweep(UKULELE);
    sweep(UKULELE_LOW_G);
    sweep(UKULELE_BARITONE);
    sweep(BASS_5);
    sweep(BASS_6);
    sweep(BASS_VI);
    sweep(GUITAR_8);
}
