//! Synthetic ground-truth benchmark gate at `44.1 kHz` and `48 kHz`:
//! 1. `B0..E5` pure + harmonic-rich RMSE `< 0.15c` (including `B0` in Chromatic)
//! 2. `E2 + 60 Hz @ -15 dB` error `< 0.5c`
//! 3. `+2c` & `+15c` 90% step response `<= 120 ms` + 0 false chimes
//! 4. Broadband scrape: 0 false `acq=1`
//! 5. Hard pluck `+12c -> 0c`: 0 premature green before settling

use chorda::{
    frontend::{PcmFrontend, HOP_DT_US},
    meter::{DisplayMeter, MeterConfig, MeterInput},
    tuning, AutoTuner, Chromatic, Decision, Tracker,
};
use std::f64::consts::TAU;

fn synth_tone(sr: f64, dur_s: f64, partials: &[(f64, f64)]) -> Vec<f32> {
    let n = (sr * dur_s).round() as usize;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f64 / sr;
        let mut x = 0.0;
        for &(hz, amp) in partials {
            x += amp * (TAU * hz * t).sin();
        }
        out.push(x as f32);
    }
    out
}

fn synth_step_tone(sr: f64, f_a: f64, f_b: f64, t_step_s: f64, dur_s: f64) -> Vec<f32> {
    let n = (sr * dur_s).round() as usize;
    let mut out = Vec::with_capacity(n);
    let mut phase = 0.0_f64;
    for i in 0..n {
        let t = i as f64 / sr;
        let f = if t < t_step_s { f_a } else { f_b };
        phase += TAU * f / sr;
        let x = 0.22 * phase.sin() + 0.12 * (2.0 * phase).sin() + 0.06 * (3.0 * phase).sin();
        out.push(x as f32);
    }
    out
}

fn synth_broadband_scrape(sr: f64, dur_s: f64) -> Vec<f32> {
    let n = (sr * dur_s).round() as usize;
    let mut state = 0x1234_5678_9abc_def0_u64;
    let mut lp = 0.0_f64;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        // Deterministic xorshift64* PRNG (std-only).
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let r = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
        let white = ((r >> 40) as f64 / ((1_u64 << 24) as f64)) * 2.0 - 1.0;
        // Mildly colored pick-scrape envelope with transient bursts.
        lp = lp * 0.72 + white * 0.28;
        let burst = 0.5 + 0.5 * (TAU * 7.5 * (i as f64 / sr)).sin();
        let scrape = (white * 0.55 + lp * 0.45) * 0.08 * burst;
        out.push(scrape as f32);
    }
    out
}

fn synth_hard_pluck(sr: f64, target_hz: f64, start_cents: f64, tau_s: f64, dur_s: f64) -> Vec<f32> {
    let n = (sr * dur_s).round() as usize;
    let mut out = Vec::with_capacity(n);
    let mut phase = 0.0_f64;
    for i in 0..n {
        let t = i as f64 / sr;
        let attack_env = (t / 0.008).min(1.0);
        let decay_env = (-t / 0.8).exp();
        let cents = start_cents * (-t / tau_s).exp();
        let f = target_hz * 2.0_f64.powf(cents / 1200.0);
        phase += TAU * f / sr;
        let sig = 0.25 * phase.sin() + 0.18 * (2.0 * phase).sin() + 0.10 * (3.0 * phase).sin();
        out.push((sig * attack_env * decay_env) as f32);
    }
    out
}

fn meter_10ms() -> DisplayMeter {
    DisplayMeter::new(MeterConfig {
        hop_dt_us: HOP_DT_US,
        ..Default::default()
    })
}

fn rmse(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return f64::INFINITY;
    }
    (xs.iter().map(|v| v * v).sum::<f64>() / xs.len() as f64).sqrt()
}

#[test]
fn benchmark_accuracy_b0_to_e5_pure_and_harmonic() {
    let notes: &[(&str, f64)] = &[
        ("B0", 30.867_706),
        ("E1", 41.203_445),
        ("A1", 55.0),
        ("E2", 82.406_889),
        ("A2", 110.0),
        ("D3", 146.832_384),
        ("G3", 195.997_718),
        ("B3", 246.941_651),
        ("E4", 329.627_557),
        ("A4", 440.0),
        ("E5", 659.255_114),
    ];

    for sr in [44_100.0_f64, 48_000.0_f64] {
        let mut worst_pure = 0.0_f64;
        let mut worst_harm = 0.0_f64;
        for &(label, hz) in notes {
            for harmonic in [false, true] {
                let mut partials = vec![(hz, 0.25)];
                if harmonic {
                    for h in 2..=6 {
                        partials.push((hz * h as f64, 0.25 / h as f64));
                    }
                }
                let samples = synth_tone(sr, 1.1, &partials);
                let mut fe = PcmFrontend::new_with_bass(sr, true);
                let mut chrom = Chromatic::new(0.0012);
                let mut errs = Vec::new();
                let mut hop_i = 0usize;
                fe.push_samples(&samples, |f| {
                    let d = chrom.process_analyzed(f, 440.0, 3.0, 0.0018, false, |_| false);
                    if hop_i >= 50 {
                        if let Decision::Locked { hz: est_hz, .. } = d {
                            errs.push(1200.0 * (est_hz / hz).log2());
                        }
                    }
                    hop_i += 1;
                });
                let err = rmse(&errs);
                eprintln!(
                    "bench sr={sr:.0} {label:2} {}: rmse={err:.4}c (n={})",
                    if harmonic { "harm" } else { "pure" },
                    errs.len()
                );
                if harmonic {
                    worst_harm = worst_harm.max(err);
                } else {
                    worst_pure = worst_pure.max(err);
                }
                assert!(
                    err < 0.15,
                    "sr={sr:.0} {label} {} RMSE {err:.4}c >= 0.15c",
                    if harmonic { "harm" } else { "pure" }
                );
            }
        }
        eprintln!(
            "SUMMARY sr={sr:.0}: worst_pure_rmse={worst_pure:.4}c worst_harm_rmse={worst_harm:.4}c"
        );
    }
}

#[test]
fn benchmark_e2_with_60hz_hum_minus_15db() {
    let e2 = 82.406_889;
    let hum_amp = 0.22 * 10.0_f64.powf(-15.0 / 20.0);
    let targets = tuning::frequencies(tuning::GUITAR, 440.0);
    for sr in [44_100.0_f64, 48_000.0_f64] {
        let samples = synth_tone(
            sr,
            1.1,
            &[(e2, 0.22), (2.0 * e2, 0.14), (3.0 * e2, 0.08), (60.0, hum_amp)],
        );
        let mut fe = PcmFrontend::new(sr);
        fe.set_targets(&targets);
        let mut tracker = Tracker::new(0.0012);
        let mut errs = Vec::new();
        let mut hop_i = 0usize;
        fe.push_samples(&samples, |f| {
            let d = tracker.process_analyzed(f, targets, None, 3.0, 0.0018, false, |_| false);
            if hop_i >= 50 {
                if let Decision::Locked { index: 0, hz, .. } = d {
                    errs.push(1200.0 * (hz / e2).log2());
                }
            }
            hop_i += 1;
        });
        let err = rmse(&errs);
        eprintln!("bench_hum sr={sr:.0} E2+60Hz@-15dB: rmse={err:.4}c (n={})", errs.len());
        assert!(err < 0.5, "sr={sr:.0} E2+60Hz error {err:.4}c >= 0.5c");
    }
}

#[test]
fn benchmark_step_response_2c_and_15c_with_zero_false_chimes() {
    let targets = tuning::frequencies(tuning::GUITAR, 440.0);
    let a2 = targets[1];
    for sr in [44_100.0_f64, 48_000.0_f64] {
        for step_c in [2.0_f64, 15.0] {
            let t_step_s = 0.70;
            let f_b = a2 * 2.0_f64.powf(step_c / 1200.0);
            let samples = synth_step_tone(sr, a2, f_b, t_step_s, 1.40);
            let mut fe = PcmFrontend::new(sr);
            fe.set_targets(&targets);
            let mut tracker = Tracker::new(0.0012);
            let mut meter = meter_10ms();
            let mut t_90_ms = None;
            let mut false_chimes = 0usize;
            let mut hop_i = 0usize;
            fe.push_samples(&samples, |f| {
                let t_ms = (hop_i as f64 + 1.0) * 10.0;
                meter.tick_hop();
                let d = tracker.process_analyzed(f, targets, None, 3.0, 0.0018, false, |_| false);
                if let Decision::Locked {
                    index,
                    cents,
                    acquired,
                    ..
                } = d
                {
                    let meas = tracker.measurement;
                    let instant_c = meas
                        .map(|m| 1200.0 * (m.hz / targets[index]).log2())
                        .unwrap_or(cents);
                    let r = meter.update(MeterInput {
                        raw_cents: cents,
                        instant_cents: instant_c,
                        rms: f.rms,
                        tolerance_cents: 3.0,
                        noise_gate_rms: 0.0018,
                        confidence: meas.map_or(0.8, |m| m.confidence),
                        harmonic_fit: meas.map_or(1.0, |m| m.harmonic_fit),
                        string_index: Some(index),
                        string_count: 6,
                        chromatic_midi: None,
                        acquired,
                    });
                    if t_ms >= t_step_s * 1000.0 {
                        if t_90_ms.is_none() && r.display_cents >= 0.9 * step_c {
                            t_90_ms = Some(t_ms - t_step_s * 1000.0);
                        }
                        if step_c == 15.0 && r.chime_triggered {
                            false_chimes += 1;
                        }
                    }
                }
                hop_i += 1;
            });
            let resp = t_90_ms.expect("expected 90% step response");
            eprintln!("bench_step sr={sr:.0} +{step_c:.0}c: t90={resp:.1}ms false_chimes={false_chimes}");
            assert!(resp <= 120.0, "sr={sr:.0} +{step_c:.0}c step took {resp:.1}ms (> 120ms)");
            if step_c == 15.0 {
                assert_eq!(false_chimes, 0, "sr={sr:.0} +15c step triggered false chime");
            }
        }
    }
}

#[test]
fn benchmark_broadband_scrape_zero_false_acq() {
    let targets = tuning::frequencies(tuning::GUITAR, 440.0);
    for sr in [44_100.0_f64, 48_000.0_f64] {
        let samples = synth_broadband_scrape(sr, 2.0);
        let mut fe = PcmFrontend::new(sr);
        fe.set_targets(&targets);
        let mut tracker = Tracker::new(0.0012);
        let mut auto = AutoTuner::new_fixed(0.0012);
        let mut chrom = Chromatic::new(0.0012);
        let mut acq_t = 0usize;
        let mut acq_a = 0usize;
        let mut acq_c = 0usize;
        fe.push_samples(&samples, |f| {
            if matches!(
                tracker.process_analyzed(f, targets, None, 3.0, 0.0018, false, |_| false),
                Decision::Locked { acquired: true, .. }
            ) {
                acq_t += 1;
            }
            if matches!(
                auto.process_analyzed(f, targets, None, 3.0, 0.0018, false, |_| false),
                Decision::Locked { acquired: true, .. }
            ) {
                acq_a += 1;
            }
            if matches!(
                chrom.process_analyzed(f, 440.0, 3.0, 0.0018, false, |_| false),
                Decision::Locked { acquired: true, .. }
            ) {
                acq_c += 1;
            }
        });
        eprintln!("bench_scrape sr={sr:.0}: tracker={acq_t} auto={acq_a} chrom={acq_c}");
        assert_eq!(acq_t, 0, "sr={sr:.0} tracker false acq on scrape");
        assert_eq!(acq_a, 0, "sr={sr:.0} auto false acq on scrape");
        assert_eq!(acq_c, 0, "sr={sr:.0} chrom false acq on scrape");
    }
}

#[test]
fn benchmark_hard_pluck_no_premature_green_before_settling() {
    let targets = tuning::frequencies(tuning::GUITAR, 440.0);
    let d3 = targets[2];
    for sr in [44_100.0_f64, 48_000.0_f64] {
        let samples = synth_hard_pluck(sr, d3, 12.0, 0.25, 1.5);
        let mut fe = PcmFrontend::new(sr);
        fe.set_targets(&targets);
        let mut tracker = Tracker::new(0.0012);
        let mut meter = meter_10ms();
        let mut premature = 0usize;
        let mut first_green_ms = None;
        let mut hop_i = 0usize;
        fe.push_samples(&samples, |f| {
            let t_ms = (hop_i as f64 + 1.0) * 10.0;
            let true_cents = 12.0 * (-(t_ms / 1000.0) / 0.25).exp();
            meter.tick_hop();
            let d = tracker.process_analyzed(f, targets, None, 3.0, 0.0018, false, |_| false);
            if let Decision::Locked {
                index,
                cents,
                acquired,
                ..
            } = d
            {
                let meas = tracker.measurement;
                let instant_c = meas
                    .map(|m| 1200.0 * (m.hz / targets[index]).log2())
                    .unwrap_or(cents);
                let r = meter.update(MeterInput {
                    raw_cents: cents,
                    instant_cents: instant_c,
                    rms: f.rms,
                    tolerance_cents: 3.0,
                    noise_gate_rms: 0.0018,
                    confidence: meas.map_or(0.8, |m| m.confidence),
                    harmonic_fit: meas.map_or(1.0, |m| m.harmonic_fit),
                    string_index: Some(index),
                    string_count: 6,
                    chromatic_midi: None,
                    acquired,
                });
                if r.in_tune_confirmed {
                    if first_green_ms.is_none() {
                        first_green_ms = Some(t_ms);
                    }
                    if true_cents > 3.0 {
                        premature += 1;
                    }
                }
            }
            hop_i += 1;
        });
        eprintln!(
            "bench_pluck sr={sr:.0} +12c->0c: first_green_ms={first_green_ms:?} premature={premature}"
        );
        assert_eq!(premature, 0, "sr={sr:.0} turned green while pitch > +3c");
    }
}

#[test]
fn regression_v041_chromatic_sub_bass_23_5_hz() {
    let sr = 48_000.0;
    let f0 = 23.5_f64;
    let n = (sr * 1.4) as usize;
    let mut samples = vec![0.0_f32; n];
    for (i, s) in samples.iter_mut().enumerate() {
        let t = i as f64 / sr;
        let w = std::f64::consts::TAU * f0 * t;
        *s = (0.12 * (0.25 * w.sin() + 1.0 * (2.0 * w).sin() + 0.6 * (3.0 * w).sin() + 0.3 * (4.0 * w).sin())) as f32;
    }
    let mut fe = PcmFrontend::new_with_bass(sr, true);
    let mut chrom = Chromatic::new(0.0012);
    let mut errs = Vec::new();
    let mut hop_i = 0usize;
    fe.push_samples(&samples, |f| {
        let d = chrom.process_analyzed(f, 440.0, 3.0, 0.0018, false, |_| false);
        if hop_i >= 45 {
            if let Decision::Locked { hz, .. } = d {
                errs.push((1200.0 * (hz / f0).log2()).abs());
            }
        }
        hop_i += 1;
    });
    assert!(errs.len() >= 20, "expected >= 20 locked 23.5 Hz hops, got {}", errs.len());
    errs.sort_by(f64::total_cmp);
    let med = errs[errs.len() / 2];
    eprintln!("v041_23_5hz: n={} med_err={med:.3}c", errs.len());
    assert!(med < 3.0, "23.5 Hz chromatic median error {med:.3}c >= 3.0c");
}

#[test]
fn regression_v041_weak_h1_bass_b0_h2_notch_skipped() {
    let sr = 48_000.0;
    let b0 = 30.867_706_f64;
    let bass5 = [b0, 41.203_445, 55.0, 73.416_192, 97.998_859];
    let n = (sr * 2.0) as usize;
    let mut samples = vec![0.0_f32; n];
    for (i, s) in samples.iter_mut().enumerate() {
        let t = i as f64 / sr;
        let w = std::f64::consts::TAU * b0 * t;
        let env = (-t / 2.2).exp();
        *s = (0.14 * env * (0.05 * w.sin() + 1.0 * (2.0 * w).sin() + 0.7 * (3.0 * w).sin() + 0.4 * (4.0 * w).sin())) as f32;
    }
    let mut fe = PcmFrontend::new(sr);
    fe.set_targets(&bass5);
    assert_eq!(fe.notch_active(), (true, false), "60 Hz notch must be skipped for B0 H2=61.74 Hz");
    let mut auto = AutoTuner::<5>::new_fixed(0.0012);
    let mut errs = Vec::new();
    let mut hop_i = 0usize;
    fe.push_samples(&samples, |f| {
        let d = auto.process_analyzed(f, bass5, None, 3.0, 0.0018, false, |_| false);
        if hop_i >= 50 {
            if let Decision::Locked { index: 0, hz, .. } = d {
                errs.push(1200.0 * (hz / b0).log2());
            }
        }
        hop_i += 1;
    });
    assert!(errs.len() >= 50, "expected >= 50 locked B0 hops, got {}", errs.len());
    errs.sort_by(f64::total_cmp);
    let spread = errs.last().unwrap() - errs.first().unwrap();
    let med = errs[errs.len() / 2];
    eprintln!("v041_b0_weak: n={} med={med:+.3}c spread={spread:.3}c", errs.len());
    assert!(med.abs() < 1.5, "weak-H1 B0 med={med:+.3}c");
    assert!(spread < 2.0, "weak-H1 B0 spread={spread:.3}c >= 2.0c");
}

#[test]
fn regression_v041_b3_with_sympathetic_e2_minus_24db() {
    let sr = 48_000.0;
    let targets = tuning::frequencies(tuning::GUITAR, 440.0);
    let e2 = targets[0];
    let b3 = targets[4];
    let n = (sr * 2.0) as usize;
    let mut samples = vec![0.0_f32; n];
    let symp_gain = 10.0_f64.powf(-24.0 / 20.0);
    for (i, s) in samples.iter_mut().enumerate() {
        let t = i as f64 / sr;
        let wb = std::f64::consts::TAU * b3 * t;
        let we = std::f64::consts::TAU * e2 * t;
        let b3_sig = (-t / 1.4).exp() * (1.0 * wb.sin() + 0.4 * (2.0 * wb).sin() + 0.2 * (3.0 * wb).sin());
        let e2_sig = symp_gain
            * (-t / 3.0).exp()
            * (1.0 * we.sin() + 1.0 * (2.0 * we).sin() + 0.6 * (3.0 * we).sin() + 0.4 * (4.0 * we).sin());
        *s = (0.25 * (b3_sig + e2_sig)) as f32;
    }
    let mut fe = PcmFrontend::new(sr);
    fe.set_targets(&targets);
    let mut tracker = Tracker::new(0.0012);
    let mut jumps = 0usize;
    let mut locked = 0usize;
    fe.push_samples(&samples, |f| {
        if let Decision::Locked { index, hz, .. } =
            tracker.process_analyzed(f, targets, None, 3.0, 0.0018, false, |_| false)
        {
            locked += 1;
            if index != 4 || (1200.0 * (hz / b3).log2()).abs() > 25.0 {
                jumps += 1;
            }
        }
    });
    eprintln!("v041_b3_symp_e2: locked={locked} jumps={jumps}");
    assert!(locked >= 80, "expected >= 80 locked B3 hops, got {locked}");
    assert_eq!(jumps, 0, "sympathetic -24 dB E2 stole lock from B3 ({jumps} jumps)");
}

#[test]
fn regression_v041_missing_fund_e2_never_locks_e3() {
    let sr = 48_000.0;
    let e2 = 82.406_889_f64;
    let targets = [46.249_303, 61.735_413, e2, 110.0, 146.832_384, 195.997_718, 246.941_651, 329.627_557];
    let partials = [
        (1.0, 0.010, 2.2),
        (2.0, 1.0, 2.2),
        (3.0, 0.1259, 1.9),
        (4.0, 0.080, 1.6),
        (5.0, 0.020, 1.3),
        (6.0, 0.030, 1.1),
        (7.0, 0.015, 0.9),
        (8.0, 0.010, 0.8),
    ];
    let n = (sr * 1.5) as usize;
    let mut samples = vec![0.0_f32; n];
    for (i, s) in samples.iter_mut().enumerate() {
        let t = i as f64 / sr;
        let atk = (t / 0.006).min(1.0);
        let mut acc = 0.0;
        for &(h, amp, tau) in &partials {
            acc += amp * (-t / tau).exp() * (std::f64::consts::TAU * e2 * h * t).sin();
        }
        *s = (0.20 * atk * acc) as f32;
    }
    let mut fe = PcmFrontend::new(sr);
    fe.set_targets(&targets);
    let mut auto = AutoTuner::<8>::new_fixed(0.0012);
    let mut e3_locks = 0usize;
    let mut e2_locks = 0usize;
    fe.push_samples(&samples, |f| {
        let d = auto.process(chorda::Hop {
            power: &f.bass_power,
            bin_hz: f.bass_bin_hz,
            rms: f.rms,
            targets_hz: targets,
            manual: None,
            tolerance_cents: 3.0,
            noise_gate_rms: 0.0018,
        }, |_| false);
        if let Decision::Locked { index, hz, .. } = d {
            if index == 2 && (1200.0 * (hz / e2).log2()).abs() < 15.0 {
                e2_locks += 1;
            } else {
                e3_locks += 1;
            }
        }
    });
    eprintln!("v041_missing_fund_e2: e2={e2_locks} wrong={e3_locks}");
    assert!(e2_locks >= 60, "expected >= 60 locked E2 hops, got {e2_locks}");
    assert_eq!(e3_locks, 0, "missing-fundamental E2 locked on wrong pitch ({e3_locks} hops)");
}

#[test]
fn benchmark_1e_treble_acoustic_stress() {
    let base_targets = tuning::frequencies(tuning::GUITAR, 440.0);
    let e4 = base_targets[5];
    let gate = 0.0018_f32;

    for sr in [44_100.0_f64, 48_000.0_f64] {
        // 1. Quiet decay tail down to 1.1x noise_gate (sustain hysteresis stays locked, < 1.0c).
        {
            let dur_s = 1.6;
            let n = (sr * dur_s).round() as usize;
            let mut samples = Vec::with_capacity(n);
            for i in 0..n {
                let t = i as f64 / sr;
                let amp = (0.045 * (-t / 0.50).exp()).max(f64::from(gate) * 1.1 * std::f64::consts::SQRT_2);
                let x = amp * (TAU * e4 * t).sin() + amp * 0.28 * (TAU * 2.0 * e4 * t).sin();
                samples.push(x as f32);
            }
            let mut fe = PcmFrontend::new(sr);
            fe.set_targets(&base_targets);
            let mut tr = Tracker::new(0.0012);
            let mut meter = meter_10ms();
            let mut quiet_locked = 0usize;
            let mut quiet_errs = Vec::new();
            let mut drops_in_quiet = 0usize;
            let mut was_locked = false;
            fe.push_samples(&samples, |f| {
                let in_tail = f.rms <= f64::from(gate) * 1.8 && f.rms >= f64::from(gate) * 1.05;
                let d = tr.process_analyzed(f, base_targets, None, 3.0, gate, false, |_| false);
                if let Decision::Locked { index, hz, acquired, .. } = d {
                    let c = 1200.0 * (hz / e4).log2();
                    let _ = meter.update(MeterInput {
                        raw_cents: c,
                        instant_cents: c,
                        rms: f.rms,
                        tolerance_cents: 3.0,
                        noise_gate_rms: gate,
                        confidence: tr.measurement.map_or(0.0, |m| m.confidence),
                        harmonic_fit: tr.measurement.map_or(0.0, |m| m.harmonic_fit),
                        string_index: Some(index),
                        string_count: 6,
                        chromatic_midi: None,
                        acquired,
                    });
                    assert_eq!(index, 5, "1E decay sr={sr}: mis-locked onto string {index}");
                    if in_tail {
                        quiet_locked += 1;
                        quiet_errs.push(c.abs());
                    }
                    was_locked = true;
                } else if in_tail && was_locked {
                    drops_in_quiet += 1;
                }
            });
            let tail_rmse = rmse(&quiet_errs);
            eprintln!("1E quiet_tail sr={sr}: locked={quiet_locked} drops={drops_in_quiet} rmse={tail_rmse:.4}c");
            assert!(quiet_locked >= 15, "1E quiet_tail sr={sr}: locked={quiet_locked} < 15");
            assert_eq!(drops_in_quiet, 0, "1E quiet_tail sr={sr}: premature dropouts={drops_in_quiet}");
            assert!(tail_rmse < 1.0, "1E quiet_tail sr={sr}: rmse={tail_rmse:.4}c >= 1.0c");
        }

        // 2. Fast pick attack (+10c -> 0c) + decay: zero premature green before settling.
        {
            let samples = synth_hard_pluck(sr, e4, 10.0, 0.16, 1.2);
            let mut fe = PcmFrontend::new(sr);
            fe.set_targets(&base_targets);
            let mut tr = Tracker::new(0.0012);
            let mut meter = meter_10ms();
            let mut hop_idx = 0usize;
            let mut premature = 0usize;
            let mut green_seen = false;
            fe.push_samples(&samples, |f| {
                let t_ms = hop_idx as f64 * (HOP_DT_US as f64 / 1000.0);
                hop_idx += 1;
                meter.tick_hop();
                if let Decision::Locked { index, hz, acquired, .. } =
                    tr.process_analyzed(f, base_targets, None, 3.0, gate, false, |_| false)
                {
                    let c = 1200.0 * (hz / e4).log2();
                    let r = meter.update(MeterInput {
                        raw_cents: c,
                        instant_cents: c,
                        rms: f.rms,
                        tolerance_cents: 3.0,
                        noise_gate_rms: gate,
                        confidence: tr.measurement.map_or(0.0, |m| m.confidence),
                        harmonic_fit: tr.measurement.map_or(0.0, |m| m.harmonic_fit),
                        string_index: Some(index),
                        string_count: 6,
                        chromatic_midi: None,
                        acquired,
                    });
                    if r.in_tune_confirmed {
                        green_seen = true;
                        let true_c = 10.0 * (-(t_ms / 1000.0) / 0.16).exp();
                        if true_c > 3.6 {
                            premature += 1;
                        }
                    }
                }
            });
            assert!(green_seen, "1E attack sr={sr}: never confirmed green after settling");
            assert_eq!(premature, 0, "1E attack sr={sr}: premature green hops={premature}");
        }

        // 3. Capo 1..=5 (F4..A4 = 349.23..440.00 Hz).
        for capo in 1..=5u8 {
            let scale = 2.0_f64.powf(f64::from(capo) / 12.0);
            let shifted: [f64; 6] = core::array::from_fn(|i| base_targets[i] * scale);
            let target_1e = shifted[5];
            let samples = synth_tone(sr, 0.8, &[(target_1e, 0.18), (target_1e * 2.0, 0.08)]);
            let mut fe = PcmFrontend::new(sr);
            fe.set_targets(&shifted);
            let mut tr = Tracker::new(0.0012);
            let mut errs = Vec::new();
            let mut wrong = 0usize;
            fe.push_samples(&samples, |f| {
                if let Decision::Locked { index, hz, .. } =
                    tr.process_analyzed(f, shifted, None, 3.0, gate, false, |_| false)
                {
                    if index == 5 {
                        errs.push(1200.0 * (hz / target_1e).log2());
                    } else {
                        wrong += 1;
                    }
                }
            });
            let e = rmse(&errs);
            assert!(errs.len() >= 40, "1E capo={capo} sr={sr}: too few locks {}", errs.len());
            assert_eq!(wrong, 0, "1E capo={capo} sr={sr}: wrong string locks {wrong}");
            assert!(e < 0.5, "1E capo={capo} sr={sr}: rmse={e:.4}c >= 0.5c");
        }

        // 4. Extreme detune (-150c and +150c), zero wrong-string or octave error.
        for detune in [-150.0_f64, 150.0_f64] {
            let f_1e = e4 * 2.0_f64.powf(detune / 1200.0);
            let samples = synth_tone(sr, 0.9, &[(f_1e, 0.18), (f_1e * 2.0, 0.09)]);
            let mut fe = PcmFrontend::new(sr);
            fe.set_targets(&base_targets);
            let mut tr = Tracker::new(0.0012);
            let mut errs = Vec::new();
            let mut wrong = 0usize;
            fe.push_samples(&samples, |f| {
                if let Decision::Locked { index, hz, .. } =
                    tr.process_analyzed(f, base_targets, None, 3.0, gate, false, |_| false)
                {
                    if index == 5 {
                        errs.push(1200.0 * (hz / f_1e).log2());
                    } else {
                        wrong += 1;
                    }
                }
            });
            let e = rmse(&errs);
            assert!(errs.len() >= 40, "1E detune={detune} sr={sr}: too few locks {}", errs.len());
            assert_eq!(wrong, 0, "1E detune={detune} sr={sr}: wrong locks {wrong}");
            assert!(e < 1.0, "1E detune={detune} sr={sr}: rmse={e:.4}c >= 1.0c");
        }

        // 5. 1E plucked over ringing 6E (E2) / 5A (A2) sympathetic bleed.
        {
            let e2 = base_targets[0];
            let a2 = base_targets[1];
            let samples = synth_tone(
                sr,
                0.9,
                &[
                    (e4, 0.16),
                    (e4 * 2.0, 0.07),
                    (e2, 0.015),
                    (e2 * 4.0, 0.010),
                    (a2, 0.012),
                ],
            );
            let mut fe = PcmFrontend::new(sr);
            fe.set_targets(&base_targets);
            let mut tr = Tracker::new(0.0012);
            let mut errs = Vec::new();
            let mut wrong = 0usize;
            fe.push_samples(&samples, |f| {
                if let Decision::Locked { index, hz, .. } =
                    tr.process_analyzed(f, base_targets, None, 3.0, gate, false, |_| false)
                {
                    if index == 5 {
                        errs.push(1200.0 * (hz / e4).log2());
                    } else {
                        wrong += 1;
                    }
                }
            });
            let e = rmse(&errs);
            assert!(errs.len() >= 40, "1E bleed sr={sr}: too few locks {}", errs.len());
            assert_eq!(wrong, 0, "1E bleed sr={sr}: mis-locked onto bass bleed ({wrong} hops)");
            assert!(e < 1.0, "1E bleed sr={sr}: rmse={e:.4}c >= 1.0c");
        }
    }
}
