//! Real-acoustic-guitar corpus regression gate directly inside `chorda`.
//! Replays real recordings through `PcmFrontend` (Phase Vocoder 10 ms hop,
//! adaptive 50/60 Hz notches, DC/HPF, MPM) + `Tracker` + `DisplayMeter`.
//! Requires `CHORDA_REAL_WAV_DIR` env var; skips cleanly if unset.

use chorda::{
    frontend::PcmFrontend,
    harmonics::StiffnessEstimator,
    meter::{DisplayMeter, MeterConfig, MeterInput},
    tuning, Decision, Tracker,
};
use std::{
    fs,
    path::{Path, PathBuf},
};

fn load_wav_mono(path: &Path) -> Option<(f64, Vec<f32>)> {
    let bytes = fs::read(path).ok()?;
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return None;
    }
    let ch = u16::from_le_bytes([bytes[22], bytes[23]]) as usize;
    let sr = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]) as f64;
    let bits = u16::from_le_bytes([bytes[34], bytes[35]]) as usize;
    if ch == 0 || (bits != 16 && bits != 32) {
        return None;
    }
    let mut off = 12usize;
    while off + 8 <= bytes.len() {
        let id = &bytes[off..off + 4];
        let sz = u32::from_le_bytes([bytes[off + 4], bytes[off + 5], bytes[off + 6], bytes[off + 7]])
            as usize;
        if id == b"data" {
            let end = (off + 8 + sz).min(bytes.len());
            let step = ch * (bits / 8);
            let count = (end - (off + 8)) / step;
            let mut out = Vec::with_capacity(count);
            for i in 0..count {
                let p = off + 8 + i * step;
                let s = if bits == 16 {
                    i16::from_le_bytes([bytes[p], bytes[p + 1]]) as f32 / 32768.0
                } else {
                    f32::from_le_bytes([bytes[p], bytes[p + 1], bytes[p + 2], bytes[p + 3]])
                };
                out.push(s);
            }
            return Some((sr, out));
        }
        off += 8 + sz;
    }
    None
}

struct HopRecord {
    state: &'static str,
    string_num: Option<usize>,
    instant_cents: f64,
    display_cents: f64,
    spread_cents: f64,
    in_tune_confirmed: bool,
    decay_frozen: bool,
    acquired: bool,
    confidence: f32,
    harmonic_fit: f32,
}

fn replay_recording(
    path: &Path,
    tol: f64,
    gate: f32,
    stiffness_on: bool,
) -> Option<Vec<HopRecord>> {
    let (sr, samples) = load_wav_mono(path)?;
    let targets = tuning::frequencies(tuning::GUITAR, 440.0);

    let mut fe = PcmFrontend::new(sr);
    fe.set_targets(&targets);
    let mut tracker = Tracker::new(0.0012);
    let mut meter = DisplayMeter::new(MeterConfig {
        hop_dt_us: fe.hop_dt_us(),
        ..Default::default()
    });
    let mut stiffness = StiffnessEstimator::new();
    stiffness.set_enabled(stiffness_on);

    let mut held_idx: Option<usize> = None;
    let mut lock_hold_us = 0u64;
    let mut out = Vec::new();
    let hop_dt_us = fe.hop_dt_us();

    fe.push_samples(&samples, |frame| {
        meter.tick_hop();
        let eff_gate = if meter.has_active_lock() {
            f64::from(gate) * 0.50
        } else {
            f64::from(gate)
        };
        if frame.rms < eff_gate {
            tracker.release();
            meter.clear_lock();
            stiffness.reset();
            held_idx = None;
            lock_hold_us = 0;
            out.push(HopRecord {
                state: "silent",
                string_num: None,
                instant_cents: 0.0,
                display_cents: 0.0,
                spread_cents: 0.0,
                in_tune_confirmed: false,
                decay_frozen: false,
                acquired: false,
                confidence: 0.0,
                harmonic_fit: 0.0,
            });
            return;
        }

        let dec = tracker.process_analyzed(frame, targets, None, tol, gate, false, |_| false);
        match dec {
            Decision::Locked {
                index,
                hz,
                cents: _,
                direction: _,
                acquired,
            } => {
                if acquired || held_idx.is_none() {
                    lock_hold_us = 0;
                    stiffness.reset();
                }
                let min_bin = (52.0 / frame.bin_hz).ceil().max(3.0) as usize;
                let can_update = meter.has_active_lock()
                    && !acquired
                    && lock_hold_us >= 100_000
                    && (!stiffness.is_valid() || lock_hold_us <= 450_000);
                let sf = stiffness.destretch_pv(
                    &frame.power,
                    Some(&frame.inst_hz),
                    frame.bin_hz,
                    hz,
                    min_bin,
                    can_update,
                    false,
                );
                let adj_hz = hz * sf;
                let cents = 1200.0 * (adj_hz / targets[index]).log2();
                let meas = tracker.measurement;
                let instant_cents = meas
                    .map(|m| 1200.0 * ((m.hz * sf) / targets[index]).log2())
                    .unwrap_or(cents);
                let switched = held_idx.is_some() && held_idx != Some(index);
                lock_hold_us = lock_hold_us.saturating_add(hop_dt_us);
                let confidence = meas.map_or(0.0, |m| m.confidence);
                let harmonic_fit = meas.map_or(0.0, |m| m.harmonic_fit);
                let m = meter.update(MeterInput {
                    raw_cents: cents,
                    instant_cents,
                    rms: frame.rms,
                    tolerance_cents: tol,
                    noise_gate_rms: gate,
                    confidence,
                    harmonic_fit,
                    string_index: Some(index),
                    string_count: 6,
                    chromatic_midi: None,
                    acquired: acquired || switched,
                });
                held_idx = Some(index);
                out.push(HopRecord {
                    state: "locked",
                    string_num: Some(6 - index),
                    instant_cents,
                    display_cents: m.display_cents,
                    spread_cents: m.spread_cents,
                    in_tune_confirmed: m.in_tune_confirmed,
                    decay_frozen: m.decay_frozen,
                    acquired: acquired || switched,
                    confidence,
                    harmonic_fit,
                });
            }
            Decision::Identifying => {
                if let Some(m) = meter.on_identifying() {
                    out.push(HopRecord {
                        state: "locked",
                        string_num: held_idx.map(|i| 6 - i),
                        instant_cents: 0.0,
                        display_cents: m.display_cents,
                        spread_cents: m.spread_cents,
                        in_tune_confirmed: m.in_tune_confirmed,
                        decay_frozen: m.decay_frozen,
                        acquired: false,
                        confidence: 0.0,
                        harmonic_fit: 0.0,
                    });
                } else {
                    stiffness.reset();
                    held_idx = None;
                    lock_hold_us = 0;
                    out.push(HopRecord {
                        state: "identifying",
                        string_num: None,
                        instant_cents: 0.0,
                        display_cents: 0.0,
                        spread_cents: 0.0,
                        in_tune_confirmed: false,
                        decay_frozen: false,
                        acquired: false,
                        confidence: 0.0,
                        harmonic_fit: 0.0,
                    });
                }
            }
            _ => {
                meter.clear_lock();
                stiffness.reset();
                held_idx = None;
                lock_hold_us = 0;
                out.push(HopRecord {
                    state: "inactive",
                    string_num: None,
                    instant_cents: 0.0,
                    display_cents: 0.0,
                    spread_cents: 0.0,
                    in_tune_confirmed: false,
                    decay_frozen: false,
                    acquired: false,
                    confidence: 0.0,
                    harmonic_fit: 0.0,
                });
            }
        }
    });
    Some(out)
}

#[derive(Default)]
struct Metrics {
    conf: usize,
    frozen: usize,
    same_drops: usize,
    bad_conf: usize,
    frz_unconf: usize,
    muted: usize,
    total_acq: usize,
    scrape_acq: usize,
    low_conf_or_fit: usize,
    d_p50: f64,
    d_p95: f64,
    d_p99: f64,
    raw_d_p95: f64,
    raw_d_p99: f64,
    rev: usize,
    rev_unconf: usize,
    sp_p50: f64,
    sp_p95: f64,
}

fn pct(xs: &[f64], p: f64) -> f64 {
    if xs.is_empty() {
        0.0
    } else {
        xs[((xs.len() - 1) as f64 * p).floor() as usize]
    }
}

fn summarize(hops: &[HopRecord], tol: f64, name: &str) -> Metrics {
    let mut m = Metrics::default();
    let mut prev_state = "";
    let mut last_locked = None;
    let mut in_id_from_lock = false;

    let mut deltas = Vec::new();
    let mut raw_deltas = Vec::new();
    let mut spreads = Vec::new();
    let mut prev_str = None;
    let mut prev_disp: Option<f64> = None;
    let mut prev_raw: Option<f64> = None;
    let mut prev_dir = 0i8;

    for h in hops {
        assert!(
            h.spread_cents.is_finite() && (0.0..=25.0).contains(&h.spread_cents),
            "{name} tol={tol}: invalid spread_cents={}",
            h.spread_cents
        );
        if h.state == "locked" {
            if h.acquired {
                m.total_acq += 1;
                if h.confidence < 0.25 && h.harmonic_fit < 0.35 {
                    m.scrape_acq += 1;
                }
                if h.confidence < 0.25 || h.harmonic_fit < 0.35 {
                    m.low_conf_or_fit += 1;
                }
            }
            if in_id_from_lock {
                if last_locked == h.string_num {
                    m.same_drops += 1;
                }
                in_id_from_lock = false;
            }
            last_locked = h.string_num;
            if h.in_tune_confirmed {
                m.conf += 1;
                if h.display_cents.abs() > tol + 0.61 {
                    m.bad_conf += 1;
                }
            }
            spreads.push(h.spread_cents);
            if prev_str == h.string_num && !h.decay_frozen {
                if let Some(pd) = prev_disp {
                    let d = h.display_cents - pd;
                    deltas.push(d.abs());
                    if d.abs() >= 0.15 {
                        let dir = if d > 0.0 { 1 } else { -1 };
                        if prev_dir != 0 && dir != prev_dir {
                            m.rev += 1;
                            if !h.in_tune_confirmed {
                                m.rev_unconf += 1;
                            }
                        }
                        prev_dir = dir;
                    }
                }
                if let Some(pr) = prev_raw {
                    if h.instant_cents != 0.0 && pr != 0.0 {
                        raw_deltas.push((h.instant_cents - pr).abs());
                    }
                }
            } else {
                prev_dir = 0;
            }
            prev_str = h.string_num;
            prev_disp = Some(h.display_cents);
            prev_raw = (h.instant_cents != 0.0).then_some(h.instant_cents);

            if h.decay_frozen {
                m.frozen += 1;
                if !h.in_tune_confirmed {
                    m.frz_unconf += 1;
                }
            }
        } else {
            prev_str = None;
            prev_disp = None;
            prev_raw = None;
            prev_dir = 0;
            if h.state == "identifying" && prev_state == "locked" {
                in_id_from_lock = true;
            } else if h.state == "silent" || h.state == "inactive" {
                in_id_from_lock = false;
            }
        }
        prev_state = h.state;
    }

    deltas.sort_by(f64::total_cmp);
    raw_deltas.sort_by(f64::total_cmp);
    spreads.sort_by(f64::total_cmp);
    m.d_p50 = pct(&deltas, 0.50);
    m.d_p95 = pct(&deltas, 0.95);
    m.d_p99 = pct(&deltas, 0.99);
    m.raw_d_p95 = pct(&raw_deltas, 0.95);
    m.raw_d_p99 = pct(&raw_deltas, 0.99);
    m.sp_p50 = pct(&spreads, 0.50);
    m.sp_p95 = pct(&spreads, 0.95);
    m
}

#[test]
fn real_guitar_corpus_invariants() {
    let Some(base_os) = std::env::var_os("CHORDA_REAL_WAV_DIR") else {
        eprintln!("CHORDA_REAL_WAV_DIR unset; skipping real_guitar corpus gate.");
        return;
    };
    let base = PathBuf::from(base_os);
    let cases = [
        ("20a5", base.join("20270102-105742-20a5/audio.wav")),
        ("336b", base.join("20270102-095027-336b/audio.wav")),
        ("031f", base.join("20270102-083748-031f/audio.wav")),
        ("ce82", base.join("20270101-203413-ce82/audio.wav")),
    ];

    eprintln!("=== Stiffness A/B (raw |delta_cents| p95/p99, tol=3.0) ===");
    for (name, path) in &cases {
        if !path.exists() {
            continue;
        }
        let off = summarize(&replay_recording(path, 3.0, 0.0018, false).unwrap(), 3.0, name);
        let on = summarize(&replay_recording(path, 3.0, 0.0018, true).unwrap(), 3.0, name);
        eprintln!(
            "  {name}: OFF raw_p95={:.3} raw_p99={:.3} | ON raw_p95={:.3} raw_p99={:.3}",
            off.raw_d_p95, off.raw_d_p99, on.raw_d_p95, on.raw_d_p99
        );
    }

    eprintln!("=== Corpus Invariants (default StiffnessEstimator={}) ===", StiffnessEstimator::DEFAULT_ENABLED);
    let mut ran_any = false;
    for (name, path) in cases {
        if !path.exists() {
            continue;
        }
        ran_any = true;
        for tol in [3.0, 2.0] {
            let hops = replay_recording(&path, tol, 0.0018, StiffnessEstimator::DEFAULT_ENABLED)
                .expect("valid wav");
            let m = summarize(&hops, tol, name);
            let scrape_pct = if m.total_acq > 0 {
                100.0 * m.scrape_acq as f64 / m.total_acq as f64
            } else {
                0.0
            };
            let either_pct = if m.total_acq > 0 {
                100.0 * m.low_conf_or_fit as f64 / m.total_acq as f64
            } else {
                0.0
            };
            eprintln!(
                "real_guitar {name} tol={tol}: conf={} frozen={} same_drops={} bad={} frz_unconf={} muted={} acq={} scrape={:.1}% (either_low={}/{}, {:.1}%) | d_p50={:.3} d_p95={:.3} d_p99={:.3} raw_p95={:.3} raw_p99={:.3} rev={} rev_unc={} sp_p50={:.2} sp_p95={:.2}",
                m.conf,
                m.frozen,
                m.same_drops,
                m.bad_conf,
                m.frz_unconf,
                m.muted,
                m.total_acq,
                scrape_pct,
                m.low_conf_or_fit,
                m.total_acq,
                either_pct,
                m.d_p50,
                m.d_p95,
                m.d_p99,
                m.raw_d_p95,
                m.raw_d_p99,
                m.rev,
                m.rev_unconf,
                m.sp_p50,
                m.sp_p95,
            );
            assert_eq!(m.bad_conf, 0, "{name} tol={tol}: bad confirmed");
            assert_eq!(m.frz_unconf, 0, "{name} tol={tol}: frozen while unconfirmed");
            assert_eq!(m.muted, 0, "{name} tol={tol}: unexpected muted");
            assert!(
                scrape_pct < 5.0,
                "{name} tol={tol}: scrape_acq={scrape_pct:.2}% >= 5%"
            );
            assert!(
                m.d_p95 < 5.0,
                "{name} tol={tol}: unbounded display jump d_p95={:.3}",
                m.d_p95
            );
        }
    }

    if !ran_any {
        eprintln!("CHORDA_REAL_WAV_DIR recordings absent; skipping real_guitar corpus gate.");
    }
}
