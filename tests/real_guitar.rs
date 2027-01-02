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
    time_sec: f64,
    rms: f64,
    state: &'static str,
    string_num: Option<usize>,
    detected_hz: f64,
    raw_cents: f64,
    instant_cents: f64,
    display_cents: f64,
    spread_cents: f64,
    in_tune_confirmed: bool,
    decay_frozen: bool,
    held_from_id: bool,
    chime_triggered: bool,
    tuned_mask: u16,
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
    let mut hop_idx = 0usize;

    fe.push_samples(&samples, |frame| {
        let time_sec = (hop_idx as f64) * (hop_dt_us as f64 / 1_000_000.0);
        hop_idx += 1;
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
                time_sec,
                rms: frame.rms,
                state: "silent",
                string_num: None,
                detected_hz: 0.0,
                raw_cents: 0.0,
                instant_cents: 0.0,
                display_cents: 0.0,
                spread_cents: 0.0,
                in_tune_confirmed: false,
                decay_frozen: false,
                held_from_id: false,
                chime_triggered: false,
                tuned_mask: meter.tuned_mask(),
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
                    time_sec,
                    rms: frame.rms,
                    state: "locked",
                    string_num: Some(6 - index),
                    detected_hz: adj_hz,
                    raw_cents: cents,
                    instant_cents,
                    display_cents: m.display_cents,
                    spread_cents: m.spread_cents,
                    in_tune_confirmed: m.in_tune_confirmed,
                    decay_frozen: m.decay_frozen,
                    held_from_id: false,
                    chime_triggered: m.chime_triggered,
                    tuned_mask: m.tuned_mask,
                    acquired: acquired || switched,
                    confidence,
                    harmonic_fit,
                });
            }
            Decision::Identifying => {
                if let Some(m) = meter.on_identifying_with_rms(frame.rms) {
                    out.push(HopRecord {
                        time_sec,
                        rms: frame.rms,
                        state: "locked",
                        string_num: held_idx.map(|i| 6 - i),
                        detected_hz: 0.0,
                        raw_cents: 0.0,
                        instant_cents: 0.0,
                        display_cents: m.display_cents,
                        spread_cents: m.spread_cents,
                        in_tune_confirmed: m.in_tune_confirmed,
                        decay_frozen: m.decay_frozen,
                        held_from_id: true,
                        chime_triggered: m.chime_triggered,
                        tuned_mask: m.tuned_mask,
                        acquired: false,
                        confidence: 0.0,
                        harmonic_fit: 0.0,
                    });
                } else {
                    stiffness.reset();
                    held_idx = None;
                    lock_hold_us = 0;
                    out.push(HopRecord {
                        time_sec,
                        rms: frame.rms,
                        state: "identifying",
                        string_num: None,
                        detected_hz: 0.0,
                        raw_cents: 0.0,
                        instant_cents: 0.0,
                        display_cents: 0.0,
                        spread_cents: 0.0,
                        in_tune_confirmed: false,
                        decay_frozen: false,
                        held_from_id: false,
                        chime_triggered: false,
                        tuned_mask: meter.tuned_mask(),
                        acquired: false,
                        confidence: 0.0,
                        harmonic_fit: 0.0,
                    });
                }
            }
            Decision::Noise => {
                meter.clear_lock();
                stiffness.reset();
                held_idx = None;
                lock_hold_us = 0;
                out.push(HopRecord {
                    time_sec,
                    rms: frame.rms,
                    state: "noise",
                    string_num: None,
                    detected_hz: 0.0,
                    raw_cents: 0.0,
                    instant_cents: 0.0,
                    display_cents: 0.0,
                    spread_cents: 0.0,
                    in_tune_confirmed: false,
                    decay_frozen: false,
                    held_from_id: false,
                    chime_triggered: false,
                    tuned_mask: meter.tuned_mask(),
                    acquired: false,
                    confidence: 0.0,
                    harmonic_fit: 0.0,
                });
            }
            other => {
                meter.clear_lock();
                stiffness.reset();
                held_idx = None;
                lock_hold_us = 0;
                out.push(HopRecord {
                    time_sec,
                    rms: frame.rms,
                    state: if matches!(other, Decision::Muted) {
                        "muted"
                    } else {
                        "inactive"
                    },
                    string_num: None,
                    detected_hz: 0.0,
                    raw_cents: 0.0,
                    instant_cents: 0.0,
                    display_cents: 0.0,
                    spread_cents: 0.0,
                    in_tune_confirmed: false,
                    decay_frozen: false,
                    held_from_id: false,
                    chime_triggered: false,
                    tuned_mask: meter.tuned_mask(),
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
    locked_hops: usize,
    conf: usize,
    frozen: usize,
    same_drops: usize,
    noise_hops: usize,
    chimes: usize,
    tuned_mask_regressions: usize,
    pegged_pct: f64,
    max_same_jump: f64,
    max_jump_at: (f64, usize, f64, f64),
    s6_flat_wrong_string: usize,
    s1_locked_hops: usize,
    s1_bad_conf: usize,
    s1_frz_unconf: usize,
    s1_max_jump: f64,
    s1_wrong_octave: usize,
    s1_chimes: usize,
    s1_chime_ok: bool,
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
    let mut prev_rms: f64 = 0.0;
    let mut prev_mask: u16 = 0;
    let mut prev_dir = 0i8;
    let mut pegged_hops = 0usize;

    for h in hops {
        assert!(
            h.spread_cents.is_finite() && (0.0..=25.0).contains(&h.spread_cents),
            "{name} tol={tol}: invalid spread_cents={}",
            h.spread_cents
        );
        if h.state == "noise" {
            m.noise_hops += 1;
        }
        if h.state == "muted" {
            m.muted += 1;
        }
        let cleared = prev_mask & !h.tuned_mask;
        if cleared != 0 {
            m.tuned_mask_regressions += cleared.count_ones() as usize;
        }
        prev_mask = h.tuned_mask;
        if h.chime_triggered {
            m.chimes += 1;
        }

        if h.state == "locked" {
            m.locked_hops += 1;
            if h.raw_cents.abs() > 50.0 {
                pegged_hops += 1;
            }
            if name == "ce82"
                && (1.5..=2.5).contains(&h.time_sec)
                && h.string_num.is_some_and(|s| s != 6)
            {
                m.s6_flat_wrong_string += 1;
            }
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
            if h.string_num == Some(1) {
                m.s1_locked_hops += 1;
                if h.in_tune_confirmed && h.display_cents.abs() > tol + 0.61 {
                    m.s1_bad_conf += 1;
                }
                if h.decay_frozen && !h.in_tune_confirmed {
                    m.s1_frz_unconf += 1;
                }
                if !h.held_from_id && !(220.0..=480.0).contains(&h.detected_hz) {
                    m.s1_wrong_octave += 1;
                }
                if h.chime_triggered {
                    m.s1_chimes += 1;
                    m.s1_chime_ok = true;
                }
            }
            spreads.push(h.spread_cents);
            if prev_str == h.string_num && !h.decay_frozen {
                if let Some(pd) = prev_disp {
                    let d = h.display_cents - pd;
                    let rising_onset = prev_rms > 0.0 && h.rms > prev_rms * 1.35;
                    if !rising_onset && !h.held_from_id && d.abs() > m.max_same_jump {
                        m.max_same_jump = d.abs();
                        m.max_jump_at = (
                            h.time_sec,
                            h.string_num.unwrap_or(0),
                            pd,
                            h.display_cents,
                        );
                    }
                    if h.string_num == Some(1)
                        && !rising_onset
                        && !h.held_from_id
                        && d.abs() > m.s1_max_jump
                    {
                        m.s1_max_jump = d.abs();
                    }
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
            prev_rms = h.rms;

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
            prev_rms = 0.0;
            prev_dir = 0;
            if h.state == "identifying" && prev_state == "locked" {
                in_id_from_lock = true;
            } else if h.state == "silent" || h.state == "inactive" || h.state == "noise" {
                in_id_from_lock = false;
            }
        }
        prev_state = h.state;
    }

    deltas.sort_by(f64::total_cmp);
    raw_deltas.sort_by(f64::total_cmp);
    spreads.sort_by(f64::total_cmp);
    m.pegged_pct = if m.locked_hops > 0 {
        100.0 * pegged_hops as f64 / m.locked_hops as f64
    } else {
        0.0
    };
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

    if std::env::var_os("CHORDA_STIFFNESS_AB").is_some() {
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
    }

    let diag_only = std::env::var_os("CHORDA_DIAG_ONLY").is_some();
    eprintln!(
        "=== Corpus Invariants (default StiffnessEstimator={}) ===",
        StiffnessEstimator::DEFAULT_ENABLED
    );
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
                "real_guitar {name} tol={tol}: conf={} frozen={} same_drops={} noise={} chimes={} tm_reg={} pegged={:.1}% s6_wrong={} max_jump={:.2}c@{:.2}s(S{} {:.1}->{:.1}) s1=(hops={} bad={} frz_u={} oct={} jump={:.2}c chime={} ok={}) bad={} frz_unconf={} muted={} acq={} scrape={:.1}% (either_low={}/{}, {:.1}%) | d_p50={:.3} d_p95={:.3} d_p99={:.3} raw_p95={:.3} raw_p99={:.3} rev={} rev_unc={} sp_p50={:.2} sp_p95={:.2}",
                m.conf,
                m.frozen,
                m.same_drops,
                m.noise_hops,
                m.chimes,
                m.tuned_mask_regressions,
                m.pegged_pct,
                m.s6_flat_wrong_string,
                m.max_same_jump,
                m.max_jump_at.0,
                m.max_jump_at.1,
                m.max_jump_at.2,
                m.max_jump_at.3,
                m.s1_locked_hops,
                m.s1_bad_conf,
                m.s1_frz_unconf,
                m.s1_wrong_octave,
                m.s1_max_jump,
                m.s1_chimes,
                m.s1_chime_ok,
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
            if diag_only {
                continue;
            }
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
            assert!(
                m.max_same_jump < 25.0,
                "{name} tol={tol}: max_same_string_display_jump_cents={:.2} >= 25.0 at {:?}",
                m.max_same_jump,
                m.max_jump_at
            );
            if name == "ce82" {
                assert_eq!(
                    m.s6_flat_wrong_string, 0,
                    "ce82 tol={tol}: 1.5..2.5s s6_flat_wrong_string={}",
                    m.s6_flat_wrong_string
                );
            }
            if name == "20a5" {
                assert!(
                    m.same_drops <= 26,
                    "20a5 tol={tol}: same_drops={} > 26",
                    m.same_drops
                );
                assert!(
                    m.noise_hops <= 80,
                    "20a5 tol={tol}: noise_hops={} > 80",
                    m.noise_hops
                );
                assert!(
                    m.chimes <= 8,
                    "20a5 tol={tol}: chimes={} > 8",
                    m.chimes
                );
                assert_eq!(
                    m.tuned_mask_regressions, 0,
                    "20a5 tol={tol}: tuned_mask_regressions={}",
                    m.tuned_mask_regressions
                );
            }
            if name == "ce82" || name == "336b" || name == "20a5" {
                let min_s1_hops = match name {
                    "ce82" => 500,
                    "336b" => 1000,
                    "20a5" => 150,
                    _ => 0,
                };
                assert!(
                    m.s1_locked_hops >= min_s1_hops,
                    "{name} tol={tol}: s1_locked_hops={} < {min_s1_hops}",
                    m.s1_locked_hops
                );
                assert_eq!(
                    m.s1_bad_conf, 0,
                    "{name} tol={tol}: s1_bad_conf={}",
                    m.s1_bad_conf
                );
                assert_eq!(
                    m.s1_frz_unconf, 0,
                    "{name} tol={tol}: s1_frz_unconf={}",
                    m.s1_frz_unconf
                );
                assert_eq!(
                    m.s1_wrong_octave, 0,
                    "{name} tol={tol}: s1_wrong_octave={}",
                    m.s1_wrong_octave
                );
                assert!(
                    m.s1_max_jump < 25.0,
                    "{name} tol={tol}: s1_max_jump={:.2} >= 25.0",
                    m.s1_max_jump
                );
                if name == "ce82" || name == "336b" {
                    assert!(
                        m.s1_chime_ok,
                        "{name} tol={tol}: expected 1E (S1) chime/latch in WAV"
                    );
                }
                assert_eq!(
                    m.tuned_mask_regressions, 0,
                    "{name} tol={tol}: tuned_mask_regressions={}",
                    m.tuned_mask_regressions
                );
            }
            if name == "031f" {
                assert!(
                    m.pegged_pct <= 18.0,
                    "{name} tol={tol}: pegged_pct={:.2}% > 18.0%",
                    m.pegged_pct
                );
                // Raw 8192-pt Hann DFT confirms S4 (D3) genuinely rings +5.6..+10.0c sharp
                // across 3 plucks (80.15..86.75s) before being tuned back to +1.2..+1.7c at 88.2s.
                assert!(
                    m.tuned_mask_regressions <= 1,
                    "031f tol={tol}: tuned_mask_regressions={} > 1",
                    m.tuned_mask_regressions
                );
            }
            if name == "336b" {
                assert!(
                    m.pegged_pct <= 28.0,
                    "{name} tol={tol}: pegged_pct={:.2}% > 28.0%",
                    m.pegged_pct
                );
            }
        }
    }

    if !ran_any {
        eprintln!("CHORDA_REAL_WAV_DIR recordings absent; skipping real_guitar corpus gate.");
    }
}
