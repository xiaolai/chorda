//! Real-acoustic-guitar corpus regression gate directly inside `chorda`.
//! Replays real 48 kHz recordings (weak-H1/dominant-H5 new guitar, body-coupled
//! H1 guitar, flat/sharp tuning sweeps, high-1E quiet sustain, midpoint glides)
//! through the exact 4096-Hann / 8192-FFT / 20 ms hop contract using stdlib only.

use chorda::{
    harmonics::{is_mains_hum, StiffnessEstimator},
    meter::{DisplayMeter, MeterInput},
    tuning, Decision, Hop, Tracker,
};
use std::{
    f64::consts::PI,
    fs,
    path::{Path, PathBuf},
};

const WINDOW_LEN: usize = 4096;
const FFT_LEN: usize = 8192;
const BINS: usize = 513;
const HOP_SEC: f64 = 0.02;
const DEFAULT_WAV_DIR: &str =
    "/Users/joker/.gemini/antigravity/brain/d38183a4-6c98-4863-87b8-8678f1fefb02/scratch/tuner-debug";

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

fn build_fft_tables(n: usize) -> (Vec<usize>, Vec<f64>, Vec<f64>) {
    let bits = n.trailing_zeros() as usize;
    let mut bit_rev = vec![0usize; n];
    for (i, slot) in bit_rev.iter_mut().enumerate() {
        let mut x = i;
        let mut r = 0usize;
        for _ in 0..bits {
            r = (r << 1) | (x & 1);
            x >>= 1;
        }
        *slot = r;
    }
    let mut tw_re = vec![0.0; n / 2];
    let mut tw_im = vec![0.0; n / 2];
    for k in 0..n / 2 {
        let ang = -2.0 * PI * k as f64 / n as f64;
        tw_re[k] = ang.cos();
        tw_im[k] = ang.sin();
    }
    (bit_rev, tw_re, tw_im)
}

fn radix2_fft(re: &mut [f64], im: &mut [f64], bit_rev: &[usize], tw_re: &[f64], tw_im: &[f64]) {
    let n = re.len();
    for (i, &j) in bit_rev.iter().enumerate().take(n) {
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut size = 2;
    while size <= n {
        let half = size / 2;
        let step = n / size;
        for i in (0..n).step_by(size) {
            for j in 0..half {
                let wr = tw_re[j * step];
                let wi = tw_im[j * step];
                let a = i + j;
                let b = a + half;
                let tr = re[b] * wr - im[b] * wi;
                let ti = re[b] * wi + im[b] * wr;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
        }
        size *= 2;
    }
}

struct HopRecord {
    ts: f64,
    state: &'static str,
    string_num: Option<usize>,
    display_cents: f64,
    spread_cents: f64,
    in_tune_confirmed: bool,
    decay_frozen: bool,
}

fn replay_recording(path: &Path, tol: f64, gate: f32) -> Option<Vec<HopRecord>> {
    let (sr, samples) = load_wav_mono(path)?;
    let hop_len = (sr * HOP_SEC).round() as usize;
    let bin_hz = sr / FFT_LEN as f64;
    let targets = tuning::frequencies(tuning::GUITAR, 440.0);

    let mut hann = vec![0.0; WINDOW_LEN];
    let mut w_sum = 0.0;
    for (i, slot) in hann.iter_mut().enumerate() {
        let w = 0.5 * (1.0 - (2.0 * PI * i as f64 / WINDOW_LEN as f64).cos());
        *slot = w;
        w_sum += w;
    }
    let power_scale = 4.0 / (w_sum * w_sum);
    let (bit_rev, tw_re, tw_im) = build_fft_tables(FFT_LEN);

    let mut tracker = Tracker::new(0.0012);
    let mut meter = DisplayMeter::default();
    let mut stiffness = StiffnessEstimator::new();
    let mut re = vec![0.0; FFT_LEN];
    let mut im = vec![0.0; FFT_LEN];
    let mut power = [0.0; BINS];
    let mut held_idx: Option<usize> = None;
    let mut lock_hold_us = 0u64;
    let mut out = Vec::new();

    let silent_psd = [0.0; BINS];
    let mut pos = 0usize;
    while pos + WINDOW_LEN <= samples.len() {
        let ts = (pos + WINDOW_LEN) as f64 / sr;
        let win = &samples[pos..pos + WINDOW_LEN];
        let mean = win.iter().map(|&x| x as f64).sum::<f64>() / WINDOW_LEN as f64;
        let mut sq = 0.0;
        for (i, &w) in hann.iter().enumerate() {
            let x = win[i] as f64 - mean;
            sq += x * x;
            re[i] = x * w;
        }
        re[WINDOW_LEN..].fill(0.0);
        im.fill(0.0);
        let rms = (sq / WINDOW_LEN as f64).sqrt();
        radix2_fft(&mut re, &mut im, &bit_rev, &tw_re, &tw_im);
        for k in 0..BINS {
            power[k] = (re[k] * re[k] + im[k] * im[k]) * power_scale;
        }

        meter.tick_hop();
        let eff_gate = if meter.has_active_lock() {
            f64::from(gate) * 0.50
        } else {
            f64::from(gate)
        };
        let gated_silent = rms < eff_gate;
        let mut hum = false;
        if !gated_silent {
            let mut dom_k = 0;
            let mut dom_p = 0.0;
            for (k, &p) in power.iter().enumerate().skip(3).take(BINS - 4) {
                if p > dom_p {
                    dom_p = p;
                    dom_k = k;
                }
            }
            if dom_k >= 3 {
                hum = is_mains_hum(&power, bin_hz, dom_k as f64 * bin_hz);
            }
        }
        let eff_psd = if gated_silent { &silent_psd } else { &power };
        let dec = if hum {
            tracker.release();
            Decision::Noise
        } else {
            tracker.process(
                Hop {
                    power: eff_psd,
                    bin_hz,
                    rms,
                    targets_hz: targets,
                    manual: None,
                    tolerance_cents: tol,
                    noise_gate_rms: gate,
                },
                |_| false,
            )
        };

        if gated_silent {
            tracker.release();
            meter.clear_lock();
            stiffness.reset();
            held_idx = None;
            lock_hold_us = 0;
            out.push(HopRecord {
                ts,
                state: "silent",
                string_num: None,
                display_cents: 0.0,
                spread_cents: 0.0,
                in_tune_confirmed: false,
                decay_frozen: false,
            });
            pos += hop_len;
            continue;
        }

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
                let min_bin = (52.0 / bin_hz).ceil().max(3.0) as usize;
                let can_update = meter.has_active_lock()
                    && !acquired
                    && lock_hold_us >= 100_000
                    && (!stiffness.is_valid() || lock_hold_us <= 450_000);
                let sf = stiffness.destretch(&power, bin_hz, hz, min_bin, can_update, false);
                let adj_hz = hz * sf;
                let cents = 1200.0 * (adj_hz / targets[index]).log2();
                let instant_cents = tracker
                    .measurement
                    .map(|m| 1200.0 * ((m.hz * sf) / targets[index]).log2())
                    .unwrap_or(cents);
                let switched = held_idx.is_some() && held_idx != Some(index);
                lock_hold_us = lock_hold_us.saturating_add(20_000);
                let m = meter.update(MeterInput {
                    raw_cents: cents,
                    instant_cents,
                    rms,
                    tolerance_cents: tol,
                    noise_gate_rms: gate,
                    string_index: Some(index),
                    string_count: 6,
                    chromatic_midi: None,
                    acquired: acquired || switched,
                });
                held_idx = Some(index);
                out.push(HopRecord {
                    ts,
                    state: "locked",
                    string_num: Some(6 - index),
                    display_cents: m.display_cents,
                    spread_cents: m.spread_cents,
                    in_tune_confirmed: m.in_tune_confirmed,
                    decay_frozen: m.decay_frozen,
                });
            }
            Decision::Identifying => {
                if let Some(m) = meter.on_identifying() {
                    out.push(HopRecord {
                        ts,
                        state: "locked",
                        string_num: held_idx.map(|i| 6 - i),
                        display_cents: m.display_cents,
                        spread_cents: m.spread_cents,
                        in_tune_confirmed: m.in_tune_confirmed,
                        decay_frozen: m.decay_frozen,
                    });
                } else {
                    stiffness.reset();
                    held_idx = None;
                    lock_hold_us = 0;
                    out.push(HopRecord {
                        ts,
                        state: "identifying",
                        string_num: None,
                        display_cents: 0.0,
                        spread_cents: 0.0,
                        in_tune_confirmed: false,
                        decay_frozen: false,
                    });
                }
            }
            _ => {
                meter.clear_lock();
                stiffness.reset();
                held_idx = None;
                lock_hold_us = 0;
                out.push(HopRecord {
                    ts,
                    state: "inactive",
                    string_num: None,
                    display_cents: 0.0,
                    spread_cents: 0.0,
                    in_tune_confirmed: false,
                    decay_frozen: false,
                });
            }
        }
        pos += hop_len;
    }
    Some(out)
}

fn wav_dir() -> PathBuf {
    std::env::var_os("CHORDA_REAL_WAV_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_WAV_DIR))
}

#[test]
fn real_guitar_corpus_invariants() {
    let base = wav_dir();
    let cases = [
        ("20a5", base.join("20270102-105742-20a5/audio.wav")),
        ("336b", base.join("20270102-095027-336b/audio.wav")),
        ("031f", base.join("20270102-083748-031f/audio.wav")),
        ("ce82", base.join("20270101-203413-ce82/audio.wav")),
    ];
    let mut ran_any = false;

    for (name, path) in cases {
        if !path.exists() {
            continue;
        }
        ran_any = true;
        for tol in [3.0, 2.0] {
            let hops = replay_recording(&path, tol, 0.0018).expect("valid wav");
            let mut bad_conf = 0usize;
            let mut frozen_unconf = 0usize;
            let mut green_nonzero = 0usize;
            let mut total_conf = 0usize;
            let mut total_frozen = 0usize;
            let mut same_str_drops = 0usize;
            let mut prev_state = "";
            let mut last_locked = None;
            let mut in_id_from_lock = false;

            let mut unlocked_deltas = Vec::new();
            let mut unlocked_spreads = Vec::new();
            let mut reversals = 0usize;
            let mut prev_unlocked_str = None;
            let mut prev_unlocked_disp = None;
            let mut prev_dir = 0i8;

            for h in &hops {
                assert!(
                    h.spread_cents.is_finite() && (0.0..=25.0).contains(&h.spread_cents),
                    "{name} tol={tol}: invalid spread_cents={}",
                    h.spread_cents
                );
                if h.state == "locked" {
                    if in_id_from_lock {
                        if last_locked == h.string_num {
                            same_str_drops += 1;
                        }
                        in_id_from_lock = false;
                    }
                    last_locked = h.string_num;
                    if h.in_tune_confirmed {
                        total_conf += 1;
                        assert_eq!(
                            h.spread_cents, 0.0,
                            "{name} tol={tol}: non-zero spread while confirmed green"
                        );
                        if h.display_cents != 0.0 {
                            green_nonzero += 1;
                        }
                        if h.display_cents.abs() > tol + 0.01 {
                            bad_conf += 1;
                        }
                        prev_unlocked_str = h.string_num;
                        prev_unlocked_disp = Some(h.display_cents);
                        prev_dir = 0;
                    } else {
                        unlocked_spreads.push(h.spread_cents);
                        if prev_unlocked_str == h.string_num {
                            if let Some(pd) = prev_unlocked_disp {
                                let d = h.display_cents - pd;
                                unlocked_deltas.push(d.abs());
                                if d.abs() >= 0.15 {
                                    let dir = if d > 0.0 { 1 } else { -1 };
                                    if prev_dir != 0 && dir != prev_dir {
                                        reversals += 1;
                                    }
                                    prev_dir = dir;
                                }
                            }
                        } else {
                            prev_dir = 0;
                        }
                        prev_unlocked_str = h.string_num;
                        prev_unlocked_disp = Some(h.display_cents);
                    }
                    if h.decay_frozen {
                        total_frozen += 1;
                        if !h.in_tune_confirmed {
                            frozen_unconf += 1;
                        }
                    }
                } else {
                    prev_unlocked_str = None;
                    prev_unlocked_disp = None;
                    prev_dir = 0;
                    if h.state == "identifying" && prev_state == "locked" {
                        in_id_from_lock = true;
                    } else if h.state == "silent" || h.state == "inactive" {
                        in_id_from_lock = false;
                    }
                }
                prev_state = h.state;
            }
            unlocked_deltas.sort_by(f64::total_cmp);
            unlocked_spreads.sort_by(f64::total_cmp);
            let pct = |xs: &[f64], p: f64| -> f64 {
                if xs.is_empty() {
                    0.0
                } else {
                    xs[((xs.len() - 1) as f64 * p).floor() as usize]
                }
            };

            eprintln!(
                "real_guitar {name} tol={tol}: conf={total_conf} frozen={total_frozen} same_drops={same_str_drops} bad={bad_conf} frz_unconf={frozen_unconf} green_nz={green_nonzero} | d_p50={:.3} d_p95={:.3} rev={reversals} sp_p50={:.2} sp_p95={:.2}",
                pct(&unlocked_deltas, 0.5),
                pct(&unlocked_deltas, 0.95),
                pct(&unlocked_spreads, 0.5),
                pct(&unlocked_spreads, 0.95),
            );
            assert_eq!(bad_conf, 0, "{name} tol={tol}: bad confirmed");
            assert_eq!(frozen_unconf, 0, "{name} tol={tol}: frozen while unconfirmed");
            assert_eq!(green_nonzero, 0, "{name} tol={tol}: non-zero display while green");

            if name == "20a5" {
                let s5_conf = hops
                    .iter()
                    .filter(|h| h.ts >= 37.5 && h.ts <= 38.4 && h.string_num == Some(5) && h.in_tune_confirmed)
                    .count();
                eprintln!("  20a5 s5_37.5_38.4_conf={s5_conf}");
                if tol == 3.0 {
                    assert!(s5_conf >= 20, "20a5 tol={tol}: expected >=20 confirmed S5 hops in 37.5..38.4s, got {s5_conf}");
                }
            } else if name == "336b" {
                let s3_early = hops
                    .iter()
                    .filter(|h| h.ts <= 18.0 && h.string_num == Some(3))
                    .count();
                let s2_hijack = hops
                    .iter()
                    .filter(|h| h.ts >= 3.5 && h.ts <= 14.0 && h.string_num == Some(2))
                    .count();
                eprintln!("  336b s3_early={s3_early} s2_hijack={s2_hijack}");
                assert_eq!(s3_early, 0, "336b tol={tol}: phantom S3 in 0..18s");
                assert_eq!(s2_hijack, 0, "336b tol={tol}: S2 hijack in 3.5..14s");
                if tol == 3.0 {
                    assert!(total_frozen >= 60, "336b expected >=60 frozen hops, got {total_frozen}");
                }
            } else if name == "031f" {
                let d4_sharp = hops
                    .iter()
                    .filter(|h| h.ts >= 84.66 && h.ts <= 86.88 && h.string_num == Some(4) && h.in_tune_confirmed)
                    .count();
                let mid_s4: Vec<_> = hops
                    .iter()
                    .filter(|h| h.ts >= 104.8 && h.ts <= 105.6 && h.string_num.is_some())
                    .map(|h| h.string_num.unwrap())
                    .collect();
                let mid_flips = mid_s4.windows(2).filter(|w| w[0] != w[1]).count();
                assert_eq!(d4_sharp, 0, "031f tol={tol}: false confirm on sharp 4D");
                assert_eq!(mid_flips, 0, "031f tol={tol}: midpoint ping-pong flips");
            } else if name == "ce82" {
                let s6_flat_wrong = hops
                    .iter()
                    .filter(|h| h.ts >= 1.5 && h.ts <= 5.0 && h.string_num.is_some() && h.string_num != Some(6))
                    .count();
                let s2_flat_wrong = hops
                    .iter()
                    .filter(|h| h.ts >= 40.0 && h.ts <= 44.0 && h.string_num.is_some() && h.string_num != Some(2))
                    .count();
                assert_eq!(s6_flat_wrong, 0, "ce82 tol={tol}: wrong string during 6E flat");
                assert_eq!(s2_flat_wrong, 0, "ce82 tol={tol}: wrong string during 2B flat");
            }
        }
    }

    if !ran_any {
        eprintln!("CHORDA_REAL_WAV_DIR recordings absent; skipping real_guitar corpus gate.");
    }
}
