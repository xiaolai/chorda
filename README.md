# Chorda

Dependency-free Rust library for real-time guitar, bass and ukulele tuning.
Chorda consumes power spectra, not raw samples. It has no Tonus, device, UI,
FFT or playback dependency. Extracted from the Tonus guitar tracker
under the MIT option of its original dual license. Chorda is [MIT licensed](LICENSE).

Supply a `Hop` every 20 ms:
the first 513 power bins from a 4096-sample Hann window zero-padded to 8192
(44.1 or 48 kHz, power scale 4/sum(window)^2), bin spacing in Hz, window RMS,
positive target frequencies in physical string order, optional zero-based manual index,
tolerance in cents and RMS gate (0.004 for adaptive). Send one string at a time.

## Multi-instrument and automatic capo

Create one `AutoTuner<N>` per stream. Choose the instrument and its base tuning;
the tuner estimates the pitch before matching it to a string. Keep the target
array **unshifted**, even when a capo is detected.

```rust
use chorda::{tuning, AutoTuner, Hop};
let mut tuner = AutoTuner::<4>::new(0.0012);
let targets_hz = tuning::frequencies(tuning::UKULELE, 440.0);
// Inside the analysis loop:
let power = [0.; 513]; // replace with the current spectrum
let rms = 0.; // replace with window RMS
let decision = tuner.process(Hop {
    power: &power, bin_hz: 48000.0 / 8192.0, rms, targets_hz,
    manual: None, tolerance_cents: 5.0, noise_gate_rms: 0.004,
}, |_| false);
let detected = tuner.detected_capo(); // None while unknown; Some(0) is open.
```

- Use `tuning` presets or pass any 1–12 positive frequencies in Hz. Do not
  sort high-G ukulele or doubled courses by pitch. For identical unison strings
  auto reports the first matching index; use `manual` to select its twin.
- For capo detection, pluck the open strings separately in auto mode within
  15 seconds. Repeat after moving or removing the capo. The tuner needs a
  unique shared shift of 0–12 semitones across all but one distinct open
  pitch (minimum three). Manual and rejected speaker tones do not vote.
  Mute between consecutive identical pitches: without a gap, the second
  pluck can sound like the first note's sustain.
- `string_cents(i)` retains settled AUTO readings for up to 15 seconds.
  These are historical snapshots, not a second realtime needle. For the active
  string use the current `Decision::Locked` reading. A single attack owns at
  most one string per shift hypothesis; an exactly ambiguous match abstains.
  Selecting a string manually clears its reading, not the applied capo.
  A sustained pitch more than 55 cents from every current target suspends
  AUTO guidance: it might be a capo move. Pluck the other strings to
  establish the shift again; an ambiguous last note may need another pluck.
- `capo()` is the applied offset, initially zero. Ambiguous evidence leaves
  the last setting in place. Changing base targets resets it. Until confirmed,
  string labels and directions use the current setting; `pitch_hz()` reports
  the gated pitch even outside the target range. A full barre or uniform
  retuning can sound identical to a capo. This is not physical clamp detection,
  partial capo recognition or chord analysis.
- `capo_status()` returns a `CapoStatus` snapshot with `confirmed`, `disputed`,
  `runner_up`, `matched_count`, `unmatched_count`, `observation_count`,
  `margin`, `matched_mask` and `distinguishing_mask` (all `Copy`, zero heap).
- For fixed, already-shifted targets across 1–12 strings (manual capo or
  arbitrary non-transposing tunings), construct `AutoTuner::<N>::new_fixed(0.0012)`
  or call `set_auto_capo(false)` (`is_auto_capo()` reports the current mode).
  Fixed mode skips `Survey`, `ForeignOrDisputed`, and `±55¢` rejection (using
  the `±260¢` nearest-target window plus `WrongString` in manual mode, including
  unison pairs), and preserves the flag across `targets_hz` changes. Toggling
  `set_auto_capo` resets `Survey` and pitch continuity while preserving
  `noise_floor_rms` and `targets_hz`. `noise_floor_rms()` returns the current
  adaptive RMS floor estimate, and `release()` clears the active lock and pitch
  continuity while preserving confirmed `Survey` capo history (e.g. after
  intentional input blanking). Harmonic partial search extends to `max_order = 10`
  when `!is_auto_capo()` with any target below 60 Hz, or when any target is
  below 36 Hz. For high-register tunings, the upper search ceiling expands
  beyond `1200 Hz` to `max_target * (2.0 in auto-capo, 1.0 in fixed) * 1.17`
  (bounded by `510 * bin_hz`).

## Chromatic mode

Use `Chromatic::new(0.0012)` with `ChromaticHop` for allocation-free 12-TET
single-note tuning across `23.5..=1600.0 Hz` (with `23.0..=1608.0 Hz`
interpolation margins so boundary tones stay locked without dropouts or
octave-halving; `a4_hz` clamped to `415.0..=466.0`).
It reuses `Tracker`'s adaptive noise gate, 3-hop acquisition, octave-jump
challenger, and smoothing state machine without `Sources` or `Survey`, and
returns `Decision::Locked` with `index = midi.clamp(0, 127) as usize`.
Set `ignore_chime: true` only while a host chime is active so C6 (`1046.5 Hz`)
continues to tune normally when quiet.

## Compatible six-string tracker

For the original six-string path without automatic transposition, keep using
`Tracker::new(0.0012)` with six targets. Recreate the tracker with its current
noise floor on tuning or string-selection changes.

Call `tracker.process(hop, |hz| ...)` with a host predicate marking speaker
leakage, or `|_| false` for an isolated input. Only `Decision::Locked` has a
tuning direction. `measurement` is diagnostic, not a retained pitch. Call
`release()` after intentional input blanking. The host owns the microphone,
anti-aliasing, preset selection, reference playback, chimes and frame transport.

Run `cargo test --locked --offline` for the standalone regressions and
`cargo build --locked --offline --target wasm32-unknown-unknown` for the Rust
WebAssembly library. The Tonus integration separately exercises real recordings.

## Regression checks

Run `cargo test --locked --release -- --include-ignored` for the full 44,616
ordered capo transitions in addition to the fast tests. The separate
`tests/accept.py` gate compares two release-WASM observation logs and checks
the candidate binary hash. Use the #3902 replay bundle for the input hashes,
reference log, audio adapters and mutation checks. Recordings are not vendored.
