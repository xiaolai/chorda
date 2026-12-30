# Chorda

Dependency-free Rust library for real-time six-string guitar tuning. The
tracker consumes power spectra, not raw samples. It has no Tonus, device, UI,
FFT or playback dependency. Extracted from the Tonus guitar tracker
under the MIT option of its original dual license. Chorda is [MIT licensed](LICENSE).

For each stream create `Tracker::new(0.0012)`. Supply a `Hop` every 20 ms:
the first 513 power bins from a 4096-sample Hann window zero-padded to 8192
(44.1 or 48 kHz, power scale 4/sum(window)^2), bin spacing in Hz, window RMS,
six positive target frequencies in string order, optional manual index 0..5,
tolerance in cents and RMS gate (0.004 for adaptive). Recreate the tracker
with its current noise floor on tuning or string-selection changes.

Call `tracker.process(hop, |hz| ...)` with a host predicate marking speaker
leakage, or `|_| false` for an isolated input. Only `Decision::Locked` has a
tuning direction. `measurement` is diagnostic, not a retained pitch. Call
`release()` after intentional input blanking. The host owns the microphone,
anti-aliasing, tuning presets, reference playback, chimes and frame transport.

Run `cargo test --locked --offline` for the standalone regressions and
`cargo build --locked --offline --target wasm32-unknown-unknown` for the Rust
WebAssembly library. The Tonus integration separately exercises real recordings.
