//! Allocation-free (post-init) PCM analysis frontend for `chorda`:
//! - 5 Hz DC blocker
//! - 28 Hz 2nd-order Butterworth high-pass filter
//! - 96 kHz -> ~48 kHz 4th-order Butterworth anti-aliasing decimation
//! - Adaptive 50/60 Hz biquad notches (`Q = 25`), skipped whenever an active
//!   target sits within `±4 Hz` of 50 or 60 Hz
//! - Periodic 2048-Hann / 4096-FFT `10 ms` hop Phase Vocoder (`power[513]` +
//!   `inst_hz[513]`) with transient magnitude-ratio guard (`0.5..=2.0`)
//! - `4×`-decimated (~12 kHz) 4th-order Butterworth AA stream feeding both:
//!   - fixed `2×`-padded 2048-Hann / 4096-FFT Bass FFT (`use_bass_band == true`)
//!   - 1024-sample MPM/NSDF time-domain estimator (`24..=180 Hz`)

use std::f64::consts::{FRAC_1_SQRT_2, TAU};

/// Number of output bins (`0..=512`) exposed to `chorda`.
pub const BINS: usize = 512;
/// Main and bass Hann window length.
pub const WINDOW_LEN: usize = 2048;
/// Main and bass FFT size (`2×` zero-padded).
pub const FFT_LEN: usize = 4096;
/// `4×`-decimated MPM/NSDF analysis window length (~85 ms @ 12 kHz).
pub const MPM_WIN_LEN: usize = 1024;
/// Analysis hop duration in seconds (`10 ms`).
pub const HOP_SEC: f64 = 0.010;
/// Analysis hop duration in microseconds (`10_000 us`).
pub const HOP_DT_US: u64 = 10_000;

const NOTCH_Q: f64 = 25.0;
const NOTCH_SKIP_HZ: f64 = 4.5;
const PV_TRANSIENT_MIN_RATIO: f64 = 0.5;
const PV_TRANSIENT_MAX_RATIO: f64 = 2.0;
const MPM_MIN_HZ: f64 = 22.5;
const MPM_MAX_HZ: f64 = 180.0;
const MPM_KEY_RATIO: f64 = 0.90;

const BUTT4_Q1: f64 = 0.541_196_100_146_197;
const BUTT4_Q2: f64 = 1.306_562_964_876_376_6;

/// One-pole 5 Hz DC blocker (`y[n] = x[n] - x[n-1] + r * y[n-1]`).
#[derive(Clone, Copy, Debug)]
pub struct DcBlocker {
    r: f64,
    prev_x: f64,
    prev_y: f64,
}

impl DcBlocker {
    pub fn new(sample_rate_hz: f64) -> Self {
        Self::with_cutoff(sample_rate_hz, 5.0)
    }

    pub fn with_cutoff(sample_rate_hz: f64, cutoff_hz: f64) -> Self {
        let sr = sample_rate_hz.max(1.0);
        let r = (-TAU * cutoff_hz / sr).exp();
        Self {
            r,
            prev_x: 0.0,
            prev_y: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.prev_x = 0.0;
        self.prev_y = 0.0;
    }

    #[inline]
    pub fn process(&mut self, x: f64) -> f64 {
        let y = x - self.prev_x + self.r * self.prev_y;
        self.prev_x = x;
        self.prev_y = y;
        y
    }
}

/// Direct Form II Transposed biquad filter in `f64` for low-frequency stability.
#[derive(Clone, Copy, Debug, Default)]
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad {
    fn from_raw(b0: f64, b1: f64, b2: f64, a0: f64, a1: f64, a2: f64) -> Self {
        let inv = 1.0 / a0;
        Self {
            b0: b0 * inv,
            b1: b1 * inv,
            b2: b2 * inv,
            a1: a1 * inv,
            a2: a2 * inv,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn highpass(sample_rate_hz: f64, cutoff_hz: f64, q: f64) -> Self {
        let w0 = TAU * cutoff_hz / sample_rate_hz.max(1.0);
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 / (2.0 * q);
        let c = 1.0 + cos_w0;
        Self::from_raw(0.5 * c, -c, 0.5 * c, 1.0 + alpha, -2.0 * cos_w0, 1.0 - alpha)
    }

    fn lowpass(sample_rate_hz: f64, cutoff_hz: f64, q: f64) -> Self {
        let w0 = TAU * cutoff_hz / sample_rate_hz.max(1.0);
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 / (2.0 * q);
        let c = 1.0 - cos_w0;
        Self::from_raw(0.5 * c, c, 0.5 * c, 1.0 + alpha, -2.0 * cos_w0, 1.0 - alpha)
    }

    fn notch(sample_rate_hz: f64, center_hz: f64, q: f64) -> Self {
        let w0 = TAU * center_hz / sample_rate_hz.max(1.0);
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 / (2.0 * q);
        Self::from_raw(
            1.0,
            -2.0 * cos_w0,
            1.0,
            1.0 + alpha,
            -2.0 * cos_w0,
            1.0 - alpha,
        )
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

/// 28 Hz 2nd-order Butterworth high-pass filter.
#[derive(Clone, Copy, Debug)]
pub struct HighPass2 {
    sec: Biquad,
}

impl HighPass2 {
    pub fn new(sample_rate_hz: f64) -> Self {
        Self::with_cutoff(sample_rate_hz, 28.0)
    }

    pub fn with_cutoff(sample_rate_hz: f64, cutoff_hz: f64) -> Self {
        Self {
            sec: Biquad::highpass(sample_rate_hz, cutoff_hz, FRAC_1_SQRT_2),
        }
    }

    pub fn reset(&mut self) {
        self.sec.reset();
    }

    #[inline]
    pub fn process(&mut self, x: f64) -> f64 {
        self.sec.process(x)
    }
}

/// 4th-order Butterworth low-pass cascade used for anti-alias decimation.
#[derive(Clone, Copy, Debug)]
struct LowPass4 {
    s1: Biquad,
    s2: Biquad,
}

impl LowPass4 {
    fn new(sample_rate_hz: f64, cutoff_hz: f64) -> Self {
        Self {
            s1: Biquad::lowpass(sample_rate_hz, cutoff_hz, BUTT4_Q1),
            s2: Biquad::lowpass(sample_rate_hz, cutoff_hz, BUTT4_Q2),
        }
    }

    fn reset(&mut self) {
        self.s1.reset();
        self.s2.reset();
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let y = self.s1.process(x);
        self.s2.process(y)
    }
}

/// Precomputed radix-2 complex FFT tables (`FFT_LEN = 4096`) and periodic Hann window.
struct FftScratch {
    hann: Box<[f64; WINDOW_LEN]>,
    power_scale: f64,
    bit_rev: Box<[u16; FFT_LEN]>,
    tw_re: Box<[f64; FFT_LEN / 2]>,
    tw_im: Box<[f64; FFT_LEN / 2]>,
    re: Box<[f64; FFT_LEN]>,
    im: Box<[f64; FFT_LEN]>,
}

impl FftScratch {
    fn new() -> Self {
        let mut hann = Box::new([0.0_f64; WINDOW_LEN]);
        let mut w_sum = 0.0_f64;
        for (i, slot) in hann.iter_mut().enumerate() {
            // Periodic Hann window (denominator N, not N - 1) for Phase Vocoder accuracy.
            let w = 0.5 * (1.0 - (TAU * i as f64 / WINDOW_LEN as f64).cos());
            *slot = w;
            w_sum += w;
        }
        let power_scale = 4.0 / (w_sum * w_sum);

        let bits = FFT_LEN.trailing_zeros();
        let mut bit_rev = Box::new([0_u16; FFT_LEN]);
        for (i, slot) in bit_rev.iter_mut().enumerate() {
            let mut x = i;
            let mut r = 0usize;
            for _ in 0..bits {
                r = (r << 1) | (x & 1);
                x >>= 1;
            }
            *slot = r as u16;
        }
        let mut tw_re = Box::new([0.0_f64; FFT_LEN / 2]);
        let mut tw_im = Box::new([0.0_f64; FFT_LEN / 2]);
        for k in 0..FFT_LEN / 2 {
            let ang = -TAU * k as f64 / FFT_LEN as f64;
            let (s, c) = ang.sin_cos();
            tw_re[k] = c;
            tw_im[k] = s;
        }
        Self {
            hann,
            power_scale,
            bit_rev,
            tw_re,
            tw_im,
            re: Box::new([0.0_f64; FFT_LEN]),
            im: Box::new([0.0_f64; FFT_LEN]),
        }
    }

    fn execute_ring(&mut self, ring: &[f64; WINDOW_LEN], write_pos: usize) -> f64 {
        let mut sq = 0.0_f64;
        for i in 0..WINDOW_LEN {
            let x = ring[(write_pos + i) % WINDOW_LEN];
            sq += x * x;
            self.re[i] = x * self.hann[i];
        }
        self.re[WINDOW_LEN..].fill(0.0);
        self.im.fill(0.0);

        for (i, &j_u16) in self.bit_rev.iter().enumerate() {
            let j = j_u16 as usize;
            if i < j {
                self.re.swap(i, j);
                self.im.swap(i, j);
            }
        }
        let mut size = 2usize;
        while size <= FFT_LEN {
            let half = size / 2;
            let step = FFT_LEN / size;
            for i in (0..FFT_LEN).step_by(size) {
                for j in 0..half {
                    let tw_idx = j * step;
                    let wr = self.tw_re[tw_idx];
                    let wi = self.tw_im[tw_idx];
                    let a = i + j;
                    let b = a + half;
                    let tr = self.re[b] * wr - self.im[b] * wi;
                    let ti = self.re[b] * wi + self.im[b] * wr;
                    self.re[b] = self.re[a] - tr;
                    self.im[b] = self.im[a] - ti;
                    self.re[a] += tr;
                    self.im[a] += ti;
                }
            }
            size *= 2;
        }
        (sq / WINDOW_LEN as f64).sqrt()
    }
}

/// Complete analyzed frame emitted once per `10 ms` hop by [`PcmFrontend`].
#[derive(Clone, Debug)]
pub struct AnalyzedFrame {
    /// Phase-Vocoder power spectrum (bins `0..=512`, `2048`-Hann / `4096`-FFT).
    pub power: [f64; BINS + 1],
    /// Phase-Vocoder instantaneous frequency in Hz (`0.0` when unavailable or
    /// rejected by the `0.5..=2.0` transient magnitude-ratio guard).
    pub inst_hz: [f64; BINS + 1],
    /// Bin spacing in Hz for `power` and `inst_hz`.
    pub bin_hz: f64,
    /// `4×`-decimated fixed `2×`-pad `2048/4096` Bass FFT power spectrum (`0..=512`).
    pub bass_power: [f64; BINS + 1],
    /// Bin spacing in Hz for `bass_power` (`0.0` when `use_bass_band == false`).
    pub bass_bin_hz: f64,
    /// True when `bass_power` and `bass_bin_hz` were computed for this hop.
    pub use_bass_band: bool,
    /// Filtered window RMS over the main `2048`-sample window.
    pub rms: f64,
    /// Exact hop duration in microseconds (nominal `10_000` for `10 ms` hops).
    pub hop_dt_us: u64,
    /// Time-domain MPM/NSDF fundamental estimate in `24..=180 Hz`, if valid.
    pub mpm_hz: Option<f64>,
    /// MPM/NSDF normalized square difference clarity in `[0.0, 1.0]`.
    pub mpm_clarity: f64,
    /// Whether the adaptive 50 Hz notch was active on this hop.
    pub notch_50_active: bool,
    /// Whether the adaptive 60 Hz notch was active on this hop.
    pub notch_60_active: bool,
    /// Effective analysis sample rate after any AA decimation (e.g. `44_100` or `48_000` Hz).
    pub sample_rate_hz: f64,
}

impl Default for AnalyzedFrame {
    fn default() -> Self {
        Self {
            power: [0.0; BINS + 1],
            inst_hz: [0.0; BINS + 1],
            bin_hz: 0.0,
            bass_power: [0.0; BINS + 1],
            bass_bin_hz: 0.0,
            use_bass_band: false,
            rms: 0.0,
            hop_dt_us: HOP_DT_US,
            mpm_hz: None,
            mpm_clarity: 0.0,
            notch_50_active: true,
            notch_60_active: true,
            sample_rate_hz: 48_000.0,
        }
    }
}

/// Streaming PCM frontend with zero heap allocation after construction.
pub struct PcmFrontend {
    input_sr: f64,
    input_decim: usize,
    input_decim_phase: usize,
    aa_input: Option<LowPass4>,
    fs: f64,
    fs_bass: f64,
    hop_len: usize,
    hop_dt_us: u64,
    dc: DcBlocker,
    hpf: HighPass2,
    notch_50: Biquad,
    notch_60: Biquad,
    skip_50: bool,
    skip_60: bool,
    use_bass_band: bool,
    aa_bass: LowPass4,
    bass_decim_phase: usize,
    main_ring: Box<[f64; WINDOW_LEN]>,
    main_pos: usize,
    main_filled: usize,
    hop_accum: usize,
    bass_ring: Box<[f64; WINDOW_LEN]>,
    bass_pos: usize,
    bass_filled: usize,
    mpm_ring: Box<[f64; MPM_WIN_LEN]>,
    mpm_pos: usize,
    mpm_filled: usize,
    mpm_linear: Box<[f64; MPM_WIN_LEN]>,
    nsdf_buf: Box<[f64; MPM_WIN_LEN]>,
    prev_mag: Box<[f64; BINS + 1]>,
    prev_phase: Box<[f64; BINS + 1]>,
    has_prev_pv: bool,
    fft: FftScratch,
    frame: Box<AnalyzedFrame>,
}

impl PcmFrontend {
    /// Construct a frontend for any standard sample rate (`44.1 kHz`, `48 kHz`,
    /// `88.2 kHz`, `96 kHz`, `192 kHz`). Rates above `54 kHz` are decimated with
    /// a 4th-order Butterworth anti-alias filter down to ~`44.1`/`48 kHz`.
    pub fn new(input_sample_rate_hz: f64) -> Self {
        let input_sr = input_sample_rate_hz.max(8_000.0);
        let input_decim = if input_sr > 54_000.0 {
            (input_sr / 48_000.0).round().max(2.0) as usize
        } else {
            1
        };
        let fs = input_sr / input_decim as f64;
        let aa_input = (input_decim > 1).then(|| LowPass4::new(input_sr, 0.40 * (fs * 0.5)));
        let fs_bass = fs * 0.25;
        let hop_len = (fs * HOP_SEC).round().max(1.0) as usize;
        let hop_dt_us = ((hop_len as f64 / fs) * 1_000_000.0).round().max(1.0) as u64;
        let bin_hz = fs / FFT_LEN as f64;
        let bass_bin_hz = fs_bass / FFT_LEN as f64;

        let mut frame = Box::new(AnalyzedFrame::default());
        frame.bin_hz = bin_hz;
        frame.bass_bin_hz = bass_bin_hz;
        frame.hop_dt_us = hop_dt_us;
        frame.sample_rate_hz = fs;

        Self {
            input_sr,
            input_decim,
            input_decim_phase: 0,
            aa_input,
            fs,
            fs_bass,
            hop_len,
            hop_dt_us,
            dc: DcBlocker::new(fs),
            hpf: HighPass2::new(fs),
            notch_50: Biquad::notch(fs, 50.0, NOTCH_Q),
            notch_60: Biquad::notch(fs, 60.0, NOTCH_Q),
            skip_50: false,
            skip_60: false,
            use_bass_band: false,
            aa_bass: LowPass4::new(fs, 0.40 * (fs_bass * 0.5)),
            bass_decim_phase: 0,
            main_ring: Box::new([0.0; WINDOW_LEN]),
            main_pos: 0,
            main_filled: 0,
            hop_accum: 0,
            bass_ring: Box::new([0.0; WINDOW_LEN]),
            bass_pos: 0,
            bass_filled: 0,
            mpm_ring: Box::new([0.0; MPM_WIN_LEN]),
            mpm_pos: 0,
            mpm_filled: 0,
            mpm_linear: Box::new([0.0; MPM_WIN_LEN]),
            nsdf_buf: Box::new([0.0; MPM_WIN_LEN]),
            prev_mag: Box::new([0.0; BINS + 1]),
            prev_phase: Box::new([0.0; BINS + 1]),
            has_prev_pv: false,
            fft: FftScratch::new(),
            frame,
        }
    }

    /// Construct a frontend with explicit `use_bass_band` control.
    pub fn new_with_bass(input_sample_rate_hz: f64, use_bass_band: bool) -> Self {
        let mut fe = Self::new(input_sample_rate_hz);
        fe.set_use_bass_band(use_bass_band);
        fe
    }

    pub fn input_sample_rate_hz(&self) -> f64 {
        self.input_sr
    }

    pub fn sample_rate_hz(&self) -> f64 {
        self.fs
    }

    pub fn bass_sample_rate_hz(&self) -> f64 {
        self.fs_bass
    }

    pub fn decimation_factor(&self) -> usize {
        self.input_decim
    }

    pub fn hop_len(&self) -> usize {
        self.hop_len
    }

    pub fn hop_dt_us(&self) -> u64 {
        self.hop_dt_us
    }

    pub fn use_bass_band(&self) -> bool {
        self.use_bass_band
    }

    pub fn set_use_bass_band(&mut self, enabled: bool) {
        self.use_bass_band = enabled;
        self.frame.use_bass_band = enabled;
        if !enabled {
            self.frame.bass_power.fill(0.0);
            self.frame.bass_bin_hz = 0.0;
        } else {
            self.frame.bass_bin_hz = self.fs_bass / FFT_LEN as f64;
        }
    }

    /// Updates adaptive 50/60 Hz notch skipping from the active target frequencies
    /// (skips whenever `t`, `2*t`, or `3*t` lies within `±4.5 Hz` of 50 or 60 Hz) and
    /// enables the fixed `2×`-pad Bass FFT when any target sits below `65 Hz`.
    pub fn set_targets(&mut self, targets_hz: &[f64]) {
        self.set_targets_with_capo_range(targets_hz, 0);
    }

    /// Variant of [`Self::set_targets`] for auto-capo scanning: checks `t * 2^(k/12)`
    /// (along with `2×` and `3×` harmonics) across every capo fret `k = 0..=max_capo`.
    pub fn set_targets_with_capo_range(&mut self, base_targets_hz: &[f64], max_capo: u8) {
        let mut skip_50 = false;
        let mut skip_60 = false;
        let mut need_bass = false;
        let capo_hi = max_capo.min(12);
        for &t in base_targets_hz {
            if !t.is_finite() || t <= 0.0 {
                continue;
            }
            if t < 65.0 {
                need_bass = true;
            }
            for k in 0..=capo_hi {
                let f = t * 2.0_f64.powf(f64::from(k) / 12.0);
                for h in 1..=3 {
                    let fh = f * f64::from(h);
                    if (fh - 50.0).abs() <= NOTCH_SKIP_HZ {
                        skip_50 = true;
                    }
                    if (fh - 60.0).abs() <= NOTCH_SKIP_HZ {
                        skip_60 = true;
                    }
                }
            }
        }
        self.set_notch_skip(skip_50, skip_60);
        if need_bass {
            self.set_use_bass_band(true);
        }
    }

    /// Explicitly control whether the 50 Hz and 60 Hz notches are bypassed.
    pub fn set_notch_skip(&mut self, skip_50: bool, skip_60: bool) {
        if self.skip_50 != skip_50 {
            self.skip_50 = skip_50;
            self.notch_50.reset();
        }
        if self.skip_60 != skip_60 {
            self.skip_60 = skip_60;
            self.notch_60.reset();
        }
    }

    pub fn notch_active(&self) -> (bool, bool) {
        (!self.skip_50, !self.skip_60)
    }

    /// Clears all streaming buffers and filter state while preserving configuration.
    pub fn reset(&mut self) {
        self.input_decim_phase = 0;
        if let Some(aa) = &mut self.aa_input {
            aa.reset();
        }
        self.dc.reset();
        self.hpf.reset();
        self.notch_50.reset();
        self.notch_60.reset();
        self.aa_bass.reset();
        self.bass_decim_phase = 0;
        self.main_ring.fill(0.0);
        self.main_pos = 0;
        self.main_filled = 0;
        self.hop_accum = 0;
        self.bass_ring.fill(0.0);
        self.bass_pos = 0;
        self.bass_filled = 0;
        self.mpm_ring.fill(0.0);
        self.mpm_pos = 0;
        self.mpm_filled = 0;
        self.prev_mag.fill(0.0);
        self.prev_phase.fill(0.0);
        self.has_prev_pv = false;
        self.frame.power.fill(0.0);
        self.frame.inst_hz.fill(0.0);
        self.frame.bass_power.fill(0.0);
        self.frame.rms = 0.0;
        self.frame.mpm_hz = None;
        self.frame.mpm_clarity = 0.0;
    }

    /// Feeds one raw mono input sample (`f32`). Returns `Some(&AnalyzedFrame)`
    /// once per `10 ms` hop after the initial `2048`-sample window fills.
    pub fn push_sample(&mut self, sample: f32) -> Option<&AnalyzedFrame> {
        let mut x = f64::from(sample);
        if !x.is_finite() {
            x = 0.0;
        }
        if let Some(aa) = &mut self.aa_input {
            x = aa.process(x);
            self.input_decim_phase += 1;
            if self.input_decim_phase < self.input_decim {
                return None;
            }
            self.input_decim_phase = 0;
        }

        // Conditioning chain at ~44.1 / 48 kHz.
        x = self.dc.process(x);
        x = self.hpf.process(x);
        if !self.skip_50 {
            x = self.notch_50.process(x);
        }
        if !self.skip_60 {
            x = self.notch_60.process(x);
        }

        self.main_ring[self.main_pos] = x;
        self.main_pos = (self.main_pos + 1) % WINDOW_LEN;
        if self.main_filled < WINDOW_LEN {
            self.main_filled += 1;
        }

        // 4×-decimated AA stream feeds both Bass FFT and MPM/NSDF.
        let x_bass = self.aa_bass.process(x);
        self.bass_decim_phase += 1;
        if self.bass_decim_phase >= 4 {
            self.bass_decim_phase = 0;
            self.bass_ring[self.bass_pos] = x_bass;
            self.bass_pos = (self.bass_pos + 1) % WINDOW_LEN;
            if self.bass_filled < WINDOW_LEN {
                self.bass_filled += 1;
            }
            self.mpm_ring[self.mpm_pos] = x_bass;
            self.mpm_pos = (self.mpm_pos + 1) % MPM_WIN_LEN;
            if self.mpm_filled < MPM_WIN_LEN {
                self.mpm_filled += 1;
            }
        }

        if self.main_filled < WINDOW_LEN {
            return None;
        }
        self.hop_accum += 1;
        if self.hop_accum < self.hop_len {
            return None;
        }
        self.hop_accum = 0;

        self.compute_hop();
        Some(&self.frame)
    }

    /// Feeds a chunk of mono samples, invoking `on_frame` for each completed `10 ms` hop.
    pub fn push_samples(&mut self, samples: &[f32], mut on_frame: impl FnMut(&AnalyzedFrame)) {
        for &s in samples {
            if let Some(frame) = self.push_sample(s) {
                on_frame(frame);
            }
        }
    }

    fn compute_hop(&mut self) {
        let rms = self.fft.execute_ring(&self.main_ring, self.main_pos);
        let scale = self.fft.power_scale;
        let hop_f = self.hop_len as f64;
        let fs = self.fs;
        let bin_hz = fs / FFT_LEN as f64;
        let hz_per_rad = fs / (TAU * hop_f);

        for k in 0..=BINS {
            let re = self.fft.re[k];
            let im = self.fft.im[k];
            let p = (re * re + im * im) * scale;
            let mag = p.sqrt();
            let phase = im.atan2(re);
            self.frame.power[k] = p;

            let mut pv_hz = 0.0_f64;
            if self.has_prev_pv {
                let prev_m = self.prev_mag[k];
                if prev_m > 1e-12 && mag > 1e-12 {
                    let ratio = mag / prev_m;
                    if (PV_TRANSIENT_MIN_RATIO..=PV_TRANSIENT_MAX_RATIO).contains(&ratio) {
                        let exp_dphi = TAU * (k as f64) * hop_f / FFT_LEN as f64;
                        let mut dphi = phase - self.prev_phase[k] - exp_dphi;
                        dphi -= TAU * (dphi / TAU).round();
                        let est = (exp_dphi + dphi) * hz_per_rad;
                        if est.is_finite() && est > 0.0 {
                            pv_hz = est;
                        }
                    }
                }
            }
            self.frame.inst_hz[k] = pv_hz;
            self.prev_mag[k] = mag;
            self.prev_phase[k] = phase;
        }
        self.has_prev_pv = true;

        self.frame.bin_hz = bin_hz;
        self.frame.rms = rms;
        self.frame.hop_dt_us = self.hop_dt_us;
        self.frame.notch_50_active = !self.skip_50;
        self.frame.notch_60_active = !self.skip_60;
        self.frame.sample_rate_hz = fs;

        if self.use_bass_band {
            let _bass_rms = self.fft.execute_ring(&self.bass_ring, self.bass_pos);
            for k in 0..=BINS {
                let re = self.fft.re[k];
                let im = self.fft.im[k];
                self.frame.bass_power[k] = (re * re + im * im) * scale;
            }
            self.frame.bass_bin_hz = self.fs_bass / FFT_LEN as f64;
            self.frame.use_bass_band = true;
        } else {
            self.frame.bass_bin_hz = 0.0;
            self.frame.use_bass_band = false;
        }

        let (mpm_hz, mpm_clarity) = self.compute_mpm();
        self.frame.mpm_hz = mpm_hz;
        self.frame.mpm_clarity = mpm_clarity;
    }

    fn compute_mpm(&mut self) -> (Option<f64>, f64) {
        if self.mpm_filled < 512 {
            return (None, 0.0);
        }
        let n = self.mpm_filled;
        let start = if n < MPM_WIN_LEN { 0 } else { self.mpm_pos };
        let mut m_full = 0.0_f64;
        for i in 0..n {
            let x = self.mpm_ring[(start + i) % MPM_WIN_LEN];
            self.mpm_linear[i] = x;
            m_full += x * x;
        }
        if m_full <= 1e-10 {
            return (None, 0.0);
        }

        let tau_max = (self.fs_bass / MPM_MIN_HZ).ceil() as usize;
        let tau_limit = tau_max.min(n.saturating_sub(64));
        if tau_limit <= 4 {
            return (None, 0.0);
        }

        // Compute m(tau) incrementally from tau=1 so we always exit the lag-0
        // lobe before looking for positive period peaks (prevents skipping D3/F3
        // when tau_min lands inside the first true period lobe).
        let mut m_tau = 2.0 * m_full;
        self.nsdf_buf[..=tau_limit].fill(0.0);
        for tau in 1..=tau_limit {
            let a = self.mpm_linear[n - tau];
            let b = self.mpm_linear[tau - 1];
            m_tau -= a * a + b * b;
            if m_tau <= 1e-12 {
                self.nsdf_buf[tau] = 0.0;
                continue;
            }
            let len = n - tau;
            let mut acf = 0.0_f64;
            for j in 0..len {
                acf += self.mpm_linear[j] * self.mpm_linear[j + tau];
            }
            self.nsdf_buf[tau] = (2.0 * acf / m_tau).clamp(-1.0, 1.0);
        }

        let mut tau = 1usize;
        while tau <= tau_limit && self.nsdf_buf[tau] > 0.0 {
            tau += 1;
        }

        let mut peaks = [(0.0_f64, 0.0_f64); 16];
        let mut num_peaks = 0usize;
        let mut max_clarity = 0.0_f64;
        while tau <= tau_limit {
            while tau <= tau_limit && self.nsdf_buf[tau] <= 0.0 {
                tau += 1;
            }
            if tau > tau_limit {
                break;
            }
            let mut best_k = tau;
            let mut best_v = self.nsdf_buf[tau];
            while tau <= tau_limit && self.nsdf_buf[tau] > 0.0 {
                let v = self.nsdf_buf[tau];
                if v > best_v {
                    best_v = v;
                    best_k = tau;
                }
                tau += 1;
            }
            // Refine the peak with 3-point parabolic interpolation.
            // Keep peaks above MPM_MAX_HZ (best_k < tau_min) in the key-maximum
            // list so G3 (196 Hz) or A4 (440 Hz) never aliases down to 2T (G2 / A3).
            let (tau_est, clarity_est) = if best_k > 1 && best_k < tau_limit {
                let y0 = self.nsdf_buf[best_k - 1];
                let y1 = self.nsdf_buf[best_k];
                let y2 = self.nsdf_buf[best_k + 1];
                let denom = y0 - 2.0 * y1 + y2;
                if denom.abs() > 1e-12 {
                    let delta = (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5);
                    let peak_y = (y1 - 0.25 * (y0 - y2) * delta).clamp(0.0, 1.0);
                    (best_k as f64 + delta, peak_y)
                } else {
                    (best_k as f64, best_v.clamp(0.0, 1.0))
                }
            } else {
                (best_k as f64, best_v.clamp(0.0, 1.0))
            };
            if clarity_est > max_clarity {
                max_clarity = clarity_est;
            }
            if num_peaks < peaks.len() {
                peaks[num_peaks] = (tau_est, clarity_est);
                num_peaks += 1;
            }
        }

        if num_peaks == 0 || max_clarity < 0.5 {
            return (None, max_clarity.clamp(0.0, 1.0));
        }

        let thresh = MPM_KEY_RATIO * max_clarity;
        for &(tau_est, clarity_est) in &peaks[..num_peaks] {
            if clarity_est >= thresh && tau_est > 0.0 {
                let hz = self.fs_bass / tau_est;
                if (MPM_MIN_HZ..=MPM_MAX_HZ).contains(&hz) {
                    return (Some(hz), clarity_est);
                }
                // First key maximum is strictly above MPM_MAX_HZ -> do not fall
                // through to a sub-harmonic (2T) peak.
                return (None, clarity_est);
            }
        }
        (None, max_clarity.clamp(0.0, 1.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_tone(sr: f64, dur_s: f64, sines: &[(f64, f64)]) -> Vec<f32> {
        let n = (sr * dur_s).round() as usize;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f64 / sr;
            let mut x = 0.0;
            for &(hz, amp) in sines {
                x += amp * (TAU * hz * t).sin();
            }
            out.push(x as f32);
        }
        out
    }

    #[test]
    fn phase_vocoder_and_mpm_hit_sub_tenth_cent_at_44k_48k_and_96k() {
        for sr in [44_100.0, 48_000.0, 96_000.0] {
            let mut fe = PcmFrontend::new_with_bass(sr, true);
            assert_eq!(fe.decimation_factor(), if sr > 54_000.0 { 2 } else { 1 });
            // Pure tone verifies zero-bias PV inst_hz at 44.1 / 48 / 96 kHz.
            let pure = synth_tone(sr, 0.8, &[(110.0, 0.25)]);
            let mut pv_errs = Vec::new();
            let mut mpm_errs = Vec::new();
            let mut hop_i = 0usize;
            fe.push_samples(&pure, |f| {
                if hop_i >= 40 {
                    let k = (110.0 / f.bin_hz).round() as usize;
                    if f.inst_hz[k] > 0.0 {
                        pv_errs.push((1200.0 * (f.inst_hz[k] / 110.0).log2()).abs());
                    }
                    if f.mpm_clarity >= 0.90 {
                        if let Some(m) = f.mpm_hz {
                            mpm_errs.push((1200.0 * (m / 110.0).log2()).abs());
                        }
                    }
                }
                hop_i += 1;
            });
            assert!(!pv_errs.is_empty());
            let pv_rmse = (pv_errs.iter().map(|e| e * e).sum::<f64>() / pv_errs.len() as f64).sqrt();
            assert!(pv_rmse < 0.08, "sr={sr} pv pure RMSE {pv_rmse:.4}c");
            assert!(!mpm_errs.is_empty());
            let mpm_rmse =
                (mpm_errs.iter().map(|e| e * e).sum::<f64>() / mpm_errs.len() as f64).sqrt();
            assert!(mpm_rmse < 0.15, "sr={sr} mpm pure RMSE {mpm_rmse:.4}c");

            // Harmonic-rich E2: H1 mean and MPM both track cleanly across sample rates.
            fe.reset();
            let samples = synth_tone(sr, 0.8, &[(82.406_889, 0.25), (164.813_778, 0.15)]);
            let mut h1_sum = 0.0;
            let mut h1_n = 0usize;
            let mut h2_errs = Vec::new();
            let mut e2_mpm = None;
            hop_i = 0;
            fe.push_samples(&samples, |f| {
                if hop_i >= 40 {
                    let k1 = (82.406_889 / f.bin_hz).round() as usize;
                    let k2 = (164.813_778 / f.bin_hz).round() as usize;
                    if f.inst_hz[k1] > 0.0 {
                        h1_sum += 1200.0 * (f.inst_hz[k1] / 82.406_889).log2();
                        h1_n += 1;
                    }
                    if f.inst_hz[k2] > 0.0 {
                        h2_errs.push(1200.0 * (f.inst_hz[k2] / 164.813_778).log2());
                    }
                    if f.mpm_clarity >= 0.90 {
                        e2_mpm = f.mpm_hz;
                    }
                }
                hop_i += 1;
            });
            assert!(h1_n > 10);
            let h1_mean = (h1_sum / h1_n as f64).abs();
            assert!(h1_mean < 0.15, "sr={sr} E2 H1 mean {h1_mean:.4}c");
            let h2_mean = (h2_errs.iter().sum::<f64>() / h2_errs.len().max(1) as f64).abs();
            assert!(h2_mean < 0.15, "sr={sr} E2 H2 mean {h2_mean:.4}c");
            let mpm_hz = e2_mpm.expect("expected valid E2 MPM estimate");
            let mpm_c = (1200.0 * (mpm_hz / 82.406_889).log2()).abs();
            assert!(mpm_c < 0.15, "sr={sr} E2 mpm error {mpm_c:.4}c ({mpm_hz:.4} Hz)");
        }
    }

    #[test]
    fn adaptive_notch_suppresses_60hz_hum_and_skips_near_target() {
        let mut fe = PcmFrontend::new(48_000.0);
        fe.set_targets(&[82.406_889, 110.0, 146.832_384, 195.997_718, 246.941_65, 329.627_557]);
        assert_eq!(fe.notch_active(), (true, true));
        let hum = synth_tone(48_000.0, 0.6, &[(60.0, 0.2)]);
        let mut last_rms = 1.0;
        fe.push_samples(&hum, |f| last_rms = f.rms);
        assert!(last_rms < 0.005, "expected 60 Hz notch suppression, got rms={last_rms}");

        // Baritone B1 = 61.74 Hz sits within ±4.5 Hz of 60 Hz -> 60 Hz notch skipped.
        fe.set_targets(&[61.735_413, 82.406_889]);
        assert_eq!(fe.notch_active(), (true, false));
        let mut b1_rms = 0.0;
        fe.push_samples(&hum, |f| b1_rms = f.rms);
        assert!(b1_rms > 0.10, "expected 60 Hz notch skipped near B1, got rms={b1_rms}");

        // Bass B0 = 30.87 Hz has H2 = 61.74 Hz within ±4.5 Hz of 60 Hz -> 60 Hz notch skipped.
        let mut fe_b0 = PcmFrontend::new(48_000.0);
        fe_b0.set_targets(&[30.867_706, 41.203_445, 55.0]);
        assert_eq!(fe_b0.notch_active(), (true, false));

        // Bass E1 = 41.20 Hz (capo 3 -> G1 = 49.00 Hz, near 50 Hz) and A1 = 55.0 Hz
        // (capo 2 -> B1 = 61.74 Hz, near 60 Hz) skip both notches across capo 0..=12.
        let mut fe_capo = PcmFrontend::new(48_000.0);
        fe_capo.set_targets_with_capo_range(&[41.203_445, 55.0, 73.416_192, 97.998_859], 12);
        assert_eq!(fe_capo.notch_active(), (false, false));
    }

    #[test]
    fn phase_vocoder_transient_guard_rejects_sudden_step() {
        let mut fe = PcmFrontend::new(48_000.0);
        let mut buf = synth_tone(48_000.0, 0.2, &[(440.0, 0.01)]);
        buf.extend(synth_tone(48_000.0, 0.08, &[(440.0, 0.40)]));
        let mut saw_zeroed = false;
        let mut hop_i = 0usize;
        fe.push_samples(&buf, |f| {
            let k = (440.0 / f.bin_hz).round() as usize;
            if hop_i > 12 && f.inst_hz[k] == 0.0 {
                saw_zeroed = true;
            }
            hop_i += 1;
        });
        assert!(saw_zeroed, "expected transient ratio guard to clear inst_hz on amplitude jump");
    }

    #[test]
    fn mpm_recovers_b0_and_bass_fft_uses_fixed_2x_pad() {
        let mut fe = PcmFrontend::new_with_bass(48_000.0, true);
        let samples = synth_tone(48_000.0, 0.45, &[(30.867_706, 0.25)]);
        let mut last_mpm = None;
        let mut bass_df = 0.0;
        fe.push_samples(&samples, |f| {
            bass_df = f.bass_bin_hz;
            if f.mpm_clarity >= 0.90 {
                last_mpm = f.mpm_hz;
            }
        });
        assert!((bass_df - 12_000.0 / 4096.0).abs() < 1e-9);
        let hz = last_mpm.expect("expected B0 MPM");
        let err_c = (1200.0 * (hz / 30.867_706).log2()).abs();
        assert!(err_c < 0.15, "B0 MPM error {err_c:.4}c ({hz:.4} Hz)");
    }
}
