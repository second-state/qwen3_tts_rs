// SPDX-License-Identifier: Apache-2.0

//! Descriptive speech measurements on mono 24 kHz samples.

/// Timing, level and approximate pitch. Listen to the recording to check words and delivery.
#[derive(Debug, serde::Serialize)]
pub struct SpeechMetrics {
    /// Exact number of mono samples including silence.
    pub sample_count: usize,
    /// Duration including silence.
    pub seconds: f64,
    /// RMS level relative to full scale.
    pub rms_dbfs: f64,
    /// Samples at or beyond full scale. Vocoder clamping hides any overshoot.
    pub clipped: usize,
    /// Longest internal gap below -45 dBFS, in 10 ms steps.
    pub longest_pause_ms: usize,
    /// Total internal silence in gaps at least 100 ms long.
    pub pause_ms: usize,
    /// Fraction of the interval from first to last active frame spent in those gaps.
    #[serde(skip)]
    pub pause_ratio: f64,
    /// Median estimated fundamental frequency of periodic windows.
    pub pitch_hz: Option<f32>,
    /// 10th to 90th percentile pitch span in semitones.
    pub pitch_span: Option<f32>,
}

fn energy(x: &[f32]) -> f64 {
    x.iter().map(|&v| f64::from(v).powi(2)).sum()
}

fn power(x: &[f32]) -> f64 {
    energy(x) / x.len() as f64
}

/// Exclude only exact digital padding. Internal pauses stay in the signal.
pub(crate) fn unpadded_range(samples: &[f32]) -> Option<std::ops::Range<usize>> {
    let first = samples.iter().position(|&x| x != 0.)?;
    let last = samples.iter().rposition(|&x| x != 0.)?;
    Some(first..last + 1)
}

impl SpeechMetrics {
    /// Returns None for empty, silent or non-finite recordings.
    pub fn measure(samples: &[f32]) -> Option<Self> {
        if samples.is_empty() || samples.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let mut first_frame = None;
        let mut last_end = None;
        let mut longest = 0;
        let mut pauses = 0;
        // Anchor both pause and pitch windows to the unpadded recording.
        // Keep the full signal for duration, RMS and clipping.
        let recording = &samples[unpadded_range(samples)?];
        // Use the full 10 ms window even when the last frame ends early.
        const FRAME_SAMPLES: usize = 240;
        let min_energy = 10f64.powf(-4.5) * FRAME_SAMPLES as f64;
        for (i, frame) in recording.chunks(FRAME_SAMPLES).enumerate() {
            if energy(frame) < min_energy {
                continue;
            }
            first_frame.get_or_insert(i);
            // Count quiet frames and the exact zeros at both active edges
            // together before rounding down to complete 10 ms intervals.
            let offset = i * FRAME_SAMPLES;
            let active = unpadded_range(frame)?;
            if let Some(prev_end) = last_end {
                let gap_samples = offset + active.start - prev_end;
                let ms = gap_samples / FRAME_SAMPLES * 10;
                if ms >= 100 {
                    pauses += ms;
                }
                longest = longest.max(ms);
            }
            last_end = Some(offset + active.end);
        }
        let span_ms = (last_end?.div_ceil(FRAME_SAMPLES) - first_frame?) * 10;
        let mut pitches: Vec<_> = recording
            .windows(960)
            .step_by(480)
            .filter_map(pitch)
            .collect();
        pitches.sort_by(f32::total_cmp);
        let pitch_hz = pitches.get(pitches.len() / 2).copied();
        let pitch_span = (pitches.len() >= 5).then(|| {
            let ratio = pitches[pitches.len() * 9 / 10] / pitches[pitches.len() / 10];
            12. * ratio.log2()
        });
        Some(Self {
            sample_count: samples.len(),
            seconds: samples.len() as f64 / 24000.,
            rms_dbfs: 10. * power(samples).log10(),
            clipped: samples.iter().filter(|v| v.abs() >= 1.).count(),
            longest_pause_ms: longest,
            pause_ms: pauses,
            pause_ratio: pauses as f64 / span_ms as f64,
            pitch_hz,
            pitch_span,
        })
    }
}

// Average groups of three samples to work at 8 kHz. Pick the first strong
// autocorrelation peak near the best match to avoid counting repeated periods.
fn pitch(frame: &[f32]) -> Option<f32> {
    if power(frame) < 1e-4 {
        return None;
    }
    let mut x = [0f32; 320];
    let mean = frame.iter().sum::<f32>() / 960.;
    for (out, group) in x.iter_mut().zip(frame.as_chunks::<3>().0) {
        *out = group.iter().sum::<f32>() / 3. - mean;
    }
    let mut corr = [0f32; 118];
    let mut best = 0f32;
    for (lag, v) in corr.iter_mut().enumerate().skip(15) {
        let (mut xy, mut xx, mut yy) = (0., 0., 0.);
        for (&a, &b) in x.iter().zip(&x[lag..]) {
            xy += a * b;
            xx += a * a;
            yy += b * b;
        }
        *v = xy / (xx * yy).sqrt().max(1e-10);
        best = best.max(*v);
    }
    let lag = (16..117).find(|&i| {
        corr[i] >= 0.65f32.max(best * 0.9) && corr[i] >= corr[i - 1] && corr[i] > corr[i + 1]
    })?;
    Some(8000. / lag as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(hz: f32) -> Vec<f32> {
        (0..12000)
            .map(|i| (std::f32::consts::TAU * hz * i as f32 / 24000.).sin() * 0.5)
            .collect()
    }

    #[test]
    fn counts_internal_pauses_and_estimates_pitch() {
        let high = tone(200.);
        let sustained = SpeechMetrics::measure(&high).unwrap();
        assert_eq!(sustained.pitch_hz, Some(200.));
        assert_eq!(sustained.pitch_span, Some(0.));
        assert!((sustained.rms_dbfs + 9.03).abs() < 0.01);
        let audio = [
            vec![0.; 9600],
            high,
            vec![0.; 4800],
            tone(100.),
            vec![0.; 9600],
        ]
        .concat();
        let stats = SpeechMetrics::measure(&audio).unwrap();
        assert_eq!(stats.seconds, 2.);
        assert_eq!(stats.pause_ratio, 200. / 1200.);
        assert_eq!(stats.longest_pause_ms, 200);
        assert_eq!(stats.pause_ms, 200);
        assert_eq!(stats.pitch_span, Some(12.));
        assert_eq!(stats.clipped, 0);
    }

    #[test]
    fn pitch_windows_ignore_digital_padding_but_duration_and_rms_include_it() {
        // A brief drop from 200 to 100 Hz near the end makes the pitch
        // percentiles sensitive to shifting or adding a single window.
        for low_ms in [50, 40] {
            let audio: Vec<_> = (0..12000)
                .map(|i| {
                    let hz = if i < (500 - low_ms) * 24 { 200. } else { 100. };
                    (std::f32::consts::TAU * hz * i as f32 / 24000.).cos() * 0.5
                })
                .collect();
            let expected = SpeechMetrics::measure(&audio).unwrap();
            assert!(expected.pitch_span.is_some());
            for (lead, tail) in [(240, 0), (0, 480), (127, 299)] {
                let padded = [vec![0.; lead], audio.clone(), vec![0.; tail]].concat();
                let actual = SpeechMetrics::measure(&padded).unwrap();
                assert_eq!(actual.pitch_hz, expected.pitch_hz);
                assert_eq!(
                    actual.pitch_span, expected.pitch_span,
                    "{lead} leading, {tail} trailing"
                );
                assert_eq!(actual.seconds, padded.len() as f64 / 24000.);
                assert!(actual.rms_dbfs < expected.rms_dbfs);
            }
        }
    }

    #[test]
    fn digital_pause_cutoff_is_independent_of_frame_alignment() {
        for offset in 0..240 {
            for (gap, longest, total) in [(2399, 90, 0), (2400, 100, 100)] {
                let mut audio = vec![0.3; 240 + offset];
                audio.resize(audio.len() + gap, 0.);
                audio.extend([0.3; 240]);
                let metrics = SpeechMetrics::measure(&audio).unwrap();
                assert_eq!(
                    metrics.longest_pause_ms, longest,
                    "offset {offset}, gap {gap}"
                );
                assert_eq!(metrics.pause_ms, total, "offset {offset}, gap {gap}");
            }
        }
    }

    #[test]
    fn partial_final_frame_uses_the_full_activity_window() {
        let mut audio = tone(200.);
        audio[0] = 0.01; // Keep the 500 ms tone frame-aligned.
        audio.resize(60000, 0.);
        for (amplitude, pause_ms) in [(0.01, 0), (0.1, 2000)] {
            let mut recording = audio.clone();
            recording.extend([amplitude, -amplitude]);
            for padding in [0, 238, 2400] {
                recording.resize(audio.len() + 2 + padding, 0.);
                let metrics = SpeechMetrics::measure(&recording).unwrap();
                assert_eq!(metrics.longest_pause_ms, pause_ms);
                assert_eq!(metrics.pause_ms, pause_ms);
            }
        }
    }

    #[test]
    fn rejects_invalid_audio_and_allows_unvoiced_samples() {
        for x in [&[][..], &[0.; 2400], &[1., f32::NAN], &[f32::INFINITY]] {
            assert!(SpeechMetrics::measure(x).is_none());
        }
        let stats = SpeechMetrics::measure(&[-1.1, 1.1, 0., 0.99]).unwrap();
        assert_eq!(stats.clipped, 2);
        assert!(stats.pitch_hz.is_none() && stats.pitch_span.is_none());
    }

    #[test]
    fn detects_saturation_after_vocoder_clamping() {
        let samples = [-1.2_f32, -0.999, 0., 0.999, 1.2].map(|s| s.clamp(-1., 1.));
        let stats = SpeechMetrics::measure(&samples).unwrap();
        assert_eq!(stats.clipped, 2);
    }
}
