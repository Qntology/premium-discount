//! 소리 신호 계산 (모델 없음, 순수 산술, `wasm32-unknown-unknown` 에서도 돈다): 두 신호의 정규화 상호상관 최대값(스크린리더 음성이
//! 방송 버스에 섞였나), 디지털 클리핑 구간.

/// 두 신호의 정규화 상호상관이 가장 큰 지연(표본)과 그 값: 지연 `0 ..= max_lag` 마다 `a[t]` 와 `b[t + lag]` 의 피어슨 상관을
/// 잰다(`b` 가 `a` 보다 늦게 온다). 겹치는 표본이 16개보다 적거나 한쪽이 무음이면 그 지연은 건너뛰고, 모두 건너뛰면 `(0, 0.0)`
pub fn xcorr_peak(a: &[f32], b: &[f32], max_lag: usize) -> (usize, f32) {
    let mut best = (0usize, 0.0f32);
    for lag in 0..=max_lag {
        let n = a.len().min(b.len().saturating_sub(lag));
        if n < 16 {
            break;
        }
        let (x, y) = (&a[..n], &b[lag..lag + n]);
        let (mx, my) = (x.iter().map(|v| f64::from(*v)).sum::<f64>() / n as f64, y.iter().map(|v| f64::from(*v)).sum::<f64>() / n as f64);
        let (mut sxy, mut sxx, mut syy) = (0.0f64, 0.0f64, 0.0f64);
        for (p, q) in x.iter().zip(y) {
            let (dp, dq) = (f64::from(*p) - mx, f64::from(*q) - my);
            sxy += dp * dq;
            sxx += dp * dp;
            syy += dq * dq;
        }
        if sxx <= 1e-12 || syy <= 1e-12 {
            continue;
        }
        let r = (sxy / (sxx * syy).sqrt()) as f32;
        if r > best.1 {
            best = (lag, r);
        }
    }
    best
}

/// 디지털 클리핑 구간 `[시작, 끝)` (ms): 절댓값이 `level`(0 dBFS 면 0.999) 이상인 표본이 `min_run` 개 이상 이어진 곳을 찾고,
/// 구간 사이가 `merge_ms` 안이면 하나로 잇는다
pub fn clip_spans(pcm: &[f32], rate_hz: u32, level: f32, min_run: usize, merge_ms: u32) -> Vec<(u32, u32)> {
    if rate_hz == 0 {
        return Vec::new();
    }
    let ms = |i: usize| (i as u64 * 1_000 / u64::from(rate_hz)) as u32;
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut start: Option<usize> = None;
    for (i, v) in pcm.iter().enumerate() {
        if v.abs() >= level {
            start.get_or_insert(i);
        } else if let Some(s) = start.take() {
            if i - s >= min_run.max(1) {
                runs.push((s, i));
            }
        }
    }
    if let Some(s) = start {
        if pcm.len() - s >= min_run.max(1) {
            runs.push((s, pcm.len()));
        }
    }
    let mut out: Vec<(u32, u32)> = Vec::new();
    for (s, e) in runs {
        let (a, b) = (ms(s), ms(e).max(ms(s) + 1));
        match out.last_mut() {
            Some(last) if a <= last.1 + merge_ms => last.1 = last.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_delayed_copy_correlates_at_its_lag_and_noise_does_not() {
        // 8 kHz: a voice-like chirp mixed into music 23 samples later at 0.7
        let voice: Vec<f32> = (0..4_000).map(|i| (i as f32 * 0.0021).sin().abs().sqrt() * (0.2 * i as f32 + 0.00005 * (i * i) as f32).sin()).collect();
        let music: Vec<f32> = (0..4_100).map(|i| 0.4 * (i as f32 * 0.013).sin() + 0.2 * (i as f32 * 0.17).cos()).collect();
        let mixed: Vec<f32> = (0..4_100).map(|i| music[i] + if i >= 23 && i - 23 < voice.len() { 0.7 * voice[i - 23] } else { 0.0 }).collect();
        let (lag, r) = xcorr_peak(&voice, &mixed, 80);
        assert_eq!(lag, 23);
        assert!(r > 0.5, "{r}");
        let (_, r_music) = xcorr_peak(&voice, &music, 80);
        assert!(r_music < 0.2, "{r_music}");
        assert_eq!(xcorr_peak(&[0.0; 32], &mixed, 4), (0, 0.0));
    }

    #[test]
    fn clipped_runs_become_spans_and_close_ones_merge() {
        let mut pcm = vec![0.2f32; 16_000];
        for v in &mut pcm[1_600..1_640] {
            *v = 1.0;
        }
        for v in &mut pcm[1_700..1_720] {
            *v = -1.0;
        }
        pcm[8_000] = 1.0;
        for v in &mut pcm[12_000..12_400] {
            *v = 0.9995;
        }
        // 16 kHz: 100 ms ~ 107.5 ms (the two runs 3.75 ms apart merge), a single clipped sample is no span, 750 ms ~ 775 ms
        assert_eq!(clip_spans(&pcm, 16_000, 0.999, 3, 10), vec![(100, 107), (750, 775)]);
        assert!(clip_spans(&pcm, 0, 0.999, 3, 10).is_empty());
    }
}
