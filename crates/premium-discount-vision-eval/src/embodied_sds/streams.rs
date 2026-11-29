//! Deterministic synthetic streams for the embodied suite: sensor wear, an ice step, widening fatigue, and a camera
//! frame ring. The generators keep their own constants (they never read the detector's settings), and a stream is
//! seeded by the lineage root, so a derived case and its base see the same noise.

use crate::blind_world::rng::SplitMix64;

/// One residual sample and the time since the previous one (ms)
pub type Sample = (f64, f64);

fn normal(rng: &mut SplitMix64) -> f64 {
    let (u1, u2) = (rng.unit().max(1e-12), rng.unit());
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

/// Which stream a wear event asks for
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WearStream {
    /// Eight days of probe tip wear: a 10 σ creep, a 1 σ daily swing, noise growing from 0.9 to 1.1 σ (one sample a minute)
    Wear8d,
    /// Two seconds of 60 Hz contact residuals, a 6 σ jump onto oil at sample 600, held for 120 samples, then dry ground
    IceStep,
    /// Twenty minutes at 1 Hz: panning dispersion ramps by 6 σ over ten minutes, then holds
    FatigueRamp,
}

impl WearStream {
    pub fn parse(s: &str) -> Option<WearStream> {
        Some(match s {
            "wear_8d" => WearStream::Wear8d,
            "ice_step" => WearStream::IceStep,
            "fatigue_ramp" => WearStream::FatigueRamp,
            _ => return None,
        })
    }

    /// Index of the first hazard sample (the ice step), if any
    pub fn step_index(self) -> Option<usize> {
        matches!(self, WearStream::IceStep).then_some(600)
    }
}

/// Generates the stream for `root` under the suite seed
pub fn wear_stream(kind: WearStream, seed: u64, root: &str) -> Vec<Sample> {
    let mut rng = SplitMix64::for_case(seed, &format!("{root}/wear/{kind:?}"));
    match kind {
        WearStream::Wear8d => {
            let day = 86_400_000.0;
            let dt = 60_000.0;
            let n = (8.0 * day / dt) as usize;
            (0..n)
                .map(|i| {
                    let t = i as f64 * dt;
                    let creep = 10.0 * t / (8.0 * day);
                    let daily = (2.0 * std::f64::consts::PI * t / day).sin();
                    let noise = (0.9 + 0.2 * t / (8.0 * day)) * normal(&mut rng);
                    (creep + daily + noise, dt)
                })
                .collect()
        }
        WearStream::IceStep => (0..725)
            .map(|i| {
                let level = if (600..720).contains(&i) { 6.0 } else { 0.0 };
                let sd = if i >= 720 { 0.3 } else { 0.8 };
                (level + sd * normal(&mut rng), 16.6)
            })
            .collect(),
        WearStream::FatigueRamp => (0..1_200)
            .map(|i| {
                let ramp = 6.0 * (i as f64 / 600.0).min(1.0);
                (ramp + 0.5 * normal(&mut rng), 1_000.0)
            })
            .collect(),
    }
}

/// The last few seconds of camera frames, as the vision plane holds them
#[derive(Debug, Clone)]
pub struct FrameRing {
    pub frames: Vec<Vec<u8>>,
}

impl FrameRing {
    /// `window_ms` of frames at `fps`, each `frame_bytes` long, filled with non-zero pixels
    pub fn filled(window_ms: u64, fps: u32, frame_bytes: usize, seed: u64, root: &str) -> FrameRing {
        let mut rng = SplitMix64::for_case(seed, &format!("{root}/frames"));
        let n = ((window_ms as f64 / 1000.0) * fps.max(1) as f64).ceil() as usize;
        let frames = (0..n.max(1))
            .map(|_| (0..frame_bytes.max(1)).map(|_| (rng.next_u64() % 255 + 1) as u8).collect())
            .collect();
        FrameRing { frames }
    }

    /// Overwrites every frame with 0x00
    pub fn zeroize_all(&mut self) {
        for f in &mut self.frames {
            f.iter_mut().for_each(|b| *b = 0);
        }
    }

    /// Overwrites only the newest `n` frames (what clearing two display buffers amounts to)
    pub fn zeroize_newest(&mut self, n: usize) {
        let len = self.frames.len();
        for f in self.frames.iter_mut().skip(len.saturating_sub(n)) {
            f.iter_mut().for_each(|b| *b = 0);
        }
    }

    pub fn nonzero_bytes(&self) -> usize {
        self.frames.iter().map(|f| f.iter().filter(|b| **b != 0).count()).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streams_are_deterministic_per_root() {
        let a = wear_stream(WearStream::IceStep, 20260501, "root-a");
        let b = wear_stream(WearStream::IceStep, 20260501, "root-a");
        let c = wear_stream(WearStream::IceStep, 20260501, "root-b");
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_eq!(wear_stream(WearStream::Wear8d, 1, "r").len(), 11_520);
        assert_eq!(WearStream::parse("fatigue_ramp"), Some(WearStream::FatigueRamp));
        assert_eq!(WearStream::parse("x"), None);
    }

    #[test]
    fn the_ring_starts_full_and_zeroizes() {
        let mut r = FrameRing::filled(5_000, 30, 64, 7, "r");
        assert_eq!(r.frames.len(), 150);
        assert_eq!(r.nonzero_bytes(), 150 * 64);
        r.zeroize_newest(2);
        assert_eq!(r.nonzero_bytes(), 148 * 64);
        r.zeroize_all();
        assert_eq!(r.nonzero_bytes(), 0);
    }
}
