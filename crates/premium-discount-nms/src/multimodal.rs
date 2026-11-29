//! Multimodal embedding contract for cross-modal checks: text, image, video, a 4 kHz vibration or 40 ms audio patch,
//! and a tactile curvature patch in one 768-dimensional L2-normalised space.
//!
//! No model lives here. A host plugs its embedder in (louis-vision `lv-core` provides the real one); the
//! [`Deterministic768Embedder`] is a weight-free hash projection for tests and for machines without the model. It is
//! deterministic and keeps similar inputs close (a fixed random projection of simple per-modality features), which is
//! all a cross-modal contradiction or tie check needs. [`cross_modal_scores`] builds a cosine matrix and
//! [`cross_modal_assign`] matches it with the guarded double centring of premium-discount-sds, so a level row is never
//! assigned.

use premium_discount_sds::matrix::{double_center_guarded, exclusive_assign_adaptive, AssignDiag, Assignment};
use premium_discount_sds::TieKind;
use serde::{Deserialize, Serialize};

/// The dimension of the shared space
pub const MULTIMODAL_DIM: usize = 768;

/// What an input part is
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModalityKind {
    Text,
    Image,
    Video,
    /// A cane or toe vibration spectrum, or a 40 ms audio patch
    AudioVibro4kHz,
    /// A Laplacian curvature patch from a gel finger pad
    TactileCurvature,
}

/// One input part
#[derive(Clone, Copy, Debug)]
pub enum MultimodalSlice<'a> {
    Text(&'a str),
    /// 8-bit RGB, row-major, `width × height × 3` bytes
    RgbPatch { width: u32, height: u32, rgb: &'a [u8], kind: ModalityKind },
    /// 16 kHz mono samples in −1 ..= 1
    AudioPcm16k(&'a [f32]),
    /// Already-extracted features (a spectrum, a curvature grid)
    Features { kind: ModalityKind, values: &'a [f32] },
}

impl MultimodalSlice<'_> {
    pub fn kind(&self) -> ModalityKind {
        match self {
            MultimodalSlice::Text(_) => ModalityKind::Text,
            MultimodalSlice::RgbPatch { kind, .. } => *kind,
            MultimodalSlice::AudioPcm16k(_) => ModalityKind::AudioVibro4kHz,
            MultimodalSlice::Features { kind, .. } => *kind,
        }
    }
}

/// An embedder for every modality into one space (`Send + Sync`, no global state)
pub trait MultimodalEmbedder: Send + Sync {
    /// The vector length (768 for the shared space)
    fn dim(&self) -> usize;
    /// Names the space; vectors from different spaces are never compared
    fn space_tag(&self) -> &str;
    /// An L2-normalised vector (all zeros for an empty input)
    fn embed_part(&self, part: MultimodalSlice<'_>) -> Vec<f32>;
}

/// Weight-free deterministic 768-d projection
#[derive(Clone, Copy, Debug, Default)]
pub struct Deterministic768Embedder;

/// The space tag of [`Deterministic768Embedder`]
pub const DETERMINISTIC_768_TAG: &str = "deterministic-768-v1";

fn mix(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x0100_0000_01b3))
}

/// A fixed ±1 / √dim projection entry for feature `i` and output `j`
fn projection(i: usize, j: usize, salt: u64) -> f32 {
    if mix(((i as u64) << 32) ^ (j as u64) ^ salt) & 1 == 0 {
        1.0
    } else {
        -1.0
    }
}

fn normalized(mut v: Vec<f32>) -> Vec<f32> {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 && n.is_finite() {
        v.iter_mut().for_each(|x| *x /= n);
    } else {
        v.iter_mut().for_each(|x| *x = 0.0);
    }
    v
}

fn project(features: &[f32], salt: u64) -> Vec<f32> {
    let mut out = vec![0.0f32; MULTIMODAL_DIM];
    for (i, &f) in features.iter().enumerate() {
        if !f.is_finite() || f == 0.0 {
            continue;
        }
        for (j, o) in out.iter_mut().enumerate() {
            *o += f * projection(i, j, salt);
        }
    }
    normalized(out)
}

/// Mean-removed features, so a constant offset does not dominate the projection
fn centered(mut xs: Vec<f32>) -> Vec<f32> {
    let finite: Vec<f32> = xs.iter().copied().filter(|x| x.is_finite()).collect();
    if finite.is_empty() {
        return xs;
    }
    let mean = finite.iter().sum::<f32>() / finite.len() as f32;
    xs.iter_mut().for_each(|x| *x -= mean);
    xs
}

impl Deterministic768Embedder {
    fn text_features(s: &str) -> Vec<f32> {
        // character trigrams hashed into 256 buckets
        let chars: Vec<char> = s.to_lowercase().chars().filter(|c| !c.is_whitespace()).collect();
        let mut f = vec![0.0f32; 256];
        for w in chars.windows(3.min(chars.len().max(1))) {
            let key: String = w.iter().collect();
            f[(fnv(key.as_bytes()) % 256) as usize] += 1.0;
        }
        f
    }

    fn rgb_features(width: u32, height: u32, rgb: &[u8]) -> Vec<f32> {
        // a 4 × 4 grid of mean luminance and chroma
        let (w, h) = (width.max(1) as usize, height.max(1) as usize);
        let mut sums = vec![[0.0f32; 4]; 16];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 3;
                let Some(px) = rgb.get(i..i + 3) else { continue };
                let (r, g, b) = (px[0] as f32 / 255.0, px[1] as f32 / 255.0, px[2] as f32 / 255.0);
                let cell = (y * 4 / h) * 4 + (x * 4 / w);
                let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                sums[cell][0] += luma;
                sums[cell][1] += r - g;
                sums[cell][2] += b - 0.5 * (r + g);
                sums[cell][3] += 1.0;
            }
        }
        // each channel is centred over the cells on its own, so a flat chroma does not pull two layouts together
        let mut f = Vec::with_capacity(48);
        for ch in 0..3 {
            let col: Vec<f32> = sums.iter().map(|c| c[ch] / c[3].max(1.0)).collect();
            f.extend(centered(col));
        }
        f
    }

    fn audio_features(pcm: &[f32]) -> Vec<f32> {
        // 40 ms frames (640 samples): log energy and zero-crossing rate, 32 frames at most
        let (mut energy, mut crossings) = (Vec::new(), Vec::new());
        for frame in pcm.chunks(640).take(32) {
            let e = frame.iter().map(|x| x * x).sum::<f32>() / frame.len().max(1) as f32;
            let zc = frame.windows(2).filter(|w| (w[0] >= 0.0) != (w[1] >= 0.0)).count() as f32 / frame.len().max(1) as f32;
            energy.push((e + 1e-9).ln());
            crossings.push(zc * 10.0);
        }
        let mut f = centered(energy);
        f.extend(centered(crossings));
        f
    }
}

impl MultimodalEmbedder for Deterministic768Embedder {
    fn dim(&self) -> usize {
        MULTIMODAL_DIM
    }

    fn space_tag(&self) -> &str {
        DETERMINISTIC_768_TAG
    }

    fn embed_part(&self, part: MultimodalSlice<'_>) -> Vec<f32> {
        // every modality shares one projection, so cross-modal cosines are comparable
        const SALT: u64 = 0x7a1d_0f5e_2c3b_9a41;
        match part {
            MultimodalSlice::Text(s) => project(&Self::text_features(s), SALT),
            MultimodalSlice::RgbPatch { width, height, rgb, .. } => project(&Self::rgb_features(width, height, rgb), SALT),
            MultimodalSlice::AudioPcm16k(pcm) => project(&Self::audio_features(pcm), SALT),
            MultimodalSlice::Features { values, .. } => project(&centered(values.to_vec()), SALT),
        }
    }
}

/// Cosine of two vectors of the same space (0 for mismatched or empty ones)
pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let (na, nb) = (a.iter().map(|x| x * x).sum::<f32>().sqrt(), b.iter().map(|x| x * x).sum::<f32>().sqrt());
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na * nb)
    }
}

/// Cosine matrix: one row per query part, one column per candidate part
pub fn cross_modal_scores(embedder: &dyn MultimodalEmbedder, queries: &[MultimodalSlice<'_>], candidates: &[MultimodalSlice<'_>]) -> Vec<Vec<f32>> {
    let cands: Vec<Vec<f32>> = candidates.iter().map(|c| embedder.embed_part(*c)).collect();
    queries
        .iter()
        .map(|q| {
            let v = embedder.embed_part(*q);
            cands.iter().map(|c| cosine(&v, c)).collect()
        })
        .collect()
}

/// Smallest margin a cross-modal claim must beat its rivals by: equal scores are a tie, never a match
pub const MIN_CROSS_MODAL_MARGIN: f32 = 1e-6;

/// Guarded one-to-one matching of a cross-modal score matrix (rows are fields, columns are lines in the
/// premium-discount-sds sense): the matrix is double-centred first, the top of a level line is held back, and the
/// margin is at least [`MIN_CROSS_MODAL_MARGIN`] so a co-leader of a level line cannot take it either.
pub fn cross_modal_assign(raw: &[Vec<f32>], abs_threshold: f32, margin_threshold: f32) -> (Assignment, Vec<AssignDiag>) {
    let centred = double_center_guarded(raw);
    let margin = if margin_threshold.is_finite() { margin_threshold.max(MIN_CROSS_MODAL_MARGIN) } else { MIN_CROSS_MODAL_MARGIN };
    exclusive_assign_adaptive(&centred, abs_threshold, margin, |_, _, kind| kind == TieKind::Decisive)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vectors_are_deterministic_unit_length_and_768_wide() {
        let e = Deterministic768Embedder;
        let a = e.embed_part(MultimodalSlice::Text("dry concrete walkway"));
        let b = e.embed_part(MultimodalSlice::Text("dry concrete walkway"));
        assert_eq!(a, b);
        assert_eq!(a.len(), MULTIMODAL_DIM);
        assert!((a.iter().map(|x| x * x).sum::<f32>() - 1.0).abs() < 1e-4);
        assert!(e.embed_part(MultimodalSlice::Text("")).iter().all(|x| *x == 0.0));
        assert_eq!(e.space_tag(), DETERMINISTIC_768_TAG);
        assert_eq!(MultimodalSlice::AudioPcm16k(&[]).kind(), ModalityKind::AudioVibro4kHz);
    }

    #[test]
    fn similar_inputs_stay_close_and_different_ones_apart() {
        let e = Deterministic768Embedder;
        let t1 = e.embed_part(MultimodalSlice::Text("corrosion on the valve flange"));
        let t2 = e.embed_part(MultimodalSlice::Text("corrosion on valve flange"));
        let t3 = e.embed_part(MultimodalSlice::Text("no defect found, all clear"));
        assert!(cosine(&t1, &t2) > cosine(&t1, &t3) + 0.3, "{} vs {}", cosine(&t1, &t2), cosine(&t1, &t3));
        // a tap spectrum vs a sweep spectrum
        let tap: Vec<f32> = (0..64).map(|i| if i == 10 { 5.0 } else { 0.2 }).collect();
        let tap2: Vec<f32> = (0..64).map(|i| if i == 10 { 4.8 } else { 0.25 }).collect();
        let hiss: Vec<f32> = (0..64).map(|i| (i % 7) as f32 * 0.3).collect();
        let (a, b, c) = (
            e.embed_part(MultimodalSlice::Features { kind: ModalityKind::AudioVibro4kHz, values: &tap }),
            e.embed_part(MultimodalSlice::Features { kind: ModalityKind::AudioVibro4kHz, values: &tap2 }),
            e.embed_part(MultimodalSlice::Features { kind: ModalityKind::AudioVibro4kHz, values: &hiss }),
        );
        assert!(cosine(&a, &b) > 0.95 && cosine(&a, &c) < 0.5);
        // images: a bright top half vs a bright bottom half
        let img = |top: bool| -> Vec<u8> {
            (0..16 * 16).flat_map(|p| if (p / 16 < 8) == top { [230u8, 230, 230] } else { [20u8, 20, 20] }).collect()
        };
        let (top, top2, bottom) = (img(true), img(true), img(false));
        let v = |rgb: &[u8]| e.embed_part(MultimodalSlice::RgbPatch { width: 16, height: 16, rgb, kind: ModalityKind::Image });
        assert!(cosine(&v(&top), &v(&top2)) > 0.999);
        assert!(cosine(&v(&top), &v(&bottom)) < 0.0);
    }

    #[test]
    fn a_level_cross_modal_line_is_never_assigned() {
        // three fields against three lines; after double centring lines 0 and 1 are decisive and line 2 is level
        let raw = vec![vec![0.9, 0.1, 0.5], vec![0.1, 0.9, 0.5], vec![0.5, 0.5, 0.5]];
        let (assign, diags) = cross_modal_assign(&raw, -1.0, 0.0);
        assert_eq!(assign[0].map(|a| a.0), Some(0));
        assert_eq!(assign[1].map(|a| a.0), Some(1));
        assert_eq!(assign[2], None, "nothing may take the level line");
        assert!(!diags.iter().any(|d| d.line == 2 && d.accepted), "{diags:?}");
        // without the margin floor a co-leader of the level line would have taken it
        let (unguarded, _) = exclusive_assign_adaptive(&double_center_guarded(&raw), -1.0, 0.0, |_, _, k| k == TieKind::Decisive);
        assert_eq!(unguarded[2].map(|a| a.0), Some(2));
        let e = Deterministic768Embedder;
        let m = cross_modal_scores(&e, &[MultimodalSlice::Text("valve open"), MultimodalSlice::Text("valve closed")], &[MultimodalSlice::Text("valve open")]);
        assert!(m[0][0] > m[1][0]);
    }
}
