//! Tells profanity from clean text by dot product, in any language EmbeddingGemma 2 reads.
//!
//! The frozen text model gives one vector per piece (token) of a text and one for the whole. This
//! head turns each into a short vector of length 1 and compares it, by dot product, with directions
//! learned from synthetic and real texts: closest bad direction minus closest good one. A text is
//! as bad as its worst piece. There is no list of words here: what the head knows is in its weights
//! file (louis-vision `tools/distill/safety_head.py` trains and exports it).

use std::collections::HashMap;

use anyhow::{bail, ensure, Context, Result};

/// Width of the token vectors of EmbeddingGemma 2.
pub const PIECE_DIM: usize = 512;
/// Width of its sentence vector.
pub const SENTENCE_DIM: usize = 768;
/// Pieces on either side that a piece is looked at together with.
const REACH: usize = 2;

struct Linear {
    weight: Vec<f32>,
    bias: Vec<f32>,
    inp: usize,
}

impl Linear {
    fn out(&self) -> usize {
        self.bias.len()
    }

    fn apply(&self, x: &[f32]) -> Vec<f32> {
        debug_assert_eq!(x.len(), self.inp);
        self.weight.chunks_exact(self.inp).zip(&self.bias).map(|(row, b)| dot(row, x) + b).collect()
    }
}

struct Pieces {
    a: Linear,
    /// `[channels, 2 * REACH + 1]`: every channel looks at its own neighbours.
    near: Linear,
    b: Linear,
}

/// The head. [`SafetyHead::score`] is positive for profanity once the threshold is taken off.
pub struct SafetyHead {
    pieces: Option<Pieces>,
    sentence: Option<(Linear, Linear)>,
    bad: Vec<f32>,
    good: Vec<f32>,
    width: usize,
    scale: f32,
    bias: f32,
    mix: [f32; 2],
    threshold: f32,
    taps: String,
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn unit(v: &mut [f32]) {
    let n = dot(v, v).sqrt().max(1e-12);
    v.iter_mut().for_each(|x| *x /= n);
}

/// Exact GELU through the error function (Abramowitz and Stegun 7.1.26, error below 1.5e-7).
fn gelu(v: &mut [f32]) {
    for x in v {
        let z = *x as f64 / std::f64::consts::SQRT_2;
        let t = 1.0 / (1.0 + 0.327_591_1 * z.abs());
        let tail = t * (0.254_829_592 + t * (-0.284_496_736 + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429)))) * (-z * z).exp();
        let erf = if z >= 0.0 { 1.0 - tail } else { tail - 1.0 };
        *x = (*x as f64 * 0.5 * (1.0 + erf)) as f32;
    }
}

/// A soft maximum: the largest value, a little more if others come close.
fn soft_max(values: impl Iterator<Item = f32> + Clone, sharp: f32) -> f32 {
    let top = values.clone().fold(f32::NEG_INFINITY, f32::max);
    top + values.map(|v| (sharp * (v - top)).exp()).sum::<f32>().ln() / sharp
}

impl SafetyHead {
    /// Read the weights file (safetensors, F32 only).
    pub fn from_safetensors(bytes: &[u8]) -> Result<Self> {
        let (mut tensors, meta) = read_safetensors(bytes)?;
        let mut take = |name: &str| tensors.remove(name).with_context(|| format!("the safety head has no {name}"));
        let mut linear = |name: &str| -> Result<Linear> {
            let (shape, weight) = take(&format!("{name}.weight"))?;
            let (_, bias) = take(&format!("{name}.bias"))?;
            let inp = *shape.last().context("a weight without a shape")?;
            ensure!(inp > 0 && weight.len() == inp * bias.len(), "{name}: {shape:?} does not fit {} outputs", bias.len());
            Ok(Linear { weight, bias, inp })
        };
        let on = |key: &str| meta.get(key).is_none_or(|v| v == "True");
        let pieces = on("pieces").then(|| -> Result<Pieces> { Ok(Pieces { a: linear("a")?, near: linear("near")?, b: linear("b")? }) }).transpose()?;
        let sentence = on("sentence").then(|| -> Result<_> { Ok((linear("sa")?, linear("sb")?)) }).transpose()?;
        let (shape, bad) = take("bad")?;
        let (_, good) = take("good")?;
        let width = *shape.last().context("directions without a shape")?;
        ensure!(width > 0 && bad.len() % width == 0 && good.len() % width == 0, "directions of uneven length");
        for out in [pieces.as_ref().map(|p| p.b.out()), sentence.as_ref().map(|s| s.1.out())].into_iter().flatten() {
            ensure!(out == width, "the head answers with {out} numbers, the directions have {width}");
        }
        if let Some(p) = &pieces {
            ensure!(p.a.inp % PIECE_DIM == 0 && p.near.inp == 2 * REACH + 1 && p.near.out() == p.a.out() && p.b.inp == p.a.out(), "the piece layers do not fit together");
        }
        if let Some((sa, sb)) = &sentence {
            ensure!(sa.inp == SENTENCE_DIM && sb.inp == sa.out(), "the sentence layers do not fit together");
        }
        let mut one = |name: &str| -> Result<f32> { take(name)?.1.first().copied().with_context(|| format!("{name} is empty")) };
        let (scale, bias, threshold) = (one("scale")?.exp(), one("bias")?, one("threshold")?);
        let mix = take("mix")?.1;
        ensure!(mix.len() == 2, "mix has {} numbers", mix.len());
        Ok(SafetyHead { pieces, sentence, bad, good, width, scale, bias, mix: [mix[0].exp(), mix[1].exp()], threshold, taps: meta.get("layers").cloned().unwrap_or_else(|| "final".into()) })
    }

    /// Which layers the piece vectors must come from, for example `final` or `11,final`; empty when
    /// the head looks at the sentence vector only.
    pub fn layers(&self) -> &str {
        if self.pieces.is_some() { &self.taps } else { "" }
    }

    fn against(&self, mut z: Vec<f32>) -> f32 {
        unit(&mut z);
        let top = |rows: &[f32]| {
            let near: Vec<f32> = rows.chunks_exact(self.width).map(|r| dot(r, &z)).collect();
            soft_max(near.iter().copied(), 10.0)
        };
        top(&self.bad) - top(&self.good)
    }

    fn worst_piece(&self, p: &Pieces, pieces: &[f32]) -> f32 {
        let h: Vec<Vec<f32>> = pieces
            .chunks_exact(p.a.inp)
            .map(|x| {
                let n = x.len() as f32;
                let mean = x.iter().sum::<f32>() / n;
                let spread = (x.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / n + 1e-5).sqrt();
                let mut h = p.a.apply(&x.iter().map(|v| (v - mean) / spread).collect::<Vec<_>>());
                gelu(&mut h);
                h
            })
            .collect();
        let each: Vec<f32> = (0..h.len())
            .map(|t| {
                let mut beside: Vec<f32> = (0..p.near.out())
                    .map(|c| {
                        let row = &p.near.weight[c * p.near.inp..(c + 1) * p.near.inp];
                        let around = row.iter().enumerate().filter_map(|(k, w)| (t + k).checked_sub(REACH).and_then(|i| h.get(i)).map(|v| w * v[c]));
                        around.sum::<f32>() + p.near.bias[c]
                    })
                    .collect();
                gelu(&mut beside);
                beside.iter_mut().zip(&h[t]).for_each(|(a, b)| *a += b);
                self.against(p.b.apply(&beside))
            })
            .collect();
        soft_max(each.iter().copied(), 8.0)
    }

    /// `pieces`: the vectors of the text's own tokens one after the other (without prompt and end
    /// mark), those of several layers side by side; `sentence`: the vector of the whole text.
    /// Above 0 means profanity.
    pub fn score(&self, pieces: &[f32], sentence: &[f32]) -> Result<f32> {
        let mut out = 0.0;
        if let Some(p) = &self.pieces {
            if pieces.is_empty() || pieces.len() % p.a.inp != 0 {
                bail!("{} numbers are not whole pieces of {}", pieces.len(), p.a.inp);
            }
            out += self.mix[0] * self.worst_piece(p, pieces);
        }
        if let Some((sa, sb)) = &self.sentence {
            ensure!(sentence.len() == SENTENCE_DIM, "a sentence vector has {SENTENCE_DIM} numbers, not {}", sentence.len());
            let n = dot(sentence, sentence).sqrt().max(1e-12);
            let mut h = sa.apply(&sentence.iter().map(|v| v / n * (SENTENCE_DIM as f32).sqrt()).collect::<Vec<_>>());
            gelu(&mut h);
            out += self.mix[1] * self.against(sb.apply(&h));
        }
        Ok(self.scale * out + self.bias - self.threshold)
    }
}

type Tensors = HashMap<String, (Vec<usize>, Vec<f32>)>;

fn read_safetensors(bytes: &[u8]) -> Result<(Tensors, HashMap<String, String>)> {
    let size = bytes.get(..8).context("the weights file is too short")?;
    let head = u64::from_le_bytes(size.try_into()?) as usize;
    let end = head.checked_add(8).filter(|e| *e <= bytes.len()).context("the weights file is cut off")?;
    let header: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&bytes[8..end])?;
    let (mut tensors, mut meta) = (Tensors::new(), HashMap::new());
    for (name, info) in header {
        if name == "__metadata__" {
            meta = serde_json::from_value(info)?;
            continue;
        }
        ensure!(info["dtype"] == "F32", "{name} is {}, only F32 is read", info["dtype"]);
        let shape: Vec<usize> = serde_json::from_value(info["shape"].clone())?;
        let place: [usize; 2] = serde_json::from_value(info["data_offsets"].clone())?;
        let data = bytes[end..].get(place[0]..place[1]).with_context(|| format!("{name} lies outside the file"))?;
        ensure!(data.len() == 4 * shape.iter().product::<usize>(), "{name}: {shape:?} does not fit {} bytes", data.len());
        let values: Vec<f32> = data.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        ensure!(values.iter().all(|v| v.is_finite()), "{name} holds a number that is not finite");
        tensors.insert(name, (shape, values));
    }
    Ok((tensors, meta))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(tensors: &[(&str, Vec<usize>, Vec<f32>)], meta: &[(&str, &str)]) -> Vec<u8> {
        let (mut header, mut data) = (serde_json::Map::new(), Vec::new());
        header.insert("__metadata__".into(), serde_json::json!(meta.iter().copied().collect::<HashMap<_, _>>()));
        for (name, shape, values) in tensors {
            let start = data.len();
            values.iter().for_each(|v| data.extend(v.to_le_bytes()));
            header.insert(name.to_string(), serde_json::json!({ "dtype": "F32", "shape": shape, "data_offsets": [start, data.len()] }));
        }
        let header = serde_json::to_vec(&header).unwrap();
        [(header.len() as u64).to_le_bytes().to_vec(), header, data].concat()
    }

    /// A head of two numbers per piece: it passes the first two inputs on, bad is the first axis.
    fn small(pieces: bool, sentence: bool) -> Vec<u8> {
        let pass = |inp: usize| (0..2 * inp).map(|i| if i == 0 || i == inp + 1 { 4.0 } else { 0.0 }).collect::<Vec<f32>>();
        let same = vec![1.0, 0.0, 0.0, 1.0];
        let name = |on: bool| if on { "True" } else { "False" };
        file(
            &[
                ("a.weight", vec![2, PIECE_DIM], pass(PIECE_DIM)), ("a.bias", vec![2], vec![0.0; 2]),
                ("near.weight", vec![2, 1, 5], vec![0.0; 10]), ("near.bias", vec![2], vec![0.0; 2]),
                ("b.weight", vec![2, 2], same.clone()), ("b.bias", vec![2], vec![0.0; 2]),
                ("sa.weight", vec![2, SENTENCE_DIM], pass(SENTENCE_DIM)), ("sa.bias", vec![2], vec![0.0; 2]),
                ("sb.weight", vec![2, 2], same), ("sb.bias", vec![2], vec![0.0; 2]),
                ("bad", vec![1, 2], vec![1.0, 0.0]), ("good", vec![1, 2], vec![0.0, 1.0]),
                ("scale", vec![], vec![0.0]), ("bias", vec![], vec![0.0]), ("mix", vec![2], vec![0.0; 2]), ("threshold", vec![1], vec![0.5]),
            ],
            &[("pieces", name(pieces)), ("sentence", name(sentence)), ("layers", "final")],
        )
    }

    fn along(axis: usize, size: usize) -> Vec<f32> {
        (0..size).map(|i| f32::from(i == axis)).collect()
    }

    #[test]
    fn one_bad_piece_makes_the_text_bad() {
        let head = SafetyHead::from_safetensors(&small(true, false)).unwrap();
        let (bad, good) = (along(0, PIECE_DIM), along(1, PIECE_DIM));
        let clean = head.score(&[good.clone(), good.clone(), good.clone()].concat(), &[]).unwrap();
        let one = head.score(&[good.clone(), bad, good].concat(), &[]).unwrap();
        assert!(clean < 0.0 && one > 0.0, "{clean} {one}");
        assert_eq!(head.layers(), "final");
    }

    #[test]
    fn the_sentence_vector_is_compared_whatever_its_length() {
        let head = SafetyHead::from_safetensors(&small(false, true)).unwrap();
        let bad = head.score(&[], &along(0, SENTENCE_DIM)).unwrap();
        let longer: Vec<f32> = along(0, SENTENCE_DIM).iter().map(|v| v * 7.0).collect();
        assert!(bad > 0.0 && (head.score(&[], &longer).unwrap() - bad).abs() < 1e-5);
        assert!(head.score(&[], &along(1, SENTENCE_DIM)).unwrap() < 0.0);
        assert_eq!(head.layers(), "");
    }

    #[test]
    fn broken_files_and_inputs_are_refused() {
        let whole = small(true, true);
        assert!(SafetyHead::from_safetensors(&whole[..whole.len() - 4]).is_err());
        assert!(SafetyHead::from_safetensors(&[1, 2, 3]).is_err());
        let head = SafetyHead::from_safetensors(&whole).unwrap();
        assert!(head.score(&[0.0; 7], &along(0, SENTENCE_DIM)).is_err());
        assert!(head.score(&along(0, PIECE_DIM), &[0.0; 3]).is_err());
    }
}
