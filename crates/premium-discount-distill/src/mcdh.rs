//! MCDH-X: MetaCheckpointDistillHead-Cross.
//!
//! Pure value-type inference (no GPU runtime required) with an optional safetensors
//! loader behind the `candle` feature. The architecture manifest is fixed so Python
//! training and Rust inference can be checked for exact parameter/tensor parity.

use serde::{Deserialize, Serialize};

use premium_discount_schema::SlotPresence;

pub const MCDH_INPUT_DIM: usize = 1536;
pub const MCDH_HIDDEN_DIM: usize = 1024;
pub const MCDH_BLOCK_DIM: usize = 1152;
pub const MCDH_OUTPUT_DIM: usize = 768;
pub const MCDH_BLOCKS: usize = 3;
pub const MCDH_WEIGHT_PARAMS: usize = 5_898_240;
pub const MCDH_EXTRA_PARAMS: usize = 18_432;
pub const MCDH_PARAM_COUNT: usize = MCDH_WEIGHT_PARAMS + MCDH_EXTRA_PARAMS;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McdhInput {
    pub slot_v: Vec<f32>,
    pub slot_s: Vec<f32>,
    pub slot_x: Vec<f32>,
    pub slot_t: Vec<f32>,
    pub presence: SlotPresence,
    /// 0..7 macro/micro topology stage; 7 means no topology embedding.
    pub topo_stage: usize,
}

impl McdhInput {
    pub fn zero(presence: SlotPresence) -> Self {
        Self {
            slot_v: vec![0.0; 768],
            slot_s: vec![0.0; 384],
            slot_x: vec![0.0; 256],
            slot_t: vec![0.0; 128],
            presence,
            topo_stage: 7,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McdhOutput {
    pub z64: Vec<f32>,
    pub z256: Vec<f32>,
    pub z768: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct McdhBlock {
    pub weight: Vec<f32>, // [1152, 1024]
    pub bias: Vec<f32>,   // [1152]
}

#[derive(Debug, Clone)]
pub struct McdhHead {
    pub input_weight: Vec<f32>, // [1024, 1536]
    pub input_bias: Vec<f32>,
    pub blocks: Vec<McdhBlock>,
    pub output_weight: Vec<f32>, // [768, 1024]
    pub output_bias: Vec<f32>,
    pub slot_norm: [Vec<f32>; 4],
    pub slot_gate: [Vec<f32>; 4],
    /// Six additional per-slot affine/residual vectors (6 x 1,536 = 9,216).
    pub slot_aux: Vec<Vec<f32>>,
    pub topo_embed: Vec<f32>, // [7, 128]
}

fn lcg(seed: &mut u64) -> f32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let u = ((*seed >> 40) as f32) / (1u64 << 24) as f32;
    (u - 0.5) * 0.04
}

fn linear(input: &[f32], weight: &[f32], bias: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; out_dim];
    for o in 0..out_dim {
        let row = &weight[o * in_dim..(o + 1) * in_dim];
        let mut acc = bias[o] as f64;
        for i in 0..in_dim {
            acc += (row[i] as f64) * (input[i] as f64);
        }
        out[o] = acc as f32;
    }
    out
}

fn rms_norm(input: &[f32], weight: &[f32]) -> Vec<f32> {
    let mean_sq = input.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / input.len() as f64;
    let inv = 1.0 / (mean_sq + 1e-6).sqrt();
    input
        .iter()
        .zip(weight)
        .map(|(&x, &w)| ((x as f64 * inv) as f32) * w)
        .collect()
}

fn unit_prefix(values: &[f32], dim: usize) -> Vec<f32> {
    let mut out = values[..dim].to_vec();
    let norm = out
        .iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum::<f64>()
        .sqrt();
    if norm > 1e-12 {
        for x in &mut out {
            *x = ((*x as f64) / norm) as f32;
        }
    }
    out
}

fn fixed_fanout(input: &[f32], out_dim: usize) -> Vec<f32> {
    (0..out_dim).map(|i| input[i % input.len()]).collect()
}

impl McdhHead {
    pub fn synthetic_for_tests(seed: u64) -> Self {
        let mut s = seed.max(1);
        let mut make = |n: usize| (0..n).map(|_| lcg(&mut s)).collect::<Vec<_>>();
        let slot_norm = [
            vec![1.0; 768],
            vec![1.0; 384],
            vec![1.0; 256],
            vec![1.0; 128],
        ];
        let slot_gate = [
            vec![0.0; 768],
            vec![0.0; 384],
            vec![0.0; 256],
            vec![0.0; 128],
        ];
        let slot_aux = (0..24)
            .map(|i| vec![0.0; [768, 384, 256, 128][i / 6]])
            .collect::<Vec<_>>();
        let blocks = (0..MCDH_BLOCKS)
            .map(|_| McdhBlock {
                weight: make(MCDH_BLOCK_DIM * MCDH_HIDDEN_DIM),
                bias: vec![0.0; MCDH_BLOCK_DIM],
            })
            .collect();
        Self {
            input_weight: make(MCDH_HIDDEN_DIM * MCDH_INPUT_DIM),
            input_bias: vec![0.0; MCDH_HIDDEN_DIM],
            blocks,
            output_weight: make(MCDH_OUTPUT_DIM * MCDH_HIDDEN_DIM),
            output_bias: vec![0.0; MCDH_OUTPUT_DIM],
            slot_norm,
            slot_gate,
            slot_aux,
            topo_embed: make(7 * 128),
        }
    }

    pub fn parameter_count(&self) -> usize {
        self.input_weight.len()
            + self.input_bias.len()
            + self
                .blocks
                .iter()
                .map(|b| b.weight.len() + b.bias.len())
                .sum::<usize>()
            + self.output_weight.len()
            + self.output_bias.len()
            + self.slot_norm.iter().map(Vec::len).sum::<usize>()
            + self.slot_gate.iter().map(Vec::len).sum::<usize>()
            + self.slot_aux.iter().map(Vec::len).sum::<usize>()
            + self.topo_embed.len()
    }

    fn project_slot(
        values: &[f32],
        expected: usize,
        norm: &[f32],
        gate: &[f32],
        aux: &[Vec<f32>],
        active: bool,
        scale: f32,
    ) -> Vec<f32> {
        if values.len() != expected || norm.len() != expected || gate.len() != expected {
            return vec![0.0; expected];
        }
        if !active {
            return vec![0.0; expected];
        }
        let normalized = rms_norm(values, norm);
        let mut out: Vec<f32> = normalized
            .into_iter()
            .zip(gate)
            .map(|(x, &g)| x * (1.0 + g) * scale)
            .collect();
        for a in aux {
            if a.len() != expected {
                continue;
            }
            for (x, &v) in out.iter_mut().zip(a) {
                *x *= 1.0 + v;
            }
        }
        out
    }

    pub fn forward(&self, input: &McdhInput) -> McdhOutput {
        let active = |values: &[f32], expected: usize, present: bool| {
            let energy = values.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>();
            present && values.len() == expected && energy > 1e-12
        };
        let presence = SlotPresence {
            v: active(&input.slot_v, 768, input.presence.v),
            s: active(&input.slot_s, 384, input.presence.s),
            x: active(&input.slot_x, 256, input.presence.x),
            t: active(&input.slot_t, 128, input.presence.t),
        };
        let scale = presence.energy_scale();
        let mut slots = Vec::with_capacity(MCDH_INPUT_DIM);
        slots.extend(Self::project_slot(
            &input.slot_v,
            768,
            &self.slot_norm[0],
            &self.slot_gate[0],
            &self.slot_aux[0..6],
            presence.v,
            scale,
        ));
        slots.extend(Self::project_slot(
            &input.slot_s,
            384,
            &self.slot_norm[1],
            &self.slot_gate[1],
            &self.slot_aux[6..12],
            presence.s,
            scale,
        ));
        slots.extend(Self::project_slot(
            &input.slot_x,
            256,
            &self.slot_norm[2],
            &self.slot_gate[2],
            &self.slot_aux[12..18],
            presence.x,
            scale,
        ));
        let mut slot_t = Self::project_slot(
            &input.slot_t,
            128,
            &self.slot_norm[3],
            &self.slot_gate[3],
            &self.slot_aux[18..24],
            presence.t,
            scale,
        );
        if input.topo_stage < 7 {
            for i in 0..128 {
                slot_t[i] += self.topo_embed[input.topo_stage * 128 + i];
            }
        }
        slots.extend(slot_t);

        let mut hidden = linear(
            &slots,
            &self.input_weight,
            &self.input_bias,
            MCDH_HIDDEN_DIM,
            MCDH_INPUT_DIM,
        );
        for block in &self.blocks {
            let projected = linear(
                &hidden,
                &block.weight,
                &block.bias,
                MCDH_BLOCK_DIM,
                MCDH_HIDDEN_DIM,
            );
            let (a, b) = projected.split_at(MCDH_BLOCK_DIM / 2);
            let gated: Vec<f32> = a
                .iter()
                .zip(b)
                .map(|(&x, &y)| {
                    let silu = x / (1.0 + (-x).exp());
                    silu * y
                })
                .collect();
            let fan = fixed_fanout(&gated, MCDH_HIDDEN_DIM);
            for i in 0..MCDH_HIDDEN_DIM {
                hidden[i] += fan[i];
            }
        }
        let out = linear(
            &hidden,
            &self.output_weight,
            &self.output_bias,
            MCDH_OUTPUT_DIM,
            MCDH_HIDDEN_DIM,
        );
        McdhOutput {
            z64: unit_prefix(&out, 64),
            z256: unit_prefix(&out, 256),
            z768: unit_prefix(&out, 768),
        }
    }

    #[cfg(feature = "candle")]
    pub fn from_safetensors(path: &std::path::Path) -> anyhow::Result<Self> {
        use candle_core::{DType, Device};
        let tensors = candle_core::safetensors::load(path, &Device::Cpu)?;
        for (name, tensor) in &tensors {
            if tensor.dtype() == DType::F16 {
                anyhow::bail!("MCDH tensor {name} is F16; F32/BF16 only");
            }
        }
        let vec1 = |name: &str| -> anyhow::Result<Vec<f32>> {
            let t = tensors
                .get(name)
                .ok_or_else(|| anyhow::anyhow!("missing MCDH tensor {name}"))?;
            Ok(t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?)
        };
        let slot_norm = [
            vec1("slot_norm.v")?,
            vec1("slot_norm.s")?,
            vec1("slot_norm.x")?,
            vec1("slot_norm.t")?,
        ];
        let slot_gate = [
            vec1("slot_gate.v")?,
            vec1("slot_gate.s")?,
            vec1("slot_gate.x")?,
            vec1("slot_gate.t")?,
        ];
        let slot_names = ["v", "s", "x", "t"];
        let mut slot_aux = Vec::with_capacity(24);
        for slot in slot_names {
            for k in 0..6 {
                slot_aux.push(vec1(&format!("slot_aux.{slot}.{k}"))?);
            }
        }
        let mut blocks = Vec::with_capacity(MCDH_BLOCKS);
        for i in 0..MCDH_BLOCKS {
            blocks.push(McdhBlock {
                weight: vec1(&format!("blocks.{i}.weight"))?,
                bias: vec1(&format!("blocks.{i}.bias"))?,
            });
        }
        let head = Self {
            input_weight: vec1("input.weight")?,
            input_bias: vec1("input.bias")?,
            blocks,
            output_weight: vec1("output.weight")?,
            output_bias: vec1("output.bias")?,
            slot_norm,
            slot_gate,
            slot_aux,
            topo_embed: vec1("topo_embed")?,
        };
        if head.parameter_count() != MCDH_PARAM_COUNT {
            anyhow::bail!(
                "MCDH parameter count {} != expected {MCDH_PARAM_COUNT}",
                head.parameter_count()
            );
        }
        let shape_ok = head.input_weight.len() == MCDH_HIDDEN_DIM * MCDH_INPUT_DIM
            && head.input_bias.len() == MCDH_HIDDEN_DIM
            && head.blocks.len() == MCDH_BLOCKS
            && head.blocks.iter().all(|b| {
                b.weight.len() == MCDH_BLOCK_DIM * MCDH_HIDDEN_DIM && b.bias.len() == MCDH_BLOCK_DIM
            })
            && head.output_weight.len() == MCDH_OUTPUT_DIM * MCDH_HIDDEN_DIM
            && head.output_bias.len() == MCDH_OUTPUT_DIM
            && head.slot_norm[0].len() == 768
            && head.slot_norm[1].len() == 384
            && head.slot_norm[2].len() == 256
            && head.slot_norm[3].len() == 128
            && head.slot_gate[0].len() == 768
            && head.slot_gate[1].len() == 384
            && head.slot_gate[2].len() == 256
            && head.slot_gate[3].len() == 128
            && head.slot_aux.len() == 24
            && head.slot_aux.chunks(6).enumerate().all(|(i, chunk)| {
                let dim = [768, 384, 256, 128][i];
                chunk.iter().all(|v| v.len() == dim)
            })
            && head.topo_embed.len() == 7 * 128;
        if !shape_ok {
            anyhow::bail!("MCDH tensor shape mismatch");
        }
        Ok(head)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthetic_head_has_exact_manifest_parameter_count() {
        let head = McdhHead::synthetic_for_tests(7);
        assert_eq!(head.parameter_count(), MCDH_PARAM_COUNT);
        assert_eq!(MCDH_PARAM_COUNT, 5_916_672);
    }

    #[test]
    fn forward_emits_unit_mrl_shells_and_respects_missing_slots() {
        let head = McdhHead::synthetic_for_tests(11);
        let mut input = McdhInput::zero(SlotPresence::ALL);
        input.slot_v = (0..768).map(|i| (i as f32 * 0.01).sin()).collect();
        input.slot_s = (0..384).map(|i| (i as f32 * 0.02).cos()).collect();
        input.slot_x = vec![0.2; 256];
        input.slot_t = vec![0.1; 128];
        let out = head.forward(&input);
        assert_eq!(
            (out.z64.len(), out.z256.len(), out.z768.len()),
            (64, 256, 768)
        );
        for z in [&out.z64, &out.z256, &out.z768] {
            let norm = z
                .iter()
                .map(|&x| (x as f64) * (x as f64))
                .sum::<f64>()
                .sqrt();
            assert!((norm - 1.0).abs() < 1e-5, "norm={norm}");
            assert!(z.iter().all(|x| x.is_finite()));
        }

        let mut blind = input.clone();
        blind.presence.v = false;
        let blind_out = head.forward(&blind);
        assert_ne!(
            out.z256, blind_out.z256,
            "presence mask must affect the projection"
        );
    }
}
