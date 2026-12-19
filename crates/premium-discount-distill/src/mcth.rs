//! MCTH-X: MetaCourseTrajectoryHead-Cross.
//!
//! Two-layer gated-delta sequence backbone with an operator-conditioned JEPA bridge
//! predictor. The implementation is deliberately self-contained and deterministic;
//! fused WY/FlashMask kernels can replace the reference scan without changing the
//! manifest or output contract.

use premium_discount_schema::{MetaDomainKind, RouteOpKind};
use serde::{Deserialize, Serialize};

pub const MCTH_MODEL_DIM: usize = 384;
pub const MCTH_QKV_DIM: usize = 1152;
pub const MCTH_GATE_DIM: usize = 64;
pub const MCTH_LAYERS: usize = 2;
pub const MCTH_MAX_STEPS: usize = 10;
pub const MCTH_WEIGHT_PARAMS: usize = 2_764_800;
pub const MCTH_EXTRA_PARAMS: usize = 12_288;
pub const MCTH_PARAM_COUNT: usize = MCTH_WEIGHT_PARAMS + MCTH_EXTRA_PARAMS;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McthStep {
    pub z: Vec<f32>,
    pub kinematic_epoch: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McthBridgeInput {
    pub h_prev: Vec<f32>,
    pub route_op: RouteOpKind,
    pub target_domain: MetaDomainKind,
    pub decay: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McthInput {
    pub steps: Vec<McthStep>,
    pub bridge: Option<McthBridgeInput>,
    pub topo_stage: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McthOutput {
    pub course_summary: Vec<f32>,
    pub jepa_bridge: Vec<f32>,
    /// Quota(4) + Risk(3) + Op(5) + delta_v(1) + eta_up(1), plus reserved diagnostics.
    pub aux: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct McthLayer {
    pub qkv_weight: Vec<f32>,
    pub qkv_bias: Vec<f32>,
    pub gate_weight: Vec<f32>,
    pub gate_bias: Vec<f32>,
    pub out_weight: Vec<f32>,
    pub out_bias: Vec<f32>,
    pub swiglu_weights: [Vec<f32>; 3],
    pub swiglu_biases: [Vec<f32>; 3],
    pub input_norm: Vec<f32>,
    pub post_norm: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct McthHead {
    pub local_adapter_weight: Vec<f32>,
    pub local_adapter_bias: Vec<f32>,
    pub bridge_packer_weight: Vec<f32>,
    pub bridge_packer_bias: Vec<f32>,
    pub local_norm: Vec<f32>,
    pub bridge_norm: Vec<f32>,
    pub output_norm: Vec<f32>,
    pub layers: Vec<McthLayer>,
    pub course_weight: Vec<f32>,
    pub course_bias: Vec<f32>,
    pub jepa_hidden_weight: Vec<f32>,
    pub jepa_hidden_bias: Vec<f32>,
    pub jepa_out_weight: Vec<f32>,
    pub jepa_out_bias: Vec<f32>,
    pub aux_weight: Vec<f32>,
    pub aux_bias: Vec<f32>,
    pub topo_embed: Vec<f32>,      // [7, 128]
    pub route_embed: Vec<f32>,     // [5, 64]
    pub domain_embed: Vec<f32>,    // [5, 64]
    pub aux_calibration: Vec<f32>, // [27, 32]
}

fn lcg(seed: &mut u64) -> f32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let u = ((*seed >> 40) as f32) / (1u64 << 24) as f32;
    (u - 0.5) * 0.03
}

fn linear(input: &[f32], weight: &[f32], bias: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; out_dim];
    for o in 0..out_dim {
        let row = &weight[o * in_dim..(o + 1) * in_dim];
        let mut acc = bias[o] as f64;
        for i in 0..in_dim {
            acc += row[i] as f64 * input[i] as f64;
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
        .map(|(&x, &w)| (x as f64 * inv) as f32 * w)
        .collect()
}

fn unit(values: &[f32]) -> Vec<f32> {
    let norm = values
        .iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum::<f64>()
        .sqrt();
    if norm <= 1e-12 {
        return values.to_vec();
    }
    values.iter().map(|&x| ((x as f64) / norm) as f32).collect()
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn route_index(op: RouteOpKind) -> usize {
    match op {
        RouteOpKind::ConsultToExecute => 0,
        RouteOpKind::ParallelCompare => 1,
        RouteOpKind::ExecuteToConsult => 2,
        RouteOpKind::AuthInterruptResume => 3,
        RouteOpKind::AccessibilityRelay => 4,
        // 배턴 인계는 relay 슬롯을 공유한다(매니페스트 5 route ops 보존, CN3-86).
        RouteOpKind::HandoffBaton => 4,
        RouteOpKind::Isolated => 0,
    }
}

/// Tier 2 팀 런타임의 2계층 대칭 GDN 스텝.
///
/// `HandoffBaton` + 캐리가 있으면 각 계층의 공유 16채널만 어파인 WY로 합성하고
/// 사적 48채널은 현재 역할 상태를 보존한다. 그 외 연산은 대칭 비확장 GDN으로 진행한다.
#[allow(clippy::too_many_arguments)]
pub fn step_mcth_two_layer_symmetric(
    state_l0: &mut [[f32; crate::team_distill::GDN_DK]; crate::team_distill::GDN_DV],
    state_l1: &mut [[f32; crate::team_distill::GDN_DK]; crate::team_distill::GDN_DV],
    op: RouteOpKind,
    baton_carry: Option<&premium_discount_schema::team_wire::MetaTeamBatonCarry>,
    k_l0: &[f32; crate::team_distill::GDN_DK],
    v_l0: &[f32; crate::team_distill::GDN_DV],
    alpha_l0: f32,
    beta_l0: f32,
    k_l1: &[f32; crate::team_distill::GDN_DK],
    v_l1: &[f32; crate::team_distill::GDN_DV],
    alpha_l1: f32,
    beta_l1: f32,
) {
    use crate::team_distill::{compose_wy_baton_layer_q8, gdn_symmetric_step_inplace, GDN_DK, GDN_DV};
    let to_f64 = |x: &[f32]| x.iter().map(|&v| v as f64).collect::<Vec<_>>();
    let k0 = to_f64(k_l0);
    let v0 = to_f64(v_l0);
    let k1 = to_f64(k_l1);
    let v1 = to_f64(v_l1);
    let state0 = state_l0
        .iter()
        .map(|row| row.iter().map(|&x| x as f64).collect::<Vec<_>>())
        .collect::<Vec<Vec<f64>>>();
    let state1 = state_l1
        .iter()
        .map(|row| row.iter().map(|&x| x as f64).collect::<Vec<_>>())
        .collect::<Vec<Vec<f64>>>();
    if op == RouteOpKind::HandoffBaton {
        if let Some(carry) = baton_carry {
            let out0 = compose_wy_baton_layer_q8(
                &state0,
                carry,
                0,
                core::slice::from_ref(&k0),
                core::slice::from_ref(&v0),
                &[alpha_l0 as f64],
                &[beta_l0 as f64],
                16,
            );
            let out1 = compose_wy_baton_layer_q8(
                &state1,
                carry,
                1,
                core::slice::from_ref(&k1),
                core::slice::from_ref(&v1),
                &[alpha_l1 as f64],
                &[beta_l1 as f64],
                16,
            );
            for r in 0..GDN_DV {
                for c in 0..GDN_DK {
                    state_l0[r][c] = out0[r][c] as f32;
                    state_l1[r][c] = out1[r][c] as f32;
                }
            }
            return;
        }
    }
    gdn_symmetric_step_inplace(state_l0, k_l0, v_l0, alpha_l0, beta_l0);
    gdn_symmetric_step_inplace(state_l1, k_l1, v_l1, alpha_l1, beta_l1);
}

impl McthHead {
    pub fn synthetic_for_tests(seed: u64) -> Self {
        let mut s = seed.max(1);
        let mut make = |n: usize| (0..n).map(|_| lcg(&mut s)).collect::<Vec<_>>();
        let layers = (0..MCTH_LAYERS)
            .map(|_| McthLayer {
                qkv_weight: make(MCTH_QKV_DIM * MCTH_MODEL_DIM),
                qkv_bias: vec![0.0; MCTH_QKV_DIM],
                gate_weight: make(MCTH_GATE_DIM * MCTH_MODEL_DIM),
                gate_bias: vec![0.0; MCTH_GATE_DIM],
                out_weight: make(MCTH_MODEL_DIM * MCTH_MODEL_DIM),
                out_bias: vec![0.0; MCTH_MODEL_DIM],
                swiglu_weights: [
                    make(MCTH_MODEL_DIM * MCTH_MODEL_DIM),
                    make(MCTH_MODEL_DIM * MCTH_MODEL_DIM),
                    make(MCTH_MODEL_DIM * MCTH_MODEL_DIM),
                ],
                swiglu_biases: [
                    vec![0.0; MCTH_MODEL_DIM],
                    vec![0.0; MCTH_MODEL_DIM],
                    vec![0.0; MCTH_MODEL_DIM],
                ],
                input_norm: vec![1.0; MCTH_MODEL_DIM],
                post_norm: vec![1.0; MCTH_MODEL_DIM],
            })
            .collect();
        Self {
            local_adapter_weight: make(MCTH_MODEL_DIM * MCTH_MODEL_DIM),
            local_adapter_bias: vec![0.0; MCTH_MODEL_DIM],
            bridge_packer_weight: make(MCTH_MODEL_DIM * MCTH_MODEL_DIM),
            bridge_packer_bias: vec![0.0; MCTH_MODEL_DIM],
            local_norm: vec![1.0; MCTH_MODEL_DIM],
            bridge_norm: vec![1.0; MCTH_MODEL_DIM],
            output_norm: vec![1.0; MCTH_MODEL_DIM],
            layers,
            course_weight: make(256 * MCTH_MODEL_DIM),
            course_bias: vec![0.0; 256],
            jepa_hidden_weight: make(MCTH_MODEL_DIM * MCTH_MODEL_DIM),
            jepa_hidden_bias: vec![0.0; MCTH_MODEL_DIM],
            jepa_out_weight: make(256 * MCTH_MODEL_DIM),
            jepa_out_bias: vec![0.0; 256],
            aux_weight: make(32 * MCTH_MODEL_DIM),
            aux_bias: vec![0.0; 32],
            topo_embed: make(7 * 128),
            route_embed: make(5 * 64),
            domain_embed: make(5 * 64),
            aux_calibration: make(27 * 32),
        }
    }

    pub fn parameter_count(&self) -> usize {
        let layer_params: usize = self
            .layers
            .iter()
            .map(|l| {
                l.qkv_weight.len()
                    + l.qkv_bias.len()
                    + l.gate_weight.len()
                    + l.gate_bias.len()
                    + l.out_weight.len()
                    + l.out_bias.len()
                    + l.swiglu_weights.iter().map(Vec::len).sum::<usize>()
                    + l.swiglu_biases.iter().map(Vec::len).sum::<usize>()
                    + l.input_norm.len()
                    + l.post_norm.len()
            })
            .sum();
        self.local_adapter_weight.len()
            + self.local_adapter_bias.len()
            + self.bridge_packer_weight.len()
            + self.bridge_packer_bias.len()
            + self.local_norm.len()
            + self.bridge_norm.len()
            + self.output_norm.len()
            + layer_params
            + self.course_weight.len()
            + self.course_bias.len()
            + self.jepa_hidden_weight.len()
            + self.jepa_hidden_bias.len()
            + self.jepa_out_weight.len()
            + self.jepa_out_bias.len()
            + self.aux_weight.len()
            + self.aux_bias.len()
            + self.topo_embed.len()
            + self.route_embed.len()
            + self.domain_embed.len()
            + self.aux_calibration.len()
    }

    fn local_step(&self, step: &McthStep, topo_stage: usize) -> Vec<f32> {
        if step.z.len() != 256 || step.kinematic_epoch.len() != 128 {
            return vec![0.0; MCTH_MODEL_DIM];
        }
        let mut raw = Vec::with_capacity(MCTH_MODEL_DIM);
        raw.extend_from_slice(&step.z);
        raw.extend_from_slice(&step.kinematic_epoch);
        if topo_stage < 7 {
            for i in 0..128 {
                raw[256 + i] += self.topo_embed[topo_stage * 128 + i];
            }
        }
        let normed = rms_norm(&raw, &self.local_norm);
        linear(
            &normed,
            &self.local_adapter_weight,
            &self.local_adapter_bias,
            MCTH_MODEL_DIM,
            MCTH_MODEL_DIM,
        )
        .into_iter()
        .map(|x| x.tanh())
        .collect()
    }

    fn bridge_step(&self, bridge: &McthBridgeInput) -> Vec<f32> {
        if bridge.h_prev.len() != 256 || bridge.decay.len() != 64 {
            return vec![0.0; MCTH_MODEL_DIM];
        }
        let mut raw = Vec::with_capacity(MCTH_MODEL_DIM);
        raw.extend_from_slice(&bridge.h_prev);
        let route = route_index(bridge.route_op);
        let domain = bridge.target_domain.index();
        for i in 0..64 {
            raw.push(bridge.decay[i] + self.route_embed[route * 64 + i]);
        }
        for i in 0..64 {
            raw.push(self.domain_embed[domain * 64 + i]);
        }
        let normed = rms_norm(&raw, &self.bridge_norm);
        linear(
            &normed,
            &self.bridge_packer_weight,
            &self.bridge_packer_bias,
            MCTH_MODEL_DIM,
            MCTH_MODEL_DIM,
        )
        .into_iter()
        .map(|x| x.tanh())
        .collect()
    }

    fn scan_layer(layer: &McthLayer, sequence: &[Vec<f32>]) -> Vec<Vec<f32>> {
        // Reference (non-fused) matrix-valued gated delta rule:
        // S_t = alpha S_{t-1} (I - beta k k^T) + beta v k^T, o_t = S_t q.
        let mut state = vec![0.0f32; MCTH_MODEL_DIM * MCTH_MODEL_DIM];
        let mut out = Vec::with_capacity(sequence.len());
        for token in sequence {
            let normed = rms_norm(token, &layer.input_norm);
            let qkv = linear(
                &normed,
                &layer.qkv_weight,
                &layer.qkv_bias,
                MCTH_QKV_DIM,
                MCTH_MODEL_DIM,
            );
            let q = &qkv[..MCTH_MODEL_DIM];
            let k = &qkv[MCTH_MODEL_DIM..2 * MCTH_MODEL_DIM];
            let v = &qkv[2 * MCTH_MODEL_DIM..];
            let gate = linear(
                &normed,
                &layer.gate_weight,
                &layer.gate_bias,
                MCTH_GATE_DIM,
                MCTH_MODEL_DIM,
            );
            let alpha = sigmoid(gate[..32].iter().sum::<f32>() / 32.0);
            let beta = sigmoid(gate[32..].iter().sum::<f32>() / 32.0);
            let mut state_k = vec![0.0f32; MCTH_MODEL_DIM];
            for i in 0..MCTH_MODEL_DIM {
                let row = &state[i * MCTH_MODEL_DIM..(i + 1) * MCTH_MODEL_DIM];
                state_k[i] = row.iter().zip(k).map(|(&s, &kv)| s * kv).sum();
            }
            for i in 0..MCTH_MODEL_DIM {
                let coeff = -alpha * beta * state_k[i] + beta * v[i];
                for j in 0..MCTH_MODEL_DIM {
                    let idx = i * MCTH_MODEL_DIM + j;
                    state[idx] = alpha * state[idx] + coeff * k[j];
                }
            }
            let mut recalled = vec![0.0f32; MCTH_MODEL_DIM];
            for i in 0..MCTH_MODEL_DIM {
                let row = &state[i * MCTH_MODEL_DIM..(i + 1) * MCTH_MODEL_DIM];
                recalled[i] = row.iter().zip(q).map(|(&s, &qv)| s * qv).sum();
            }
            let projected = linear(
                &recalled,
                &layer.out_weight,
                &layer.out_bias,
                MCTH_MODEL_DIM,
                MCTH_MODEL_DIM,
            );
            let mut x: Vec<f32> = token.iter().zip(&projected).map(|(&a, &b)| a + b).collect();

            let normed2 = rms_norm(&x, &layer.post_norm);
            let a = linear(
                &normed2,
                &layer.swiglu_weights[0],
                &layer.swiglu_biases[0],
                MCTH_MODEL_DIM,
                MCTH_MODEL_DIM,
            );
            let b = linear(
                &normed2,
                &layer.swiglu_weights[1],
                &layer.swiglu_biases[1],
                MCTH_MODEL_DIM,
                MCTH_MODEL_DIM,
            );
            let hidden: Vec<f32> = a
                .iter()
                .zip(&b)
                .map(|(&u, &v)| {
                    let silu = u / (1.0 + (-u).exp());
                    silu * v
                })
                .collect();
            let ff = linear(
                &hidden,
                &layer.swiglu_weights[2],
                &layer.swiglu_biases[2],
                MCTH_MODEL_DIM,
                MCTH_MODEL_DIM,
            );
            for i in 0..MCTH_MODEL_DIM {
                x[i] += ff[i];
            }
            out.push(x);
        }
        out
    }

    pub fn forward(&self, input: &McthInput) -> McthOutput {
        let mut sequence = Vec::with_capacity(1 + input.steps.len().min(MCTH_MAX_STEPS));
        if let Some(bridge) = &input.bridge {
            sequence.push(self.bridge_step(bridge));
        }
        for step in input.steps.iter().take(MCTH_MAX_STEPS) {
            sequence.push(self.local_step(step, input.topo_stage));
        }
        if sequence.is_empty() {
            sequence.push(vec![0.0; MCTH_MODEL_DIM]);
        }
        let mut hidden = sequence;
        for layer in &self.layers {
            hidden = Self::scan_layer(layer, &hidden);
        }
        let last = rms_norm(hidden.last().unwrap(), &self.output_norm);
        let course = unit(&linear(
            &last,
            &self.course_weight,
            &self.course_bias,
            256,
            MCTH_MODEL_DIM,
        ));
        let jepa_hidden = linear(
            &last,
            &self.jepa_hidden_weight,
            &self.jepa_hidden_bias,
            MCTH_MODEL_DIM,
            MCTH_MODEL_DIM,
        )
        .into_iter()
        .map(|x| x.tanh())
        .collect::<Vec<_>>();
        let jepa = unit(&linear(
            &jepa_hidden,
            &self.jepa_out_weight,
            &self.jepa_out_bias,
            256,
            MCTH_MODEL_DIM,
        ));
        let mut aux = linear(&last, &self.aux_weight, &self.aux_bias, 32, MCTH_MODEL_DIM);
        for i in 0..32 {
            aux[i] += self.aux_calibration[i];
        }
        McthOutput {
            course_summary: course,
            jepa_bridge: jepa,
            aux,
        }
    }

    #[cfg(feature = "candle")]
    pub fn from_safetensors(path: &std::path::Path) -> anyhow::Result<Self> {
        use candle_core::{DType, Device};
        let tensors = candle_core::safetensors::load(path, &Device::Cpu)?;
        for (name, tensor) in &tensors {
            if tensor.dtype() == DType::F16 {
                anyhow::bail!("MCTH tensor {name} is F16; F32/BF16 only");
            }
        }
        let vec1 = |name: &str| -> anyhow::Result<Vec<f32>> {
            let t = tensors
                .get(name)
                .ok_or_else(|| anyhow::anyhow!("missing MCTH tensor {name}"))?;
            Ok(t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?)
        };
        let mut layers = Vec::with_capacity(MCTH_LAYERS);
        for i in 0..MCTH_LAYERS {
            layers.push(McthLayer {
                qkv_weight: vec1(&format!("layers.{i}.qkv.weight"))?,
                qkv_bias: vec1(&format!("layers.{i}.qkv.bias"))?,
                gate_weight: vec1(&format!("layers.{i}.gate.weight"))?,
                gate_bias: vec1(&format!("layers.{i}.gate.bias"))?,
                out_weight: vec1(&format!("layers.{i}.out.weight"))?,
                out_bias: vec1(&format!("layers.{i}.out.bias"))?,
                swiglu_weights: [
                    vec1(&format!("layers.{i}.swiglu.0.weight"))?,
                    vec1(&format!("layers.{i}.swiglu.1.weight"))?,
                    vec1(&format!("layers.{i}.swiglu.2.weight"))?,
                ],
                swiglu_biases: [
                    vec1(&format!("layers.{i}.swiglu.0.bias"))?,
                    vec1(&format!("layers.{i}.swiglu.1.bias"))?,
                    vec1(&format!("layers.{i}.swiglu.2.bias"))?,
                ],
                input_norm: vec1(&format!("layers.{i}.input_norm"))?,
                post_norm: vec1(&format!("layers.{i}.post_norm"))?,
            });
        }
        let head = Self {
            local_adapter_weight: vec1("local_adapter.weight")?,
            local_adapter_bias: vec1("local_adapter.bias")?,
            bridge_packer_weight: vec1("bridge_packer.weight")?,
            bridge_packer_bias: vec1("bridge_packer.bias")?,
            local_norm: vec1("local_norm")?,
            bridge_norm: vec1("bridge_norm")?,
            output_norm: vec1("output_norm")?,
            layers,
            course_weight: vec1("course.weight")?,
            course_bias: vec1("course.bias")?,
            jepa_hidden_weight: vec1("jepa.hidden.weight")?,
            jepa_hidden_bias: vec1("jepa.hidden.bias")?,
            jepa_out_weight: vec1("jepa.out.weight")?,
            jepa_out_bias: vec1("jepa.out.bias")?,
            aux_weight: vec1("aux.weight")?,
            aux_bias: vec1("aux.bias")?,
            topo_embed: vec1("topo_embed")?,
            route_embed: vec1("route_embed")?,
            domain_embed: vec1("domain_embed")?,
            aux_calibration: vec1("aux_calibration")?,
        };
        if head.parameter_count() != MCTH_PARAM_COUNT {
            anyhow::bail!(
                "MCTH parameter count {} != expected {MCTH_PARAM_COUNT}",
                head.parameter_count()
            );
        }
        let shape_ok = head.local_adapter_weight.len() == MCTH_MODEL_DIM * MCTH_MODEL_DIM
            && head.local_adapter_bias.len() == MCTH_MODEL_DIM
            && head.bridge_packer_weight.len() == MCTH_MODEL_DIM * MCTH_MODEL_DIM
            && head.bridge_packer_bias.len() == MCTH_MODEL_DIM
            && head.local_norm.len() == MCTH_MODEL_DIM
            && head.bridge_norm.len() == MCTH_MODEL_DIM
            && head.output_norm.len() == MCTH_MODEL_DIM
            && head.layers.len() == MCTH_LAYERS
            && head.layers.iter().all(|l| {
                l.qkv_weight.len() == MCTH_QKV_DIM * MCTH_MODEL_DIM
                    && l.qkv_bias.len() == MCTH_QKV_DIM
                    && l.gate_weight.len() == MCTH_GATE_DIM * MCTH_MODEL_DIM
                    && l.gate_bias.len() == MCTH_GATE_DIM
                    && l.out_weight.len() == MCTH_MODEL_DIM * MCTH_MODEL_DIM
                    && l.out_bias.len() == MCTH_MODEL_DIM
                    && l.swiglu_weights
                        .iter()
                        .all(|w| w.len() == MCTH_MODEL_DIM * MCTH_MODEL_DIM)
                    && l.swiglu_biases.iter().all(|b| b.len() == MCTH_MODEL_DIM)
                    && l.input_norm.len() == MCTH_MODEL_DIM
                    && l.post_norm.len() == MCTH_MODEL_DIM
            })
            && head.course_weight.len() == 256 * MCTH_MODEL_DIM
            && head.course_bias.len() == 256
            && head.jepa_hidden_weight.len() == MCTH_MODEL_DIM * MCTH_MODEL_DIM
            && head.jepa_hidden_bias.len() == MCTH_MODEL_DIM
            && head.jepa_out_weight.len() == 256 * MCTH_MODEL_DIM
            && head.jepa_out_bias.len() == 256
            && head.aux_weight.len() == 32 * MCTH_MODEL_DIM
            && head.aux_bias.len() == 32
            && head.topo_embed.len() == 7 * 128
            && head.route_embed.len() == 5 * 64
            && head.domain_embed.len() == 5 * 64
            && head.aux_calibration.len() == 27 * 32;
        if !shape_ok {
            anyhow::bail!("MCTH tensor shape mismatch");
        }
        Ok(head)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn step(seed: f32) -> McthStep {
        McthStep {
            z: std::array::from_fn::<_, 256, _>(|i| (seed + i as f32 * 0.01).sin()).to_vec(),
            kinematic_epoch: std::array::from_fn::<_, 128, _>(|i| (seed + i as f32 * 0.02).cos())
                .to_vec(),
        }
    }

    #[test]
    fn synthetic_head_has_exact_manifest_parameter_count() {
        let head = McthHead::synthetic_for_tests(3);
        assert_eq!(head.parameter_count(), MCTH_PARAM_COUNT);
        assert_eq!(MCTH_PARAM_COUNT, 2_777_088);
    }

    #[test]
    fn handoff_baton_step_uses_both_layers_and_preserves_private_channels() {
        use crate::team_distill::{GDN_DK, GDN_DV};
        use premium_discount_schema::team_wire::{MetaTeamBatonCarry, ZeroFp16Q8Block};
        let mut state0 = [[0.25f32; GDN_DK]; GDN_DV];
        let mut state1 = [[-0.5f32; GDN_DK]; GDN_DV];
        let before0 = state0;
        let before1 = state1;
        let mut blocks = [ZeroFp16Q8Block::default(); 64];
        for b in 0..32 {
            blocks[b] = ZeroFp16Q8Block::quantize(&[0.1; 32]);
            blocks[32 + b] = ZeroFp16Q8Block::quantize(&[-0.1; 32]);
        }
        let carry = MetaTeamBatonCarry {
            source_cp_hash20: [0; 20],
            target_cp_hash20: [0; 20],
            epoch_scope_tag: [0; 8],
            role_id: 1,
            layer_count: 2,
            shared_channels: 16,
            flags: 0,
            reserved: [0; 8],
            blocks,
        };
        let k = [0.0f32; GDN_DK];
        let v = [0.0f32; GDN_DV];
        step_mcth_two_layer_symmetric(
            &mut state0,
            &mut state1,
            RouteOpKind::HandoffBaton,
            Some(&carry),
            &k,
            &v,
            0.9,
            0.5,
            &k,
            &v,
            0.9,
            0.5,
        );
        for r in 0..GDN_DV {
            for c in 16..GDN_DK {
                assert_eq!(state0[r][c], before0[r][c]);
                assert_eq!(state1[r][c], before1[r][c]);
            }
        }
        assert!((state0[0][0] - 0.09).abs() < 0.01);
        assert!((state1[0][0] + 0.09).abs() < 0.01);
    }

    #[test]
    fn forward_emits_finite_unit_course_and_jepa_vectors() {
        let head = McthHead::synthetic_for_tests(5);
        let input = McthInput {
            steps: vec![step(0.1), step(0.2), step(0.3)],
            bridge: Some(McthBridgeInput {
                h_prev: std::array::from_fn::<_, 256, _>(|i| (i as f32 * 0.03).sin()).to_vec(),
                route_op: RouteOpKind::ConsultToExecute,
                target_domain: MetaDomainKind::PixelEmbodied,
                decay: vec![0.01; 64],
            }),
            topo_stage: 2,
        };
        let out = head.forward(&input);
        assert_eq!(out.course_summary.len(), 256);
        assert_eq!(out.jepa_bridge.len(), 256);
        assert_eq!(out.aux.len(), 32);
        for v in [&out.course_summary, &out.jepa_bridge] {
            let norm = v
                .iter()
                .map(|&x| (x as f64) * (x as f64))
                .sum::<f64>()
                .sqrt();
            assert!((norm - 1.0).abs() < 1e-5);
            assert!(v.iter().all(|x| x.is_finite()));
        }
        assert!(out.aux.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn bridge_context_changes_prediction_and_empty_input_is_safe() {
        let head = McthHead::synthetic_for_tests(9);
        let mut input = McthInput {
            steps: vec![step(0.4)],
            bridge: None,
            topo_stage: 7,
        };
        let plain = head.forward(&input);
        input.bridge = Some(McthBridgeInput {
            h_prev: vec![0.5; 256],
            route_op: RouteOpKind::AccessibilityRelay,
            target_domain: MetaDomainKind::AccessibilityPrivacy,
            decay: vec![0.2; 64],
        });
        let bridged = head.forward(&input);
        assert_ne!(plain.jepa_bridge, bridged.jepa_bridge);
        let empty = head.forward(&McthInput {
            steps: Vec::new(),
            bridge: None,
            topo_stage: 7,
        });
        assert!(empty.course_summary.iter().all(|x| x.is_finite()));
    }
}
