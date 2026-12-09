//! Stateless NLP-NMS v3 runtime (`wasm32`-clean, zero `memmap2`, zero domain literals):
//! - [`AnalyzedUtterance`]: per-word Stanza/distilled linguistic annotations + 256d vectors,
//!   [`VectorView`] semantic/combined span pooling, and [`AnalyzedUtterance::span_assign_analyzed`].
//! - [`chuliu_edmonds_one_root`]: exact pure-Rust single-root maximum spanning arborescence.
//! - [`StaticNmsRuntime`]: pure-Rust `.safetensors` Q8_0/F32/BF16 loader (`from_safetensors_bytes`)
//!   that rejects `F16` tensors and runs the bit-exact static SIF + dilated DWConv1D + RMSNorm +
//!   832-channel `PackedSyntaxHead` forward pass matching `candle-rocm-vulkan`.

use anyhow::{bail, Context, Result};
use serde_json::Value;
use std::collections::HashMap;

use crate::domain::DomainBank;
use crate::embed::TextEmbedder;
use crate::normalize::Word;
use crate::span::{span_assign_with, syntactic_spans, AssignConfig, Assigned};

pub const PACKED_OUT_DIM: usize = 832;
pub const SEM_DIM: usize = 256;
pub const POLAR_DIM: usize = 16;
pub const CLAUSE_DIM: usize = 16;
pub const BIAFFINE_RANK: usize = 64;
pub const REL_BIAS_WINDOW: isize = 16;
pub const NUM_DEPREL: usize = 8;
pub const QK8_0: usize = 32;
pub const Q8_BLOCK_BYTES: usize = 34;

/// Vector view constructed for a candidate span from word embeddings and structural channels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VectorView {
    /// 256-dimensional semantic head-anchored unit vector (`p_head` space).
    Semantic256,
    /// 288-dimensional concatenation (`256d` semantic + `16d * eta_polar` + `16d * eta_clause`), L2-normalized.
    Combined288 { eta_polar: f32, eta_clause: f32 },
}

/// Complete per-utterance linguistic state produced by Stanza or [`StaticNmsRuntime`].
#[derive(Debug, Clone)]
pub struct AnalyzedUtterance {
    pub words: Vec<Word>,
    pub upos_ids: Vec<u8>,
    pub head_ids: Vec<u16>,
    pub deprel_ids: Vec<u8>,
    pub polarity: Vec<u8>,
    pub clause_flags: Vec<u8>,
    pub word_vecs_256: Vec<[f32; SEM_DIM]>,
    pub aux_polar_16: Vec<[f32; POLAR_DIM]>,
    pub aux_clause_16: Vec<[f32; CLAUSE_DIM]>,
}

/// FP64-accumulated L2 normalization matching `premium_discount_distill::mrl::unit_64`.
pub fn unit_64(v: &[f32]) -> Vec<f32> {
    if v.is_empty() {
        return Vec::new();
    }
    let norm_sq: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum();
    if norm_sq <= 1e-24 || !norm_sq.is_finite() {
        return vec![0.0; v.len()];
    }
    let inv = 1.0 / norm_sq.sqrt();
    v.iter().map(|&x| ((x as f64) * inv) as f32).collect()
}

/// Exact IEEE-754 half-precision float16 (`u16`) to `f32` conversion (`wasm32`-clean).
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x03ff) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = mant;
            let mut e = 127i32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            f32::from_bits(sign | ((e as u32) << 23) | (m << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7f80_0000 | (mant << 13))
    } else {
        let e = exp + (127 - 15);
        f32::from_bits(sign | (e << 23) | (mant << 13))
    }
}

/// Decodes one element from a packed GGML `Q8_0` row matrix `[rows, (cols / 32) * 34]`.
#[inline]
pub fn q8_0_elem(wq: &[u8], row: usize, col: usize, num_blocks_per_row: usize) -> f32 {
    let blk_off = (row * num_blocks_per_row + (col >> 5)) * Q8_BLOCK_BYTES;
    let d = f16_to_f32(u16::from_le_bytes([wq[blk_off], wq[blk_off + 1]]));
    let q = wq[blk_off + 2 + (col & 31)] as i8;
    d * (q as f32)
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

impl AnalyzedUtterance {
    /// Builds a head-anchored L2-normalized span vector over `[start..end)` excluding `skipped`.
    /// Words whose dependency head sits outside `[start..end)` (or at virtual ROOT `0`) carry `1.5x` weight.
    pub fn span_vector(
        &self,
        start: usize,
        end: usize,
        skipped: &[usize],
        view: VectorView,
    ) -> Vec<f32> {
        let dim = match view {
            VectorView::Semantic256 => SEM_DIM,
            VectorView::Combined288 { .. } => SEM_DIM + POLAR_DIM + CLAUSE_DIM,
        };
        let end = end.min(self.words.len()).min(self.word_vecs_256.len());
        if start >= end {
            return vec![0.0; dim];
        }
        let mut sem_acc = [0.0f64; SEM_DIM];
        let mut pol_acc = [0.0f64; POLAR_DIM];
        let mut cls_acc = [0.0f64; CLAUSE_DIM];
        let mut weight_sum = 0.0f64;

        for idx in start..end {
            if skipped.contains(&idx) {
                continue;
            }
            let head_1 = self.head_ids.get(idx).copied().unwrap_or(0) as usize;
            let is_span_head = head_1 == 0 || (head_1 - 1) < start || (head_1 - 1) >= end;
            let w = if is_span_head { 1.5f64 } else { 1.0f64 };
            weight_sum += w;
            let sv = &self.word_vecs_256[idx];
            for c in 0..SEM_DIM {
                sem_acc[c] += w * (sv[c] as f64);
            }
            if let VectorView::Combined288 { .. } = view {
                if let Some(p) = self.aux_polar_16.get(idx) {
                    for c in 0..POLAR_DIM {
                        pol_acc[c] += w * (p[c] as f64);
                    }
                }
                if let Some(cl) = self.aux_clause_16.get(idx) {
                    for c in 0..CLAUSE_DIM {
                        cls_acc[c] += w * (cl[c] as f64);
                    }
                }
            }
        }
        if weight_sum <= 1e-12 {
            return vec![0.0; dim];
        }
        let mut raw = Vec::with_capacity(dim);
        for c in 0..SEM_DIM {
            raw.push((sem_acc[c] / weight_sum) as f32);
        }
        if let VectorView::Combined288 { eta_polar, eta_clause } = view {
            for c in 0..POLAR_DIM {
                raw.push(((pol_acc[c] / weight_sum) as f32) * eta_polar);
            }
            for c in 0..CLAUSE_DIM {
                raw.push(((cls_acc[c] / weight_sum) as f32) * eta_clause);
            }
        }
        unit_64(&raw)
    }

    /// Runs syntactic span expansion + double-centered assignment using this utterance's analyzed words.
    pub fn span_assign_analyzed<M: Clone, E: TextEmbedder, L: TextEmbedder>(
        &self,
        bank: &DomainBank<M, E>,
        lexical: Option<&DomainBank<M, L>>,
        cfg: &AssignConfig,
        allow_tie: impl Fn(usize, usize, premium_discount_sds::TieKind) -> bool,
    ) -> Assigned {
        let extra = syntactic_spans(&self.words, cfg.max_len);
        span_assign_with(&self.words, &extra, bank, lexical, cfg, allow_tie)
    }

    /// Runs Integral Gram + Conservative MRL-LVQ-4 funnel + Colorful WIS DP directly on `word_vecs_256`.
    pub fn span_assign_wis<M: Clone>(
        &self,
        boundary_mask: crate::span::BoundaryMask,
        bank: &premium_discount_quant::mrl_funnel::ConservativeMrlLvqBank,
        payloads: &[M],
        name_containment: &dyn Fn(u32, u32) -> bool,
        cfg: &crate::span::WisBattleConfig,
    ) -> Vec<crate::span::AssignedWisSpan<M>> {
        let mut flat = Vec::with_capacity(self.word_vecs_256.len() * SEM_DIM);
        for (idx, v) in self.word_vecs_256.iter().enumerate() {
            // Mirror head-anchored weighting (1.5x for root/external head) into SIF token vectors.
            let n = self.words.len();
            let h = self.head_ids.get(idx).copied().unwrap_or(0) as usize;
            let weight = if h == 0 || h > n { 1.5f32 } else { 1.0f32 };
            for &x in v {
                flat.push(x * weight);
            }
        }
        let extra = syntactic_spans(&self.words, cfg.max_window);
        let mut syn_pairs: Vec<(u8, u8)> = Vec::new();
        for sp in &extra {
            if sp.words.len() >= 2 {
                let first = *sp.words.first().unwrap_or(&0);
                let last = *sp.words.last().unwrap_or(&0);
                if first < 255 && last < 255 && first != last {
                    syn_pairs.push((first as u8, last as u8));
                }
            }
        }
        crate::span::span_assign_wis(
            &flat,
            boundary_mask,
            &syn_pairs,
            bank,
            payloads,
            name_containment,
            cfg,
        )
    }
}

/// Core Chu-Liu/Edmonds maximum spanning arborescence on `n` nodes rooted at `0`.
/// Matrix weight of edge `u -> v` is `mat[u * n + v]`. Returns `parent[0..n]` (`parent[0] = 0`).
fn edmonds_msa_core(mat: &[f64], n: usize) -> Option<Vec<usize>> {
    let mut parent = vec![0usize; n];
    for v in 1..n {
        let mut best_u = None;
        let mut best_w = f64::NEG_INFINITY;
        for u in 0..n {
            if u == v {
                continue;
            }
            let w = mat[u * n + v];
            if w > best_w {
                best_w = w;
                best_u = Some(u);
            }
        }
        parent[v] = best_u?;
    }

    // Find any directed cycle among 1..n.
    let mut color = vec![0u8; n]; // 0=unvisited, 1=visiting, 2=done
    let mut cycle: Vec<usize> = Vec::new();
    for start in 1..n {
        if color[start] != 0 {
            continue;
        }
        let mut cur = start;
        let mut path = Vec::new();
        while cur != 0 && color[cur] == 0 {
            color[cur] = 1;
            path.push(cur);
            cur = parent[cur];
        }
        if cur != 0 && color[cur] == 1 {
            if let Some(pos) = path.iter().position(|&x| x == cur) {
                cycle = path[pos..].to_vec();
                break;
            }
        }
        for &p in &path {
            color[p] = 2;
        }
    }

    if cycle.is_empty() {
        return Some(parent);
    }

    let mut in_cycle = vec![false; n];
    for &c in &cycle {
        in_cycle[c] = true;
    }
    let mut map_id = vec![0usize; n];
    let mut non_cycle_nodes = Vec::new();
    let mut next_id = 0usize;
    for node in 0..n {
        if !in_cycle[node] {
            map_id[node] = next_id;
            non_cycle_nodes.push(node);
            next_id += 1;
        }
    }
    let cid = next_id;
    let nc = next_id + 1;
    let mut sub_mat = vec![f64::NEG_INFINITY; nc * nc];
    // Track best real endpoints for edges entering/leaving the contracted supernode `cid`.
    let mut best_in_src: Vec<(usize, usize)> = vec![(0, 0); nc]; // for u' -> cid: (real_u, real_x_in_cycle)
    let mut best_out_dst: Vec<(usize, usize)> = vec![(0, 0); nc]; // for cid -> v': (real_x_in_cycle, real_v)

    for &u in &non_cycle_nodes {
        let uu = map_id[u];
        for &v in &non_cycle_nodes {
            if u != v {
                sub_mat[uu * nc + map_id[v]] = mat[u * n + v];
            }
        }
        // Incoming to cycle: u -> x (x in cycle), reduced weight mat[u->x] - mat[parent[x]->x]
        let mut bw = f64::NEG_INFINITY;
        let mut bpair = (u, cycle[0]);
        for &x in &cycle {
            let w_ux = mat[u * n + x];
            if w_ux == f64::NEG_INFINITY {
                continue;
            }
            let p_x = parent[x];
            let adj = w_ux - mat[p_x * n + x];
            if adj > bw {
                bw = adj;
                bpair = (u, x);
            }
        }
        if bw > f64::NEG_INFINITY {
            sub_mat[uu * nc + cid] = bw;
            best_in_src[uu] = bpair;
        }
        // Outgoing from cycle: x -> v
        if u != 0 {
            let mut ow = f64::NEG_INFINITY;
            let mut opair = (cycle[0], u);
            for &x in &cycle {
                let w = mat[x * n + u];
                if w > ow {
                    ow = w;
                    opair = (x, u);
                }
            }
            if ow > f64::NEG_INFINITY {
                sub_mat[cid * nc + uu] = ow;
                best_out_dst[uu] = opair;
            }
        }
    }

    let sub_parent = edmonds_msa_core(&sub_mat, nc)?;
    let mut res = parent;
    // Expand supernode outgoing edges cid -> v'
    for &v in &non_cycle_nodes {
        if v == 0 {
            continue;
        }
        let vv = map_id[v];
        let sp = sub_parent[vv];
        if sp == cid {
            res[v] = best_out_dst[vv].0;
        } else {
            res[v] = non_cycle_nodes[sp];
        }
    }
    // Expand supernode incoming edge u' -> cid
    let in_u_prime = sub_parent[cid];
    let (real_u, real_x) = best_in_src[in_u_prime];
    res[real_x] = real_u;
    Some(res)
}

/// Fast `O(L)` ArcMax check (Stanojevic & Cohen, EMNLP 2021): returns `Some(heads)` iff
/// greedy per-dependent max-incoming parent yields a valid acyclic single-root arborescence.
fn arcmax_single_root_fast_path(scores: &[f32], n_words: usize) -> Option<Vec<u16>> {
    let stride = n_words + 1;
    if scores.len() < n_words * stride {
        return None;
    }
    let mut parent = vec![0usize; stride];
    let mut root_children = 0usize;
    for i in 0..n_words {
        let child = i + 1;
        let row = &scores[i * stride..(i + 1) * stride];
        let mut best_u = 0usize;
        let mut best_w = if row[0].is_finite() { row[0] as f64 } else { f64::NEG_INFINITY };
        for h in 0..n_words {
            if h == i {
                continue;
            }
            let raw = row[h + 1];
            if !raw.is_finite() {
                continue;
            }
            let w = raw as f64;
            if w > best_w {
                best_w = w;
                best_u = h + 1;
            }
        }
        if best_w == f64::NEG_INFINITY {
            return None;
        }
        if best_u == 0 {
            root_children += 1;
            if root_children > 1 {
                return None;
            }
        }
        parent[child] = best_u;
    }
    if root_children != 1 {
        return None;
    }
    // 3-color cycle check in O(L)
    let mut color = vec![0u8; stride];
    for start in 1..stride {
        if color[start] != 0 {
            continue;
        }
        let mut cur = start;
        let mut path = Vec::new();
        while cur != 0 && color[cur] == 0 {
            color[cur] = 1;
            path.push(cur);
            cur = parent[cur];
        }
        if cur != 0 && color[cur] == 1 {
            return None;
        }
        for p in path {
            color[p] = 2;
        }
    }
    Some((1..stride).map(|v| parent[v] as u16).collect())
}

/// Exact single-root Chu-Liu/Edmonds maximum spanning arborescence accelerated with:
/// 1. `O(L)` ArcMax greedy tree fast-path check (Stanojevic & Cohen, EMNLP 2021).
/// 2. Single-pass Root-Edge Reweighting (`c = 1 + L * (w_max - w_min)`) reducing constrained
///    single-root MSA to a single unconstrained `edmonds_msa_core` call.
pub fn chuliu_edmonds_one_root(scores: &[f32], n_words: usize) -> Vec<u16> {
    if n_words == 0 {
        return Vec::new();
    }
    if n_words == 1 {
        return vec![0u16];
    }
    if let Some(fast) = arcmax_single_root_fast_path(scores, n_words) {
        return fast;
    }

    let n = n_words + 1;
    let mut base_mat = vec![f64::NEG_INFINITY; n * n];
    let mut w_min = f64::INFINITY;
    let mut w_max = f64::NEG_INFINITY;
    for i in 0..n_words {
        let child = i + 1;
        let r0 = scores[i * n];
        if r0.is_finite() {
            let v0 = r0 as f64;
            base_mat[child] = v0;
            w_min = w_min.min(v0);
            w_max = w_max.max(v0);
        }
        for h in 0..n_words {
            if h == i {
                continue;
            }
            let head = h + 1;
            let rh = scores[i * n + head];
            if rh.is_finite() {
                let vh = rh as f64;
                base_mat[head * n + child] = vh;
                w_min = w_min.min(vh);
                w_max = w_max.max(vh);
            }
        }
    }

    // Stanojevic & Cohen (EMNLP 2021) Single-Pass Root-Edge Reweighting:
    // Subtract constant penalty c = 1 + L * (w_max - w_min) from all ROOT -> child arcs
    // so any tree with k >= 2 root edges is strictly dominated by every single-root tree.
    if w_min.is_finite() && w_max.is_finite() {
        let c = 1.0 + (n_words as f64) * (w_max - w_min).max(0.0);
        let mut reweighted = base_mat.clone();
        for child in 1..n {
            if reweighted[child].is_finite() {
                reweighted[child] -= c;
            }
        }
        if let Some(tree) = edmonds_msa_core(&reweighted, n) {
            let root_children = (1..n).filter(|&v| tree[v] == 0).count();
            if root_children == 1 {
                return (1..n).map(|v| tree[v] as u16).collect();
            }
        }
    }

    // Defensive fallback for degenerate non-finite edge inputs.
    let mut best_tree: Option<Vec<usize>> = None;
    let mut best_score = f64::NEG_INFINITY;
    for r in 1..n {
        let mut constrained = base_mat.clone();
        for other in 1..n {
            if other != r {
                constrained[other] = f64::NEG_INFINITY;
            }
        }
        if let Some(tree) = edmonds_msa_core(&constrained, n) {
            let total: f64 = (1..n).map(|v| base_mat[tree[v] * n + v]).sum();
            if total > best_score {
                best_score = total;
                best_tree = Some(tree);
            }
        }
    }
    match best_tree {
        Some(tree) => (1..n).map(|v| tree[v] as u16).collect(),
        None => (0..n_words)
            .map(|i| if i == 0 { 0 } else { 1 })
            .collect(),
    }
}

/// Forward outputs from [`StaticNmsRuntime::forward_tokens`].
#[derive(Debug, Clone)]
pub struct StaticNmsForwardOut {
    pub p_head_256: Vec<f32>,
    pub p_mod_256: Vec<f32>,
    pub aux_polar_16: Vec<f32>,
    pub aux_clause_16: Vec<f32>,
    pub upos_logits: Vec<f32>,
    pub role_logits: Vec<f32>,
    pub lemma_op_logits: Vec<f32>,
    pub clause_logits: Vec<f32>,
    pub polarity_logits: Vec<f32>,
    pub bio_logits: Vec<f32>,
    pub arc_scores: Vec<f32>,
    pub heads: Vec<u16>,
    pub deprel_logits: Vec<f32>,
    pub deprel_ids: Vec<u8>,
    pub word_vecs_256: Vec<[f32; SEM_DIM]>,
}

enum HeadWeights {
    Q8 { raw: Vec<u8>, nb: usize },
    F32 { raw: Vec<f32> },
}

/// Pure-Rust CPU runtime for distilled `StaticNmsEncoder` + `PackedSyntaxHead` checkpoints (`wasm32`-clean).
pub struct StaticNmsRuntime {
    pub d_model: usize,
    pub vocab_size: usize,
    pub norm_eps: f32,
    vocab_q8: Vec<u8>,
    sif_weights: Vec<f32>,
    subword_gate: Vec<f32>,
    oov_char_scale: Vec<f32>,
    gate_beta: [f32; 4],
    dw_weight: Vec<f32>,
    dw_bias: Vec<f32>,
    local_gate: Vec<f32>,
    rms_weight: Vec<f32>,
    head_w: HeadWeights,
    b_packed: Vec<f32>,
    root_arc_k: [f32; BIAFFINE_RANK],
    root_rel_k: [f32; BIAFFINE_RANK],
    arc_rel_bias: Vec<f32>,
    deprel_biaffine: Vec<f32>,
}

struct SafeTensorEntry<'a> {
    dtype: String,
    shape: Vec<usize>,
    data: &'a [u8],
}

fn parse_safetensors(bytes: &[u8]) -> Result<HashMap<String, SafeTensorEntry<'_>>> {
    if bytes.len() < 8 {
        bail!("safetensors buffer too small ({} bytes)", bytes.len());
    }
    let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    let data_start = 8usize
        .checked_add(header_len)
        .context("safetensors header length overflow")?;
    if data_start > bytes.len() {
        bail!("safetensors header exceeds buffer bounds");
    }
    let header_json: Value = serde_json::from_slice(&bytes[8..data_start])
        .context("invalid safetensors JSON header")?;
    let obj = header_json
        .as_object()
        .context("safetensors header is not a JSON object")?;
    let payload = &bytes[data_start..];
    let mut out = HashMap::new();
    for (name, val) in obj {
        if name == "__metadata__" {
            continue;
        }
        let m = val
            .as_object()
            .with_context(|| format!("tensor {name} header entry is not an object"))?;
        let dtype = m
            .get("dtype")
            .and_then(|v| v.as_str())
            .with_context(|| format!("tensor {name} missing dtype"))?
            .to_string();
        if dtype == "F16" {
            bail!("safetensors forbidden dtype F16 in tensor {name}");
        }
        let shape_arr = m
            .get("shape")
            .and_then(|v| v.as_array())
            .with_context(|| format!("tensor {name} missing shape"))?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        for d in shape_arr {
            shape.push(
                d.as_u64()
                    .with_context(|| format!("tensor {name} invalid dim"))?
                    as usize,
            );
        }
        let offs = m
            .get("data_offsets")
            .and_then(|v| v.as_array())
            .with_context(|| format!("tensor {name} missing data_offsets"))?;
        if offs.len() != 2 {
            bail!("tensor {name} data_offsets must have len 2");
        }
        let s = offs[0].as_u64().context("invalid data_offsets[0]")? as usize;
        let e = offs[1].as_u64().context("invalid data_offsets[1]")? as usize;
        if s > e || e > payload.len() {
            bail!("tensor {name} offsets [{s}, {e}) out of bounds ({})", payload.len());
        }
        out.insert(
            name.clone(),
            SafeTensorEntry {
                dtype,
                shape,
                data: &payload[s..e],
            },
        );
    }
    Ok(out)
}

fn read_f32_tensor(map: &HashMap<String, SafeTensorEntry<'_>>, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
    let e = map
        .get(name)
        .with_context(|| format!("missing tensor {name}"))?;
    match e.dtype.as_str() {
        "F32" => {
            if e.data.len() % 4 != 0 {
                bail!("tensor {name} F32 byte length {} not divisible by 4", e.data.len());
            }
            let v: Vec<f32> = e
                .data
                .chunks_exact(4)
                .map(|c| {
                    let x = f32::from_le_bytes(c.try_into().unwrap());
                    x
                })
                .collect();
            if v.iter().any(|x| !x.is_finite()) {
                bail!("tensor {name} contains non-finite F32 values");
            }
            Ok((v, e.shape.clone()))
        }
        "BF16" => {
            if e.data.len() % 2 != 0 {
                bail!("tensor {name} BF16 byte length {} not divisible by 2", e.data.len());
            }
            let v: Vec<f32> = e
                .data
                .chunks_exact(2)
                .map(|c| {
                    let hi = u16::from_le_bytes([c[0], c[1]]) as u32;
                    f32::from_bits(hi << 16)
                })
                .collect();
            if v.iter().any(|x| !x.is_finite()) {
                bail!("tensor {name} contains non-finite BF16 values");
            }
            Ok((v, e.shape.clone()))
        }
        other => bail!("tensor {name} unsupported float dtype {other}"),
    }
}

impl StaticNmsRuntime {
    /// Loads a `stanza_static_nms_v2.safetensors` byte buffer (`wasm32`-clean, no mmap).
    pub fn from_safetensors_bytes(bytes: &[u8]) -> Result<Self> {
        let map = parse_safetensors(bytes)?;
        let (sif_weights, sif_shape) = read_f32_tensor(&map, "vocab.sif_weights")?;
        if sif_shape.len() != 1 {
            bail!("vocab.sif_weights shape {:?} != [V]", sif_shape);
        }
        let vocab_size = sif_shape[0];
        let (subword_gate, sg_shape) = read_f32_tensor(&map, "stem.subword_gate.weight")?;
        if sg_shape.len() != 1 {
            bail!("stem.subword_gate.weight shape {:?} != [D]", sg_shape);
        }
        let d_model = sg_shape[0];
        if d_model == 0 || !d_model.is_multiple_of(QK8_0) {
            bail!("d_model ({d_model}) must be a positive multiple of {QK8_0}");
        }
        let nb = d_model / QK8_0;

        let vq_entry = map.get("vocab.table.q8_0").context("missing vocab.table.q8_0")?;
        if vq_entry.dtype != "U8" {
            bail!("vocab.table.q8_0 expected U8, got {}", vq_entry.dtype);
        }
        let expected_vbytes = vocab_size * nb * Q8_BLOCK_BYTES;
        if vq_entry.data.len() != expected_vbytes {
            bail!(
                "vocab.table.q8_0 byte len {} != expected {}",
                vq_entry.data.len(),
                expected_vbytes
            );
        }
        let vocab_q8 = vq_entry.data.to_vec();

        let (oov_char_scale, ocs_shape) = read_f32_tensor(&map, "oov.char_scale")?;
        if ocs_shape != [d_model] {
            bail!("oov.char_scale shape {:?} != [{d_model}]", ocs_shape);
        }
        let (beta_v, beta_shape) = read_f32_tensor(&map, "oov.gate_beta")?;
        if beta_shape != [4] {
            bail!("oov.gate_beta shape {:?} != [4]", beta_shape);
        }
        let gate_beta = [beta_v[0], beta_v[1], beta_v[2], beta_v[3]];

        let (dw_weight, dw_shape) = read_f32_tensor(&map, "conv.dw_taps.weight")?;
        if dw_shape != [3, 3, d_model] {
            bail!("conv.dw_taps.weight shape {:?} != [3, 3, {d_model}]", dw_shape);
        }
        let (dw_bias, dwb_shape) = read_f32_tensor(&map, "conv.dw_taps.bias")?;
        if dwb_shape != [d_model] {
            bail!("conv.dw_taps.bias shape {:?} != [{d_model}]", dwb_shape);
        }
        let (local_gate, lg_shape) = read_f32_tensor(&map, "conv.local_gate")?;
        if lg_shape != [d_model] {
            bail!("conv.local_gate shape {:?} != [{d_model}]", lg_shape);
        }
        let (rms_weight, rms_shape) = read_f32_tensor(&map, "conv.rms_norm.weight")?;
        if rms_shape != [d_model] {
            bail!("conv.rms_norm.weight shape {:?} != [{d_model}]", rms_shape);
        }

        let head_w = if let Some(hq) = map.get("head.w_packed.q8_0") {
            if hq.dtype != "U8" {
                bail!("head.w_packed.q8_0 expected U8, got {}", hq.dtype);
            }
            let exp_h = PACKED_OUT_DIM * nb * Q8_BLOCK_BYTES;
            if hq.data.len() != exp_h {
                bail!("head.w_packed.q8_0 byte len {} != expected {exp_h}", hq.data.len());
            }
            HeadWeights::Q8 {
                raw: hq.data.to_vec(),
                nb,
            }
        } else if map.contains_key("head.w_packed.bf16") {
            let (raw, sh) = read_f32_tensor(&map, "head.w_packed.bf16")?;
            if sh != [PACKED_OUT_DIM, d_model] {
                bail!("head.w_packed.bf16 shape {:?} != [{PACKED_OUT_DIM}, {d_model}]", sh);
            }
            HeadWeights::F32 { raw }
        } else {
            let (raw, sh) = read_f32_tensor(&map, "head.w_packed")?;
            if sh != [PACKED_OUT_DIM, d_model] {
                bail!("head.w_packed shape {:?} != [{PACKED_OUT_DIM}, {d_model}]", sh);
            }
            HeadWeights::F32 { raw }
        };

        let (b_packed, bp_shape) = read_f32_tensor(&map, "head.b_packed")?;
        if bp_shape != [PACKED_OUT_DIM] {
            bail!("head.b_packed shape {:?} != [{PACKED_OUT_DIM}]", bp_shape);
        }
        let (rac, rac_sh) = read_f32_tensor(&map, "head.root_arc_k")?;
        if rac.len() != BIAFFINE_RANK || !(rac_sh == [BIAFFINE_RANK] || rac_sh == [1, 1, BIAFFINE_RANK]) {
            bail!("head.root_arc_k shape {:?} invalid", rac_sh);
        }
        let mut root_arc_k = [0.0f32; BIAFFINE_RANK];
        root_arc_k.copy_from_slice(&rac);

        let (rrc, rrc_sh) = read_f32_tensor(&map, "head.root_rel_k")?;
        if rrc.len() != BIAFFINE_RANK || !(rrc_sh == [BIAFFINE_RANK] || rrc_sh == [1, 1, BIAFFINE_RANK]) {
            bail!("head.root_rel_k shape {:?} invalid", rrc_sh);
        }
        let mut root_rel_k = [0.0f32; BIAFFINE_RANK];
        root_rel_k.copy_from_slice(&rrc);

        let (arc_rel_bias, arb_sh) = read_f32_tensor(&map, "head.arc_rel_bias")?;
        let win_len = (REL_BIAS_WINDOW as usize) * 2 + 1;
        if arb_sh != [win_len] {
            bail!("head.arc_rel_bias shape {:?} != [{win_len}]", arb_sh);
        }
        let (deprel_biaffine, db_sh) = read_f32_tensor(&map, "head.deprel_biaffine")?;
        if db_sh != [NUM_DEPREL, BIAFFINE_RANK, BIAFFINE_RANK] {
            bail!(
                "head.deprel_biaffine shape {:?} != [{NUM_DEPREL}, {BIAFFINE_RANK}, {BIAFFINE_RANK}]",
                db_sh
            );
        }

        Ok(Self {
            d_model,
            vocab_size,
            norm_eps: 1e-6,
            vocab_q8,
            sif_weights,
            subword_gate,
            oov_char_scale,
            gate_beta,
            dw_weight,
            dw_bias,
            local_gate,
            rms_weight,
            head_w,
            b_packed,
            root_arc_k,
            root_rel_k,
            arc_rel_bias,
            deprel_biaffine,
        })
    }

    /// Runs the full Direction B pipeline (`q8_sif_segpool` -> `bidir_dwconv1d_norm` ->
    /// 832-ch `PackedSyntaxHead` -> Chu-Liu/Edmonds single-root tree -> `deprel_8`) on one utterance.
    pub fn forward_tokens(
        &self,
        sub_ids: &[u32],
        word_ptr: &[u32],
        word_feats: Option<&[f32]>,
        oov_vec: Option<&[f32]>,
    ) -> Result<StaticNmsForwardOut> {
        if word_ptr.is_empty() {
            bail!("StaticNmsRuntime::forward_tokens: word_ptr is empty");
        }
        let w = word_ptr.len() - 1;
        let d = self.d_model;
        let nb = d / QK8_0;
        if let Some(wf) = word_feats {
            if wf.len() != w * 2 {
                bail!("word_feats len {} != {}", wf.len(), w * 2);
            }
        }
        if let Some(ov) = oov_vec {
            if ov.len() != w * d {
                bail!("oov_vec len {} != {}", ov.len(), w * d);
            }
        }

        // Stage 1: Q8_0 SIF segment pool + OOV gate residual.
        let mut pooled = vec![0.0f32; w * d];
        let mut acc = vec![0.0f32; d];
        let mut tmp = vec![0.0f32; d];
        for wi in 0..w {
            let start = word_ptr[wi] as usize;
            let end = (word_ptr[wi + 1] as usize).min(sub_ids.len());
            if start >= end {
                continue;
            }
            acc.fill(0.0);
            let mut weight_sum = 0.0f32;
            for &vid_u32 in &sub_ids[start..end] {
                let vid = vid_u32 as usize;
                let sif = if vid < self.vocab_size {
                    self.sif_weights[vid]
                } else {
                    1.0
                };
                let mut gdot = 0.0f32;
                for c in 0..d {
                    let val = if vid < self.vocab_size {
                        q8_0_elem(&self.vocab_q8, vid, c, nb)
                    } else {
                        0.0
                    };
                    tmp[c] = val;
                    gdot = val.mul_add(self.subword_gate[c], gdot);
                }
                let alpha = sigmoid_f32(gdot);
                let w_sub = sif * alpha;
                weight_sum += w_sub;
                for c in 0..d {
                    acc[c] = w_sub.mul_add(tmp[c], acc[c]);
                }
            }
            let inv_w = if weight_sum > 1e-6 {
                1.0 / weight_sum
            } else {
                0.0
            };
            let mut sq_static = 0.0f32;
            for c in 0..d {
                acc[c] *= inv_w;
                sq_static = acc[c].mul_add(acc[c], sq_static);
            }
            let og = if oov_vec.is_some() {
                let static_norm = sq_static.sqrt();
                let (oov_frac, tag_dens) =
                    word_feats.map_or((0.0, 0.0), |wf| (wf[wi * 2], wf[wi * 2 + 1]));
                sigmoid_f32(
                    self.gate_beta[0] * oov_frac
                        + self.gate_beta[1] * tag_dens
                        + self.gate_beta[2] * static_norm
                        + self.gate_beta[3],
                )
            } else {
                0.0
            };
            let row_off = wi * d;
            for c in 0..d {
                let mut v = acc[c];
                if let Some(ov) = oov_vec {
                    v = (og * self.oov_char_scale[c]).mul_add(ov[row_off + c], v);
                }
                pooled[row_off + c] = v;
            }
        }

        // Stage 2: Bidirectional multi-scale dilated DWConv1D (d=1,2,4) + local gate + RMSNorm.
        const DILATIONS: [isize; 3] = [1, 2, 4];
        let mut conv = vec![0.0f32; w * d];
        let mut r_buf = vec![0.0f32; d];
        for wi in 0..w {
            let row_off = wi * d;
            let mut sq_sum = 0.0f32;
            for c in 0..d {
                let xc = pooled[row_off + c];
                let mut cacc = self.dw_bias[c];
                for (s, &dil) in DILATIONS.iter().enumerate() {
                    let wb = (s * 3) * d + c;
                    let tl = wi as isize - dil;
                    let tr = wi as isize + dil;
                    let xl = if tl >= 0 {
                        pooled[(tl as usize) * d + c]
                    } else {
                        0.0
                    };
                    let xr = if tr < w as isize {
                        pooled[(tr as usize) * d + c]
                    } else {
                        0.0
                    };
                    cacc += self.dw_weight[wb] * xl
                        + self.dw_weight[wb + d] * xc
                        + self.dw_weight[wb + 2 * d] * xr;
                }
                let g = sigmoid_f32(self.local_gate[c]);
                let r = xc + g * silu_f32(cacc);
                r_buf[c] = r;
                sq_sum += r * r;
            }
            let inv_rms = 1.0f32 / (sq_sum / (d as f32) + self.norm_eps).sqrt();
            for c in 0..d {
                conv[row_off + c] = (r_buf[c] * inv_rms) * self.rms_weight[c];
            }
        }

        // Stage 3: Packed 832-channel syntax + semantic projection.
        let mut proj = vec![0.0f32; w * PACKED_OUT_DIM];
        for wi in 0..w {
            let xr = &conv[wi * d..(wi + 1) * d];
            let pr = &mut proj[wi * PACKED_OUT_DIM..(wi + 1) * PACKED_OUT_DIM];
            match &self.head_w {
                HeadWeights::Q8 { raw, nb } => {
                    for o in 0..PACKED_OUT_DIM {
                        let mut dot = 0.0f32;
                        for b_idx in 0..*nb {
                            let blk_off = (o * (*nb) + b_idx) * Q8_BLOCK_BYTES;
                            let scale = f16_to_f32(u16::from_le_bytes([raw[blk_off], raw[blk_off + 1]]));
                            let mut sub_dot = 0.0f32;
                            let base_c = b_idx * QK8_0;
                            for lane in 0..QK8_0 {
                                let q = raw[blk_off + 2 + lane] as i8;
                                sub_dot = xr[base_c + lane].mul_add(q as f32, sub_dot);
                            }
                            dot = scale.mul_add(sub_dot, dot);
                        }
                        pr[o] = dot + self.b_packed[o];
                    }
                }
                HeadWeights::F32 { raw } => {
                    for o in 0..PACKED_OUT_DIM {
                        let wr = &raw[o * d..(o + 1) * d];
                        let mut dot = 0.0f32;
                        for c in 0..d {
                            dot = xr[c].mul_add(wr[c], dot);
                        }
                        pr[o] = dot + self.b_packed[o];
                    }
                }
            }
        }

        // Slice all outputs matching `PackedWordOutputs`.
        let mut p_head_256 = Vec::with_capacity(w * SEM_DIM);
        let mut p_mod_256 = Vec::with_capacity(w * SEM_DIM);
        let mut aux_polar_16 = Vec::with_capacity(w * POLAR_DIM);
        let mut aux_clause_16 = Vec::with_capacity(w * CLAUSE_DIM);
        let mut q_arc = Vec::with_capacity(w * BIAFFINE_RANK);
        let mut k_arc = Vec::with_capacity(w * BIAFFINE_RANK);
        let mut q_rel = Vec::with_capacity(w * BIAFFINE_RANK);
        let mut k_rel = Vec::with_capacity(w * BIAFFINE_RANK);
        let mut upos_logits = Vec::with_capacity(w * 8);
        let mut role_logits = Vec::with_capacity(w * 6);
        let mut lemma_op_logits = Vec::with_capacity(w * 8);
        let mut clause_logits = Vec::with_capacity(w * 4);
        let mut polarity_logits = Vec::with_capacity(w * 3);
        let mut bio_logits = Vec::with_capacity(w * 2);
        let mut word_vecs_256 = Vec::with_capacity(w);

        for wi in 0..w {
            let pr = &proj[wi * PACKED_OUT_DIM..(wi + 1) * PACKED_OUT_DIM];
            let ph = &pr[0..256];
            p_head_256.extend_from_slice(ph);
            let ph_unit = unit_64(ph);
            let mut arr = [0.0f32; SEM_DIM];
            arr.copy_from_slice(&ph_unit);
            word_vecs_256.push(arr);

            p_mod_256.extend_from_slice(&pr[256..512]);
            aux_polar_16.extend_from_slice(&pr[512..528]);
            aux_clause_16.extend_from_slice(&pr[528..544]);
            q_arc.extend_from_slice(&pr[544..608]);
            k_arc.extend_from_slice(&pr[608..672]);
            q_rel.extend_from_slice(&pr[672..736]);
            k_rel.extend_from_slice(&pr[736..800]);
            upos_logits.extend_from_slice(&pr[800..808]);
            role_logits.extend_from_slice(&pr[808..814]);
            lemma_op_logits.extend_from_slice(&pr[814..822]);
            clause_logits.extend_from_slice(&pr[822..826]);
            polarity_logits.extend_from_slice(&pr[826..829]);
            bio_logits.extend_from_slice(&pr[829..831]);
        }

        // Arc biaffine scores `[W, W + 1]`.
        let scale = 1.0f32 / (BIAFFINE_RANK as f32).sqrt();
        let mut arc_scores = vec![0.0f32; w * (w + 1)];
        for i in 0..w {
            let qi = &q_arc[i * BIAFFINE_RANK..(i + 1) * BIAFFINE_RANK];
            let mut root_dot = 0.0f32;
            for r in 0..BIAFFINE_RANK {
                root_dot = qi[r].mul_add(self.root_arc_k[r], root_dot);
            }
            arc_scores[i * (w + 1)] = root_dot * scale;
            for j in 0..w {
                let kj = &k_arc[j * BIAFFINE_RANK..(j + 1) * BIAFFINE_RANK];
                let mut dot = 0.0f32;
                for r in 0..BIAFFINE_RANK {
                    dot = qi[r].mul_add(kj[r], dot);
                }
                let dist = ((j as isize) - (i as isize)).clamp(-REL_BIAS_WINDOW, REL_BIAS_WINDOW);
                let rel_b = self.arc_rel_bias[(dist + REL_BIAS_WINDOW) as usize];
                arc_scores[i * (w + 1) + (j + 1)] = dot * scale + rel_b;
            }
        }

        let heads = chuliu_edmonds_one_root(&arc_scores, w);

        // Head-conditioned deprel_8 `[W, 8]`.
        let mut deprel_logits = Vec::with_capacity(w * NUM_DEPREL);
        let mut deprel_ids = Vec::with_capacity(w);
        for (i, &head_1based) in heads.iter().enumerate() {
            let qi = &q_rel[i * BIAFFINE_RANK..(i + 1) * BIAFFINE_RANK];
            let k_slice: &[f32] = if head_1based == 0 {
                &self.root_rel_k
            } else {
                let hi = ((head_1based as usize) - 1).min(w - 1);
                &k_rel[hi * BIAFFINE_RANK..(hi + 1) * BIAFFINE_RANK]
            };
            let mut best_rel = 0u8;
            let mut best_val = f32::NEG_INFINITY;
            for rel_idx in 0..NUM_DEPREL {
                let u_mat = &self.deprel_biaffine
                    [rel_idx * BIAFFINE_RANK * BIAFFINE_RANK..(rel_idx + 1) * BIAFFINE_RANK * BIAFFINE_RANK];
                let mut acc = 0.0f32;
                for a in 0..BIAFFINE_RANK {
                    let qa = qi[a];
                    let row = &u_mat[a * BIAFFINE_RANK..(a + 1) * BIAFFINE_RANK];
                    let mut dot = 0.0f32;
                    for c in 0..BIAFFINE_RANK {
                        dot = row[c].mul_add(k_slice[c], dot);
                    }
                    acc = qa.mul_add(dot, acc);
                }
                deprel_logits.push(acc);
                if acc > best_val {
                    best_val = acc;
                    best_rel = rel_idx as u8;
                }
            }
            deprel_ids.push(best_rel);
        }

        Ok(StaticNmsForwardOut {
            p_head_256,
            p_mod_256,
            aux_polar_16,
            aux_clause_16,
            upos_logits,
            role_logits,
            lemma_op_logits,
            clause_logits,
            polarity_logits,
            bio_logits,
            arc_scores,
            heads,
            deprel_logits,
            deprel_ids,
            word_vecs_256,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_conversion_matches_ieee() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert!((f16_to_f32(0x3555) - 0.33325195).abs() < 1e-4);
    }

    #[test]
    fn chuliu_edmonds_breaks_cycles_to_single_root() {
        // 3 words: force a strong mutual 2-cycle between words 1 and 2, with word 0 as best root.
        let n_w = 3usize;
        let stride = n_w + 1;
        let mut s = vec![-10.0f32; n_w * stride];
        // Root candidates: 0 strongest
        s[0 * stride + 0] = 2.0;
        s[1 * stride + 0] = 1.0;
        s[2 * stride + 0] = 0.5;
        // Cycle 1 <-> 2
        s[1 * stride + 3] = 5.0; // word 2 -> word 1
        s[2 * stride + 2] = 5.0; // word 1 -> word 2
        // Escape from 0 -> 1
        s[1 * stride + 1] = 1.5;

        let heads = chuliu_edmonds_one_root(&s, n_w);
        assert_eq!(heads.len(), 3);
        assert_eq!(heads.iter().filter(|&&h| h == 0).count(), 1, "must have exactly one root: {heads:?}");
        // Verify acyclicity by walking parent chains to 0 within 3 steps.
        for i in 0..n_w {
            let mut cur = i + 1;
            let mut steps = 0;
            while cur != 0 {
                cur = heads[cur - 1] as usize;
                steps += 1;
                assert!(steps <= n_w, "cycle remained in heads: {heads:?}");
            }
        }
    }

    #[test]
    fn safetensors_rejects_f16_dtype() {
        let hdr = br#"{"bad":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}}"#;
        let mut buf = Vec::new();
        buf.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        buf.extend_from_slice(hdr);
        buf.extend_from_slice(&[0u8; 4]);
        let err = StaticNmsRuntime::from_safetensors_bytes(&buf).err().unwrap();
        assert!(err.to_string().contains("F16"), "unexpected err: {err}");
    }

    #[test]
    fn analyzed_utterance_span_vector_weights_external_head() {
        let words = crate::normalize::normalize("a b").words;
        let mut v0 = [0.0f32; SEM_DIM];
        v0[0] = 1.0;
        let mut v1 = [0.0f32; SEM_DIM];
        v1[1] = 1.0;
        let utt = AnalyzedUtterance {
            words,
            upos_ids: vec![0, 0],
            head_ids: vec![2, 0], // word 0 -> word 1 (inside), word 1 -> ROOT (external -> 1.5x weight)
            deprel_ids: vec![0, 0],
            polarity: vec![0, 0],
            clause_flags: vec![0, 0],
            word_vecs_256: vec![v0, v1],
            aux_polar_16: vec![[0.5f32; POLAR_DIM]; 2],
            aux_clause_16: vec![[0.25f32; CLAUSE_DIM]; 2],
        };
        let sv = utt.span_vector(0, 2, &[], VectorView::Semantic256);
        assert_eq!(sv.len(), 256);
        assert!(sv[1] > sv[0], "head-anchored weight should dominate: {} vs {}", sv[1], sv[0]);
        let cv = utt.span_vector(0, 2, &[], VectorView::Combined288 { eta_polar: 0.3, eta_clause: 0.2 });
        assert_eq!(cv.len(), 288);
    }

    #[test]
    fn g2_stanojevic_cohen_arcmax_and_reweighting_matches_exact_root_sweep() {
        // 50 diverse graphs including multi-root unconstrained traps and cycles
        let mut seed = 20260501u64;
        let mut next_f32 = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((seed >> 40) as f32) / (1u32 << 24) as f32) * 10.0 - 5.0
        };

        for n_w in [2usize, 4, 6, 8, 12] {
            for trial in 0..20 {
                let stride = n_w + 1;
                let mut scores = vec![0.0f32; n_w * stride];
                for i in 0..n_w {
                    for h in 0..stride {
                        scores[i * stride + h] = next_f32();
                    }
                    // On even trials force multiple positive root arcs so ArcMax rejects & reweight triggers
                    if trial % 2 == 0 {
                        scores[i * stride] += 4.5;
                    }
                }
                let got = chuliu_edmonds_one_root(&scores, n_w);
                assert_eq!(got.iter().filter(|&&h| h == 0).count(), 1);

                // Brute-force per-root constrained Edmonds score verification
                let mut best_ref_score = f64::NEG_INFINITY;
                let n = n_w + 1;
                let mut base_mat = vec![f64::NEG_INFINITY; n * n];
                for i in 0..n_w {
                    base_mat[i + 1] = scores[i * stride] as f64;
                    for h in 0..n_w {
                        if h != i {
                            base_mat[(h + 1) * n + (i + 1)] = scores[i * stride + h + 1] as f64;
                        }
                    }
                }
                for r in 1..n {
                    let mut constrained = base_mat.clone();
                    for other in 1..n {
                        if other != r {
                            constrained[other] = f64::NEG_INFINITY;
                        }
                    }
                    if let Some(tree) = edmonds_msa_core(&constrained, n) {
                        let tot: f64 = (1..n).map(|v| base_mat[tree[v] * n + v]).sum();
                        if tot > best_ref_score {
                            best_ref_score = tot;
                        }
                    }
                }
                let got_score: f64 = (1..n).map(|v| base_mat[(got[v - 1] as usize) * n + v]).sum();
                assert!(
                    (got_score - best_ref_score).abs() < 1e-6,
                    "n_w={n_w} trial={trial}: got_score={got_score} best_ref_score={best_ref_score}"
                );
            }
        }
    }
}
