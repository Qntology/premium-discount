//! 5-Slot Dynamic Lexicon Schema (`semantic`, `bias`, `prejudice`, `exact`, `surface`),
//! deterministic script-aware slot routing, OOV dustbin capture, and the
//! `L3 -> L2 -> L1 -> L0` hot-swappable overlay bank.
//!
//! The original [`crate::DomainSpec`] remains the four-slot compatibility surface.
//! This module is the additive five-slot contract used by automated domain
//! lexicon discovery; static callers can convert with
//! `LexiconNodeSpec::from(DomainSpec { .. })`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, RwLock};

use anyhow::{bail, Result};
use daachorse::{CharwiseDoubleArrayAhoCorasick, CharwiseDoubleArrayAhoCorasickBuilder, MatchKind};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// `premium-discount-nms::embed::TextEmbedder`-compatible unit embedder.
pub trait OverlayEmbedder: Send + Sync {
    fn embed_unit(&self, text: &str) -> Vec<f32>;
}

/// Small analyzed word contract used by the overlay (the host can map its
/// `normalize::Word`/Stanza output into this type).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct AnalyzedWord {
    pub surface: String,
    /// Josa-peeled lemma ("CBAM의" -> "CBAM").
    pub lemma: String,
    /// Request-ending-stripped stem.
    pub stem: String,
    pub upos: String,
    pub deprel: String,
    pub head: Option<usize>,
    pub negated: bool,
}

/// Overlay tiers in backoff order. Declaration order is intentional: a
/// `BTreeMap` visits L3, L2, L1, L0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum LexiconTier {
    /// L3: on-device personal lexicon (`Scope::secondary`).
    L3UserLocal,
    /// L2: team role-slot lexicon (`Scope::primary`, K=4 slots 0..4).
    L2TeamRole(u8),
    /// L1: organization-wide standard (`Scope::global`).
    L1OrgStandard,
    /// L0: read-only static seed lexicon.
    L0StaticBase,
}

/// Persisted-team write protection state (`SDS::TeamFate`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OverlayTeamFate {
    Active,
    /// Real team file exists on disk but the user is logged out; do not replace L2.
    Hold,
    Discard,
}

/// Five-slot dictionary node: semantic/bias/prejudice/exact/surface.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LexiconNodeSpec<M> {
    pub key: String,
    pub tier: LexiconTier,
    pub payload: M,
    /// Definition that passed `synthesis_fact_gate` (two source-value anchors).
    pub semantic: Option<String>,
    /// Semantic matching phrases and weights.
    pub bias: Vec<(String, f32)>,
    /// Confusion suppression phrases for neighboring domains.
    pub prejudice: Vec<String>,
    /// Agglutinative prefix and CJK longest-match slot.
    pub exact: Vec<String>,
    /// Exact word-form/lemma-only slot. Unlike `exact`, this never expands a
    /// short Latin stem into derived words ("order" -> "orderly").
    pub surface: Vec<String>,
}

impl<M> From<crate::domain::DomainSpec<M>> for LexiconNodeSpec<M> {
    fn from(spec: crate::domain::DomainSpec<M>) -> Self {
        Self {
            key: spec.key,
            tier: LexiconTier::L0StaticBase,
            payload: spec.payload,
            semantic: None,
            bias: spec.bias,
            prejudice: spec.prejudice,
            exact: spec.exact,
            surface: Vec::new(),
        }
    }
}

/// Deterministic slot-routing result for a candidate term.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum SlotRouteDecision {
    RejectIdLeak { reason: &'static str },
    SurfaceAndBias { canonical: String },
    ExactAndBias { canonical: String },
    PhraseBiasOnly { canonical: String },
}

#[inline]
fn is_hangul_or_kana(c: char) -> bool {
    matches!(
        c as u32,
        0xAC00..=0xD7A3 | 0x3131..=0x318E | 0x3040..=0x309F | 0x30A0..=0x30FF
    )
}

#[inline]
fn is_cjk_ideograph(c: char) -> bool {
    matches!(c as u32, 0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0xF900..=0xFAFF)
}

/// Rejects document/instance identifiers and routes all remaining candidates
/// by script and length.
pub fn route_candidate_term(raw: &str) -> SlotRouteDecision {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return SlotRouteDecision::RejectIdLeak {
            reason: "empty_term",
        };
    }

    let char_count = trimmed.chars().count();
    let has_ascii_alpha = trimmed.chars().any(|c| c.is_ascii_alphabetic());
    let has_ascii_digit = trimmed.chars().any(|c| c.is_ascii_digit());
    let delimiter_count = trimmed
        .chars()
        .filter(|&c| c == '-' || c == '_' || c == '/' || c == '#')
        .count();

    if char_count >= 5 && has_ascii_alpha && has_ascii_digit {
        return SlotRouteDecision::RejectIdLeak {
            reason: "alphanumeric_document_identifier",
        };
    }
    if trimmed
        .chars()
        .all(|c| c.is_ascii_digit() || c.is_ascii_punctuation())
    {
        return SlotRouteDecision::RejectIdLeak {
            reason: "numeric_or_punctuation_literal",
        };
    }
    if delimiter_count >= 2 && has_ascii_digit {
        return SlotRouteDecision::RejectIdLeak {
            reason: "structured_reference_code",
        };
    }

    if trimmed.chars().any(char::is_whitespace) {
        let normalized = trimmed.split_whitespace().collect::<Vec<_>>().join(" ");
        return SlotRouteDecision::PhraseBiasOnly {
            canonical: normalized,
        };
    }

    if trimmed.chars().all(|c| c.is_ascii_alphabetic()) {
        if char_count <= 6 {
            return SlotRouteDecision::SurfaceAndBias {
                canonical: trimmed.to_ascii_lowercase(),
            };
        }
        return SlotRouteDecision::ExactAndBias {
            canonical: trimmed.to_ascii_lowercase(),
        };
    }

    let all_ko_ja_cjk = trimmed
        .chars()
        .all(|c| is_hangul_or_kana(c) || is_cjk_ideograph(c) || c == '·');
    if all_ko_ja_cjk && char_count >= 2 {
        return SlotRouteDecision::ExactAndBias {
            canonical: trimmed.to_string(),
        };
    }

    if char_count <= 6 {
        SlotRouteDecision::SurfaceAndBias {
            canonical: trimmed.to_lowercase(),
        }
    } else {
        SlotRouteDecision::ExactAndBias {
            canonical: trimmed.to_lowercase(),
        }
    }
}

#[derive(Debug, Clone)]
struct CompiledNode<M> {
    key: String,
    payload: M,
    semantic: Option<String>,
    bias_vecs: Vec<(Vec<f32>, f32)>,
    prej_vecs: Vec<Vec<f32>>,
    exact_compact: Vec<(String, usize)>,
    surface_set: HashSet<String>,
}

/// Immutable compiled snapshot of one tier. Swapping the `Arc` is atomic.
pub struct CompiledTierBank<M> {
    pub tier: LexiconTier,
    pub generation_sha256: [u8; 32],
    nodes: Vec<CompiledNode<M>>,
    exact_automaton: Option<CharwiseDoubleArrayAhoCorasick<usize>>,
    automaton_patterns: Vec<(String, usize)>,
}

impl<M: Clone> CompiledTierBank<M> {
    pub fn compile<E: OverlayEmbedder>(
        tier: LexiconTier,
        specs: &[LexiconNodeSpec<M>],
        embedder: &E,
    ) -> Result<Self> {
        let mut hasher = Sha256::new();
        hasher.update([tier_tag(tier)]);

        let mut nodes = Vec::with_capacity(specs.len());
        let mut ac_map: BTreeMap<String, usize> = BTreeMap::new();

        for (idx, spec) in specs.iter().enumerate() {
            hasher.update(spec.key.as_bytes());
            if let Some(semantic) = &spec.semantic {
                hasher.update(semantic.as_bytes());
            }
            let bias_vecs = spec
                .bias
                .iter()
                .map(|(phrase, w)| {
                    hasher.update(phrase.as_bytes());
                    (embedder.embed_unit(phrase), *w)
                })
                .collect();
            let prej_vecs = spec
                .prejudice
                .iter()
                .map(|phrase| {
                    hasher.update(phrase.as_bytes());
                    embedder.embed_unit(phrase)
                })
                .collect();

            let mut exact_compact = Vec::with_capacity(spec.exact.len());
            for ex in &spec.exact {
                let compact: String = ex
                    .chars()
                    .filter(|c| !c.is_whitespace())
                    .collect::<String>()
                    .to_lowercase();
                let c_len = compact.chars().count();
                if c_len >= 2 {
                    hasher.update(compact.as_bytes());
                    exact_compact.push((compact.clone(), c_len));
                    let safe_for_ac = compact
                        .chars()
                        .any(|c| is_hangul_or_kana(c) || is_cjk_ideograph(c))
                        || c_len >= 7;
                    if safe_for_ac {
                        ac_map.entry(compact).or_insert(idx);
                    }
                }
            }

            let mut surface_set = HashSet::with_capacity(spec.surface.len());
            for surf in &spec.surface {
                let norm = surf.trim().to_lowercase();
                if !norm.is_empty() {
                    hasher.update(norm.as_bytes());
                    surface_set.insert(norm);
                }
            }

            nodes.push(CompiledNode {
                key: spec.key.clone(),
                payload: spec.payload.clone(),
                semantic: spec.semantic.clone(),
                bias_vecs,
                prej_vecs,
                exact_compact,
                surface_set,
            });
        }

        let mut automaton_patterns = Vec::with_capacity(ac_map.len());
        let exact_automaton = if ac_map.is_empty() {
            None
        } else {
            let pvals: Vec<(String, usize)> = ac_map
                .into_iter()
                .enumerate()
                .map(|(pat_id, (pat, node_idx))| {
                    automaton_patterns.push((pat.clone(), node_idx));
                    (pat, pat_id)
                })
                .collect();
            let ac = CharwiseDoubleArrayAhoCorasickBuilder::new()
                .match_kind(MatchKind::Standard)
                .build_with_values(pvals)
                .map_err(|e| anyhow::anyhow!("daachorse build failed: {e}"))?;
            Some(ac)
        };

        let generation_sha256: [u8; 32] = hasher.finalize().into();
        Ok(Self {
            tier,
            generation_sha256,
            nodes,
            exact_automaton,
            automaton_patterns,
        })
    }

    pub fn node_payload(&self, idx: usize) -> Option<(&M, Option<&str>)> {
        self.nodes
            .get(idx)
            .map(|n| (&n.payload, n.semantic.as_deref()))
    }

    /// Scores one span against every node in this tier. `surface` and `exact`
    /// never share prefix expansion: only `exact` may use the Korean/Kana
    /// agglutinative suffix path.
    pub fn score_span(&self, words: &[AnalyzedWord], span_vec: &[f32]) -> Vec<(usize, f32)> {
        let joined_surface = words
            .iter()
            .map(|w| w.surface.to_lowercase())
            .collect::<Vec<_>>()
            .join(" ");
        let joined_lemma = words
            .iter()
            .map(|w| {
                if w.lemma.is_empty() {
                    w.surface.to_lowercase()
                } else {
                    w.lemma.to_lowercase()
                }
            })
            .collect::<Vec<_>>()
            .join(" ");
        let compact_lemma: String = joined_lemma
            .chars()
            .filter(|c| !c.is_whitespace())
            .collect();
        let compact_surface: String = joined_surface
            .chars()
            .filter(|c| !c.is_whitespace())
            .collect();

        let mut best_lexical_len = 0usize;
        let mut best_lexical_hits: Vec<(usize, f32)> = Vec::new();

        for (idx, node) in self.nodes.iter().enumerate() {
            if node.surface_set.contains(&joined_surface)
                || node.surface_set.contains(&joined_lemma)
            {
                let match_len = joined_lemma.chars().count();
                update_longest_hit(
                    &mut best_lexical_len,
                    &mut best_lexical_hits,
                    idx,
                    match_len,
                    0.95,
                );
            }

            for (ex_pat, ex_len) in &node.exact_compact {
                if &compact_surface == ex_pat || &compact_lemma == ex_pat {
                    update_longest_hit(
                        &mut best_lexical_len,
                        &mut best_lexical_hits,
                        idx,
                        *ex_len,
                        0.95,
                    );
                } else if *ex_len >= 3
                    && ex_pat.chars().all(is_hangul_or_kana)
                    && compact_surface.starts_with(ex_pat)
                {
                    let leftover = compact_surface.chars().count().saturating_sub(*ex_len);
                    if leftover <= 2 {
                        update_longest_hit(
                            &mut best_lexical_len,
                            &mut best_lexical_hits,
                            idx,
                            *ex_len,
                            0.90,
                        );
                    }
                }
            }
        }

        if let Some(ac) = &self.exact_automaton {
            for mat in ac.find_overlapping_iter(&compact_surface) {
                if mat.start() == 0 && mat.end() == compact_surface.len() {
                    let (ref pat, node_idx) = self.automaton_patterns[mat.value()];
                    update_longest_hit(
                        &mut best_lexical_len,
                        &mut best_lexical_hits,
                        node_idx,
                        pat.chars().count(),
                        0.95,
                    );
                }
            }
        }

        let mut scores = vec![0.0f32; self.nodes.len()];
        if best_lexical_hits.len() == 1 {
            let (win_idx, win_score) = best_lexical_hits[0];
            scores[win_idx] = win_score;
        }

        let prej_weight = if words.len() <= 2 { 0.3f32 } else { 0.7f32 };
        for (idx, node) in self.nodes.iter().enumerate() {
            if scores[idx] >= 0.90 {
                continue;
            }
            let max_bias = node
                .bias_vecs
                .iter()
                .map(|(v, w)| cosine_f32(span_vec, v) * (*w))
                .fold(0.0f32, f32::max);
            let max_prej = node
                .prej_vecs
                .iter()
                .map(|v| cosine_f32(span_vec, v))
                .fold(0.0f32, f32::max);
            scores[idx] = (max_bias - max_prej * prej_weight).max(0.0);
        }

        scores.into_iter().enumerate().collect()
    }
}

fn update_longest_hit(
    best_len: &mut usize,
    hits: &mut Vec<(usize, f32)>,
    node_idx: usize,
    cand_len: usize,
    score: f32,
) {
    if cand_len > *best_len {
        *best_len = cand_len;
        hits.clear();
        hits.push((node_idx, score));
    } else if cand_len == *best_len && cand_len > 0 && !hits.iter().any(|(i, _)| *i == node_idx) {
        hits.push((node_idx, score));
    }
}

#[inline]
fn tier_tag(t: LexiconTier) -> u8 {
    match t {
        LexiconTier::L3UserLocal => 3,
        LexiconTier::L2TeamRole(slot) => 20u8.saturating_add(slot),
        LexiconTier::L1OrgStandard => 1,
        LexiconTier::L0StaticBase => 0,
    }
}

#[inline]
fn cosine_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for i in 0..n {
        let x = a[i] as f64;
        let y = b[i] as f64;
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = (na * nb).sqrt();
    if denom <= 1e-12 {
        0.0
    } else {
        (dot / denom) as f32
    }
}

/// A noun-phrase span absorbed by the virtual NONE_CLASS dustbin.
#[derive(Debug, Clone, PartialEq)]
pub struct OovDustbinCandidate {
    pub span_index: usize,
    pub surface_phrase: String,
    pub lemma_phrase: String,
    pub best_raw_similarity: f32,
    /// Best domain residual minus NONE_CLASS residual; negative means OOV.
    pub margin_vs_none: f64,
}

/// Raw similarity above which a span is treated as a known-domain observation
/// even when a small-sample double-centred margin is negative.  This is the
/// same high-confidence raw band used by the soft checkpoint bridge; it keeps
/// two spans of one known term out of the OOV discovery queue.
const KNOWN_RAW_FALLBACK: f64 = 0.78;

/// Four-tier atomic hot-swap lexicon overlay.
pub struct BiasedTieredOverlayBank<M, E: OverlayEmbedder> {
    embedder: Arc<E>,
    layers: RwLock<BTreeMap<LexiconTier, Arc<CompiledTierBank<M>>>>,
    function_words: HashSet<String>,
    team_fate: RwLock<OverlayTeamFate>,
}

impl<M: Clone + Send + Sync, E: OverlayEmbedder> BiasedTieredOverlayBank<M, E> {
    pub fn new(embedder: Arc<E>, function_words: impl IntoIterator<Item = String>) -> Self {
        Self {
            embedder,
            layers: RwLock::new(BTreeMap::new()),
            function_words: function_words
                .into_iter()
                .map(|w| w.trim().to_lowercase())
                .collect(),
            team_fate: RwLock::new(OverlayTeamFate::Active),
        }
    }

    pub fn set_team_fate(&self, fate: OverlayTeamFate) {
        if let Ok(mut guard) = self.team_fate.write() {
            *guard = fate;
        }
    }

    pub fn team_fate(&self) -> OverlayTeamFate {
        self.team_fate
            .read()
            .map(|g| *g)
            .unwrap_or(OverlayTeamFate::Hold)
    }

    /// Atomic generation swap; L2 writes are refused while `TeamFate::Hold`.
    pub fn hot_swap_tier(
        &self,
        tier: LexiconTier,
        specs: &[LexiconNodeSpec<M>],
    ) -> Result<[u8; 32]> {
        if let LexiconTier::L2TeamRole(slot) = tier {
            if slot >= 4 {
                bail!("L2 team role slot {slot} out of K=4 range");
            }
        }
        if matches!(tier, LexiconTier::L2TeamRole(_)) {
            let fate = *self
                .team_fate
                .read()
                .map_err(|_| anyhow::anyhow!("lock poisoned"))?;
            if fate == OverlayTeamFate::Hold {
                bail!("TeamFate::Hold active: refusing to overwrite held L2 team lexicon before login");
            }
        }
        let compiled = Arc::new(CompiledTierBank::compile(
            tier,
            specs,
            self.embedder.as_ref(),
        )?);
        let digest = compiled.generation_sha256;
        let mut map = self
            .layers
            .write()
            .map_err(|_| anyhow::anyhow!("lock poisoned"))?;
        map.insert(tier, compiled);
        Ok(digest)
    }

    /// At least one content noun/proper noun/unknown token, and not only
    /// function words/request endings.
    pub fn is_eligible_domain_span(&self, words: &[AnalyzedWord]) -> bool {
        if words.is_empty() {
            return false;
        }
        words.iter().any(|w| {
            matches!(w.upos.as_str(), "NOUN" | "PROPN" | "X" | "")
                && !self.function_words.contains(&w.lemma.to_lowercase())
                && !self.function_words.contains(&w.surface.to_lowercase())
        })
    }

    /// Scores all active keys with L3 > L2 > L1 > L0 backoff and returns spans
    /// that lose to the virtual NONE_CLASS dustbin as OOV candidates.
    pub fn evaluate_spans_and_detect_oov(
        &self,
        spans: &[Vec<AnalyzedWord>],
        tau_none: f64,
    ) -> (
        Vec<Option<(String, LexiconTier, f64)>>,
        Vec<OovDustbinCandidate>,
    ) {
        let eligible_indices: Vec<usize> = spans
            .iter()
            .enumerate()
            .filter(|(_, ws)| self.is_eligible_domain_span(ws))
            .map(|(i, _)| i)
            .collect();

        if eligible_indices.is_empty() {
            return (vec![None; spans.len()], Vec::new());
        }

        let layers_snapshot: Vec<Arc<CompiledTierBank<M>>> = {
            let guard = self.layers.read().expect("overlay read lock");
            guard.values().cloned().collect()
        };

        let mut active_keys: Vec<(String, LexiconTier)> = Vec::new();
        let mut key_to_col: HashMap<String, usize> = HashMap::new();
        for bank in &layers_snapshot {
            for node in &bank.nodes {
                if !key_to_col.contains_key(&node.key) {
                    let col = active_keys.len();
                    active_keys.push((node.key.clone(), bank.tier));
                    key_to_col.insert(node.key.clone(), col);
                }
            }
        }

        let n_rows = eligible_indices.len();
        let n_dom = active_keys.len();
        if n_dom == 0 {
            let mut oov = Vec::new();
            for &span_idx in &eligible_indices {
                let ws = &spans[span_idx];
                let surface_phrase = ws
                    .iter()
                    .map(|w| w.surface.as_str())
                    .collect::<Vec<_>>()
                    .join(" ");
                let lemma_phrase = ws
                    .iter()
                    .map(|w| {
                        if w.lemma.is_empty() {
                            w.surface.as_str()
                        } else {
                            w.lemma.as_str()
                        }
                    })
                    .collect::<Vec<_>>()
                    .join(" ");
                if !matches!(
                    route_candidate_term(&lemma_phrase),
                    SlotRouteDecision::RejectIdLeak { .. }
                ) {
                    oov.push(OovDustbinCandidate {
                        span_index: span_idx,
                        surface_phrase,
                        lemma_phrase,
                        best_raw_similarity: 0.0,
                        margin_vs_none: -tau_none,
                    });
                }
            }
            return (vec![None; spans.len()], oov);
        }

        let n_cols = n_dom + 1;
        let mut s_ext = vec![vec![0.0f64; n_cols]; n_rows];
        for row in &mut s_ext {
            row[n_dom] = tau_none;
        }

        for (r, &span_idx) in eligible_indices.iter().enumerate() {
            let ws = &spans[span_idx];
            let text = ws
                .iter()
                .map(|w| w.surface.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            let span_vec = self.embedder.embed_unit(&text);

            let mut filled_cols = vec![false; n_dom];
            for bank in &layers_snapshot {
                let raw_scores = bank.score_span(ws, &span_vec);
                for (node_idx, sc) in raw_scores {
                    let key = &bank.nodes[node_idx].key;
                    if let Some(&col) = key_to_col.get(key) {
                        if !filled_cols[col] {
                            s_ext[r][col] = sc as f64;
                            filled_cols[col] = true;
                        }
                    }
                }
            }
        }

        let row_means: Vec<f64> = s_ext
            .iter()
            .map(|row| row.iter().sum::<f64>() / (n_cols as f64))
            .collect();
        let mut col_means = vec![0.0f64; n_cols];
        for c in 0..n_cols {
            col_means[c] = s_ext.iter().map(|row| row[c]).sum::<f64>() / (n_rows as f64);
        }
        let grand_mean = row_means.iter().sum::<f64>() / (n_rows as f64);

        let mut assignments = vec![None; spans.len()];
        let mut oov_candidates = Vec::new();

        for (r, &span_idx) in eligible_indices.iter().enumerate() {
            let r_none = s_ext[r][n_dom] - row_means[r] - col_means[n_dom] + grand_mean;
            let mut best_col = 0usize;
            let mut best_res = f64::NEG_INFINITY;
            let mut best_raw = 0.0f32;
            let mut best_raw_col = 0usize;

            for c in 0..n_dom {
                let res = s_ext[r][c] - row_means[r] - col_means[c] + grand_mean;
                if res > best_res {
                    best_res = res;
                    best_col = c;
                }
                if (s_ext[r][c] as f32) > best_raw {
                    best_raw = s_ext[r][c] as f32;
                    best_raw_col = c;
                }
            }

            let margin_vs_none = best_res - r_none;
            // The constant NONE_CLASS column cancels out of every double-centred
            // margin, so a positive residual margin is not sufficient evidence
            // for a known domain.  In particular, an all-OOV multi-span query can
            // give its least-bad span a positive margin.  Apply the raw dustbin
            // floor first; a single-row matrix also degenerates to a zero
            // residual tie and must fall back to the same raw-score guard.
            let raw_floor_pass = (best_raw as f64) >= tau_none;
            let residual_wins = margin_vs_none > 0.0 || margin_vs_none.abs() <= f64::EPSILON;
            let known_fallback = (best_raw as f64) >= KNOWN_RAW_FALLBACK;
            if raw_floor_pass && residual_wins {
                let col = if margin_vs_none.abs() <= f64::EPSILON {
                    best_raw_col
                } else {
                    best_col
                };
                let (ref dom_key, dom_tier) = active_keys[col];
                assignments[span_idx] = Some((dom_key.clone(), dom_tier, margin_vs_none));
            } else if known_fallback {
                // Two spans of the same known term can have a negative
                // small-sample residual margin even though their raw scores
                // are both high.  Keep them out of the OOV queue.
                let (ref dom_key, dom_tier) = active_keys[best_raw_col];
                assignments[span_idx] = Some((dom_key.clone(), dom_tier, margin_vs_none));
            } else {
                let ws = &spans[span_idx];
                let surface_phrase = ws
                    .iter()
                    .map(|w| w.surface.as_str())
                    .collect::<Vec<_>>()
                    .join(" ");
                let lemma_phrase = ws
                    .iter()
                    .map(|w| {
                        if w.lemma.is_empty() {
                            w.surface.as_str()
                        } else {
                            w.lemma.as_str()
                        }
                    })
                    .collect::<Vec<_>>()
                    .join(" ");

                if !raw_floor_pass
                    && !matches!(
                        route_candidate_term(&lemma_phrase),
                        SlotRouteDecision::RejectIdLeak { .. }
                    )
                {
                    oov_candidates.push(OovDustbinCandidate {
                        span_index: span_idx,
                        surface_phrase,
                        lemma_phrase,
                        best_raw_similarity: best_raw,
                        margin_vs_none,
                    });
                }
            }
        }

        (assignments, oov_candidates)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DummyEmbedder;
    impl OverlayEmbedder for DummyEmbedder {
        fn embed_unit(&self, text: &str) -> Vec<f32> {
            let mut v = vec![0.0f32; 8];
            for (i, b) in text.bytes().enumerate() {
                v[i % 8] += (b as f32) / 255.0;
            }
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
            v.into_iter().map(|x| x / norm).collect()
        }
    }

    struct AxisEmbedder;
    impl OverlayEmbedder for AxisEmbedder {
        fn embed_unit(&self, text: &str) -> Vec<f32> {
            match text {
                "a" | "x" => vec![1.0, 0.0],
                "b" | "y" => vec![0.0, 1.0],
                _ => vec![0.0, 0.0],
            }
        }
    }

    fn word(surface: &str, lemma: &str, upos: &str) -> AnalyzedWord {
        AnalyzedWord {
            surface: surface.into(),
            lemma: lemma.into(),
            upos: upos.into(),
            ..Default::default()
        }
    }

    #[test]
    fn slot_router_blocks_ids_and_protects_short_latin_boundaries() {
        assert!(matches!(
            route_candidate_term("CT-26-031"),
            SlotRouteDecision::RejectIdLeak { .. }
        ));
        assert!(matches!(
            route_candidate_term("BL-2026-08814"),
            SlotRouteDecision::RejectIdLeak { .. }
        ));
        assert_eq!(
            route_candidate_term("CBAM"),
            SlotRouteDecision::SurfaceAndBias {
                canonical: "cbam".into()
            }
        );
        assert_eq!(
            route_candidate_term("order"),
            SlotRouteDecision::SurfaceAndBias {
                canonical: "order".into()
            }
        );
        assert_eq!(
            route_candidate_term("기성청구서"),
            SlotRouteDecision::ExactAndBias {
                canonical: "기성청구서".into()
            }
        );
        assert_eq!(
            route_candidate_term("progress claim"),
            SlotRouteDecision::PhraseBiasOnly {
                canonical: "progress claim".into()
            }
        );
    }

    #[test]
    fn surface_slot_prevents_orderly_false_positive_while_allowing_josa_peel() {
        let emb = DummyEmbedder;
        let specs = vec![
            LexiconNodeSpec {
                key: "order".into(),
                tier: LexiconTier::L0StaticBase,
                payload: (),
                semantic: None,
                bias: vec![],
                prejudice: vec![],
                exact: vec![],
                surface: vec!["order".into()],
            },
            LexiconNodeSpec {
                key: "cbam_report".into(),
                tier: LexiconTier::L1OrgStandard,
                payload: (),
                semantic: None,
                bias: vec![],
                prejudice: vec![],
                exact: vec!["탄소국경조정".into()],
                surface: vec!["cbam".into()],
            },
        ];
        let bank = CompiledTierBank::compile(LexiconTier::L1OrgStandard, &specs, &emb).unwrap();
        let zero_vec = vec![0.0f32; 8];

        let orderly = vec![word("orderly", "orderly", "ADJ")];
        let sc_orderly = bank.score_span(&orderly, &zero_vec);
        assert_eq!(sc_orderly[0].1, 0.0);

        let cbam_josa = vec![word("CBAM의", "CBAM", "NOUN")];
        let sc_cbam = bank.score_span(&cbam_josa, &zero_vec);
        assert!((sc_cbam[1].1 - 0.95).abs() < 1e-5);
    }

    #[test]
    fn overlay_backoff_and_team_hold_protect_l2() {
        let emb = Arc::new(DummyEmbedder);
        let bank = BiasedTieredOverlayBank::new(emb, ["찾아줘".to_string()]);
        let l0 = LexiconNodeSpec {
            key: "claim".into(),
            tier: LexiconTier::L0StaticBase,
            payload: "base",
            semantic: None,
            bias: vec![],
            prejudice: vec![],
            exact: vec!["클레임".into()],
            surface: vec![],
        };
        let l3 = LexiconNodeSpec {
            key: "claim".into(),
            tier: LexiconTier::L3UserLocal,
            payload: "user",
            semantic: None,
            bias: vec![],
            prejudice: vec![],
            exact: vec!["클레임".into()],
            surface: vec![],
        };
        bank.hot_swap_tier(LexiconTier::L0StaticBase, &[l0])
            .unwrap();
        bank.hot_swap_tier(LexiconTier::L3UserLocal, &[l3]).unwrap();
        let spans = vec![vec![word("클레임", "클레임", "NOUN")]];
        let (assigned, oov) = bank.evaluate_spans_and_detect_oov(&spans, 0.35);
        assert!(oov.is_empty());
        let (key, tier, _) = assigned[0].clone().unwrap();
        assert_eq!(key, "claim");
        assert_eq!(tier, LexiconTier::L3UserLocal);

        bank.set_team_fate(OverlayTeamFate::Hold);
        let l2 = LexiconNodeSpec {
            key: "team".into(),
            tier: LexiconTier::L2TeamRole(0),
            payload: "team",
            semantic: None,
            bias: vec![],
            prejudice: vec![],
            exact: vec!["팀".into()],
            surface: vec![],
        };
        assert!(bank
            .hot_swap_tier(LexiconTier::L2TeamRole(0), &[l2])
            .is_err());
    }

    #[test]
    fn empty_domain_bank_still_emits_oov_candidates() {
        let emb = Arc::new(DummyEmbedder);
        let bank = BiasedTieredOverlayBank::<(), _>::new(emb, std::iter::empty());
        let spans = vec![vec![word("탄소국경조정", "탄소국경조정", "NOUN")]];
        let (_, oov) = bank.evaluate_spans_and_detect_oov(&spans, 0.35);
        assert_eq!(oov.len(), 1);
        assert_eq!(oov[0].lemma_phrase, "탄소국경조정");
    }

    #[test]
    fn raw_dustbin_floor_blocks_positive_margin_all_oov_multi_span_assignment() {
        let emb = Arc::new(AxisEmbedder);
        let bank = BiasedTieredOverlayBank::new(emb, std::iter::empty());
        let specs = vec![
            LexiconNodeSpec {
                key: "domain_a".into(),
                tier: LexiconTier::L0StaticBase,
                payload: (),
                semantic: None,
                bias: vec![("a".into(), 0.22)],
                prejudice: vec![],
                exact: vec![],
                surface: vec![],
            },
            LexiconNodeSpec {
                key: "domain_b".into(),
                tier: LexiconTier::L0StaticBase,
                payload: (),
                semantic: None,
                bias: vec![("b".into(), 0.15)],
                prejudice: vec![],
                exact: vec![],
                surface: vec![],
            },
        ];
        bank.hot_swap_tier(LexiconTier::L0StaticBase, &specs)
            .unwrap();

        // The first span has a positive double-centred margin over NONE_CLASS
        // even though its best raw similarity is only 0.22 < tau_none = 0.35.
        let spans = vec![vec![word("x", "x", "NOUN")], vec![word("y", "y", "NOUN")]];
        let (assigned, oov) = bank.evaluate_spans_and_detect_oov(&spans, 0.35);
        assert!(assigned.iter().all(Option::is_none));
        assert_eq!(oov.len(), 2);
        assert!(oov.iter().any(|c| c.margin_vs_none > 0.0));
        assert!(oov.iter().all(|c| (c.best_raw_similarity as f64) < 0.35));
    }

    #[test]
    fn high_raw_duplicate_known_spans_do_not_contaminate_oov_queue() {
        struct KnownEmbedder;
        impl OverlayEmbedder for KnownEmbedder {
            fn embed_unit(&self, text: &str) -> Vec<f32> {
                match text {
                    "a" | "known_hi" => vec![1.0, 0.0],
                    "known_lo" => vec![0.87, (1.0f32 - 0.87f32 * 0.87f32).sqrt()],
                    _ => vec![0.0, 0.0],
                }
            }
        }

        let emb = Arc::new(KnownEmbedder);
        let bank = BiasedTieredOverlayBank::new(emb, std::iter::empty());
        let specs = vec![LexiconNodeSpec {
            key: "known".into(),
            tier: LexiconTier::L0StaticBase,
            payload: (),
            semantic: None,
            bias: vec![("a".into(), 1.0)],
            prejudice: vec![],
            exact: vec![],
            surface: vec![],
        }];
        bank.hot_swap_tier(LexiconTier::L0StaticBase, &specs)
            .unwrap();

        let spans = vec![
            vec![word("known_hi", "known_hi", "NOUN")],
            vec![word("known_lo", "known_lo", "NOUN")],
        ];
        let (assigned, oov) = bank.evaluate_spans_and_detect_oov(&spans, 0.35);
        assert!(oov.is_empty());
        assert!(assigned
            .iter()
            .all(|a| a.as_ref().is_some_and(|(k, _, _)| k == "known")));
        assert!(assigned[1]
            .as_ref()
            .is_some_and(|(_, _, margin)| *margin < 0.0));
    }
}
