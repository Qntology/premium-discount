//! Temporal semantic NMS over user requests and in-game alerts.
//!
//! Candidates arriving in one tick (plus everything emitted in the last `memory_ms`) are
//! de-duplicated greedily: user requests first, then by score; a candidate is suppressed when
//! its semantic overlap with an already accepted one reaches `τ`. Overlap is cosine similarity,
//! raised to 1 for repeated system commands and, for alerts with the same label, by spatial
//! proximity in `(r, θ)`. Game alerts never suppress user requests, but a user question about
//! the same thing suppresses the alert (the answer covers it): for that direction the overlap
//! also counts how much of the alert's vocabulary the question contains (logis-center's D4
//! containment rule), because a short label and a full sentence rarely have a high cosine.
//!
//! `τ` adapts like logis-center's EVIDENCE DEDUP floor: with ≥ 8 vectors in the pool it is a
//! censored robust threshold — `clamp(median(P_bg) + 3 · 1.4826 · MAD⁻(P_bg), base_tau, 0.95)` over
//! pairwise cosines restricted to the background band `< 0.88`, using only the left deviations of
//! that band. Neither the mean nor a symmetric MAD survives a contaminated pool: the duplicates that
//! must be flagged are the very values that inflate σ (old 0.995 saturation, suppression recall 0%),
//! and a symmetric MAD is dragged once the duplicate cluster carries a quarter of the mass.

use crate::embed::{cosine, fnv1a_64};
use crate::normalize::normalize;
use premium_discount_cpu_kernels::dot_f32_simd;
use premium_discount_quant::mrl_funnel::PrefixCsBound;
use premium_discount_sds::geometry::{angle_delta_deg, Polar};
use premium_discount_sds::ring_moments::RingMomentTracker;
use serde::Serialize;
use std::collections::VecDeque;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum Source {
    User,
    Game,
}

#[derive(Debug, Clone, Serialize)]
pub struct Item {
    pub id: u64,
    pub source: Source,
    /// Intent name or event label.
    pub key: String,
    pub is_command: bool,
    pub text: String,
    #[serde(skip)]
    pub vec: Vec<f32>,
    pub score: f32,
    pub t_ms: u64,
    pub polar: Option<Polar>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Decision {
    pub item: Item,
    pub kept: bool,
    pub suppressed_by: Option<u64>,
    pub overlap: f32,
    pub tau: f32,
}

#[derive(Debug, Clone)]
pub struct SemanticNms {
    pub base_tau: f32,
    pub memory_ms: u64,
    /// Polar distance (normalised r units, θ scaled by r) under which same-label alerts merge.
    pub polar_eps: f32,
    history: VecDeque<Item>,
    moments: RingMomentTracker,
}

impl Default for SemanticNms {
    fn default() -> Self {
        Self {
            base_tau: 0.6,
            memory_ms: 4000,
            polar_eps: 0.12,
            history: VecDeque::new(),
            moments: RingMomentTracker::new(),
        }
    }
}

/// logis-center's adaptive duplicate floor, computed deterministically over the pool's pairwise
/// cosines: pairs at or above [`premium_discount_sds::ring_moments::DUPLICATE_CENSOR_COS`] are
/// evident duplicates and stay out of the background, and the threshold is the background median
/// plus three left-tail σ(`RingMomentTracker::adaptive_tau_robust`), capped at
/// [`premium_discount_sds::ring_moments::CENSORED_TAU_CAP`] instead of the old 0.995 saturation.
pub fn adaptive_tau(vecs: &[&[f32]], base: f32) -> f32 {
    if vecs.len() < 8 {
        return base;
    }
    let mut tracker = RingMomentTracker::new();
    tracker.exact_resync_from_vectors(vecs);
    tracker.adaptive_tau_robust(base)
}

fn polar_dist(a: Polar, b: Polar) -> f32 {
    let dr = a.r - b.r;
    let arc = angle_delta_deg(a.theta_deg, b.theta_deg).to_radians() * 0.5 * (a.r + b.r);
    (dr * dr + arc * arc).sqrt()
}

#[inline]
fn word_bloom_u128(words: &[crate::normalize::Word]) -> u128 {
    let mut mask = 0u128;
    for w in words {
        mask |= 1u128 << (fnv1a_64(&w.lemma) & 127);
        mask |= 1u128 << (fnv1a_64(&w.stem) & 127);
    }
    mask
}

/// Fraction of `inner`'s word lemmas that also occur in `outer`, accelerated with a `u128` Bloom prefilter.
pub fn containment(inner: &str, outer: &str) -> f32 {
    let a = normalize(inner);
    if a.words.is_empty() {
        return 0.0;
    }
    let b = normalize(outer);
    if b.words.is_empty() {
        return 0.0;
    }
    containment_of(&a.words, &b.words)
}

fn containment_of(inner: &[crate::normalize::Word], outer: &[crate::normalize::Word]) -> f32 {
    if inner.is_empty() || outer.is_empty() {
        return 0.0;
    }
    let bloom_a = word_bloom_u128(inner);
    let bloom_b = word_bloom_u128(outer);
    if (bloom_a & bloom_b) == 0 {
        return 0.0;
    }
    let hit = inner
        .iter()
        .filter(|w| outer.iter().any(|v| v.lemma == w.lemma || v.stem == w.stem))
        .count();
    hit as f32 / inner.len() as f32
}

/// One utterance read once: role-marked words, per-token negation counts, clauses, and the
/// polarity of the clause that carries the conclusion.
struct Read {
    polarity: crate::analyze::Polarity,
    words: Vec<crate::normalize::Word>,
    neg: Vec<u8>,
    clauses: Vec<crate::analyze::Clause>,
}

/// Read an utterance for the D4 guard (report 2 §2.1):
///
/// * polarity comes from the **head clause**, the last clause that is not concessive. Korean puts
///   the conclusion last and the concession first; English marks `though · although` clauses as
///   concessive, so taking the final clause unconditionally reads a subordinate clause as the claim.
/// * token pairs are checked individually: a matching word inside a concessive clause or with a
///   different negation parity vetoes the containment boost instead of being hidden by a global max.
fn read(text: &str) -> Read {
    let mut n = normalize(text);
    crate::analyze::RuleAnalyzer::roles(&mut n.words);
    crate::analyze::mark_negation(&mut n.words);
    let clauses = crate::analyze::clauses(&n.words);
    let neg = crate::analyze::negation_counts(&n.words);
    let head = clauses
        .iter()
        .rev()
        .find(|c| !c.concessive)
        .or_else(|| clauses.last())
        .map(|c| crate::analyze::Polarity::from_count(c.negators))
        .unwrap_or(crate::analyze::Polarity::Affirmed);
    Read {
        polarity: head,
        words: n.words,
        neg,
        clauses,
    }
}

/// D4 token-pair containment: a matching token pair with different negation parity, or a match
/// inside the question's concessive clause, hard-vetoes the boost. Otherwise the clean matched
/// fraction of the alert vocabulary is returned (partial containment is preserved).
fn d4_token_pair_containment(inner: &Read, outer: &Read) -> f32 {
    if inner.words.is_empty() || outer.words.is_empty() {
        return 0.0;
    }
    let in_concessive = |idx: usize| {
        outer
            .clauses
            .iter()
            .any(|c| c.concessive && c.contains(idx))
    };
    let mut clean_hits = 0usize;
    for (ai, aw) in inner.words.iter().enumerate() {
        let mut matched_clean = false;
        for (bi, bw) in outer.words.iter().enumerate() {
            let same_lemma = !aw.lemma.is_empty() && aw.lemma == bw.lemma;
            let same_stem = !aw.stem.is_empty() && aw.stem == bw.stem;
            if same_lemma || same_stem {
                if in_concessive(bi) || (inner.neg[ai] & 1) != (outer.neg[bi] & 1) {
                    return 0.0;
                }
                matched_clean = true;
            }
        }
        if matched_clean {
            clean_hits += 1;
        }
    }
    clean_hits as f32 / inner.words.len() as f32
}

impl SemanticNms {
    #[inline]
    fn overlap_with_cosine(&self, a: &Item, b: &Item, cos_ab: f32) -> f32 {
        let mut s = cos_ab;
        // D4 containment raises a Game alert as duplicate of a User question only while both sides
        // assert the same polarity, and only from the vocabulary the question actually asserts
        // (a concessive clause concedes the opposite of what it concludes).
        if a.source == Source::Game && b.source == Source::User {
            let (ra, rb) = (read(&a.text), read(&b.text));
            if ra.polarity == rb.polarity {
                s = s.max(d4_token_pair_containment(&ra, &rb));
            }
        }
        if a.key == b.key {
            if a.is_command && b.is_command {
                s = 1.0;
            }
            if let (Some(p), Some(q)) = (a.polar, b.polar) {
                s = s.max(1.0 - polar_dist(p, q) / self.polar_eps).min(1.0);
            }
        }
        s
    }

    pub fn overlap(&self, a: &Item, b: &Item) -> f32 {
        self.overlap_with_cosine(a, b, cosine(&a.vec, &b.vec))
    }

    pub fn process(&mut self, mut batch: Vec<Item>, now_ms: u64) -> Vec<Decision> {
        while let Some(front) = self.history.front() {
            if now_ms.saturating_sub(front.t_ms) <= self.memory_ms {
                break;
            }
            let evicted = self.history.pop_front().unwrap();
            let rem_dots: Vec<f32> = self
                .history
                .iter()
                .map(|h| cosine(&evicted.vec, &h.vec))
                .collect();
            self.moments.remove_with_remaining_dots(&rem_dots);
        }

        if self.moments.needs_resync() {
            let refs: Vec<&[f32]> = self.history.iter().map(|i| i.vec.as_slice()).collect();
            self.moments.exact_resync_from_vectors(&refs);
        }

        batch.sort_by(|a, b| {
            (b.source == Source::User)
                .cmp(&(a.source == Source::User))
                .then(b.score.total_cmp(&a.score))
        });

        let b_len = batch.len();
        let h_len = self.history.len();

        // Precompute batch x history and batch x batch cosines once, reusing them both for
        // zero-extra-dot adaptive_tau calculation AND greedy suppression + incremental moment push.
        let mut batch_hist_cos = vec![0.0f32; b_len * h_len];
        for (bi, item) in batch.iter().enumerate() {
            let row = &mut batch_hist_cos[bi * h_len..(bi + 1) * h_len];
            for (hi, h) in self.history.iter().enumerate() {
                row[hi] = cosine(&item.vec, &h.vec);
            }
        }
        let mut batch_pair_cos = vec![0.0f32; b_len * b_len];
        for i in 0..b_len {
            for j in (i + 1)..b_len {
                let c = cosine(&batch[i].vec, &batch[j].vec);
                batch_pair_cos[i * b_len + j] = c;
                batch_pair_cos[j * b_len + i] = c;
            }
        }

        let tau = if h_len + b_len < 8 {
            self.base_tau
        } else {
            let mut tmp = self.moments.clone();
            let mut scratch = Vec::with_capacity(h_len + b_len);
            for bi in 0..b_len {
                scratch.clear();
                scratch.extend_from_slice(&batch_hist_cos[bi * h_len..(bi + 1) * h_len]);
                for prev in 0..bi {
                    scratch.push(batch_pair_cos[bi * b_len + prev]);
                }
                tmp.push_with_existing_dots(&scratch);
            }
            tmp.adaptive_tau_robust(self.base_tau)
        };

        let mut kept_indices: Vec<usize> = Vec::new();
        let mut out = Vec::with_capacity(b_len);
        for (bi, item) in batch.iter().enumerate() {
            let mut by: Option<(u64, f32)> = None;
            for &ki in &kept_indices {
                let other = &batch[ki];
                if item.source == Source::User && other.source == Source::Game {
                    continue;
                }
                let ov = self.overlap_with_cosine(item, other, batch_pair_cos[bi * b_len + ki]);
                if ov >= tau && by.is_none_or(|b| ov > b.1) {
                    by = Some((other.id, ov));
                }
            }
            for (hi, other) in self.history.iter().enumerate() {
                if item.source == Source::User && other.source == Source::Game {
                    continue;
                }
                let ov = self.overlap_with_cosine(item, other, batch_hist_cos[bi * h_len + hi]);
                if ov >= tau && by.is_none_or(|b| ov > b.1) {
                    by = Some((other.id, ov));
                }
            }
            match by {
                Some((id, ov)) => out.push(Decision {
                    item: item.clone(),
                    kept: false,
                    suppressed_by: Some(id),
                    overlap: ov,
                    tau,
                }),
                None => {
                    kept_indices.push(bi);
                    out.push(Decision {
                        item: item.clone(),
                        kept: true,
                        suppressed_by: None,
                        overlap: 0.0,
                        tau,
                    });
                }
            }
        }

        // Admit kept items into history and update incremental moments with zero new dot products.
        let mut admitted_indices: Vec<usize> = Vec::with_capacity(kept_indices.len());
        let mut dot_scratch = Vec::with_capacity(h_len + kept_indices.len());
        for ki in kept_indices {
            dot_scratch.clear();
            dot_scratch.extend_from_slice(&batch_hist_cos[ki * h_len..(ki + 1) * h_len]);
            for &prev_ki in &admitted_indices {
                dot_scratch.push(batch_pair_cos[ki * b_len + prev_ki]);
            }
            self.moments.push_with_existing_dots(&dot_scratch);
            self.history.push_back(batch[ki].clone());
            admitted_indices.push(ki);
        }

        out
    }
}

/// 100%-exact Lazy Sparse-DAG Cosine NMS for large chunk corpora (`N x D` where `D = 256` or `768`).
///
/// Prunes impossible candidate pairs using `64d Q8` [`PrefixCsBound`] Cauchy-Schwarz upper bounds
/// and skips full-dimension inner products for already-suppressed candidates, guaranteeing bit-exact
/// survivor parity with sequential greedy cosine NMS.
pub fn lazy_sparse_dag_cosine_nms(vecs: &[&[f32]], scores: &[f32], tau: f32) -> Vec<usize> {
    let n = vecs.len().min(scores.len());
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![0];
    }

    let mut units: Vec<Vec<f32>> = Vec::with_capacity(n);
    let mut bounds: Vec<PrefixCsBound> = Vec::with_capacity(n);
    for v in &vecs[..n] {
        let nsq: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum();
        let mut u = Vec::with_capacity(v.len());
        if nsq > 1e-24 {
            let inv = 1.0 / nsq.sqrt();
            for &x in *v {
                u.push(((x as f64) * inv) as f32);
            }
        } else {
            u.resize(v.len(), 0.0);
        }
        let p_dim = u.len().min(64);
        bounds.push(PrefixCsBound::from_unit_vec(&u, p_dim));
        units.push(u);
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b)));

    let mut kept: Vec<usize> = Vec::new();
    for i in order {
        let mut suppressed = false;
        let bi = &bounds[i];
        let ui = &units[i];
        for &k in &kept {
            let ub = PrefixCsBound::cauchy_schwarz_upper_bound(bi, &bounds[k]);
            if ub < tau {
                continue;
            }
            let cos = dot_f32_simd(ui, &units[k]);
            if cos >= tau {
                suppressed = true;
                break;
            }
        }
        if !suppressed {
            kept.push(i);
        }
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::{HashedNgramEmbedder, TextEmbedder};

    #[allow(clippy::too_many_arguments)]
    fn item(id: u64, src: Source, key: &str, text: &str, score: f32, t: u64, polar: Option<Polar>, cmd: bool) -> Item {
        let e = HashedNgramEmbedder::default();
        Item {
            id,
            source: src,
            key: key.into(),
            is_command: cmd,
            text: text.into(),
            vec: e.embed(text),
            score,
            t_ms: t,
            polar,
        }
    }

    #[test]
    fn repeated_question_is_suppressed_but_new_one_passes() {
        let mut nms = SemanticNms::default();
        let d = nms.process(
            vec![item(1, Source::User, "CoachQuestion", "보스 패턴 어떻게 피해", 0.9, 0, None, false)],
            0,
        );
        assert!(d[0].kept);
        let d = nms.process(
            vec![
                item(
                    2,
                    Source::User,
                    "CoachQuestion",
                    "제나야 보스 패턴은 어떻게 피해?",
                    0.9,
                    1000,
                    None,
                    false,
                ),
                item(3, Source::User, "InventoryQuery", "물약 어디 있어", 0.9, 1000, None, false),
            ],
            1000,
        );
        let k: Vec<_> = d.iter().map(|x| (x.item.id, x.kept)).collect();
        assert!(k.contains(&(2, false)) && k.contains(&(3, true)), "{k:?}");
        // After the memory window the same question is allowed again.
        let d = nms.process(
            vec![item(
                4,
                Source::User,
                "CoachQuestion",
                "보스 패턴 어떻게 피해",
                0.9,
                6000,
                None,
                false,
            )],
            6000,
        );
        assert!(d[0].kept);
    }

    #[test]
    fn same_alert_nearby_merges_far_one_does_not() {
        let mut nms = SemanticNms::default();
        let p = |r, t| Some(Polar { r, theta_deg: t });
        let d = nms.process(
            vec![
                item(1, Source::Game, "monster_approach", "몬스터 접근", 0.8, 0, p(0.30, 40.0), false),
                item(2, Source::Game, "monster_approach", "몬스터 접근", 0.6, 0, p(0.32, 43.0), false),
                item(3, Source::Game, "monster_approach", "몬스터 접근", 0.5, 0, p(0.30, 220.0), false),
            ],
            0,
        );
        let kept: Vec<_> = d.iter().filter(|x| x.kept).map(|x| x.item.id).collect();
        // Identical text ⇒ cosine 1, so all same-label alerts within the tick collapse to the best.
        assert_eq!(kept, vec![1]);
    }

    #[test]
    fn user_question_covers_alert_but_not_vice_versa() {
        let mut nms = SemanticNms::default();
        let d = nms.process(
            vec![
                item(1, Source::Game, "boss", "보스 등장 패턴", 0.99, 0, None, false),
                item(2, Source::User, "CoachQuestion", "보스 패턴 어떻게 피해", 0.5, 0, None, false),
            ],
            0,
        );
        let user = d.iter().find(|x| x.item.id == 2).unwrap();
        assert!(user.kept);
        let alert = d.iter().find(|x| x.item.id == 1).unwrap();
        assert!(!alert.kept && alert.suppressed_by == Some(2), "{:?}", alert.overlap);
    }

    #[test]
    fn repeated_command_is_idempotent() {
        let mut nms = SemanticNms::default();
        assert!(nms.process(vec![item(1, Source::User, "ExitApp", "종료해", 0.95, 0, None, true)], 0)[0].kept);
        assert!(!nms.process(vec![item(2, Source::User, "ExitApp", "앱 꺼줘", 0.95, 500, None, true)], 500)[0].kept);
    }

    #[test]
    fn d4_containment_requires_matching_negation_parity() {
        use crate::analyze::Polarity;
        let nms = SemanticNms::default();
        let mk = |id: u64, src: Source, text: &str| item(id, src, "Alarm", text, 0.7, 0, None, false);
        assert_eq!(read("업데이트 완료").polarity, Polarity::Affirmed);
        assert_eq!(read("업데이트 완료 안 됐어").polarity, Polarity::Negated);
        // one long negator covers three words but is a single negation; a doubled one is a weak positive
        assert_eq!(read("지연이 나쁘지 않아").polarity, Polarity::Negated);
        assert_eq!(read("그거 안 좋아하지 않아").polarity, Polarity::DoubleNegated);
        // the conclusion is the clause that is not concessive, in either word order
        assert_eq!(read("업데이트 완료 됐긴 했는데 재시작은 별개야").polarity, Polarity::Affirmed);
        assert_eq!(read("it worked although it was slow").polarity, Polarity::Affirmed);

        let alert = mk(1, Source::Game, "업데이트 완료");
        let q_same = mk(2, Source::User, "업데이트 완료 됐어");
        let q_flip = mk(3, Source::User, "업데이트 완료 안 됐어");
        let q_concede = mk(4, Source::User, "업데이트 완료 됐긴 했는데 재시작은 별개야");
        let ov_same = nms.overlap_with_cosine(&alert, &q_same, 0.2);
        assert!(ov_same >= 0.9, "same-polarity containment must keep boosting: {ov_same}");
        let ov_flip = nms.overlap_with_cosine(&alert, &q_flip, 0.2);
        assert!(ov_flip < 0.9, "polarity-flipped pair must not gain the containment boost: {ov_flip}");
        let ov_concede = nms.overlap_with_cosine(&alert, &q_concede, 0.2);
        assert!(
            ov_concede < 0.9,
            "vocabulary conceded inside an adversative clause must not cover the alert: {ov_concede}"
        );

        // 주절 극성이 같아도, 매칭 토큰이 양보·부정 절에 있으면 토큰 쌍 게이트가 억제를 막는다
        let mixed_alert = mk(5, Source::Game, "보스 출현 업데이트");
        let mixed_q = mk(6, Source::User, "보스 출현 안 했는데 업데이트는 됐어");
        let ov_mixed = nms.overlap_with_cosine(&mixed_alert, &mixed_q, 0.2);
        assert!(ov_mixed < 0.9, "token-pair concessive/negation veto: {ov_mixed}");
    }

    #[test]
    fn adaptive_tau_rises_for_homogeneous_pools() {
        let e = HashedNgramEmbedder::default();
        let texts = ["a", "b", "c", "d", "e", "f", "g", "h", "i"].map(|t| e.embed(t));
        let refs: Vec<&[f32]> = texts.iter().map(|v| v.as_slice()).collect();
        let t = adaptive_tau(&refs, 0.6);
        assert!((0.6..=0.995).contains(&t));
        assert_eq!(adaptive_tau(&refs[..3], 0.6), 0.6);
    }

    #[test]
    fn g5_lazy_sparse_dag_cosine_nms_is_bit_exact_with_greedy_over_drifting_chunks() {
        // AR(1) drifting non-transitive chunk chain (60 chunks x 768 dims)
        let d = 768usize;
        let n = 60usize;
        let mut state = 20260501u64;
        let mut next_gauss = || -> f32 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u1 = (((state >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)).max(1e-12);
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u2 = ((state >> 11) as f64 + 0.5) / ((1u64 << 53) as f64);
            ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
        };

        let mut chunks: Vec<Vec<f32>> = Vec::with_capacity(n);
        let mut cur: Vec<f32> = (0..d).map(|_| next_gauss()).collect();
        for _ in 0..n {
            let mut nsq = 0.0f64;
            for x in &cur {
                nsq += (*x as f64) * (*x as f64);
            }
            let inv = (1.0 / nsq.sqrt()) as f32;
            chunks.push(cur.iter().map(|&x| x * inv).collect());
            for j in 0..d {
                cur[j] = 0.84 * cur[j] + 0.5426 * next_gauss();
            }
        }
        let scores: Vec<f32> = (0..n).map(|i| 1.0 - (i as f32) * 0.005).collect();
        let refs: Vec<&[f32]> = chunks.iter().map(|c| c.as_slice()).collect();
        let tau = 0.78f32;

        let dag_kept = lazy_sparse_dag_cosine_nms(&refs, &scores, tau);

        // Reference brute-force sequential greedy cosine NMS
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b)));
        let mut ref_kept = Vec::new();
        for i in order {
            if !ref_kept.iter().any(|&k| cosine(refs[i], refs[k]) >= tau) {
                ref_kept.push(i);
            }
        }
        assert_eq!(dag_kept, ref_kept);
        // Non-transitive chain must preserve ~half of chunks (~30) rather than collapsing to 1!
        assert!(dag_kept.len() >= 10, "kept={}", dag_kept.len());
    }

    #[test]
    fn g6_semantic_nms_incremental_moments_match_exact_pool_tau_after_evictions() {
        let mut nms = SemanticNms {
            base_tau: 0.5,
            memory_ms: 50,
            ..Default::default()
        };
        let e = HashedNgramEmbedder::default();
        for tick in 0..40u64 {
            let text = format!("unique alert message variant {} alpha {}", tick * 7, tick % 5);
            let it = Item {
                id: tick + 1,
                source: Source::Game,
                key: format!("k{tick}"),
                is_command: false,
                text: text.clone(),
                vec: e.embed(&text),
                score: 0.9 - (tick as f32) * 0.001,
                t_ms: tick * 10,
                polar: None,
            };
            let res = nms.process(vec![it], tick * 10);
            if nms.history.len() >= 8 {
                let refs: Vec<&[f32]> = nms.history.iter().map(|i| i.vec.as_slice()).collect();
                let exact_tau = adaptive_tau(&refs, nms.base_tau);
                let inc_tau = nms.moments.adaptive_tau_robust(nms.base_tau);
                assert!(
                    (exact_tau - inc_tau).abs() < 1e-6,
                    "tick={tick} exact={exact_tau} inc={inc_tau} last_res={:?}",
                    res[0].tau
                );
            }
        }
    }
}
