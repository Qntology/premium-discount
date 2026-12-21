//! Synthetic N:N corpus audit: can a test scenario verify anything on this data?
//!
//! A relational search scenario is meaningless when the query already names its answer (the target document's own
//! number in the query text), when the answers are degenerate (empty, or always one document), when the same query
//! repeats, or when one template / language carries the whole set. [`audit_synthetic_corpus`] measures those and
//! returns [`SynthVerdict::Unverifiable`] with the reasons, so a corpus is rejected (and regenerated) before anyone
//! tunes on it. Split seeds are parameters: the auditor never holds a seed value of its own.
//!
//! Model-free, `wasm32-unknown-unknown` clean, no scenario literals.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

/// One query of the corpus
#[derive(Debug, Clone, Copy)]
pub struct SynthQuery<'a> {
    pub id: &'a str,
    pub text: &'a str,
    /// Relevant document ids (the gold)
    pub relevant: &'a [&'a str],
    pub template: &'a str,
    pub lang: &'a str,
}

/// One document: the identifiers printed in it (its own number, …)
#[derive(Debug, Clone, Copy)]
pub struct SynthDoc<'a> {
    pub id: &'a str,
    pub own_ids: &'a [&'a str],
}

/// Pass lines
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SynthAuditCfg {
    /// Queries whose text contains a relevant document's own identifier (≤ this share)
    pub max_id_leak_rate: f64,
    /// Queries whose text names every relevant document by identifier (≤ this share): the answer is given away
    pub max_answer_leak_rate: f64,
    /// Queries with exactly one relevant document (≤ this share): relational templates should fan out
    pub max_single_relevant_rate: f64,
    /// Repeated query texts (≤ this share)
    pub max_duplicate_rate: f64,
    /// At least this many templates and languages
    pub min_templates: usize,
    pub min_langs: usize,
    /// Identifiers shorter than this are not looked for in the text (too many accidental hits)
    pub min_id_chars: usize,
}

impl Default for SynthAuditCfg {
    fn default() -> Self {
        SynthAuditCfg {
            max_id_leak_rate: 0.10,
            max_answer_leak_rate: 0.05,
            max_single_relevant_rate: 0.90,
            max_duplicate_rate: 0.02,
            min_templates: 3,
            min_langs: 1,
            min_id_chars: 4,
        }
    }
}

/// Whether the corpus can verify a scenario
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "verdict", content = "reasons")]
pub enum SynthVerdict {
    Usable,
    Unverifiable(Vec<String>),
}

/// Measurements of one corpus
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SynthAuditReport {
    pub queries: usize,
    pub docs: usize,
    /// Share of queries whose text contains an own identifier of one of their relevant documents
    pub id_leak_rate: f64,
    /// Share of queries whose text names every relevant document
    pub answer_leak_rate: f64,
    /// Queries without a relevant document (always a defect)
    pub empty_relevant: usize,
    /// Relevant ids that are not documents of the corpus (always a defect)
    pub dangling_relevant: usize,
    pub single_relevant_rate: f64,
    pub mean_relevant: f64,
    pub duplicate_query_rate: f64,
    pub templates: usize,
    pub langs: usize,
    /// Leak rate per template (the template that gives answers away shows here)
    pub per_template_leak: BTreeMap<String, f64>,
    /// The holdout seed (when one is planned) differs from the development seed
    pub seed_isolated: bool,
    pub verdict: SynthVerdict,
}

fn normalized(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase()
}

/// Audits a corpus. `dev_seed` is the development split's seed, `sealed_seed` the sealed split's seed if one is planned
/// (only compared, never used to generate anything).
pub fn audit_synthetic_corpus(
    queries: &[SynthQuery<'_>],
    docs: &[SynthDoc<'_>],
    dev_seed: u64,
    sealed_seed: Option<u64>,
    cfg: &SynthAuditCfg,
) -> SynthAuditReport {
    let doc_ids: BTreeMap<&str, &SynthDoc<'_>> = docs.iter().map(|d| (d.id, d)).collect();
    let n = queries.len();
    let share = |k: usize| if n == 0 { 0.0 } else { k as f64 / n as f64 };
    let (mut leaks, mut answers, mut empty, mut dangling, mut single, mut total_relevant) = (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    let mut per_template: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    let (mut templates, mut langs) = (BTreeSet::new(), BTreeSet::new());
    for q in queries {
        templates.insert(q.template);
        langs.insert(q.lang);
        *seen.entry(normalized(q.text)).or_insert(0) += 1;
        let text = q.text.to_lowercase();
        let named = |rid: &str| {
            doc_ids.get(rid).is_some_and(|d| {
                d.own_ids.iter().any(|own| own.chars().count() >= cfg.min_id_chars && text.contains(&own.to_lowercase()))
            })
        };
        if q.relevant.is_empty() {
            empty += 1;
        }
        dangling += q.relevant.iter().filter(|r| !doc_ids.contains_key(*r)).count();
        if q.relevant.len() == 1 {
            single += 1;
        }
        total_relevant += q.relevant.len();
        let leak = q.relevant.iter().any(|r| named(r));
        let answer = !q.relevant.is_empty() && q.relevant.iter().all(|r| named(r));
        leaks += usize::from(leak);
        answers += usize::from(answer);
        let t = per_template.entry(q.template.to_string()).or_insert((0, 0));
        t.0 += 1;
        t.1 += usize::from(leak);
    }
    let duplicates: usize = seen.values().map(|&c| c.saturating_sub(1)).sum();
    let seed_isolated = sealed_seed.is_none_or(|s| s != dev_seed);
    let mut report = SynthAuditReport {
        queries: n,
        docs: docs.len(),
        id_leak_rate: share(leaks),
        answer_leak_rate: share(answers),
        empty_relevant: empty,
        dangling_relevant: dangling,
        single_relevant_rate: share(single),
        mean_relevant: if n == 0 { 0.0 } else { total_relevant as f64 / n as f64 },
        duplicate_query_rate: share(duplicates),
        templates: templates.len(),
        langs: langs.len(),
        per_template_leak: per_template.into_iter().map(|(k, (q, l))| (k, l as f64 / q as f64)).collect(),
        seed_isolated,
        verdict: SynthVerdict::Usable,
    };
    let mut reasons = Vec::new();
    if n == 0 || docs.is_empty() {
        reasons.push("empty corpus".to_string());
    }
    if report.id_leak_rate > cfg.max_id_leak_rate {
        reasons.push(format!("id_leak_rate {:.3} > {:.3}", report.id_leak_rate, cfg.max_id_leak_rate));
    }
    if report.answer_leak_rate > cfg.max_answer_leak_rate {
        reasons.push(format!("answer_leak_rate {:.3} > {:.3}", report.answer_leak_rate, cfg.max_answer_leak_rate));
    }
    if empty > 0 {
        reasons.push(format!("{empty} queries without a relevant document"));
    }
    if dangling > 0 {
        reasons.push(format!("{dangling} relevant ids are not documents"));
    }
    if report.single_relevant_rate > cfg.max_single_relevant_rate {
        reasons.push(format!("single_relevant_rate {:.3} > {:.3}", report.single_relevant_rate, cfg.max_single_relevant_rate));
    }
    if report.duplicate_query_rate > cfg.max_duplicate_rate {
        reasons.push(format!("duplicate_query_rate {:.3} > {:.3}", report.duplicate_query_rate, cfg.max_duplicate_rate));
    }
    if report.templates < cfg.min_templates {
        reasons.push(format!("{} templates < {}", report.templates, cfg.min_templates));
    }
    if report.langs < cfg.min_langs {
        reasons.push(format!("{} languages < {}", report.langs, cfg.min_langs));
    }
    if !seed_isolated {
        reasons.push("the sealed split shares the development seed".to_string());
    }
    if !reasons.is_empty() {
        report.verdict = SynthVerdict::Unverifiable(reasons);
    }
    report
}

/// 팀 합성 코퍼스 감사 설정 (CN3-08).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TeamAuditCfg {
    /// 단일 역할이 전체 쿼리를 독점하는 최대 점유율.
    pub max_role_share: f64,
    /// 서로 다른 계정이 공유하는 계보 복제 최대 비율.
    pub max_lineage_dup_rate: f64,
    /// 최소 독립 역할 수.
    pub min_roles: usize,
    /// 보조(assisted)·비보조(unassisted) 주행 혼입 금지 (SDS 불변식 #8).
    pub forbid_mode_mixing: bool,
}

impl Default for TeamAuditCfg {
    fn default() -> Self {
        Self {
            max_role_share: 0.80,
            max_lineage_dup_rate: 0.02,
            min_roles: 2,
            forbid_mode_mixing: true,
        }
    }
}

/// 역할·계보·주행 모드가 태그된 팀 합성 쿼리 (CN3-08).
#[derive(Debug, Clone, Copy)]
pub struct TeamSynthQuery<'a> {
    pub id: &'a str,
    pub role_slot: u16,
    pub lineage_id: &'a str,
    pub account: &'a str,
    /// 0ms Lv2 반사 코칭·고스트 안내를 켜고 주행한 보조 기록.
    pub assisted: bool,
}

/// 팀 합성 코퍼스 감사 (CN3-08). 개인 전용 감사([`audit_synthetic_corpus`])가 못 잡는
/// 역할 독점·계보 복제·모드 혼입을 거부한다. 판정은 쿼리 순서에 불변이다(셔플 지문 일치).
pub fn audit_team_corpus(queries: &[TeamSynthQuery<'_>], cfg: &TeamAuditCfg) -> SynthVerdict {
    let n = queries.len();
    if n == 0 {
        return SynthVerdict::Unverifiable(vec!["empty team corpus".to_string()]);
    }
    let mut reasons = Vec::new();
    // 역할 분포.
    let mut role_counts: BTreeMap<u16, usize> = BTreeMap::new();
    for q in queries {
        *role_counts.entry(q.role_slot).or_insert(0) += 1;
    }
    let max_role = role_counts.values().copied().max().unwrap_or(0);
    let role_share = max_role as f64 / n as f64;
    if role_share > cfg.max_role_share {
        reasons.push(format!("role_monopoly share {role_share:.3} > {:.3}", cfg.max_role_share));
    }
    if role_counts.len() < cfg.min_roles {
        reasons.push(format!("{} roles < {}", role_counts.len(), cfg.min_roles));
    }
    // 계보 복제: 동일 lineage 를 서로 다른 계정이 공유.
    let mut lineage_accounts: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for q in queries {
        lineage_accounts.entry(q.lineage_id).or_default().insert(q.account);
    }
    let dup_queries: usize = queries
        .iter()
        .filter(|q| lineage_accounts.get(q.lineage_id).is_some_and(|a| a.len() > 1))
        .count();
    let dup_rate = dup_queries as f64 / n as f64;
    if dup_rate > cfg.max_lineage_dup_rate {
        reasons.push(format!("lineage_duplication rate {dup_rate:.3} > {:.3}", cfg.max_lineage_dup_rate));
    }
    // 모드 혼입 (SDS #8).
    if cfg.forbid_mode_mixing {
        let assisted = queries.iter().filter(|q| q.assisted).count();
        let unassisted = n - assisted;
        if assisted > 0 && unassisted > 0 {
            reasons.push(format!("mode_mixing assisted={assisted} unassisted={unassisted} (SDS #8)"));
        }
    }
    if reasons.is_empty() {
        SynthVerdict::Usable
    } else {
        SynthVerdict::Unverifiable(reasons)
    }
}

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// 외부 크레이트 없는 FIPS 180-4 SHA-256 (wasm32 클린).
pub fn sha256_hex(data: &[u8]) -> String {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity(data.len() + 72);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            let o = i * 4;
            w[i] = u32::from_be_bytes([chunk[o], chunk[o + 1], chunk[o + 2], chunk[o + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (dst, add) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *dst = dst.wrapping_add(add);
        }
    }
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for word in h {
        for byte in word.to_be_bytes() {
            out.push(HEX[(byte >> 4) as usize] as char);
            out.push(HEX[(byte & 0x0f) as usize] as char);
        }
    }
    out
}

/// 셔플 불변 SHA-256 코퍼스 지문. ID뿐 아니라 역할·계보·보조 모드까지 포함한다 (CN3-08).
pub fn team_corpus_fingerprint(queries: &[TeamSynthQuery<'_>]) -> String {
    let mut rows: Vec<String> = queries
        .iter()
        .map(|q| {
            format!(
                "{}|role={}|lineage={}|account={}|mode={}",
                q.id,
                q.role_slot,
                q.lineage_id,
                q.account,
                if q.assisted { "assisted" } else { "unassisted" }
            )
        })
        .collect();
    rows.sort_unstable();
    sha256_hex(rows.join("\n").as_bytes())
}

/// 학습 코퍼스 한 행의 원문·정답 (CN3-08 힌트 유출 감사).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TeamSynthSample {
    pub query_id: String,
    pub role_id: u8,
    pub lineage_id: String,
    pub reflex_assisted: bool,
    pub prompt_text: String,
    pub gold_answer_token: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TeamCorpusAuditReport {
    pub ok: bool,
    pub sha256_fingerprint: String,
    pub role_monopoly_rejected: bool,
    pub lineage_duplication_rejected: bool,
    pub mode_mixing_rejected: bool,
    pub hint_or_pii_leak_count: usize,
}

fn contains_hint_or_pii_leak(prompt: &str, gold_answer_token: &str) -> bool {
    let p = prompt.to_ascii_lowercase();
    let gold = gold_answer_token.trim().to_ascii_lowercase();
    if gold.len() >= 3 && p.contains(&gold) {
        return true;
    }
    if let Some(pos) = p.find("0x") {
        let tail = &p[pos + 2..];
        if tail.chars().take_while(|c| c.is_ascii_hexdigit()).count() >= 8 {
            return true;
        }
    }
    if p.contains('@') && (p.contains(".com") || p.contains(".kr") || p.contains(".org")) {
        return true;
    }
    let mut digit_run = 0usize;
    for c in p.chars() {
        if c.is_ascii_digit() {
            digit_run += 1;
            if digit_run >= 9 {
                return true;
            }
        } else {
            digit_run = 0;
        }
    }
    false
}

pub fn team_corpus_fingerprint_full(samples: &[TeamSynthSample]) -> String {
    let mut rows: Vec<String> = samples
        .iter()
        .map(|s| {
            format!(
                "{}|role={}|lineage={}|mode={}|p={}|g={}",
                s.query_id,
                s.role_id,
                s.lineage_id,
                if s.reflex_assisted { "assisted" } else { "unassisted" },
                sha256_hex(s.prompt_text.as_bytes()),
                sha256_hex(s.gold_answer_token.as_bytes())
            )
        })
        .collect();
    rows.sort_unstable();
    sha256_hex(rows.join("\n").as_bytes())
}

/// 역할 독점·계보 복제·모드 혼입·정답/PII 유출을 한 번에 감사한다 (CN3-08).
pub fn audit_team_corpus_full(
    samples: &[TeamSynthSample],
    expected_reflex_assisted: bool,
    max_single_role_share: f64,
) -> TeamCorpusAuditReport {
    let fingerprint = team_corpus_fingerprint_full(samples);
    if samples.is_empty() {
        return TeamCorpusAuditReport {
            ok: false,
            sha256_fingerprint: fingerprint,
            role_monopoly_rejected: true,
            lineage_duplication_rejected: false,
            mode_mixing_rejected: false,
            hint_or_pii_leak_count: 0,
        };
    }
    let mut role_counts: BTreeMap<u8, usize> = BTreeMap::new();
    let mut lineage_counts: BTreeMap<&str, usize> = BTreeMap::new();
    let mut mode_mixing = false;
    let mut leaks = 0usize;
    for s in samples {
        *role_counts.entry(s.role_id).or_insert(0) += 1;
        *lineage_counts.entry(s.lineage_id.as_str()).or_insert(0) += 1;
        mode_mixing |= s.reflex_assisted != expected_reflex_assisted;
        if contains_hint_or_pii_leak(&s.prompt_text, &s.gold_answer_token) {
            leaks += 1;
        }
    }
    let max_role = role_counts.values().copied().max().unwrap_or(0) as f64;
    let role_monopoly = max_role / samples.len() as f64 > max_single_role_share.clamp(0.35, 0.85);
    let lineage_dup = lineage_counts.values().any(|&n| n > 1);
    let ok = !role_monopoly && !lineage_dup && !mode_mixing && leaks == 0;
    TeamCorpusAuditReport {
        ok,
        sha256_fingerprint: fingerprint,
        role_monopoly_rejected: role_monopoly,
        lineage_duplication_rejected: lineage_dup,
        mode_mixing_rejected: mode_mixing,
        hint_or_pii_leak_count: leaks,
    }
}

// ── N:N peer-coadaptation audit and fold-atomic split guard (CNN-44) ─────────

/// A team-synthesis query with the provenance needed to catch a shared macro
/// or copycat course across different `lineage_id` strings.
#[derive(Debug, Clone, Copy)]
pub struct TeamSynthQueryV2<'a> {
    pub id: &'a str,
    pub account: &'a str,
    pub lineage_id: &'a str,
    pub role_slot: u16,
    pub assisted: bool,
    pub domain_cc: &'a str,
    pub canonical_course_hash: &'a str,
    /// L2-normalised behavioural signature over checkpoint choice / time residuals.
    pub behavioral_signature: &'a [f64],
    /// CORD counterfactual early-answer support ratio (0..=1).
    pub cord_early_answer_fraction: f64,
}

/// Configuration for [`audit_team_corpus_v2`].  Defaults are intentionally
/// conservative: a single-role corpus, an exposed lineage duplicate, a mixed
/// assisted/unassisted corpus, or a low-CORD query makes the corpus unusable.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TeamAuditCfgV2 {
    pub max_role_share: f64,
    pub min_roles: usize,
    pub max_lineage_dup_rate: f64,
    pub forbid_mode_mixing: bool,
    pub peer_coadapt_cos_threshold: f64,
    pub min_independent_behavioral_ess: f64,
    pub max_coadapted_clique_query_share: f64,
    pub cord_min_early_answer_fraction: f64,
    pub min_signature_dim: usize,
}

impl Default for TeamAuditCfgV2 {
    fn default() -> Self {
        Self {
            max_role_share: 0.65,
            min_roles: 2,
            max_lineage_dup_rate: 0.05,
            forbid_mode_mixing: true,
            peer_coadapt_cos_threshold: 0.85,
            min_independent_behavioral_ess: 2.0,
            max_coadapted_clique_query_share: 0.45,
            cord_min_early_answer_fraction: 0.30,
            min_signature_dim: 1,
        }
    }
}

/// Result of the v2 team-corpus audit.  `detected_coadapted_cliques` are
/// **quarantined** account clusters: callers must drop their queries before
/// building a shared training shard even when the rest of the corpus is
/// `Usable`.  `Unverifiable` means the corpus cannot be repaired by filtering
/// only those clusters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SynthVerdictV2 {
    Usable {
        behavioral_ess: f64,
        detected_coadapted_cliques: Vec<Vec<String>>,
        quarantined_query_count: usize,
    },
    Unverifiable {
        reasons: Vec<String>,
        behavioral_ess: Option<f64>,
        detected_coadapted_cliques: Vec<Vec<String>>,
        quarantined_query_count: usize,
    },
}

/// Symmetric Jacobi eigendecomposition followed by PSD projection.  Pure
/// Rust, deterministic, and safe for wasm32: no BLAS and no global state.
pub fn project_correlation_psd(corr: &[f64], n: usize, eig_floor: f64) -> Vec<f64> {
    assert_eq!(corr.len(), n * n, "correlation matrix must be n*n");
    if n == 0 {
        return Vec::new();
    }
    let mut a = corr.to_vec();
    // Symmetrise before rotating.  Callers may pass a matrix assembled with
    // round-off differences between the two triangles.
    for i in 0..n {
        for j in 0..i {
            let avg = 0.5 * (a[i * n + j] + a[j * n + i]);
            a[i * n + j] = avg;
            a[j * n + i] = avg;
        }
    }
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    for _sweep in 0..64 {
        let mut max_off = 0.0f64;
        let (mut p, mut q) = (0usize, 1usize);
        for i in 0..n {
            for j in (i + 1)..n {
                let val = a[i * n + j].abs();
                if val > max_off {
                    max_off = val;
                    p = i;
                    q = j;
                }
            }
        }
        if n < 2 || max_off < 1e-12 {
            break;
        }
        let app = a[p * n + p];
        let aqq = a[q * n + q];
        let apq = a[p * n + q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        a[p * n + p] = app - t * apq;
        a[q * n + q] = aqq + t * apq;
        a[p * n + q] = 0.0;
        a[q * n + p] = 0.0;
        for r in 0..n {
            if r != p && r != q {
                let arp = a[r * n + p];
                let arq = a[r * n + q];
                a[r * n + p] = c * arp - s * arq;
                a[p * n + r] = a[r * n + p];
                a[r * n + q] = s * arp + c * arq;
                a[q * n + r] = a[r * n + q];
            }
            let vrp = v[r * n + p];
            let vrq = v[r * n + q];
            v[r * n + p] = c * vrp - s * vrq;
            v[r * n + q] = s * vrp + c * vrq;
        }
    }

    let floor = eig_floor.max(0.0);
    let mut out = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut sum = 0.0f64;
            for k in 0..n {
                let lam = a[k * n + k].max(floor);
                sum += v[i * n + k] * lam * v[j * n + k];
            }
            out[i * n + j] = sum;
        }
    }
    out
}

fn unit_signature(vec: &[f64]) -> Option<Vec<f64>> {
    if vec.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let norm = vec.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm <= 1e-12 {
        return None;
    }
    Some(vec.iter().map(|x| x / norm).collect())
}

fn ising_ess(weights: &[f64], corr: &[f64], n: usize) -> f64 {
    let w_sum: f64 = weights.iter().sum();
    let mut denom = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            denom += weights[i] * corr[i * n + j] * weights[j];
        }
    }
    if denom > 1e-12 {
        (w_sum * w_sum) / denom
    } else {
        0.0
    }
}

/// Audits a team corpus for cross-account coadaptation that the legacy
/// `lineage_id` equality check cannot see.  Returns `Unverifiable` when the
/// corpus as a whole fails a quorum/mode/CORD gate, and otherwise returns the
/// clusters the caller must quarantine before shard generation.
pub fn audit_team_corpus_v2(
    queries: &[TeamSynthQueryV2<'_>],
    cfg: &TeamAuditCfgV2,
) -> SynthVerdictV2 {
    let n = queries.len();
    if n == 0 {
        return SynthVerdictV2::Unverifiable {
            reasons: vec!["empty team corpus".to_string()],
            behavioral_ess: None,
            detected_coadapted_cliques: Vec::new(),
            quarantined_query_count: 0,
        };
    }
    let mut reasons = Vec::new();

    // Role distribution.
    let mut role_counts: BTreeMap<u16, usize> = BTreeMap::new();
    for q in queries {
        *role_counts.entry(q.role_slot).or_insert(0) += 1;
    }
    let max_role = role_counts.values().copied().max().unwrap_or(0);
    let role_share = max_role as f64 / n as f64;
    if role_share > cfg.max_role_share {
        reasons.push(format!(
            "role_monopoly share {role_share:.3} > {:.3}",
            cfg.max_role_share
        ));
    }
    if role_counts.len() < cfg.min_roles {
        reasons.push(format!("{} roles < {}", role_counts.len(), cfg.min_roles));
    }

    // Explicit lineage duplication.
    let mut lineage_accounts: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for q in queries {
        lineage_accounts.entry(q.lineage_id).or_default().insert(q.account);
    }
    let dup_queries = queries
        .iter()
        .filter(|q| lineage_accounts.get(q.lineage_id).is_some_and(|a| a.len() > 1))
        .count();
    let dup_rate = dup_queries as f64 / n as f64;
    if dup_rate > cfg.max_lineage_dup_rate {
        reasons.push(format!(
            "lineage_duplication rate {dup_rate:.3} > {:.3}",
            cfg.max_lineage_dup_rate
        ));
    }

    // Assisted and unassisted traces must not be mixed in one shard.
    if cfg.forbid_mode_mixing {
        let assisted = queries.iter().filter(|q| q.assisted).count();
        let unassisted = n - assisted;
        if assisted > 0 && unassisted > 0 {
            reasons.push(format!(
                "mode_mixing assisted={assisted} unassisted={unassisted} (SDS #8)"
            ));
        }
    }

    // CORD causal-faithfulness floor.
    let cord_failures = queries
        .iter()
        .filter(|q| {
            !q.cord_early_answer_fraction.is_finite()
                || q.cord_early_answer_fraction < cfg.cord_min_early_answer_fraction
        })
        .count();
    if cord_failures > 0 {
        reasons.push(format!(
            "cord_causal_faithfulness_failed count={cord_failures} (< {:.2})",
            cfg.cord_min_early_answer_fraction
        ));
    }

    // Validate signature shape and finiteness before aggregating.  A zero or
    // malformed signature must be rejected rather than treated as independent.
    let sig_dim = queries[0].behavioral_signature.len();
    if sig_dim == 0 {
        reasons.push("behavioral_signature_empty".to_string());
    }
    if sig_dim < cfg.min_signature_dim {
        reasons.push(format!(
            "behavioral_signature_dim {sig_dim} < {}",
            cfg.min_signature_dim
        ));
    }
    let mut bad_shape = 0usize;
    let mut nonfinite = 0usize;
    let mut zero_norm = 0usize;
    for q in queries {
        if q.behavioral_signature.len() != sig_dim {
            bad_shape += 1;
        } else if q.behavioral_signature.iter().any(|v| !v.is_finite()) {
            nonfinite += 1;
        } else if unit_signature(q.behavioral_signature).is_none() {
            zero_norm += 1;
        }
    }
    if bad_shape > 0 {
        reasons.push(format!("behavioral_signature_dim_mismatch count={bad_shape}"));
    }
    if nonfinite > 0 {
        reasons.push(format!("behavioral_signature_nonfinite count={nonfinite}"));
    }
    if zero_norm > 0 {
        reasons.push(format!("behavioral_signature_zero_norm count={zero_norm}"));
    }

    if sig_dim == 0
        || bad_shape > 0
        || nonfinite > 0
        || zero_norm > 0
        || reasons.iter().any(|r| r.starts_with("behavioral_signature_dim "))
    {
        return SynthVerdictV2::Unverifiable {
            reasons,
            behavioral_ess: None,
            detected_coadapted_cliques: Vec::new(),
            quarantined_query_count: 0,
        };
    }

    // Aggregate per account in a canonical order so the audit is shuffle
    // invariant even for floating-point sums.
    let mut ordered: Vec<&TeamSynthQueryV2<'_>> = queries.iter().collect();
    ordered.sort_by(|a, b| {
        a.account
            .cmp(b.account)
            .then_with(|| a.id.cmp(b.id))
            .then_with(|| a.lineage_id.cmp(b.lineage_id))
    });
    let mut acct_counts: BTreeMap<&str, usize> = BTreeMap::new();
    let mut acct_sig_sums: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
    for q in &ordered {
        *acct_counts.entry(q.account).or_insert(0) += 1;
        let entry = acct_sig_sums
            .entry(q.account)
            .or_insert_with(|| vec![0.0; sig_dim]);
        for (dst, src) in entry.iter_mut().zip(q.behavioral_signature.iter()) {
            *dst += *src;
        }
    }
    let accounts: Vec<&str> = acct_counts.keys().copied().collect();
    let m = accounts.len();
    let norm_sigs_opt: Vec<Option<Vec<f64>>> = accounts
        .iter()
        .map(|a| unit_signature(&acct_sig_sums[a]))
        .collect();
    let cancelled = norm_sigs_opt.iter().filter(|sig| sig.is_none()).count();
    if cancelled > 0 {
        reasons.push(format!(
            "behavioral_signature_account_cancellation count={cancelled}"
        ));
        return SynthVerdictV2::Unverifiable {
            reasons,
            behavioral_ess: None,
            detected_coadapted_cliques: Vec::new(),
            quarantined_query_count: 0,
        };
    }
    let norm_sigs: Vec<Vec<f64>> = norm_sigs_opt.into_iter().map(Option::unwrap).collect();

    // Saturating account weight.  The draft's min(1, 3*c/(c+2)) is identically
    // 1 for every integer c >= 1, so it did not actually damp repeated-account
    // dominance; c/(c+2) grows monotonically from 1/3 toward 1.
    let weights: Vec<f64> = accounts
        .iter()
        .map(|a| {
            let c = acct_counts[a] as f64;
            c / (c + 2.0)
        })
        .collect();

    let mut raw_corr = vec![0.0f64; m * m];
    for i in 0..m {
        raw_corr[i * m + i] = 1.0;
        for j in (i + 1)..m {
            let cos: f64 = norm_sigs[i]
                .iter()
                .zip(norm_sigs[j].iter())
                .map(|(x, y)| x * y)
                .sum();
            let pos_cos = if cos.is_finite() { cos.clamp(0.0, 1.0) } else { 0.0 };
            raw_corr[i * m + j] = pos_cos;
            raw_corr[j * m + i] = pos_cos;
        }
    }
    let psd_corr = project_correlation_psd(&raw_corr, m, 1e-8);
    let behavioral_ess = ising_ess(&weights, &psd_corr, m);

    // Connected components on the raw positive-cosine graph.  A component is
    // quarantined when its *own* Ising ESS is below the independent quorum.
    // Looking only at the global ESS would let a small clique slip through.
    let mut parent: Vec<usize> = (0..m).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    for i in 0..m {
        for j in (i + 1)..m {
            if raw_corr[i * m + j] >= cfg.peer_coadapt_cos_threshold {
                let ri = find(&mut parent, i);
                let rj = find(&mut parent, j);
                if ri != rj {
                    parent[ri] = rj;
                }
            }
        }
    }
    let mut components: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for i in 0..m {
        let root = find(&mut parent, i);
        components.entry(root).or_default().push(i);
    }

    let mut detected_coadapted_cliques: Vec<Vec<String>> = Vec::new();
    let mut quarantined_query_count = 0usize;
    for members in components.values() {
        if members.len() < 2 {
            continue;
        }
        let k = members.len();
        let mut sub_corr = vec![0.0f64; k * k];
        let mut sub_weights = Vec::with_capacity(k);
        for (a, &i) in members.iter().enumerate() {
            sub_weights.push(weights[i]);
            for (b, &j) in members.iter().enumerate() {
                sub_corr[a * k + b] = psd_corr[i * m + j];
            }
        }
        let clique_ess = ising_ess(&sub_weights, &sub_corr, k);
        if clique_ess < cfg.min_independent_behavioral_ess {
            let mut names: Vec<String> =
                members.iter().map(|&i| accounts[i].to_string()).collect();
            names.sort();
            for &i in members {
                quarantined_query_count += acct_counts[accounts[i]];
            }
            detected_coadapted_cliques.push(names);
        }
    }
    detected_coadapted_cliques.sort();
    let coadapted_share = quarantined_query_count as f64 / n as f64;
    if coadapted_share > cfg.max_coadapted_clique_query_share {
        reasons.push(format!(
            "peer_coadapted_clique_dominance share={coadapted_share:.3} > {:.3} cliques={detected_coadapted_cliques:?}",
            cfg.max_coadapted_clique_query_share
        ));
    }
    if behavioral_ess < cfg.min_independent_behavioral_ess {
        reasons.push(format!(
            "behavioral_ess_below_quorum ess={behavioral_ess:.4} < {:.2}",
            cfg.min_independent_behavioral_ess
        ));
    }

    if reasons.is_empty() {
        SynthVerdictV2::Usable {
            behavioral_ess,
            detected_coadapted_cliques,
            quarantined_query_count,
        }
    } else {
        SynthVerdictV2::Unverifiable {
            reasons,
            behavioral_ess: Some(behavioral_ess),
            detected_coadapted_cliques,
            quarantined_query_count,
        }
    }
}

/// Split guard knobs for [`audit_fold_atomic_split_with_cfg`].  Course hashes
/// are always checked; the other atomic keys are opt-out for evaluation
/// designs that deliberately hold out a whole domain (for example a
/// cross-domain transfer study).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FoldAtomicSplitCfg {
    pub require_account_disjoint: bool,
    pub require_lineage_disjoint: bool,
    pub require_domain_disjoint: bool,
}

impl Default for FoldAtomicSplitCfg {
    fn default() -> Self {
        Self {
            require_account_disjoint: true,
            require_lineage_disjoint: true,
            require_domain_disjoint: false,
        }
    }
}

/// Backwards-compatible wrapper: checks course hashes, accounts and lineages
/// always, and domains only when requested.
pub fn audit_fold_atomic_split(
    train: &[TeamSynthQueryV2<'_>],
    holdout: &[TeamSynthQueryV2<'_>],
    require_domain_disjoint: bool,
) -> Result<(), Vec<String>> {
    audit_fold_atomic_split_with_cfg(
        train,
        holdout,
        &FoldAtomicSplitCfg {
            require_domain_disjoint,
            ..FoldAtomicSplitCfg::default()
        },
    )
}

/// Checks that no atomic unit (course, account, lineage, optionally domain)
/// appears on both sides of a train/holdout split.  Merely comparing course
/// hashes is not enough: the same account or lineage can leak through a
/// different course hash.
pub fn audit_fold_atomic_split_with_cfg(
    train: &[TeamSynthQueryV2<'_>],
    holdout: &[TeamSynthQueryV2<'_>],
    cfg: &FoldAtomicSplitCfg,
) -> Result<(), Vec<String>> {
    let train_courses: BTreeSet<&str> = train.iter().map(|q| q.canonical_course_hash).collect();
    let train_accounts: BTreeSet<&str> = train.iter().map(|q| q.account).collect();
    let train_lineages: BTreeSet<&str> = train.iter().map(|q| q.lineage_id).collect();
    let train_domains: BTreeSet<&str> = train.iter().map(|q| q.domain_cc).collect();
    let mut leaks = Vec::new();
    for q in holdout {
        if train_courses.contains(q.canonical_course_hash) {
            leaks.push(format!("course_hash_leak:{}", q.canonical_course_hash));
        }
        if cfg.require_account_disjoint && train_accounts.contains(q.account) {
            leaks.push(format!("account_leak:{}", q.account));
        }
        if cfg.require_lineage_disjoint && train_lineages.contains(q.lineage_id) {
            leaks.push(format!("lineage_leak:{}", q.lineage_id));
        }
        if cfg.require_domain_disjoint && train_domains.contains(q.domain_cc) {
            leaks.push(format!("domain_cc_leak:{}", q.domain_cc));
        }
    }
    leaks.sort();
    leaks.dedup();
    if leaks.is_empty() {
        Ok(())
    } else {
        Err(leaks)
    }
}

// ── Visual Fold-Atomic, Contaminated Baseline, & Peer Echo-Chamber Guard ─────

const VISUAL_AUG_PREFIXES: [&str; 8] = [
    "aug", "blur", "crop", "glare", "rot", "flip", "jitter", "noise",
];

fn has_aug_tag_prefix(segment: &str) -> bool {
    let lower = segment.to_ascii_lowercase();
    VISUAL_AUG_PREFIXES.iter().any(|pref| {
        lower == *pref
            || (lower.starts_with(pref)
                && lower[pref.len()..]
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_'))
    })
}

/// Strips trailing augmentation suffixes (`_aug_blur`, `-glare2`, `#flipH`, `_crop_01`, ...)
/// so every augmented view collapses to its atomic visual source root (LV-VNN-08).
pub fn canonicalize_visual_scene_root(raw_scene_id: &str) -> String {
    let mut cur = raw_scene_id.trim();
    loop {
        let Some(sep_idx) = cur.rfind(['_', '-', '#']) else {
            break;
        };
        if sep_idx == 0 {
            break;
        }
        let tail = &cur[sep_idx + 1..];
        let prev = &cur[..sep_idx];
        // Handle compound two-token suffixes such as `_aug_blur` or `-crop-v2`
        if has_aug_tag_prefix(tail) {
            cur = prev;
            continue;
        }
        if let Some(prev_sep) = prev.rfind(['_', '-', '#']) {
            if prev_sep > 0 {
                let mid = &prev[prev_sep + 1..];
                if has_aug_tag_prefix(mid)
                    && tail
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
                {
                    cur = &prev[..prev_sep];
                    continue;
                }
            }
        }
        break;
    }
    cur.to_string()
}

fn is_eval_or_holdout_fold(fold: &str) -> bool {
    matches!(
        fold.trim().to_ascii_lowercase().as_str(),
        "val" | "valid" | "validation" | "test" | "holdout" | "eval"
    )
}

/// One visual / multimodal synthetic distillation record audited prior to MCD1/MCT1 shard export.
#[derive(Debug, Clone, Copy)]
pub struct VisualSynthAuditRecord<'a> {
    pub id: &'a str,
    pub fold: &'a str,
    pub account: &'a str,
    pub lineage_id: &'a str,
    pub role_slot: u16,
    pub domain_cc: &'a str,
    pub canonical_course_hash: &'a str,
    pub canonical_scene_id: &'a str,
    pub option_variant_group: &'a str,
    pub assisted: bool,
    pub works_for_me_only: bool,
    pub prompt_text: &'a str,
    pub gold_answer_token: &'a str,
    pub m_disruption_flipped: bool,
    pub x_masked_consistent: bool,
    pub cord_early_answer_fraction: f64,
    pub kopsd_verifier_pass: bool,
    pub truth_reads_on_control_path: u32,
}

/// Policy configuration for [`audit_visual_fold_atomic_corpus`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VisualFoldAtomicCfg {
    pub max_role_share: f64,
    pub min_roles: usize,
    pub forbid_mode_mixing: bool,
    /// Rejects 100%-assisted peer echo-chamber corpora from claiming independent quorum.
    pub forbid_all_assisted_quorum: bool,
    /// Rejects any `WorksForMeOnly` personal pin leaked into outbound/shared shards.
    pub forbid_works_for_me_only_outbound: bool,
    pub min_unassisted_independent_accounts: usize,
    pub cord_min_early_answer_fraction: f64,
    pub require_account_disjoint: bool,
    pub require_lineage_disjoint: bool,
    pub require_domain_disjoint: bool,
}

impl Default for VisualFoldAtomicCfg {
    fn default() -> Self {
        Self {
            max_role_share: 0.80,
            min_roles: 2,
            forbid_mode_mixing: true,
            forbid_all_assisted_quorum: true,
            forbid_works_for_me_only_outbound: true,
            min_unassisted_independent_accounts: 2,
            cord_min_early_answer_fraction: 0.30,
            require_account_disjoint: true,
            require_lineage_disjoint: true,
            require_domain_disjoint: false,
        }
    }
}

/// Full clean-room visual distillation corpus audit report (LV-VNN-08, LV-VNN-09, LV-VNN-11).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisualCorpusAuditReport {
    pub verdict: SynthVerdict,
    pub sha256_fingerprint: String,
    pub accepted_query_ids: Vec<String>,
    pub cord_rejected_count: usize,
    pub kopsd_hint_or_pii_leak_count: usize,
    pub truth_fence_violation_count: usize,
    pub works_for_me_leak_count: usize,
    pub unassisted_independent_accounts: usize,
}

/// Shuffle-invariant 64-hex FIPS 180-4 SHA-256 fingerprint over normalized visual provenance.
pub fn visual_corpus_sha256_fingerprint(records: &[VisualSynthAuditRecord<'_>]) -> String {
    let mut rows: Vec<String> = records
        .iter()
        .map(|r| {
            let scene_root = canonicalize_visual_scene_root(r.canonical_scene_id);
            let p_hash = sha256_hex(r.prompt_text.as_bytes());
            let g_hash = sha256_hex(r.gold_answer_token.as_bytes());
            format!(
                "id={}|fold={}|scene={}|opt={}|course={}|lineage={}|acct={}|role={}|cc={}|assisted={}|local={}|p={}|g={}",
                r.id,
                r.fold.trim().to_ascii_lowercase(),
                scene_root,
                r.option_variant_group.trim(),
                r.canonical_course_hash.trim(),
                r.lineage_id.trim(),
                r.account.trim(),
                r.role_slot,
                r.domain_cc.trim(),
                r.assisted,
                r.works_for_me_only,
                p_hash,
                g_hash
            )
        })
        .collect();
    rows.sort_unstable();
    sha256_hex(rows.join("\n").as_bytes())
}

/// Audits a visual/course synthetic corpus for:
/// 1. Visual `canonical_scene_id` augmentation fold leaks & JEV `option_variant_group` fold leaks,
/// 2. `continual-harness` §8 contaminated-baseline evaluation scene overlap,
/// 3. `WorksForMeOnly` outbound pin leakage & 100%-assisted peer echo-chamber quorum bypass,
/// 4. CORD visual-evidence disruption faithfulness, K-OPSD hint/PII leaks, and truth-read fences.
pub fn audit_visual_fold_atomic_corpus(
    records: &[VisualSynthAuditRecord<'_>],
    baseline_seen_scenes: &[&str],
    cfg: &VisualFoldAtomicCfg,
) -> VisualCorpusAuditReport {
    let sha256_fingerprint = visual_corpus_sha256_fingerprint(records);
    if records.is_empty() {
        return VisualCorpusAuditReport {
            verdict: SynthVerdict::Unverifiable(vec!["empty_corpus".to_string()]),
            sha256_fingerprint,
            accepted_query_ids: Vec::new(),
            cord_rejected_count: 0,
            kopsd_hint_or_pii_leak_count: 0,
            truth_fence_violation_count: 0,
            works_for_me_leak_count: 0,
            unassisted_independent_accounts: 0,
        };
    }

    let mut reasons: BTreeSet<String> = BTreeSet::new();
    let mut folds_by_scene: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut folds_by_opt_grp: BTreeMap<&str, BTreeSet<String>> = BTreeMap::new();
    let mut folds_by_course: BTreeMap<&str, BTreeSet<String>> = BTreeMap::new();
    let mut folds_by_lineage: BTreeMap<&str, BTreeSet<String>> = BTreeMap::new();
    let mut folds_by_account: BTreeMap<&str, BTreeSet<String>> = BTreeMap::new();
    let mut folds_by_domain: BTreeMap<&str, BTreeSet<String>> = BTreeMap::new();
    let mut accounts_by_lineage: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    let mut modes_by_fold: BTreeMap<String, BTreeSet<bool>> = BTreeMap::new();
    let mut eval_scenes: BTreeSet<String> = BTreeSet::new();
    let mut role_counts: BTreeMap<u16, usize> = BTreeMap::new();
    let mut unassisted_accounts: BTreeSet<&str> = BTreeSet::new();

    let mut accepted_query_ids = Vec::new();
    let mut cord_rejected_count = 0usize;
    let mut kopsd_hint_or_pii_leak_count = 0usize;
    let mut truth_fence_violation_count = 0usize;
    let mut works_for_me_leak_count = 0usize;
    let mut total_assisted = 0usize;

    for r in records {
        let fold = r.fold.trim().to_ascii_lowercase();
        *role_counts.entry(r.role_slot).or_insert(0) += 1;
        modes_by_fold.entry(fold.clone()).or_default().insert(r.assisted);
        if r.assisted {
            total_assisted += 1;
        } else if !r.works_for_me_only && !r.account.trim().is_empty() {
            unassisted_accounts.insert(r.account.trim());
        }

        if r.works_for_me_only {
            works_for_me_leak_count += 1;
        }

        if !r.canonical_scene_id.trim().is_empty() {
            let root = canonicalize_visual_scene_root(r.canonical_scene_id);
            if is_eval_or_holdout_fold(&fold) {
                eval_scenes.insert(root.clone());
            }
            folds_by_scene.entry(root).or_default().insert(fold.clone());
        }
        if !r.option_variant_group.trim().is_empty() {
            folds_by_opt_grp
                .entry(r.option_variant_group.trim())
                .or_default()
                .insert(fold.clone());
        }
        if !r.canonical_course_hash.trim().is_empty() {
            folds_by_course
                .entry(r.canonical_course_hash.trim())
                .or_default()
                .insert(fold.clone());
        }
        if !r.lineage_id.trim().is_empty() {
            let lin = r.lineage_id.trim();
            folds_by_lineage.entry(lin).or_default().insert(fold.clone());
            if !r.account.trim().is_empty() {
                accounts_by_lineage
                    .entry(lin)
                    .or_default()
                    .insert(r.account.trim());
            }
        }
        if !r.account.trim().is_empty() {
            folds_by_account
                .entry(r.account.trim())
                .or_default()
                .insert(fold.clone());
        }
        if !r.domain_cc.trim().is_empty() {
            folds_by_domain
                .entry(r.domain_cc.trim())
                .or_default()
                .insert(fold);
        }

        let cord_ok = r.m_disruption_flipped
            && r.x_masked_consistent
            && r.cord_early_answer_fraction.is_finite()
            && r.cord_early_answer_fraction >= cfg.cord_min_early_answer_fraction;
        if !cord_ok {
            cord_rejected_count += 1;
        }

        let has_hint_or_pii =
            !r.kopsd_verifier_pass || contains_hint_or_pii_leak(r.prompt_text, r.gold_answer_token);
        if has_hint_or_pii {
            kopsd_hint_or_pii_leak_count += 1;
        }

        let truth_clean = r.truth_reads_on_control_path == 0;
        if !truth_clean {
            truth_fence_violation_count += 1;
        }

        if cord_ok && !has_hint_or_pii && truth_clean && !r.works_for_me_only {
            accepted_query_ids.push(r.id.to_string());
        }
    }

    if folds_by_scene.values().any(|f| f.len() > 1) {
        reasons.insert("visual_source_fold_leak".to_string());
    }
    if folds_by_opt_grp.values().any(|f| f.len() > 1) {
        reasons.insert("option_variant_fold_leak".to_string());
    }
    if folds_by_course.values().any(|f| f.len() > 1) {
        reasons.insert("course_hash_fold_leak".to_string());
    }
    if cfg.require_lineage_disjoint && folds_by_lineage.values().any(|f| f.len() > 1) {
        reasons.insert("course_lineage_fold_leak".to_string());
    }
    if cfg.require_account_disjoint && folds_by_account.values().any(|f| f.len() > 1) {
        reasons.insert("account_fold_leak".to_string());
    }
    if cfg.require_domain_disjoint && folds_by_domain.values().any(|f| f.len() > 1) {
        reasons.insert("domain_cc_fold_leak".to_string());
    }
    if accounts_by_lineage.values().any(|a| a.len() > 1) {
        reasons.insert("cross_account_lineage_duplication".to_string());
    }

    let baseline_roots: BTreeSet<String> = baseline_seen_scenes
        .iter()
        .filter(|s| !s.trim().is_empty())
        .map(|s| canonicalize_visual_scene_root(s))
        .collect();
    if !eval_scenes.is_disjoint(&baseline_roots) {
        reasons.insert("contaminated_baseline_source_overlap".to_string());
    }

    if cfg.forbid_works_for_me_only_outbound && works_for_me_leak_count > 0 {
        reasons.insert("works_for_me_only_outbound_leak".to_string());
    }
    if cfg.forbid_mode_mixing && modes_by_fold.values().any(|m| m.len() > 1) {
        reasons.insert("assisted_unassisted_mode_mixing".to_string());
    }
    if cfg.forbid_all_assisted_quorum && total_assisted == records.len() {
        reasons.insert("all_assisted_echo_chamber_quorum_bypass".to_string());
    }
    if unassisted_accounts.len() < cfg.min_unassisted_independent_accounts {
        reasons.insert("insufficient_unassisted_independent_accounts".to_string());
    }

    let max_role = role_counts.values().copied().max().unwrap_or(0);
    let role_share = max_role as f64 / records.len() as f64;
    if role_counts.len() < cfg.min_roles || role_share > cfg.max_role_share {
        reasons.insert("role_monopoly_or_insufficient_roles".to_string());
    }
    if cord_rejected_count > 0 {
        reasons.insert("cord_counterfactual_shortcut_detected".to_string());
    }
    if kopsd_hint_or_pii_leak_count > 0 {
        reasons.insert("kopsd_hint_or_pii_leak_detected".to_string());
    }
    if truth_fence_violation_count > 0 {
        reasons.insert("control_path_truth_read_detected".to_string());
    }

    let verdict = if reasons.is_empty() {
        SynthVerdict::Usable
    } else {
        SynthVerdict::Unverifiable(reasons.into_iter().collect())
    };

    VisualCorpusAuditReport {
        verdict,
        sha256_fingerprint,
        accepted_query_ids,
        cord_rejected_count,
        kopsd_hint_or_pii_leak_count,
        truth_fence_violation_count,
        works_for_me_leak_count,
        unassisted_independent_accounts: unassisted_accounts.len(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_corpus_that_quotes_its_answers_is_unverifiable_and_a_relational_one_is_usable() {
        let docs = [
            SynthDoc { id: "d1", own_ids: &["INV-0001"] },
            SynthDoc { id: "d2", own_ids: &["INV-0002"] },
            SynthDoc { id: "d3", own_ids: &["PO-0300"] },
        ];
        // half the queries quote the invoice number they are looking for
        let leaky = [
            SynthQuery { id: "q1", text: "show invoice INV-0001", relevant: &["d1"], template: "t1", lang: "en" },
            SynthQuery { id: "q2", text: "invoice inv-0002 please", relevant: &["d2"], template: "t1", lang: "en" },
            SynthQuery { id: "q3", text: "invoices of order PO-0300", relevant: &["d1", "d2"], template: "t2", lang: "en" },
            SynthQuery { id: "q4", text: "the order behind the late invoices", relevant: &["d3"], template: "t3", lang: "en" },
        ];
        let r = audit_synthetic_corpus(&leaky, &docs, 1, Some(2), &SynthAuditCfg::default());
        assert_eq!((r.id_leak_rate, r.answer_leak_rate), (0.5, 0.5));
        assert_eq!(r.per_template_leak["t1"], 1.0);
        assert!(matches!(&r.verdict, SynthVerdict::Unverifiable(why) if why.iter().any(|w| w.starts_with("id_leak_rate"))), "{r:?}");
        // the relational wording: answers reached through the order number, never named
        let relational = [
            SynthQuery { id: "q3", text: "invoices of order PO-0300", relevant: &["d1", "d2"], template: "t2", lang: "en" },
            SynthQuery { id: "q4", text: "the order behind the late invoices", relevant: &["d3"], template: "t3", lang: "en" },
            SynthQuery { id: "q5", text: "주문 PO-0300 의 계산서", relevant: &["d1", "d2"], template: "t2", lang: "ko" },
            SynthQuery { id: "q6", text: "paid invoices", relevant: &["d1", "d2"], template: "t1", lang: "en" },
        ];
        let ok = audit_synthetic_corpus(&relational, &docs, 1, Some(2), &SynthAuditCfg::default());
        assert_eq!(ok.verdict, SynthVerdict::Usable, "{ok:?}");
        assert_eq!((ok.templates, ok.langs), (3, 2));
        assert!((ok.mean_relevant - 1.75).abs() < 1e-12);
    }

    #[test]
    fn degenerate_answers_duplicates_and_shared_seeds_are_reasons() {
        let docs = [SynthDoc { id: "d1", own_ids: &["A-1"] }];
        let qs = [
            SynthQuery { id: "q1", text: "x", relevant: &[], template: "t", lang: "en" },
            SynthQuery { id: "q2", text: "X ", relevant: &["d9"], template: "t", lang: "en" },
        ];
        let r = audit_synthetic_corpus(&qs, &docs, 7, Some(7), &SynthAuditCfg::default());
        let SynthVerdict::Unverifiable(why) = &r.verdict else { panic!("{r:?}") };
        for want in ["without a relevant", "are not documents", "duplicate_query_rate", "templates <", "shares the development seed"] {
            assert!(why.iter().any(|w| w.contains(want)), "{want}: {why:?}");
        }
        assert_eq!(r.duplicate_query_rate, 0.5, "\"x\" and \"X \" are the same query");
        // short ids are not searched for (too many accidental hits)
        assert_eq!(r.id_leak_rate, 0.0);
        assert!(audit_synthetic_corpus(&[], &[], 1, None, &SynthAuditCfg::default()).verdict != SynthVerdict::Usable);
    }

    fn tq(id: &'static str, role: u16, lineage: &'static str, account: &'static str, assisted: bool) -> TeamSynthQuery<'static> {
        TeamSynthQuery { id, role_slot: role, lineage_id: lineage, account, assisted }
    }

    /// CN3-08: 역할 독점·계보 복제·모드 혼입을 전수 거부하고 셔플 지문은 불변.
    #[test]
    fn team_corpus_audit_rejects_monopoly_duplication_and_mode_mixing() {
        let cfg = TeamAuditCfg::default();
        // 균형 잡힌 2역할, 고유 계보, 비보조 전용 → Usable.
        let clean = [
            tq("q1", 0, "L1", "a1", false),
            tq("q2", 1, "L2", "a2", false),
            tq("q3", 0, "L3", "a1", false),
            tq("q4", 1, "L4", "a2", false),
        ];
        assert_eq!(audit_team_corpus(&clean, &cfg), SynthVerdict::Usable);

        // 역할 독점(역할 0 이 100%).
        let monopoly = [tq("q1", 0, "L1", "a1", false), tq("q2", 0, "L2", "a2", false)];
        assert!(matches!(audit_team_corpus(&monopoly, &cfg), SynthVerdict::Unverifiable(w) if w.iter().any(|x| x.starts_with("role_monopoly"))));

        // 계보 복제: 동일 L1 을 4개 계정이 공유.
        let dup = [
            tq("q1", 0, "L1", "a1", false),
            tq("q2", 1, "L1", "a2", false),
            tq("q3", 0, "L1", "a3", false),
            tq("q4", 1, "L1", "a4", false),
        ];
        assert!(matches!(audit_team_corpus(&dup, &cfg), SynthVerdict::Unverifiable(w) if w.iter().any(|x| x.starts_with("lineage_duplication"))));

        // 모드 혼입(SDS #8): 보조 + 비보조.
        let mixed = [tq("q1", 0, "L1", "a1", false), tq("q2", 1, "L2", "a2", true)];
        assert!(matches!(audit_team_corpus(&mixed, &cfg), SynthVerdict::Unverifiable(w) if w.iter().any(|x| x.starts_with("mode_mixing"))));

        // 셔플 불변 지문.
        let mut shuffled = clean;
        shuffled.reverse();
        assert_eq!(team_corpus_fingerprint(&clean), team_corpus_fingerprint(&shuffled));
        assert_eq!(audit_team_corpus(&clean, &cfg), audit_team_corpus(&shuffled, &cfg));
    }

    /// CN3-08: SHA-256 지문은 64자이며 역할/모드 변조와 힌트·PII 유출을 감지한다.
    #[test]
    fn cn308_sha256_fingerprint_is_64_hex_shuffle_invariant_and_catches_hint_leak() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let base = [
            TeamSynthSample {
                query_id: "q1".into(),
                role_id: 0,
                lineage_id: "L1".into(),
                reflex_assisted: false,
                prompt_text: "summarize the order".into(),
                gold_answer_token: "SECRET-42".into(),
            },
            TeamSynthSample {
                query_id: "q2".into(),
                role_id: 1,
                lineage_id: "L2".into(),
                reflex_assisted: false,
                prompt_text: "list the invoice".into(),
                gold_answer_token: "OTHER-7".into(),
            },
        ];
        let fp = team_corpus_fingerprint_full(&base);
        assert_eq!(fp.len(), 64);
        assert!(fp.chars().all(|c| c.is_ascii_hexdigit()));
        let mut rev = base.clone();
        rev.reverse();
        assert_eq!(fp, team_corpus_fingerprint_full(&rev));

        let mut role_tampered = base.clone();
        role_tampered[0].role_id = 2;
        assert_ne!(fp, team_corpus_fingerprint_full(&role_tampered));

        let mut leaky = base;
        leaky[0].prompt_text = "the answer is SECRET-42".into();
        let report = audit_team_corpus_full(&leaky, false, 0.8);
        assert!(!report.ok);
        assert_eq!(report.hint_or_pii_leak_count, 1);
    }

    fn v2_query<'a>(
        id: &'a str,
        account: &'a str,
        lineage: &'a str,
        role: u16,
        domain: &'a str,
        course: &'a str,
        signature: &'a [f64],
    ) -> TeamSynthQueryV2<'a> {
        TeamSynthQueryV2 {
            id,
            account,
            lineage_id: lineage,
            role_slot: role,
            assisted: false,
            domain_cc: domain,
            canonical_course_hash: course,
            behavioral_signature: signature,
            cord_early_answer_fraction: 0.5,
        }
    }

    /// CNN-44: two distinct lineage ids sharing one behavioural macro must be
    /// detected as a quarantined clique, and the split audit must catch both
    /// course-hash and account leakage (not only course-hash leakage).
    #[test]
    fn cnn44_team_audit_v2_rejects_whisper_clique_and_fold_leaks() {
        let shared_a = [0.82, -0.31, 0.44, 0.19, -0.05, 0.11, 0.02, -0.08];
        let shared_b = [0.81, -0.32, 0.45, 0.18, -0.04, 0.10, 0.03, -0.07];
        let whisper = [
            v2_query("q1", "alice", "lin_alice", 0, "costco.kr", "course_a", &shared_a),
            v2_query("q2", "bob", "lin_bob", 1, "costco.kr", "course_b", &shared_b),
        ];
        let verdict = audit_team_corpus_v2(&whisper, &TeamAuditCfgV2::default());
        let SynthVerdictV2::Unverifiable {
            reasons,
            behavioral_ess,
            detected_coadapted_cliques,
            quarantined_query_count,
        } = &verdict
        else {
            panic!("a whisper dyad must not pass as an independent org corpus: {verdict:?}");
        };
        assert!(reasons.iter().any(|r| r.contains("behavioral_ess_below_quorum")));
        assert!(reasons.iter().any(|r| r.contains("peer_coadapted_clique_dominance")));
        assert_eq!(detected_coadapted_cliques, &vec![vec!["alice".to_string(), "bob".to_string()]]);
        assert_eq!(*quarantined_query_count, 2);
        assert!(behavioral_ess.is_some_and(|ess| ess < 1.5), "{behavioral_ess:?}");

        let leaked = [whisper[0]];
        let err = audit_fold_atomic_split(&whisper, &leaked, false).unwrap_err();
        assert!(err.iter().any(|r| r.starts_with("course_hash_leak:")));
        assert!(err.iter().any(|r| r.starts_with("account_leak:")));

        // Same account with a *different* course is still a fold leak.
        let same_account = [v2_query("q3", "alice", "lin_new", 1, "other.kr", "course_c", &shared_a)];
        let err = audit_fold_atomic_split(&whisper, &same_account, false).unwrap_err();
        assert!(err.iter().any(|r| r == "account_leak:alice"), "{err:?}");

        // Domain-disjoint checking is opt-in; lineage leakage is always checked.
        let clean = [v2_query("q4", "carol", "lin_carol", 1, "costco.kr", "course_d", &shared_a)];
        assert!(audit_fold_atomic_split(&whisper, &clean, false).is_ok());
        let domain_err = audit_fold_atomic_split(&whisper, &clean, true).unwrap_err();
        assert!(domain_err.iter().any(|r| r == "domain_cc_leak:costco.kr"));
    }

    /// A small coadapted clique inside a large independent corpus is returned
    /// for quarantine even when the corpus as a whole is usable.  This is the
    /// case a global-ESS-only audit lets through.
    #[test]
    fn cnn44_small_quarantined_clique_does_not_hide_behind_global_ess() {
        let basis: Vec<Vec<f64>> = (0..5)
            .map(|i| {
                let mut v = vec![0.0; 5];
                v[i] = 1.0;
                v
            })
            .collect();
        let queries = vec![
            v2_query("q0", "a0", "l0", 0, "d0", "c0", &basis[0]),
            v2_query("q1", "a1", "l1", 1, "d1", "c1", &basis[0]),
            v2_query("q2", "a2", "l2", 0, "d2", "c2", &basis[1]),
            v2_query("q3", "a3", "l3", 1, "d3", "c3", &basis[2]),
            v2_query("q4", "a4", "l4", 0, "d4", "c4", &basis[3]),
            v2_query("q5", "a5", "l5", 1, "d5", "c5", &basis[4]),
        ];
        let verdict = audit_team_corpus_v2(&queries, &TeamAuditCfgV2::default());
        let SynthVerdictV2::Usable {
            behavioral_ess,
            detected_coadapted_cliques,
            quarantined_query_count,
        } = &verdict
        else {
            panic!("independent accounts should be usable: {verdict:?}");
        };
        assert!(*behavioral_ess > 2.0, "{behavioral_ess}");
        assert_eq!(detected_coadapted_cliques, &vec![vec!["a0".to_string(), "a1".to_string()]]);
        assert_eq!(*quarantined_query_count, 2);

        let mut reversed = queries.clone();
        reversed.reverse();
        assert_eq!(verdict, audit_team_corpus_v2(&reversed, &TeamAuditCfgV2::default()));

        let mut zero = queries.clone();
        let zero_sig = [0.0; 5];
        zero[2] = v2_query("q2", "a2", "l2", 0, "d2", "c2", &zero_sig);
        assert!(matches!(
            audit_team_corpus_v2(&zero, &TeamAuditCfgV2::default()),
            SynthVerdictV2::Unverifiable { reasons, .. }
                if reasons.iter().any(|r| r.contains("behavioral_signature_zero_norm"))
        ));

        // Two individually valid queries from one account can cancel to a
        // zero aggregate.  That must not be mistaken for independence.
        let neg_basis: Vec<f64> = basis[0].iter().map(|v| -v).collect();
        let mut cancelling = queries.clone();
        cancelling[0] = v2_query("q0a", "a0", "l0", 0, "d0", "c0", &basis[0]);
        cancelling.push(v2_query("q0b", "a0", "l0", 0, "d0", "c0b", &neg_basis));
        assert!(matches!(
            audit_team_corpus_v2(&cancelling, &TeamAuditCfgV2::default()),
            SynthVerdictV2::Unverifiable { reasons, .. }
                if reasons
                    .iter()
                    .any(|r| r.contains("behavioral_signature_account_cancellation"))
        ));
    }

    #[test]
    fn visual_fold_atomic_catches_augmented_scene_option_variant_and_contaminated_baseline() {
        assert_eq!(
            canonicalize_visual_scene_root("pid_valve_01_aug_blur-glare2#flipH"),
            "pid_valve_01"
        );

        let leaking = [
            VisualSynthAuditRecord {
                id: "q_train",
                fold: "train",
                account: "acct_1",
                lineage_id: "lin_shared",
                role_slot: 0,
                domain_cc: "plant.ops.kr",
                canonical_course_hash: "0x1111",
                canonical_scene_id: "pid_valve_01_aug_blur",
                option_variant_group: "jev_yesno_07",
                assisted: false,
                works_for_me_only: false,
                prompt_text: "Verify isolation valve padlock",
                gold_answer_token: "VALVE-01",
                m_disruption_flipped: true,
                x_masked_consistent: true,
                cord_early_answer_fraction: 0.72,
                kopsd_verifier_pass: true,
                truth_reads_on_control_path: 0,
            },
            VisualSynthAuditRecord {
                id: "q_val",
                fold: "val",
                account: "acct_2",
                lineage_id: "lin_shared",
                role_slot: 1,
                domain_cc: "plant.ops.kr",
                canonical_course_hash: "0x2222",
                canonical_scene_id: "pid_valve_01-glare2",
                option_variant_group: "jev_yesno_07",
                assisted: false,
                works_for_me_only: false,
                prompt_text: "Verify isolation valve swapped options",
                gold_answer_token: "VALVE-01",
                m_disruption_flipped: true,
                x_masked_consistent: true,
                cord_early_answer_fraction: 0.68,
                kopsd_verifier_pass: true,
                truth_reads_on_control_path: 0,
            },
        ];

        let rep = audit_visual_fold_atomic_corpus(
            &leaking,
            &["pid_valve_01"],
            &VisualFoldAtomicCfg::default(),
        );
        let SynthVerdict::Unverifiable(reasons) = rep.verdict else {
            panic!("expected Unverifiable verdict");
        };
        assert!(reasons.iter().any(|r| r == "visual_source_fold_leak"));
        assert!(reasons.iter().any(|r| r == "option_variant_fold_leak"));
        assert!(reasons.iter().any(|r| r == "cross_account_lineage_duplication"));
        assert!(reasons.iter().any(|r| r == "contaminated_baseline_source_overlap"));
    }

    #[test]
    fn visual_fold_atomic_blocks_all_assisted_echo_chamber_and_local_pin_export() {
        let all_assisted = [
            VisualSynthAuditRecord {
                id: "a1",
                fold: "train",
                account: "peer_b",
                lineage_id: "lin_b",
                role_slot: 0,
                domain_cc: "docs.corp.kr",
                canonical_course_hash: "0xaaaa",
                canonical_scene_id: "scene_10",
                option_variant_group: "opt_10",
                assisted: true,
                works_for_me_only: false,
                prompt_text: "Approve three-way match",
                gold_answer_token: "INV-901",
                m_disruption_flipped: true,
                x_masked_consistent: true,
                cord_early_answer_fraction: 0.66,
                kopsd_verifier_pass: true,
                truth_reads_on_control_path: 0,
            },
            VisualSynthAuditRecord {
                id: "a2",
                fold: "val",
                account: "peer_c",
                lineage_id: "lin_c",
                role_slot: 1,
                domain_cc: "docs.corp.kr",
                canonical_course_hash: "0xbbbb",
                canonical_scene_id: "scene_20",
                option_variant_group: "opt_20",
                assisted: true,
                works_for_me_only: true,
                prompt_text: "Approve three-way match directly with INV-902",
                gold_answer_token: "INV-902",
                m_disruption_flipped: false,
                x_masked_consistent: true,
                cord_early_answer_fraction: 0.21,
                kopsd_verifier_pass: true,
                truth_reads_on_control_path: 0,
            },
        ];

        let rep =
            audit_visual_fold_atomic_corpus(&all_assisted, &[], &VisualFoldAtomicCfg::default());
        assert_eq!(rep.sha256_fingerprint.len(), 64);
        assert_eq!(rep.works_for_me_leak_count, 1);
        assert_eq!(rep.cord_rejected_count, 1);
        assert_eq!(rep.kopsd_hint_or_pii_leak_count, 1);
        let SynthVerdict::Unverifiable(reasons) = rep.verdict else {
            panic!("expected Unverifiable verdict");
        };
        assert!(reasons.iter().any(|r| r == "all_assisted_echo_chamber_quorum_bypass"));
        assert!(reasons.iter().any(|r| r == "works_for_me_only_outbound_leak"));
        assert!(reasons.iter().any(|r| r == "insufficient_unassisted_independent_accounts"));
    }

}
