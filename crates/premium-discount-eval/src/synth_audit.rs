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
}
