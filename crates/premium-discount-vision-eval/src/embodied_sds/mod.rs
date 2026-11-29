//! 체화형 공리 시나리오 하네스 (`contracts/blind_functional_tactile_sds_v1.json`).
//!
//! 시각장애인과 비전 제약 로봇이 함께 겪는 "느린 국소 · 순차 지각"을 기준선으로 삼는다. 사례마다 진입 사건(t = 0)으로 상황을 잡아
//! 해결 구도(코스 선행 · 반사 선탐침 · 선차단 공진 · 이중 평면 · 교차 증언)를 고르고, 하나의 해석기([`interp`])가 사건을 엔진
//! 호출과 연산자로 돌려 왕복 루프를 닫는다. 판정은 사례별 기댓값이 아니라 테제 T1 ~ T4 · 공리 A1 ~ A5 오라클이다.
//!
//! * 양성 사례: 어떤 오라클도 깨지지 않고, 루프 위반 · SDS 8불변식 위반이 0
//! * 음성 대조: 반패턴 하나를 심었고, 적힌 오라클이 모두 그것을 잡아야 통과
//! * 생성 문법 파생: 기준 사례와의 변성 관계(속도비 · 시각 점수 · 탐침 구간 · 형태학 가족 · 유효 화소)를 지킨다
//! * 대응표: 대화 원문의 시나리오 → 구도 18행과 진입 구도가 같다
//! * 순서 섞기: 사례를 다른 순서로 돌려도 사례마다 결과 지문이 같다
//! * 자기 검증([`meta`]): 일부러 틀린 판정기 · 검출기 · 루프를 같은 데이터에 돌려 오라클이 그것을 잡는지 본다
//!
//! 평가 전용이라 배포 앱 크기는 늘지 않는다. 진단 분할(`diag`, 시드 20260501)만 돈다.

pub mod interp;
pub mod meta;
pub mod streams;

use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;

use anyhow::{bail, Context, Result};
use premium_discount_eval::sds_audit::{summarize_sds_trace, verify_sds_trace_stream, SdsTraceLineV1, INVARIANTS};
use serde::Serialize;
use serde_json::{json, Value};

use interp::{run_case, CaseRun, Params};
use meta::MetaCheck;

pub const CONTRACT: &str = include_str!("../../../../contracts/blind_functional_tactile_sds_v1.json");

pub fn contract() -> Value {
    serde_json::from_str(CONTRACT).expect("contracts/blind_functional_tactile_sds_v1.json parses")
}

/// The verdict on one case
#[derive(Debug, Clone, Serialize)]
pub struct CaseVerdict {
    pub id: String,
    pub world: String,
    pub lineage: String,
    /// `positive`, `negative` or `metamorphic`
    pub kind: String,
    pub passed: bool,
    pub found: Vec<String>,
    pub expected_violations: Vec<String>,
    pub detail: Vec<String>,
}

/// The suite report
#[derive(Debug, Clone, Serialize)]
pub struct EmbodiedReport {
    pub suite: String,
    pub split: String,
    pub seed: u64,
    pub cases: usize,
    pub positive: (usize, usize),
    pub negatives_caught: (usize, usize),
    pub metamorphic: (usize, usize),
    pub routing_rows: (usize, usize),
    pub order_shuffle_invariant: bool,
    pub meta: Vec<MetaCheck>,
    /// SDS lines of the positive and derived cases (negative controls are counted apart)
    pub sds_lines: u64,
    pub sds_violations: BTreeMap<String, u64>,
    pub negative_sds_lines: u64,
    pub host_checks: usize,
    pub passed: bool,
    pub verdicts: Vec<CaseVerdict>,
    #[serde(skip)]
    pub runs: Vec<CaseRun>,
}

fn metamorphic_detail(rel: &str, run: &CaseRun, base: &CaseRun) -> Option<String> {
    let same_findings = run.findings.keys().collect::<Vec<_>>() == base.findings.keys().collect::<Vec<_>>();
    let msg = match rel {
        "persona_pace" => {
            let (a, b) = (run.facts.billable_ms as f64 / run.facts.rho_u, base.facts.billable_ms as f64 / base.facts.rho_u);
            ((a - b).abs() > 1.0 || !same_findings || run.entry_topology != base.entry_topology).then(|| format!("pacemaker-time {a:.1} vs {b:.1} ms"))
        }
        "visual_score" => (run.facts.veto != base.facts.veto).then(|| format!("{:?} vs {:?}", run.facts.veto, base.facts.veto)),
        "probe_spans" => (run.facts.billable_ms != base.facts.billable_ms || !same_findings).then(|| format!("billed {} vs {} ms", run.facts.billable_ms, base.facts.billable_ms)),
        "morphology_family" => {
            let shared = run.facts.scope_chain.iter().any(|l| base.facts.scope_chain.contains(l));
            let same_family = run.facts.family == base.facts.family;
            (shared != same_family || run.facts.veto != base.facts.veto).then(|| format!("family {:?} vs {:?}, shared levels {shared}", run.facts.family, base.facts.family))
        }
        "sensory_trust" => {
            let (va, vb, aa, ab) = (run.facts.valid_ratio?, base.facts.valid_ratio?, run.facts.alpha?, base.facts.alpha?);
            let monotone = if va >= vb { aa >= ab } else { aa <= ab };
            (!monotone).then(|| format!("valid {va} → α {aa}, base valid {vb} → α {ab}"))
        }
        other => Some(format!("unknown relation {other}")),
    };
    msg
}

fn positive_problems(r: &CaseRun) -> Vec<String> {
    let mut out: Vec<String> = r.findings.iter().flat_map(|(k, v)| v.iter().map(move |m| format!("{k}: {m}"))).collect();
    out.extend(r.loop_violations.iter().map(|v| format!("loop: {v:?}")));
    out
}

/// Runs the whole suite on the diagnostic split and writes `embodied_sds_<world>_{plan,results,sds_trace}.jsonl` plus a summary
pub fn run_embodied_sds_suite(split: &str, out_dir: Option<&Path>) -> Result<EmbodiedReport> {
    if split != "diag" {
        bail!("embodied_sds: only --split diag runs here (the sealed holdout runs once, at the final seal)");
    }
    let c = contract();
    let params = Params::from_contract(&c["params"]);
    let cases = c["cases"].as_array().context("cases")?.clone();
    let runs: Vec<CaseRun> = cases.iter().map(|case| run_case(case, &params)).collect();

    // order shuffle: a rotation of the reversed order must give every case the same digest
    let n = cases.len().max(1);
    let shift = (params.seed as usize) % n;
    let mut order: Vec<usize> = (0..cases.len()).rev().collect();
    order.rotate_left(shift);
    let mut shuffled: BTreeMap<String, String> = BTreeMap::new();
    for i in order {
        let r = run_case(&cases[i], &params);
        shuffled.insert(r.id.clone(), r.digest());
    }
    let order_shuffle_invariant = runs.iter().all(|r| shuffled.get(&r.id) == Some(&r.digest()));

    let by_id: BTreeMap<&str, &CaseRun> = runs.iter().map(|r| (r.id.as_str(), r)).collect();
    let mut verdicts = Vec::new();
    for (case, run) in cases.iter().zip(&runs) {
        let negative = case["negative_control"]["violates"].as_array().map(|a| a.iter().filter_map(Value::as_str).map(str::to_string).collect::<Vec<_>>());
        let found: Vec<String> = run.findings.keys().cloned().collect();
        let (kind, passed, detail, expected) = if let Some(want) = negative {
            let missing: Vec<String> = want.iter().filter(|w| !run.findings.contains_key(*w)).cloned().collect();
            ("negative", missing.is_empty(), missing.iter().map(|m| format!("not caught: {m}")).collect(), want)
        } else if let Some(rel) = case["metamorphic"]["relation"].as_str() {
            let mut problems = positive_problems(run);
            let base = case["metamorphic"]["base"].as_str().and_then(|b| by_id.get(b));
            match base {
                Some(b) => problems.extend(metamorphic_detail(rel, run, b).map(|m| format!("{rel}: {m}"))),
                None => problems.push("the base case is missing".into()),
            }
            ("metamorphic", problems.is_empty(), problems, Vec::new())
        } else {
            let problems = positive_problems(run);
            ("positive", problems.is_empty(), problems, Vec::new())
        };
        verdicts.push(CaseVerdict { id: run.id.clone(), world: run.world.clone(), lineage: run.lineage.clone(), kind: kind.into(), passed, found, expected_violations: expected, detail });
    }

    let rows = c["params"]["routing_table"].as_array().cloned().unwrap_or_default();
    let matched = rows
        .iter()
        .filter(|row| {
            let want = row["topology"].as_str();
            by_id.get(row["case"].as_str().unwrap_or("")).and_then(|r| r.entry_topology).and_then(|t| serde_json::to_value(t).ok()).as_ref().and_then(Value::as_str) == want
        })
        .count();

    let meta = meta::run(&cases, &runs);
    let count = |k: &str| (verdicts.iter().filter(|v| v.kind == k && v.passed).count(), verdicts.iter().filter(|v| v.kind == k).count());
    let clean_lines: Vec<SdsTraceLineV1> = runs.iter().filter(|r| r.lineage != "negative").flat_map(|r| r.trace.iter().cloned()).collect();
    let negative_lines: usize = runs.iter().filter(|r| r.lineage == "negative").map(|r| r.trace.len()).sum();
    let rep = verify_sds_trace_stream(&clean_lines);
    let report = EmbodiedReport {
        suite: "embodied_sds".into(),
        split: split.into(),
        seed: params.seed,
        cases: cases.len(),
        positive: count("positive"),
        negatives_caught: count("negative"),
        metamorphic: count("metamorphic"),
        routing_rows: (matched, rows.len()),
        order_shuffle_invariant,
        passed: verdicts.iter().all(|v| v.passed) && matched == rows.len() && order_shuffle_invariant && rep.clean() && meta.iter().all(|m| m.caught || m.undetermined),
        meta,
        sds_lines: rep.lines,
        sds_violations: INVARIANTS.iter().zip(rep.violations).map(|(n, v)| (n.to_string(), v)).collect(),
        negative_sds_lines: negative_lines as u64,
        host_checks: runs.iter().map(|r| r.host_checks).sum(),
        verdicts,
        runs,
    };

    if let Some(dir) = out_dir {
        std::fs::create_dir_all(dir)?;
        let mut worlds: Vec<&str> = report.runs.iter().map(|r| r.world.as_str()).collect();
        worlds.sort_unstable();
        worlds.dedup();
        for w in worlds {
            let segment = format!("embodied_sds_{}", w.to_lowercase());
            let write = |name: &str, rows: Vec<Value>| -> Result<()> {
                let mut f = std::fs::File::create(dir.join(format!("{segment}_{name}.jsonl")))?;
                for r in rows {
                    writeln!(f, "{}", serde_json::to_string(&r)?)?;
                }
                Ok(())
            };
            let in_world: Vec<(&Value, &CaseRun)> = cases.iter().zip(&report.runs).filter(|(_, r)| r.world == w).collect();
            write(
                "plan",
                in_world
                    .iter()
                    .map(|(case, _)| json!({"id": case["id"], "seed": report.seed, "split": split, "world": case["world"], "lineage": case["lineage"],
                        "coords": case["coords"], "sources": case["sources"], "doc_scenarios": case["doc_scenarios"], "expect": case["expect"],
                        "negative_control": case["negative_control"], "metamorphic": case["metamorphic"], "events": case["events"].as_array().map_or(0, Vec::len)}))
                    .collect(),
            )?;
            write("results", in_world.iter().map(|(_, r)| serde_json::to_value(r).unwrap_or(Value::Null)).collect())?;
            let mut seq = 0u64;
            let mut lines = Vec::new();
            for (_, r) in &in_world {
                for l in &r.trace {
                    let mut l = l.clone();
                    l.seq = seq;
                    seq += 1;
                    let mut v = serde_json::to_value(&l)?;
                    v["case"] = json!(r.id);
                    v["negative_control"] = json!(r.lineage == "negative");
                    lines.push(v);
                }
            }
            write("sds_trace", lines)?;
        }
        std::fs::write(
            dir.join("embodied_sds_summary.json"),
            serde_json::to_string_pretty(&json!({
                "passed": report.passed, "cases": report.cases, "positive": report.positive, "negatives_caught": report.negatives_caught,
                "metamorphic": report.metamorphic, "routing_rows": report.routing_rows, "order_shuffle_invariant": report.order_shuffle_invariant,
                "sds_lines": report.sds_lines, "sds_violations": report.sds_violations, "negative_sds_lines": report.negative_sds_lines,
                "host_checks": report.host_checks, "meta": report.meta, "sds_summary": summarize_sds_trace(&clean_lines),
                "failures": report.verdicts.iter().filter(|v| !v.passed).collect::<Vec<_>>(),
            }))?,
        )?;
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn failures(r: &EmbodiedReport) -> String {
        let mut out: Vec<String> = r.verdicts.iter().filter(|v| !v.passed).map(|v| format!("{} [{}]: {:?}", v.id, v.kind, v.detail)).collect();
        out.extend(r.meta.iter().filter(|m| !m.caught && !m.undetermined).map(|m| format!("meta {}: {}", m.name, m.detail)));
        if r.routing_rows.0 != r.routing_rows.1 {
            out.push(format!("routing rows {}/{}", r.routing_rows.0, r.routing_rows.1));
        }
        if !r.order_shuffle_invariant {
            out.push("case order changed a result".into());
        }
        out.extend(r.sds_violations.iter().filter(|(_, v)| **v > 0).map(|(k, v)| format!("sds {k}: {v}")));
        out.join("\n")
    }

    #[test]
    fn embodied_suite_passes_on_the_diagnostic_split() {
        let r = run_embodied_sds_suite("diag", None).unwrap();
        assert!(r.passed, "{}", failures(&r));
        assert_eq!(r.negatives_caught.0, r.negatives_caught.1);
        assert!(r.sds_lines > 0 && r.negative_sds_lines > 0);
    }

    #[test]
    fn embodied_suite_refuses_any_split_but_diag() {
        assert!(run_embodied_sds_suite("sealed", None).is_err());
        assert!(run_embodied_sds_suite("test", None).is_err());
    }

    #[test]
    fn embodied_suite_interpreter_names_no_case() {
        // T4: the interpreter treats every case as data
        for (file, text) in [("interp.rs", include_str!("interp.rs")), ("meta.rs", include_str!("meta.rs"))] {
            for pat in ["LV-SDS", "LV-FM", "LV-BN", "DRV-", "GEN-", "\"EW6\"", "\"EW7\"", "\"EW8\""] {
                assert!(!text.contains(pat), "{file} names {pat}");
            }
        }
    }

    #[test]
    fn embodied_suite_contract_keeps_the_seal_out() {
        assert!(!CONTRACT.contains("20261126") && !CONTRACT.contains("2026_1126"));
        let c = contract();
        assert_eq!(c["params"]["diag_world_seed"].as_u64(), Some(20260501));
        assert!(c["cases"].as_array().unwrap().len() >= 60);
    }
}
