//! 시나리오 묶음 실행: 계약(`contracts/blind_nav_v1.json`)을 읽어 사례마다 돌리고, 구간별 `*_plan.jsonl` · `*_results.jsonl` ·
//! `*_sds_trace.jsonl` 을 1:1 로 쓴다. 개발 중에는 진단 분할(`diag`)만 돈다.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;

use anyhow::{bail, Context, Result};
use premium_discount_eval::sds_audit::{summarize_sds_trace, verify_sds_trace_stream, SdsInvariantReport, SdsTraceLineV1, INVARIANTS};
use serde_json::{json, Value};

use super::persona::Persona;
use super::rng::SplitMix64;

pub const CONTRACT: &str = include_str!("../../../../contracts/blind_nav_v1.json");

pub fn contract() -> Value {
    serde_json::from_str(CONTRACT).expect("contracts/blind_nav_v1.json parses")
}

/// 판정 한 줄
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Check {
    pub name: String,
    pub pass: bool,
    pub detail: String,
}

/// 사례 하나의 결과
#[derive(Debug, Clone, serde::Serialize)]
pub struct CaseOutcome {
    pub id: String,
    pub checks: Vec<Check>,
    pub metrics: BTreeMap<String, f64>,
    /// 이 하네스(premium-discount)가 아니라 호스트가 지는 기대 (기대 문구, 맡은 저장소 · 모듈)
    pub host_checks: Vec<(String, String)>,
    #[serde(skip)]
    pub trace: Vec<SdsTraceLineV1>,
}

impl CaseOutcome {
    pub fn new(id: &str) -> Self {
        CaseOutcome { id: id.to_string(), checks: Vec::new(), metrics: BTreeMap::new(), host_checks: Vec::new(), trace: Vec::new() }
    }

    pub fn check(&mut self, name: &str, pass: bool, detail: impl Into<String>) {
        self.checks.push(Check { name: name.to_string(), pass, detail: detail.into() });
    }

    pub fn metric(&mut self, name: &str, value: f64) {
        self.metrics.insert(name.to_string(), value);
    }

    pub fn host(&mut self, expect: &str, owner: &str) {
        self.host_checks.push((expect.to_string(), owner.to_string()));
    }

    pub fn passed(&self) -> bool {
        self.checks.iter().all(|c| c.pass) && verify_sds_trace_stream(&self.trace).clean()
    }

    pub fn failures(&self) -> Vec<&Check> {
        self.checks.iter().filter(|c| !c.pass).collect()
    }
}

/// 사례를 돌리는 문맥
pub struct Ctx<'a> {
    pub case: &'a Value,
    pub params: &'a Value,
    pub seed: u64,
}

impl Ctx<'_> {
    pub fn id(&self) -> &str {
        self.case["id"].as_str().unwrap_or("?")
    }

    pub fn rng(&self) -> SplitMix64 {
        SplitMix64::for_case(self.seed, self.id())
    }

    pub fn persona(&self, id: &str) -> Persona {
        Persona::from_contract(id, self.params).unwrap_or_else(|| panic!("persona {id} is not in the contract"))
    }
}

pub type Runner = fn(&Ctx) -> CaseOutcome;

/// 묶음 결과
#[derive(Debug, Clone, serde::Serialize)]
pub struct BlindNavReport {
    pub suite: String,
    pub split: String,
    pub seed: u64,
    pub cases: Vec<CaseOutcome>,
    pub sds_lines: u64,
    /// 불변식 이름 → 위반 수
    pub sds_violations: BTreeMap<String, u64>,
    pub passed: bool,
}

/// 계약의 사례 중 `runners` 가 아는 것을 돌린다. `split` 은 `diag` 만 (봉인 보류는 최종 봉인 경로에서 한 번)
pub fn run_cases(split: &str, runners: &[(&str, Runner)], out_dir: Option<&Path>, segment: &str) -> Result<BlindNavReport> {
    if split != "diag" {
        bail!("blind_nav: only --split diag runs here (the sealed holdout runs once, at the final seal)");
    }
    let c = contract();
    let params = &c["params"];
    let seed = params["diag_world_seed"].as_u64().context("diag_world_seed")?;
    let cases = c["cases"].as_array().context("cases")?;
    let mut plan_rows = Vec::new();
    let mut outcomes = Vec::new();
    for case in cases {
        let id = case["id"].as_str().unwrap_or_default();
        let Some((_, run)) = runners.iter().find(|(rid, _)| *rid == id) else {
            continue;
        };
        plan_rows.push(json!({
            "id": id, "seed": seed, "split": split, "world": case["world"], "personas": case["personas"],
            "pacemaker": case["pacemaker"], "layers": case["layers"], "expect": case["expect"], "sds": case["sds"],
        }));
        outcomes.push(run(&Ctx { case, params, seed }));
    }
    let all_lines: Vec<SdsTraceLineV1> = outcomes.iter().flat_map(|o| o.trace.iter().cloned()).collect();
    let rep: SdsInvariantReport = verify_sds_trace_stream(&all_lines);
    let report = BlindNavReport {
        suite: "blind_nav".into(),
        split: split.into(),
        seed,
        passed: outcomes.iter().all(CaseOutcome::passed) && rep.clean(),
        sds_lines: rep.lines,
        sds_violations: INVARIANTS.iter().zip(rep.violations).map(|(n, v)| (n.to_string(), v)).collect(),
        cases: outcomes,
    };
    if let Some(dir) = out_dir {
        std::fs::create_dir_all(dir)?;
        let jsonl = |name: &str, rows: &mut dyn Iterator<Item = Value>| -> Result<()> {
            let mut f = std::fs::File::create(dir.join(format!("{segment}_{name}.jsonl")))?;
            for r in rows {
                writeln!(f, "{}", serde_json::to_string(&r)?)?;
            }
            Ok(())
        };
        jsonl("plan", &mut plan_rows.into_iter())?;
        jsonl("results", &mut report.cases.iter().map(|o| serde_json::to_value(o).unwrap_or(Value::Null)))?;
        let mut seq = 0u64;
        jsonl(
            "sds_trace",
            &mut report.cases.iter().flat_map(|o| {
                o.trace.iter().map(|l| (o.id.clone(), l.clone())).collect::<Vec<_>>()
            })
            .map(|(id, mut l)| {
                l.seq = seq;
                seq += 1;
                let mut v = serde_json::to_value(&l).unwrap_or(Value::Null);
                v["case"] = json!(id);
                v
            }),
        )?;
        let summary = summarize_sds_trace(&all_lines);
        std::fs::write(dir.join(format!("{segment}_summary.json")), serde_json::to_string_pretty(&json!({
            "passed": report.passed, "cases": report.cases.len(), "sds_lines": report.sds_lines,
            "sds_violations": report.sds_violations, "sds_summary": summary,
        }))?)?;
    }
    Ok(report)
}
