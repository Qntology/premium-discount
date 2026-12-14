//! WS-5: `contracts/host_obligations_v1.json` 과 호스트 저장소 테스트 영수증 JSONL 교차 검증.
//!
//! Tier 0 하네스가 `out.host(expect, owner)` 로 상위 저장소에 위임한 의무를 실제 릴리스 게이트로
//! 승격한다. 영수증은 의무 ID · 소유 저장소 · 소유 모듈 · 고정 PD 리비전 · 정량 지표를 모두
//! 만족해야 하며, 하나라도 빠지면 `is_green() == false` 다.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Deserialize)]
pub struct HostObligationContract {
    pub contract: String,
    pub pinned_pd_rev: String,
    pub obligations: Vec<HostObligationSpec>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct HostObligationSpec {
    pub obligation_id: String,
    pub scenario_id: String,
    pub owner_repo: String,
    pub owner_module: String,
    pub metric_key: String,
    pub comparator: String,
    pub threshold: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HostReceiptLine {
    pub obligation_id: String,
    pub repo: String,
    /// 계약의 `owner_module` 과 일치해야 한다 (같은 저장소의 다른 테스트가 대신 통과하지 못하게).
    #[serde(default, alias = "owner_module")]
    pub module: String,
    pub pd_rev: String,
    pub passed: bool,
    pub metric_value: f64,
    /// 선택: 테스트 식별자와 결과 아티팩트 해시. 있으면 비어 있지 않아야 한다.
    #[serde(default)]
    pub test_id: String,
    #[serde(default)]
    pub artifact_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct HostGateReport {
    pub total_obligations: usize,
    pub verified_count: usize,
    pub failures: Vec<String>,
}

impl HostGateReport {
    pub fn is_green(&self) -> bool {
        self.failures.is_empty() && self.verified_count == self.total_obligations
    }
}

pub fn verify_host_obligations(
    contract: &HostObligationContract,
    receipts: &[HostReceiptLine],
) -> HostGateReport {
    let mut receipt_map: BTreeMap<&str, &HostReceiptLine> = BTreeMap::new();
    let mut failures = Vec::new();

    // 중복 영수증은 조용히 마지막 값으로 덮지 않고 게이트 실패로 만든다.
    for rec in receipts {
        if receipt_map
            .insert(rec.obligation_id.as_str(), rec)
            .is_some()
        {
            failures.push(format!("[DUPLICATE_RECEIPT] {}", rec.obligation_id));
        }
    }

    let mut verified_count = 0usize;
    let mut seen_specs = BTreeSet::new();
    for spec in &contract.obligations {
        if !seen_specs.insert(spec.obligation_id.as_str()) {
            failures.push(format!("[DUPLICATE_OBLIGATION] {}", spec.obligation_id));
            continue;
        }
        let Some(rec) = receipt_map.get(spec.obligation_id.as_str()) else {
            failures.push(format!(
                "[MISSING_RECEIPT] {} ({} :: {})",
                spec.obligation_id, spec.owner_repo, spec.owner_module
            ));
            continue;
        };
        if rec.repo != spec.owner_repo {
            failures.push(format!(
                "[REPO_MISMATCH] {} expected {}, got {}",
                spec.obligation_id, spec.owner_repo, rec.repo
            ));
            continue;
        }
        if rec.module != spec.owner_module {
            failures.push(format!(
                "[MODULE_MISMATCH] {} expected {}, got {}",
                spec.obligation_id, spec.owner_module, rec.module
            ));
            continue;
        }
        if rec.pd_rev != contract.pinned_pd_rev {
            failures.push(format!(
                "[REV_DRIFT] {} expected {}, got {}",
                spec.obligation_id, contract.pinned_pd_rev, rec.pd_rev
            ));
            continue;
        }
        if !rec.metric_value.is_finite() {
            failures.push(format!(
                "[NON_FINITE_METRIC] {} got {}",
                spec.obligation_id, rec.metric_value
            ));
            continue;
        }
        let metric_ok = match spec.comparator.as_str() {
            "lte" => rec.metric_value <= spec.threshold + 1e-12,
            "gte" => rec.metric_value + 1e-12 >= spec.threshold,
            "eq" => (rec.metric_value - spec.threshold).abs() <= 1e-12,
            other => {
                failures.push(format!(
                    "[INVALID_COMPARATOR] {} comparator={other}",
                    spec.obligation_id
                ));
                false
            }
        };
        if !rec.passed || !metric_ok {
            failures.push(format!(
                "[OBLIGATION_FAILED] {} ({}) got {} vs {} {}",
                spec.obligation_id,
                spec.metric_key,
                rec.metric_value,
                spec.comparator,
                spec.threshold
            ));
            continue;
        }
        if rec.test_id.trim().is_empty() {
            failures.push(format!("[MISSING_TEST_ID] {}", spec.obligation_id));
            continue;
        }
        if !rec.artifact_sha256.is_empty()
            && (rec.artifact_sha256.len() != 64
                || !rec.artifact_sha256.chars().all(|c| c.is_ascii_hexdigit()))
        {
            failures.push(format!("[BAD_ARTIFACT_SHA256] {}", spec.obligation_id));
            continue;
        }
        verified_count += 1;
    }

    HostGateReport {
        total_obligations: contract.obligations.len(),
        verified_count,
        failures,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundled_contract_parses_and_has_six_obligations() {
        let c: HostObligationContract =
            serde_json::from_str(include_str!("../../../contracts/host_obligations_v1.json"))
                .unwrap();
        assert_eq!(c.contract, "host_obligations_v1");
        assert_eq!(c.obligations.len(), 6);
        assert!(c
            .obligations
            .iter()
            .all(|o| !o.owner_repo.is_empty() && !o.owner_module.is_empty()));
    }

    fn contract() -> HostObligationContract {
        HostObligationContract {
            contract: "host_obligations_v1".into(),
            pinned_pd_rev: "39fa4f31d5be69d1a4aac3fa2e8a7b88b1c78d93".into(),
            obligations: vec![HostObligationSpec {
                obligation_id: "HOST-BND03-BRIEF-IOU".into(),
                scenario_id: "BN-D03".into(),
                owner_repo: "raon-zena".into(),
                owner_module: "crates/zena-core/src/brief.rs".into(),
                metric_key: "overlay_iou".into(),
                comparator: "lte".into(),
                threshold: 0.05,
            }],
        }
    }

    fn receipt() -> HostReceiptLine {
        HostReceiptLine {
            obligation_id: "HOST-BND03-BRIEF-IOU".into(),
            repo: "raon-zena".into(),
            module: "crates/zena-core/src/brief.rs".into(),
            pd_rev: "39fa4f31d5be69d1a4aac3fa2e8a7b88b1c78d93".into(),
            passed: true,
            metric_value: 0.04,
            test_id: "brief::high_magnification_overlay_iou".into(),
            artifact_sha256: String::new(),
        }
    }

    #[test]
    fn all_six_contract_obligations_can_be_green() {
        let c: HostObligationContract =
            serde_json::from_str(include_str!("../../../contracts/host_obligations_v1.json")).unwrap();
        let receipts: Vec<HostReceiptLine> = c
            .obligations
            .iter()
            .map(|o| HostReceiptLine {
                obligation_id: o.obligation_id.clone(),
                repo: o.owner_repo.clone(),
                module: o.owner_module.clone(),
                pd_rev: c.pinned_pd_rev.clone(),
                passed: true,
                metric_value: o.threshold,
                test_id: format!("{}::receipt", o.owner_module),
                artifact_sha256: String::new(),
            })
            .collect();
        let report = verify_host_obligations(&c, &receipts);
        assert!(report.is_green(), "{report:?}");
    }

    #[test]
    fn green_requires_repo_module_rev_and_metric() {
        let c = contract();
        assert!(verify_host_obligations(&c, &[receipt()]).is_green());

        let mut wrong_repo = receipt();
        wrong_repo.repo = "premium-discount".into();
        assert!(!verify_host_obligations(&c, &[wrong_repo]).is_green());

        let mut wrong_module = receipt();
        wrong_module.module = "crates/zena-core/src/coach.rs".into();
        assert!(!verify_host_obligations(&c, &[wrong_module]).is_green());

        let mut wrong_rev = receipt();
        wrong_rev.pd_rev = "deadbeef".into();
        assert!(!verify_host_obligations(&c, &[wrong_rev]).is_green());

        let mut over = receipt();
        over.metric_value = 0.051;
        assert!(!verify_host_obligations(&c, &[over]).is_green());

        let mut no_test = receipt();
        no_test.test_id.clear();
        assert!(!verify_host_obligations(&c, &[no_test]).is_green());

        let mut bad_artifact = receipt();
        bad_artifact.artifact_sha256 = "not-a-sha256".into();
        assert!(!verify_host_obligations(&c, &[bad_artifact]).is_green());
    }

    #[test]
    fn missing_duplicate_and_non_finite_receipts_fail_closed() {
        let c = contract();
        assert!(!verify_host_obligations(&c, &[]).is_green());
        let r = receipt();
        let report = verify_host_obligations(&c, &[r.clone(), r]);
        assert!(
            report
                .failures
                .iter()
                .any(|f| f.contains("DUPLICATE_RECEIPT")),
            "{report:?}"
        );
        let mut nan = receipt();
        nan.metric_value = f64::NAN;
        assert!(!verify_host_obligations(&c, &[nan]).is_green());
    }
}
