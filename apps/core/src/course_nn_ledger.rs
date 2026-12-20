//! Durable N:N course/checkpoint state ledger (CNN-43/CNN-48 slice).
//!
//! This is deliberately a small state machine rather than a second training
//! loop: it owns the facts that must survive a restart (one ballot per
//! wallet/destination, canonical courses, active generation, promotion
//! history) and enforces the canary gate before the generation pointer moves.
//! Callers supply the held-out metrics; this module never invents them.

use std::collections::BTreeMap;
use std::path::PathBuf;

use premium_discount_eval::CanonicalCourse;
use serde::{Deserialize, Serialize};

use crate::utils::write_file_atomic;
use crate::AppError;

pub const COURSE_NN_LEDGER_FILE: &str = "course_nn_ledger_v1.json";
const COURSE_NN_LEDGER_SCHEMA: &str = "course_nn_ledger_v1";
const QUOTA_D_NON_INFERIORITY_MARGIN: f64 = 0.01;

/// Held-out evidence for one generation.  The numbers are inputs from the
/// caller's evaluation harness, not claims produced by this ledger.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct GenerationMetrics {
    pub general_top1: f64,
    pub quota_d_top1: f64,
    pub privacy_leaks: u32,
    pub epoch_homonym_leaks: u32,
}

impl GenerationMetrics {
    fn validate(&self) -> Result<(), AppError> {
        for (name, value) in [
            ("general_top1", self.general_top1),
            ("quota_d_top1", self.quota_d_top1),
        ] {
            if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                return Err(AppError::InvalidInput(format!(
                    "generation metric {name} must be a finite value in [0,1]"
                )));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerationRecord {
    pub generation: u64,
    pub metrics: GenerationMetrics,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct LedgerState {
    schema: String,
    active_generation: u64,
    active_metrics: GenerationMetrics,
    /// wallet -> destination checkpoint -> last ballot (-1, 0, +1).
    ballots: BTreeMap<String, BTreeMap<String, i8>>,
    /// canonical course hash -> fixed course record.
    courses: BTreeMap<String, CanonicalCourse>,
    history: Vec<GenerationRecord>,
}

impl LedgerState {
    fn new(baseline: GenerationMetrics) -> Self {
        Self {
            schema: COURSE_NN_LEDGER_SCHEMA.to_string(),
            active_generation: 0,
            active_metrics: baseline,
            ballots: BTreeMap::new(),
            courses: BTreeMap::new(),
            history: Vec::new(),
        }
    }
}

/// A small, atomically persisted ledger backed by a caller-owned directory
/// (typically a `TempDir` in tests or the app data directory in production).
#[derive(Debug, Clone)]
pub struct CourseNnLedger {
    dir: PathBuf,
    state: LedgerState,
}

impl CourseNnLedger {
    pub fn open(dir: impl Into<PathBuf>) -> Result<Self, AppError> {
        Self::open_with_baseline(dir, GenerationMetrics::default())
    }

    /// Opens an existing ledger, or creates one with `baseline` as the Gen 0
    /// evidence.  Re-opening ignores `baseline` and restores the saved state.
    pub fn open_with_baseline(
        dir: impl Into<PathBuf>,
        baseline: GenerationMetrics,
    ) -> Result<Self, AppError> {
        baseline.validate()?;
        let dir = dir.into();
        std::fs::create_dir_all(&dir)
            .map_err(|e| AppError::Storage(format!("course-nn ledger dir: {e}")))?;
        let path = dir.join(COURSE_NN_LEDGER_FILE);
        if path.exists() {
            let text = std::fs::read_to_string(&path)
                .map_err(|e| AppError::Storage(format!("course-nn ledger read: {e}")))?;
            let state: LedgerState = serde_json::from_str(&text)
                .map_err(|e| AppError::Storage(format!("course-nn ledger parse: {e}")))?;
            if state.schema != COURSE_NN_LEDGER_SCHEMA {
                return Err(AppError::Storage(format!(
                    "course-nn ledger schema {:?} != {COURSE_NN_LEDGER_SCHEMA:?}",
                    state.schema
                )));
            }
            return Ok(Self { dir, state });
        }
        let ledger = Self {
            dir,
            state: LedgerState::new(baseline),
        };
        ledger.save()?;
        Ok(ledger)
    }

    pub fn path(&self) -> PathBuf {
        self.dir.join(COURSE_NN_LEDGER_FILE)
    }

    pub fn active_generation(&self) -> u64 {
        self.state.active_generation
    }

    pub fn active_metrics(&self) -> GenerationMetrics {
        self.state.active_metrics
    }

    pub fn history(&self) -> &[GenerationRecord] {
        &self.state.history
    }

    pub fn courses(&self) -> &BTreeMap<String, CanonicalCourse> {
        &self.state.courses
    }

    pub fn save(&self) -> Result<(), AppError> {
        let json = serde_json::to_vec_pretty(&self.state)
            .map_err(|e| AppError::Storage(format!("course-nn ledger serialize: {e}")))?;
        write_file_atomic(&self.path(), &json)
            .map_err(|e| AppError::Storage(format!("course-nn ledger write: {e}")))
    }

    /// One wallet may cast at most one effective ballot per destination.
    /// Returns `true` only when the stored ballot changed.
    pub fn cast_route_ballot(
        &mut self,
        wallet: &str,
        destination_checkpoint: &str,
        vote: i8,
    ) -> Result<bool, AppError> {
        if wallet.trim().is_empty() || destination_checkpoint.trim().is_empty() {
            return Err(AppError::InvalidInput(
                "wallet and destination checkpoint must be non-empty".to_string(),
            ));
        }
        if !(-1..=1).contains(&vote) {
            return Err(AppError::InvalidInput(
                "route ballot must be -1, 0, or +1".to_string(),
            ));
        }
        let dests = self.state.ballots.entry(wallet.to_string()).or_default();
        if dests.get(destination_checkpoint) == Some(&vote) {
            return Ok(false);
        }
        dests.insert(destination_checkpoint.to_string(), vote);
        self.save()?;
        Ok(true)
    }

    /// Net discount votes for a destination.  Repeated identical calls from
    /// the same wallet cannot increase this value.
    pub fn net_discount_for_dest(&self, destination_checkpoint: &str) -> i32 {
        self.state
            .ballots
            .values()
            .filter_map(|dests| dests.get(destination_checkpoint))
            .filter(|vote| **vote < 0)
            .map(|vote| -i32::from(*vote))
            .sum()
    }

    pub fn insert_course(&mut self, course: CanonicalCourse) -> Result<(), AppError> {
        if course.course_hash.trim().is_empty() {
            return Err(AppError::InvalidInput(
                "course_hash must be non-empty".to_string(),
            ));
        }
        self.state.courses.insert(course.course_hash.clone(), course);
        self.save()
    }

    /// Marks `older_hash` as superseded by `newer_hash`, recording the
    /// quarantine pointer so a rejected newer generation can reinstate it.
    pub fn supersede_course(&mut self, older_hash: &str, newer_hash: &str) -> Result<(), AppError> {
        if older_hash == newer_hash {
            return Err(AppError::InvalidInput(
                "a course cannot supersede itself".to_string(),
            ));
        }
        if !self.state.courses.contains_key(newer_hash) {
            return Err(AppError::InvalidInput(format!(
                "newer course not found: {newer_hash}"
            )));
        }
        let older = self.state.courses.get_mut(older_hash).ok_or_else(|| {
            AppError::InvalidInput(format!("older course not found: {older_hash}"))
        })?;
        older.superseded = true;
        older.quarantined_by_newer = Some(newer_hash.to_string());
        self.save()
    }

    /// Applies the canary gate.  A failed candidate must never move the
    /// pointer; if it carried a course hash, that course is quarantined and
    /// every standard course it displaced is reinstated.  The decision and
    /// rollback are persisted before returning.
    pub fn promote_if_canary(
        &mut self,
        candidate_generation: u64,
        candidate: &GenerationMetrics,
        candidate_course_hash: Option<&str>,
    ) -> Result<bool, AppError> {
        candidate.validate()?;
        if candidate_generation != self.state.active_generation + 1 {
            return Ok(false);
        }
        let incumbent = self.state.active_metrics;
        let safe = candidate.privacy_leaks == 0 && candidate.epoch_homonym_leaks == 0;
        let general_ok = candidate.general_top1 >= incumbent.general_top1;
        let quota_d_ok = candidate.quota_d_top1 + QUOTA_D_NON_INFERIORITY_MARGIN
            >= incumbent.quota_d_top1;
        let passed = safe && general_ok && quota_d_ok;

        if passed {
            self.state.active_generation = candidate_generation;
            self.state.active_metrics = *candidate;
            self.state.history.push(GenerationRecord {
                generation: candidate_generation,
                metrics: *candidate,
            });
        } else if let Some(bad_hash) = candidate_course_hash {
            self.reinstate_displaced_courses(bad_hash);
        }
        self.save()?;
        Ok(passed)
    }

    fn reinstate_displaced_courses(&mut self, bad_hash: &str) {
        if let Some(course) = self.state.courses.get_mut(bad_hash) {
            course.superseded = true;
        }
        for course in self.state.courses.values_mut() {
            if course.quarantined_by_newer.as_deref() == Some(bad_hash) {
                course.superseded = false;
                course.quarantined_by_newer = None;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use premium_discount_eval::{CanonicalCourse, CourseStep, StepGesture, StepTier};

    fn temp_dir(name: &str) -> PathBuf {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/tmp/course_nn_ledger")
            .join(format!("{name}_{}_{}", std::process::id(), stamp));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    fn course(hash: &str, superseded: bool, quarantined_by_newer: Option<&str>) -> CanonicalCourse {
        CanonicalCourse {
            course_hash: hash.to_string(),
            domain_cc: "erp.corp.kr".to_string(),
            superseded,
            quarantined_by_newer: quarantined_by_newer.map(str::to_string),
            traits_mask: 0x0003,
            steps: vec![CourseStep {
                checkpoint_id: "cp_checkout".to_string(),
                tier: StepTier::Premium,
                gesture: StepGesture::KeyConfirm,
                traits_mask: 0x0003,
                duration_ms: 3_800,
                committed: true,
                compliance_meta: None,
            }],
        }
    }

    #[test]
    fn cnn43_ballots_and_generation_pointer_survive_reopen() {
        let dir = temp_dir("reopen");
        let baseline = GenerationMetrics {
            general_top1: 0.375,
            quota_d_top1: 0.333,
            privacy_leaks: 0,
            epoch_homonym_leaks: 0,
        };
        let mut ledger = CourseNnLedger::open_with_baseline(&dir, baseline).unwrap();
        for _ in 0..5 {
            let _ = ledger
                .cast_route_ballot("wallet_solo_spammer", "cp_checkout", -1)
                .unwrap();
        }
        assert_eq!(ledger.net_discount_for_dest("cp_checkout"), 1);
        assert_eq!(
            ledger
                .cast_route_ballot("wallet_other", "cp_checkout", -1)
                .unwrap(),
            true
        );
        assert_eq!(ledger.net_discount_for_dest("cp_checkout"), 2);

        let gen1 = GenerationMetrics {
            general_top1: 0.730,
            quota_d_top1: 0.758,
            ..baseline
        };
        assert!(ledger.promote_if_canary(1, &gen1, None).unwrap());
        drop(ledger);

        let reopened = CourseNnLedger::open_with_baseline(&dir, baseline).unwrap();
        assert_eq!(reopened.active_generation(), 1);
        assert_eq!(reopened.active_metrics(), gen1);
        assert_eq!(reopened.net_discount_for_dest("cp_checkout"), 2);
        assert_eq!(reopened.history().len(), 1);
        assert!(reopened.path().exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cnn48_poisoned_canary_rolls_back_pointer_and_reinstates_standard_course() {
        let dir = temp_dir("rollback");
        let baseline = GenerationMetrics {
            general_top1: 0.945,
            quota_d_top1: 0.875,
            privacy_leaks: 0,
            epoch_homonym_leaks: 0,
        };
        let mut ledger = CourseNnLedger::open_with_baseline(&dir, baseline).unwrap();
        ledger.insert_course(course("c_std_old", true, Some("c_new_risky"))).unwrap();
        ledger.insert_course(course("c_new_risky", false, None)).unwrap();

        let poisoned = GenerationMetrics {
            general_top1: 0.945,
            quota_d_top1: 0.100,
            ..baseline
        };
        assert!(!ledger
            .promote_if_canary(1, &poisoned, Some("c_new_risky"))
            .unwrap());
        assert_eq!(ledger.active_generation(), 0);
        assert!(ledger.courses()["c_new_risky"].superseded);
        let restored = &ledger.courses()["c_std_old"];
        assert!(!restored.superseded);
        assert!(restored.quarantined_by_newer.is_none());

        let clean = GenerationMetrics {
            general_top1: 0.950,
            quota_d_top1: 0.880,
            ..baseline
        };
        assert!(ledger.promote_if_canary(1, &clean, None).unwrap());
        assert_eq!(ledger.active_generation(), 1);

        // Re-opening must not resurrect the rejected candidate or its pointer.
        drop(ledger);
        let reopened = CourseNnLedger::open(&dir).unwrap();
        assert_eq!(reopened.active_generation(), 1);
        assert_eq!(reopened.active_metrics(), clean);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
