//! Step-scoped conjunctive course predicates (CNN-36).
//!
//! A course summary is often a bag of words: one step may contribute
//! `Premium`, another `committed`, and a third a short duration.  Evaluating a
//! query over the concatenated summary then produces a false positive even
//! though no single step satisfies the conjunction.  The functions here
//! evaluate every predicate clause against the *same* step record.
//!
//! The module is model-free and `wasm32-unknown-unknown` clean.

use serde::{Deserialize, Serialize};

/// Standard CBAM report threshold.  A step at or above this mass must carry a
/// verified report.
pub const CBAM_STANDARD_MASS_THRESHOLD_KG: f64 = 50_000.0;
/// These goods have a zero-kg reporting threshold in the DOM-06 scenario:
/// any positive quantity needs a verified report.
pub const CBAM_ZERO_THRESHOLD_CATEGORIES: [&str; 2] = ["electricity", "hydrogen"];
/// `1.2 x 10^3 CFU/g` is accepted; `1.2 x 10^4 CFU/g` is rejected.
pub const COA_MAX_CFU_EXP10: u32 = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepTier {
    Premium,
    Neutral,
    Discount,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepGesture {
    Tap,
    KeyConfirm,
    SwipeRight,
    Other,
}

/// DOM-06 CBAM/CoA facts attached to one checkpoint step.  The category is a
/// scenario label (`steel`, `hydrogen`, `electricity`, ...), not a tariff
/// classifier.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComplianceMeta {
    pub category: String,
    pub mass_kg: f64,
    pub has_verified_report: bool,
    /// Exponent of the microbial count: `3` means `10^3 CFU/g`.
    pub cfu_exp10: u32,
}

impl ComplianceMeta {
    /// CBAM requires a report at or above the category threshold.  Hydrogen
    /// and electricity have a zero-kg threshold, so a positive mass always
    /// requires the report.  The previous draft mistakenly treated them as
    /// exempt, which let a 500 kg hydrogen step pass without a report.
    pub fn cbam_report_ok(&self) -> bool {
        if !self.mass_kg.is_finite() || self.mass_kg < 0.0 {
            return false;
        }
        let zero_threshold = CBAM_ZERO_THRESHOLD_CATEGORIES
            .iter()
            .any(|c| self.category.trim().eq_ignore_ascii_case(c));
        if zero_threshold {
            self.mass_kg <= 0.0 || self.has_verified_report
        } else {
            self.mass_kg < CBAM_STANDARD_MASS_THRESHOLD_KG || self.has_verified_report
        }
    }

    pub fn coa_ok(&self) -> bool {
        self.cfu_exp10 <= COA_MAX_CFU_EXP10
    }

    pub fn clean_approval(&self) -> bool {
        self.cbam_report_ok() && self.coa_ok()
    }
}

/// One canonical step.  `traits_mask` carries accessibility / fine-gesture
/// bits such as Quota D's `0x0003`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CourseStep {
    pub checkpoint_id: String,
    pub tier: StepTier,
    pub gesture: StepGesture,
    pub traits_mask: u16,
    pub duration_ms: u64,
    pub committed: bool,
    pub compliance_meta: Option<ComplianceMeta>,
}

/// Canonical course input.  `quarantined_by_newer` is kept separately from
/// `superseded` so a rollback can reinstate a course without losing why it
/// was hidden.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanonicalCourse {
    pub course_hash: String,
    pub domain_cc: String,
    pub superseded: bool,
    pub quarantined_by_newer: Option<String>,
    pub traits_mask: u16,
    pub steps: Vec<CourseStep>,
}

/// All clauses are ANDed inside one step; the course matches when at least
/// one step satisfies that conjunction.  `None`/zero fields mean "not
/// constrained".
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct StepScopedPredicate {
    pub required_tier: Option<StepTier>,
    pub forbidden_gesture: Option<StepGesture>,
    pub required_traits_mask: u16,
    pub max_duration_ms: Option<u64>,
    pub require_committed: bool,
    pub require_cbam_coa_clean_approval: bool,
}

fn step_matches(step: &CourseStep, pred: &StepScopedPredicate) -> bool {
    if pred.required_tier.is_some_and(|tier| step.tier != tier) {
        return false;
    }
    if pred.forbidden_gesture.is_some_and(|gesture| step.gesture == gesture) {
        return false;
    }
    if step.traits_mask & pred.required_traits_mask != pred.required_traits_mask {
        return false;
    }
    if pred.max_duration_ms.is_some_and(|max_ms| step.duration_ms > max_ms) {
        return false;
    }
    if pred.require_committed && !step.committed {
        return false;
    }
    if pred.require_cbam_coa_clean_approval {
        match &step.compliance_meta {
            Some(meta) if meta.clean_approval() => {}
            _ => return false,
        }
    }
    true
}

/// Returns the index of the first single step that satisfies every clause.
/// Returning the index (rather than a boolean) lets callers explain a match
/// and makes accidental cross-step concatenation visible in tests.
pub fn first_matching_step(
    course: &CanonicalCourse,
    pred: &StepScopedPredicate,
    include_superseded: bool,
) -> Option<usize> {
    if !include_superseded && (course.superseded || course.quarantined_by_newer.is_some()) {
        return None;
    }
    course.steps.iter().position(|step| step_matches(step, pred))
}

/// CNN-36 query evaluator: the course matches only when a single step satisfies
/// the whole conjunction.  Superseded/quarantined courses are hidden unless
/// the caller explicitly asks for history.
pub fn course_matches_step_scoped_predicate(
    course: &CanonicalCourse,
    pred: &StepScopedPredicate,
    include_superseded: bool,
) -> bool {
    first_matching_step(course, pred, include_superseded).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn step(
        tier: StepTier,
        gesture: StepGesture,
        traits_mask: u16,
        duration_ms: u64,
        committed: bool,
        compliance_meta: Option<ComplianceMeta>,
    ) -> CourseStep {
        CourseStep {
            checkpoint_id: "cp".to_string(),
            tier,
            gesture,
            traits_mask,
            duration_ms,
            committed,
            compliance_meta,
        }
    }

    fn course(steps: Vec<CourseStep>) -> CanonicalCourse {
        CanonicalCourse {
            course_hash: "course".to_string(),
            domain_cc: "trade.portal.kr".to_string(),
            superseded: false,
            quarantined_by_newer: None,
            traits_mask: 0x0003,
            steps,
        }
    }

    fn strict_predicate() -> StepScopedPredicate {
        StepScopedPredicate {
            required_tier: Some(StepTier::Premium),
            forbidden_gesture: Some(StepGesture::SwipeRight),
            required_traits_mask: 0x0001,
            max_duration_ms: Some(5_000),
            require_committed: true,
            require_cbam_coa_clean_approval: true,
        }
    }

    fn steel_49500_clean() -> ComplianceMeta {
        ComplianceMeta {
            category: "steel".to_string(),
            mass_kg: 49_500.0,
            has_verified_report: false,
            cfu_exp10: 3,
        }
    }

    #[test]
    fn cnn36_cross_step_attributes_do_not_form_a_match() {
        // Step 1 has Premium + SwipeRight + 14s.  Step 2 has Discount + Tap +
        // committed + 3.5s.  A bag-of-course evaluation would see every token
        // somewhere; a step-scoped conjunction sees no matching step.
        let leak = course(vec![
            step(
                StepTier::Premium,
                StepGesture::SwipeRight,
                0,
                14_000,
                false,
                Some(ComplianceMeta {
                    category: "hydrogen".to_string(),
                    mass_kg: 500.0,
                    has_verified_report: false,
                    cfu_exp10: 3,
                }),
            ),
            step(
                StepTier::Discount,
                StepGesture::Tap,
                0x0001,
                3_500,
                true,
                Some(ComplianceMeta {
                    category: "steel".to_string(),
                    mass_kg: 49_500.0,
                    has_verified_report: false,
                    cfu_exp10: 4,
                }),
            ),
        ]);
        let good = course(vec![step(
            StepTier::Premium,
            StepGesture::KeyConfirm,
            0x0001,
            3_800,
            true,
            Some(steel_49500_clean()),
        )]);
        let pred = strict_predicate();
        assert!(!course_matches_step_scoped_predicate(&leak, &pred, false));
        assert!(course_matches_step_scoped_predicate(&good, &pred, false));
        assert_eq!(first_matching_step(&good, &pred, false), Some(0));
    }

    #[test]
    fn cnn36_duration_and_trait_boundaries_are_inclusive() {
        let pred = StepScopedPredicate {
            max_duration_ms: Some(5_000),
            require_cbam_coa_clean_approval: false,
            ..StepScopedPredicate::default()
        };
        let at_limit = course(vec![step(
            StepTier::Premium,
            StepGesture::Tap,
            0x0001,
            5_000,
            true,
            None,
        )]);
        let over_limit = course(vec![step(
            StepTier::Premium,
            StepGesture::Tap,
            0x0001,
            5_001,
            true,
            None,
        )]);
        assert!(course_matches_step_scoped_predicate(&at_limit, &pred, false));
        assert!(!course_matches_step_scoped_predicate(&over_limit, &pred, false));
        assert!(!course_matches_step_scoped_predicate(
            &at_limit,
            &StepScopedPredicate {
                required_traits_mask: 0x0003,
                ..pred
            },
            false
        ));
    }

    #[test]
    fn cnn36_cbam_zero_threshold_and_coa_exponent_gate() {
        // Steel below 50 t is exempt; exactly 50 t and above need a report.
        let steel_49500 = ComplianceMeta {
            category: "steel".to_string(),
            mass_kg: 49_500.0,
            has_verified_report: false,
            cfu_exp10: 3,
        };
        let steel_50000 = ComplianceMeta {
            category: "steel".to_string(),
            mass_kg: 50_000.0,
            has_verified_report: false,
            cfu_exp10: 3,
        };
        assert!(steel_49500.clean_approval());
        assert!(!steel_50000.clean_approval());
        assert!(ComplianceMeta {
            has_verified_report: true,
            ..steel_50000.clone()
        }
        .clean_approval());

        // Hydrogen/electricity have a zero-kg threshold: 500 kg without a
        // report is rejected (the old draft incorrectly exempted it).
        for category in ["hydrogen", "electricity"] {
            let no_report = ComplianceMeta {
                category: category.to_string(),
                mass_kg: 500.0,
                has_verified_report: false,
                cfu_exp10: 3,
            };
            assert!(!no_report.clean_approval(), "{category}");
            let with_report = ComplianceMeta {
                has_verified_report: true,
                ..no_report.clone()
            };
            assert!(with_report.clean_approval(), "{category}");
            let zero_mass = ComplianceMeta {
                mass_kg: 0.0,
                ..no_report
            };
            assert!(zero_mass.clean_approval(), "{category} at zero mass");
        }

        // The microbial gate distinguishes 10^3 from 10^4 CFU/g.
        assert!(ComplianceMeta {
            cfu_exp10: 3,
            ..steel_49500.clone()
        }
        .coa_ok());
        assert!(!ComplianceMeta {
            cfu_exp10: 4,
            ..steel_49500
        }
        .coa_ok());
    }

    #[test]
    fn cnn36_superseded_courses_are_hidden_unless_history_is_requested() {
        let mut hidden = course(vec![step(
            StepTier::Premium,
            StepGesture::KeyConfirm,
            0x0001,
            3_800,
            true,
            Some(steel_49500_clean()),
        )]);
        let pred = strict_predicate();
        hidden.superseded = true;
        hidden.quarantined_by_newer = Some("newer".to_string());
        assert!(!course_matches_step_scoped_predicate(&hidden, &pred, false));
        assert!(course_matches_step_scoped_predicate(&hidden, &pred, true));
    }
}
