//! Funnel-facing adapter for the shared TeamDebiasedChoiceBook.

pub use premium_discount_sds::consensus::{
    ChoiceObservation, TeamChoiceConfig, TeamDebiasedChoiceBook,
};
pub use premium_discount_sds::pool::EvaluatorReliability;

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn funnel_uses_lineage_deduplicated_reliability_weighted_consensus() {
        let book = TeamDebiasedChoiceBook::default();
        let observations = vec![
            ChoiceObservation {
                evaluator_id: "senior".into(),
                lineage_id: "lineage-1".into(),
                candidate_id: "true-target".into(),
                rank: 4,
            },
            ChoiceObservation {
                evaluator_id: "senior".into(),
                lineage_id: "lineage-1".into(),
                candidate_id: "true-target".into(),
                rank: 4,
            },
        ];
        let reliability = BTreeMap::from([(
            "senior".into(),
            EvaluatorReliability {
                correct: 92,
                total: 100,
            },
        )]);
        let scores = book.score_consensus(&observations, &reliability);
        assert_eq!(scores.len(), 1);
        assert!(scores["true-target"] > 0.0);
    }
}