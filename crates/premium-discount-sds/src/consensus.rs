//! TeamDebiasedChoiceBook: lineage-deduplicated, inverse-propensity weighted,
//! evaluator-reliability-gated consensus for team distillation labels.

use crate::pool::EvaluatorReliability;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChoiceObservation {
    pub evaluator_id: String,
    pub lineage_id: String,
    pub candidate_id: String,
    /// 1-based display rank.
    pub rank: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TeamChoiceConfig {
    pub omega_min: f64,
    pub max_events_per_evaluator: usize,
    pub min_propensity: f64,
}

impl Default for TeamChoiceConfig {
    fn default() -> Self {
        Self {
            omega_min: 0.25,
            max_events_per_evaluator: 20,
            min_propensity: 0.05,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TeamDebiasedChoiceBook {
    pub config: TeamChoiceConfig,
}

impl Default for TeamDebiasedChoiceBook {
    fn default() -> Self {
        Self {
            config: TeamChoiceConfig::default(),
        }
    }
}

impl TeamDebiasedChoiceBook {
    pub fn new(config: TeamChoiceConfig) -> Self {
        Self { config }
    }

    pub fn exam_propensity(&self, rank: u32) -> f64 {
        let r = rank.max(1) as f64;
        (1.0 / (r + 1.0).log2()).max(self.config.min_propensity)
    }

    /// Returns one score per candidate. Duplicate `(evaluator, lineage, candidate)`
    /// observations count once, and each evaluator contributes at most one normalized
    /// vote mass per candidate.
    pub fn score_consensus(
        &self,
        observations: &[ChoiceObservation],
        reliability: &BTreeMap<String, EvaluatorReliability>,
    ) -> BTreeMap<String, f64> {
        let mut dedup: BTreeMap<(String, String, String), ChoiceObservation> = BTreeMap::new();
        for obs in observations {
            if obs.evaluator_id.is_empty()
                || obs.lineage_id.is_empty()
                || obs.candidate_id.is_empty()
                || obs.rank == 0
            {
                continue;
            }
            let key = (
                obs.evaluator_id.clone(),
                obs.lineage_id.clone(),
                obs.candidate_id.clone(),
            );
            dedup
                .entry(key)
                .and_modify(|existing| existing.rank = existing.rank.min(obs.rank))
                .or_insert_with(|| obs.clone());
        }

        let mut by_evaluator: BTreeMap<String, Vec<ChoiceObservation>> = BTreeMap::new();
        for obs in dedup.into_values() {
            by_evaluator
                .entry(obs.evaluator_id.clone())
                .or_default()
                .push(obs);
        }

        let mut scores: BTreeMap<String, f64> = BTreeMap::new();
        for (evaluator, mut events) in by_evaluator {
            let weight = reliability
                .get(&evaluator)
                .copied()
                .unwrap_or(EvaluatorReliability {
                    correct: 0,
                    total: 0,
                })
                .log_odds_weight();
            if !weight.is_finite() || weight < self.config.omega_min {
                continue;
            }
            events.sort_by(|a, b| {
                (&a.lineage_id, &a.candidate_id, a.rank).cmp(&(
                    &b.lineage_id,
                    &b.candidate_id,
                    b.rank,
                ))
            });
            events.truncate(self.config.max_events_per_evaluator);

            let mut per_candidate: BTreeMap<String, (f64, usize)> = BTreeMap::new();
            for event in events {
                let inv_propensity = 1.0 / self.exam_propensity(event.rank);
                let entry = per_candidate.entry(event.candidate_id).or_insert((0.0, 0));
                entry.0 += inv_propensity;
                entry.1 += 1;
            }
            for (candidate, (sum, n)) in per_candidate {
                if n > 0 {
                    *scores.entry(candidate).or_insert(0.0) += weight * sum / n as f64;
                }
            }
        }
        scores
    }

    pub fn winning_candidate(
        &self,
        observations: &[ChoiceObservation],
        reliability: &BTreeMap<String, EvaluatorReliability>,
    ) -> Option<String> {
        let scores = self.score_consensus(observations, reliability);
        let mut best: Option<(String, f64)> = None;
        for (candidate, score) in scores {
            if best
                .as_ref()
                .is_none_or(|(_, best_score)| score > *best_score)
            {
                best = Some((candidate, score));
            }
        }
        best.map(|(candidate, _)| candidate)
    }

    pub fn contributing_evaluators(
        &self,
        observations: &[ChoiceObservation],
        reliability: &BTreeMap<String, EvaluatorReliability>,
    ) -> BTreeSet<String> {
        observations
            .iter()
            .filter_map(|obs| {
                let weight = reliability.get(&obs.evaluator_id)?.log_odds_weight();
                (weight >= self.config.omega_min).then(|| obs.evaluator_id.clone())
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn obs(evaluator: &str, lineage: &str, candidate: &str, rank: u32) -> ChoiceObservation {
        ChoiceObservation {
            evaluator_id: evaluator.into(),
            lineage_id: lineage.into(),
            candidate_id: candidate.into(),
            rank,
        }
    }

    fn reliability(entries: &[(&str, u64, u64)]) -> BTreeMap<String, EvaluatorReliability> {
        entries
            .iter()
            .map(|(id, correct, total)| {
                (
                    (*id).into(),
                    EvaluatorReliability {
                        correct: *correct,
                        total: *total,
                    },
                )
            })
            .collect()
    }

    #[test]
    fn click_farm_variants_collapse_and_low_reliability_is_excluded() {
        let book = TeamDebiasedChoiceBook::default();
        let mut observations = Vec::new();
        let mut rel = Vec::new();
        for i in 0..10 {
            let id = format!("analyst{i}");
            rel.push((Box::leak(id.clone().into_boxed_str()) as &str, 90, 100));
            observations.push(obs(&id, "lineage-a", "true-alpha", 4));
        }
        for i in 0..300 {
            observations.push(obs("click-farm", &format!("variant-{i}"), "decoy", 1));
        }
        let reliability = reliability(&rel);
        let scores = book.score_consensus(&observations, &reliability);
        assert!(!scores.contains_key("decoy"));
        assert_eq!(
            book.winning_candidate(&observations, &reliability)
                .as_deref(),
            Some("true-alpha")
        );
        assert_eq!(book.contributing_evaluators(&observations, &reliability).len(), 10);
    }

    #[test]
    fn duplicate_lineage_votes_count_once_per_evaluator() {
        let book = TeamDebiasedChoiceBook::default();
        let reliability = reliability(&[("a", 90, 100), ("b", 88, 100)]);
        let observations = vec![
            obs("a", "same-lineage", "x", 2),
            obs("a", "same-lineage", "x", 1),
            obs("b", "same-lineage", "x", 3),
        ];
        let scores = book.score_consensus(&observations, &reliability);
        let one = book.score_consensus(&observations[..1], &reliability);
        assert!(scores["x"] > one["x"]);
        assert!(scores["x"] < 3.0 * one["x"]);
    }

    #[test]
    fn propensity_decreases_with_rank() {
        let book = TeamDebiasedChoiceBook::default();
        assert!(book.exam_propensity(1) > book.exam_propensity(4));
        assert!(book.exam_propensity(4) > book.exam_propensity(10));
    }
}