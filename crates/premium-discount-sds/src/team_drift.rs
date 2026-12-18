//! Team-level patch-drift detection with a frozen pre-patch baseline.
//!
//! The baseline is never updated by post-patch observations. Events are deduplicated
//! by `(member, event)` and a bounded recent window prevents a short noise burst from
//! becoming a permanent team-wide reflex revocation.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, VecDeque};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TeamDriftBaseline {
    pub mean: f64,
    pub sd: f64,
}

impl TeamDriftBaseline {
    pub fn validate(self) -> Result<(), String> {
        if !self.mean.is_finite() || !self.sd.is_finite() || self.sd <= 0.0 {
            return Err("baseline mean/sd must be finite and sd > 0".into());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TeamDriftConfig {
    pub window_events: usize,
    pub trigger_z: f64,
    pub min_events: usize,
    pub min_distinct_members: usize,
}

impl Default for TeamDriftConfig {
    fn default() -> Self {
        Self {
            window_events: 6,
            trigger_z: 1.5,
            min_events: 6,
            min_distinct_members: 3,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TeamDriftEvidence {
    pub member_hash: String,
    pub event_id: String,
    pub delta_z: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TeamDriftDecision {
    pub event_count: usize,
    pub distinct_members: usize,
    pub drift_z: f64,
    pub revoke_reflex: bool,
}

#[derive(Debug, Clone)]
pub struct TeamDriftWindow {
    baseline: TeamDriftBaseline,
    config: TeamDriftConfig,
    events: VecDeque<TeamDriftEvidence>,
    seen: BTreeSet<(String, String)>,
}

impl TeamDriftWindow {
    pub fn new(baseline: TeamDriftBaseline, config: TeamDriftConfig) -> Result<Self, String> {
        baseline.validate()?;
        if config.window_events == 0 || config.min_events == 0 {
            return Err("window and min_events must be positive".into());
        }
        if config.min_events > config.window_events {
            return Err("min_events cannot exceed window_events".into());
        }
        if !config.trigger_z.is_finite() || config.trigger_z <= 0.0 {
            return Err("trigger_z must be positive and finite".into());
        }
        Ok(Self {
            baseline,
            config,
            events: VecDeque::new(),
            seen: BTreeSet::new(),
        })
    }

    pub fn observe(&mut self, evidence: TeamDriftEvidence) -> bool {
        if evidence.member_hash.is_empty()
            || evidence.event_id.is_empty()
            || !evidence.delta_z.is_finite()
        {
            return false;
        }
        let key = (evidence.member_hash.clone(), evidence.event_id.clone());
        if !self.seen.insert(key) {
            return false;
        }
        self.events.push_back(evidence);
        while self.events.len() > self.config.window_events {
            if let Some(old) = self.events.pop_front() {
                self.seen.remove(&(old.member_hash, old.event_id));
            }
        }
        true
    }

    pub fn clear(&mut self) {
        self.events.clear();
        self.seen.clear();
    }

    pub fn decide(&self) -> TeamDriftDecision {
        let n = self.events.len();
        let distinct_members = self
            .events
            .iter()
            .map(|e| e.member_hash.as_str())
            .collect::<BTreeSet<_>>()
            .len();
        let mean_delta = if n == 0 {
            0.0
        } else {
            self.events.iter().map(|e| e.delta_z).sum::<f64>() / n as f64
        };
        let drift_z = mean_delta * (n as f64).sqrt() / self.baseline.sd;
        let revoke_reflex = n >= self.config.min_events
            && distinct_members >= self.config.min_distinct_members
            && drift_z.is_finite()
            && drift_z >= self.config.trigger_z;
        TeamDriftDecision {
            event_count: n,
            distinct_members,
            drift_z,
            revoke_reflex,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn evidence(member: &str, event: &str, delta_z: f64) -> TeamDriftEvidence {
        TeamDriftEvidence {
            member_hash: member.into(),
            event_id: event.into(),
            delta_z,
        }
    }

    #[test]
    fn six_independent_patch_frictions_trigger_team_revocation() {
        let mut window = TeamDriftWindow::new(
            TeamDriftBaseline { mean: 0.0, sd: 1.0 },
            TeamDriftConfig::default(),
        )
        .unwrap();
        for i in 0..6 {
            assert!(window.observe(evidence(&format!("m{}", i % 3), &format!("e{i}"), 0.65)));
        }
        let decision = window.decide();
        assert_eq!(decision.event_count, 6);
        assert_eq!(decision.distinct_members, 3);
        assert!((decision.drift_z - 0.65 * 6f64.sqrt()).abs() < 1e-12);
        assert!(decision.revoke_reflex);
    }

    #[test]
    fn duplicate_events_and_single_member_bursts_do_not_trigger() {
        let mut window = TeamDriftWindow::new(
            TeamDriftBaseline { mean: 0.0, sd: 1.0 },
            TeamDriftConfig::default(),
        )
        .unwrap();
        for i in 0..6 {
            window.observe(evidence("one", &format!("e{i}"), 0.65));
        }
        assert!(!window.decide().revoke_reflex);
        assert!(!window.observe(evidence("one", "e5", 0.65)));
        assert_eq!(window.decide().event_count, 6);
    }

    #[test]
    fn transient_noise_falls_out_of_the_window() {
        let mut window = TeamDriftWindow::new(
            TeamDriftBaseline { mean: 0.0, sd: 1.0 },
            TeamDriftConfig::default(),
        )
        .unwrap();
        for i in 0..2 {
            window.observe(evidence(&format!("m{i}"), &format!("noise{i}"), 2.0));
        }
        for i in 0..6 {
            window.observe(evidence(&format!("m{i}"), &format!("clean{i}"), 0.0));
        }
        let decision = window.decide();
        assert_eq!(decision.event_count, 6);
        assert_eq!(decision.drift_z, 0.0);
        assert!(!decision.revoke_reflex);
    }
}