//! Cross-domain L0 bridge gate, route-op mapping, and first-cause attribution.
//!
//! The gate is pure f64 arithmetic. It never sees raw URLs, screenshots, or account
//! identifiers; the caller supplies hashes, scope tokens, and model-produced scores.

use premium_discount_schema::{BridgeDecision, EpochScopeToken, MetaDomainKind, RouteOpKind};
use serde::{Deserialize, Serialize};

use crate::det_math::{det_exp_f64, det_powf_f64};
use crate::knots_f64::{default_cross_domain_knots, CrossDomainKnots};
use crate::stats::{adaptive_half_life_ms, DRIFT_HALF_LIFE_GAMMA, DRIFT_MIN_HALF_LIFE_MS};

pub const EXPOSURE_WINDOW_MS: u32 = 300_000;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BridgeCandidate {
    /// Cosine in the MCDH 64d domain-invariant shell.
    pub cosine_64: f64,
    /// Centered cosine against the MCTH-predicted 256d entry vector.
    pub centered_cosine_256: f64,
}

impl BridgeCandidate {
    pub fn raw_score(self) -> f64 {
        0.45 * self.cosine_64 + 0.55 * self.centered_cosine_256
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BridgeAction {
    InjectContext,
    ShadowProbe,
    Isolated,
    FrozenHold,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BridgeInput {
    pub from_domain: MetaDomainKind,
    pub to_domain: MetaDomainKind,
    pub from_scope: EpochScopeToken,
    pub to_scope: EpochScopeToken,
    pub candidates: Vec<BridgeCandidate>,
    pub relay_key_match: bool,
    pub local_deictic_conflict: bool,
    pub auth_interrupt: bool,
    pub accessibility_relay: bool,
    pub active_dt_ms: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BridgeOutcome {
    pub decision: BridgeDecision,
    pub action: BridgeAction,
    pub route_op: RouteOpKind,
    pub p_bridge: f64,
    pub raw_score: f64,
    pub frozen_ms: u32,
}

pub fn route_op_for(
    from: MetaDomainKind,
    to: MetaDomainKind,
    auth_interrupt: bool,
    accessibility_relay: bool,
) -> RouteOpKind {
    if auth_interrupt {
        return RouteOpKind::AuthInterruptResume;
    }
    if accessibility_relay || to == MetaDomainKind::AccessibilityPrivacy {
        return RouteOpKind::AccessibilityRelay;
    }
    match (from, to) {
        (MetaDomainKind::WebDocument, MetaDomainKind::NonDomCanvas)
        | (MetaDomainKind::NonDomCanvas, MetaDomainKind::PixelEmbodied) => {
            RouteOpKind::ParallelCompare
        }
        (MetaDomainKind::DesktopUia, MetaDomainKind::WebDocument)
        | (MetaDomainKind::NonDomCanvas, MetaDomainKind::WebDocument) => {
            RouteOpKind::ExecuteToConsult
        }
        _ => RouteOpKind::ConsultToExecute,
    }
}

#[derive(Debug, Clone)]
pub struct L0BridgeGate {
    pub knots: CrossDomainKnots,
    pub exposure_window_ms: u32,
}

impl Default for L0BridgeGate {
    fn default() -> Self {
        Self {
            knots: default_cross_domain_knots(),
            exposure_window_ms: EXPOSURE_WINDOW_MS,
        }
    }
}

impl L0BridgeGate {
    pub fn new(knots: CrossDomainKnots) -> Self {
        Self {
            knots,
            exposure_window_ms: EXPOSURE_WINDOW_MS,
        }
    }

    pub fn evaluate(&self, input: &BridgeInput) -> BridgeOutcome {
        let route_op = route_op_for(
            input.from_domain,
            input.to_domain,
            input.auth_interrupt,
            input.accessibility_relay,
        );
        let raw = input
            .candidates
            .iter()
            .map(|c| c.raw_score())
            .fold(f64::NEG_INFINITY, f64::max);
        let raw = if raw.is_finite() { raw } else { -0.5 };
        let p = self
            .knots
            .calibrate(input.from_domain.index(), input.to_domain.index(), raw)
            .clamp(0.0, 1.0);
        // DAG/puzzle counters are domain-local and must not block a cross-domain bridge.
        // The hard cross-domain scope is privacy, ruleset, environment, and domain identity.
        let hard_scope_mismatch = input.from_scope.env_tier != input.to_scope.env_tier
            || input.from_scope.ruleset != input.to_scope.ruleset
            || input.from_scope.domain != Some(input.from_domain)
            || input.to_scope.domain != Some(input.to_domain);
        if input.to_scope.privacy_locked || input.from_scope.privacy_locked {
            return BridgeOutcome {
                decision: BridgeDecision::Isolated,
                action: if input.auth_interrupt {
                    BridgeAction::FrozenHold
                } else {
                    BridgeAction::Isolated
                },
                route_op,
                p_bridge: 0.0,
                raw_score: raw,
                frozen_ms: if input.auth_interrupt {
                    input.active_dt_ms
                } else {
                    0
                },
            };
        }
        if hard_scope_mismatch || input.active_dt_ms > self.exposure_window_ms {
            return BridgeOutcome {
                decision: BridgeDecision::Isolated,
                action: BridgeAction::Isolated,
                route_op,
                p_bridge: 0.0,
                raw_score: raw,
                frozen_ms: 0,
            };
        }
        if input.local_deictic_conflict {
            return BridgeOutcome {
                decision: BridgeDecision::Isolated,
                action: BridgeAction::Isolated,
                route_op,
                p_bridge: p.min(0.25),
                raw_score: raw,
                frozen_ms: 0,
            };
        }
        if p >= 0.80 || (input.relay_key_match && p >= 0.55) {
            BridgeOutcome {
                decision: BridgeDecision::Confirmed,
                action: BridgeAction::InjectContext,
                route_op,
                p_bridge: p,
                raw_score: raw,
                frozen_ms: 0,
            }
        } else if p >= 0.50 {
            BridgeOutcome {
                decision: BridgeDecision::ProbeOnce,
                action: BridgeAction::ShadowProbe,
                route_op,
                p_bridge: p,
                raw_score: raw,
                frozen_ms: 0,
            }
        } else {
            BridgeOutcome {
                decision: BridgeDecision::Isolated,
                action: BridgeAction::Isolated,
                route_op,
                p_bridge: p,
                raw_score: raw,
                frozen_ms: 0,
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RootCauseInput {
    /// Seconds from entering the downstream domain until the failure.
    pub tau_seconds: f64,
    /// Milliseconds since the bridge was confirmed.
    pub bridge_elapsed_ms: u64,
    /// Rage-click, menu bounce, shop underflow, or other local manipulation fault.
    pub kinematic_fault: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RootCauseCredit {
    pub eta_up: f64,
    pub upstream_credit: f64,
    pub downstream_residual: f64,
}

pub fn attribute_root_cause(input: RootCauseInput) -> RootCauseCredit {
    if input.kinematic_fault {
        return RootCauseCredit {
            eta_up: 0.0,
            upstream_credit: 0.0,
            downstream_residual: 0.0,
        };
    }
    let tau = input.tau_seconds.max(0.0);
    let sigmoid = 1.0 / (1.0 + det_exp_f64(-(tau - 8.0) / 3.0));
    let decay = det_powf_f64(2.0, -(input.bridge_elapsed_ms as f64) / EXPOSURE_WINDOW_MS as f64);
    let eta = (sigmoid * decay).clamp(0.0, 1.0);
    RootCauseCredit {
        eta_up: eta,
        upstream_credit: -eta,
        downstream_residual: (0.15 * (1.0 - eta)).max(0.0),
    }
}

pub fn active_after_frozen_ms(active_ms: u32, frozen_ms: u32) -> u32 {
    active_ms.saturating_sub(frozen_ms)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PatchDriftDecision {
    pub revoke_reflex: bool,
    pub effective_half_life_ms: f64,
}

/// Applies the currently verified adaptive half-life rule. The XSD draft's
/// `14/(1+0.45*z)` is intentionally not used: it compresses before the trigger.
pub fn evaluate_patch_drift(drift_z: f64) -> PatchDriftDecision {
    const DAY_MS: f64 = 86_400_000.0;
    let base = 14.0 * DAY_MS;
    PatchDriftDecision {
        revoke_reflex: drift_z.is_finite() && drift_z.abs() >= 1.5,
        effective_half_life_ms: adaptive_half_life_ms(
            base,
            drift_z,
            DRIFT_HALF_LIFE_GAMMA,
            DRIFT_MIN_HALF_LIFE_MS,
        ),
    }
}

#[cfg(test)]
mod patch_tests {
    use super::*;

    #[test]
    fn patch_drift_revokes_and_matches_verified_half_life_formula() {
        let day = 86_400_000.0;
        let calm = evaluate_patch_drift(0.0);
        assert!(!calm.revoke_reflex);
        assert_eq!(calm.effective_half_life_ms, 14.0 * day);
        let drift = evaluate_patch_drift(2.4);
        assert!(drift.revoke_reflex);
        assert!((drift.effective_half_life_ms - 14.0 * day / 2.08).abs() < 1e-6);
        assert!((drift.effective_half_life_ms - 6.730769 * day).abs() < 1e-3 * day);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scope(domain: MetaDomainKind) -> EpochScopeToken {
        EpochScopeToken {
            domain: Some(domain),
            env_tier: 0,
            dag_epoch: 1,
            puzzle_substate: 0,
            ruleset: 3,
            privacy_locked: false,
        }
    }

    fn input(from: MetaDomainKind, to: MetaDomainKind, raw: f64) -> BridgeInput {
        BridgeInput {
            from_domain: from,
            to_domain: to,
            from_scope: scope(from),
            to_scope: scope(to),
            candidates: vec![BridgeCandidate {
                cosine_64: raw,
                centered_cosine_256: raw,
            }],
            relay_key_match: false,
            local_deictic_conflict: false,
            auth_interrupt: false,
            accessibility_relay: false,
            active_dt_ms: 1_000,
        }
    }

    #[test]
    fn bridge_has_confirmed_probe_and_isolated_bands() {
        let gate = L0BridgeGate::default();
        let confirmed = gate.evaluate(&input(
            MetaDomainKind::WebDocument,
            MetaDomainKind::PixelEmbodied,
            0.4,
        ));
        assert_eq!(confirmed.decision, BridgeDecision::Confirmed);
        assert_eq!(confirmed.action, BridgeAction::InjectContext);

        let probe = gate.evaluate(&input(
            MetaDomainKind::WebDocument,
            MetaDomainKind::NonDomCanvas,
            0.15,
        ));
        assert_eq!(probe.decision, BridgeDecision::ProbeOnce);
        assert_eq!(probe.action, BridgeAction::ShadowProbe);

        let isolated = gate.evaluate(&input(
            MetaDomainKind::WebDocument,
            MetaDomainKind::DesktopUia,
            -0.2,
        ));
        assert_eq!(isolated.decision, BridgeDecision::Isolated);
    }

    #[test]
    fn privacy_ruleset_environment_and_deictic_conflicts_are_hard_gates() {
        let gate = L0BridgeGate::default();
        let mut auth = input(
            MetaDomainKind::WebDocument,
            MetaDomainKind::AccessibilityPrivacy,
            0.9,
        );
        auth.to_scope.privacy_locked = true;
        auth.auth_interrupt = true;
        let frozen = gate.evaluate(&auth);
        assert_eq!(frozen.action, BridgeAction::FrozenHold);
        assert_eq!(frozen.route_op, RouteOpKind::AuthInterruptResume);

        let mut env = input(MetaDomainKind::WebDocument, MetaDomainKind::DesktopUia, 0.9);
        env.to_scope.env_tier = 1;
        assert_eq!(gate.evaluate(&env).decision, BridgeDecision::Isolated);

        let mut deictic = input(MetaDomainKind::WebDocument, MetaDomainKind::DesktopUia, 0.9);
        deictic.local_deictic_conflict = true;
        let out = gate.evaluate(&deictic);
        assert_eq!(out.decision, BridgeDecision::Isolated);
        assert!(out.p_bridge <= 0.25);
    }

    #[test]
    fn cross_domain_bridge_ignores_domain_local_epoch_counters() {
        let gate = L0BridgeGate::default();
        let mut input = input(
            MetaDomainKind::WebDocument,
            MetaDomainKind::PixelEmbodied,
            0.4,
        );
        input.to_scope.dag_epoch = 99;
        input.to_scope.puzzle_substate = 7;
        assert_eq!(gate.evaluate(&input).decision, BridgeDecision::Confirmed);
        input.to_scope.ruleset = 9;
        assert_eq!(gate.evaluate(&input).decision, BridgeDecision::Isolated);
    }

    #[test]
    fn local_kinematic_fault_never_blames_upstream_guide() {
        let local = attribute_root_cause(RootCauseInput {
            tau_seconds: 1.0,
            bridge_elapsed_ms: 500,
            kinematic_fault: true,
        });
        assert_eq!(local.eta_up, 0.0);
        assert_eq!(local.upstream_credit, 0.0);

        let upstream = attribute_root_cause(RootCauseInput {
            tau_seconds: 45.0,
            bridge_elapsed_ms: 45_000,
            kinematic_fault: false,
        });
        assert!(
            upstream.eta_up > 0.85 && upstream.eta_up < 0.95,
            "{upstream:?}"
        );
        assert!(upstream.upstream_credit < 0.0);
        assert!(upstream.downstream_residual < 0.02);
    }

    #[test]
    fn frozen_time_is_subtracted_once() {
        assert_eq!(active_after_frozen_ms(65_000, 25_000), 40_000);
        assert_eq!(active_after_frozen_ms(10_000, 25_000), 0);
    }
}
