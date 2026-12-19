//! Cross-domain checkpoint/course value types shared by Tier 0 and Tier 2-A.
//!
//! These types carry no model runtime, storage, or network dependency. Product-specific
//! extraction of the five meta-domains lives above Tier 0; this module only fixes the
//! value-level contract so native, wasm, and offline trainers can exchange the same data.

use serde::{Deserialize, Deserializer, Serialize, Serializer};

mod f32_array_256 {
    use super::*;

    pub fn serialize<S: Serializer>(value: &[f32; 256], serializer: S) -> Result<S::Ok, S::Error> {
        value.as_slice().serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<[f32; 256], D::Error> {
        let values = Vec::<f32>::deserialize(deserializer)?;
        values
            .try_into()
            .map_err(|v: Vec<f32>| serde::de::Error::invalid_length(v.len(), &"256 f32 values"))
    }
}

/// Five observation/transition domains used by the meta-course contracts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetaDomainKind {
    WebDocument,
    NonDomCanvas,
    DesktopUia,
    PixelEmbodied,
    AccessibilityPrivacy,
}

impl MetaDomainKind {
    pub const ALL: [MetaDomainKind; 5] = [
        Self::WebDocument,
        Self::NonDomCanvas,
        Self::DesktopUia,
        Self::PixelEmbodied,
        Self::AccessibilityPrivacy,
    ];

    pub const fn index(self) -> usize {
        match self {
            Self::WebDocument => 0,
            Self::NonDomCanvas => 1,
            Self::DesktopUia => 2,
            Self::PixelEmbodied => 3,
            Self::AccessibilityPrivacy => 4,
        }
    }

    pub const fn from_index(index: usize) -> Option<Self> {
        match index {
            0 => Some(Self::WebDocument),
            1 => Some(Self::NonDomCanvas),
            2 => Some(Self::DesktopUia),
            3 => Some(Self::PixelEmbodied),
            4 => Some(Self::AccessibilityPrivacy),
            _ => None,
        }
    }
}

/// Causal/environment scope that must agree before two checkpoints may be merged.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct EpochScopeToken {
    pub domain: Option<MetaDomainKind>,
    pub privacy_locked: bool,
    /// 0 = production, 1 = staging, 2 = development/test.
    pub env_tier: u8,
    pub dag_epoch: u32,
    pub puzzle_substate: u32,
    pub ruleset: u16,
}

impl EpochScopeToken {
    /// Hard compatibility gate used by checkpoint matching. Domain is checked separately
    /// by the cross-domain bridge, so it is intentionally not part of this mask.
    pub fn compatible_with(self, other: Self) -> bool {
        !self.privacy_locked
            && !other.privacy_locked
            && self.env_tier == other.env_tier
            && self.dag_epoch == other.dag_epoch
            && self.puzzle_substate == other.puzzle_substate
            && self.ruleset == other.ruleset
    }
}

/// Active 4-slot observation mask: V(isual), S(tructure), X(text), T(emporal).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SlotPresence {
    pub v: bool,
    pub s: bool,
    pub x: bool,
    pub t: bool,
}

impl SlotPresence {
    pub const ALL: Self = Self {
        v: true,
        s: true,
        x: true,
        t: true,
    };

    pub const fn active_count(self) -> usize {
        self.v as usize + self.s as usize + self.x as usize + self.t as usize
    }

    /// Keeps the concatenated projection energy comparable when one or more slots are absent.
    pub fn energy_scale(self) -> f32 {
        4.0 / self.active_count().max(1) as f32
    }
}

/// Model-free checkpoint descriptor. `mrl_vec` is the MCDH 256d prefix; the 64d and
/// 768d shells are stored by their owning runtime/vector store.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetaCheckpointDescriptor {
    pub raw_hash: String,
    pub domain: MetaDomainKind,
    pub epoch: EpochScopeToken,
    #[serde(with = "f32_array_256")]
    pub mrl_vec: [f32; 256],
    pub privacy_locked: bool,
}

impl MetaCheckpointDescriptor {
    pub fn new(
        raw_hash: impl Into<String>,
        domain: MetaDomainKind,
        epoch: EpochScopeToken,
        mrl_vec: [f32; 256],
        privacy_locked: bool,
    ) -> Self {
        Self {
            raw_hash: raw_hash.into(),
            domain,
            epoch: EpochScopeToken {
                domain: Some(domain),
                ..epoch
            },
            mrl_vec,
            privacy_locked,
        }
    }

    pub fn scope_compatible(&self, other: &Self) -> bool {
        !self.privacy_locked && !other.privacy_locked && self.epoch.compatible_with(other.epoch)
    }
}

/// Cross-domain transition operator. These are semantic labels owned by the host;
/// Tier 0 only persists the discriminant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RouteOpKind {
    ConsultToExecute,
    ParallelCompare,
    ExecuteToConsult,
    AuthInterruptResume,
    AccessibilityRelay,
    /// 역할 간 상차장 배턴 인계 (CN3-05, CN3-86). Tier 0 배턴-DAG 의 인계 연산자 라벨.
    /// MCTH-X 신경망 매니페스트(5 route ops)를 보존하기 위해 임베딩은 relay 슬롯을 공유한다.
    HandoffBaton,
    Isolated,
}

/// L0 bridge decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BridgeDecision {
    Confirmed,
    ProbeOnce,
    Isolated,
}

/// One local-only edge between two single-cc course segments.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MetaBridgeEdge {
    pub from_cc_hash: String,
    pub to_cc_hash: String,
    pub route_op: RouteOpKind,
    pub p_bridge_milli: u16,
    pub active_dt_ms: u32,
    pub frozen_deduct_ms: u32,
}

/// Compact context carried across a domain boundary. The raw course graph never leaves
/// the device; only the fixed-size summary and timing values are retained here.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetaContextCarry {
    #[serde(with = "f32_array_256")]
    pub course_summary: [f32; 256],
    pub route_op: RouteOpKind,
    pub active_dt_ms: u32,
    pub frozen_deduct_ms: u32,
}

/// Local-only meta-course graph. It deliberately has no serde field for a raw URL,
/// account, screenshot, or cross-site upload payload.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MetaCourseChain {
    pub edges: Vec<MetaBridgeEdge>,
    pub carries: Vec<MetaContextCarry>,
}

pub const META_CONTEXT_CAP: usize = 64;

impl MetaCourseChain {
    pub fn push(&mut self, edge: MetaBridgeEdge, carry: MetaContextCarry) {
        if self.edges.len() == META_CONTEXT_CAP {
            self.edges.remove(0);
            if !self.carries.is_empty() {
                self.carries.remove(0);
            }
        }
        self.edges.push(edge);
        self.carries.push(carry);
    }

    pub fn is_empty(&self) -> bool {
        self.edges.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn domain_indices_round_trip_and_slots_scale_energy() {
        for (i, d) in MetaDomainKind::ALL.into_iter().enumerate() {
            assert_eq!(d.index(), i);
            assert_eq!(MetaDomainKind::from_index(i), Some(d));
        }
        assert_eq!(MetaDomainKind::from_index(5), None);
        assert_eq!(SlotPresence::ALL.active_count(), 4);
        assert_eq!(SlotPresence::ALL.energy_scale(), 1.0);
        let blind = SlotPresence {
            v: false,
            ..SlotPresence::ALL
        };
        assert_eq!(blind.active_count(), 3);
        assert!((blind.energy_scale() - 4.0 / 3.0).abs() < 1e-6);
    }

    #[test]
    fn handoff_baton_route_op_serde_round_trips() {
        let op = RouteOpKind::HandoffBaton;
        let json = serde_json::to_string(&op).unwrap();
        assert_eq!(json, "\"handoff_baton\"");
        assert_eq!(serde_json::from_str::<RouteOpKind>(&json).unwrap(), op);
    }

    #[test]
    fn scope_gate_blocks_privacy_epoch_ruleset_and_environment_mismatch() {
        let base = EpochScopeToken {
            domain: Some(MetaDomainKind::WebDocument),
            env_tier: 0,
            dag_epoch: 2,
            puzzle_substate: 1,
            ruleset: 3,
            privacy_locked: false,
        };
        assert!(base.compatible_with(base));
        assert!(!base.compatible_with(EpochScopeToken {
            env_tier: 1,
            ..base
        }));
        assert!(!base.compatible_with(EpochScopeToken {
            dag_epoch: 3,
            ..base
        }));
        assert!(!base.compatible_with(EpochScopeToken {
            privacy_locked: true,
            ..base
        }));
    }

    #[test]
    fn descriptor_and_local_chain_serde_round_trip() {
        let d = MetaCheckpointDescriptor::new(
            "0xabc",
            MetaDomainKind::PixelEmbodied,
            EpochScopeToken::default(),
            [0.25; 256],
            false,
        );
        assert_eq!(d.epoch.domain, Some(MetaDomainKind::PixelEmbodied));
        let json = serde_json::to_string(&d).unwrap();
        assert_eq!(
            serde_json::from_str::<MetaCheckpointDescriptor>(&json).unwrap(),
            d
        );

        let mut chain = MetaCourseChain::default();
        chain.push(
            MetaBridgeEdge {
                from_cc_hash: "a".into(),
                to_cc_hash: "b".into(),
                route_op: RouteOpKind::ConsultToExecute,
                p_bridge_milli: 812,
                active_dt_ms: 1_200,
                frozen_deduct_ms: 0,
            },
            MetaContextCarry {
                course_summary: [0.5; 256],
                route_op: RouteOpKind::ConsultToExecute,
                active_dt_ms: 1_200,
                frozen_deduct_ms: 0,
            },
        );
        assert_eq!(chain.edges.len(), 1);
        let back: MetaCourseChain =
            serde_json::from_str(&serde_json::to_string(&chain).unwrap()).unwrap();
        assert_eq!(back, chain);

        for i in 0..(META_CONTEXT_CAP + 5) {
            chain.push(
                MetaBridgeEdge {
                    from_cc_hash: format!("a{i}"),
                    to_cc_hash: format!("b{i}"),
                    route_op: RouteOpKind::ConsultToExecute,
                    p_bridge_milli: 800,
                    active_dt_ms: 1,
                    frozen_deduct_ms: 0,
                },
                MetaContextCarry {
                    course_summary: [0.0; 256],
                    route_op: RouteOpKind::ConsultToExecute,
                    active_dt_ms: 1,
                    frozen_deduct_ms: 0,
                },
            );
        }
        assert_eq!(chain.edges.len(), META_CONTEXT_CAP);
        assert_eq!(chain.edges[0].from_cc_hash, "a5");
    }
}
