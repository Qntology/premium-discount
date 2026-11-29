//! L0 dimension gate: settle what kind of surface is in front of the user before any heavy perception runs.
//!
//! A surface whose dimension is fixed by ownership (a document format, a route, a loaded scene) is confirmed at once and
//! never probed. A GPU-accelerated window whose accessibility tree disagrees with its pixels gets exactly one light
//! probe, which settles flat, planar (a tilted plate or label in space) or truly three-dimensional. When the dimension
//! changes mid-task, the exploration before the switch is exempt from friction and only the key context carries over;
//! physical-plane holds are never part of the switch (they keep running underneath it).
//!
//! The host decides formats and routes (louis-vision `lv-router`) and runs the probe (`lv-planar`, `lv-spatial`);
//! this module holds the shared types and the bookkeeping. Model-free, `wasm32-unknown-unknown` clean.

use serde::{Deserialize, Serialize};

use crate::chain::ContextCarryMask;

/// Dimension of the surface the user is working on
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SurfaceDimension {
    /// A document or a static accessible screen
    #[default]
    #[serde(rename = "fixed_2d")]
    Fixed2D,
    /// A GPU-rendered surface without parallax or perspective
    #[serde(rename = "gpu_flat_2d")]
    GpuFlat2D,
    /// A flat target in 3D space (tilted plate, gauge, pouch, monitor quad): one local rectification
    #[serde(rename = "planar_2_5d")]
    Planar2_5D,
    /// A physical world, a WebGL stage, a field depth stream
    #[serde(rename = "true_3d")]
    True3D,
}

/// The gate's verdict at entry
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum DimensionGate {
    /// Decided without a probe
    Confirmed { dim: SurfaceDimension },
    /// One light probe decides; `fallback` holds until it reports
    ProbeRequired { fallback: SurfaceDimension },
}

/// What the host knows at entry
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DimensionSignals {
    /// A dimension fixed by ownership (format, route, loaded scene)
    pub declared: Option<SurfaceDimension>,
    /// The focused window renders through a GPU swap chain
    pub gpu_accelerated: bool,
    /// Its accessibility tree and its pixels disagree (controls only one of them shows)
    pub tree_pixel_divergent: bool,
}

/// A declared dimension is confirmed; a GPU window with a tree-pixel divergence needs a probe; a GPU window whose tree
/// agrees is flat; anything else is a fixed 2D screen.
pub fn dimension_gate(s: &DimensionSignals) -> DimensionGate {
    if let Some(dim) = s.declared {
        return DimensionGate::Confirmed { dim };
    }
    match (s.gpu_accelerated, s.tree_pixel_divergent) {
        (true, true) => DimensionGate::ProbeRequired { fallback: SurfaceDimension::GpuFlat2D },
        (true, false) => DimensionGate::Confirmed { dim: SurfaceDimension::GpuFlat2D },
        (false, _) => DimensionGate::Confirmed { dim: SurfaceDimension::Fixed2D },
    }
}

/// Why a probe result was refused
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum L0Error {
    /// The gate confirmed the dimension: probing it is wasted perception
    ProbeNotRequired,
    /// The single probe was already spent on this entry
    ProbeAlreadySpent,
}

/// One surface entry: the gate, the probe budget (one), the current dimension
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct L0Entry {
    pub gate: DimensionGate,
    pub probes_used: u8,
    pub dim: SurfaceDimension,
}

impl L0Entry {
    pub fn enter(signals: &DimensionSignals) -> L0Entry {
        let gate = dimension_gate(signals);
        let dim = match gate {
            DimensionGate::Confirmed { dim } => dim,
            DimensionGate::ProbeRequired { fallback } => fallback,
        };
        L0Entry { gate, probes_used: 0, dim }
    }

    /// The probe asked for at entry has not run yet
    pub fn awaiting_probe(&self) -> bool {
        matches!(self.gate, DimensionGate::ProbeRequired { .. }) && self.probes_used == 0
    }

    /// Takes the single probe's verdict
    pub fn accept_probe(&mut self, seen: SurfaceDimension) -> Result<SurfaceDimension, L0Error> {
        match self.gate {
            DimensionGate::Confirmed { .. } => Err(L0Error::ProbeNotRequired),
            DimensionGate::ProbeRequired { .. } if self.probes_used > 0 => Err(L0Error::ProbeAlreadySpent),
            DimensionGate::ProbeRequired { .. } => {
                self.probes_used = 1;
                self.dim = seen;
                Ok(seen)
            }
        }
    }
}

/// Context a dimension switch carries: the slot lock, the relay key and the unit scale
pub const SWITCH_CARRY: u16 = ContextCarryMask::SPOKEN_SLOT_LOCK | ContextCarryMask::RELAY_KEY_CARRIED | ContextCarryMask::UNIT_SCALE_CARRIED;
/// Physical-plane holds keep running through any switch
pub const PHYSICAL_PLANE_HOLDS: u16 = ContextCarryMask::ANCHOR_FORCE_HELD;

/// What a switch does to friction and context
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SwitchVerdict {
    pub switched: bool,
    /// The exploration before the switch is not charged as friction
    pub exempt_prior_exploration: bool,
    pub carried: ContextCarryMask,
    /// Context recomputed on the new surface instead of carried
    pub dropped: ContextCarryMask,
}

/// The switch from `prev` to `next` with `held` context: carries [`SWITCH_CARRY`] and [`PHYSICAL_PLANE_HOLDS`] only
pub fn switch_dimension(prev: SurfaceDimension, next: SurfaceDimension, held: ContextCarryMask) -> SwitchVerdict {
    if prev == next {
        return SwitchVerdict { switched: false, exempt_prior_exploration: false, carried: held, dropped: ContextCarryMask::default() };
    }
    let keep = SWITCH_CARRY | PHYSICAL_PLANE_HOLDS;
    SwitchVerdict {
        switched: true,
        exempt_prior_exploration: true,
        carried: ContextCarryMask(held.0 & keep),
        dropped: ContextCarryMask(held.0 & !keep),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn owned_formats_are_confirmed_without_a_probe() {
        let doc = L0Entry::enter(&DimensionSignals { declared: Some(SurfaceDimension::Fixed2D), gpu_accelerated: true, tree_pixel_divergent: true });
        assert_eq!(doc.gate, DimensionGate::Confirmed { dim: SurfaceDimension::Fixed2D });
        let mut scene = L0Entry::enter(&DimensionSignals { declared: Some(SurfaceDimension::True3D), ..Default::default() });
        assert!(!scene.awaiting_probe());
        assert_eq!(scene.accept_probe(SurfaceDimension::Planar2_5D), Err(L0Error::ProbeNotRequired));
        assert_eq!(scene.dim, SurfaceDimension::True3D);
    }

    #[test]
    fn a_divergent_gpu_window_gets_exactly_one_probe() {
        let mut w = L0Entry::enter(&DimensionSignals { declared: None, gpu_accelerated: true, tree_pixel_divergent: true });
        assert_eq!(w.gate, DimensionGate::ProbeRequired { fallback: SurfaceDimension::GpuFlat2D });
        assert!(w.awaiting_probe());
        assert_eq!(w.accept_probe(SurfaceDimension::True3D), Ok(SurfaceDimension::True3D));
        assert_eq!(w.accept_probe(SurfaceDimension::GpuFlat2D), Err(L0Error::ProbeAlreadySpent));
        assert_eq!((w.dim, w.probes_used), (SurfaceDimension::True3D, 1));
        let calm = dimension_gate(&DimensionSignals { declared: None, gpu_accelerated: true, tree_pixel_divergent: false });
        assert_eq!(calm, DimensionGate::Confirmed { dim: SurfaceDimension::GpuFlat2D });
        assert_eq!(dimension_gate(&DimensionSignals::default()), DimensionGate::Confirmed { dim: SurfaceDimension::Fixed2D });
    }

    #[test]
    fn a_switch_exempts_the_exploration_and_carries_key_context_only() {
        let held = ContextCarryMask(SWITCH_CARRY | PHYSICAL_PLANE_HOLDS | ContextCarryMask::AUDIO_GAIN_UNDUCKED);
        let v = switch_dimension(SurfaceDimension::True3D, SurfaceDimension::Planar2_5D, held);
        assert!(v.switched && v.exempt_prior_exploration);
        assert_eq!(v.carried.0, SWITCH_CARRY | PHYSICAL_PLANE_HOLDS);
        assert_eq!(v.dropped.0, ContextCarryMask::AUDIO_GAIN_UNDUCKED);
        let same = switch_dimension(SurfaceDimension::Fixed2D, SurfaceDimension::Fixed2D, held);
        assert!(!same.switched && !same.exempt_prior_exploration);
        assert_eq!(same.carried, held);
        let json = serde_json::to_string(&DimensionGate::ProbeRequired { fallback: SurfaceDimension::GpuFlat2D }).unwrap();
        assert_eq!(json, r#"{"state":"probe_required","fallback":"gpu_flat_2d"}"#);
    }
}
