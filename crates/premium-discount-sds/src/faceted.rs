//! Faceted scopes for embodied tracks: morphology × terrain cluster × movement × sensory regime × persona, with a
//! back-off that never mixes what must stay apart.
//!
//! A statistic is read from the narrowest scope with enough observations. The back-off drops the persona, then the
//! sensory regime, then generalises the terrain, then drops the movement, then widens the morphology to its family,
//! and stops there: a legged body and a wheeled one never share a baseline. Terrain generalises only between firm
//! clusters (carpet and granular ground read from hard paving when they have too little of their own); a hazard
//! cluster (ice or oil, deformable ground) never borrows paving statistics, it abstains instead. The mode suffix
//! (`+perf`, `+q8_0`) stays on every level, so perforated and canonical statistics never meet.
//!
//! [`resolve_faceted_moments`] merges one axis along the chain without cloning whole scopes, and
//! [`rescale_stopping_margin_m`] turns a friction a leading body probed into the stopping distance a following body
//! of another morphology needs. Model-free, `wasm32-unknown-unknown` clean.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::moments::Moments;
use crate::stats::{ScopeStat, Welford};

/// Body or device class
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MorphologyClass {
    HumanFoot,
    Quadruped,
    WheelLift,
    #[serde(rename = "wheel_noneck")]
    WheelNoNeck,
    Track,
    #[serde(rename = "desktop_2d")]
    Desktop2D,
    MobileHandheld,
}

/// Morphology families that never share statistics
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MorphologyFamily {
    Legged,
    Wheeled,
    Screen,
}

impl MorphologyClass {
    pub fn family(self) -> MorphologyFamily {
        match self {
            MorphologyClass::HumanFoot | MorphologyClass::Quadruped => MorphologyFamily::Legged,
            MorphologyClass::WheelLift | MorphologyClass::WheelNoNeck | MorphologyClass::Track => MorphologyFamily::Wheeled,
            MorphologyClass::Desktop2D | MorphologyClass::MobileHandheld => MorphologyFamily::Screen,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            MorphologyClass::HumanFoot => "human_foot",
            MorphologyClass::Quadruped => "quadruped",
            MorphologyClass::WheelLift => "wheel_lift",
            MorphologyClass::WheelNoNeck => "wheel_noneck",
            MorphologyClass::Track => "track",
            MorphologyClass::Desktop2D => "desktop_2d",
            MorphologyClass::MobileHandheld => "mobile_handheld",
        }
    }
}

impl MorphologyFamily {
    pub fn as_str(self) -> &'static str {
        match self {
            MorphologyFamily::Legged => "@legged",
            MorphologyFamily::Wheeled => "@wheeled",
            MorphologyFamily::Screen => "@screen",
        }
    }
}

/// Ground grouped by how it behaves under load, not by what it is made of
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TerrainCluster {
    /// Concrete, tile, asphalt: one firm cluster (the safe reference)
    HardPaved,
    Carpet,
    /// Gravel, sand, mulch
    Granular,
    /// Low friction: ice, oil, glycerol
    IceOil,
    /// Support gives way: mud, sponge
    Deformable,
}

impl TerrainCluster {
    pub fn as_str(self) -> &'static str {
        match self {
            TerrainCluster::HardPaved => "hard_paved",
            TerrainCluster::Carpet => "carpet",
            TerrainCluster::Granular => "granular",
            TerrainCluster::IceOil => "ice_oil",
            TerrainCluster::Deformable => "deformable",
        }
    }

    /// Low friction or giving way: never read from paving statistics
    pub fn is_hazard(self) -> bool {
        matches!(self, TerrainCluster::IceOil | TerrainCluster::Deformable)
    }
}

/// Protective movement primitives (and screen panning for the 2D tracks)
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MovementPrimitive {
    SquatProtect,
    HingeAnchor,
    PushSplit,
    PullBlindRear,
    StepProbe,
    LiftTactileProbe,
    PerimeterSweep,
    TwistStepTurn,
    GetUpMultiContact,
    ScreenPanning,
}

impl MovementPrimitive {
    pub fn as_str(self) -> &'static str {
        match self {
            MovementPrimitive::SquatProtect => "squat_protect",
            MovementPrimitive::HingeAnchor => "hinge_anchor",
            MovementPrimitive::PushSplit => "push_split",
            MovementPrimitive::PullBlindRear => "pull_blind_rear",
            MovementPrimitive::StepProbe => "step_probe",
            MovementPrimitive::LiftTactileProbe => "lift_tactile_probe",
            MovementPrimitive::PerimeterSweep => "perimeter_sweep",
            MovementPrimitive::TwistStepTurn => "twist_step_turn",
            MovementPrimitive::GetUpMultiContact => "get_up_multi_contact",
            MovementPrimitive::ScreenPanning => "screen_panning",
        }
    }
}

/// Sensing conditions
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SensoryRegime {
    Nominal,
    LowLightOrGlare,
    BlindTactileOnly,
    OneHandedTremor,
    AudioDucked,
}

impl SensoryRegime {
    pub fn as_str(self) -> &'static str {
        match self {
            SensoryRegime::Nominal => "nominal",
            SensoryRegime::LowLightOrGlare => "low_light_or_glare",
            SensoryRegime::BlindTactileOnly => "blind_tactile_only",
            SensoryRegime::OneHandedTremor => "one_handed_tremor",
            SensoryRegime::AudioDucked => "audio_ducked",
        }
    }
}

/// A faceted scope key (`act|m:human_foot|t:hard_paved|p:step_probe|s:blind_tactile_only|u:P1+perf`)
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FacetedKeyV2 {
    pub track: String,
    pub morph: Option<MorphologyClass>,
    pub terrain: Option<TerrainCluster>,
    pub primitive: Option<MovementPrimitive>,
    pub sensory: Option<SensoryRegime>,
    pub persona: Option<String>,
    /// `""`, `"+perf"`, `"+q8_0"` … kept on every back-off level
    pub mode_suffix: String,
}

fn level(track: &str, morph: &str, terrain: &str, primitive: &str, sensory: &str, persona: &str, suffix: &str) -> String {
    format!("{track}|m:{morph}|t:{terrain}|p:{primitive}|s:{sensory}|u:{persona}{suffix}")
}

impl FacetedKeyV2 {
    /// The canonical key (`*` for an absent axis)
    pub fn encode(&self) -> String {
        level(
            &self.track,
            self.morph.map_or("*", MorphologyClass::as_str),
            self.terrain.map_or("*", TerrainCluster::as_str),
            self.primitive.map_or("*", MovementPrimitive::as_str),
            self.sensory.map_or("*", SensoryRegime::as_str),
            self.persona.as_deref().unwrap_or("*"),
            &self.mode_suffix,
        )
    }

    /// The back-off levels, narrowest first (see the module documentation for the order and the walls)
    pub fn backoff_chain(&self) -> Vec<String> {
        let morph = self.morph.map_or("*", MorphologyClass::as_str);
        let family = self.morph.map_or("*", |m| m.family().as_str());
        let terrain = self.terrain.map_or("*", TerrainCluster::as_str);
        let primitive = self.primitive.map_or("*", MovementPrimitive::as_str);
        let sensory = self.sensory.map_or("*", SensoryRegime::as_str);
        let persona = self.persona.as_deref().unwrap_or("*");
        let sfx = self.mode_suffix.as_str();
        let t = self.track.as_str();
        let mut chain = vec![
            level(t, morph, terrain, primitive, sensory, persona, sfx),
            level(t, morph, terrain, primitive, sensory, "*", sfx),
            level(t, morph, terrain, primitive, "*", "*", sfx),
        ];
        match self.terrain {
            // a hazard cluster stops at its own terrain level: no paving statistics, no pooled ground
            Some(c) if c.is_hazard() => {
                chain.push(level(t, morph, terrain, "*", "*", "*", sfx));
                chain.push(level(t, family, terrain, "*", "*", "*", sfx));
            }
            Some(TerrainCluster::HardPaved) | None => {
                chain.push(level(t, morph, terrain, "*", "*", "*", sfx));
                chain.push(level(t, family, terrain, "*", "*", "*", sfx));
            }
            Some(_) => {
                let paved = TerrainCluster::HardPaved.as_str();
                chain.push(level(t, morph, paved, primitive, "*", "*", sfx));
                chain.push(level(t, morph, terrain, "*", "*", "*", sfx));
                chain.push(level(t, morph, paved, "*", "*", "*", sfx));
                chain.push(level(t, family, paved, "*", "*", "*", sfx));
            }
        }
        chain.dedup();
        chain
    }
}

/// Reads `axis` along `key`'s back-off chain from the stored base and this run, merging only that axis, and returns
/// the first level with at least `min_obs` observations (None: every level is short, so the caller abstains)
pub fn resolve_faceted_moments(
    base: &HashMap<String, ScopeStat>,
    run: &HashMap<String, ScopeStat>,
    key: &FacetedKeyV2,
    axis: &str,
    min_obs: u64,
) -> Option<(String, Moments)> {
    for lvl in key.backoff_chain() {
        let mut w = Welford::default();
        for side in [base, run] {
            if let Some(entry) = side.get(&lvl).and_then(|s| s.baseline.get(axis)) {
                w.merge(entry, 0);
            }
        }
        if w.n >= min_obs.max(1) {
            return Some((lvl, w.moments()));
        }
    }
    None
}

/// Reaction time and usable share of the probed friction when braking, per morphology
fn brake_profile(m: MorphologyClass) -> Option<(f32, f32)> {
    match m {
        MorphologyClass::HumanFoot => Some((0.60, 0.80)),
        MorphologyClass::Quadruped => Some((0.05, 0.80)),
        MorphologyClass::WheelLift => Some((0.10, 0.60)),
        MorphologyClass::WheelNoNeck => Some((0.10, 0.50)),
        MorphologyClass::Track => Some((0.15, 0.70)),
        MorphologyClass::Desktop2D | MorphologyClass::MobileHandheld => None,
    }
}

/// Extra margin when the friction was probed by another morphology family
pub const CROSS_FAMILY_MARGIN: f32 = 1.10;

/// Stopping distance (m) a `target` body needs at `speed_mps` on ground whose friction `source` probed:
/// `v · t_react + v² / (2 · μ_probed · utilisation · g)`, ×[`CROSS_FAMILY_MARGIN`] across families. A screen target
/// needs none (0); an unknown or non-positive friction needs an unbounded margin (`f32::INFINITY`).
pub fn rescale_stopping_margin_m(source: MorphologyClass, target: MorphologyClass, probed_acof: f32, speed_mps: f32) -> f32 {
    let Some((t_react, utilisation)) = brake_profile(target) else {
        return 0.0;
    };
    let v = if speed_mps.is_finite() { speed_mps.max(0.0) } else { return f32::INFINITY };
    if v == 0.0 {
        return 0.0;
    }
    if !probed_acof.is_finite() || probed_acof <= 0.0 {
        return f32::INFINITY;
    }
    let d = v * t_react + v * v / (2.0 * probed_acof * utilisation * 9.806_65);
    if source.family() != target.family() {
        d * CROSS_FAMILY_MARGIN
    } else {
        d
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(m: MorphologyClass, t: TerrainCluster) -> FacetedKeyV2 {
        FacetedKeyV2 {
            track: "act".into(),
            morph: Some(m),
            terrain: Some(t),
            primitive: Some(MovementPrimitive::StepProbe),
            sensory: Some(SensoryRegime::BlindTactileOnly),
            persona: Some("P1".into()),
            mode_suffix: "+perf".into(),
        }
    }

    #[test]
    fn keys_encode_every_axis_and_keep_the_mode_suffix_on_every_level() {
        let k = key(MorphologyClass::HumanFoot, TerrainCluster::Carpet);
        assert_eq!(k.encode(), "act|m:human_foot|t:carpet|p:step_probe|s:blind_tactile_only|u:P1+perf");
        let chain = k.backoff_chain();
        assert_eq!(chain[0], k.encode());
        assert!(chain.iter().all(|l| l.ends_with("+perf")), "{chain:?}");
        assert!(chain.contains(&"act|m:human_foot|t:hard_paved|p:step_probe|s:*|u:*+perf".to_string()));
        assert_eq!(chain.last().unwrap(), "act|m:@legged|t:hard_paved|p:*|s:*|u:*+perf");
        assert_eq!(FacetedKeyV2 { track: "act".into(), ..Default::default() }.encode(), "act|m:*|t:*|p:*|s:*|u:*");
    }

    #[test]
    fn legged_and_wheeled_never_share_and_hazard_ground_never_borrows_paving() {
        let legs = key(MorphologyClass::HumanFoot, TerrainCluster::IceOil).backoff_chain();
        let wheels = key(MorphologyClass::WheelNoNeck, TerrainCluster::IceOil).backoff_chain();
        assert!(legs.iter().all(|l| !wheels.contains(l)), "{legs:?} vs {wheels:?}");
        assert!(legs.iter().all(|l| l.contains("t:ice_oil")), "{legs:?}");
        assert!(legs.iter().all(|l| !l.contains("m:*") && !l.contains("m:@wheeled")));
    }

    fn stat(axis: &str, values: &[f64]) -> ScopeStat {
        let mut s = ScopeStat::default();
        let w = s.baseline.entry(axis.to_string()).or_default();
        for v in values {
            w.push(*v, 0);
        }
        s
    }

    #[test]
    fn one_axis_resolves_at_the_first_level_with_enough_observations() {
        let k = key(MorphologyClass::HumanFoot, TerrainCluster::Carpet);
        let chain = k.backoff_chain();
        let mut base = HashMap::new();
        base.insert(chain[0].clone(), stat("step_shock", &[12.0, 13.0]));
        base.insert(chain[2].clone(), stat("step_shock", &[14.0, 15.0, 16.0]));
        let mut run = HashMap::new();
        run.insert(chain[2].clone(), stat("step_shock", &[13.0, 14.0]));
        let (lvl, m) = resolve_faceted_moments(&base, &run, &k, "step_shock", 4).unwrap();
        assert_eq!(lvl, chain[2], "base and run merged at the third level");
        assert_eq!(m.n, 5);
        assert!((m.mean - 14.4).abs() < 1e-9);
        assert_eq!(resolve_faceted_moments(&base, &run, &k, "step_shock", 50), None);
        assert_eq!(resolve_faceted_moments(&base, &run, &k, "c_ph", 1), None);
        // a hazard key never reads the paving level a firm key would fall back to
        let paved_level = "act|m:human_foot|t:hard_paved|p:*|s:*|u:*+perf".to_string();
        base.insert(paved_level, stat("step_shock", &[10.0; 40]));
        let ice = key(MorphologyClass::HumanFoot, TerrainCluster::IceOil);
        assert_eq!(resolve_faceted_moments(&base, &HashMap::new(), &ice, "step_shock", 10), None);
        assert!(resolve_faceted_moments(&base, &HashMap::new(), &k, "step_shock", 10).is_some());
    }

    #[test]
    fn serde_names_match_the_scope_key_names() {
        for m in [MorphologyClass::HumanFoot, MorphologyClass::Quadruped, MorphologyClass::WheelLift, MorphologyClass::WheelNoNeck, MorphologyClass::Track,
            MorphologyClass::Desktop2D, MorphologyClass::MobileHandheld] {
            assert_eq!(serde_json::to_value(m).unwrap(), serde_json::Value::String(m.as_str().into()));
        }
        for t in [TerrainCluster::HardPaved, TerrainCluster::Carpet, TerrainCluster::Granular, TerrainCluster::IceOil, TerrainCluster::Deformable] {
            assert_eq!(serde_json::to_value(t).unwrap(), serde_json::Value::String(t.as_str().into()));
        }
        for p in [MovementPrimitive::SquatProtect, MovementPrimitive::GetUpMultiContact, MovementPrimitive::ScreenPanning, MovementPrimitive::PullBlindRear] {
            assert_eq!(serde_json::to_value(p).unwrap(), serde_json::Value::String(p.as_str().into()));
        }
        for r in [SensoryRegime::Nominal, SensoryRegime::LowLightOrGlare, SensoryRegime::BlindTactileOnly, SensoryRegime::OneHandedTremor, SensoryRegime::AudioDucked] {
            assert_eq!(serde_json::to_value(r).unwrap(), serde_json::Value::String(r.as_str().into()));
        }
    }

    #[test]
    fn a_wheeled_follower_needs_more_room_than_the_probing_quadruped() {
        let quad = rescale_stopping_margin_m(MorphologyClass::Quadruped, MorphologyClass::Quadruped, 0.164, 1.2);
        let wheel = rescale_stopping_margin_m(MorphologyClass::Quadruped, MorphologyClass::WheelNoNeck, 0.164, 1.2);
        assert!(wheel > quad * 1.5, "{wheel} vs {quad}");
        let dry = rescale_stopping_margin_m(MorphologyClass::Quadruped, MorphologyClass::WheelNoNeck, 0.60, 1.2);
        assert!(dry < wheel);
        assert!(rescale_stopping_margin_m(MorphologyClass::Quadruped, MorphologyClass::WheelNoNeck, 0.164, 2.0) > wheel);
        assert_eq!(rescale_stopping_margin_m(MorphologyClass::Quadruped, MorphologyClass::WheelNoNeck, f32::NAN, 1.0), f32::INFINITY);
        assert_eq!(rescale_stopping_margin_m(MorphologyClass::Quadruped, MorphologyClass::Desktop2D, 0.2, 1.0), 0.0);
        assert_eq!(rescale_stopping_margin_m(MorphologyClass::HumanFoot, MorphologyClass::WheelLift, 0.5, 0.0), 0.0);
    }
}
