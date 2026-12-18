//! Hardware evidence envelope for OrgXSD diagnostic and release reports.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HardwareTier {
    Edge1Gb,
    Standard4Gb,
    Companion8Gb,
    Rx6600Wave8Gb,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareMeasurement {
    pub tier: HardwareTier,
    pub measured: bool,
    pub resident_mb: u32,
    pub peak_mb: u32,
    pub update_ms: u32,
    pub swap_events: u32,
}

impl HardwareMeasurement {
    pub fn passes(&self) -> bool {
        if !self.measured || self.swap_events > 0 {
            return false;
        }
        match self.tier {
            HardwareTier::Edge1Gb => self.peak_mb <= 864,
            HardwareTier::Standard4Gb => self.peak_mb <= 3_584,
            HardwareTier::Companion8Gb => self.peak_mb <= 4_096 && self.update_ms <= 6_000,
            HardwareTier::Rx6600Wave8Gb => self.peak_mb <= 7_373,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unmeasured_or_over_budget_profiles_do_not_pass() {
        let mut measurement = HardwareMeasurement {
            tier: HardwareTier::Companion8Gb,
            measured: true,
            resident_mb: 3_635,
            peak_mb: 3_889,
            update_ms: 5_440,
            swap_events: 0,
        };
        assert!(measurement.passes());
        measurement.peak_mb = 4_097;
        assert!(!measurement.passes());
        measurement.peak_mb = 3_889;
        measurement.measured = false;
        assert!(!measurement.passes());
        measurement.measured = true;
        measurement.swap_events = 1;
        assert!(!measurement.passes());
    }
}