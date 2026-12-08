//! 100% in-memory procedural 6-axis fixture & paired E0-E3 bootstrap verification gate (`PD-LV-04`).
//! Uses zero customer files, zero disk fixtures, and zero holdout seeds.

use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::Result;
use lv_core::siglip2::EpochWatch;
use lv_planar::screen_bridge::zeroize_perspective_quad_rgb;
use lv_screen::naflex::{redact_rgb_for_naflex, Preprocess};
use lv_screen::sensor::{LogLumSensor, PurgableSensor};
use lv_spatial::frame::Rgb;
use premium_discount_analytic::funnel::{DebiasConfig, DebiasedChoiceBook};
use premium_discount_analytic::pug::CanonicalChoice;
use premium_discount_eval::ranking::{
    check_e3_non_inferiority, evaluate_gate_e1, paired_bootstrap_ci95, GateE1Verdict, GateExit,
    Polarity, SplitMix64,
};
use premium_discount_verdict::Tier;

#[derive(Debug, Clone)]
pub struct PrivacyFixtureReport {
    pub quad_zeroized_pixels: usize,
    pub toast_masked_cells: usize,
    pub sensor_purged: bool,
    pub epoch_aborted: bool,
    pub leaked_interior_pixels: usize,
}

#[derive(Debug, Clone)]
pub struct BurstFixtureReport {
    pub total_observations: usize,
    pub candidate_count: usize,
    pub false_discount_count: usize,
}

#[derive(Debug, Clone)]
pub struct Synth6AxesGateReport {
    pub privacy: PrivacyFixtureReport,
    pub burst: BurstFixtureReport,
    pub ci95: (f64, f64),
    pub e1_verdict: GateE1Verdict,
    pub e3_exit: GateExit,
}

/// Generates an in-memory frame with a tilted 3D sensitive surface and an overlay toast,
/// enforces zeroization + sensor purge + epoch watch abort, and checks zero leaked pixels.
pub fn run_privacy_contaminated_fixture() -> Result<PrivacyFixtureReport> {
    let (w, h, max_patches) = (128usize, 96usize, 64usize);
    let bgra = vec![120u8; w * h * 4];
    let mut sensor = LogLumSensor::new(w, h, 0.25);
    let _ = sensor.process_bgra(&bgra);
    anyhow::ensure!(sensor.is_primed(), "expected sensor primed after first frame");

    let mut frame = Rgb::new(w as u32, h as u32, vec![180u8; w * h * 3]);
    let quad = [[20.0f32, 16.0], [72.0, 20.0], [68.0, 56.0], [16.0, 52.0]];
    let quad_zeroized_pixels = zeroize_perspective_quad_rgb(&mut frame, &quad, 4.0);
    anyhow::ensure!(quad_zeroized_pixels > 1_000, "expected full tilted quad zeroized");

    let masked = redact_rgb_for_naflex(
        &mut frame.data,
        w,
        h,
        &[(0.78, 0.78, 0.20, 0.20)],
        max_patches,
        &Preprocess::RAON_VE,
    );
    anyhow::ensure!(!masked.is_empty(), "expected non-empty toast mask indices");

    sensor.purge_privacy_residue();
    let sensor_purged = !sensor.is_primed();
    anyhow::ensure!(sensor_purged, "sensor residue must clear on purge");

    let epoch = AtomicU64::new(10);
    let watch = EpochWatch::capture(&epoch);
    anyhow::ensure!(watch.is_current());
    epoch.fetch_add(1, Ordering::Release);
    let epoch_aborted = watch.check().is_err();
    anyhow::ensure!(epoch_aborted, "epoch bump must invalidate watch");

    // Verify 0 non-zero bytes strictly inside tilted quad & bottom-right toast core.
    let mut leaked_interior_pixels = 0usize;
    for y in 24..48 {
        for x in 24..64 {
            let idx = (y * w + x) * 3;
            if frame.data[idx..idx + 3].iter().any(|&b| b != 0) {
                leaked_interior_pixels += 1;
            }
        }
    }
    for y in (h * 82 / 100)..h {
        for x in (w * 82 / 100)..w {
            let idx = (y * w + x) * 3;
            if frame.data[idx..idx + 3].iter().any(|&b| b != 0) {
                leaked_interior_pixels += 1;
            }
        }
    }
    anyhow::ensure!(
        leaked_interior_pixels == 0,
        "privacy fixture leaked {leaked_interior_pixels} interior pixels"
    );

    Ok(PrivacyFixtureReport {
        quad_zeroized_pixels,
        toast_masked_cells: masked.len(),
        sensor_purged,
        epoch_aborted,
        leaked_interior_pixels,
    })
}

/// Simulates burst concurrent impressions across 16 candidates with cyclic fair slot rotation
/// and verifies `DebiasedChoiceBook` produces zero false `Discount` labels on uniform picks.
pub fn run_burst_concurrent_fixture() -> Result<BurstFixtureReport> {
    let mut book = DebiasedChoiceBook::new(DebiasConfig::default());
    let candidates: Vec<CanonicalChoice> = (0..16)
        .map(|i| CanonicalChoice {
            element_hash: format!("el-{i:02}"),
            stable_key: format!("choice-key-{i:02}"),
            display_label: format!("Candidate {i:02}"),
        })
        .collect();

    let total_observations = 64usize;
    let mut rng = SplitMix64::new(0x517cc1b727220a95);
    for round in 0..total_observations {
        let offset = round % 16;
        let pool: Vec<(&CanonicalChoice, u32)> = (0..16)
            .map(|slot| (&candidates[(slot + offset) % 16], slot as u32))
            .collect();
        // Select deterministically over balanced cyclic & PRNG perturbations.
        let pick_idx = if round % 4 == 0 {
            (round / 4 + rng.next_usize(1)) % 16
        } else {
            (round * 5 + 3) % 16
        };
        let chosen = (&candidates[pick_idx], pick_idx.wrapping_sub(offset).rem_euclid(16) as u32);
        let ok = book.observe_canonical("page-burst-01", chosen, &pool, false);
        anyhow::ensure!(ok, "expected DebiasedChoiceBook observation accepted");
    }

    let rows = book.diagnose_all();
    let false_discount_count = rows
        .iter()
        .filter(|r| r.tier == Tier::Discount)
        .count();
    anyhow::ensure!(
        false_discount_count == 0,
        "DebiasedChoiceBook falsely marked {false_discount_count} candidates Discount under uniform picks"
    );

    Ok(BurstFixtureReport {
        total_observations,
        candidate_count: rows.len(),
        false_discount_count,
    })
}

/// Runs the combined 6-axis in-memory synthetic privacy/burst fixture + paired bootstrap E0-E3 gate.
pub fn run_synth_6axes_e0_e3_gate() -> Result<Synth6AxesGateReport> {
    let privacy = run_privacy_contaminated_fixture()?;
    let burst = run_burst_concurrent_fixture()?;

    let baseline = [
        0.64, 0.66, 0.61, 0.63, 0.65, 0.62, 0.67, 0.60, 0.64, 0.65, 0.62, 0.63,
    ];
    let candidate = [
        0.88, 0.89, 0.86, 0.87, 0.90, 0.85, 0.91, 0.84, 0.88, 0.89, 0.87, 0.88,
    ];
    let diffs: Vec<f64> = candidate.iter().zip(baseline.iter()).map(|(c, b)| c - b).collect();
    let ci95 = paired_bootstrap_ci95(&diffs, 1_000, 1337);
    let e1_verdict = evaluate_gate_e1(&baseline, &candidate, Polarity::HigherIsBetter, 1_000, 1_000, 1337);
    let e3_exit = check_e3_non_inferiority(&baseline, &candidate, Polarity::HigherIsBetter, 0.02, 1_000, 1337);

    anyhow::ensure!(e1_verdict.passed && e1_verdict.exit == GateExit::Pass, "E1 gate failed: {e1_verdict:?}");
    anyhow::ensure!(e3_exit == GateExit::Pass, "E3 non-inferiority failed: {e3_exit:?}");

    Ok(Synth6AxesGateReport {
        privacy,
        burst,
        ci95,
        e1_verdict,
        e3_exit,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synth_6axes_in_memory_privacy_and_e0_e3_gate_passes() {
        let rep = run_synth_6axes_e0_e3_gate().unwrap();
        assert_eq!(rep.privacy.leaked_interior_pixels, 0);
        assert!(rep.privacy.quad_zeroized_pixels > 1_000);
        assert!(rep.privacy.toast_masked_cells > 0);
        assert!(rep.privacy.sensor_purged);
        assert!(rep.privacy.epoch_aborted);
        assert_eq!(rep.burst.false_discount_count, 0);
        assert_eq!(rep.burst.candidate_count, 16);
        assert!(rep.ci95.0 > 0.15);
        assert!(rep.e1_verdict.passed);
        assert_eq!(rep.e3_exit, GateExit::Pass);
    }
}
