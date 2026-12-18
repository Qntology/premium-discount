//! Idle recursive-distillation scheduler and canary/rollback gate.
//!
//! The scheduler is host-side (Tier 2-A) because it needs RAM/VRAM probes and model
//! files. It never runs inside Tier 0 or a Cloudflare Worker.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::error::AppError;
use crate::utils::write_file_atomic;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct IdleDistillConfig {
    pub idle_after_ms: u64,
    pub min_free_ram_mb: u64,
    pub min_free_vram_mb: u64,
    pub min_new_tuples: usize,
    pub drift_trigger_z: f64,
    pub max_peak_vram_mb: u64,
    pub max_update_ms: u64,
}

impl Default for IdleDistillConfig {
    fn default() -> Self {
        Self {
            idle_after_ms: 180_000,
            min_free_ram_mb: 1_024,
            min_free_vram_mb: 1_024,
            min_new_tuples: 128,
            drift_trigger_z: 1.5,
            max_peak_vram_mb: 4_096,
            max_update_ms: 6_000,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct IdleSignals {
    pub idle_ms: u64,
    pub available_ram_mb: u64,
    pub available_vram_mb: u64,
    pub new_verified_tuples: usize,
    pub drift_z: f64,
    pub privacy_locked: bool,
    pub active_interaction: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IdleDecision {
    Run,
    WaitForIdle,
    WaitForMemory,
    WaitForData,
    PrivacyHold,
    ActiveInteraction,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct IdlePlan {
    pub decision: IdleDecision,
    pub run: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct IdleDistillScheduler {
    pub config: IdleDistillConfig,
}

impl Default for IdleDistillScheduler {
    fn default() -> Self {
        Self {
            config: IdleDistillConfig::default(),
        }
    }
}

impl IdleDistillScheduler {
    pub fn plan(&self, signals: IdleSignals) -> IdlePlan {
        let decision = if signals.privacy_locked {
            IdleDecision::PrivacyHold
        } else if signals.active_interaction {
            IdleDecision::ActiveInteraction
        } else if signals.idle_ms < self.config.idle_after_ms {
            IdleDecision::WaitForIdle
        } else if signals.available_ram_mb < self.config.min_free_ram_mb
            || signals.available_vram_mb < self.config.min_free_vram_mb
        {
            IdleDecision::WaitForMemory
        } else if signals.new_verified_tuples < self.config.min_new_tuples
            && signals.drift_z.abs() < self.config.drift_trigger_z
        {
            IdleDecision::WaitForData
        } else {
            IdleDecision::Run
        };
        IdlePlan {
            decision,
            run: decision == IdleDecision::Run,
        }
    }
}

fn unit_prefix(values: &[f32], dim: usize) -> Vec<f32> {
    let mut out = values[..dim.min(values.len())].to_vec();
    let norm = out
        .iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum::<f64>()
        .sqrt();
    if norm > 1e-12 {
        for x in &mut out {
            *x = ((*x as f64) / norm) as f32;
        }
    }
    out
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| x as f64 * y as f64)
        .sum::<f64>()
}

/// Recall@1 of query vectors against a fixed gallery at one MRL prefix.
pub fn recall_at_1(
    gallery: &[Vec<f32>],
    queries: &[Vec<f32>],
    expected: &[usize],
    dim: usize,
) -> f64 {
    if queries.is_empty() || gallery.is_empty() {
        return 0.0;
    }
    let gallery: Vec<Vec<f32>> = gallery.iter().map(|v| unit_prefix(v, dim)).collect();
    let mut hits = 0usize;
    for (qi, query) in queries.iter().enumerate() {
        let q = unit_prefix(query, dim);
        let mut best = 0usize;
        let mut best_score = f64::NEG_INFINITY;
        for (gi, candidate) in gallery.iter().enumerate() {
            let score = cosine(&q, candidate);
            if score > best_score {
                best_score = score;
                best = gi;
            }
        }
        if expected.get(qi).copied() == Some(best) {
            hits += 1;
        }
    }
    hits as f64 / queries.len() as f64
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanaryReport {
    pub generation: u64,
    pub r_at_1_64: f64,
    pub r_at_1_256: f64,
    pub r_at_1_768: f64,
    pub epoch_homonym_leaks: u32,
    pub privacy_leaks: u32,
    pub knots_roundtrip_error: f64,
    pub peak_vram_mb: u64,
    pub update_ms: u64,
}

impl CanaryReport {
    #[allow(clippy::too_many_arguments)]
    pub fn from_vectors(
        generation: u64,
        gallery: &[Vec<f32>],
        queries: &[Vec<f32>],
        expected: &[usize],
        epoch_homonym_leaks: u32,
        privacy_leaks: u32,
        knots_roundtrip_error: f64,
        peak_vram_mb: u64,
        update_ms: u64,
    ) -> Self {
        Self {
            generation,
            r_at_1_64: recall_at_1(gallery, queries, expected, 64),
            r_at_1_256: recall_at_1(gallery, queries, expected, 256),
            r_at_1_768: recall_at_1(gallery, queries, expected, 768),
            epoch_homonym_leaks,
            privacy_leaks,
            knots_roundtrip_error,
            peak_vram_mb,
            update_ms,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CanaryBaseline {
    pub r_at_1_64: f64,
    pub r_at_1_256: f64,
    pub r_at_1_768: f64,
}

impl Default for CanaryBaseline {
    fn default() -> Self {
        Self {
            r_at_1_64: 0.7988,
            r_at_1_256: 0.9932,
            r_at_1_768: 1.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CanaryVerdict {
    Promote,
    Rollback,
}

pub struct HoldGate;

impl HoldGate {
    pub fn verify(
        report: &CanaryReport,
        baseline: &CanaryBaseline,
        config: &IdleDistillConfig,
    ) -> CanaryVerdict {
        let compatible = report.r_at_1_64 >= baseline.r_at_1_64
            && report.r_at_1_256 >= baseline.r_at_1_256 - 0.02
            && report.r_at_1_768 >= baseline.r_at_1_768 - 0.02;
        let safe = report.epoch_homonym_leaks == 0
            && report.privacy_leaks == 0
            && report.knots_roundtrip_error < 1e-9;
        let budget = report.peak_vram_mb <= config.max_peak_vram_mb
            && report.update_ms <= config.max_update_ms;
        if compatible && safe && budget {
            CanaryVerdict::Promote
        } else {
            CanaryVerdict::Rollback
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerationPointer {
    pub generation: u64,
    pub mcdh_sha256: String,
    pub mcth_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IdleRunOutcome {
    pub decision: IdleDecision,
    pub verdict: Option<CanaryVerdict>,
}

pub fn run_idle_distill(
    scheduler: &IdleDistillScheduler,
    signals: IdleSignals,
    store: &mut GenerationStore,
    baseline: &CanaryBaseline,
    candidate: GenerationPointer,
    mut train: impl FnMut() -> Result<CanaryReport, AppError>,
) -> Result<IdleRunOutcome, AppError> {
    let plan = scheduler.plan(signals);
    if !plan.run {
        return Ok(IdleRunOutcome {
            decision: plan.decision,
            verdict: None,
        });
    }
    let report = train()?;
    let verdict = store.promote_if_canary(candidate, &report, baseline, &scheduler.config)?;
    Ok(IdleRunOutcome {
        decision: plan.decision,
        verdict: Some(verdict),
    })
}

#[derive(Debug, Clone)]
pub struct GenerationStore {
    pub dir: PathBuf,
    pub pointer: GenerationPointer,
}

impl GenerationStore {
    pub fn open(dir: impl Into<PathBuf>) -> Result<Self, AppError> {
        let dir = dir.into();
        let path = dir.join("meta_generation.json");
        let pointer = std::fs::read_to_string(&path)
            .ok()
            .and_then(|text| serde_json::from_str::<GenerationPointer>(&text).ok())
            .unwrap_or(GenerationPointer {
                generation: 0,
                mcdh_sha256: String::new(),
                mcth_sha256: String::new(),
            });
        Ok(Self { dir, pointer })
    }

    pub fn promote_if_canary(
        &mut self,
        candidate: GenerationPointer,
        report: &CanaryReport,
        baseline: &CanaryBaseline,
        config: &IdleDistillConfig,
    ) -> Result<CanaryVerdict, AppError> {
        let verdict = if candidate.generation != report.generation
            || candidate.generation <= self.pointer.generation
        {
            CanaryVerdict::Rollback
        } else {
            HoldGate::verify(report, baseline, config)
        };
        if verdict == CanaryVerdict::Promote {
            std::fs::create_dir_all(&self.dir)
                .map_err(|e| AppError::Storage(format!("generation dir: {e}")))?;
            let json = serde_json::to_vec_pretty(&candidate)
                .map_err(|e| AppError::Storage(format!("generation serialize: {e}")))?;
            write_file_atomic(&self.dir.join("meta_generation.json"), &json)
                .map_err(|e| AppError::Storage(format!("generation write: {e}")))?;
            self.pointer = candidate;
        }
        Ok(verdict)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn signals() -> IdleSignals {
        IdleSignals {
            idle_ms: 200_000,
            available_ram_mb: 4_096,
            available_vram_mb: 4_096,
            new_verified_tuples: 256,
            drift_z: 0.0,
            privacy_locked: false,
            active_interaction: false,
        }
    }

    #[test]
    fn idle_runner_trains_only_when_scheduled_and_promotes_canary() {
        let dir = crate::local::test_support::temp_dir("meta-idle-run");
        let scheduler = IdleDistillScheduler::default();
        let mut store = GenerationStore::open(&dir).unwrap();
        let baseline = CanaryBaseline::default();
        let candidate = GenerationPointer {
            generation: 1,
            mcdh_sha256: "a".into(),
            mcth_sha256: "b".into(),
        };
        let mut called = false;
        let outcome = run_idle_distill(
            &scheduler,
            signals(),
            &mut store,
            &baseline,
            candidate,
            || {
                called = true;
                Ok(CanaryReport {
                    generation: 1,
                    r_at_1_64: 0.9,
                    r_at_1_256: 0.99,
                    r_at_1_768: 0.99,
                    epoch_homonym_leaks: 0,
                    privacy_leaks: 0,
                    knots_roundtrip_error: 1e-12,
                    peak_vram_mb: 1_000,
                    update_ms: 1_000,
                })
            },
        )
        .unwrap();
        assert!(called);
        assert_eq!(outcome.verdict, Some(CanaryVerdict::Promote));
        assert_eq!(store.pointer.generation, 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn canary_recall_is_measured_at_all_three_mrl_prefixes() {
        let mut gallery = vec![vec![0.0f32; 768], vec![0.0f32; 768], vec![0.0f32; 768]];
        gallery[0][0] = 1.0;
        gallery[1][1] = 1.0;
        gallery[2][2] = 1.0;
        let queries = gallery.clone();
        let report = CanaryReport::from_vectors(
            1,
            &gallery,
            &queries,
            &[0, 1, 2],
            0,
            0,
            1e-12,
            1_000,
            1_000,
        );
        assert_eq!(report.r_at_1_64, 1.0);
        assert_eq!(report.r_at_1_256, 1.0);
        assert_eq!(report.r_at_1_768, 1.0);
    }

    #[test]
    fn scheduler_requires_idle_memory_privacy_and_data_or_drift() {
        let scheduler = IdleDistillScheduler::default();
        assert!(scheduler.plan(signals()).run);
        assert_eq!(
            scheduler
                .plan(IdleSignals {
                    idle_ms: 1_000,
                    ..signals()
                })
                .decision,
            IdleDecision::WaitForIdle
        );
        assert_eq!(
            scheduler
                .plan(IdleSignals {
                    available_vram_mb: 128,
                    ..signals()
                })
                .decision,
            IdleDecision::WaitForMemory
        );
        assert_eq!(
            scheduler
                .plan(IdleSignals {
                    privacy_locked: true,
                    ..signals()
                })
                .decision,
            IdleDecision::PrivacyHold
        );
        assert_eq!(
            scheduler
                .plan(IdleSignals {
                    new_verified_tuples: 1,
                    ..signals()
                })
                .decision,
            IdleDecision::WaitForData
        );
        assert!(
            scheduler
                .plan(IdleSignals {
                    new_verified_tuples: 1,
                    drift_z: 2.4,
                    ..signals()
                })
                .run
        );
    }

    #[test]
    fn canary_promotes_only_compatible_safe_budgeted_generations() {
        let scheduler = IdleDistillScheduler::default();
        let baseline = CanaryBaseline::default();
        let good = CanaryReport {
            generation: 1,
            r_at_1_64: 0.90,
            r_at_1_256: 0.99,
            r_at_1_768: 0.99,
            epoch_homonym_leaks: 0,
            privacy_leaks: 0,
            knots_roundtrip_error: 1e-12,
            peak_vram_mb: 3_800,
            update_ms: 5_000,
        };
        assert_eq!(
            HoldGate::verify(&good, &baseline, &scheduler.config),
            CanaryVerdict::Promote
        );
        let bad = CanaryReport {
            privacy_leaks: 1,
            ..good.clone()
        };
        assert_eq!(
            HoldGate::verify(&bad, &baseline, &scheduler.config),
            CanaryVerdict::Rollback
        );
        let slow = CanaryReport {
            update_ms: 6_001,
            ..good
        };
        assert_eq!(
            HoldGate::verify(&slow, &baseline, &scheduler.config),
            CanaryVerdict::Rollback
        );
    }

    #[test]
    fn ten_generation_recursive_canary_keeps_pointer_monotonic() {
        let dir = crate::local::test_support::temp_dir("meta-generation-10");
        let mut store = GenerationStore::open(&dir).unwrap();
        let scheduler = IdleDistillScheduler::default();
        let baseline = CanaryBaseline::default();
        for generation in 1..=10u64 {
            let report = CanaryReport {
                generation,
                r_at_1_64: 0.90 + generation as f64 * 0.001,
                r_at_1_256: 0.99,
                r_at_1_768: 0.99,
                epoch_homonym_leaks: 0,
                privacy_leaks: 0,
                knots_roundtrip_error: 1e-12,
                peak_vram_mb: 3_800,
                update_ms: 5_000,
            };
            let candidate = GenerationPointer {
                generation,
                mcdh_sha256: format!("mcdh-{generation}"),
                mcth_sha256: format!("mcth-{generation}"),
            };
            assert_eq!(
                store
                    .promote_if_canary(candidate, &report, &baseline, &scheduler.config)
                    .unwrap(),
                CanaryVerdict::Promote
            );
            assert_eq!(store.pointer.generation, generation);
        }
        let corrupt = CanaryReport {
            generation: 11,
            r_at_1_64: 0.10,
            r_at_1_256: 0.10,
            r_at_1_768: 0.10,
            epoch_homonym_leaks: 1,
            privacy_leaks: 1,
            knots_roundtrip_error: 1e-3,
            peak_vram_mb: 5_000,
            update_ms: 9_000,
        };
        assert_eq!(
            store
                .promote_if_canary(
                    GenerationPointer {
                        generation: 11,
                        mcdh_sha256: "bad".into(),
                        mcth_sha256: "bad".into(),
                    },
                    &corrupt,
                    &baseline,
                    &scheduler.config,
                )
                .unwrap(),
            CanaryVerdict::Rollback
        );
        assert_eq!(store.pointer.generation, 10);
        let stale = CanaryReport {
            generation: 10,
            ..corrupt
        };
        assert_eq!(
            store
                .promote_if_canary(
                    GenerationPointer {
                        generation: 10,
                        mcdh_sha256: "stale".into(),
                        mcth_sha256: "stale".into(),
                    },
                    &stale,
                    &baseline,
                    &scheduler.config,
                )
                .unwrap(),
            CanaryVerdict::Rollback
        );
        assert_eq!(store.pointer.generation, 10);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn generation_pointer_only_moves_on_promote() {
        let dir = crate::local::test_support::temp_dir("meta-generation");
        let mut store = GenerationStore::open(&dir).unwrap();
        assert_eq!(store.pointer.generation, 0);
        let scheduler = IdleDistillScheduler::default();
        let baseline = CanaryBaseline::default();
        let report = CanaryReport {
            generation: 1,
            r_at_1_64: 0.9,
            r_at_1_256: 0.99,
            r_at_1_768: 0.99,
            epoch_homonym_leaks: 0,
            privacy_leaks: 0,
            knots_roundtrip_error: 1e-12,
            peak_vram_mb: 1_000,
            update_ms: 1_000,
        };
        let candidate = GenerationPointer {
            generation: 1,
            mcdh_sha256: "a".into(),
            mcth_sha256: "b".into(),
        };
        assert_eq!(
            store
                .promote_if_canary(candidate.clone(), &report, &baseline, &scheduler.config)
                .unwrap(),
            CanaryVerdict::Promote
        );
        assert_eq!(store.pointer, candidate);
        let bad = CanaryReport {
            epoch_homonym_leaks: 1,
            ..report
        };
        let rejected = GenerationPointer {
            generation: 2,
            mcdh_sha256: "c".into(),
            mcth_sha256: "d".into(),
        };
        assert_eq!(
            store
                .promote_if_canary(rejected, &bad, &baseline, &scheduler.config)
                .unwrap(),
            CanaryVerdict::Rollback
        );
        assert_eq!(store.pointer.generation, 1);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
