//! Local asynchronous course summary sidecar (`course_summaries_v1.json`),
//! hash-free label hydration, factcheck/verdict post-guards (`lv-agent`),
//! low-RAM preset policies, retired model rejection, and EmbeddingGemma-2 MRL alignment.

use std::collections::BTreeMap;
use std::path::PathBuf;

use lv_agent::factcheck::draft_or_fallback;
use lv_agent::gates::{check_manual_amount, drop_verdict_words, AgentVerdict};
use lv_core::siglip2::EpochWatch;
use lv_core::vocab_trim::canonical_policy_key;
use premium_discount_distill::mrl::EmbedModelFamily;
use premium_discount_distill::mrl_bank::Mrl256Bank;
use premium_discount_eval::rule::{judge, Rule};
use premium_discount_identity::{detect_seed_phrase_span, wipe_string};
use premium_discount_nav::scrub_name;
use premium_discount_relay::RelayConfig;
use serde::{Deserialize, Serialize};

use crate::embedding::EMBEDDING_DIM;
use crate::error::AppError;
use crate::nav_trials::NavCourseView;
use crate::utils::write_file_atomic;

pub const COURSE_SUMMARY_SIDECAR_FILE: &str = "course_summaries_v1.json";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalCourseSummaryRecord {
    pub course_id: String,
    pub app_hash: String,
    pub summary: String,
    pub verdict_judged_premium: bool,
    pub factcheck_passed: bool,
    pub elapsed_rule_broken: bool,
    pub updated_at_ms: i64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
struct SidecarPersisted {
    #[serde(default = "default_version")]
    version: u32,
    #[serde(default)]
    records: BTreeMap<String, LocalCourseSummaryRecord>,
}

fn default_version() -> u32 {
    1
}

/// Strictly local sidecar storing generated course summaries on disk without ever merging into remote sync payloads.
#[derive(Debug, Clone)]
pub struct CourseSummarySidecar {
    path: PathBuf,
    persisted: SidecarPersisted,
}

impl CourseSummarySidecar {
    pub fn open(path: impl Into<PathBuf>) -> Self {
        let path = path.into();
        let persisted = match std::fs::read_to_string(&path) {
            Ok(text) => serde_json::from_str::<SidecarPersisted>(&text).unwrap_or_else(|_| SidecarPersisted {
                version: 1,
                records: BTreeMap::new(),
            }),
            Err(_) => SidecarPersisted {
                version: 1,
                records: BTreeMap::new(),
            },
        };
        Self { path, persisted }
    }

    fn key(app_hash: &str, course_id: &str) -> String {
        format!("{app_hash}|{course_id}")
    }

    pub fn get(&self, app_hash: &str, course_id: &str) -> Option<&LocalCourseSummaryRecord> {
        self.persisted.records.get(&Self::key(app_hash, course_id))
    }

    pub fn all_records(&self) -> Vec<&LocalCourseSummaryRecord> {
        self.persisted.records.values().collect()
    }

    pub fn upsert(&mut self, rec: LocalCourseSummaryRecord) -> Result<(), AppError> {
        let k = Self::key(&rec.app_hash, &rec.course_id);
        self.persisted.records.insert(k, rec);
        self.save()
    }

    pub fn save(&self) -> Result<(), AppError> {
        if let Some(parent) = self.path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)
                .map_err(|e| AppError::Storage(format!("코스 요약 사이드카 폴더 생성 실패: {e}")))?;
        }
        let json = serde_json::to_string_pretty(&self.persisted)
            .map_err(|e| AppError::Storage(format!("코스 요약 사이드카 직렬화 실패: {e}")))?;
        write_file_atomic(&self.path, json.as_bytes())
            .map_err(|e| AppError::Storage(format!("코스 요약 사이드카 저장 실패: {e}")))
    }
}

fn is_hex_hash_token(tok: &str) -> bool {
    let clean = tok.trim_matches(|c: char| !c.is_ascii_alphanumeric());
    clean
        .strip_prefix("0x")
        .or_else(|| clean.strip_prefix("0X"))
        .is_some_and(|hex| hex.len() >= 4 && hex.chars().all(|c| c.is_ascii_hexdigit()))
}

fn sanitize_no_raw_hex(text: &str) -> String {
    text.split_whitespace()
        .filter(|tok| !is_hex_hash_token(tok))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Resolves human-readable step labels from the local map without ever forwarding raw `0x...` hashes
/// or unredacted BIP-39 seed phrases to local models.
pub fn hydrate_course_steps(step_ids: &[String], labels: &BTreeMap<String, String>) -> Vec<String> {
    step_ids
        .iter()
        .enumerate()
        .map(|(idx, step_id)| {
            let barometer = format!("step {}", idx + 1);
            let Some(raw) = labels.get(step_id) else {
                return barometer;
            };
            let mut candidate = raw.clone();
            if detect_seed_phrase_span(&candidate).is_some() {
                wipe_string(&mut candidate);
                return barometer;
            }
            let scrubbed = scrub_name(&candidate);
            wipe_string(&mut candidate);
            let cleaned = sanitize_no_raw_hex(scrubbed.trim());
            if cleaned.is_empty() {
                barometer
            } else {
                cleaned
            }
        })
        .collect()
}

/// Builds a course-summary prompt preserving `system_prefix` before `<|im_start|>user\n`,
/// appending dynamic course data + `FORBIDDEN VALUES` anti-echo guard after the user boundary.
pub fn build_course_summary_prompt(
    system_prefix: &str,
    course: &NavCourseView,
    hydrated_steps: &[String],
    fact_source: &str,
) -> String {
    let mut prompt = String::from(system_prefix);
    if !system_prefix.contains("<|im_start|>user\n") {
        prompt.push_str("<|im_start|>user\n");
    }
    let clean_course = sanitize_no_raw_hex(course.course.trim());
    let course_tag = if clean_course.is_empty() {
        "local-course".to_string()
    } else {
        clean_course
    };
    let clean_steps: Vec<String> = hydrated_steps
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let c = sanitize_no_raw_hex(s);
            if c.is_empty() {
                format!("step {}", i + 1)
            } else {
                c
            }
        })
        .collect();
    let clean_facts = sanitize_no_raw_hex(fact_source);
    let framing = if course.tier == "premium" {
        "[판정완료-프리미엄]"
    } else {
        "[사실기록-판정전]"
    };

    prompt.push_str(&format!(
        "{framing} 코스={course_tag}; 실행횟수={}회; 최단={}ms; 단계=[{}]\n\
         근거사실={clean_facts}\n\
         FORBIDDEN VALUES: 추천, 최적, 프리미엄, recommended, optimal, best choice (판정 전 금지 및 프롬프트 문구 에코 금지)\n<|im_end|>\n<|im_start|>assistant\n",
        course.runs,
        course.best_ms,
        clean_steps.join(" -> "),
    ));
    prompt
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FinalizedCourseSummary {
    pub text: String,
    pub factcheck_passed: bool,
    pub unsupported_facts: Vec<String>,
    pub elapsed_rule_broken: bool,
}

/// Applies privacy-epoch interruption, `lv-agent::factcheck` exact numeric verification,
/// unrated promotional word stripping, and `premium-discount-eval::rule::judge` upper-bound check.
pub fn finalize_course_summary(
    raw_draft: &str,
    fact_source: &str,
    template_fallback: &str,
    verdict_judged_premium: bool,
    best_ms: u32,
    max_expected_ms: u32,
    epoch_watch: &EpochWatch<'_>,
) -> Option<FinalizedCourseSummary> {
    if epoch_watch.check().is_err() {
        return None;
    }
    let (checked, factcheck_passed, unsupported_facts) =
        draft_or_fallback(raw_draft, fact_source, template_fallback);
    if epoch_watch.check().is_err() {
        return None;
    }
    let text = drop_verdict_words(&checked, verdict_judged_premium);
    let rv = judge(
        Some(best_ms as f32),
        Rule::AtMost {
            limit: max_expected_ms as f32,
        },
    );
    Some(FinalizedCourseSummary {
        text,
        factcheck_passed,
        unsupported_facts,
        elapsed_rule_broken: rv.broken,
    })
}

/// Enforces `lv-agent` Gate 2 manual amount guard (reductions allowed, unproven increases blocked).
pub fn validate_manual_amount_edit(
    verified_sum: i64,
    requested: i64,
    evidence_sum: i64,
) -> Result<(), AgentVerdict> {
    check_manual_amount(verified_sum, requested, evidence_sum)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryPreset {
    Preset1Sub1Gb,
    Preset2UpTo2Gb,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PresetRuntimePolicy {
    pub preset: MemoryPreset,
    pub model_id: &'static str,
    pub quant_tag: &'static str,
    pub cpu_packed: bool,
    pub skip_transliteration: bool,
    pub vision_on_cpu: bool,
    pub peak_vram_cap_mb: u32,
}

/// Selects consumer / gaming PC low-VRAM preset (`< 1 GB` vs `<= 2,048 MiB`).
pub fn select_preset_policy(available_vram_mb: u64) -> PresetRuntimePolicy {
    if available_vram_mb < 1024 {
        PresetRuntimePolicy {
            preset: MemoryPreset::Preset1Sub1Gb,
            model_id: "Qwen/Qwen3.5-0.8B",
            quant_tag: "q4_k_m",
            cpu_packed: true,
            skip_transliteration: true,
            vision_on_cpu: true,
            peak_vram_cap_mb: 960,
        }
    } else {
        PresetRuntimePolicy {
            preset: MemoryPreset::Preset2UpTo2Gb,
            model_id: "Qwen/Qwen3.5-2B",
            quant_tag: "q4_k_m",
            cpu_packed: false,
            skip_transliteration: true,
            vision_on_cpu: true,
            peak_vram_cap_mb: 2048,
        }
    }
}

/// Blocks retired / foreign-vocab legacy models across Tier 1 policy and legacy embedders.
pub fn ensure_model_not_retired(model_id: &str) -> Result<(), AppError> {
    let trimmed = model_id.trim();
    let stem = trimmed
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(trimmed)
        .to_ascii_lowercase();
    if stem == "granite-embedding-97m" || stem.starts_with("granite-embedding-97m-") {
        return Err(AppError::Rejected(format!(
            "retired model rejected by policy ({stem}): replaced by google/embeddinggemma-2"
        )));
    }
    canonical_policy_key(trimmed)
        .map(|_| ())
        .map_err(|e| AppError::Rejected(e.to_string()))
}

/// Builds a 768d EmbeddingGemma-2 MRL-256 prefix dense retrieval bank (`PD-LC-02`).
pub fn new_gemma2_mrl_bank() -> anyhow::Result<Mrl256Bank> {
    Mrl256Bank::new(EmbedModelFamily::MrlNative768, EMBEDDING_DIM)
}

/// Returns the calibrated EmbeddingGemma-2 relay alignment thresholds (`PD-LC-02`).
pub fn gemma2_relay_config() -> RelayConfig {
    RelayConfig::for_embedding_gemma2()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    #[test]
    fn hydrate_and_prompt_strip_raw_hashes_redacts_seeds_and_preserves_prefix() {
        let mut labels = BTreeMap::new();
        labels.insert("s1".into(), "장바구니 이동 0xdeadbeef1234".into());
        labels.insert(
            "s2".into(),
            "abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon about".into(),
        );
        labels.insert("s3".into(), "".into());

        let ids = vec!["s1".into(), "s2".into(), "s3".into(), "0xabcdef0123".into()];
        let hydrated = hydrate_course_steps(&ids, &labels);
        assert_eq!(hydrated[0], "장바구니 이동");
        assert_eq!(hydrated[1], "step 2");
        assert_eq!(hydrated[2], "step 3");
        assert_eq!(hydrated[3], "step 4");
        assert!(hydrated.iter().all(|s| !s.contains("0x")));

        let prefix = "<|im_start|>system\nYou summarize runs.<|im_end|>\n";
        let course = NavCourseView {
            course: "checkout-flow".into(),
            runs: 4,
            premium: 1,
            discount: 0,
            tier: "unrated".into(),
            best_ms: 1400,
            last_ms: 1500,
            pinned: false,
            step_count: 4,
            step_labels: hydrated.clone(),
        };
        let prompt = build_course_summary_prompt(prefix, &course, &hydrated, "최단: 1400ms, 실행: 4회");
        assert!(prompt.starts_with(prefix));
        let user_pos = prompt.find("<|im_start|>user\n").unwrap();
        assert!(prompt[..user_pos].starts_with(prefix));
        let payload = &prompt[user_pos..];
        assert!(payload.contains("[사실기록-판정전]"));
        assert!(payload.contains("FORBIDDEN VALUES"));
        assert!(!payload.contains("0x"));
    }

    #[test]
    fn finalize_enforces_epoch_abort_factcheck_verdict_strip_and_rule_judge() {
        let epoch = AtomicU64::new(5);
        let watch = EpochWatch::capture(&epoch);

        // Factcheck mismatch falls back to template; unjudged strips "추천"/"최적".
        let bad_res = finalize_course_summary(
            "코스 추천 최적 9999ms 단축",
            "최단 1400ms 4회",
            "기본 사실 기록 1400ms 추천",
            false,
            1800,
            1500,
            &watch,
        )
        .unwrap();
        assert!(!bad_res.factcheck_passed);
        assert_eq!(bad_res.text, "기본 사실 기록 1400ms");
        assert!(bad_res.elapsed_rule_broken);

        // Judged premium keeps wording when facts match and duration passes Rule::AtMost.
        let ok_res = finalize_course_summary(
            "최단 1400ms 프리미엄 경로",
            "최단 1400ms 4회",
            "fallback",
            true,
            1400,
            1500,
            &watch,
        )
        .unwrap();
        assert!(ok_res.factcheck_passed, "unexpected unsupported facts: {:?}", ok_res.unsupported_facts);
        assert!(ok_res.text.contains("프리미엄"));
        assert!(!ok_res.elapsed_rule_broken);

        // Bumping privacy epoch aborts summary output cleanly.
        epoch.fetch_add(1, Ordering::Release);
        assert!(finalize_course_summary("최단 1400ms", "최단 1400ms", "fallback", false, 1400, 1500, &watch).is_none());

        // Manual amount guard
        assert!(validate_manual_amount_edit(10_000, 8_000, 0).is_ok());
        assert!(validate_manual_amount_edit(10_000, 12_000, 5_000).is_ok());
        assert_eq!(
            validate_manual_amount_edit(10_000, 20_000, 5_000),
            Err(AgentVerdict::G2BlockUnprovenEdit)
        );
    }

    #[test]
    fn presets_retired_models_gemma2_mrl_and_sidecar_contracts_hold() {
        let p1 = select_preset_policy(800);
        assert_eq!(p1.preset, MemoryPreset::Preset1Sub1Gb);
        assert!(p1.cpu_packed && p1.skip_transliteration && p1.vision_on_cpu);
        assert!(p1.peak_vram_cap_mb < 1024);

        let p2 = select_preset_policy(1800);
        assert_eq!(p2.preset, MemoryPreset::Preset2UpTo2Gb);
        assert!(p2.skip_transliteration && p2.vision_on_cpu);
        assert_eq!(p2.peak_vram_cap_mb, 2048);

        assert!(ensure_model_not_retired("granite-4.0-h-350m").is_err());
        assert!(ensure_model_not_retired("granite-embedding-97m-multilingual-r2").is_err());
        assert!(ensure_model_not_retired("qwen3-0.6b").is_err());
        assert!(ensure_model_not_retired("Qwen/Qwen3.5-0.8B").is_ok());
        assert!(ensure_model_not_retired("google/embeddinggemma-2").is_ok());

        let bank = new_gemma2_mrl_bank().unwrap();
        assert_eq!(bank.scan_dim, 256);
        assert_eq!(bank.full_dim, 768);
        let cfg = gemma2_relay_config();
        assert_eq!(cfg, RelayConfig::for_embedding_gemma2());

        let dir = crate::local::test_support::temp_dir("course-summary-sidecar");
        let path = dir.join(COURSE_SUMMARY_SIDECAR_FILE);
        let mut sidecar = CourseSummarySidecar::open(&path);
        sidecar
            .upsert(LocalCourseSummaryRecord {
                course_id: "c1".into(),
                app_hash: "0xapp1".into(),
                summary: "4회 실행, 최단 1400ms".into(),
                verdict_judged_premium: false,
                factcheck_passed: true,
                elapsed_rule_broken: false,
                updated_at_ms: 1_780_000_000_000,
            })
            .unwrap();
        let reopened = CourseSummarySidecar::open(&path);
        assert_eq!(reopened.all_records().len(), 1);
        assert_eq!(
            reopened.get("0xapp1", "c1").unwrap().summary,
            "4회 실행, 최단 1400ms"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
