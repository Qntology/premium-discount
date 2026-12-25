//! Unified serial compute worker enforcing Crossover Residency (Qwen3.5 Phase A ->
//! EmbeddingGemma-2 Phase B), `Gm2pVectorCache`, Slot T micro-batching (<= 16), interactive
//! search preemption (<= 600 ms), `privacy_epoch` fencing, and idle LanceDB compaction.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use premium_discount_identity::Zeroize;
use tokio::sync::RwLock;

use crate::embedding::{check_contract, l2_normalize, Embedder};
use crate::embeddinggemma::{cache_key_blake3, with_prompt, EpochWatch, Role};
use crate::error::AppError;
use crate::filter::{ProfanityFilter, Verdict};
use crate::items_draft::{format_draft_for_embedding, DraftArgs, DraftRunner};
use crate::nav_trials::{NavTrialStore, GEMMA_NAV_SPACE};
use crate::outbox::{Outbox, MAINTAIN_EVERY_MS};
use crate::residency::{MemoryProbe, SystemMemory};
use crate::staging::{StagedEntry, StagedKind, StagingJournal};

pub const DEFAULT_MICRO_BATCH_SIZE: usize = 16;
pub const COEXIST_HEADROOM_MB: u64 = 1_536;
pub const DEFAULT_RESIDENT_PAIR_MB: u64 = 1_600;
const DEFAULT_CACHE_MAX_ENTRIES: usize = 2_048;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrossoverResidencyMode {
    /// Available RAM covers both active Phase A & Phase B weights + headroom.
    Coexist,
    /// Release Phase A model before running Phase B to prevent OOM / page thrashing.
    Swap,
}

pub fn current_available_mb() -> Option<u64> {
    SystemMemory.available_bytes().map(|b| b / (1024 * 1024))
}

pub fn decide_residency_mode(
    available_mb: Option<u64>,
    need_both_mb: u64,
) -> CrossoverResidencyMode {
    if available_mb.is_some_and(|avail| avail >= need_both_mb.saturating_add(COEXIST_HEADROOM_MB)) {
        CrossoverResidencyMode::Coexist
    } else {
        CrossoverResidencyMode::Swap
    }
}

/// 3D game & XR coexist lease controller bridging `lv_router::cross_app_coord::CrossAppCoordinator`
/// so heavy 3D games (`CoexistSim`) never suffer GPU memory starvation from background overlay models.
#[derive(Debug, Clone, Default)]
pub struct GameCoexistLeaseController {
    coord: lv_router::cross_app_coord::CrossAppCoordinator,
}

impl GameCoexistLeaseController {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn coordinator(&self) -> &lv_router::cross_app_coord::CrossAppCoordinator {
        &self.coord
    }

    pub fn lease(&self) -> lv_router::cross_app_coord::GpuLeaseState {
        self.coord.gpu_lease
    }

    pub fn is_3d_game_target(target: &str) -> bool {
        let t = target.trim().to_ascii_lowercase();
        if t.is_empty() {
            return false;
        }
        if t.contains("store.steampowered.com")
            || t.contains("epicgames.com")
            || t.starts_with("steam://")
            || t.starts_with("app://eldenring")
        {
            return true;
        }
        let exe = t.rsplit(['/', '\\']).next().unwrap_or(&t);
        if exe.ends_with(".exe") {
            let known_2d = [
                "chrome.exe",
                "msedge.exe",
                "firefox.exe",
                "brave.exe",
                "code.exe",
                "explorer.exe",
                "notepad.exe",
                "powershell.exe",
                "cmd.exe",
                "louis.exe",
                "raon-zena.exe",
                "premium-discount.exe",
            ];
            if known_2d.contains(&exe) {
                return false;
            }
            return exe.contains("eldenring")
                || exe.contains("cyberpunk")
                || exe.contains("valorant")
                || exe.contains("genshin")
                || exe.contains("starfield")
                || exe.contains("game")
                || exe.contains("unreal")
                || exe.contains("unity")
                || exe.contains("godot");
        }
        false
    }

    /// Updates GPU lease state based on active window/domain target: enters `CoexistSim` for 3D games
    /// and restores `LouisExclusive` when returning to standard desktop workflows.
    pub fn observe_foreground(
        &mut self,
        target: &str,
        is_3d_game: bool,
    ) -> lv_router::cross_app_coord::GpuLeaseState {
        if is_3d_game || Self::is_3d_game_target(target) {
            self.coord.enter_coexist_sim();
        } else {
            self.coord.release_stage_pinned_lock();
        }
        self.coord.gpu_lease
    }

    pub fn tick_speculative_idle(&mut self, idle_ms: u64) -> bool {
        self.coord.tick_speculative_reclaim(idle_ms)
    }

    /// Enforces a 512 MiB coexist safety margin during `CoexistSim` / `StagePinnedLock`.
    pub fn recommended_residency(
        &self,
        available_mb: Option<u64>,
        need_both_mb: u64,
    ) -> CrossoverResidencyMode {
        match self.coord.gpu_lease {
            lv_router::cross_app_coord::GpuLeaseState::CoexistSim
            | lv_router::cross_app_coord::GpuLeaseState::StagePinnedLock { .. } => {
                let need_with_coexist = need_both_mb.saturating_add(512);
                decide_residency_mode(available_mb, need_with_coexist)
            }
            lv_router::cross_app_coord::GpuLeaseState::LouisExclusive => {
                decide_residency_mode(available_mb, need_both_mb)
            }
        }
    }
}

/// Runs a lock-free `Prepare -> Infer -> Commit` worker pass via `lv_agent::staged` (`< 2 ms` lock hold).
pub fn run_staged_worker_step<S, I, O, T>(
    engine: &Mutex<lv_agent::staged::StagedEngine<S>>,
    prepare: impl FnMut(&mut lv_agent::staged::StagedEngine<S>) -> anyhow::Result<lv_agent::staged::StagedSnapshot<I>>,
    infer_fn: impl FnMut(&I) -> anyhow::Result<O>,
    commit_fn: impl FnMut(&mut lv_agent::staged::StagedEngine<S>, u64, O) -> anyhow::Result<lv_agent::staged::Commit<T>>,
) -> anyhow::Result<T> {
    lv_agent::staged::run_staged(engine, prepare, infer_fn, commit_fn)
}

fn role_discriminant(role: Role) -> u8 {
    match role {
        Role::Query => 0,
        Role::Document => 1,
        Role::Similarity => 2,
        Role::FactCheck => 3,
    }
}

/// Bounded in-memory embedding cache keyed by `cache_key_blake3` (`space || quant || role_id || text`),
/// guaranteeing strict isolation between `Query`, `Document`, `Similarity`, and `FactCheck` roles.
pub struct Gm2pVectorCache {
    space_tag: String,
    quant_plan_tag: String,
    max_entries: usize,
    entries: BTreeMap<[u8; 32], Vec<f32>>,
    order: VecDeque<[u8; 32]>,
}

impl Default for Gm2pVectorCache {
    fn default() -> Self {
        Self::new(GEMMA_NAV_SPACE, "default", DEFAULT_CACHE_MAX_ENTRIES)
    }
}

impl Gm2pVectorCache {
    pub fn new(
        space_tag: impl Into<String>,
        quant_plan_tag: impl Into<String>,
        max_entries: usize,
    ) -> Self {
        Self {
            space_tag: space_tag.into(),
            quant_plan_tag: quant_plan_tag.into(),
            max_entries: max_entries.max(16),
            entries: BTreeMap::new(),
            order: VecDeque::new(),
        }
    }

    pub fn key(&self, role: Role, text: &str) -> [u8; 32] {
        cache_key_blake3(
            &self.space_tag,
            &self.quant_plan_tag,
            role.embed_role_id(),
            text,
        )
    }

    pub fn get(&self, role: Role, text: &str) -> Option<Vec<f32>> {
        let k = self.key(role, text);
        self.entries.get(&k).cloned()
    }

    pub fn insert(&mut self, role: Role, text: &str, vec: Vec<f32>) {
        let k = self.key(role, text);
        if self.entries.contains_key(&k) {
            self.entries.insert(k, vec);
            return;
        }
        while self.entries.len() >= self.max_entries {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            self.entries.remove(&oldest);
        }
        self.entries.insert(k, vec);
        self.order.push_back(k);
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Deduplicates `(Role, String)` phrases prior to micro-batch inference, returning
/// unique phrases plus an index map back to the caller slice.
pub fn fold_unique_phrases(items: &[(Role, String)]) -> (Vec<(Role, String)>, Vec<usize>) {
    let mut index_map: BTreeMap<(u8, String), usize> = BTreeMap::new();
    let mut unique = Vec::with_capacity(items.len());
    let mut mapping = Vec::with_capacity(items.len());
    for (role, text) in items {
        let key = (role_discriminant(*role), text.clone());
        let idx = if let Some(&existing) = index_map.get(&key) {
            existing
        } else {
            let new_idx = unique.len();
            unique.push((*role, text.clone()));
            index_map.insert(key, new_idx);
            new_idx
        };
        mapping.push(idx);
    }
    (unique, mapping)
}

#[derive(Debug, Clone)]
pub struct VectorizerCycleConfig {
    pub batch_size: usize,
    pub auto_cloud_sync: bool,
    pub now_ms: i64,
    pub available_mb_override: Option<u64>,
    pub need_both_mb: u64,
}

impl Default for VectorizerCycleConfig {
    fn default() -> Self {
        Self {
            batch_size: DEFAULT_MICRO_BATCH_SIZE,
            auto_cloud_sync: false,
            now_ms: crate::queue::now_ms(),
            available_mb_override: None,
            need_both_mb: DEFAULT_RESIDENT_PAIR_MB,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorizerCycleReport {
    pub drafts_completed: usize,
    pub evals_indexed: usize,
    pub evals_queued_sync: usize,
    /// 벡터를 보고서야 욕설로 판정된 평가의 `local_id`. 저장하지도 보내지도 않고 대기열에서 지운다
    pub evals_blocked: Vec<String>,
    pub drafts_vectorized: usize,
    pub nav_labels_vectorized: usize,
    pub cache_hits: usize,
    pub unique_embedded: usize,
    pub preempted: bool,
    pub epoch_aborted: bool,
    pub draft_unloaded: bool,
    pub residency_mode: CrossoverResidencyMode,
    pub compacted: bool,
}

enum WorkItem {
    Eval(StagedEntry),
    Draft(StagedEntry),
    NavLabel { step_id: String },
}

fn zeroize_vectors(vecs: &mut Vec<Vec<f32>>) {
    for v in vecs.iter_mut() {
        v.zeroize();
    }
    vecs.clear();
}

/// Runs one serial compute cycle (Phase A drafts -> residency fence -> Phase B Slot T embeddings ->
/// LanceDB batch commit -> idle compaction) with preemption and privacy-epoch fencing.
#[allow(clippy::too_many_arguments)]
pub async fn run_vectorizer_cycle<E, D>(
    staging: &Arc<Mutex<StagingJournal>>,
    outbox: &RwLock<Outbox>,
    nav_store: Option<&Arc<Mutex<NavTrialStore>>>,
    embedder: &Arc<E>,
    filter: &dyn ProfanityFilter,
    draft_runner: Option<&D>,
    cache: &Arc<Mutex<Gm2pVectorCache>>,
    interactive_hold: &Arc<AtomicUsize>,
    privacy_epoch: &Arc<AtomicU64>,
    cfg: VectorizerCycleConfig,
) -> Result<VectorizerCycleReport, AppError>
where
    E: Embedder + Send + Sync + 'static + ?Sized,
    D: DraftRunner + ?Sized,
{
    let batch_size = cfg.batch_size.clamp(1, DEFAULT_MICRO_BATCH_SIZE);
    let residency_mode = decide_residency_mode(
        cfg.available_mb_override.or_else(current_available_mb),
        cfg.need_both_mb,
    );
    let mut report = VectorizerCycleReport {
        drafts_completed: 0,
        evals_indexed: 0,
        evals_queued_sync: 0,
        evals_blocked: Vec::new(),
        drafts_vectorized: 0,
        nav_labels_vectorized: 0,
        cache_hits: 0,
        unique_embedded: 0,
        preempted: false,
        epoch_aborted: false,
        draft_unloaded: false,
        residency_mode,
        compacted: false,
    };

    if interactive_hold.load(Ordering::Acquire) > 0 {
        report.preempted = true;
        return Ok(report);
    }

    let claimed_epoch = privacy_epoch.load(Ordering::Acquire);

    // Phase A: Serial Qwen3.5 draft generation for PendingDraftLlm entries.
    if let Some(runner) = draft_runner {
        let draft_jobs = staging
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .pending_draft_llm(batch_size);
        for job in draft_jobs {
            if interactive_hold.load(Ordering::Acquire) > 0 {
                report.preempted = true;
                return Ok(report);
            }
            if privacy_epoch.load(Ordering::Acquire) != claimed_epoch {
                report.epoch_aborted = true;
                return Ok(report);
            }
            let args = DraftArgs {
                text: job.text.clone(),
                link: job.draft_link.clone().unwrap_or_default(),
            };
            match runner.run_draft(args).await {
                Ok(draft) => {
                    if privacy_epoch.load(Ordering::Acquire) != claimed_epoch {
                        report.epoch_aborted = true;
                        return Ok(report);
                    }
                    let prepared = format_draft_for_embedding(&draft);
                    let mut guard = staging.lock().unwrap_or_else(|p| p.into_inner());
                    if guard.complete_draft_phase(&job.request_id, draft, prepared, cfg.now_ms)? {
                        report.drafts_completed += 1;
                    }
                }
                Err(err) if err.kind == "invalid_input" || err.kind == "rejected" => {
                    let _ = staging
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .drop_entry(&job.request_id);
                }
                Err(err) if err.kind == "not_ready" => break,
                Err(_) => break,
            }
        }
        if residency_mode == CrossoverResidencyMode::Swap && report.drafts_completed > 0 {
            report.draft_unloaded = runner.try_unload();
        }
    }

    if interactive_hold.load(Ordering::Acquire) > 0 {
        report.preempted = true;
        return Ok(report);
    }
    if privacy_epoch.load(Ordering::Acquire) != claimed_epoch {
        report.epoch_aborted = true;
        return Ok(report);
    }

    // Phase B: Slot T micro-batch EmbeddingGemma-2 over PendingVectorize + Nav labels.
    let vec_jobs = staging
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .pending_vectorize(batch_size);
    let nav_slots = batch_size.saturating_sub(vec_jobs.len());
    let nav_jobs = if nav_slots > 0 {
        nav_store
            .map(|s| {
                s.lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .claim_unvectorized_labels(nav_slots)
            })
            .unwrap_or_default()
    } else {
        Vec::new()
    };

    if !vec_jobs.is_empty() || !nav_jobs.is_empty() {
        let mut work_items = Vec::with_capacity(vec_jobs.len() + nav_jobs.len());
        let mut raw_phrases: Vec<(Role, String)> = Vec::with_capacity(vec_jobs.len() + nav_jobs.len());
        for entry in vec_jobs {
            let role = Role::Document;
            let raw = entry.text.clone();
            match entry.kind {
                StagedKind::Evaluation => work_items.push(WorkItem::Eval(entry)),
                StagedKind::ItemDraft => work_items.push(WorkItem::Draft(entry)),
            }
            raw_phrases.push((role, raw));
        }
        for (step_id, label) in nav_jobs {
            work_items.push(WorkItem::NavLabel { step_id });
            raw_phrases.push((Role::Document, label));
        }

        let mut resolved: Vec<Option<Vec<f32>>> = vec![None; work_items.len()];
        let mut miss_positions = Vec::new();
        let mut miss_phrases = Vec::new();
        {
            let cache_guard = cache.lock().unwrap_or_else(|p| p.into_inner());
            for (idx, (role, text)) in raw_phrases.iter().enumerate() {
                if let Some(hit) = cache_guard.get(*role, text) {
                    resolved[idx] = Some(hit);
                    report.cache_hits += 1;
                } else {
                    miss_positions.push(idx);
                    miss_phrases.push((*role, text.clone()));
                }
            }
        }

        if !miss_phrases.is_empty() {
            if interactive_hold.load(Ordering::Acquire) > 0 {
                report.preempted = true;
                return Ok(report);
            }
            if privacy_epoch.load(Ordering::Acquire) != claimed_epoch {
                report.epoch_aborted = true;
                return Ok(report);
            }

            let (unique_misses, unique_map) = fold_unique_phrases(&miss_phrases);
            report.unique_embedded = unique_misses.len();
            let prompted_texts: Vec<String> = unique_misses
                .iter()
                .map(|(role, raw)| with_prompt(*role, raw))
                .collect();

            let embedder_bg = Arc::clone(embedder);
            let epoch_bg = Arc::clone(privacy_epoch);
            let mut embedded_unique = tokio::task::spawn_blocking(move || -> Result<Vec<Vec<f32>>, AppError> {
                let watch = EpochWatch::new(&epoch_bg, claimed_epoch);
                let refs: Vec<&str> = prompted_texts.iter().map(String::as_str).collect();
                let raw_vecs = embedder_bg.embed_batch_watched(&refs, Some(&watch))?;
                let mut normalized = Vec::with_capacity(raw_vecs.len());
                for v in raw_vecs {
                    let norm = l2_normalize(v)?;
                    check_contract(&norm)?;
                    normalized.push(norm);
                }
                Ok(normalized)
            })
            .await
            .map_err(|e| AppError::Embed(format!("vectorizer join failed: {e}")))?;

            if privacy_epoch.load(Ordering::Acquire) != claimed_epoch {
                if let Ok(ref mut vecs) = embedded_unique {
                    zeroize_vectors(vecs);
                }
                report.epoch_aborted = true;
                return Ok(report);
            }

            let mut embedded_unique = match embedded_unique {
                Ok(v) => v,
                Err(e) => {
                    if privacy_epoch.load(Ordering::Acquire) != claimed_epoch {
                        report.epoch_aborted = true;
                        return Ok(report);
                    }
                    return Err(e);
                }
            };

            {
                let mut cache_guard = cache.lock().unwrap_or_else(|p| p.into_inner());
                for ((role, text), vec) in unique_misses.iter().zip(embedded_unique.iter()) {
                    cache_guard.insert(*role, text, vec.clone());
                }
            }
            for (miss_idx, &orig_pos) in miss_positions.iter().enumerate() {
                let unique_idx = unique_map[miss_idx];
                resolved[orig_pos] = Some(embedded_unique[unique_idx].clone());
            }
            zeroize_vectors(&mut embedded_unique);
        }

        // CR-06 final commit fence before writing LanceDB or NavTrialStore.
        if privacy_epoch.load(Ordering::Acquire) != claimed_epoch {
            for vec in resolved.iter_mut().flatten() {
                vec.zeroize();
            }
            report.epoch_aborted = true;
            return Ok(report);
        }

        // Verify surviving request_ids in StagingJournal (guards against retroactive purge race).
        let surviving: BTreeSet<String> = {
            let guard = staging.lock().unwrap_or_else(|p| p.into_inner());
            work_items
                .iter()
                .filter_map(|w| match w {
                    WorkItem::Eval(e) | WorkItem::Draft(e) => {
                        guard.get_by_request_id(&e.request_id).map(|_| e.request_id.clone())
                    }
                    WorkItem::NavLabel { .. } => None,
                })
                .collect()
        };

        let mut eval_batch = Vec::new();
        let mut blocked = Vec::new();
        let mut finalized_draft_req_ids = Vec::new();
        let mut nav_updates = Vec::new();
        for (item, maybe_vec) in work_items.into_iter().zip(resolved.into_iter()) {
            let Some(vec) = maybe_vec else { continue };
            match item {
                WorkItem::Eval(entry) => {
                    if surviving.contains(&entry.request_id) {
                        // 대기열에 넣을 때는 벡터가 없었다. 같은 판정을 여기서 한다
                        if filter.check_vector(&entry.text, &vec)? == Verdict::Profane {
                            blocked.push(entry);
                        } else {
                            eval_batch.push((entry, vec));
                        }
                    }
                }
                WorkItem::Draft(entry) => {
                    if surviving.contains(&entry.request_id) {
                        finalized_draft_req_ids.push(entry.request_id);
                    }
                }
                WorkItem::NavLabel { step_id } => {
                    nav_updates.push((step_id, vec));
                }
            }
        }

        for entry in blocked {
            staging.lock().unwrap_or_else(|p| p.into_inner()).drop_entry(&entry.request_id)?;
            report.evals_blocked.push(entry.local_id);
        }
        if !eval_batch.is_empty() {
            let mut ob = outbox.write().await;
            let (indexed, queued_sync) = ob
                .commit_vectorized_batch(eval_batch, cfg.auto_cloud_sync, cfg.now_ms)
                .await?;
            report.evals_indexed = indexed;
            report.evals_queued_sync = queued_sync;
        }
        if !finalized_draft_req_ids.is_empty() {
            staging
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .mark_vectorized_committed(&finalized_draft_req_ids, &[])?;
            report.drafts_vectorized = finalized_draft_req_ids.len();
        }
        if !nav_updates.is_empty() {
            if let Some(store) = nav_store {
                let mut guard = store.lock().unwrap_or_else(|p| p.into_inner());
                report.nav_labels_vectorized = guard.apply_step_vectors(&nav_updates)?;
            }
        }
    }

    // Idle compaction: compact when journal is idle or fragments exceeded threshold.
    let worker_idle = !staging
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .has_pending_work();
    let compact_res = outbox
        .write()
        .await
        .maintain_if_needed(cfg.now_ms, MAINTAIN_EVERY_MS, worker_idle)
        .await;
    if let Some(Ok(())) = compact_res {
        report.compacted = true;
    }

    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    use crate::api::text_hash;
    use crate::commands::CommandError;
    use crate::embedding::EMBEDDING_DIM;
    use crate::filter::LocalFilter;
    use crate::items_draft::ItemDraft;
    use crate::local::test_support::temp_dir;

    struct CountingEmbedder {
        calls: AtomicUsize,
        bump_epoch_on_batch: Option<(Arc<AtomicU64>, u64)>,
    }

    impl CountingEmbedder {
        fn new() -> Self {
            Self {
                calls: AtomicUsize::new(0),
                bump_epoch_on_batch: None,
            }
        }
    }

    impl Embedder for CountingEmbedder {
        fn embed(&self, text: &str) -> Result<Vec<f32>, AppError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let axis = text.bytes().fold(13usize, |h, b| h.wrapping_mul(31).wrapping_add(b as usize)) % EMBEDDING_DIM;
            let mut v = vec![0.0f32; EMBEDDING_DIM];
            v[axis] = 1.0;
            Ok(v)
        }

        fn embed_batch_watched(
            &self,
            texts: &[&str],
            watch: Option<&EpochWatch<'_>>,
        ) -> Result<Vec<Vec<f32>>, AppError> {
            if let Some((ref epoch, bump_to)) = self.bump_epoch_on_batch {
                epoch.store(bump_to, Ordering::Release);
            }
            if let Some(w) = watch {
                w.check().map_err(|e| AppError::Embed(e.to_string()))?;
            }
            texts.iter().map(|t| self.embed(t)).collect()
        }
    }

    struct MockDraftRunner {
        unloaded: AtomicBool,
    }

    impl MockDraftRunner {
        fn new() -> Self {
            Self {
                unloaded: AtomicBool::new(false),
            }
        }
    }

    #[async_trait::async_trait]
    impl DraftRunner for MockDraftRunner {
        async fn run_draft(&self, args: DraftArgs) -> Result<ItemDraft, CommandError> {
            Ok(ItemDraft {
                kind: 0,
                head: format!("요약: {}", args.text),
                body: args.text,
                link: args.link,
                digest: "d".repeat(64),
            })
        }

        fn try_unload(&self) -> bool {
            self.unloaded.store(true, Ordering::SeqCst);
            true
        }
    }

    #[test]
    fn residency_mode_and_gm2p_role_isolation_and_phrase_folding() {
        assert_eq!(decide_residency_mode(Some(1024), 1600), CrossoverResidencyMode::Swap);
        assert_eq!(decide_residency_mode(Some(4096), 1600), CrossoverResidencyMode::Coexist);
        assert_eq!(decide_residency_mode(None, 1600), CrossoverResidencyMode::Swap);

        let mut cache = Gm2pVectorCache::default();
        let vq = vec![1.0; EMBEDDING_DIM];
        let vs = vec![2.0; EMBEDDING_DIM];
        cache.insert(Role::Query, "같은 글", vq.clone());
        cache.insert(Role::Similarity, "같은 글", vs.clone());
        assert_eq!(cache.get(Role::Query, "같은 글").as_ref(), Some(&vq));
        assert_eq!(cache.get(Role::Similarity, "같은 글").as_ref(), Some(&vs));
        assert_ne!(cache.key(Role::Query, "같은 글"), cache.key(Role::Document, "같은 글"));

        let (uniq, map) = fold_unique_phrases(&[
            (Role::Document, "중복".into()),
            (Role::Query, "중복".into()),
            (Role::Document, "중복".into()),
        ]);
        assert_eq!(uniq.len(), 2, "same text in different roles must not collapse");
        assert_eq!(map, vec![0, 1, 0]);
    }

    /// The texts of the desktop wait here before they have a vector, so nobody had asked it: a rude text the list does not
    /// know was stored and sent, while the same text through the command line was not.
    #[tokio::test]
    async fn a_waiting_text_is_judged_by_its_vector_too() {
        struct Leaning;
        impl Embedder for Leaning {
            fn embed(&self, text: &str) -> Result<Vec<f32>, AppError> {
                let lean = if text.contains("rau") { 2.0 } else { 0.0 };
                Ok(premium_discount_distill::safety::RudeDirection::gemma2().vector_leaning(lean))
            }
        }
        let dir = temp_dir("worker-late-check");
        let staging = Arc::new(Mutex::new(StagingJournal::open(&dir).unwrap()));
        let outbox = RwLock::new(Outbox::open_with_staging(&dir, staging.clone()).await.unwrap());
        for (id, text) in [("req-clean", "Le train a du retard"), ("req-rude", "ein rauer Satz")] {
            staging.lock().unwrap().enqueue_evaluation(id.into(), "example.com".into(), text.into(), text_hash(text), None, None, None, None, 1_000).unwrap();
        }
        let rude = staging.lock().unwrap().get_by_request_id("req-rude").unwrap().local_id.clone();
        let done = run_vectorizer_cycle(
            &staging,
            &outbox,
            None,
            &Arc::new(Leaning),
            &LocalFilter::default(),
            None::<&MockDraftRunner>,
            &Arc::new(Mutex::new(Gm2pVectorCache::default())),
            &Arc::new(AtomicUsize::new(0)),
            &Arc::new(AtomicU64::new(0)),
            VectorizerCycleConfig { auto_cloud_sync: true, now_ms: 2_000, available_mb_override: Some(512), ..Default::default() },
        )
        .await
        .unwrap();
        assert_eq!((done.evals_indexed, done.evals_queued_sync, done.evals_blocked), (1, 1, vec![rude]));
        assert!(staging.lock().unwrap().get_by_request_id("req-rude").is_none(), "nothing of it stays");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn worker_honors_preemption_epoch_fencing_and_crossover_swap() {
        let dir = temp_dir("worker-contracts");
        let staging = Arc::new(Mutex::new(StagingJournal::open(&dir).unwrap()));
        let outbox = RwLock::new(Outbox::open_with_staging(&dir, staging.clone()).await.unwrap());
        let embedder = Arc::new(CountingEmbedder::new());
        let draft_runner = MockDraftRunner::new();
        let cache = Arc::new(Mutex::new(Gm2pVectorCache::default()));
        let hold = Arc::new(AtomicUsize::new(1));
        let epoch = Arc::new(AtomicU64::new(0));

        {
            let mut j = staging.lock().unwrap();
            j.enqueue_evaluation(
                "req-eval-1".into(),
                "example.com".into(),
                "동일 문구".into(),
                text_hash("동일 문구"),
                None,
                None,
                None,
                None,
                1_000,
            )
            .unwrap();
            j.enqueue_evaluation(
                "req-eval-2".into(),
                "other.com".into(),
                "동일 문구".into(),
                text_hash("동일 문구"),
                None,
                None,
                None,
                None,
                1_001,
            )
            .unwrap();
            j.enqueue_item_draft(
                "req-draft-1".into(),
                "상품 원문".into(),
                text_hash("상품 원문"),
                "https://shop.example/1".into(),
                1_002,
            )
            .unwrap();
        }

        // Contract 3: interactive_hold preempts immediately without embedding.
        let held = run_vectorizer_cycle(
            &staging,
            &outbox,
            None,
            &embedder,
            &LocalFilter::default(),
            Some(&draft_runner),
            &cache,
            &hold,
            &epoch,
            VectorizerCycleConfig {
                available_mb_override: Some(512),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert!(held.preempted);
        assert_eq!(embedder.calls.load(Ordering::SeqCst), 0);

        // Release hold -> Swap mode unloads Qwen3.5 before Phase B, folds duplicates, and indexes local-only.
        hold.store(0, Ordering::Release);
        let done = run_vectorizer_cycle(
            &staging,
            &outbox,
            None,
            &embedder,
            &LocalFilter::default(),
            Some(&draft_runner),
            &cache,
            &hold,
            &epoch,
            VectorizerCycleConfig {
                auto_cloud_sync: false,
                now_ms: 2_000,
                available_mb_override: Some(512),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert!(done.draft_unloaded);
        assert_eq!(done.residency_mode, CrossoverResidencyMode::Swap);
        assert_eq!(done.drafts_completed, 1);
        assert_eq!(done.evals_indexed, 2);
        assert_eq!(done.evals_queued_sync, 0);
        assert_eq!(done.drafts_vectorized, 1);
        assert_eq!(done.unique_embedded, 2, "two identical eval phrases folded into one pass");
        assert_eq!(embedder.calls.load(Ordering::SeqCst), 2);
        assert_eq!(outbox.read().await.queued(), 0, "auto_cloud_sync=false keeps evals local-only");

        // Contract 3: mid-flight privacy_epoch bump fences commit cleanly.
        staging
            .lock()
            .unwrap()
            .enqueue_evaluation(
                "req-eval-fenced".into(),
                "example.com".into(),
                "미커밋 평가".into(),
                text_hash("미커밋 평가"),
                None,
                None,
                None,
                None,
                3_000,
            )
            .unwrap();
        let fencing_embedder = Arc::new(CountingEmbedder {
            calls: AtomicUsize::new(0),
            bump_epoch_on_batch: Some((epoch.clone(), 42)),
        });
        let aborted = run_vectorizer_cycle(
            &staging,
            &outbox,
            None,
            &fencing_embedder,
            &LocalFilter::default(),
            None::<&MockDraftRunner>,
            &cache,
            &hold,
            &epoch,
            VectorizerCycleConfig {
                now_ms: 4_000,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert!(aborted.epoch_aborted);
        assert_eq!(aborted.evals_indexed, 0);
        assert!(outbox.read().await.db().get("req-eval-fenced", false).await.unwrap().is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn coexist_sim_lease_handoff_and_staged_engine_lock_free_commit() {
        use lv_agent::staged::{Commit, StagedEngine, StagedSnapshot};
        use lv_router::cross_app_coord::{GpuLeaseState, SPECULATIVE_TTL_MS, STAGE_PINNED_LOUIS_CAP_MB};

        let mut ctl = GameCoexistLeaseController::new();
        assert_eq!(ctl.lease(), GpuLeaseState::LouisExclusive);
        assert_eq!(
            ctl.observe_foreground("https://store.steampowered.com/app/1245620", false),
            GpuLeaseState::CoexistSim
        );
        assert!(GameCoexistLeaseController::is_3d_game_target("eldenring.exe"));
        assert!(!GameCoexistLeaseController::is_3d_game_target("chrome.exe"));
        // 3,200 MiB is enough for LouisExclusive (1,600 + 1,536 = 3,136) but forces Swap during CoexistSim (+512 = 3,648).
        assert_eq!(
            ctl.recommended_residency(Some(3_200), 1_600),
            CrossoverResidencyMode::Swap
        );
        assert!(!ctl.tick_speculative_idle(SPECULATIVE_TTL_MS - 1));
        assert!(ctl.tick_speculative_idle(SPECULATIVE_TTL_MS));
        assert!(ctl.coordinator().louis_resident_vram_mb <= STAGE_PINNED_LOUIS_CAP_MB);

        assert_eq!(
            ctl.observe_foreground("chrome.exe", false),
            GpuLeaseState::LouisExclusive
        );
        assert_eq!(
            ctl.recommended_residency(Some(3_200), 1_600),
            CrossoverResidencyMode::Coexist
        );

        let engine = Mutex::new(StagedEngine::new(vec!["init".to_string()]));
        let committed = run_staged_worker_step(
            &engine,
            |e| {
                Ok(StagedSnapshot {
                    rev: e.rev,
                    input: e.state.len(),
                })
            },
            |&len| Ok(format!("entry-{len}")),
            |e, _rev, out| {
                e.state.push(out.clone());
                Ok(Commit::Done(out))
            },
        )
        .unwrap();
        assert_eq!(committed, "entry-1");
        let guard = engine.lock().unwrap();
        assert_eq!(guard.rev, 1);
        assert_eq!(guard.state, vec!["init".to_string(), "entry-1".to_string()]);
    }
}
