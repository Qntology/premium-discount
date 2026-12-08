//! 0 ms atomic local staging journal and unified 10-state recording pipeline DAG.
//!
//! Decouples instant write acknowledgment (`raw_ingested_pre_core`) from asynchronous
//! LLM drafting (`Qwen3.5-0.8B`) and micro-batch vectorization (`EmbeddingGemma-2`) so
//! `AppCore` startup delays, privacy lockdowns, or cloud-sync gates never block or
//! drop local user inputs.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};

use premium_discount_identity::{detect_seed_phrase_span, wipe_string};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::error::AppError;
use crate::items_draft::ItemDraft;
use crate::local::LocalState;
use crate::queue::ParentRef;
use crate::utils::write_file_atomic;

pub const STAGING_JOURNAL_FILE: &str = "staging_journal_v1.json";
pub const DEFAULT_PRIVACY_WINDOW_MS: i64 = 5_000;
const MAX_COMPLETED_DRAFTS: usize = 64;

/// Restart recovery action when unmerged staged ledger entries remain from an unclean exit (`PD-LV-02`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CrashRecoveryChoice {
    /// Option #1: Resume pending staged records/outbox work.
    Resume,
    /// Option #2: Discard and wipe unmerged staged records cleanly.
    Discard,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CrashRecoveryPrompt {
    pub pending_count: usize,
    pub option_1_resume: String,
    pub option_2_discard: String,
}

/// Unified 10-state pipeline DAG covering pre-core ingestion through final outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecordPipelineState {
    RawIngestedPreCore,
    PendingDraftLlm,
    PendingVectorize,
    /// In-memory lease only during compute; crashed runs re-enter as `PendingVectorize`.
    VectorizingEpochFenced,
    LocalOnlyIndexed,
    QueuedForSync,
    AwaitingServerResult,
    StoredSynced,
    PurgedPrivacyRetro,
    RejectedFilterOrRemote,
}

impl RecordPipelineState {
    pub const ALL: [Self; 10] = [
        Self::RawIngestedPreCore,
        Self::PendingDraftLlm,
        Self::PendingVectorize,
        Self::VectorizingEpochFenced,
        Self::LocalOnlyIndexed,
        Self::QueuedForSync,
        Self::AwaitingServerResult,
        Self::StoredSynced,
        Self::PurgedPrivacyRetro,
        Self::RejectedFilterOrRemote,
    ];

    pub fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::StoredSynced | Self::PurgedPrivacyRetro | Self::RejectedFilterOrRemote
        )
    }

    pub fn is_local_searchable(self) -> bool {
        matches!(
            self,
            Self::LocalOnlyIndexed
                | Self::QueuedForSync
                | Self::AwaitingServerResult
                | Self::StoredSynced
        )
    }

    /// Maps the 10-state DAG onto the 6 existing `LocalState` strings without changing
    /// LanceDB or Dexie table schemas.
    pub fn as_local_cache_state(self) -> Option<LocalState> {
        match self {
            Self::RawIngestedPreCore
            | Self::PendingDraftLlm
            | Self::PendingVectorize
            | Self::VectorizingEpochFenced
            | Self::LocalOnlyIndexed
            | Self::QueuedForSync => Some(LocalState::Queued),
            Self::AwaitingServerResult => Some(LocalState::Pending),
            Self::StoredSynced => Some(LocalState::Stored),
            Self::RejectedFilterOrRemote => Some(LocalState::Rejected),
            Self::PurgedPrivacyRetro => None,
        }
    }

    pub fn transitions(self) -> &'static [Self] {
        match self {
            Self::RawIngestedPreCore => &[
                Self::PendingDraftLlm,
                Self::PendingVectorize,
                Self::PurgedPrivacyRetro,
                Self::RejectedFilterOrRemote,
            ],
            Self::PendingDraftLlm => &[
                Self::PendingVectorize,
                Self::PurgedPrivacyRetro,
                Self::RejectedFilterOrRemote,
            ],
            Self::PendingVectorize => &[
                Self::VectorizingEpochFenced,
                Self::PurgedPrivacyRetro,
                Self::RejectedFilterOrRemote,
            ],
            Self::VectorizingEpochFenced => &[
                Self::LocalOnlyIndexed,
                Self::QueuedForSync,
                Self::PendingVectorize,
                Self::PurgedPrivacyRetro,
                Self::RejectedFilterOrRemote,
            ],
            Self::LocalOnlyIndexed => &[Self::QueuedForSync, Self::PurgedPrivacyRetro],
            Self::QueuedForSync => &[
                Self::AwaitingServerResult,
                Self::StoredSynced,
                Self::RejectedFilterOrRemote,
                Self::PurgedPrivacyRetro,
            ],
            Self::AwaitingServerResult => &[Self::StoredSynced, Self::RejectedFilterOrRemote],
            Self::StoredSynced | Self::PurgedPrivacyRetro | Self::RejectedFilterOrRemote => &[],
        }
    }

    /// Verifies that every non-terminal DAG node can reach at least one terminal state.
    pub fn all_non_terminal_reach_terminal() -> bool {
        Self::ALL.iter().copied().all(|start| {
            if start.is_terminal() {
                return true;
            }
            let mut visited = BTreeSet::new();
            let mut queue = VecDeque::from([start]);
            while let Some(node) = queue.pop_front() {
                for &next in node.transitions() {
                    if next.is_terminal() {
                        return true;
                    }
                    if visited.insert(next as u8) {
                        queue.push_back(next);
                    }
                }
            }
            false
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StagedKind {
    Evaluation,
    ItemDraft,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StagedJournalState {
    PendingDraftLlm,
    PendingVectorize,
    LocalOnlyIndexed,
    QueuedForSync,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StagedDraftResult {
    pub request_id: String,
    pub local_id: String,
    pub draft: ItemDraft,
    pub completed_at: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StagedEntry {
    pub request_id: String,
    pub local_id: String,
    pub kind: StagedKind,
    pub cc: String,
    pub text: String,
    pub text_hash: String,
    #[serde(default)]
    pub from: Option<String>,
    #[serde(default)]
    pub to: Option<String>,
    #[serde(default)]
    pub bcc: Option<String>,
    #[serde(default)]
    pub parent: Option<ParentRef>,
    #[serde(default)]
    pub draft_link: Option<String>,
    #[serde(default)]
    pub draft_kind: Option<u8>,
    #[serde(default)]
    pub draft_head: Option<String>,
    #[serde(default)]
    pub draft_body: Option<String>,
    #[serde(default)]
    pub draft_digest: Option<String>,
    pub created_at: i64,
    pub updated_at: i64,
    pub state: StagedJournalState,
}

impl StagedEntry {
    pub fn to_cache_row(&self) -> Value {
        let (server_ref, local_parent) = match &self.parent {
            Some(ParentRef::Server(id)) => (id.as_str(), ""),
            Some(ParentRef::Local(local)) => ("", local.as_str()),
            None => ("", ""),
        };
        json!({
            "request_id": self.request_id,
            "id": "",
            "from": self.from.as_deref().unwrap_or(""),
            "to": self.to.as_deref().unwrap_or(""),
            "cc": self.cc,
            "bcc": self.bcc.as_deref().unwrap_or(""),
            "ref": server_ref,
            "root": "",
            "state": LocalState::Queued.as_str(),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "data": {
                "local_id": self.local_id,
                "parent_local": local_parent,
                "text": self.text,
                "text_hash": self.text_hash,
                "attempts": 0,
                "reason": "",
            },
        })
    }

    fn wipe(&mut self) {
        wipe_string(&mut self.text);
        if let Some(s) = &mut self.draft_link {
            wipe_string(s);
        }
        if let Some(s) = &mut self.draft_head {
            wipe_string(s);
        }
        if let Some(s) = &mut self.draft_body {
            wipe_string(s);
        }
        if let Some(s) = &mut self.draft_digest {
            wipe_string(s);
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct PersistedStagingJournal {
    #[serde(default = "default_version")]
    version: u32,
    #[serde(default)]
    next_seq: u64,
    #[serde(default)]
    entries: Vec<StagedEntry>,
    /// `local_id` values present in LanceDB with `LocalState::Queued` that remain
    /// local-only (`LocalOnlyIndexed`) until the user opts into cloud sync.
    #[serde(default)]
    local_only_ids: BTreeSet<String>,
    #[serde(default)]
    completed_drafts: BTreeMap<String, StagedDraftResult>,
}

fn default_version() -> u32 {
    1
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PurgedStagingReport {
    pub purged_entries: usize,
    pub purged_request_ids: Vec<String>,
    pub purged_drafts: usize,
}

/// Persistent pre-vectorization and local-only tracking journal backed by atomic JSON writes.
pub struct StagingJournal {
    path: Option<PathBuf>,
    data: PersistedStagingJournal,
}

impl Default for StagingJournal {
    fn default() -> Self {
        Self::in_memory()
    }
}

impl StagingJournal {
    pub fn in_memory() -> Self {
        Self {
            path: None,
            data: PersistedStagingJournal {
                version: 1,
                ..Default::default()
            },
        }
    }

    pub fn open(dir: impl AsRef<Path>) -> Result<Self, AppError> {
        let path = dir.as_ref().join(STAGING_JOURNAL_FILE);
        let data = match std::fs::read_to_string(&path) {
            Ok(raw) => serde_json::from_str(&raw)
                .map_err(|e| AppError::Storage(format!("staging journal corrupt: {e}")))?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => PersistedStagingJournal {
                version: 1,
                ..Default::default()
            },
            Err(e) => return Err(AppError::Storage(format!("staging journal read failed: {e}"))),
        };
        Ok(Self { path: Some(path), data })
    }

    pub fn save(&self) -> Result<(), AppError> {
        let Some(path) = &self.path else {
            return Ok(());
        };
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| AppError::Storage(format!("staging dir create failed: {e}")))?;
        }
        let json = serde_json::to_vec_pretty(&self.data)
            .map_err(|e| AppError::Storage(format!("staging serialize failed: {e}")))?;
        write_file_atomic(path, &json)
            .map_err(|e| AppError::Storage(format!("staging write failed: {e}")))
    }

    fn alloc_local_id(&mut self) -> String {
        self.data.next_seq += 1;
        format!("stage-{}", self.data.next_seq)
    }

    /// Rejects raw BIP-39 12-word seed phrases before staging any plain text on disk.
    fn reject_if_seed_phrase(text: &str) -> Result<(), AppError> {
        if detect_seed_phrase_span(text).is_some() {
            return Err(AppError::Rejected(
                "seed phrase detected; blocked from local journal".into(),
            ));
        }
        Ok(())
    }

    /// Enqueues a checked, profanity-filtered evaluation in 0 ms (without waiting for embedding).
    /// Idempotent per `request_id`.
    #[allow(clippy::too_many_arguments)]
    pub fn enqueue_evaluation(
        &mut self,
        request_id: String,
        cc: String,
        text: String,
        text_hash: String,
        from: Option<String>,
        to: Option<String>,
        bcc: Option<String>,
        parent: Option<ParentRef>,
        now_ms: i64,
    ) -> Result<StagedEntry, AppError> {
        Self::reject_if_seed_phrase(&text)?;
        if let Some(existing) = self.data.entries.iter().find(|e| e.request_id == request_id) {
            return Ok(existing.clone());
        }
        let local_id = self.alloc_local_id();
        let entry = StagedEntry {
            request_id,
            local_id,
            kind: StagedKind::Evaluation,
            cc,
            text,
            text_hash,
            from,
            to,
            bcc,
            parent,
            draft_link: None,
            draft_kind: None,
            draft_head: None,
            draft_body: None,
            draft_digest: None,
            created_at: now_ms,
            updated_at: now_ms,
            state: StagedJournalState::PendingVectorize,
        };
        self.data.entries.push(entry.clone());
        self.save()?;
        Ok(entry)
    }

    /// Enqueues an item draft for asynchronous Phase A (`Qwen3.5`) + Phase B (`EmbeddingGemma-2`).
    pub fn enqueue_item_draft(
        &mut self,
        request_id: String,
        text: String,
        text_hash: String,
        link: String,
        now_ms: i64,
    ) -> Result<StagedEntry, AppError> {
        Self::reject_if_seed_phrase(&text)?;
        if let Some(existing) = self.data.entries.iter().find(|e| e.request_id == request_id) {
            return Ok(existing.clone());
        }
        let local_id = self.alloc_local_id();
        let entry = StagedEntry {
            request_id,
            local_id,
            kind: StagedKind::ItemDraft,
            cc: String::new(),
            text,
            text_hash,
            from: None,
            to: None,
            bcc: None,
            parent: None,
            draft_link: Some(link),
            draft_kind: None,
            draft_head: None,
            draft_body: None,
            draft_digest: None,
            created_at: now_ms,
            updated_at: now_ms,
            state: StagedJournalState::PendingDraftLlm,
        };
        self.data.entries.push(entry.clone());
        self.save()?;
        Ok(entry)
    }

    pub fn pending_draft_llm(&self, limit: usize) -> Vec<StagedEntry> {
        self.data
            .entries
            .iter()
            .filter(|e| e.state == StagedJournalState::PendingDraftLlm)
            .take(limit)
            .cloned()
            .collect()
    }

    pub fn pending_vectorize(&self, limit: usize) -> Vec<StagedEntry> {
        self.data
            .entries
            .iter()
            .filter(|e| e.state == StagedJournalState::PendingVectorize)
            .take(limit)
            .cloned()
            .collect()
    }

    pub fn pending_counts(&self) -> (usize, usize) {
        let mut draft = 0;
        let mut vec = 0;
        for e in &self.data.entries {
            match e.state {
                StagedJournalState::PendingDraftLlm => draft += 1,
                StagedJournalState::PendingVectorize => vec += 1,
                StagedJournalState::LocalOnlyIndexed | StagedJournalState::QueuedForSync => {}
            }
        }
        (draft, vec)
    }

    pub fn has_pending_work(&self) -> bool {
        self.data.entries.iter().any(|e| {
            matches!(
                e.state,
                StagedJournalState::PendingDraftLlm | StagedJournalState::PendingVectorize
            )
        })
    }

    pub fn get_by_request_id(&self, request_id: &str) -> Option<&StagedEntry> {
        self.data.entries.iter().find(|e| e.request_id == request_id)
    }

    pub fn completed_draft(&self, request_id: &str) -> Option<&StagedDraftResult> {
        self.data.completed_drafts.get(request_id)
    }

    pub fn cache_rows_since(&self, since_ms: i64) -> Vec<Value> {
        self.data
            .entries
            .iter()
            .filter(|e| {
                e.kind == StagedKind::Evaluation
                    && e.updated_at > since_ms
                    && matches!(
                        e.state,
                        StagedJournalState::PendingDraftLlm | StagedJournalState::PendingVectorize
                    )
            })
            .map(StagedEntry::to_cache_row)
            .collect()
    }

    /// Promotes a `PendingDraftLlm` entry to `PendingVectorize` after Phase A extracts the draft.
    pub fn complete_draft_phase(
        &mut self,
        request_id: &str,
        draft: ItemDraft,
        prepared_text: String,
        now_ms: i64,
    ) -> Result<bool, AppError> {
        let Some(entry) = self
            .data
            .entries
            .iter_mut()
            .find(|e| e.request_id == request_id)
        else {
            return Ok(false);
        };
        entry.text = prepared_text;
        entry.draft_kind = Some(draft.kind);
        entry.draft_head = Some(draft.head.clone());
        entry.draft_body = Some(draft.body.clone());
        entry.draft_digest = Some(draft.digest.clone());
        entry.updated_at = now_ms;
        entry.state = StagedJournalState::PendingVectorize;
        let local_id = entry.local_id.clone();
        self.data.completed_drafts.insert(
            request_id.to_string(),
            StagedDraftResult {
                request_id: request_id.to_string(),
                local_id,
                draft,
                completed_at: now_ms,
            },
        );
        while self.data.completed_drafts.len() > MAX_COMPLETED_DRAFTS {
            let Some(oldest) = self
                .data
                .completed_drafts
                .iter()
                .min_by_key(|(_, v)| v.completed_at)
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            self.data.completed_drafts.remove(&oldest);
        }
        self.save()?;
        Ok(true)
    }

    /// Removes finalized entries from `entries` (zeroizing plaintext copy) after LanceDB commit
    /// and records `local_only_ids` when `local_only == true`.
    pub fn mark_vectorized_committed(
        &mut self,
        committed_request_ids: &[String],
        committed_local_only_ids: &[String],
    ) -> Result<(), AppError> {
        let id_set: BTreeSet<&str> = committed_request_ids.iter().map(String::as_str).collect();
        let mut kept = Vec::with_capacity(self.data.entries.len());
        for mut entry in self.data.entries.drain(..) {
            if id_set.contains(entry.request_id.as_str()) {
                entry.wipe();
            } else {
                kept.push(entry);
            }
        }
        self.data.entries = kept;
        for lid in committed_local_only_ids {
            self.data.local_only_ids.insert(lid.clone());
        }
        self.save()
    }

    /// Drops an entry rejected during vectorization/drafting (e.g., blocked by late check or corrupt).
    pub fn drop_entry(&mut self, request_id: &str) -> Result<bool, AppError> {
        let mut removed = false;
        let mut kept = Vec::with_capacity(self.data.entries.len());
        for mut entry in self.data.entries.drain(..) {
            if entry.request_id == request_id {
                entry.wipe();
                removed = true;
            } else {
                kept.push(entry);
            }
        }
        self.data.entries = kept;
        if removed {
            self.save()?;
        }
        Ok(removed)
    }

    pub fn is_local_only(&self, local_id: &str) -> bool {
        self.data.local_only_ids.contains(local_id)
    }

    pub fn local_only_ids(&self) -> Vec<String> {
        self.data.local_only_ids.iter().cloned().collect()
    }

    pub fn take_local_only_ids(&mut self) -> Result<Vec<String>, AppError> {
        let ids: Vec<String> = self.data.local_only_ids.iter().cloned().collect();
        if !ids.is_empty() {
            self.data.local_only_ids.clear();
            self.save()?;
        }
        Ok(ids)
    }

    /// Retroactively purges and zeroizes staged entries captured inside `[now_ms - window_ms, now_ms]`.
    pub fn purge_recent_on_privacy_lock(
        &mut self,
        now_ms: i64,
        window_ms: i64,
    ) -> Result<PurgedStagingReport, AppError> {
        let cutoff = now_ms.saturating_sub(window_ms.max(0));
        let mut report = PurgedStagingReport::default();
        let mut kept = Vec::with_capacity(self.data.entries.len());
        for mut entry in self.data.entries.drain(..) {
            if entry.created_at >= cutoff || entry.updated_at >= cutoff {
                report.purged_entries += 1;
                report.purged_request_ids.push(entry.request_id.clone());
                entry.wipe();
            } else {
                kept.push(entry);
            }
        }
        self.data.entries = kept;

        let expired_drafts: Vec<String> = self
            .data
            .completed_drafts
            .iter()
            .filter(|(_, d)| d.completed_at >= cutoff)
            .map(|(k, _)| k.clone())
            .collect();
        for key in expired_drafts {
            if let Some(mut d) = self.data.completed_drafts.remove(&key) {
                wipe_string(&mut d.draft.head);
                wipe_string(&mut d.draft.body);
                wipe_string(&mut d.draft.link);
                report.purged_drafts += 1;
            }
        }

        if report.purged_entries > 0 || report.purged_drafts > 0 {
            self.save()?;
        }
        Ok(report)
    }

    /// Returns `#1 Resume / #2 Discard` prompt metadata when unmerged staged entries survive restart (`PD-LV-02`).
    pub fn crash_recovery_prompt(&self) -> Option<CrashRecoveryPrompt> {
        let pending_count = self.data.entries.len();
        if pending_count == 0 {
            return None;
        }
        Some(CrashRecoveryPrompt {
            pending_count,
            option_1_resume: format!("#1 중단된 작업 재개 ({pending_count}건 이어서 처리)"),
            option_2_discard: format!("#2 중단된 작업 버리기 ({pending_count}건 안전 폐기)"),
        })
    }

    /// Applies the user's restart recovery choice (`#1 Resume` or `#2 Discard`).
    pub fn apply_crash_recovery(&mut self, choice: CrashRecoveryChoice) -> Result<usize, AppError> {
        match choice {
            CrashRecoveryChoice::Resume => Ok(self.data.entries.len()),
            CrashRecoveryChoice::Discard => {
                let mut count = 0usize;
                for mut entry in self.data.entries.drain(..) {
                    entry.wipe();
                    count += 1;
                }
                let keys: Vec<String> = self.data.completed_drafts.keys().cloned().collect();
                for k in keys {
                    if let Some(mut d) = self.data.completed_drafts.remove(&k) {
                        wipe_string(&mut d.draft.head);
                        wipe_string(&mut d.draft.body);
                        wipe_string(&mut d.draft.link);
                    }
                }
                if count > 0 {
                    self.save()?;
                }
                Ok(count)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::local::test_support::temp_dir;

    #[test]
    fn dag_has_ten_states_and_every_non_terminal_reaches_terminal() {
        assert_eq!(RecordPipelineState::ALL.len(), 10);
        assert!(RecordPipelineState::all_non_terminal_reach_terminal());
        assert!(RecordPipelineState::StoredSynced.is_terminal());
        assert!(RecordPipelineState::PurgedPrivacyRetro.is_terminal());
        assert!(RecordPipelineState::RejectedFilterOrRemote.is_terminal());
        assert!(!RecordPipelineState::LocalOnlyIndexed.is_terminal());
        assert!(RecordPipelineState::LocalOnlyIndexed.is_local_searchable());
        assert!(!RecordPipelineState::RawIngestedPreCore.is_local_searchable());
    }

    #[test]
    fn journal_persists_atomically_and_wipes_recent_on_privacy_lock() {
        let dir = temp_dir("staging_journal");
        let mut j = StagingJournal::open(&dir).unwrap();
        let e_old = j
            .enqueue_evaluation(
                "req-old".into(),
                "example.com".into(),
                "예전 안전한 메모".into(),
                "h1".into(),
                None,
                None,
                None,
                None,
                10_000,
            )
            .unwrap();
        let _e_new = j
            .enqueue_evaluation(
                "req-new".into(),
                "example.com".into(),
                "방금 적은 민감 내용".into(),
                "h2".into(),
                None,
                None,
                None,
                None,
                28_000,
            )
            .unwrap();
        let _d_new = j
            .enqueue_item_draft(
                "req-draft".into(),
                "짧은 상품 설명 초안".into(),
                "h3".into(),
                "https://example.com/item".into(),
                29_500,
            )
            .unwrap();
        assert_eq!(j.pending_counts(), (1, 2));
        // Duplicate request_id returns idempotently without incrementing sequence.
        let dup = j
            .enqueue_evaluation(
                "req-old".into(),
                "example.com".into(),
                "예전 안전한 메모".into(),
                "h1".into(),
                None,
                None,
                None,
                None,
                10_000,
            )
            .unwrap();
        assert_eq!(dup.local_id, e_old.local_id);

        // Reload from disk verifies atomic persistence.
        let mut reopened = StagingJournal::open(&dir).unwrap();
        assert_eq!(reopened.pending_counts(), (1, 2));
        let purged = reopened.purge_recent_on_privacy_lock(30_000, 5_000).unwrap();
        assert_eq!(purged.purged_entries, 2);
        assert_eq!(reopened.pending_counts(), (0, 1));
        assert!(reopened.get_by_request_id("req-old").is_some());
        assert!(reopened.get_by_request_id("req-new").is_none());
        assert!(reopened.get_by_request_id("req-draft").is_none());
    }

    #[test]
    fn seed_phrase_is_rejected_before_staging() {
        let mut j = StagingJournal::in_memory();
        let phrase = "abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon about";
        let err = j
            .enqueue_evaluation(
                "req-seed".into(),
                "wallet".into(),
                phrase.into(),
                "h".into(),
                None,
                None,
                None,
                None,
                1_000,
            )
            .unwrap_err();
        assert!(matches!(err, AppError::Rejected(_)));
    }

    #[test]
    fn crash_recovery_prompt_supports_resume_and_discard() {
        let dir = temp_dir("staging_crash_recovery");
        {
            let mut j = StagingJournal::open(&dir).unwrap();
            assert!(j.crash_recovery_prompt().is_none());
            j.enqueue_evaluation(
                "req-crash-1".into(),
                "shop.example".into(),
                "미병합 초안 1".into(),
                "hc1".into(),
                None,
                None,
                None,
                None,
                5_000,
            )
            .unwrap();
        }

        let mut reopened = StagingJournal::open(&dir).unwrap();
        let prompt = reopened.crash_recovery_prompt().unwrap();
        assert_eq!(prompt.pending_count, 1);
        assert!(prompt.option_1_resume.contains("#1"));
        assert!(prompt.option_2_discard.contains("#2"));
        assert_eq!(reopened.apply_crash_recovery(CrashRecoveryChoice::Resume).unwrap(), 1);
        assert_eq!(reopened.crash_recovery_prompt().unwrap().pending_count, 1);

        assert_eq!(reopened.apply_crash_recovery(CrashRecoveryChoice::Discard).unwrap(), 1);
        assert!(reopened.crash_recovery_prompt().is_none());
        let after_discard = StagingJournal::open(&dir).unwrap();
        assert!(after_discard.crash_recovery_prompt().is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
