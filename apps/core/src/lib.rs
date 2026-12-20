//! 평가 시스템 클라이언트 로직.
//! - 욕설 필터 -> 임베딩 -> 서버 저장 (submit)
//! - 질문 임베딩 -> 서버 벡터 검색 (search)
//! 임베딩·양자화·GGUF 캐시 코어는 Tier 1(`lv-core`)을 단일 원천으로 사용하고,
//! `embeddinggemma.rs`가 앱 상주 정책(`residency.rs`)과 대칭 계약(`SymmetricGemmaEmbedder`)만 연결한다.

pub mod analytic;
pub mod api;
pub mod commands;
pub mod course_summary;
pub mod course_nn_ledger;
pub mod distill_basket;
pub mod embedding;
pub mod embeddinggemma;
pub use lv_core::gemma_audio as embeddinggemma_audio;
pub use lv_core::gemma_embed;
pub use lv_core::gemma_vision;
pub use lv_core::qcache;
pub mod embeddinggemma_tokens {
    pub use lv_core::gemma_embed::GemmaTokenTable as TokenTable;
}
pub mod quant {
    pub use lv_core::quant::*;

    /// 지시서 4계층 텍스트 백본 피라미드 양자화 레시피 (`lv_core::quant::QuantRecipe::tiered_text_pyramid`).
    pub fn pyramid_v1() -> QuantRecipe {
        QuantRecipe::tiered_text_pyramid()
    }
}
pub mod error;
pub mod filter;
pub mod idle_distill;
pub mod idle_lexicon_worker;
pub mod items_draft;
pub mod laya;
pub mod local;
pub mod meta_runtime;
pub mod model_fetch;
pub mod nav_live;
pub mod nav_trials;
pub mod org_cost_book;
pub mod outbox;
pub mod pipeline;
pub mod qwen35;
pub mod queue;
pub mod residency;
pub mod session;
pub mod staging;
pub mod utils;
pub mod votes;
pub mod worker;

pub use api::{
    EvalBackend, HttpBackend, Match, MatchVerdict, SaveRequest, SaveResponse, SearchRequest, SearchResponse, Session,
    new_request_id, text_hash, StatusResponse, VerdictDto, VerdictsResponse, VoteRequest, VoteResponse, ANONYMOUS_HASH,
    ANONYMOUS_TOKEN, VERDICT_IDS_MAX,
};
pub use commands::{
    AppCore, AppInfo, AppStatus, CommandError, platform, FlushSummary, LocalMatchDto, LoginStartResult, LoginStatus, SearchArgs, SearchLocalArgs, SessionArgs, SessionInfo,
    SubmitArgs, SubmitResult, SyncArgs,
};
pub use embedding::{check_contract, Embedder, EMBEDDING_DIM};
pub use error::AppError;
pub use filter::{FilterSetting, LocalFilter, ProfanityFilter, SwitchFilter, Verdict};
pub use embeddinggemma::{
    weights_file, EmbedMode, EmbeddingGemma, LoadOptions, Part, SymmetricGemmaEmbedder, TEXT_WEIGHTS_FILE,
    TOKENIZER_FILE, WEIGHTS_FILE,
};
pub use residency::{Modalities, ResidencyReport, TowerState};
pub use quant::{Bits, Kernel, ProjGroup, QuantEncoder, QuantRecipe, QuantSetting, TowerQuantPlan};
pub use model_fetch::{DownloadArgs, FetchProgress, FetchState, FilterInfo, Installed, ModelFetcher, ModelStatus, Variant};
pub use pipeline::{
    merge_matches, Evaluator, MatchSource, MergedMatch, MergedSearch, SearchOptions, SubmitInput, SubmitOutcome, MAX_TEXT_BYTES,
    TOP_K_MAX, TOP_K_MIN,
};
pub use idle_distill::{
    recall_at_1, run_idle_distill, CanaryBaseline, CanaryReport, CanaryVerdict, GenerationPointer,
    GenerationStore, HoldGate, IdleDecision, IdleDistillConfig, IdleDistillScheduler, IdlePlan,
    IdleRunOutcome, IdleSignals,
};
pub use course_nn_ledger::{
    CourseNnLedger, GenerationMetrics, GenerationRecord, COURSE_NN_LEDGER_FILE,
};
pub use idle_lexicon_worker::{
    evaluate_lexicon_preload_gate, run_guarded_lexicon_synthesis,
    verify_synthesis_fact_gate, PreemptionHoldTracker, PreloadGateDecision,
    ScopedInteractiveHold, SynthesisFactVerdict, VerifiedValueSheet,
};
pub use local::{LocalDb, LocalMatch, LocalRecord, LocalState};
pub use meta_runtime::{
    verify_meta_head_manifest, MetaHeadManifest, MetaRuntime, META_CHAIN_FILE, META_HEADS_MANIFEST,
};
pub use nav_trials::{
    fork_choice_view, sync_nav_trials_store, sync_nav_trials_store_with_policy, ArmLease, FinishCourseResult,
    GroundingState, LiveForkBinding, LocalLocator, NavActionOutcome, NavAppSnapshot, NavCheckpointView,
    NavCourseView, NavForkChoiceView, NavLiveGuideView, NavPublicCourseView, NavSyncPolicy, NavSyncReport,
    NavTrialStore, PendingTrialRun, CITIZEN_FORBIDDEN_TERMS_16, LABEL_MATURE_MS,
};
pub use outbox::{ImportReport, Outbox};
pub use session::{SavedSession, SessionStore};
pub use staging::{RecordPipelineState, StagedEntry, StagedJournalState, StagedKind, StagingJournal};
pub use worker::{
    decide_residency_mode, fold_unique_phrases, run_vectorizer_cycle, CrossoverResidencyMode,
    Gm2pVectorCache, VectorizerCycleConfig, VectorizerCycleReport,
};
pub use queue::{FlushReport, OfflineQueue, ParentRef, SyncReport, SyncedItem};
pub use votes::{VoteFlushReport, VoteKind, VoteRecord, VoteState, VoteStore, VERDICT_TTL_MS};
pub use premium_discount_nav as nav;
pub use premium_discount_schema as schema;
pub use premium_discount_verdict as verdict;
pub use premium_discount_window as window;
