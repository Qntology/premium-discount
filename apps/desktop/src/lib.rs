//! premium.discount 데스크톱 앱: Tauri 창 하나가 화면(web/desktop/dist)을 보여 주고, 화면의 명령(`cmd_*`)을 앱 코어(상위 크레이트)에 연결한다.
//! 명령 계층(AppCore)은 프레임워크와 무관하므로 여기서는 감싸기만 한다. 설정은 settings.rs.
//! 데스크톱 창은 테두리 없는 투명 오버레이(tauri.conf.json)이고, 단계마다 크기 · 위치는 화면(web/desktop/stage.ts)이 바꾼다.
//!
//! 코어(모델 로드 약 2초)는 첫 명령이 올 때 만든다. 창은 바로 뜨고, 만들지 못하면(모델 폴더 없음 등)
//! 모델 명령(`cmd_model_*`) 말고는 not_ready 오류를 돌려주며, 화면이 원인과 "모델 내려받기"를 보여 준다.
//! 내려받기가 끝나면(설치 세대가 바뀌면) 다음 명령에서 코어를 다시 만든다.

mod browser_min;
mod companion;
mod overview;
mod settings;
mod tracker;

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use premium_discount_app::analytic::{run_analytic_report_without_embedder, AnalyticStore};
use premium_discount_app::api::text_hash;
use premium_discount_app::commands::{
    CloudSyncPolicy, EnqueueItemDraftArgs, EnqueueItemDraftResult, InteractiveHoldGuard, SupersedeArgs,
    SupersedeResult, VerdictsArgs, VerdictsResult, VoteArgs, VoteResult,
};
use premium_discount_app::nav::{accept_window_ms, ExploreCandidate, ForkHints, MarkType, StepKind};
use premium_discount_app::pipeline::{check_and_filter_standalone, SubmitInput};
use premium_discount_app::schema::contract::{NavArmChoiceArgs, NavCancelChoiceArgs, NavExecuteChoiceArgs};
use premium_discount_app::staging::{StagedJournalState, StagingJournal};
use premium_discount_app::worker::{run_vectorizer_cycle, Gm2pVectorCache, VectorizerCycleConfig};
use premium_discount_app::{
    platform, sync_nav_trials_store_with_policy, AppCore, AppError, AppInfo, AppStatus, CommandError,
    DownloadArgs, Embedder, EmbeddingGemma, EvalBackend, Evaluator, FetchProgress, FetchState,
    FilterSetting, FlushSummary, HttpBackend, Installed, LiveForkBinding, LoadOptions, LocalMatchDto,
    LoginStartResult, LoginStatus, MergedSearch, ModelFetcher, ModelStatus, NavAppSnapshot, NavForkChoiceView,
    NavSyncPolicy, NavSyncReport, NavTrialStore, Outbox, ResidencyReport, SavedSession, SearchArgs,
    SearchLocalArgs, SearchResponse, Session, SessionArgs, SessionInfo, SessionStore, SubmitArgs,
    SubmitOutcome, SubmitResult, SwitchFilter, SyncArgs, Variant,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use settings::Settings;
use tauri::{Emitter, Manager, State};

type Core = AppCore<HttpBackend, EmbeddingGemma, Arc<SwitchFilter>>;
const LOGIN_TTL: Duration = Duration::from_secs(900);

fn now_epoch_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

/// 코어의 상태. 실패는 기억하되, 그 뒤에 모델 설치가 끝났으면(세대가 바뀌면) 다시 만든다.
enum CoreState {
    Empty,
    Ready(Arc<Core>),
    Failed { error: String, generation: u64 },
}

struct CoreEmbedderRef(Arc<Core>);

impl Embedder for CoreEmbedderRef {
    fn embed(&self, text: &str) -> Result<Vec<f32>, AppError> {
        self.0.evaluator().embedder().embed(text)
    }

    fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, AppError> {
        self.0.evaluator().embedder().embed_batch(texts)
    }

    fn embed_batch_watched(
        &self,
        texts: &[&str],
        watch: Option<&premium_discount_app::embeddinggemma::EpochWatch<'_>>,
    ) -> Result<Vec<Vec<f32>>, AppError> {
        self.0.evaluator().embedder().embed_batch_watched(texts, watch)
    }

    fn token_count(&self, text: &str) -> Result<Option<usize>, AppError> {
        self.0.evaluator().embedder().token_count(text)
    }

    fn residency(&self) -> Option<ResidencyReport> {
        self.0.residency()
    }
}

struct Shell {
    settings: Result<Settings, String>,
    sync_policy: Arc<std::sync::RwLock<CloudSyncPolicy>>,
    backend: Option<HttpBackend>,
    session_store: Option<Arc<SessionStore>>,
    nav_trials: Option<Arc<Mutex<NavTrialStore>>>,
    staging: Arc<Mutex<StagingJournal>>,
    startup_analytic: tokio::sync::Mutex<Option<AnalyticStore>>,
    overview: Option<Arc<overview::OverviewCache>>,
    /// 모델 내려받기 (설정을 읽지 못했으면 없다)
    fetcher: Option<ModelFetcher>,
    /// 욕설 필터 모델(laya) 내려받기
    filter_fetcher: Option<ModelFetcher>,
    /// 지금 쓰는 욕설 필터 (사전으로 시작, laya가 있으면 바꾼다)
    filter: Arc<SwitchFilter>,
    /// 필터를 마지막으로 확인한 설치 세대
    filter_checked: tokio::sync::Mutex<Option<u64>>,
    /// items 초안 모델 내려받기와 엔진 (첫 요청 때 올린다)
    draft_fetcher: Option<ModelFetcher>,
    draft: Option<Arc<premium_discount_app::items_draft::DraftEngine>>,
    core: tokio::sync::Mutex<CoreState>,
    model_ready_flag: Arc<AtomicBool>,
    auto_download_blocked: Mutex<Option<String>>,
    active_cc: Arc<Mutex<Option<String>>>,
    last_context: Arc<Mutex<tracker::ActiveContextPayload>>,
    sync_notify: Arc<tokio::sync::Notify>,
    vectorize_notify: Arc<tokio::sync::Notify>,
    interactive_hold: Arc<AtomicUsize>,
    privacy_epoch: Arc<AtomicU64>,
    tracker_stop: Arc<AtomicBool>,
    pending_login: tokio::sync::Mutex<Option<(Session, Instant)>>,
    account_cache: tokio::sync::Mutex<(Option<String>, Option<String>)>,
}

impl Shell {
    fn info(&self) -> AppInfo {
        match &self.settings {
            Ok(s) => AppInfo { model_dir: s.model_dir.display().to_string(), data_dir: s.data_dir.display().to_string(), server_url: s.server_url.clone() },
            Err(_) => AppInfo::default(),
        }
    }

    fn generation(&self) -> u64 {
        self.fetcher.as_ref().map_or(0, |f| f.generation())
    }

    fn backend(&self) -> Result<&HttpBackend, CommandError> {
        self.backend.as_ref().ok_or_else(|| {
            CommandError::new("not_ready", self.settings.as_ref().err().cloned().unwrap_or_else(|| "백엔드를 초기화하지 못했습니다".into()))
        })
    }

    fn nav_store(&self) -> Result<&Arc<Mutex<NavTrialStore>>, CommandError> {
        self.nav_trials.as_ref().ok_or_else(|| {
            CommandError::new("not_ready", "로컬 코스 저장소를 열지 못했습니다")
        })
    }

    /// 설정이 허락하고 laya가 설치되어 있으면 필터를 laya로 바꾼다. 설치 세대가 바뀔 때만 다시 확인한다
    async fn refresh_filter(&self) {
        let (Ok(settings), Some(ff)) = (&self.settings, &self.filter_fetcher) else { return };
        if settings.filter == FilterSetting::Dictionary {
            return;
        }
        let generation = ff.generation();
        let mut checked = self.filter_checked.lock().await;
        if *checked == Some(generation) {
            return;
        }
        let dir = settings.filter_model_dir.clone();
        let bits = settings.quant.tower_bits(platform());
        match tauri::async_runtime::spawn_blocking(move || premium_discount_app::laya::open_filter(&dir, bits)).await {
            Ok(Some(Ok(f))) => self.filter.set(Arc::new(f), "laya"),
            Ok(Some(Err(e))) => eprintln!("laya 필터를 열지 못했습니다 (사전 필터를 씁니다): {e}"),
            Ok(None) => {}
            Err(e) => eprintln!("laya 필터 로드 작업이 끝나지 않았습니다: {e}"),
        }
        *checked = Some(generation);
    }

    /// 코어를 돌려준다. 처음 부를 때 만들고(동시에 여러 번 불려도 한 번만), 실패한 결과는 모델 설치가 끝날 때까지 기억한다.
    async fn core(&self) -> Result<Arc<Core>, CommandError> {
        self.refresh_filter().await;
        let mut state = self.core.lock().await;
        match &*state {
            CoreState::Ready(core) => return Ok(core.clone()),
            CoreState::Failed { error, generation } if *generation == self.generation() => {
                return Err(CommandError::new("not_ready", error.clone()))
            }
            _ => {}
        }
        let built = match (&self.settings, &self.backend) {
            (Ok(settings), Some(backend)) => build_core(
                settings,
                self.filter.clone(),
                backend.clone(),
                self.nav_trials.clone(),
                Arc::clone(&self.staging),
                Arc::clone(&self.sync_policy),
                Arc::clone(&self.interactive_hold),
                Arc::clone(&self.privacy_epoch),
                Arc::clone(&self.vectorize_notify),
            )
            .await
            .map_err(|e| e.to_string()),
            (Err(e), _) => Err(e.clone()),
            (_, None) => Err("HTTP 백엔드를 열지 못했습니다".into()),
        };
        match built {
            Ok(core) => {
                let core = Arc::new(core);
                *state = CoreState::Ready(core.clone());
                self.model_ready_flag.store(true, Ordering::Release);
                Ok(core)
            }
            Err(error) => {
                *state = CoreState::Failed { error: error.clone(), generation: self.generation() };
                Err(CommandError::new("not_ready", error))
            }
        }
    }

    /// 이미 만든 코어만 (만들고 있거나 없으면 None). 모델 상태 조회가 코어 만들기를 기다리지 않게 한다
    fn ready_core(&self) -> Option<Arc<Core>> {
        match &*self.core.try_lock().ok()? {
            CoreState::Ready(core) => Some(core.clone()),
            _ => None,
        }
    }

    fn fetcher(&self) -> Result<&ModelFetcher, CommandError> {
        self.fetcher.as_ref().ok_or_else(|| {
            CommandError::new("not_ready", self.settings.as_ref().err().cloned().unwrap_or_else(|| "설정을 읽지 못했습니다".into()))
        })
    }

    fn current_cc_or_fallback(&self, requested: Option<&str>) -> String {
        if let Some(raw) = requested {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
        self.active_cc
            .lock()
            .ok()
            .and_then(|g| g.clone())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "example.com".to_string())
    }
}

async fn build_core(
    settings: &Settings,
    filter: Arc<SwitchFilter>,
    backend: HttpBackend,
    nav_trials: Option<Arc<Mutex<NavTrialStore>>>,
    staging: Arc<Mutex<StagingJournal>>,
    sync_policy: Arc<std::sync::RwLock<CloudSyncPolicy>>,
    interactive_hold: Arc<AtomicUsize>,
    privacy_epoch: Arc<AtomicU64>,
    vectorize_notify: Arc<tokio::sync::Notify>,
) -> Result<Core, AppError> {
    // 모델 로드는 CPU를 오래 쓰므로 비동기 작업 스레드를 막지 않게 따로 돌린다
    let model_dir = settings.model_dir.clone();
    let plat = platform();
    let options = LoadOptions {
        modalities: settings.modalities,
        quant: settings.quant.recipe(plat),
        encoder: settings.quant.encoder(),
        tower_bits: settings.quant.tower_bits(plat),
        vision_quant: Some(settings.quant.vision_plan(plat)),
        audio_quant: Some(settings.quant.audio_plan(plat)),
        ..Default::default()
    };
    let embedder = tauri::async_runtime::spawn_blocking(move || EmbeddingGemma::load_with(&model_dir, options))
        .await
        .map_err(|e| AppError::Embed(format!("모델 로드 작업이 끝나지 않았습니다: {e}")))??;
    std::fs::create_dir_all(&settings.data_dir).map_err(|e| AppError::Storage(format!("데이터 폴더를 만들 수 없습니다 ({}): {e}", settings.data_dir.display())))?;
    let outbox = Outbox::open_with_staging(&settings.data_dir, staging).await?;
    let store = SessionStore::new(settings.data_dir.join("session.json"));
    let info = AppInfo { model_dir: settings.model_dir.display().to_string(), data_dir: settings.data_dir.display().to_string(), server_url: settings.server_url.clone() };
    // 웹 행동 분석 저장소 (사이트 주인이 받아 온 사건). 헤드리스 코어(apps/core/src/main.rs)와 같은 자리
    let analytic = AnalyticStore::open(settings.data_dir.join("analytic")).await?;
    let mut app_core = AppCore::new(Evaluator::new(backend, embedder, filter), outbox)
        .with_sync_policy(sync_policy)
        .with_runtime_handles(interactive_hold, privacy_epoch, vectorize_notify)
        .with_session_store(store)
        .with_info(info)
        .with_analytic(analytic);
    if let Some(nt) = nav_trials {
        app_core = app_core.with_nav_trials(nt);
    }
    Ok(app_core)
}

// 웹 행동 분석 (사이트 주인): 사이트 확인 · 받기 + 구조화 · 리포트 · 지우기. 인자는 상위 크레이트(premium-discount-schema)의 형식 그대로다
#[tauri::command]
async fn cmd_analytic_site(shell: State<'_, Shell>, args: premium_discount_app::commands::AnalyticSiteArgs) -> Result<serde_json::Value, CommandError> {
    shell.core().await?.cmd_analytic_site(args).await
}

#[tauri::command]
async fn cmd_analytic_sync(shell: State<'_, Shell>, args: premium_discount_app::commands::AnalyticSyncArgs) -> Result<serde_json::Value, CommandError> {
    shell.core().await?.cmd_analytic_sync(args).await
}

#[tauri::command]
async fn cmd_analytic_report(
    shell: State<'_, Shell>,
    args: premium_discount_app::commands::AnalyticReportArgs,
) -> Result<premium_discount_app::analytic::AnalyticReport, CommandError> {
    if let Some(core) = shell.ready_core() {
        return core.cmd_analytic_report(args).await;
    }
    let mut store_guard = shell.startup_analytic.lock().await;
    if store_guard.is_none() {
        if let Ok(s) = &shell.settings {
            if let Ok(opened) = AnalyticStore::open(s.data_dir.join("analytic")).await {
                *store_guard = Some(opened);
            }
        }
    }
    if let Some(store) = store_guard.as_ref() {
        let host = premium_discount_app::analytic::normalize_analytic_host(&args.host)?;
        return run_analytic_report_without_embedder(
            store,
            &host,
            &args.query,
            args.lang.as_deref().unwrap_or("ko"),
            now_epoch_ms(),
        )
        .await
        .map_err(CommandError::from);
    }
    drop(store_guard);
    shell.core().await?.cmd_analytic_report(args).await
}

#[tauri::command]
async fn cmd_analytic_forget(shell: State<'_, Shell>, args: premium_discount_app::commands::AnalyticForgetArgs) -> Result<serde_json::Value, CommandError> {
    shell.core().await?.cmd_analytic_forget(args).await
}

// ---- 명령: AppCore를 한 줄씩 감싼다. 이름과 인자(`args` 하나)는 화면의 web/desktop/commands.ts와 같다 ----

#[tauri::command]
async fn cmd_app_status(shell: State<'_, Shell>) -> Result<AppStatus, CommandError> {
    Ok(match shell.core().await {
        Ok(core) => core.cmd_app_status(),
        Err(e) => AppStatus::not_ready(e.message, shell.info()),
    })
}

// ---- 모델 명령: 코어(모델) 없이도 답한다 ----

#[tauri::command]
async fn cmd_model_status(shell: State<'_, Shell>) -> Result<ModelStatus, CommandError> {
    // 필터 모델을 막 받았으면 여기서 laya로 바꾼다 (세대가 같으면 바로 돌아온다)
    shell.refresh_filter().await;
    let mut status = shell.fetcher()?.status();
    status.residency = shell.ready_core().and_then(|c| c.residency());
    status.filter = shell.filter_fetcher.as_ref().map(|ff| {
        let mut info = ff.filter_info();
        info.active = shell.filter.name().into();
        info
    });
    status.draft = shell.draft_fetcher.as_ref().map(|d| {
        let mut info = d.filter_info();
        info.active = if shell.draft.as_ref().is_some_and(|e| e.loaded()) { "qwen".into() } else { String::new() };
        info
    });
    Ok(status)
}

#[tauri::command]
async fn cmd_model_download(shell: State<'_, Shell>, args: DownloadArgs) -> Result<FetchProgress, CommandError> {
    if !matches!(args.variant, Variant::Filter | Variant::Draft) {
        if let Ok(mut b) = shell.auto_download_blocked.lock() {
            *b = None;
        }
    }
    match args.variant {
        Variant::Filter => shell
            .filter_fetcher
            .as_ref()
            .map(|ff| ff.start(Variant::Filter))
            .ok_or_else(|| CommandError::new("not_ready", "필터 모델 내려받기를 쓸 수 없습니다 (설정 오류)")),
        Variant::Draft => shell
            .draft_fetcher
            .as_ref()
            .map(|d| d.start(Variant::Draft))
            .ok_or_else(|| CommandError::new("not_ready", "초안 모델 내려받기를 쓸 수 없습니다 (설정 오류)")),
        v => Ok(shell.fetcher()?.start(v)),
    }
}

#[tauri::command]
async fn cmd_model_download_cancel(shell: State<'_, Shell>) -> Result<FetchProgress, CommandError> {
    if let Ok(mut b) = shell.auto_download_blocked.lock() {
        *b = Some("사용자가 내려받기를 잠시 멈췄습니다".into());
    }
    for extra in [&shell.filter_fetcher, &shell.draft_fetcher].into_iter().flatten() {
        extra.cancel();
    }
    Ok(shell.fetcher()?.cancel())
}

#[tauri::command]
async fn cmd_item_draft(
    shell: State<'_, Shell>,
    args: premium_discount_app::items_draft::DraftArgs,
) -> Result<premium_discount_app::items_draft::ItemDraft, CommandError> {
    match &shell.draft {
        Some(engine) => engine.run(args).await,
        None => Err(CommandError::new("not_ready", "초안 모델을 쓸 수 없습니다 (설정 오류)")),
    }
}

#[tauri::command]
async fn cmd_enqueue_item_draft(
    shell: State<'_, Shell>,
    args: EnqueueItemDraftArgs,
) -> Result<EnqueueItemDraftResult, CommandError> {
    let trimmed = args.text.trim();
    if trimmed.is_empty() {
        return Err(CommandError::new("invalid_input", "페이지 글이 비었습니다"));
    }
    let hash = text_hash(trimmed);
    let req_id = format!("draft-{}", &hash[..24.min(hash.len())]);
    let result = {
        let mut guard = shell.staging.lock().map_err(|_| CommandError::new("storage", "staging lock poisoned"))?;
        if let Some(done) = guard.completed_draft(&req_id).cloned() {
            EnqueueItemDraftResult {
                request_id: done.request_id,
                local_id: done.local_id,
                status: "completed",
                draft: Some(done.draft),
            }
        } else {
            let entry = guard.enqueue_item_draft(req_id, trimmed.to_string(), hash, args.link, now_epoch_ms())?;
            EnqueueItemDraftResult {
                request_id: entry.request_id,
                local_id: entry.local_id,
                status: match entry.state {
                    StagedJournalState::PendingDraftLlm => "pending_draft_llm",
                    StagedJournalState::PendingVectorize => "pending_vectorize",
                    _ => "queued",
                },
                draft: None,
            }
        }
    };
    shell.vectorize_notify.notify_one();
    Ok(result)
}

#[tauri::command]
async fn cmd_submit_evaluation(shell: State<'_, Shell>, args: SubmitArgs) -> Result<SubmitResult, CommandError> {
    let input: SubmitInput = args.into();
    let Some(checked) = check_and_filter_standalone(&input, shell.filter.as_ref())? else {
        return Ok(SubmitOutcome::Blocked.into());
    };
    if let Some(core) = shell.ready_core() {
        let outbox = core.outbox_lock().read().await;
        if let Some(row) = outbox.get(&checked.request_id).await? {
            let outcome = match row.state {
                premium_discount_app::LocalState::Queued => SubmitOutcome::Queued { local_id: row.local_id },
                premium_discount_app::LocalState::Pending => SubmitOutcome::Accepted(premium_discount_app::SaveResponse {
                    id: row.id.unwrap_or_default(),
                    root: row.root.unwrap_or_default(),
                    ref_: row.ref_,
                    from: row.from.unwrap_or_default(),
                    status: Some("pending".into()),
                }),
                premium_discount_app::LocalState::Stored | premium_discount_app::LocalState::Missing => {
                    SubmitOutcome::Saved(premium_discount_app::SaveResponse {
                        id: row.id.unwrap_or_default(),
                        root: row.root.unwrap_or_default(),
                        ref_: row.ref_,
                        from: row.from.unwrap_or_default(),
                        status: Some("stored".into()),
                    })
                }
                premium_discount_app::LocalState::Rejected | premium_discount_app::LocalState::Failed => {
                    return Err(CommandError::new(
                        "rejected",
                        row.reason.unwrap_or_else(|| format!("server status {}", row.state.as_str())),
                    ));
                }
            };
            return Ok(outcome.into());
        }
    }
    let entry = shell
        .staging
        .lock()
        .map_err(|_| CommandError::new("storage", "staging lock poisoned"))?
        .enqueue_evaluation(
            checked.request_id,
            checked.cc,
            checked.text,
            checked.text_hash,
            checked.from,
            checked.to,
            checked.bcc,
            checked.parent,
            now_epoch_ms(),
        )?;
    shell.vectorize_notify.notify_one();
    Ok(SubmitOutcome::Queued { local_id: entry.local_id }.into())
}

#[tauri::command]
async fn cmd_sync_cache(shell: State<'_, Shell>, args: Option<SyncArgs>) -> Result<Vec<Value>, CommandError> {
    let args = args.unwrap_or(SyncArgs { since: 0 });
    if let Some(core) = shell.ready_core() {
        return core.cmd_sync_cache(args).await;
    }
    let rows = shell
        .staging
        .lock()
        .map_err(|_| CommandError::new("storage", "staging lock poisoned"))?
        .cache_rows_since(args.since);
    Ok(rows)
}

#[tauri::command]
async fn cmd_search_local(shell: State<'_, Shell>, args: SearchLocalArgs) -> Result<Vec<LocalMatchDto>, CommandError> {
    let _hold = InteractiveHoldGuard::enter(&shell.interactive_hold);
    shell.core().await?.cmd_search_local(args).await
}

#[tauri::command]
async fn cmd_search_remote(shell: State<'_, Shell>, args: SearchArgs) -> Result<SearchResponse, CommandError> {
    let _hold = InteractiveHoldGuard::enter(&shell.interactive_hold);
    shell.core().await?.cmd_search_remote(args).await
}

#[tauri::command]
async fn cmd_search_merged(shell: State<'_, Shell>, args: SearchArgs) -> Result<MergedSearch, CommandError> {
    let _hold = InteractiveHoldGuard::enter(&shell.interactive_hold);
    shell.core().await?.cmd_search_merged(args).await
}

#[tauri::command]
async fn cmd_flush_outbox(shell: State<'_, Shell>) -> Result<FlushSummary, CommandError> {
    let policy = *shell.sync_policy.read().unwrap_or_else(|p| p.into_inner());
    if policy.auto_cloud_sync {
        shell.sync_notify.notify_one();
    }
    shell.core().await?.cmd_flush_outbox_with_consent(policy.auto_cloud_sync).await
}

// 추천 / 비추천과 전역 판정. 코어(apps/core/src/commands.rs)와 화면(web/desktop/commands.ts)에는 있었지만 여기에 등록되지 않아
// Tauri 창에서는 투표가 unknown command 로 실패했다. 인자 형식은 상위 크레이트의 VoteArgs · VerdictsArgs 그대로다.
#[tauri::command]
async fn cmd_vote(shell: State<'_, Shell>, args: VoteArgs) -> Result<VoteResult, CommandError> {
    shell.core().await?.cmd_vote(args).await
}

/// 신구 대체 보고 (premium-discount-relay 의 비교 결과). 서버가 받으면 옛 평가의 판정 캐시가 곧바로 discount(−2, superseded)
#[tauri::command]
async fn cmd_supersede(shell: State<'_, Shell>, args: SupersedeArgs) -> Result<SupersedeResult, CommandError> {
    shell.core().await?.cmd_supersede(args).await
}

#[tauri::command]
async fn cmd_verdicts(shell: State<'_, Shell>, args: VerdictsArgs) -> Result<VerdictsResult, CommandError> {
    shell.core().await?.cmd_verdicts(args).await
}

/// 모델 없이도 로그인 상태를 조회/검증할 수 있도록 셸의 공유 HttpBackend + SessionStore를 사용한다.
#[tauri::command]
async fn cmd_session(shell: State<'_, Shell>, args: Option<SessionArgs>) -> Result<SessionInfo, CommandError> {
    let args = args.unwrap_or_default();
    let backend = shell.backend()?;
    if args.verify && !backend.session().is_anonymous() {
        if let Ok(status) = backend.session_status(&backend.session()).await {
            if status.state == "signed_in" {
                let mut acc = shell.account_cache.lock().await;
                if let Some(addr) = status.address {
                    acc.0 = Some(addr);
                }
                acc.1 = None;
                if shell.sync_policy.read().map(|p| p.auto_cloud_sync).unwrap_or(false) {
                    shell.sync_notify.notify_one();
                }
            } else {
                backend.set_session(Session::anonymous());
                if let Some(store) = &shell.session_store {
                    let _ = store.clear();
                }
                let mut acc = shell.account_cache.lock().await;
                acc.0 = None;
                acc.1 = Some("로그인이 만료되어 로그아웃했습니다. 다시 로그인하세요.".into());
            }
        }
    }
    let acc = shell.account_cache.lock().await;
    let signed_in = !backend.session().is_anonymous();
    Ok(SessionInfo {
        state: if signed_in { "signed_in" } else { "anonymous" },
        address: if signed_in { acc.0.clone() } else { None },
        warning: acc.1.clone(),
    })
}

#[tauri::command]
async fn cmd_login_start(shell: State<'_, Shell>) -> Result<LoginStartResult, CommandError> {
    let issued = shell.backend()?.session_start().await?;
    *shell.pending_login.lock().await = Some((Session { hash: issued.hash, token: issued.token }, Instant::now()));
    Ok(LoginStartResult { address: issued.address, mailto: issued.mailto, expires_in_sec: LOGIN_TTL.as_secs() })
}

#[tauri::command]
async fn cmd_login_status(shell: State<'_, Shell>, app: tauri::AppHandle) -> Result<LoginStatus, CommandError> {
    let status = |state: &'static str, address: Option<String>, remaining: Option<u64>, warning: Option<String>| LoginStatus { state, address, remaining_sec: remaining, warning };
    let mut pending = shell.pending_login.lock().await;
    let Some((session, started)) = pending.as_ref().cloned() else {
        return Ok(status("none", None, None, None));
    };
    let elapsed = started.elapsed();
    if elapsed >= LOGIN_TTL {
        *pending = None;
        return Ok(status("expired", None, None, None));
    }
    let remaining = (LOGIN_TTL - elapsed).as_secs();
    let backend = shell.backend()?;
    let st = backend.session_status(&session).await?;
    match st.state.as_str() {
        "signed_in" => {
            let address = st.address;
            backend.set_session(session.clone());
            let mut warning = None;
            if let Some(store) = &shell.session_store {
                let saved = SavedSession { hash: session.hash, token: session.token, address: address.clone() };
                if let Err(e) = store.save(&saved) {
                    warning = Some(format!("로그인했지만 이 기기에 저장하지 못했습니다. 앱을 다시 켜면 로그아웃됩니다 ({e})"));
                }
            }
            {
                let mut acc = shell.account_cache.lock().await;
                acc.0 = address.clone();
                acc.1 = None;
            }
            *pending = None;
            drop(pending);

            // 동의(`auto_cloud_sync == true`)가 켜진 경우에만 로그인 직후 자동 클라우드 동기화를 수행한다.
            let policy = *shell.sync_policy.read().unwrap_or_else(|p| p.into_inner());
            if let Some(nav_store) = &shell.nav_trials {
                if policy.auto_cloud_sync || policy.allow_public_ghost_fetch {
                    let cur_cc = shell.current_cc_or_fallback(None);
                    let _ = sync_nav_trials_store_with_policy(
                        nav_store.as_ref(),
                        backend,
                        Some(&cur_cc),
                        now_epoch_ms(),
                        NavSyncPolicy {
                            allow_cloud_upload: policy.auto_cloud_sync,
                            allow_public_fetch: policy.allow_public_ghost_fetch,
                        },
                    )
                    .await;
                    if let Ok(guard) = nav_store.lock() {
                        let snap = guard.snapshot(&cur_cc, now_epoch_ms());
                        let _ = app.emit("pd://nav-state", &snap);
                    }
                }
            }
            if policy.auto_cloud_sync {
                shell.sync_notify.notify_one();
            }
            Ok(status("signed_in", address, None, warning))
        }
        "pending" => Ok(status("pending", None, Some(remaining), None)),
        _ => {
            *pending = None;
            Ok(status("expired", None, None, None))
        }
    }
}

#[tauri::command]
async fn cmd_logout(shell: State<'_, Shell>) -> Result<SessionInfo, CommandError> {
    let backend = shell.backend()?;
    backend.set_session(Session::anonymous());
    *shell.pending_login.lock().await = None;
    {
        let mut acc = shell.account_cache.lock().await;
        acc.0 = None;
        acc.1 = None;
    }
    if let Some(store) = &shell.session_store {
        let _ = store.clear();
    }
    Ok(SessionInfo { state: "anonymous", address: None, warning: None })
}

#[derive(serde::Deserialize)]
struct CoachmarkWindowPolicyArgs {
    dormant_noactivate: bool,
    exclude_from_capture: bool,
}

#[derive(serde::Serialize)]
struct CoachmarkWindowPolicyResult {
    applied: bool,
    exclude_from_capture: bool,
    dormant_noactivate: bool,
}

#[derive(serde::Deserialize)]
struct CoachmarkTargetInput {
    id: usize,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    #[serde(default)]
    corner_r: f32,
    #[serde(default)]
    visible_ratio: f32,
    #[serde(default)]
    dashed: bool,
    #[serde(default)]
    trap: bool,
    #[serde(default)]
    commit_guard: bool,
    #[serde(default)]
    unavailable: bool,
    #[serde(default)]
    advance_on: bool,
    #[serde(default = "default_confidence_true")]
    confidence_sufficient: bool,
    #[serde(default)]
    illusion: Option<premium_discount_app::nav::coachmark::IllusionBadgeKind>,
}

fn default_confidence_true() -> bool {
    true
}

#[derive(serde::Deserialize)]
struct CoachmarkPlanArgs {
    surface: premium_discount_app::nav::coachmark::CoachSurfaceKind,
    has_open_modal_dialog: bool,
    viewport_w: f32,
    viewport_h: f32,
    bg_rgb: [u8; 3],
    palette: premium_discount_app::nav::coachmark::PaletteMode,
    privacy: premium_discount_app::nav::coachmark::PrivacyMode,
    screen_reader_active: bool,
    targets: Vec<CoachmarkTargetInput>,
    #[serde(default)]
    destructive: Vec<premium_discount_app::nav::coachmark::PxBox>,
    #[serde(default)]
    selector_heal: Option<(f32, f32, bool)>,
}

#[derive(serde::Serialize)]
struct CoachmarkPlanResponse {
    policy: premium_discount_app::nav::coachmark::SurfaceRenderPolicy,
    cutout_union: premium_discount_app::nav::coachmark::RectilinearUnionResult,
    guard_fences: Vec<premium_discount_app::nav::coachmark::GuardFenceStrip>,
    optics: Vec<premium_discount_app::nav::coachmark::RingOpticsSpec>,
    rail_cards: Vec<premium_discount_app::nav::coachmark::RailCardPlacement>,
    steps: Vec<Option<premium_discount_app::nav::coachmark::CoachmarkStepCard>>,
    heal: Option<premium_discount_app::nav::coachmark::SelectorHealDecision>,
}

#[tauri::command]
fn cmd_coachmark_window_policy(window: tauri::Window, args: CoachmarkWindowPolicyArgs) -> CoachmarkWindowPolicyResult {
    #[cfg(target_os = "windows")]
    let applied = match window.hwnd() {
        Ok(hwnd) => {
            let h = hwnd.0 as isize;
            let aff = premium_discount_app::window::apply_display_affinity(h, args.exclude_from_capture);
            let sty = premium_discount_app::window::apply_noactivate_ex_style(
                h,
                premium_discount_app::window::LayerFlags {
                    click_through: false,
                    topmost: true,
                    typing: !args.dormant_noactivate,
                },
            );
            aff || sty
        }
        Err(_) => false,
    };
    #[cfg(not(target_os = "windows"))]
    let applied = {
        let _ = &window;
        false
    };
    CoachmarkWindowPolicyResult {
        applied,
        exclude_from_capture: args.exclude_from_capture,
        dormant_noactivate: args.dormant_noactivate,
    }
}

#[tauri::command]
fn cmd_coachmark_plan(args: CoachmarkPlanArgs) -> CoachmarkPlanResponse {
    use premium_discount_app::nav::coachmark::*;
    let policy = surface_render_policy(args.surface, args.has_open_modal_dialog);
    let mut holes = Vec::with_capacity(args.targets.len());
    let mut guard_fences = Vec::new();
    let mut optics = Vec::with_capacity(args.targets.len());
    let mut anchors = Vec::with_capacity(args.targets.len());
    let mut steps = Vec::with_capacity(args.targets.len());

    for (idx, t) in args.targets.iter().enumerate() {
        let b = PxBox { x: t.x, y: t.y, w: t.w, h: t.h };
        let clamped = clamp_cutout_with_guard_fence(b, &args.destructive, DEFAULT_STAGE_PADDING_PX, GUARD_FENCE_RADIUS_PX);
        holes.push(clamped.hole);
        guard_fences.extend(clamped.guard_fences);
        optics.push(solve_ring_optics(args.bg_rgb, t.w, t.h, t.corner_r, t.dashed || t.trap || t.unavailable));
        let badge = t.illusion.unwrap_or(IllusionBadgeKind::None);
        anchors.push(RailAnchor { id: t.id, cx: b.cx(), cy: b.cy(), badge });
        steps.push(plan_coachmark_step(
            idx,
            args.privacy.clone(),
            t.visible_ratio,
            if t.trap {
                premium_discount_app::verdict::Tier::Discount
            } else {
                premium_discount_app::verdict::Tier::Premium
            },
            args.palette,
            t.commit_guard,
            t.unavailable,
            t.trap,
            t.confidence_sufficient,
            t.advance_on,
            args.screen_reader_active,
            badge,
        ));
    }

    let cutout_union = rectilinear_union_evenodd_path(args.viewport_w, args.viewport_h, &holes, 6.0);
    let rail_cards = solve_boundary_rails(&anchors, args.viewport_w, args.viewport_h, 240.0, 68.0, 10.0, 58.0, 16.0);
    let heal = args.selector_heal.map(|(raw, margin, flat)| evaluate_selector_heal(raw, margin, flat));

    CoachmarkPlanResponse { policy, cutout_union, guard_fences, optics, rail_cards, steps, heal }
}

// ---- 모델 · 로그인 비의존 오버뷰 / 체크포인트 · 코스 / OS 오버레이 정책 ----

#[derive(Deserialize)]
struct CcOverviewArgs {
    cc: String,
}

#[tauri::command]
async fn cmd_cc_overview(shell: State<'_, Shell>, args: CcOverviewArgs) -> Result<Value, CommandError> {
    let ov = shell
        .overview
        .as_ref()
        .ok_or_else(|| CommandError::new("not_ready", "오버뷰 캐시가 없습니다"))?;
    ov.get(&args.cc)
        .await
        .map_err(|e| CommandError::new("offline", e))
}

#[derive(Deserialize, Default)]
struct NavStateArgs {
    cc: Option<String>,
}

#[derive(Serialize)]
struct NavStateResponse {
    snapshot: NavAppSnapshot,
    context: tracker::ActiveContextPayload,
    model_ready: bool,
    signed_in: bool,
    auto_download_enabled: bool,
    auto_download_blocked: Option<String>,
    auto_cloud_sync: bool,
    allow_public_ghost_fetch: bool,
}

#[derive(Deserialize)]
struct SyncSettingsArgs {
    auto_cloud_sync: Option<bool>,
    allow_public_ghost_fetch: Option<bool>,
}

#[derive(Serialize)]
struct SyncSettingsResult {
    auto_cloud_sync: bool,
    allow_public_ghost_fetch: bool,
    promoted: usize,
}

#[tauri::command]
async fn cmd_sync_settings(shell: State<'_, Shell>, args: SyncSettingsArgs, app: tauri::AppHandle) -> Result<SyncSettingsResult, CommandError> {
    let (prev_upload, next_policy) = {
        let mut policy = shell
            .sync_policy
            .write()
            .map_err(|_| CommandError::new("storage", "sync policy lock poisoned"))?;
        let prev = policy.auto_cloud_sync;
        if let Some(v) = args.auto_cloud_sync {
            policy.auto_cloud_sync = v;
        }
        if let Some(v) = args.allow_public_ghost_fetch {
            policy.allow_public_ghost_fetch = v;
        }
        (prev, *policy)
    };
    if let Ok(s) = &shell.settings {
        let mut cloned = s.clone();
        cloned.auto_cloud_sync = next_policy.auto_cloud_sync;
        cloned.allow_public_ghost_fetch = next_policy.allow_public_ghost_fetch;
        cloned.persist_sync_flags().map_err(|e| CommandError::new("storage", e))?;
    }
    let mut promoted = 0;
    if !prev_upload && next_policy.auto_cloud_sync {
        if let Some(core) = shell.ready_core() {
            promoted = core.outbox_lock().write().await.promote_local_only_to_queued().await?;
        }
        shell.sync_notify.notify_one();
    }
    let cc = shell.current_cc_or_fallback(None);
    if let Some(ns) = &shell.nav_trials {
        if let Ok(g) = ns.lock() {
            let _ = app.emit("pd://nav-state", &g.snapshot(&cc, now_epoch_ms()));
        }
    }
    Ok(SyncSettingsResult {
        auto_cloud_sync: next_policy.auto_cloud_sync,
        allow_public_ghost_fetch: next_policy.allow_public_ghost_fetch,
        promoted,
    })
}

#[tauri::command]
async fn cmd_nav_state(shell: State<'_, Shell>, args: Option<NavStateArgs>) -> Result<NavStateResponse, CommandError> {
    let cc = shell.current_cc_or_fallback(args.as_ref().and_then(|a| a.cc.as_deref()));
    let store = shell.nav_store()?;
    let now = now_epoch_ms();
    let policy = *shell.sync_policy.read().unwrap_or_else(|p| p.into_inner());
    let signed_in = shell.backend.as_ref().is_some_and(|b| !b.session().is_anonymous());
    let needs_refresh = store
        .lock()
        .ok()
        .and_then(|g| g.needs_public_refresh(&cc, now));
    if policy.allow_public_ghost_fetch || (signed_in && policy.auto_cloud_sync) {
        if let (Some(app_h), Some(backend)) = (needs_refresh, shell.backend.as_ref()) {
            if let Ok(resp) = premium_discount_app::EvalBackend::nav_trials_get(backend, &app_h).await {
                if let Ok(mut g) = store.lock() {
                    g.apply_remote_get(&app_h, resp, now);
                }
            }
        }
    }
    let snapshot = store
        .lock()
        .map_err(|_| CommandError::new("storage", "nav store lock poisoned"))?
        .snapshot(&cc, now);
    let mut context = shell
        .last_context
        .lock()
        .map(|g| g.clone())
        .unwrap_or_default();
    let m_ready = shell.model_ready_flag.load(Ordering::Acquire);
    context.model_ready = m_ready;
    let auto_download_enabled = shell.settings.as_ref().is_ok_and(|s| s.auto_download_model);
    let auto_download_blocked = shell.auto_download_blocked.lock().ok().and_then(|g| g.clone());
    Ok(NavStateResponse {
        snapshot,
        context,
        model_ready: m_ready,
        signed_in,
        auto_download_enabled,
        auto_download_blocked,
        auto_cloud_sync: policy.auto_cloud_sync,
        allow_public_ghost_fetch: policy.allow_public_ghost_fetch,
    })
}

#[derive(Deserialize)]
struct NavRecordCheckpointArgs {
    cc: String,
    kind: Option<String>,
    label: String,
    template: Option<String>,
    committed: Option<bool>,
}

#[tauri::command]
async fn cmd_nav_record_checkpoint(shell: State<'_, Shell>, args: NavRecordCheckpointArgs, app: tauri::AppHandle) -> Result<NavAppSnapshot, CommandError> {
    let cc = shell.current_cc_or_fallback(Some(&args.cc));
    let label = args.label.trim();
    if label.is_empty() {
        return Err(CommandError::new("invalid_input", "체크포인트 이름을 입력하세요"));
    }
    let kind = match args.kind.as_deref().unwrap_or("region").to_ascii_lowercase().as_str() {
        "screen" => StepKind::Screen,
        "page" => StepKind::Page,
        "element" => StepKind::Element,
        _ => StepKind::Region,
    };
    let tpl = args.template.unwrap_or_else(|| format!("manual:{}", label.to_ascii_lowercase()));
    let now = now_epoch_ms();
    let store = shell.nav_store()?;
    let snap = {
        let mut g = store.lock().map_err(|_| CommandError::new("storage", "nav store lock poisoned"))?;
        let _ = g.record_action(&cc, kind, &tpl, label, None, args.committed.unwrap_or(false), now, &[]);
        g.snapshot(&cc, now)
    };
    let _ = app.emit("pd://nav-state", &snap);
    Ok(snap)
}

#[derive(Deserialize)]
struct NavFinishCourseArgs {
    cc: String,
    mark: Option<String>,
}

#[derive(Serialize)]
struct NavFinishCourseResponse {
    result: premium_discount_app::FinishCourseResult,
    snapshot: NavAppSnapshot,
}

#[tauri::command]
async fn cmd_nav_finish_course(shell: State<'_, Shell>, args: NavFinishCourseArgs, app: tauri::AppHandle) -> Result<NavFinishCourseResponse, CommandError> {
    let cc = shell.current_cc_or_fallback(Some(&args.cc));
    let mark = match args.mark.as_deref() {
        Some("premium") => Some(MarkType::Premium),
        Some("discount") => Some(MarkType::Discount),
        _ => None,
    };
    let now = now_epoch_ms();
    let store = shell.nav_store()?;

    // 라벨 임베딩은 명령 경로에서 동기 실행하지 않고 백그라운드 벡터화 워커에 위임한다.
    let result = {
        let mut g = store.lock().map_err(|_| CommandError::new("storage", "nav store lock poisoned"))?;
        g.finish_course(&cc, mark, now, None)?
    };

    shell.vectorize_notify.notify_one();
    let auto_upload = shell.sync_policy.read().map(|p| p.auto_cloud_sync).unwrap_or(false);
    if auto_upload && shell.backend.as_ref().is_some_and(|b| !b.session().is_anonymous()) {
        shell.sync_notify.notify_one();
    }
    let snapshot = store
        .lock()
        .map_err(|_| CommandError::new("storage", "nav store lock poisoned"))?
        .snapshot(&cc, now);
    let _ = app.emit("pd://nav-state", &snapshot);
    Ok(NavFinishCourseResponse { result, snapshot })
}

#[derive(Deserialize)]
struct NavPinCourseArgs {
    cc: String,
    course: String,
    pinned: bool,
}

#[tauri::command]
async fn cmd_nav_pin_course(shell: State<'_, Shell>, args: NavPinCourseArgs, app: tauri::AppHandle) -> Result<NavAppSnapshot, CommandError> {
    let cc = shell.current_cc_or_fallback(Some(&args.cc));
    let now = now_epoch_ms();
    let store = shell.nav_store()?;
    let snap = {
        let mut g = store.lock().map_err(|_| CommandError::new("storage", "nav store lock poisoned"))?;
        let _ = g.pin_course(&cc, &args.course, args.pinned)?;
        g.snapshot(&cc, now)
    };
    let _ = app.emit("pd://nav-state", &snap);
    Ok(snap)
}

#[derive(Deserialize)]
struct NavForkChoicesArgs {
    cc: Option<String>,
    #[serde(default)]
    screen_reader: bool,
    #[serde(default)]
    explore: Vec<ExploreCandidate>,
    #[serde(default)]
    bindings: Vec<LiveForkBinding>,
    #[serde(default)]
    calm_compass: bool,
    #[serde(default)]
    bank_page: u8,
}

#[derive(Serialize)]
struct NavForkChoicesResponse {
    choices: Vec<NavForkChoiceView>,
    accept_window_ms: u32,
}

/// 무모델 NavRuntime 경로: 현재 활성 주행에서 객관식 갈림길을 계산하고 3단 그라운딩 DTO 를 만든다.
#[tauri::command]
async fn cmd_nav_fork_choices(shell: State<'_, Shell>, args: NavForkChoicesArgs) -> Result<NavForkChoicesResponse, CommandError> {
    let cc = shell.current_cc_or_fallback(args.cc.as_deref());
    let now = now_epoch_ms();
    let accept_ms = accept_window_ms(args.screen_reader).min(u32::MAX as u64) as u32;
    let store = shell.nav_store()?;
    let mut g = store.lock().map_err(|_| CommandError::new("storage", "nav store lock poisoned"))?;
    let hints = ForkHints {
        screen_reader: args.screen_reader,
        explore: &args.explore,
        bank_page: args.bank_page,
        ..ForkHints::default()
    };
    let choices = g.fork_choices_for(&cc, now, &hints).unwrap_or_default();
    let bindings: std::collections::BTreeMap<String, LiveForkBinding> = args
        .bindings
        .into_iter()
        .map(|b| (b.step_id.clone(), b))
        .collect();
    let views = g.fork_choice_views(&choices, &bindings, args.calm_compass, accept_ms);
    g.set_fork_choices(choices);
    g.set_fork_views(views.clone());
    Ok(NavForkChoicesResponse {
        choices: views,
        accept_window_ms: accept_ms,
    })
}

#[derive(Serialize)]
struct NavArmChoiceResponse {
    arm_seq: u64,
    slot: u8,
    step_id: String,
    screen_rect: [i32; 4],
    commit_guard: bool,
    adjacent_destructive: bool,
    tts_preview: String,
    accept_window_ms: u32,
    expires_at_ms: i64,
}

#[tauri::command]
async fn cmd_nav_arm_choice(shell: State<'_, Shell>, args: NavArmChoiceArgs) -> Result<NavArmChoiceResponse, CommandError> {
    let now = now_epoch_ms();
    let screen_reader = premium_discount_app::window::is_screen_reader_active();
    let ttl = accept_window_ms(screen_reader).min(i64::MAX as u64) as i64;
    let accept_ms = ttl.min(u32::MAX as i64) as u32;
    let store = shell.nav_store()?;
    let mut g = store.lock().map_err(|_| CommandError::new("storage", "nav store lock poisoned"))?;
    let view = g
        .fork_views()
        .iter()
        .find(|v| v.slot == args.slot)
        .cloned()
        .ok_or_else(|| CommandError::new("invalid_input", "invalid_slot"))?;
    if !view.armable {
        return Err(CommandError::new("invalid_input", "unbound_ghost_hint"));
    }
    let lease = g
        .arm_choice(
            args.slot,
            args.expected_surface_sig,
            view.screen_rect.unwrap_or([0, 0, 0, 0]),
            view.adjacent_destructive,
            now,
            ttl,
        )
        .map_err(|e| CommandError::new("invalid_input", e.to_string()))?;
    Ok(NavArmChoiceResponse {
        arm_seq: lease.arm_seq,
        slot: lease.slot,
        step_id: lease.step_id,
        screen_rect: lease.screen_rect,
        commit_guard: lease.commit_guard,
        adjacent_destructive: lease.adjacent_destructive,
        tts_preview: view.tts_preview,
        accept_window_ms: accept_ms,
        expires_at_ms: lease.expires_at_ms,
    })
}

#[derive(Serialize)]
struct NavExecuteChoiceResponse {
    executed: bool,
    dispatch_kind: String,
    transition_state: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

#[tauri::command]
async fn cmd_nav_execute_choice(
    shell: State<'_, Shell>,
    args: NavExecuteChoiceArgs,
) -> Result<NavExecuteChoiceResponse, CommandError> {
    let now = now_epoch_ms();
    let store = shell.nav_store()?;
    let mut g = store.lock().map_err(|_| CommandError::new("storage", "nav store lock poisoned"))?;
    let active = g
        .active_arm()
        .cloned()
        .ok_or_else(|| CommandError::new("invalid_input", "stale_arm_lease"))?;
    if active.arm_seq != args.arm_seq {
        return Err(CommandError::new("invalid_input", "stale_arm_lease"));
    }
    let confirm = args.confirm_mode.as_deref().unwrap_or("tap");
    if active.commit_guard && !matches!(confirm, "hold_350ms" | "voice") {
        return Err(CommandError::new("invalid_input", "commit_guard_hold_required"));
    }
    let lease = g
        .take_arm_for_execute(args.arm_seq, now)
        .map_err(|e| CommandError::new("invalid_input", e.to_string()))?;
    // Phase 3 ActuatorWorker(Realize → ScrollIntoView → unobscure_scroll → inside_modal → UIA 패턴)는
    // 아직 연결되지 않았다. Lease 검증·소비까지는 완결하고 실행은 명시적으로 실패를 돌려준다.
    let _ = lease;
    Ok(NavExecuteChoiceResponse {
        executed: false,
        dispatch_kind: "none".into(),
        transition_state: "recovery_needed".into(),
        error: Some("actuator_not_wired".into()),
    })
}

#[derive(Serialize)]
struct NavCancelChoiceResponse {
    canceled: bool,
    spotlight_hidden: bool,
}

#[tauri::command]
async fn cmd_nav_cancel_choice(
    shell: State<'_, Shell>,
    args: NavCancelChoiceArgs,
) -> Result<NavCancelChoiceResponse, CommandError> {
    let store = shell.nav_store()?;
    let mut g = store.lock().map_err(|_| CommandError::new("storage", "nav store lock poisoned"))?;
    let canceled = match args.arm_seq {
        Some(seq) => g.active_arm().is_some_and(|l| l.arm_seq == seq) && g.cancel_arm(),
        None => g.cancel_arm(),
    };
    Ok(NavCancelChoiceResponse {
        canceled,
        spotlight_hidden: true,
    })
}

#[derive(Serialize)]
struct NavSyncResponse {
    report: NavSyncReport,
    snapshot: NavAppSnapshot,
}

#[tauri::command]
async fn cmd_nav_sync(shell: State<'_, Shell>, args: Option<NavStateArgs>, app: tauri::AppHandle) -> Result<NavSyncResponse, CommandError> {
    let cc = shell.current_cc_or_fallback(args.as_ref().and_then(|a| a.cc.as_deref()));
    let backend = shell.backend()?;
    let store = shell.nav_store()?;
    let now = now_epoch_ms();
    if let Some(core) = shell.ready_core() {
        let _ = core.cmd_flush_outbox_with_consent(true).await;
    }
    let report = sync_nav_trials_store_with_policy(
        store.as_ref(),
        backend,
        Some(&cc),
        now,
        NavSyncPolicy {
            allow_cloud_upload: true,
            allow_public_fetch: true,
        },
    )
    .await;
    let snapshot = store
        .lock()
        .map_err(|_| CommandError::new("storage", "nav store lock poisoned"))?
        .snapshot(&cc, now);
    let _ = app.emit("pd://nav-state", &snapshot);
    Ok(NavSyncResponse { report, snapshot })
}

#[derive(Deserialize)]
struct WindowStagePolicyArgs {
    stage: u8,
    exclude_from_capture: Option<bool>,
    /// 텍스트 입력 모드에서만 true. 객관식 카드·미리보기는 false 로 두어 WS_EX_NOACTIVATE 를 유지한다.
    #[serde(default)]
    interactive_typing: Option<bool>,
}

#[derive(Serialize)]
struct WindowStagePolicyResult {
    applied: bool,
    stage: u8,
    interactive_typing: bool,
}

#[tauri::command]
fn cmd_window_stage_policy(window: tauri::Window, args: WindowStagePolicyArgs) -> WindowStagePolicyResult {
    let exclude = args.exclude_from_capture.unwrap_or(false);
    // 기존 호출부(인자 없음)는 stage>0 을 입력 모드로 보던 옛 동작을 유지한다.
    let typing = args.interactive_typing.unwrap_or(args.stage > 0);
    #[cfg(target_os = "windows")]
    let applied = match window.hwnd() {
        Ok(hwnd) => {
            let h = hwnd.0 as isize;
            let aff = premium_discount_app::window::apply_display_affinity(h, exclude);
            let sty = premium_discount_app::window::apply_noactivate_ex_style(
                h,
                premium_discount_app::window::LayerFlags {
                    click_through: false,
                    topmost: true,
                    typing,
                },
            );
            aff || sty
        }
        Err(_) => false,
    };
    #[cfg(not(target_os = "windows"))]
    let applied = {
        let _ = (&window, exclude);
        false
    };
    WindowStagePolicyResult {
        applied,
        stage: args.stage,
        interactive_typing: typing,
    }
}

#[derive(Serialize)]
struct PlatformCapabilitiesResult {
    os: &'static str,
    window_probe_supported: bool,
    screen_reader_active: bool,
    auto_download_enabled: bool,
    auto_download_blocked: Option<String>,
    companion_manifest_allowed: bool,
    expected_sidecar: String,
}

#[tauri::command]
fn cmd_platform_capabilities(shell: State<'_, Shell>) -> PlatformCapabilitiesResult {
    PlatformCapabilitiesResult {
        os: std::env::consts::OS,
        window_probe_supported: premium_discount_app::window::platform_window_probe_supported(),
        screen_reader_active: premium_discount_app::window::is_screen_reader_active(),
        auto_download_enabled: shell.settings.as_ref().is_ok_and(|s| s.auto_download_model),
        auto_download_blocked: shell.auto_download_blocked.lock().ok().and_then(|g| g.clone()),
        companion_manifest_allowed: companion::pd_app_manifest_allowed(),
        expected_sidecar: companion::expected_sidecar_name("premium-discount-mcp"),
    }
}

/// 앱 실행. 데스크톱은 main.rs, 모바일은 Tauri가 만든 진입점이 부른다.
#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let tracker_stop = Arc::new(AtomicBool::new(false));
    let tracker_stop_exit = Arc::clone(&tracker_stop);
    tauri::Builder::default()
        // 메일 앱(mailto:)을 여는 데 쓴다. 허용 범위는 capabilities/default.json에서 mailto:로 제한한다
        .plugin(tauri_plugin_opener::init())
        .setup(move |app| {
            let roaming = app.path().app_data_dir()?;
            let local = app.path().app_local_data_dir().unwrap_or_else(|_| roaming.clone());
            let data_default = if roaming != local
                && (roaming.join("evaluations_local.lance").exists() || roaming.join("session.json").exists())
                && !local.join("evaluations_local.lance").exists()
                && !local.join("session.json").exists()
            {
                roaming
            } else {
                local
            };
            let config_dir = app.path().app_config_dir()?;
            let mut settings = settings::resolve(&|k| std::env::var(k).ok(), &config_dir, &data_default);
            if let Ok(ref mut s) = settings {
                if !s.model_dir_explicit {
                    s.model_dir = settings::probe_shared_model_dir(&s.model_dir);
                }
            }

            let backend = settings.as_ref().ok().and_then(|s| HttpBackend::new(s.server_url.clone()).ok());
            let session_store = settings.as_ref().ok().map(|s| Arc::new(SessionStore::new(s.data_dir.join("session.json"))));
            let mut init_account = (None, None);
            if let (Some(b), Some(ss)) = (&backend, &session_store) {
                match ss.load() {
                    Ok(Some(saved)) => {
                        b.set_session(saved.session());
                        init_account.0 = saved.address;
                    }
                    Ok(None) => {}
                    Err(e) => init_account.1 = Some(format!("저장된 로그인 정보를 읽지 못해 로그아웃 상태로 시작했습니다 ({e})")),
                }
            }

            let nav_trials = settings
                .as_ref()
                .ok()
                .map(|s| Arc::new(Mutex::new(NavTrialStore::open(s.data_dir.join("nav_trials_v1.json")))));
            let overview = backend.as_ref().map(|b| Arc::new(overview::OverviewCache::new(b.clone())));

            let fetcher = settings.as_ref().ok().and_then(|s| ModelFetcher::new(&s.model_dir, s.model_base_url.clone()).ok());
            let filter_fetcher = settings.as_ref().ok().and_then(|s| {
                ModelFetcher::with_manifest(
                    &s.filter_model_dir,
                    s.model_base_url.clone(),
                    premium_discount_app::model_fetch::Manifest::laya_multilingual(),
                )
                .ok()
            });
            let draft_fetcher = settings.as_ref().ok().and_then(|s| {
                ModelFetcher::with_manifest(&s.draft_model_dir, s.model_base_url.clone(), premium_discount_app::model_fetch::Manifest::qwen35_08b()).ok()
            });
            let draft = settings.as_ref().ok().map(|s| {
                Arc::new(premium_discount_app::items_draft::DraftEngine::new(&s.draft_model_dir, s.quant.tower_bits(platform())))
            });
            let staging = match &settings {
                Ok(s) => Arc::new(Mutex::new(
                    StagingJournal::open(&s.data_dir).unwrap_or_else(|_| StagingJournal::in_memory()),
                )),
                Err(_) => Arc::new(Mutex::new(StagingJournal::in_memory())),
            };
            let startup_analytic = tokio::sync::Mutex::new(None);
            let sync_policy = Arc::new(std::sync::RwLock::new(CloudSyncPolicy {
                auto_cloud_sync: settings.as_ref().is_ok_and(|s| s.auto_cloud_sync),
                allow_public_ghost_fetch: settings.as_ref().map_or(true, |s| s.allow_public_ghost_fetch),
                stage_before_embed: true,
            }));
            let vectorize_notify = Arc::new(tokio::sync::Notify::new());
            let interactive_hold = Arc::new(AtomicUsize::new(0));
            let privacy_epoch = Arc::new(AtomicU64::new(0));

            let mut initially_installed = false;
            let mut blocked_reason: Option<String> = None;
            if let (Ok(s), Some(f)) = (&settings, &fetcher) {
                let st = f.status();
                if st.installed != Installed::None {
                    initially_installed = true;
                } else if s.auto_download_model {
                    match std::fs::create_dir_all(&s.model_dir) {
                        Ok(()) => {
                            let _ = f.start(Variant::Text);
                        }
                        Err(e) => {
                            blocked_reason = Some(format!("자동 모델 내려받기 경로를 열 수 없습니다: {e}"));
                        }
                    }
                } else {
                    blocked_reason = Some("자동 내려받기가 비활성화되어 있습니다. 아래 버튼으로 직접 받아 주세요.".into());
                }
            }

            let model_ready_flag = Arc::new(AtomicBool::new(initially_installed));
            let active_cc: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
            let last_context = Arc::new(Mutex::new(tracker::ActiveContextPayload::default()));
            let sync_notify = Arc::new(tokio::sync::Notify::new());

            // 1) 모델 자동 내려받기 완료 감지 -> 코어 자동 워밍업 & 포커스 액션 추적 자동 활성화
            if let Some(app_for_watch) = Some(app.handle().clone()) {
                let ready_flag = Arc::clone(&model_ready_flag);
                let nav_opt = nav_trials.clone();
                let cc_opt = Arc::clone(&active_cc);
                tauri::async_runtime::spawn(async move {
                    let mut last_done_bytes: u64 = u64::MAX;
                    let mut last_state: Option<FetchState> = None;
                    while !ready_flag.load(Ordering::Acquire) {
                        tokio::time::sleep(Duration::from_millis(500)).await;
                        let Some(sh) = app_for_watch.try_state::<Shell>() else { break };
                        let Some(f) = sh.fetcher.as_ref() else { break };
                        let st = f.status();
                        let cur_state = st.download.state;
                        if last_done_bytes != st.download.done_bytes || last_state != Some(cur_state) {
                            last_done_bytes = st.download.done_bytes;
                            last_state = Some(cur_state);
                            let _ = app_for_watch.emit("pd://model-progress", &st.download);
                        }
                        if matches!(cur_state, FetchState::Failed | FetchState::Cancelled) {
                            if let Ok(mut b) = sh.auto_download_blocked.lock() {
                                *b = st.download.error.clone().or_else(|| Some("내려받기를 이어서 실행해 주세요".into()));
                            }
                        }
                        if st.installed != Installed::None || cur_state == FetchState::Done {
                            ready_flag.store(true, Ordering::Release);
                            if let Ok(mut b) = sh.auto_download_blocked.lock() {
                                *b = None;
                            }
                            let _ = app_for_watch.emit("pd://model-ready", serde_json::json!({ "ready": true }));
                            let _ = sh.core().await;
                            sh.vectorize_notify.notify_one();
                            if let Some(ns) = &nav_opt {
                                let cur = cc_opt
                                    .lock()
                                    .ok()
                                    .and_then(|g| g.clone())
                                    .unwrap_or_else(|| "example.com".to_string());
                                if let Ok(g) = ns.lock() {
                                    let _ = app_for_watch.emit("pd://nav-state", &g.snapshot(&cur, now_epoch_ms()));
                                }
                            }
                            break;
                        }
                    }
                });
            }

            // 2) 백그라운드 클라우드 동기화 루프 (동의 `auto_cloud_sync == true` 일 때만 업로드)
            {
                async fn run_nav_sync_once(
                    app: &tauri::AppHandle,
                    backend_opt: &Option<HttpBackend>,
                    nav_opt: &Option<Arc<Mutex<NavTrialStore>>>,
                    cc_opt: &Arc<Mutex<Option<String>>>,
                    pol: CloudSyncPolicy,
                ) {
                    let (Some(b), Some(ns)) = (backend_opt, nav_opt) else { return };
                    let cur: Option<String> = cc_opt.lock().ok().and_then(|g| g.clone());
                    let _ = sync_nav_trials_store_with_policy(
                        ns.as_ref(),
                        b,
                        cur.as_deref(),
                        now_epoch_ms(),
                        NavSyncPolicy {
                            allow_cloud_upload: pol.auto_cloud_sync,
                            allow_public_fetch: pol.allow_public_ghost_fetch,
                        },
                    )
                    .await;
                    let cur_cc = cur.unwrap_or_else(|| "example.com".to_string());
                    if let Ok(g) = ns.lock() {
                        let _ = app.emit("pd://nav-state", &g.snapshot(&cur_cc, now_epoch_ms()));
                    }
                }

                let app_for_sync = app.handle().clone();
                let sync_sig = Arc::clone(&sync_notify);
                let sync_pol = Arc::clone(&sync_policy);
                let backend_opt = backend.clone();
                let nav_opt = nav_trials.clone();
                let cc_opt = Arc::clone(&active_cc);
                tauri::async_runtime::spawn(async move {
                    let init_pol = *sync_pol.read().unwrap_or_else(|p| p.into_inner());
                    if init_pol.auto_cloud_sync {
                        if let (Some(b), Some(ns)) = (&backend_opt, &nav_opt) {
                            if !b.session().is_anonymous() && ns.lock().is_ok_and(|g| g.pending_count() > 0) {
                                run_nav_sync_once(&app_for_sync, &backend_opt, &nav_opt, &cc_opt, init_pol).await;
                            }
                        }
                    }
                    loop {
                        sync_sig.notified().await;
                        let pol = *sync_pol.read().unwrap_or_else(|p| p.into_inner());
                        if !pol.auto_cloud_sync && !pol.allow_public_ghost_fetch {
                            continue;
                        }
                        if pol.auto_cloud_sync {
                            if let Some(sh) = app_for_sync.try_state::<Shell>() {
                                if let Some(core) = sh.ready_core() {
                                    let _ = core.cmd_flush_outbox_with_consent(true).await;
                                }
                            }
                        }
                        run_nav_sync_once(&app_for_sync, &backend_opt, &nav_opt, &cc_opt, pol).await;
                    }
                });
            }

            // 3) 백그라운드 직렬 벡터화·초안 워커 (Phase A Qwen3.5 -> Phase B EmbeddingGemma-2 마이크로배치)
            {
                let app_for_vec = app.handle().clone();
                let stop_vec = Arc::clone(&tracker_stop);
                let vec_sig = Arc::clone(&vectorize_notify);
                let sync_sig = Arc::clone(&sync_notify);
                let pol_vec = Arc::clone(&sync_policy);
                let staging_vec = Arc::clone(&staging);
                let nav_vec = nav_trials.clone();
                let hold_vec = Arc::clone(&interactive_hold);
                let epoch_vec = Arc::clone(&privacy_epoch);
                let draft_vec = draft.clone();
                let cc_vec = Arc::clone(&active_cc);
                tauri::async_runtime::spawn(async move {
                    let cache = Arc::new(Mutex::new(Gm2pVectorCache::default()));
                    loop {
                        tokio::select! {
                            _ = vec_sig.notified() => {},
                            _ = tokio::time::sleep(Duration::from_secs(15)) => {},
                        }
                        if stop_vec.load(Ordering::Acquire) {
                            break;
                        }
                        let Some(sh) = app_for_vec.try_state::<Shell>() else { break };
                        let Some(core) = sh.ready_core() else { continue };
                        let pol = *pol_vec.read().unwrap_or_else(|p| p.into_inner());
                        let embedder = Arc::new(CoreEmbedderRef(Arc::clone(&core)));
                        let report = run_vectorizer_cycle(
                            &staging_vec,
                            core.outbox_lock(),
                            nav_vec.as_ref(),
                            &embedder,
                            draft_vec.as_ref(),
                            &cache,
                            &hold_vec,
                            &epoch_vec,
                            VectorizerCycleConfig {
                                auto_cloud_sync: pol.auto_cloud_sync,
                                now_ms: now_epoch_ms(),
                                ..Default::default()
                            },
                        )
                        .await;
                        if let Ok(rep) = report {
                            if rep.evals_queued_sync > 0 || (pol.auto_cloud_sync && rep.nav_labels_vectorized > 0) {
                                sync_sig.notify_one();
                            }
                            if let Some(ns) = &nav_vec {
                                let cur_cc = cc_vec.lock().ok().and_then(|g| g.clone()).unwrap_or_else(|| "example.com".into());
                                if rep.nav_labels_vectorized > 0 {
                                    if let Ok(g) = ns.lock() {
                                        let _ = app_for_vec.emit("pd://nav-state", &g.snapshot(&cur_cc, now_epoch_ms()));
                                    }
                                }
                            }
                        }
                    }
                });
            }

            let auto_track = settings.as_ref().is_ok_and(|s| s.auto_track);
            #[cfg(not(mobile))]
            if let Some(ns) = &nav_trials {
                tracker::spawn_tracker(
                    app.handle().clone(),
                    Arc::clone(&tracker_stop),
                    Arc::clone(&model_ready_flag),
                    auto_track,
                    Arc::clone(ns),
                    Arc::clone(&staging),
                    Arc::clone(&privacy_epoch),
                    Arc::clone(&active_cc),
                    Arc::clone(&last_context),
                    Arc::clone(&sync_notify),
                    Arc::clone(&vectorize_notify),
                    Arc::clone(&sync_policy),
                );
            }

            app.manage(Shell {
                sync_policy,
                backend,
                session_store,
                nav_trials,
                staging,
                startup_analytic,
                overview,
                draft_fetcher,
                draft,
                settings,
                fetcher,
                filter_fetcher,
                filter: Arc::new(SwitchFilter::dictionary()),
                filter_checked: tokio::sync::Mutex::new(None),
                core: tokio::sync::Mutex::new(CoreState::Empty),
                model_ready_flag,
                auto_download_blocked: Mutex::new(blocked_reason),
                active_cc,
                last_context,
                sync_notify,
                vectorize_notify,
                interactive_hold,
                privacy_epoch,
                tracker_stop,
                pending_login: tokio::sync::Mutex::new(None),
                account_cache: tokio::sync::Mutex::new(init_account),
            });
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            cmd_app_status,
            cmd_model_status,
            cmd_model_download,
            cmd_model_download_cancel,
            cmd_item_draft,
            cmd_enqueue_item_draft,
            cmd_submit_evaluation,
            cmd_sync_cache,
            cmd_sync_settings,
            cmd_search_local,
            cmd_search_remote,
            cmd_search_merged,
            cmd_flush_outbox,
            cmd_vote,
            cmd_supersede,
            cmd_verdicts,
            cmd_session,
            cmd_login_start,
            cmd_login_status,
            cmd_logout,
            cmd_analytic_site,
            cmd_analytic_sync,
            cmd_analytic_report,
            cmd_analytic_forget,
            cmd_coachmark_window_policy,
            cmd_coachmark_plan,
            cmd_cc_overview,
            cmd_nav_state,
            cmd_nav_record_checkpoint,
            cmd_nav_finish_course,
            cmd_nav_pin_course,
            cmd_nav_fork_choices,
            cmd_nav_arm_choice,
            cmd_nav_execute_choice,
            cmd_nav_cancel_choice,
            cmd_nav_sync,
            cmd_window_stage_policy,
            cmd_platform_capabilities,
        ])
        .build(tauri::generate_context!())
        .expect("Tauri 앱을 초기화하지 못했습니다")
        .run(move |app_handle, event| {
            if let tauri::RunEvent::Exit = event {
                tracker_stop_exit.store(true, Ordering::Release);
                if let Some(shell) = app_handle.try_state::<Shell>() {
                    shell.tracker_stop.store(true, Ordering::Release);
                    if let Some(ns) = &shell.nav_trials {
                        if let Ok(mut guard) = ns.lock() {
                            let _ = guard.finish_all_active_on_exit(now_epoch_ms());
                        }
                    }
                    if let Ok(guard) = shell.staging.lock() {
                        let _ = guard.save();
                    }
                    if let Ok(mut guard) = shell.core.try_lock() {
                        *guard = CoreState::Empty;
                    }
                    if let Some(draft) = &shell.draft {
                        let _ = draft.try_release();
                    }
                    shell.filter.set(Arc::new(premium_discount_app::filter::LocalFilter::default()), "dictionary");
                }
                let _ = premium_discount_app::utils::release_opened_gpu();
                premium_discount_app::utils::rocm_exit_now_if_used(0);
            }
        });
}
