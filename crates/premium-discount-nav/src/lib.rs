//! premium-discount-nav: 접근성 내비게이션의 코어. premium-discount 앱과 raon-zena 가 같은 규칙을 쓰도록 라이브러리로 둔다.
//!
//! 1. 화면에서 모은 후보 영역(접근성 트리 · 비전 · 이벤트 카메라)을 하나로 합치고([`merge`]), 판정 등급을 반영해
//!    번호 1 ~ 9 를 매긴다([`number`]). 같은 화면을 계속 다시 매기는 오버레이는 번호가 깜빡이지 않게 [`StickyNumberer`] 로 매긴다.
//! 2. 행동 기록(번호 선택 · 화면 변화 · form change)을 에피소드로 자르고, SDS 로 premium · discount 를 결정한다
//!    ([`split_episodes`], [`FrictionBaselines::decide`]). 늘 결정할 수는 없다: 띠 안이면 결정하지 않는다.
//!    진행 중인 에피소드는 기준선을 바꾸지 않고 읽어 실시간 경보 단계를 낸다([`FrictionBaselines::peek_live`], [`LiveEpisodeWindow`]).
//! 3. 결정이 난 것만 결정 기록([`NavMark`], `navmark/1`)이 된다: 해시 · 벡터들 · 종류 + 날짜. 계정 · IP · 원시 이벤트 ·
//!    입력값 · 화면 글자가 없고, 기기에만 쌓는다(게스트도). 해시는 서버와 같은 `hashId` 다([`hash_id`]).
//! 4. 시작부터 결승까지의 플로우를 타임트라이얼(`trial/1`)로 기록한다: 코스 = 체크포인트(화면 · 영역 해시) 10개까지,
//!    런 = 구간 시간 + SDS 결정, 앱 · 웹마다 코스 10개의 콜렉션(같은 코스는 횟수로), 진행 중에는 내 최고 기록 ·
//!    다른 사용자의 기록을 고스트로 안내한다([`Run`], [`Collection`], [`Collection::guide`]). 서버로는 런만 올린다.
//!    체크포인트는 앱이면 화면(UIA 구조) · 영역, 웹이면 페이지(링크값, [`page_hash`]) · 요소(DOM 셀렉터, [`selector_template`],
//!    [`element_hash`])다. 스와이프 · 스크롤로 지난 체크포인트에는 제스처가 붙는다([`classify_stroke`], [`scroll_bursts`]).
//!    곁길은 접고 시작 · 결승은 지켜 코스로 다듬고([`reduce_course_points`]), 곁길 · 지름길 · 제자리 헤맴까지 보는 실시간 안내도 있다([`Collection::guide_live`]).
//! 5. 같은 화면에 처음 들어온 사용자를 위한 영역 지도([`NavMap`], `navmap/1`)도 만든다. 이름은 개인정보를 거른다([`scrub_name`]).
//! 6. 개인정보 화면(비밀번호 · 결제 칸, [`sensitive_screen`])은 트리로만 번호를 매기고 기록 · 지도 · 체크포인트를 만들지 않는다.
//!    속성 없는 보안 키패드 · OTP 칸과 창 · 비전 신호까지 합쳐 판정하고([`evaluate_privacy`]), 잠금을 풀 때는 상태 머신이 정한다([`PrivacyStateMachine`]).
//!
//! 모델(SigLIP2 · granite) · 저장소(LanceDB) · HTTP 에 의존하지 않는다. 벡터는 앱이 임베딩해서 넘긴다.

mod behavior;
mod capture;
pub mod coachmark;
mod credit;
mod diffview;
mod dom;
mod gesture;
mod hash;
mod ime;
pub mod lexicon_verifier;
mod logscan;
mod mark;
pub mod meta_course;
mod navmap;
mod order;
mod portfolio;
mod privacy;
mod region;
mod resume;
mod speech;
pub mod team;
mod trial;

pub use behavior::{
    reading_grace_ms, split_episodes, split_episodes_with_freezes, BehaviorParams, Decision, Episode, Event, FrictionAlertStage, FrictionBaselines, Judgement, LiveEpisodeWindow, LiveFrictionReading,
    LiveParams, LiveProbeContext, PostPickExit, PostPickVector, ReadingGrace, Signal, UniversalChoiceBook, UniversalChoiceEntry, UniversalChoiceKind, Welford,
    CROSS_BOUNDARY_BOUNCE_WINDOW_MS, CROSS_BOUNDARY_HOP_DECAY, IDLE_AFK_CUTOFF_MS, PEEK_RETURN_MAX_MS, PRIVACY_PURGE_MS, READING_MS_PER_CHAR,
    STALLED_WAIT_FACTOR, STALLED_WAIT_MIN_MS,
};
pub use capture::{black_frame, CaptureGuard, CaptureVerdict, BLACKOUT_FRAMES, BLACK_FRAME_RATIO, BLACK_LUMA_MAX};
pub use credit::{
    accept_window_ms, dimensionless_time_ratio, listening_adjusted_ms, listening_adjusted_ms_with_pace, run_credit, step_fault_mask,
    DigitalOverloadTracker, InputSurfaceRole, RunCredit, SpeechPaceProfile, StepOutcome, ACCEPT_WINDOW_MS, BOTTLENECK_Z,
    DEFAULT_TAU_MIN_MS, MAX_CONSECUTIVE_CANCEL_LOOPS, MAX_TTS_WPM, MIN_TTS_WPM, NOOP_CLICK_FAULT, SCREEN_READER_ACCEPT_WINDOW_MS,
};
pub use diffview::{diff_polarity, hunks, polarity_prefix, unified_lines, DiffLine, DiffPolarity, Hunk, SideCell, SideRow, DIFF_SATURATION_MIN};
pub use dom::{selector_template, DomNode, SELECTOR_DEPTH};
pub use gesture::{
    classify_stroke, classify_stroke_adaptive, filter_keyboard_bounces, filter_spastic_bounces, rage_presses, rage_presses_adaptive, scroll_bursts, Gesture, GestureParams, KeyPress,
    KeyVerdict, KinematicProfile, PointerKind, PointerSample, ScrollBurst, ScrollSample, Stroke, BACKSPACE_KEY, BASE_HOLD_MS, BOUNCE_RECOVERY_MS, HOLD_SHIFT_MARGIN_MS, KEY_BOUNCE_MS,
    MODIFIER_SLIP_RECOVERY_MS, SPASTIC_BOUNCE_MS,
};
pub use ime::{AgentAction, ImeDecision, ImeGate, IME_COMMIT_WAIT_MS, IME_MAX_PENDING};
pub use lexicon_verifier::{
    evaluate_pd_verdict_v1, FrictionMoments, LexiconQuarantineLedger, PdVerdictOut,
    PositionDebiasedTally, PrivacyLookbackGate, StagedLexiconEvent, VerdictObs, VerdictTier,
    PRIVACY_LOOKBACK_PURGE_MS, PROTECTED_ACCESSIBLE_TRAITS_MASK,
};
pub use logscan::{first_error, log_errors, LogHit};
pub use hash::{app_hash, element_hash, hash_id, hash_message, page_hash, region_hash, screen_hash, structure_template, url_template};
pub use mark::{
    canonical_space_dims, canonical_vision_space, dequantize_unit_i8, is_uploadable_space, quantize_unit_i8, region_label, screen_label, CanonicalSpace, MarkError, MarkType, MarkVector, NavMark,
    CANONICAL_SPACES, HASH_NGRAM_SPACE, LABEL_SPACE, LABEL_SPACE_GEMMA2, MARK_SCHEMA, VISION_SPACE_RAON_VE, VISION_SPACE_SIGLIP2_HF,
};
pub use meta_course::{
    canonical_lineage_bucket, canonical_lineage_bucket_from_anchors, canonical_lineage_id,
    canonical_lineage_id_from_anchors, reduce_course_points_v2, soft_funnel_dag_align_v2,
    FunnelAlignment, FunnelMark, FunnelOptions, FunnelQuota, MetaCheckpoint,
};
pub use navmap::{MapRegion, NavMap, NAVMAP_SCHEMA};
pub use order::{
    grid_subrect, hold_confirm_after_shift, number, snap_move, FrameContext, Numbered, SlotOrigin, StickyConfig, StickyNumberer,
    MAX_NUMBERED, SNAP_MOVE_HOLD,
};
pub use portfolio::{
    is_course_superseded_preserving_traits, scrub_workspace_identity, select_stratified_portfolio, PaceScale, PortfolioCourse, BRANCH_TOKEN, PATH_TOKEN, PER_GOAL_CAP,
    PRESERVED_ON_SUPERSEDE, PROTECTED_ACCESSIBLE_TRAITS, QUOTA_ACCESSIBLE, QUOTA_ELITE, QUOTA_ENTRY, QUOTA_POPULAR, TIME_TOKEN, VERSION_TOKEN,
};
pub use privacy::{
    bidi_spoofed_extension, check_clipboard, clean_paste, evaluate_privacy, evaluate_privacy_inline, homoglyph_of, identity_leaks, paste_hazards, PasteFinding, PasteHazard, PastedRun, PASTE_INVISIBLE_CONTRAST,
    PASTE_MIN_SIZE_PT, privacy_triggers, IdentityLeak, scrub_anchor, scrub_name, secret_spans, secret_zones, split_pin_fields, virtual_keypad, ClipboardCheck,
    InlineRedactionZone, CREDENTIAL_TABLE_MIN, INLINE_CONTAIN_MIN,
    PrivacyProbeInput, PrivacyShield,
    PrivacyTrigger, RedactionKind, NAME_MAX_CHARS,
};
pub use region::{
    above_layer, contrast_ratio, destructive, destructive_neighbors, indent_tree, inside_modal, lit_states, merge, names_in_context, overflowing, placeholder_name, region_delta, relative_luminance, sensory_trust_bound, RegionDelta, DELTA_MOVE_TOL,
    WCAG_AA_LARGE, WCAG_AA_NORMAL, tree_pixel_divergence, virtualized_scroll_has_more, Divergence, LIT_ALL_OFF, LIT_ALL_ON, LIT_GAP, merge_absorbing, obscured_ratio, sensitive_screen, unobscure_scroll, unobscure_scroll_x, IndentNode, Rect, Region,
    Role, Source, CONTAIN_ABSORB, LAYER_BLOCKS, MERGE_IOU,
};
pub use coachmark::{
    clamp_cutout_with_guard_fence, count_rail_crossings, evaluate_selector_heal, plan_coachmark_step, present_badge, rectilinear_union_evenodd_path,
    skill_polarization_badge, solve_boundary_rails, solve_ring_optics, surface_render_policy, BadgePresentation, BadgeShape, ClampedCutout, CoachSurfaceKind, CoachmarkStepCard,
    GuardFenceStrip, IllusionBadgeKind, OpticalRegime, PaletteMode, PrivacyMode, PxBox, RailAnchor, RailCardPlacement, RailSide, RectilinearUnionResult, RingOpticsSpec, SelectorHealDecision,
    SurfaceRenderPolicy, DASH_ARRAY, DASHED_STROKE_WIDTH_PX, DEFAULT_STAGE_PADDING_PX, FORCED_COLORS_OUTLINE, GUARD_FENCE_RADIUS_PX, GUARD_FENCE_WIDTH_PX, MAX_CUTOUT_HOLES, MIN_VISIBLE_RATIO_FOR_CUTOUT,
    MIN_WCAG_FOCUS_AREA_PX2, PALETTE_BASE_DARK_ACCENT, PALETTE_BASE_DARK_PREMIUM, PALETTE_BASE_DARK_TRAP, PALETTE_BASE_DARK_WARN, PALETTE_CVD_SAFE_PREMIUM, PALETTE_CVD_SAFE_TRAP, PALETTE_CVD_SAFE_WARN,
    REGIME_D_MAX_LUMA, REGIME_M_MAX_LUMA, RING_INNER_HEX, RING_MINIMAX_LUMA, RING_OUTER_HEX, SOFT_BRIDGE_MIN_MARGIN, SOFT_BRIDGE_MIN_RAW,
};
pub use resume::{
    frozen_overlap_ms, merge_frozen_spans, payment_route, receipt_finish_page, receipt_route, PrivacyPhase, PrivacyStateMachine, PrivacyTransitionCue, ResumeStepOutcome, StepContext,
    SurfaceSignature, ZeroPixelProbe, BRIDGE_TTL_MS, GRACE_MS, GRACE_TICKS, POST_PAYMENT_ARM_MS,
};
pub use speech::{group_repeats, repeat_template, CoalesceOutcome, RepeatGroup, SpeechChunkMerger, SpeechCoalescer, SPEECH_COALESCE_WINDOW_MS};
pub use trial::{
    checkpoint_id, cold_start_abstains, compute_interaction_traits, compute_interaction_traits_with_access, contextual_ghost_utility, course_chain, course_hash,
    dead_end_mark_if_eligible, ghost_utility, ghost_utility_v3, is_course_superseded, reduce_course_points, reduce_course_points_v3, route_marks, route_marks_v2, selection_gesture, shortcut_wins,
    shortcut_wins_v2, tier, verify_accessible_trait_purity, AbandonContext, AccessibilityRoutePrefs, Added, Checkpoint, CheckpointTally, ChoiceOrigin, Collection, CourseEntry,
    DeadEndMark, ExploreCandidate, ForkChoice, ForkGhostPin, ForkGhostPinPolicy, ForkHints, GhostSyncState, Guide, LiveGuide, MarkOutcome, PersonalPaceProfile, PublicCourse,
    ReduceOptions, RouteEvalContext, Run, ShortcutKind, ShortcutWin, ShortcutWinV2, Step, StepKind, StepRef, TrialError, VerdictSummary, DEAD_END_MIN_FRICTION_Z, MAX_COURSES,
    MAX_DETOUR_LOOP_MS, MAX_RUN_MS, MAX_STEPS, MAX_TEAM_STEPS, MIN_SHORTCUT_MARGIN, MIN_SHORTCUT_SAVED_MS, SCROLL_REWIND_MS, SELECTION_SWIPE_MIN_PX, SLRU_MAX_PINNED, SLRU_PROTECTED_MIN_RUNS,
    SPLIT_UNIT_MS, TIER_MIN_DECIDED, TRAIT_LOW_DENSITY_CALM, TRAIT_NO_FINE_GESTURE, TRAIT_ONE_HAND_SAFE, TRAIT_TACTILE_PROBED, TRAIT_TREE_ACCESSIBLE, TRIAL_SCHEMA,
};
pub use team::{
    canonical_split_ms, legs_from_events, normalize_team_course_run_v3, shortcut_wins_team_v3,
    team_dag_hash, team_dag_hash_from_events, BatonEdge, NormalizedTeamRunV3, TeamEvent, TeamLeg,
    TeamSubtrack, BATON_DEFECT_GATE_Z, TEAM_MIN_SHORTCUT_MARGIN, TEAM_MIN_SHORTCUT_SAVED_MS,
};

#[cfg(test)]
pub(crate) mod testing {
    use crate::{Rect, Region, Role, Source};

    pub fn region(anchor: &str, role: Role, name: &str, rect: (f32, f32, f32, f32), source: Source) -> Region {
        Region {
            anchor: anchor.into(),
            role,
            name: name.into(),
            rect: Rect::new(rect.0, rect.1, rect.2, rect.3).unwrap(),
            source,
            score: 1.0,
            changed: false,
            sensitive: false,
        }
    }
}
