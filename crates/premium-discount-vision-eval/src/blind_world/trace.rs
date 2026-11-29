//! 줄 단위 SDS 원장 (`ZenaSdsV1`): 판정 한 번마다 한 줄. premium-discount-eval 의 `verify_sds_trace_stream` 이 8대 불변식을 본다.

use premium_discount_eval::sds_audit::{verify_sds_trace_stream, SdsDialect, SdsInvariantReport, SdsTraceLineV1, PERFORATED_SUFFIX};
use premium_discount_sds::{backoff, Moments, TieKind};
use premium_discount_nav::{BehaviorParams, Episode, FrictionBaselines, LiveProbeContext};
use premium_discount_verdict::{effective_half_life_ms, AdaptiveHalfLifeCfg, Level};

pub const DAY_MS: f64 = 86_400_000.0;

/// nav 트랙 반감기 (서버 nav 판정 스윕과 같은 값: |z| ≥ 1.5 부터 H / (1 + 1.2 (|z| − 1.5)), 하한 2일)
pub const NAV_HALF_LIFE: AdaptiveHalfLifeCfg = AdaptiveHalfLifeCfg {
    drift_z_trigger: 1.5,
    drift_gamma: 1.2,
    min_drift_half_life_ms: 2.0 * DAY_MS,
    max_dormant_half_life_ms: 45.0 * DAY_MS,
};

/// nav 트랙 기본 반감기 14일
pub const NAV_BASE_HALF_LIFE_MS: f64 = 14.0 * DAY_MS;

/// 스코프 한 칸: 이름, 표본, 하한
#[derive(Debug, Clone, Copy)]
pub struct ScopeLevel {
    pub name: &'static str,
    pub moments: Moments,
    pub min_obs: u64,
}

#[derive(Debug, Default)]
pub struct TraceSink {
    lines: Vec<SdsTraceLineV1>,
}

impl TraceSink {
    fn line(&self, scope_key: String, input_mode: &str) -> SdsTraceLineV1 {
        let dialect = SdsDialect::ZenaSdsV1;
        let scope_key = if input_mode == PERFORATED_SUFFIX && !scope_key.ends_with(PERFORATED_SUFFIX) {
            format!("{scope_key}{PERFORATED_SUFFIX}")
        } else {
            scope_key
        };
        SdsTraceLineV1 {
            seq: self.lines.len() as u64,
            dialect,
            recipe: dialect.recipe().to_string(),
            scope_key,
            resolved_level: None,
            min_obs_required: 0,
            observed_n: 0,
            effective_n: 0.0,
            peek_live_z: None,
            committed_z: None,
            drift_z: 0.0,
            effective_half_life_ms: None,
            decay_shape_5d: None,
            tie_kind: None,
            assigned_accepted: false,
            reject_gate: None,
            open_cell_ratio: None,
            budget_fallback_full: false,
            provenance_in_control: Some("experience".into()),
            base_half_life_ms: None,
            prejudice_deducted: false,
            uncatalogued_axis_writes: 0,
            input_mode: Some(input_mode.to_string()),
            min_half_life_floor_ms: None,
            drift_trigger_z: None,
        }
    }

    /// 마찰 판정 한 번: 좁은 스코프부터 백오프(하한 미달이면 기권). peek 은 표본을 바꾸지 않고, commit 은 같은 표본으로
    /// z 를 읽은 뒤 값을 넣는다 (그래서 둘이 같아야 한다). 돌려주는 값은 commit 의 z (기권이면 None)
    pub fn friction(&mut self, scope_key: &str, levels: &mut [ScopeLevel], x: f64, input_mode: &str) -> Option<f64> {
        let snapshot: Vec<(&'static str, Moments)> = levels.iter().map(|l| (l.name, l.moments)).collect();
        let min_of = |name: &'static str| levels.iter().find(|l| l.name == name).map_or(u64::MAX, |l| l.min_obs);
        let resolved = backoff(&snapshot, min_of);
        // the line reports the level that decided (or the narrowest one when nothing reached its floor)
        let decided = resolved.and_then(|(name, _)| levels.iter().find(|l| l.name == name)).unwrap_or(&levels[0]);
        let mut l = self.line(scope_key.to_string(), input_mode);
        l.min_obs_required = decided.min_obs;
        l.observed_n = decided.moments.n;
        l.effective_n = resolved.map_or(0.0, |(_, m)| m.n as f64);
        l.resolved_level = resolved.map(|(name, _)| name.to_string());
        let z = resolved.and_then(|(_, m)| m.z(x, 1e-6));
        // peek: a copy of the baseline, never written
        let peek = resolved.and_then(|(name, _)| snapshot.iter().find(|(n, _)| *n == name)).and_then(|(_, m)| m.z(x, 1e-6));
        l.peek_live_z = peek;
        l.committed_z = z;
        for lv in levels.iter_mut() {
            lv.moments.push(x);
        }
        self.lines.push(l);
        z
    }

    /// nav 의 실제 마찰 경로 한 번: 진행 중 에피소드를 `peek_live` 로 읽기만 한 z 와, 끝난 뒤 `decide` 가 넣기 직전에 낸 z 를 함께
    /// 적는다 (화면 판정: 같은 앱 → 전역 백오프, 하한은 nav 트랙 `BehaviorParams.min_obs`). 줄의 표본 수 · 하한은 결정한 단계의
    /// 것이고, 기권했으면 가장 좁은 단계(같은 앱)의 것이다. 돌려주는 값은 decide 의 z
    #[allow(clippy::too_many_arguments)]
    pub fn nav_friction(&mut self, b: &mut FrictionBaselines, cc: &str, screen: &str, live: &Episode, now_ms: i64, p: &BehaviorParams, input_mode: &str) -> Option<f64> {
        let probe = LiveProbeContext { now_ms, ..Default::default() };
        let peek = b.peek_live(cc, screen, live, &probe, p);
        let app = b.apps.get(cc).copied().unwrap_or_default();
        let this = b.screens.get(screen).copied().unwrap_or_default();
        let (n_primary, n_global) = (app.without(&this).n, b.global.without(&this).n);
        let decided = b.decide(cc, screen, peek.bottleneck_anchor.as_deref(), live, p);
        let level = decided.screen.level;
        let (n, min) = match level {
            Some(Level::Global) => (n_global, p.min_obs.get(Level::Global)),
            _ => (n_primary, p.min_obs.get(Level::Primary)),
        };
        let mut l = self.line(format!("nav|{cc}|{screen}"), input_mode);
        l.resolved_level = level.map(|lv| match lv {
            Level::Secondary => "secondary".to_string(),
            Level::Primary => "primary".to_string(),
            Level::Global => "global".to_string(),
        });
        l.observed_n = n;
        l.min_obs_required = min;
        l.effective_n = n as f64;
        l.peek_live_z = peek.screen.z;
        l.committed_z = decided.screen.z;
        self.lines.push(l);
        decided.screen.z
    }

    /// 드리프트 한 번: |z| 와 nav 반감기
    pub fn drift(&mut self, scope_key: &str, drift_z: f64, observed_n: u64) -> f64 {
        let h = effective_half_life_ms(NAV_BASE_HALF_LIFE_MS, Some(drift_z), 1.0, &NAV_HALF_LIFE);
        let mut l = self.line(scope_key.to_string(), "");
        l.drift_z = drift_z;
        l.observed_n = observed_n;
        l.effective_half_life_ms = Some(h);
        l.base_half_life_ms = Some(NAV_BASE_HALF_LIFE_MS);
        l.resolved_level = Some("global".into());
        self.lines.push(l);
        h
    }

    /// 배정 경합 한 번
    pub fn tie(&mut self, scope_key: &str, kind: TieKind, assigned: bool) {
        let mut l = self.line(scope_key.to_string(), "");
        l.tie_kind = Some(
            match kind {
                TieKind::Decisive => "decisive",
                TieKind::PairConfusion => "pair_confusion",
                TieKind::Flat => "flat",
            }
            .into(),
        );
        l.assigned_accepted = assigned;
        self.lines.push(l);
    }

    /// 천공 패스 한 번
    pub fn perforation(&mut self, scope_key: &str, open_cell_ratio: f32, budget_fallback_full: bool) {
        let mut l = self.line(scope_key.to_string(), PERFORATED_SUFFIX);
        l.open_cell_ratio = Some(open_cell_ratio);
        l.budget_fallback_full = budget_fallback_full;
        self.lines.push(l);
    }

    /// 거절 한 번 (`format` 은 화질 · 반사 같은 광학 결함, `prejudice` 는 문맥 편향)
    pub fn reject(&mut self, scope_key: &str, gate: &str, prejudice_deducted: bool) {
        let mut l = self.line(scope_key.to_string(), "");
        l.reject_gate = Some(gate.into());
        l.prejudice_deducted = prejudice_deducted;
        self.lines.push(l);
    }

    pub fn lines(&self) -> &[SdsTraceLineV1] {
        &self.lines
    }

    pub fn into_lines(self) -> Vec<SdsTraceLineV1> {
        self.lines
    }

    pub fn verify(&self) -> SdsInvariantReport {
        verify_sds_trace_stream(&self.lines)
    }
}

/// 같은 값을 n 번 넣은 표본 둘레에 퍼짐을 준 기준선
pub fn baseline(values: &[f64]) -> Moments {
    let mut m = Moments::default();
    for v in values {
        m.push(*v);
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_thin_scope_backs_off_or_abstains_and_peek_equals_commit() {
        let mut sink = TraceSink::default();
        // secondary has 2 samples (< 8), primary 12 (>= 4): the decision resolves at primary
        let mut levels = [
            ScopeLevel { name: "secondary", moments: baseline(&[1.0, 1.2]), min_obs: 8 },
            ScopeLevel { name: "primary", moments: baseline(&[1.0, 1.1, 0.9, 1.2, 1.0, 0.8, 1.1, 1.0, 0.9, 1.0, 1.2, 0.8]), min_obs: 4 },
        ];
        assert!(sink.friction("nav|W1|목록", &mut levels, 2.0, "").is_some());
        assert_eq!(sink.lines()[0].resolved_level.as_deref(), Some("primary"));
        // nothing reaches its floor: abstain
        let mut thin = [ScopeLevel { name: "secondary", moments: baseline(&[1.0]), min_obs: 8 }];
        assert!(sink.friction("nav|W9|첫 화면", &mut thin, 2.0, "").is_none());
        assert!(sink.lines()[1].resolved_level.is_none());
        // a drift past 1.5 shrinks the half-life; a flat tie is never assigned; an over-budget pass falls back
        assert!(sink.drift("nav|W1|구독 관리", 2.4, 74) < NAV_BASE_HALF_LIFE_MS);
        sink.tie("nav|W9|아이콘", TieKind::Flat, false);
        sink.perforation("nav|W9|대시보드", 0.77, true);
        sink.reject("nav|W5|키오스크", "format", false);
        let r = sink.verify();
        assert!(r.clean(), "{r:?}");
        assert!(sink.lines()[4].scope_key.ends_with(PERFORATED_SUFFIX));
    }
}
