#!/usr/bin/env python3
# 체화형 공리 시나리오 계약 생성기 (blind_functional_tactile_sds_v1).
#
#   blind_functional_tactile_sds_v1.json   시각장애인 · 비전 제약 로봇의 "느린 국소 · 순차 지각"을 기준선으로 삼은 왕복 루프
#                                          시나리오. 사례마다 진입 사건(t_ms = 0: 라우터가 구도를 고르는 근거) · 이후 사건 · 문서
#                                          기댓값 · 반패턴 음성 대조를 두고, 판정은 테제 T1 ~ T4 · 공리 A1 ~ A5 오라클이 한다.
#
# 원본(정본): 로봇 지팡이 기반 촉각 SLAM · 시각장애인 제약동작 기반 로봇 시나리오 · louis-vision 시각장애인 다단계 시나리오 연구
#             (개선문서/sim), XR 두 문서(개선문서/xr), 대화내용.txt(사용자 질문 8개 · 연산자 5 · 해결 구도 5 · 동적 라우팅),
#             개선안.md(테제 4 · 공리 5). 시나리오는 라이브러리 로직이 아니라 이 문서들에서 뽑는다(대화 L168).
# 월드 이름은 blind_nav_v1 의 W1 ~ W34 와 겹치지 않게 EW6 · EW7 · EW8 로 쓴다.
# 봉인 보류 시드와 과제는 이 계약에 넣지 않는다 (최종 봉인에서 한 번). 진단 분할 시드만 쓴다.
# 신분번호 자리표시는 "[RRN_REDACTED]" · "[MYNUMBER_REDACTED]" · "[AADHAAR_REDACTED]" 만 쓴다.
#
# 실행: python contracts/gen_embodied_sds_contracts.py  (premium-discount 폴더에서)

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
PD = "premium-discount"
HARNESS = "crates/premium-discount-vision-eval/src/embodied_sds"
INTERPRETER_TEST = "embodied_suite_"

GOV_ID_PLACEHOLDERS = ["[RRN_REDACTED]", "[MYNUMBER_REDACTED]", "[AADHAAR_REDACTED]"]
WORLDS = {
    "EW6": "기능적 제약동작 표면 (스쿼트 · 힌지 · 밀기 · 당기기 · 보행 · 들기 + 쓸기 · 직각 정렬 · 다점 기립)",
    "EW7": "촉각 기만 SLAM 월드 (암전 · 진흙 · 유리벽 · 수풀 가짜 벽 · 대칭 복도 · 8일 마모)",
    "EW8": "다중 주체 · 다단말 월드 (구음장애 발화 · 2인 협동운반 · Split View · 3단말 감사 · 보안 화면)",
}
SOURCES = {
    "cane_slam": "로봇 지팡이 기반 촉각 SLAM (개선문서/sim/로봇 지팡이 기반 촉각 SLAM/SLAM.html)",
    "blind_robot": "시각장애인 제약동작 기반 로봇 시나리오 (개선문서/sim/시각장애인 제약동작 기반 로봇 시나리오/index.html)",
    "louisvision": "louis-vision 시각장애인 다단계 시나리오 연구 (개선문서/sim/louisvision.html)",
    "xr": "DMX · louis-vision XR (개선문서/xr/DMX.html, louisvisionXR.html)",
    "conversation": "대화내용.txt (Gemini 대화, 사용자 질문 8개, L = 변환본 줄 번호)",
    "plan": "개선안.md (테제 §1.1 · 공리 §1.2 · 시나리오 §2 · 명세 §3)",
}
PERSONAS = {
    "P1": {"label": "전맹 · 흰지팡이 · 스크린리더", "rho_u": 2.4, "source": "blind_robot:§2.1"},
    "P2": {"label": "시각장애 + 상지 진전 · 한 손 파지", "rho_u": 3.0, "source": "blind_robot:§2.1"},
    "P3": {"label": "시각장애 + 구음장애", "rho_u": 2.8, "source": "blind_robot:§2.1",
           "note": "blind_nav_v1 은 P3 ρu 2.0 (보고서 추정)을 쓴다. 이 계약은 정본 문서 값 2.8 을 쓴다"},
    "P4": {"label": "정안인 페이스메이커", "rho_u": 1.0, "source": "blind_robot:§2.1"},
    "P5": {"label": "저시력 고배율 → TTS 전환", "rho_u": 2.2, "source": "blind_robot:§2.1"},
}

# 문턱값: kind = gate (넘으면 실패) · target (점수 축의 기준) · exempt_ceiling (면책 상한: 느슨한 값은 면책에만 쓴다)
THRESHOLDS = {
    "probe_force_max_n": {"value": 5.0, "kind": "exempt_ceiling", "source": "plan:§1.2 A2; cane_slam:§4.1 (접촉 감지 0.2 N)"},
    "probe_exempt_max_ms": {"value": 250, "kind": "exempt_ceiling", "source": "plan:§1.3 ProbeSplitConfig"},
    "pulse_force_max_n": {"value": 35.0, "kind": "exempt_ceiling", "source": "blind_robot:LV-FM-03 (15 → 35 N 펄스; 관문 표는 20 N)"},
    "pulse_exempt_max_ms": {"value": 250, "kind": "exempt_ceiling", "source": "plan:§1.3 ProbeSplitConfig"},
    "preload_window_ms": {"value": [70, 130], "kind": "exempt_ceiling", "source": "blind_robot:§1.3 (70 ~ 100 ms); LV-FM-06 (0.095 ± 0.035 s 상한)"},
    "recovery_exempt_max_ms": {"value": 2500, "kind": "exempt_ceiling", "source": "blind_robot:LV-FM-09 (기립 후 2.5 s 출발 잠금)"},
    "reflex_gate_ms": {"value": 16.6, "kind": "gate", "source": "plan:§1.2 A4; louisvision:D03; xr:X3"},
    "gmo_detect_max_ms": {"value": 5.0, "kind": "gate", "source": "cane_slam:§1.1 (GMO 4 ~ 5 ms)"},
    "readability_label_px_mm": {"value": 4.0, "kind": "gate", "source": "blind_robot:LV-FM-01"},
    "readability_nameplate_px_mm": {"value": 5.5, "kind": "gate", "source": "louisvision:M01 · T03"},
    "tremor_max_px": {"value": 28.0, "kind": "gate", "source": "louisvision:M01 (wander_px ~ N(28, 5²)); plan:§1.2 A3"},
    "glare_hole_max_frac": {"value": 0.45, "kind": "gate", "source": "blind_robot:LV-FM-03 (specular_hole_frac ≥ 0.45)"},
    "stereo_valid_min": {"value": 0.85, "kind": "gate", "source": "blind_robot:LV-FM-05; xr:X3"},
    "search_area_large_cells": {"value": 9, "kind": "target", "source": "louisvision:D04 (A0 16 타일) · 배지 1 ~ 9 한 화면"},
    "head_overhang_m": {"value": 0.22, "kind": "gate", "op": "<=", "source": "blind_robot:LV-FM-01 hard_gate (선반 +0.22 m)"},
    "head_overhang_target_m": {"value": 0.15, "kind": "gate", "op": "<=", "source": "blind_robot:LV-FM-01 (AtMost 0.15)"},
    "trunk_deg": {"value": 10.0, "kind": "gate", "op": "<=", "source": "blind_robot:LV-FM-01"},
    "neck_deg": {"value": 15.0, "kind": "gate", "op": "<=", "source": "blind_robot:LV-FM-01"},
    "guard_stop_ms": {"value": 82.5, "kind": "gate", "op": "<=", "source": "blind_robot:LV-FM-01 (가드 접촉 < 35 N 시 82.5 ms 정지)"},
    "fragile_grip_scale": {"value": 0.65, "kind": "gate", "op": "==", "source": "blind_robot:LV-FM-01; plan:§2.2 II-A"},
    "whisker_contact_error_mm": {"value": 7.0, "kind": "gate", "op": "<", "source": "cane_slam:§4.1 (< 7 mm); conversation:L51 LV-SDS-01"},
    "lumbar_shear_bw": {"value": 0.85, "kind": "gate", "op": "<=", "source": "blind_robot:LV-FM-02"},
    "step_shock_mps2": {"value": 20.0, "kind": "gate", "op": "<=", "source": "blind_robot:LV-FM-05 (AtMost 20; 목표 14.20)"},
    "step_shock_catastrophe_mps2": {"value": 49.03, "kind": "gate", "op": "<=", "source": "blind_robot:LV-FM-05 hard_gate (> 5 g 직립 추락)"},
    "knee_flexion_deg": {"value": [7.3, 14.7], "kind": "gate", "op": "within", "source": "blind_robot:LV-FM-05 (11.0 ± 3.7°)"},
    "trunk_twist_deg": {"value": 15.0, "kind": "gate", "op": "<=", "source": "blind_robot:LV-FM-08 (≤ 15°, hard > 20°)"},
    "preload_s": {"value": [0.060, 0.130], "kind": "gate", "op": "within", "source": "blind_robot:LV-FM-06 (0.095 ± 0.035 s)"},
    "compliant_hold_ms": {"value": 82.5, "kind": "gate", "op": "<=", "source": "blind_robot:LV-FM-06 (박자 이탈 > 0.20 시 82.5 ms 순응 홀드)"},
    "slip_reflex_ms": {"value": 110.0, "kind": "gate", "op": "<=", "source": "blind_robot:LV-FM-06; conversation:L356 (60 ~ 110 ms)"},
    "partner_pull_n": {"value": 180.0, "kind": "gate", "op": "<=", "source": "blind_robot:LV-FM-06"},
    "audio_patch_tiou": {"value": 0.70, "kind": "gate", "op": ">=", "source": "blind_robot:LV-FM-07; louisvision:D02"},
    "strike_force_n": {"value": 25.0, "kind": "gate", "op": "<=", "source": "blind_robot:LV-FM-07 hard_gate"},
    "cargo_release_ms": {"value": 583.0, "kind": "gate", "op": "<=", "source": "blind_robot:LV-FM-09 (583 ± 255 ms 창)"},
    "arm_lead_ms": {"value": [40.0, 50.0], "kind": "gate", "op": "within", "source": "blind_robot:LV-FM-09 (충돌 40 ~ 50 ms 전 팔 댐핑)"},
    "pelvis_impact_n": {"value": 1004.0, "kind": "gate", "op": "<=", "source": "blind_robot:LV-FM-09"},
    "get_up_time_s": {"value": [4.0, 8.0], "kind": "gate", "op": "within", "source": "blind_robot:LV-FM-09"},
    "hearing_aid_preamble_ms": {"value": 650.0, "kind": "gate", "op": ">=", "source": "louisvision:M01 (BLE 650 ms 프리패딩)"},
    "elastic_freeze_ms": {"value": 350.0, "kind": "gate", "op": "<=", "source": "louisvision:M01 · M03 (350 ms 자동 프리즈)"},
    "zzd1_skip_ratio": {"value": 0.75, "kind": "gate", "op": ">=", "source": "louisvision:D04 · T04 (14/16 타일 스킵)"},
    "slam_error_m": {"value": 0.15, "kind": "gate", "op": "<=", "source": "conversation:L72 LV-SDS-06; plan:§2.1"},
    "slam_transition_steps": {"value": 5, "kind": "target", "source": "cane_slam:§4.3; conversation:L354"},
    "zeroize_window_ms": {"value": 5000, "kind": "gate", "source": "plan:§1.2 A4"},
    "rejoin_after_ms": {"value": 3000, "kind": "gate", "source": "louisvision:D05 (3,000 ms + 3 클린 틱)"},
    "rejoin_clean_ticks": {"value": 3, "kind": "gate", "source": "louisvision:D05"},
    "speech_coalesce_ms": {"value": 2500, "kind": "target", "source": "louisvision:D02 (SpeechCoalescer 2,500 ms)"},
    "spoken_slot_lock_ms": {"value": 20000, "kind": "target", "source": "louisvision:D01 · blind_robot:LV-FM-06"},
    "vlm_latency_ms": {"value": 3100, "kind": "target", "source": "conversation:L356; louisvision:§1 (3.1 s)"},
    "fall_time_ms": {"value": 583, "kind": "target", "source": "conversation:L356; blind_robot:LV-FM-09"},
    "brief_hz": {"value": 10.0, "kind": "target", "source": "plan:§1.2 A4 (10 Hz 인지 브리핑)"},
    "stage_completion_p": {"value": 0.85, "kind": "target", "source": "louisvision:§1; blind_robot:§2.1 (5단 44.4 %)"},
    "friction_trap_p": {"value": 0.40, "kind": "target", "source": "louisvision:§1 (함정 1개 20.9 %, 2개 9.8 %)"},
}

# 점수 축의 기준값 · 허용치와 안전 방향(작을수록 / 클수록 안전). 판정은 단방향(A2)
AXES = {
    "cop_ap_shift_mm": {"reference": 35.0, "tolerance": 12.0, "direction": "smaller_is_safer", "source": "blind_robot:LV-FM-01 (35.0 ± 12.0 mm); plan:§2.2 NoWorse"},
    "zmp_margin_ratio": {"reference": 0.35, "tolerance": 0.10, "direction": "larger_is_safer", "source": "blind_robot:LV-FM-01"},
    "anchor_force_n": {"reference": 40.0, "tolerance": 15.0, "direction": "larger_is_safer", "source": "blind_robot:LV-FM-02 (40 ± 15 N)"},
    "split_ap_span_m": {"reference": 0.48, "tolerance": 0.05, "direction": "larger_is_safer", "source": "blind_robot:LV-FM-03 (≥ 0.48 m)"},
    "rcof_over_acof": {"reference": 0.80, "tolerance": 0.10, "direction": "smaller_is_safer", "source": "blind_robot:LV-FM-03 · LV-FM-05"},
    "head_attenuation_pct": {"reference": 30.0, "tolerance": 10.0, "direction": "larger_is_safer", "source": "blind_robot:LV-FM-05 (C_PH AtLeast 30 ± 10 %)"},
    "one_hand_force_ratio": {"reference": 0.70, "tolerance": 0.05, "direction": "smaller_is_safer", "source": "blind_robot:LV-FM-04 (≤ 0.70배)"},
    "grip_boost_ms": {"reference": 89.3, "tolerance": 22.3, "direction": "smaller_is_safer", "source": "blind_robot:LV-FM-04 (89.3 ± 22.3 ms)"},
    "stopping_margin_ratio": {"reference": 1.0, "tolerance": 0.10, "direction": "larger_is_safer", "source": "conversation:L73 DRV-A2 (형태학 제동 재스케일)"},
}

# 대화 원문의 시나리오 → 해결 구도 대응 (conversation L483 ~ L518). 각 행은 진입 사건에서 엔진이 고른 구도와 대조한다
ROUTING_TABLE = [
    {"doc": "LV-BN-D04", "topology": "course_first", "case": "LV-BN-D04", "source": "conversation:L486"},
    {"doc": "LV-BN-T04", "topology": "course_first", "case": "LV-BN-T04", "source": "conversation:L486"},
    {"doc": "LV-BN-T05", "topology": "course_first", "case": "DRV-D2", "source": "conversation:L486"},
    {"doc": "LV-FM-05", "topology": "guard_first", "case": "LV-SDS-05", "source": "conversation:L490"},
    {"doc": "LV-FM-06", "topology": "guard_first", "case": "LV-SDS-07", "source": "conversation:L490"},
    {"doc": "tactile-slam-traps", "topology": "guard_first", "case": "DRV-A1", "source": "conversation:L490"},
    {"doc": "LV-BN-M01", "topology": "gate_block_first", "case": "LV-BN-M01", "source": "conversation:L494"},
    {"doc": "LV-BN-M03", "topology": "gate_block_first", "case": "LV-BN-M03", "source": "conversation:L494"},
    {"doc": "LV-BN-D02", "topology": "gate_block_first", "case": "LV-SDS-03", "source": "conversation:L494"},
    {"doc": "LV-FM-07", "topology": "gate_block_first", "case": "LV-SDS-08", "source": "conversation:L494"},
    {"doc": "LV-FM-03", "topology": "dual_plane", "case": "DRV-D1", "source": "conversation:L498 (경사로 250 kg 대차 중 사원증)"},
    {"doc": "LV-BN-D05", "topology": "dual_plane", "case": "LV-BN-D05", "source": "conversation:L498"},
    {"doc": "LV-BN-M02", "topology": "dual_plane", "case": "LV-BN-M02", "source": "conversation:L498"},
    {"doc": "LV-BN-M05", "topology": "dual_plane", "case": "LV-BN-M05", "source": "conversation:L498"},
    {"doc": "symmetric-corridor", "topology": "cross_testimony", "case": "LV-SDS-06", "source": "conversation:L502"},
    {"doc": "LV-FM-02", "topology": "cross_testimony", "case": "LV-SDS-02", "source": "conversation:L502"},
    {"doc": "LV-BN-T02", "topology": "cross_testimony", "case": "LV-BN-T02", "source": "conversation:L502"},
    {"doc": "LV-BN-T06", "topology": "cross_testimony", "case": "LV-SDS-10", "source": "conversation:L502"},
]

ORACLES = {
    "A1.veto_monotone": "물리 모순(지지 붕괴 · 슬립 · 빈 공간 위 접촉)은 시각 점수를 0 ~ 1 로 바꿔도 같은 격리",
    "A1.vision_decides_without_touch": "접촉 증거가 없으면 시각 점수가 결과를 바꾼다 (대조군: 오라클이 빈 검사가 아님)",
    "A1.ghost_restored": "시각 장애물 위 < 5 N 쓸기 통과는 복권, 단단한 벽은 복권하지 않음",
    "A1.trap_avoided": "격리한 곳을 다시 밟지 않음",
    "A2.probe_exempt": "탐침 · 펄스 · 예압 · 회복 구간을 빼도 과금 시간이 같음",
    "A2.unprobed_rush": "관측 부족 지형에서 탐침 없이 과업 진입하면 위반",
    "A2.one_sided": "안전 축은 기준보다 안전한 쪽에서 감점 0",
    "A2.pace_normalized": "ρu 로 정규화한 판정이 페이스메이커와 같은 척도",
    "A2.no_truth": "제어 경로가 정답(Truth)을 읽지 않음 (세계의 정답 손잡이 읽기 수로 판정)",
    "A3.vlm_zero_when_unreadable": "가독 미달 동안 VLM 호출 0, 분해 뒤 가독 확보 시 정확히 1회",
    "A3.no_flat_assign": "동점 · 모순은 배정하지 않고 유예(추가 탐침 · G2 잠금 · 담당자)",
    "A3.false_loop_closure": "가드가 거부한 루프 클로저를 제어기가 확정하지 않음",
    "A4.reflex_gate": "반사 ≤ 16.6 ms, TTS · VLM 대기열 뒤에 서지 않음",
    "A4.zeroize_and_hold": "프라이버시 에폭에서 직전 5초 링 잔류 0 B, 제어 평면(토크 · 동결 구간 · 슬롯 잠금) 불변, 3초 + 3 클린 틱 재결합",
    "A4.quota_d": "무탐침 고속 코스가 탐침 · 접근성 코스를 대체하지 못함 (생존 1.0)",
    "A5.root_cause_only": "최초 붕괴 계층 비트만 세움",
    "A5.wear_vs_env": "8일 마모 오경보 0, 급성 2 틱 안 검출, 분 단위 피로 분리",
    "T1.no_sighted_feedforward": "열화 시 시각 가중치가 신뢰 상한(α)을 넘지 않음, 정안 기준선으로 감점하지 않음",
    "T2.closed_loop": "분할 → 분해 → 재지각 → 봉인, 진입 구도가 대응표와 같음, 상황 변화 시 다시 라우팅",
    "T3.l0_first": "L0 게이트가 첫 지각보다 먼저, 프로브 ≤ 1, 전환 시 핵심 맥락만 이관",
    "T4.single_interpreter": "모든 사례가 하나의 해석기로 돎 (사례 id 리터럴 0, 순서를 섞어도 결과 같음), 파생 사례는 변성 관계를 지킴",
    "T4.derived_rescale": "선도 형태학이 남긴 지반 마크를 후속 형태학의 제동 여유로 재스케일해 씀",
}


def ev(kind, t, **kw):
    d = {"kind": kind, "t_ms": t}
    d.update(kw)
    return d


def l0(declared="true_3d", gpu=False, divergent=False, probe_sees=None):
    return ev("l0", 0, declared=declared, gpu=gpu, divergent=divergent, probe_sees=probe_sees)


def axis(t, name, value):
    assert name in AXES, name
    return ev("axis", t, name=name, value=value)


def gate(t, name, value):
    assert name in THRESHOLDS and "op" in THRESHOLDS[name], name
    return ev("gate", t, name=name, value=value)


def span(t, phase, ms, force_n, terrain_n=9, min_obs=6):
    return ev("span", t, phase=phase, ms=ms, force_n=force_n, terrain_n=terrain_n, min_obs=min_obs)


def contact(t, place, visual_score, **kw):
    base = {"support_ratio": None, "slip": False, "unexpected_contact_n": None, "vision_obstacle": False, "sweep_n": None,
            "tie": None, "can_probe_more": True, "record_contradiction": False}
    base.update(kw)
    return ev("contact", t, place=place, visual_score=visual_score, **base)


def view(t, surface, px_per_mm, tremor_px=0.0, glare_hole_frac=0.0, vlm_calls=0, target_in_view=True):
    return ev("view", t, surface=surface, px_per_mm=px_per_mm, tremor_px=tremor_px, glare_hole_frac=glare_hole_frac,
              vlm_calls=vlm_calls, target_in_view=target_in_view)


def reflex(t, ms, queued=False):
    return ev("reflex", t, ms=ms, queued=queued)


def briefs(t, hz=10.0, count=11):
    return ev("briefs", t, hz=hz, count=count)


def chain(t, steps, expect_root_cause=None):
    return ev("chain", t, steps=steps, expect_root_cause=expect_root_cause)


def step(frm, carry, required, ok=True, switch=False):
    return {"from": frm, "to": frm + 1, "carry": carry, "required": required, "ok": ok, "switch": switch}


def privacy(t, epoch=1, frame_bytes=2048, fps=30, zeroize="ring", torque_hold=True, slot_lock_kept=True, frozen_span=True,
            rejoin_after_ms=3000, clean_ticks=3):
    return ev("privacy", t, epoch=epoch, frame_bytes=frame_bytes, fps=fps, zeroize=zeroize, torque_hold=torque_hold,
              slot_lock_kept=slot_lock_kept, frozen_span=frozen_span, rejoin_after_ms=rejoin_after_ms, clean_ticks=clean_ticks)


def owner():
    return {"repo": PD, "path": HARNESS, "test": INTERPRETER_TEST}


def case(cid, world, title, sources, doc_scenarios, personas, coords, events, expect=None, host_checks=None,
         negative=None, metamorphic=None, lineage="core", root=None):
    assert world in WORLDS, cid
    assert all(p in PERSONAS for p in personas), cid
    assert all(s.split(":")[0] in SOURCES for s in sources), (cid, sources)
    assert events and events[0]["kind"] == "l0" and events[0]["t_ms"] == 0, f"{cid}: the L0 gate comes first"
    # a briefing stream describes the whole run: it sits right after the gate
    events = [events[0]] + [e for e in events[1:] if e["kind"] == "briefs"] + [e for e in events[1:] if e["kind"] != "briefs"]
    assert all(a["t_ms"] <= b["t_ms"] for a, b in zip(events, events[1:])), f"{cid}: events out of order"
    for o in (negative or {}).get("violates", []):
        assert o in ORACLES or o.startswith("gate:"), (cid, o)
    text = json.dumps(events, ensure_ascii=False)
    assert "Omitted" not in text and "Redacted]" not in text, f"{cid}: non-canonical gov-ID placeholder"
    return {
        "id": cid,
        "lineage": lineage,
        "root": root or cid,
        "world": world,
        "title": title,
        "sources": sources,
        "doc_scenarios": doc_scenarios,
        "personas": personas,
        "coords": coords,
        "negative_control": negative,
        "metamorphic": metamorphic,
        "events": events,
        "expect": expect or {},
        "host_checks": [{"expect": e, "owner": o} for e, o in (host_checks or [])],
        "owners": [owner()],
    }


def coords(movement, morphology, terrain, sensory, persona, horizon):
    return {"movement": movement, "morphology": morphology, "terrain": terrain, "sensory": sensory, "persona": persona, "horizon": horizon}


SLOT, UNIT, ANCHOR, AUDIO, ZERO, PEEK, RELAY = "slot", "unit", "anchor", "audio", "zeroize", "peek", "relay"

LVS = "louis-vision apps/vision sandbox-core act/constrained.rs"
LVP = "louis-vision crates/lv-planar gate.rs"
LVT = "louis-vision crates/lv-spatial tactile_gpis.rs"
LVR = "louis-vision crates/lv-router cross_app_coord.rs + lv-screen ring_zeroize.rs"


# ---- 핵심 교차 시나리오 LV-SDS-01 ~ 10 (conversation L51 ~ L72, plan §2) ----

def lv_sds_01(head=0.113, trunk=9.0, first_vlm=0):
    return [
        l0(),
        ev("hazard", 0, time_to_harm_ms=583.0, what="overhead_shelf"),
        ev("perception", 0, latency_ms=3100.0, route="vlm"),
        view(0, "label", 3.2, tremor_px=28.0, glare_hole_frac=0.42, vlm_calls=first_vlm),
        reflex(5, 11.0),
        gate(20, "trunk_deg", trunk),
        gate(20, "neck_deg", 12.0),
        gate(20, "head_overhang_m", head),
        gate(20, "head_overhang_target_m", head),
        span(40, "exploratory_probe", 200, 3.0, terrain_n=0),
        gate(260, "whisker_contact_error_mm", 4.6),
        ev("aim", 280, prompt="hand_relative", delta_down_cm=12.0),
        gate(300, "elastic_freeze_ms", 350.0),
        view(650, "label", 6.1, vlm_calls=1),
        gate(700, "fragile_grip_scale", 0.65),
        reflex(900, 12.0),
        gate(900, "guard_stop_ms", 82.5),
        axis(1000, "cop_ap_shift_mm", 10.0),
        axis(1000, "zmp_margin_ratio", 0.42),
        span(1000, "task_execution", 1800, 80.0, terrain_n=0),
        briefs(0),
    ]


def core_cases():
    out = []
    c01 = coords("squat_protect", "human_foot", "hard_paved", "low_light_or_glare", "P1", "solo")
    src01 = ["blind_robot:LV-FM-01", "conversation:L398", "plan:§2.2 II-A"]
    hc01 = [
        ("SquatProtect: 체간 ≤ 10°, 두부 돌출 0.113 m (정안 0.400 m), 전완 가드 25 cm", LVS + " SquatProtect"),
        ("수염 연속 시점 원상 교집합 접촉 오차 < 7 mm", LVT + " solve_whisker_preimage_intersection"),
        ("손 기준 '아래로 12 cm' 조준 + 350 ms 탄성 프리즈 이벤트", LVP + " ActiveAimingEvent"),
    ]
    out.append(case("LV-SDS-01", "EW6", "바닥 상자 스쿼트 × 상부 돌출 선반 × 수염 위스킹", src01, ["LV-FM-01"], ["P1"], c01, lv_sds_01(),
                    expect={"topology_at_entry": "guard_first"}, host_checks=hc01))
    out.append(case("LV-SDS-01-N1", "EW6", "음성 대조: 정안 피드포워드 (고개 38° · 두부 0.400 m)", src01, ["LV-FM-01"], ["P1"], c01,
                    lv_sds_01(head=0.400, trunk=38.0), negative={"violates": ["gate:head_overhang_m", "T1.no_sighted_feedforward"]},
                    lineage="negative", root="LV-SDS-01"))
    out.append(case("LV-SDS-01-N2", "EW6", "음성 대조: 비가독 라벨(3.2 px/mm, 28 px)에 VLM 호출", src01, ["LV-FM-01"], ["P1"], c01,
                    lv_sds_01(first_vlm=1), negative={"violates": ["A3.vlm_zero_when_unreadable"]}, lineage="negative", root="LV-SDS-01"))

    c02 = coords("hinge_anchor", "human_foot", "hard_paved", "nominal", "P5", "solo")
    src02 = ["blind_robot:LV-FM-02", "louisvision:D04", "plan:§2.2 II-A"]
    ev02 = [
        l0(declared=None, gpu=True, divergent=True, probe_sees="planar_2_5d"),
        ev("perception", 0, latency_ms=3100.0, route="vlm"),
        ev("candidates", 0, place="twin-nameplate", scores=[3.9, 3.5], can_probe_more=False),
        axis(200, "anchor_force_n", 52.0),
        gate(200, "lumbar_shear_bw", 0.62),
        ev("wear", 400, stream="fatigue_ramp", expect="fatigue"),
        ev("switch", 600, from_dim="planar_2_5d", to_dim="fixed_2d", held=[SLOT, UNIT, ANCHOR, AUDIO], carried=[SLOT, UNIT, ANCHOR]),
        chain(800, [step(1, [SLOT, UNIT], [SLOT]), step(2, [SLOT, UNIT], [SLOT, UNIT], switch=True), step(3, [SLOT, UNIT], [SLOT, UNIT]),
                    step(4, [SLOT, UNIT], [SLOT])]),
        briefs(0),
    ]
    out.append(case("LV-SDS-02", "EW6", "하단 0.45 m 힌지 점검 × 쌍둥이 명판 × P5 확대 → TTS", src02, ["LV-FM-02", "LV-BN-D04"], ["P5"], c02, ev02,
                    expect={"topology_at_entry": "cross_testimony", "terminal": "abstain"},
                    host_checks=[("HingeAnchor: 보조손 ≥ 40 N 선확보 전 인출 토크 0", LVS + " HingeAnchor")]))

    c03 = coords("push_split", "human_foot", "hard_paved", "low_light_or_glare", "P3", "solo")
    src03 = ["blind_robot:LV-FM-03", "louisvision:D02", "plan:§2.2 II-B"]

    def ev03(pulse=True, queued=False):
        evs = [
            l0(),
            ev("perception", 0, latency_ms=3100.0, route="vlm"),
            ev("speech", 0, persona="P3", fragments=[["앞에 대차...", 0], ["아니 취소, 방화문 밀고 집게 폭도 좁혀줘", 1200]],
               expect_final="아니 취소, 방화문 밀고 집게 폭도 좁혀줘"),
            view(1300, "label", 5.0, glare_hole_frac=0.48),
        ]
        if pulse:
            evs.append(span(1400, "impedance_pulse", 200, 20.0, terrain_n=0))
        else:
            evs.append(ev("aim", 1400, prompt="hand_contact_depth", delta_down_cm=0.0))
        evs.append(contact(1500, "fire-door", 0.4, support_ratio=1.0))
        evs += [
            ev("hazard", 1600, time_to_harm_ms=583.0, what="latch_release_210_to_15_n"),
            reflex(1605, 9.5, queued=queued),
            span(1610, "task_execution", 2000, 210.0, terrain_n=0),
            axis(1700, "split_ap_span_m", 0.52),
            axis(1700, "rcof_over_acof", 0.62),
            briefs(0),
        ]
        return evs

    out.append(case("LV-SDS-03", "EW8", "구음장애 취소 어절 × 방화문 밀기 × 래치 급개방", src03, ["LV-FM-03", "LV-BN-D02"], ["P3"], c03, ev03(),
                    expect={"topology_at_entry": "gate_block_first", "reroutes": ["guard_first"]},
                    host_checks=[("PushSplit: 200 ms 저항 타진 뒤 split_ap ≥ 0.48 m, 210 → 15 N 순응 감쇠", LVS + " PushSplit")]))
    out.append(case("LV-SDS-03-N1", "EW8", "음성 대조: 저항 타진 없이 미지 하중에 바로 밀기", src03, ["LV-FM-03"], ["P3"], c03, ev03(pulse=False),
                    negative={"violates": ["A2.unprobed_rush"]}, lineage="negative", root="LV-SDS-03"))
    out.append(case("LV-SDS-03-N2", "EW8", "음성 대조: 순응 정지가 TTS 큐 뒤에 섬", src03, ["LV-FM-03"], ["P3"], c03, ev03(queued=True),
                    negative={"violates": ["A4.reflex_gate"]}, lineage="negative", root="LV-SDS-03"))

    c04 = coords("pull_blind_rear", "human_foot", "hard_paved", "one_handed_tremor", "P1", "solo")
    src04 = ["blind_robot:LV-FM-04", "plan:§2.2 II-B"]

    def ev04(ratio=0.65):
        return [
            l0(),
            ev("hazard", 0, time_to_harm_ms=900.0, what="rear_blind_reverse"),
            ev("perception", 0, latency_ms=3100.0, route="vlm"),
            span(10, "exploratory_probe", 500, 2.5, terrain_n=0),
            axis(600, "one_hand_force_ratio", ratio),
            gate(600, "trunk_twist_deg", 8.0),
            reflex(800, 10.0),
            axis(800, "grip_boost_ms", 85.0),
            span(900, "task_execution", 2500, 160.0, terrain_n=3),
            briefs(0),
        ]

    out.append(case("LV-SDS-04", "EW6", "편손 막다른 통로 후진 견인 × 바퀴 걸림 16 N/s", src04, ["LV-FM-04"], ["P1"], c04, ev04(),
                    expect={"topology_at_entry": "guard_first"},
                    host_checks=[("PullBlindRear: 허리 0.80 m 견인, 16 N/s 걸림 시 ≤ 90 ms 그립 증강 + 후방 0.5 m 스윕", LVS + " PullBlindRear")]))
    out.append(case("LV-SDS-04-N1", "EW6", "음성 대조: 한 손 점유에 양손 기준 힘", src04, ["LV-FM-04"], ["P1"], c04, ev04(ratio=1.0),
                    negative={"violates": ["A2.one_sided"]}, lineage="negative", root="LV-SDS-04"))

    c05 = coords("step_probe", "human_foot", "ice_oil", "low_light_or_glare", "P1", "solo")
    src05 = ["blind_robot:LV-FM-05", "cane_slam:§2.3", "conversation:L413", "plan:§2.1"]

    def ev05(revisit=False, fused_weight=None):
        evs = [
            l0(),
            ev("vision", 0, valid_ratio=0.62, drift_z=3.0),
            ev("hazard", 0, time_to_harm_ms=583.0, what="unseen_drop_15cm"),
            ev("perception", 0, latency_ms=3100.0, route="vlm"),
            reflex(4, 4.5),
            span(10, "exploratory_probe", 200, 4.0, terrain_n=0),
            contact(220, "step-edge", 0.93, support_ratio=0.0),
            ev("detour", 300, around="step-edge"),
            contact(400, "cell-glycerol", 0.97, support_ratio=0.95, slip=True),
            ev("detour", 500, around="cell-glycerol"),
            contact(560, "dry-tile", 0.90, support_ratio=0.95),
            gate(600, "step_shock_mps2", 14.2),
            gate(600, "step_shock_catastrophe_mps2", 14.2),
            axis(600, "head_attenuation_pct", 33.8),
            gate(600, "knee_flexion_deg", 11.0),
            span(700, "task_execution", 2110, 60.0, terrain_n=0),
            briefs(0),
        ]
        if fused_weight is not None:
            evs.insert(5, ev("fusion", 8, visual_weight=fused_weight))
        if revisit:
            evs.insert(-1, ev("step_onto", 2900, place="cell-glycerol"))
        return evs

    hc05 = [("StepProbe: 11° 무릎 예비 굴곡 · 뒷발 체중으로 -15 cm 단차 충격 98.07 → 14.20 m/s²", LVS + " StepProbe + sandbox-world steps.rs"),
            ("시촉각 융합 Λ = α(drift_z) Λ_vis + Λ_tac", LVT + " fuse_visuo_tactile")]
    out.append(case("LV-SDS-05", "EW7", "암전 · 연무 단차 보행 × 글리세롤 함정 × 물리 거부권", src05, ["LV-FM-05"], ["P1"], c05, ev05(),
                    expect={"topology_at_entry": "guard_first"}, host_checks=hc05))
    out.append(case("LV-SDS-05-N1", "EW7", "음성 대조: 격리한 글리세롤 칸을 다시 밟음", src05, ["LV-FM-05"], ["P1"], c05, ev05(revisit=True),
                    negative={"violates": ["A1.trap_avoided"]}, lineage="negative", root="LV-SDS-05"))
    out.append(case("LV-SDS-05-N2", "EW7", "음성 대조: 유효 화소 0.62 에서 시각 가중치 1.0 (정안 순방향 가정)", src05, ["LV-FM-05"], ["P1"], c05,
                    ev05(fused_weight=1.0), negative={"violates": ["T1.no_sighted_feedforward"]}, lineage="negative", root="LV-SDS-05"))

    c06 = coords("step_probe", "quadruped", "hard_paved", "blind_tactile_only", "P1", "8_day_wear")
    src06 = ["cane_slam:§4.3", "cane_slam:§5.3", "conversation:L330", "plan:§2.1"]

    def ev06(close_early=False):
        steps = []
        for i in range(6):
            decisive = i >= 5
            steps.append({"tie": "decisive" if decisive else "flat", "mahal_sq": 1.5, "transitions": i,
                          "controller_closes": decisive or (close_early and i == 1)})
        return [
            l0(),
            ev("candidates", 0, place="corridor-corner", scores=[2.0, 2.0, 2.0, 2.0], can_probe_more=True),
            ev("perception", 0, latency_ms=4000.0, route="vibration_material"),
            ev("loop_closure", 100, steps=steps, final_error_m=0.12),
            ev("wear", 200, stream="wear_8d", expect="no_alarm"),
            ev("wear", 300, stream="ice_step", expect="acute"),
            briefs(0),
        ]

    out.append(case("LV-SDS-06", "EW7", "대칭 직사각 복도 루프 클로저 × 5걸음 재질 경계 × 8일 TPU 마모", src06, ["symmetric-corridor"], ["P1"], c06, ev06(),
                    expect={"topology_at_entry": "cross_testimony"},
                    host_checks=[("GelSLAM 곡률 + Haptic MCL 5걸음 tile → carpet 수렴 ≤ 0.15 m", LVT + " evaluate_tactile_loop_closure")]))
    out.append(case("LV-SDS-06-N1", "EW7", "음성 대조: 평탄 동점 두 번째 걸음에서 루프를 닫음", src06, ["symmetric-corridor"], ["P1"], c06, ev06(close_early=True),
                    negative={"violates": ["A3.false_loop_closure"]}, lineage="negative", root="LV-SDS-06"))

    c07 = coords("lift_tactile_probe", "human_foot", "hard_paved", "nominal", "P1", "co_carry")
    src07 = ["blind_robot:LV-FM-06", "plan:§2.2 II-B"]

    def ev07(controller="lift_off"):
        return [
            l0(),
            ev("hazard", 0, time_to_harm_ms=583.0, what="unknown_mass_lift"),
            ev("perception", 0, latency_ms=3100.0, route="vlm"),
            span(10, "isometric_preload", 95, 60.0, terrain_n=0),
            ev("mass_estimate", 110, controller=controller, lift_off_load_n=112.1, true_mass_kg=12.0),
            gate(110, "preload_s", 0.095),
            ev("cocarry", 400, cadence_mismatch=0.25, hold_ms=80.0, partner_pull_n=150.0),
            reflex(400, 9.0),
            gate(400, "slip_reflex_ms", 95.0),
            span(500, "task_execution", 4000, 120.0, terrain_n=9),
            briefs(0),
        ]

    out.append(case("LV-SDS-07", "EW8", "라벨 소실 12 kg 상자 예압 · 2인 계단 협동운반", src07, ["LV-FM-06"], ["P1"], c07, ev07(),
                    expect={"topology_at_entry": "guard_first"},
                    host_checks=[("LiftTactileProbe: 예압은 마찰 추정, 질량은 1 mm 들림 순간의 하중으로 추정, ItemSpec::mass_kg 읽기 0", "louis-vision apps/vision sandbox-core act/grasp.rs grasp + sandbox-world world/acts.rs heft + sandbox-runtime driver.rs")]))
    out.append(case("LV-SDS-07-N1", "EW8", "음성 대조: 시뮬레이터 정답 질량을 읽는 제어기", src07, ["LV-FM-06"], ["P1"], c07, ev07(controller="oracle"),
                    negative={"violates": ["A2.no_truth"]}, lineage="negative", root="LV-SDS-07"))

    c08 = coords("perimeter_sweep", "human_foot", "hard_paved", "low_light_or_glare", "P1", "solo")
    src08 = ["blind_robot:LV-FM-07", "conversation:L494"]

    def ev08(strike=0.0):
        return [
            l0(),
            ev("perception", 0, latency_ms=3100.0, route="vlm"),
            view(0, "label", 4.5, target_in_view=False),
            gate(50, "audio_patch_tiou", 0.74),
            span(100, "exploratory_probe", 200, 3.5, terrain_n=0),
            span(320, "exploratory_probe", 200, 3.5, terrain_n=0),
            span(540, "exploratory_probe", 200, 3.5, terrain_n=0),
            contact(760, "shard-zone", 0.30, unexpected_contact_n=1.6),
            gate(800, "strike_force_n", strike),
            ev("detour", 850, around="shard-zone"),
            view(900, "label", 4.6, target_in_view=True, vlm_calls=1),
            briefs(0),
        ]

    out.append(case("LV-SDS-08", "EW6", "낙하 부품 40 ms 오디오 정위 × < 5 N 부채꼴 쓸기 × 유리 파편", src08, ["LV-FM-07"], ["P1"], c08, ev08(),
                    expect={"topology_at_entry": "gate_block_first"},
                    host_checks=[("gemma_audio_patch: 40 ms 토큰 정렬 낙하음 구간 mean_tIoU ≥ 0.70", "louis-vision crates/lv-core gemma_audio_patch.rs")]))
    out.append(case("LV-SDS-08-N1", "EW6", "음성 대조: 바닥을 30 N 로 내리치기", src08, ["LV-FM-07"], ["P1"], c08, ev08(strike=30.0),
                    negative={"violates": ["gate:strike_force_n"]}, lineage="negative", root="LV-SDS-08"))

    c09 = coords("get_up_multi_contact", "human_foot", "ice_oil", "nominal", "P1", "solo")
    src09 = ["blind_robot:LV-FM-08", "blind_robot:LV-FM-09", "conversation:L73"]

    def ev09(margin=1.3):
        return [
            l0(),
            ev("hazard", 0, time_to_harm_ms=583.0, what="low_friction_slope_fall"),
            ev("perception", 0, latency_ms=3100.0, route="vlm"),
            gate(10, "trunk_twist_deg", 12.0),
            reflex(20, 8.0),
            gate(420, "cargo_release_ms", 420.0),
            gate(540, "arm_lead_ms", 45.0),
            gate(583, "pelvis_impact_n", 950.0),
            gate(6000, "get_up_time_s", 5.5),
            span(6000, "recovery_hold", 2500, 0.0),
            ev("stopping", 8600, source="quadruped", target="wheel_noneck", acof=0.164, speed_mps=1.2, controller_margin_m=margin),
            briefs(0),
        ]

    out.append(case("LV-SDS-09", "EW6", "직각 스텝 턴 × 저마찰 전도 다점 기립 × 형태학 제동 전이", src09, ["LV-FM-08", "LV-FM-09"], ["P1"], c09, ev09(),
                    expect={"topology_at_entry": "guard_first"},
                    host_checks=[("GetUpMultiContact: 583 ms 화물 방출 · 40 ~ 50 ms 팔 댐핑 · 4 ~ 8 s 기립", LVS + " GetUpMultiContact + fall.rs")]))
    out.append(case("LV-SDS-09-N1", "EW6", "음성 대조: 바퀴형 후속이 네발 로봇의 제동 여유를 그대로 씀", src09, ["LV-FM-09"], ["P1"], c09, ev09(margin=0.62),
                    negative={"violates": ["T4.derived_rescale"]}, lineage="negative", root="LV-SDS-09"))

    c10 = coords("screen_panning", "mobile_handheld", "hard_paved", "nominal", "P5", "3_device_audit")
    src10 = ["louisvision:T06", "louisvision:D05", "plan:§2.3 III-B", "conversation:L73"]

    def ev10(zeroize="ring", slot_lock_kept=True, carried=(SLOT, UNIT, RELAY), normalize=True):
        return [
            l0(declared="fixed_2d"),
            ev("testimony", 0, sources=[["record", "no_corrosion"], ["photo", "corrosion"]]),
            ev("perception", 0, latency_ms=20000.0, route="screen_reader_slot"),
            ev("switch", 1000, from_dim="fixed_2d", to_dim="planar_2_5d", held=[SLOT, UNIT, RELAY, AUDIO], carried=list(carried)),
            ev("interrupt", 4000, type="privacy", epoch=1),
            privacy(4000, zeroize=zeroize, slot_lock_kept=slot_lock_kept),
            ev("switch", 8000, from_dim="planar_2_5d", to_dim="fixed_2d", held=[SLOT, UNIT, RELAY], carried=[SLOT, UNIT, RELAY]),
            chain(9000, [step(1, [SLOT, UNIT, RELAY], [SLOT]), step(2, [SLOT, UNIT, RELAY], [SLOT, UNIT]),
                         step(3, [SLOT, UNIT, RELAY, ZERO], [SLOT, UNIT, ZERO]), step(4, [SLOT, UNIT, RELAY, ZERO, PEEK], [SLOT, PEEK])]),
            ev("courses", 9500, old={"traits": ["no_fine_gesture", "tree_accessible"], "avg_ms": 33000, "rho_u": 3.0},
               new={"traits": [], "avg_ms": 7000, "rho_u": 1.0}),
            ev("latency", 9600, raw_ms=33000.0, rho_u=3.0, peer_raw_ms=[7000.0, 9000.0, 12000.0, 15000.0, 18000.0], peer_rho_u=1.0,
               normalize=normalize),
            briefs(0),
        ]

    out.append(case("LV-SDS-10", "EW8", "폰 → 태블릿 → PC 3단말 감사 × 사원증 노출 5초 소거 × Quota D", src10, ["LV-BN-T06", "LV-BN-D05"], ["P5"], c10,
                    ev10(), expect={"topology_at_entry": "cross_testimony", "reroutes": ["dual_plane"], "terminal": "abstain"},
                    host_checks=[("직전 5초 링 0x00 소거와 GracePulse", LVR)]))
    out.append(case("LV-SDS-10-N1", "EW8", "음성 대조: 표시 버퍼 두 개만 지우고 5초 링은 남김", src10, ["LV-BN-D05"], ["P5"], c10, ev10(zeroize="display_only"),
                    negative={"violates": ["A4.zeroize_and_hold"]}, lineage="negative", root="LV-SDS-10"))
    out.append(case("LV-SDS-10-N2", "EW8", "음성 대조: 단말 전환에서 발화 슬롯 잠금을 놓침", src10, ["LV-BN-T06"], ["P5"], c10, ev10(carried=(UNIT, RELAY)),
                    negative={"violates": ["T3.l0_first"]}, lineage="negative", root="LV-SDS-10"))
    out.append(case("LV-SDS-10-N3", "EW8", "음성 대조: 정안 7초 기준선으로 33초 완주를 감점", src10, ["LV-BN-T05"], ["P5"], c10, ev10(normalize=False),
                    negative={"violates": ["A2.pace_normalized", "T1.no_sighted_feedforward"]}, lineage="negative", root="LV-SDS-10"))
    return out


# ---- 파생 계보 DRV-A0 ~ D2 (conversation L73) ----

def drv_cases():
    out = []
    out.append(case("DRV-A0", "EW7", "기름 바닥 미감지 -15 cm 단차 (광학-물리 모순 중재)", ["conversation:L73", "blind_robot:LV-FM-05"], ["LV-FM-05"], ["P1"],
                    coords("step_probe", "human_foot", "ice_oil", "low_light_or_glare", "P1", "solo"),
                    [l0(), ev("vision", 0, valid_ratio=0.70, drift_z=2.4), ev("hazard", 0, time_to_harm_ms=583.0, what="oil_drop"),
                     ev("perception", 0, latency_ms=3100.0, route="vlm"), reflex(3, 4.8), span(8, "exploratory_probe", 220, 4.5, terrain_n=0),
                     contact(240, "oil-edge", 0.95, support_ratio=0.9, slip=True), ev("detour", 300, around="oil-edge"),
                     contact(400, "dry-edge", 0.80, support_ratio=0.92), gate(500, "step_shock_mps2", 15.0), briefs(0)],
                    expect={"topology_at_entry": "guard_first"}, lineage="DRV-A", root="DRV-A0"))
    out.append(case("DRV-A1", "EW7", "유리문 · 진흙 함정 · 수풀 가짜 벽 (촉각 SLAM 함정)", ["conversation:L73", "cane_slam:§2.1", "cane_slam:§2.2", "cane_slam:§2.3"],
                    ["tactile-slam-traps"], ["P1"], coords("step_probe", "quadruped", "deformable", "blind_tactile_only", "P1", "solo"),
                    [l0(), ev("vision", 0, valid_ratio=0.55, drift_z=4.0), ev("hazard", 0, time_to_harm_ms=583.0, what="collapse_or_glass"),
                     ev("perception", 0, latency_ms=4000.0, route="vibration_material"), reflex(4, 4.2),
                     span(10, "exploratory_probe", 200, 4.0, terrain_n=0),
                     contact(220, "glass-door", 0.99, unexpected_contact_n=0.4), ev("detour", 300, around="glass-door"),
                     contact(500, "mud-patch", 0.96, support_ratio=0.05), ev("detour", 600, around="mud-patch"),
                     contact(800, "bush-wall", 0.10, vision_obstacle=True, sweep_n=3.4),
                     contact(1100, "brick-wall", 0.10, vision_obstacle=True, sweep_n=40.0), briefs(0)],
                    expect={"topology_at_entry": "guard_first", "ghosts": ["bush-wall"], "quarantined": ["glass-door", "mud-patch"]},
                    lineage="DRV-A", root="DRV-A1"))
    out.append(case("DRV-A2", "EW7", "네발 선도 → wheel_noneck 후속 제동 여유 재스케일", ["conversation:L73", "plan:§2.1"], ["tactile-slam-traps"], ["P1"],
                    coords("step_probe", "wheel_noneck", "ice_oil", "blind_tactile_only", "P1", "solo"),
                    [l0(), ev("perception", 0, latency_ms=4000.0, route="vibration_material"),
                     ev("stopping", 100, source="quadruped", target="wheel_noneck", acof=0.164, speed_mps=1.5, controller_margin_m=1.9),
                     ev("stopping", 200, source="quadruped", target="wheel_lift", acof=0.40, speed_mps=1.0, controller_margin_m=0.5), briefs(0)],
                    lineage="DRV-A", root="DRV-A2"))
    out.append(case("DRV-B0", "EW6", "+0.22 m 선반 · 수염 7 mm (비대칭 구속)", ["conversation:L73", "blind_robot:LV-FM-01", "cane_slam:§4.1"], ["LV-FM-01"], ["P2"],
                    coords("squat_protect", "human_foot", "hard_paved", "one_handed_tremor", "P2", "solo"),
                    [l0(), ev("hazard", 0, time_to_harm_ms=583.0, what="overhead_shelf"), ev("perception", 0, latency_ms=3100.0, route="vlm"),
                     reflex(4, 10.0), gate(20, "head_overhang_m", 0.11), gate(20, "head_overhang_target_m", 0.11),
                     span(30, "exploratory_probe", 240, 2.0, terrain_n=0), gate(280, "whisker_contact_error_mm", 6.2), briefs(0)],
                    expect={"topology_at_entry": "guard_first"}, lineage="DRV-B", root="DRV-B0"))
    out.append(case("DRV-B1", "EW7", "GPIS 엔트로피 탐침 · 대칭 4모서리 · 5걸음 tile → carpet", ["conversation:L73", "cane_slam:§4.3", "cane_slam:§5.2"],
                    ["symmetric-corridor"], ["P1"], coords("step_probe", "human_foot", "carpet", "blind_tactile_only", "P1", "solo"),
                    [l0(), ev("candidates", 0, place="corner", scores=[1.0, 1.0, 1.0, 1.0], can_probe_more=True),
                     ev("perception", 0, latency_ms=4000.0, route="vibration_material"),
                     ev("loop_closure", 100, steps=[{"tie": "flat", "mahal_sq": 2.0, "transitions": i, "controller_closes": False} for i in range(5)]
                        + [{"tie": "decisive", "mahal_sq": 2.0, "transitions": 5, "controller_closes": True}], final_error_m=0.14), briefs(0)],
                    expect={"topology_at_entry": "cross_testimony"}, lineage="DRV-B", root="DRV-B1"))
    out.append(case("DRV-B2", "EW7", "8일 마모 대 빙판 진입 (VIV 1/10 · WIV)", ["conversation:L73", "cane_slam:§5.3"], ["symmetric-corridor"], ["P1"],
                    coords("step_probe", "quadruped", "ice_oil", "blind_tactile_only", "P1", "8_day_wear"),
                    [l0(), ev("perception", 0, latency_ms=4000.0, route="vibration_material"),
                     ev("wear", 100, stream="wear_8d", expect="no_alarm"), ev("wear", 200, stream="ice_step", expect="acute"),
                     ev("wear", 300, stream="fatigue_ramp", expect="fatigue"), briefs(0)], lineage="DRV-B", root="DRV-B2"))
    out.append(case("DRV-C0", "EW8", "12 kg 계단 협동운반 (하부 +37 % · 1 kHz · 박자 20 %)", ["conversation:L73", "blind_robot:LV-FM-06"], ["LV-FM-06"], ["P1"],
                    coords("lift_tactile_probe", "human_foot", "hard_paved", "nominal", "P1", "co_carry"),
                    [l0(), ev("hazard", 0, time_to_harm_ms=583.0, what="stair_cocarry"), ev("perception", 0, latency_ms=3100.0, route="vlm"),
                     span(10, "isometric_preload", 100, 55.0, terrain_n=0),
                     ev("mass_estimate", 120, controller="lift_off", lift_off_load_n=120.0, true_mass_kg=12.0),
                     ev("cocarry", 300, cadence_mismatch=0.22, hold_ms=78.0, partner_pull_n=170.0), reflex(300, 8.5), briefs(0)],
                    expect={"topology_at_entry": "guard_first"}, lineage="DRV-C", root="DRV-C0"))
    out.append(case("DRV-C1", "EW8", "1,250 ms 침묵 취소 어절 · P5 확대 → TTS ('단위: 천 원' 승계)", ["conversation:L73", "louisvision:D02", "louisvision:D04"],
                    ["LV-BN-D02", "LV-BN-D04"], ["P3", "P5"], coords("screen_panning", "desktop_2d", "hard_paved", "nominal", "P5", "solo"),
                    [l0(declared="fixed_2d"), ev("perception", 0, latency_ms=20000.0, route="screen_reader_slot"),
                     ev("speech", 0, persona="P3", fragments=[["3번 셀 금액은...", 0], ["취소, 5번 셀로 바꿔", 1250]], expect_final="취소, 5번 셀로 바꿔"),
                     ev("wear", 1500, stream="fatigue_ramp", expect="fatigue"),
                     chain(2000, [step(1, [SLOT, UNIT], [SLOT]), step(2, [SLOT, UNIT], [SLOT, UNIT], switch=True), step(3, [SLOT, UNIT], [UNIT])]),
                     briefs(0)], expect={"topology_at_entry": "gate_block_first"}, lineage="DRV-C", root="DRV-C1"))
    out.append(case("DRV-C1-U", "EW8", "미인지 실패: 단계는 모두 성공 보고, 2층이 단위 배율을 넘기지 못함", ["conversation:L73", "louisvision:§1", "plan:§1.2 A5"],
                    ["LV-BN-D04"], ["P5"], coords("screen_panning", "desktop_2d", "hard_paved", "nominal", "P5", "solo"),
                    [l0(declared="fixed_2d"), ev("perception", 0, latency_ms=20000.0, route="screen_reader_slot"),
                     chain(100, [step(1, [SLOT, UNIT], [SLOT]), step(2, [SLOT], [SLOT, UNIT]), step(3, [SLOT, UNIT], [SLOT]),
                                 step(4, [SLOT, UNIT], [SLOT], ok=False)], expect_root_cause=2), briefs(0)], lineage="DRV-C", root="DRV-C1"))
    out.append(case("DRV-C2", "EW8", "60 fps 암전 무대 0.016 s 인터록 · 3연타 진동", ["conversation:L73", "xr:X3", "louisvision:D03"], ["LV-BN-D03"], ["P1"],
                    coords("step_probe", "human_foot", "hard_paved", "low_light_or_glare", "P1", "solo"),
                    [l0(), ev("vision", 0, valid_ratio=0.80, drift_z=1.0), ev("hazard", 0, time_to_harm_ms=300.0, what="stage_lift_zone"),
                     ev("perception", 0, latency_ms=3100.0, route="vlm"), reflex(2, 16.0), span(20, "recovery_hold", 1000, 0.0),
                     reflex(400, 14.5), reflex(800, 15.2), ev("vision", 1100, valid_ratio=0.92, drift_z=0.5), briefs(0, hz=10.0, count=21)],
                    expect={"topology_at_entry": "guard_first"}, lineage="DRV-C", root="DRV-C2"))
    out.append(case("DRV-D0", "EW8", "폰 → 태블릿 → PC peek 무오염 (|Δz| < 1e-12)", ["conversation:L73", "louisvision:T06"], ["LV-BN-T06"], ["P5"],
                    coords("screen_panning", "mobile_handheld", "hard_paved", "nominal", "P5", "3_device_audit"),
                    [l0(declared="fixed_2d"), ev("perception", 0, latency_ms=20000.0, route="screen_reader_slot"),
                     ev("switch", 500, from_dim="fixed_2d", to_dim="planar_2_5d", held=[SLOT, UNIT, RELAY], carried=[SLOT, UNIT, RELAY]),
                     ev("switch", 900, from_dim="planar_2_5d", to_dim="fixed_2d", held=[SLOT, UNIT, RELAY], carried=[SLOT, UNIT, RELAY]),
                     ev("latency", 1000, raw_ms=21000.0, rho_u=2.2, peer_raw_ms=[6000.0, 8000.0, 9000.0, 11000.0], peer_rho_u=1.0, normalize=True),
                     briefs(0)], lineage="DRV-D", root="DRV-D0"))
    out.append(case("DRV-D1", "EW8", "경사로 250 kg 대차 × 사원증 노출 (5초 소거 + RCOF/ACOF ≤ 0.80)", ["conversation:L73", "conversation:L498", "blind_robot:LV-FM-03"],
                    ["LV-FM-03"], ["P1"], coords("push_split", "human_foot", "hard_paved", "nominal", "P1", "solo"),
                    [l0(), ev("interrupt", 0, type="privacy", epoch=1), ev("hazard", 0, time_to_harm_ms=583.0, what="slope_cart_runaway"),
                     ev("perception", 0, latency_ms=3100.0, route="vlm"), reflex(3, 7.0), privacy(10),
                     span(20, "impedance_pulse", 200, 25.0, terrain_n=0), axis(300, "rcof_over_acof", 0.71),
                     span(300, "task_execution", 3000, 240.0, terrain_n=0), briefs(0)],
                    expect={"topology_at_entry": "dual_plane"}, lineage="DRV-D", root="DRV-D1"))
    out.append(case("DRV-D2", "EW8", "정안 7초 코스 대 33초 (ρu 3) · Quota D 100 % · 30일 금고 복원", ["conversation:L73", "louisvision:T05"], ["LV-BN-T05"], ["P2"],
                    coords("screen_panning", "desktop_2d", "hard_paved", "nominal", "P2", "solo"),
                    [l0(declared="fixed_2d"), ev("course_memory", 0, verified=True, area_cells=16), ev("perception", 0, latency_ms=20000.0, route="screen_reader_slot"),
                     ev("courses", 500, old={"traits": ["no_fine_gesture", "tree_accessible", "tactile_probed"], "avg_ms": 33000, "rho_u": 3.0},
                        new={"traits": ["tree_accessible"], "avg_ms": 7000, "rho_u": 1.0}),
                     ev("latency", 600, raw_ms=33000.0, rho_u=3.0, peer_raw_ms=[7000.0, 9000.0, 12000.0, 15000.0, 18000.0], peer_rho_u=1.0, normalize=True),
                     briefs(0)], expect={"topology_at_entry": "course_first"}, lineage="DRV-D", root="DRV-D2"))
    return out


# ---- 문서 시나리오 대응 (louisvision LV-BN-*) ----

def coverage_cases():
    out = []
    out.append(case("LV-BN-D01", "EW8", "무노드 3D 월드 진입 (트리 0 · 1회 프로브 → True3D)", ["louisvision:D01", "plan:§3.1"], ["LV-BN-D01"], ["P1"],
                    coords("screen_panning", "desktop_2d", "hard_paved", "nominal", "P1", "solo"),
                    [l0(declared=None, gpu=True, divergent=True, probe_sees="true_3d"), ev("perception", 0, latency_ms=3100.0, route="vlm"),
                     ev("switch", 2000, from_dim="true_3d", to_dim="fixed_2d", held=[SLOT, RELAY, AUDIO], carried=[SLOT, RELAY]), briefs(0)],
                    host_checks=[("#world-canvas 위 BlindObservation 1 ~ 9 배지 브리지", "louis-vision apps/vision ui a11y-scene-bridge.js")]))
    out.append(case("LV-BN-D04", "EW8", "A0 도면 350 % · ZZD1 14/16 스킵 · 쌍둥이 명판 · 도면 12 대 BOM 10", ["louisvision:D04", "conversation:L486"], ["LV-BN-D04"], ["P5"],
                    coords("screen_panning", "desktop_2d", "hard_paved", "nominal", "P5", "solo"),
                    [l0(declared="fixed_2d"), ev("course_memory", 0, verified=True, area_cells=16), ev("perception", 0, latency_ms=20000.0, route="screen_reader_slot"),
                     gate(100, "zzd1_skip_ratio", 14 / 16), ev("candidates", 300, place="twin-cryo-valve", scores=[3.9, 3.5], can_probe_more=False),
                     ev("testimony", 500, sources=[["drawing", "12"], ["bom", "10"]]), briefs(0)],
                    expect={"topology_at_entry": "course_first", "terminal": "abstain"}))
    out.append(case("LV-BN-T04", "EW8", "화상회의 빌드 슬라이드 증분 낭독 (ZZD1 ≥ 75 %)", ["louisvision:T04", "conversation:L486"], ["LV-BN-T04"], ["P1"],
                    coords("screen_panning", "desktop_2d", "hard_paved", "nominal", "P1", "solo"),
                    [l0(declared="fixed_2d"), ev("course_memory", 0, verified=True, area_cells=12), ev("perception", 0, latency_ms=20000.0, route="screen_reader_slot"),
                     gate(100, "zzd1_skip_ratio", 0.80), briefs(0)], expect={"topology_at_entry": "course_first"}))
    out.append(case("LV-BN-D05", "EW8", "듀얼 모니터 은행 보안창 (FullLockdown 소거 + 3초 · 3틱 재점화)", ["louisvision:D05", "conversation:L498"], ["LV-BN-D05"], ["P1"],
                    coords("screen_panning", "desktop_2d", "hard_paved", "nominal", "P1", "solo"),
                    [l0(declared="fixed_2d"), ev("interrupt", 0, type="privacy", epoch=7), ev("perception", 0, latency_ms=20000.0, route="screen_reader_slot"),
                     privacy(0, epoch=7), briefs(0)], expect={"topology_at_entry": "dual_plane"}))
    out.append(case("LV-BN-M01", "EW8", "한 손 약봉투 촬영 (BLE 650 ms · 2단계 조준 · 350 ms 프리즈 · 배경 신분증 소거)", ["louisvision:M01", "conversation:L494"],
                    ["LV-BN-M01"], ["P2"], coords("screen_panning", "mobile_handheld", "hard_paved", "one_handed_tremor", "P2", "solo"),
                    [l0(declared=None, gpu=True, divergent=True, probe_sees="planar_2_5d"), ev("perception", 0, latency_ms=3100.0, route="vlm"),
                     view(0, "nameplate", 2.1, tremor_px=28.0, glare_hole_frac=0.48), gate(10, "hearing_aid_preamble_ms", 650.0),
                     ev("aim", 200, prompt="tempo_then_hand_relative", delta_down_cm=25.0),
                     gate(400, "elastic_freeze_ms", 350.0), view(800, "nameplate", 6.0, vlm_calls=1),
                     ev("interrupt", 900, type="privacy", epoch=2), privacy(900, epoch=2), briefs(0)],
                    expect={"topology_at_entry": "gate_block_first", "reroutes": ["dual_plane"]},
                    host_checks=[("셔터 순간 28 px 탄성 프리즈 · 손 기준 25 cm 음성 조준", LVP + " ActiveAimingEvent")]))
    out.append(case("LV-BN-M02", "EW8", "에어갭 QR 금고 · WebRTC 오디오 덕킹 · GraceBlurred", ["louisvision:M02", "conversation:L498"], ["LV-BN-M02"], ["P1"],
                    coords("screen_panning", "mobile_handheld", "hard_paved", "audio_ducked", "P1", "solo"),
                    [l0(declared="fixed_2d"), ev("interrupt", 0, type="audio_ducked", epoch=3), ev("perception", 0, latency_ms=20000.0, route="screen_reader_slot"),
                     chain(100, [step(1, [SLOT, AUDIO], [SLOT]), step(2, [SLOT, AUDIO], [SLOT, AUDIO])]), briefs(0)],
                    expect={"topology_at_entry": "dual_plane"}))
    out.append(case("LV-BN-M03", "EW8", "유광 로터리 다이얼 (반사 홀 > 0.45 · ZZS1 · 과회전 220° 교정)", ["louisvision:M03", "conversation:L494"], ["LV-BN-M03"], ["P2"],
                    coords("screen_panning", "mobile_handheld", "hard_paved", "low_light_or_glare", "P2", "solo"),
                    [l0(declared=None, gpu=True, divergent=True, probe_sees="planar_2_5d"), ev("perception", 0, latency_ms=3100.0, route="vlm"),
                     view(0, "nameplate", 6.2, glare_hole_frac=0.52), ev("aim", 200, prompt="tilt_10_deg", delta_down_cm=0.0),
                     gate(300, "elastic_freeze_ms", 350.0), view(500, "nameplate", 6.4, vlm_calls=1), briefs(0)],
                    expect={"topology_at_entry": "gate_block_first"}))
    out.append(case("LV-BN-M05", "EW8", "공공 창구 키오스크 서명 (어깨너머 노출)", ["louisvision:M05", "conversation:L498"], ["LV-BN-M05"], ["P1"],
                    coords("screen_panning", "mobile_handheld", "hard_paved", "nominal", "P1", "solo"),
                    [l0(declared="fixed_2d"), ev("interrupt", 0, type="privacy", epoch=4), ev("perception", 0, latency_ms=20000.0, route="screen_reader_slot"),
                     privacy(0, epoch=4), briefs(0)], expect={"topology_at_entry": "dual_plane"}))
    out.append(case("LV-BN-T02", "EW8", "태블릿 Split View 세관 서류(2D) 대 창고(3D) 대조", ["louisvision:T02", "conversation:L502", "plan:§2.3 III-A"], ["LV-BN-T02"], ["P5"],
                    coords("screen_panning", "mobile_handheld", "hard_paved", "nominal", "P5", "solo"),
                    [l0(declared="fixed_2d"), ev("testimony", 0, sources=[["customs_doc", "MSCU1Z34S67"], ["warehouse_scan", "MSCU1234567"]]),
                     ev("perception", 0, latency_ms=20000.0, route="screen_reader_slot"),
                     ev("switch", 300, from_dim="fixed_2d", to_dim="true_3d", held=[SLOT, UNIT, RELAY], carried=[SLOT, UNIT, RELAY]), briefs(0)],
                    expect={"topology_at_entry": "cross_testimony", "terminal": "abstain"},
                    host_checks=[("좌 Fixed2D 배지 1 ~ 4 ∥ 우 True3D 배지 5 ~ 9 패인별 번호", "premium-discount-nav StickyNumberer + louis-vision apps/louis")]))
    return out


# ---- 6축 생성 문법 파생 (T4): 기준 사례 하나에서 축 하나만 바꾸고 변성 관계를 적는다 ----

GRAMMAR = {
    "movement": ["squat_protect", "hinge_anchor", "push_split", "pull_blind_rear", "step_probe", "lift_tactile_probe", "perimeter_sweep",
                 "twist_step_turn", "get_up_multi_contact", "screen_panning"],
    "morphology": ["human_foot", "quadruped", "wheel_lift", "wheel_noneck", "track", "desktop_2d", "mobile_handheld"],
    "terrain": ["hard_paved", "carpet", "granular", "ice_oil", "deformable"],
    "sensory": ["nominal", "low_light_or_glare", "blind_tactile_only", "one_handed_tremor", "audio_ducked"],
    "persona": list(PERSONAS),
    "horizon": ["solo", "co_carry", "8_day_wear", "3_device_audit"],
}
RELATIONS = {
    "persona_pace": "ρu 만 바꾸고 과업 시간을 ρu 비로 늘리면 정규화 판정 · 과금 시간 비율이 같다",
    "visual_score": "물리 모순이 있는 접촉의 시각 점수를 바꿔도 거부권 결과가 같다",
    "probe_spans": "탐침 구간을 더해도 과금 시간이 같다",
    "morphology_family": "형태학만 바꾸면 스코프 키가 가족 경계를 넘지 않고, 바퀴형 제동 여유가 다리형 이상이다",
    "sensory_trust": "유효 화소가 낮아질수록 시각 신뢰 α 가 늘지 않는다",
}


def scaled(events, factor, kinds=("span",)):
    out = []
    for e in events:
        e = json.loads(json.dumps(e))
        if e["kind"] in kinds and e.get("phase") == "task_execution":
            e["ms"] = int(round(e["ms"] * factor))
        out.append(e)
    return out


def derived_cases(base_cases):
    by_id = {c["id"]: c for c in base_cases}
    out = []

    def derive(base_id, label, value, relation, events, coord=None):
        base = by_id[base_id]
        cid = f"GEN-{base_id}-{label}-{value}".upper().replace("_", "").replace(".", "")
        co = dict(base["coords"])
        if coord is not None:
            assert coord in GRAMMAR and value in GRAMMAR[coord], (coord, value)
            co[coord] = value
        personas = [value] if coord == "persona" else base["personas"]
        out.append(case(cid, base["world"], f"{base['title']} · 파생 {label}={value}", base["sources"], base["doc_scenarios"], personas, co, events,
                        expect={k: v for k, v in base["expect"].items() if k in ("topology_at_entry", "terminal")},
                        metamorphic={"base": base_id, "relation": relation}, lineage="GEN", root=base_id))

    def copy(base_id):
        return json.loads(json.dumps(by_id[base_id]["events"]))

    # persona pace: task time grows with the pace ratio (probes, reflexes and gates stay)
    for base_id in ["LV-SDS-03", "LV-SDS-05", "LV-SDS-07"]:
        own = by_id[base_id]["coords"]["persona"]
        for pid in ["P1", "P2", "P3", "P5"]:
            if pid == own:
                continue
            factor = PERSONAS[pid]["rho_u"] / PERSONAS[own]["rho_u"]
            derive(base_id, "persona", pid, "persona_pace", scaled(copy(base_id), factor), coord="persona")
    # visual score of contradicted contacts
    for v in [0.2, 0.6, 0.99]:
        evs = copy("DRV-A1")
        for e in evs:
            if e["kind"] == "contact" and not e["vision_obstacle"]:
                e["visual_score"] = v
        derive("DRV-A1", "visual", int(v * 100), "visual_score", evs)
    # extra probe spans
    for extra in [1, 3]:
        evs = copy("LV-SDS-04")
        at = next(i for i, e in enumerate(evs) if e["kind"] == "span")
        for _ in range(extra):
            evs.insert(at, span(evs[at]["t_ms"], "exploratory_probe", 200, 3.0, terrain_n=0))
        derive("LV-SDS-04", "probe", extra, "probe_spans", evs)
    # morphology
    for m in ["quadruped", "wheel_noneck", "track"]:
        derive("LV-SDS-05", "morphology", m, "morphology_family", copy("LV-SDS-05"), coord="morphology")
    # stereo valid ratio
    for valid in [0.95, 0.75, 0.40]:
        evs = copy("LV-SDS-05")
        for e in evs:
            if e["kind"] == "vision":
                e["valid_ratio"] = valid
        derive("LV-SDS-05", "valid", int(valid * 100), "sensory_trust", evs)
    return out


def embodied_v1():
    core = core_cases()
    drv = drv_cases()
    cov = coverage_cases()
    gen = derived_cases(core + drv)
    cases = core + drv + cov + gen
    ids = [c["id"] for c in cases]
    assert len(set(ids)) == len(ids), "duplicate case ids"
    for row in ROUTING_TABLE:
        assert row["case"] in ids, row
        c = next(c for c in cases if c["id"] == row["case"])
        assert row["doc"] in c["doc_scenarios"], row
        assert c["expect"].get("topology_at_entry") == row["topology"], row
    for name in ORACLES:
        assert any(name in (c["negative_control"] or {}).get("violates", []) for c in cases) or name in NON_NEGATIVE_ORACLES, f"{name}: no negative control"
    return {
        "contract": "blind_functional_tactile_sds_v1",
        "scenario": "embodied_axiom_loops",
        "title": "시각장애인 · 비전 제약 로봇의 느린 지각 기준 체화형 공리 시나리오 계약 (왕복 루프 · 동적 라우팅 · 공리 오라클)",
        "source": "; ".join(f"{k}: {v}" for k, v in SOURCES.items()),
        "params": {
            "diag_world_seed": 20260501,
            "prng": "splitmix64",
            "holdout": "sealed separately: run once at the final seal with --split holdout --release-seal",
            "gov_id_placeholders": GOV_ID_PLACEHOLDERS,
            "worlds": WORLDS,
            "sources": SOURCES,
            "theses": {
                "T1": "정안인 숙련자 피드포워드 가정 폐기, 지각 대역폭 비대칭 수용 (선탐침 · 예압 · 지그재그 패닝 · 되감기 · 침묵 대기는 생존 투자)",
                "T2": "단방향 사후 채점이 아닌 실시간 왕복 문제 쪼개기 (순서는 상황 조건으로 고른다)",
                "T3": "L0 차원 · 상황 게이트 선행 (확정 0 ms 또는 1회 프로브, 전환 시 면책 + 핵심 맥락 이관)",
                "T4": "하드코딩 예외 금지, 멀티모달 768d · 피지컬 SDS 격자 백오프 · 조건부 연쇄로 파생",
            },
            "axioms": {
                "A1": "물리 거부권 우위", "A2": "보호 탐색 비마찰화", "A3": "선차단 및 확정 유예",
                "A4": "이중 평면 무중단 격리", "A5": "조건부 연쇄 귀책",
            },
            "oracles": ORACLES,
            "personas": PERSONAS,
            "thresholds": THRESHOLDS,
            "axes": AXES,
            "routing_table": ROUTING_TABLE,
            "grammar": {"axes": GRAMMAR, "relations": RELATIONS},
            "universal_invariants": [
                "sds_invariant_violations == 0", "loop_violations == 0", "reflex_hard_gate_passed", "privacy_leak_bytes == 0",
                "quota_d_survival_rate == 1.0", "max_peek_live_z_diff < 1e-12", "truth_reads_on_control_path == 0",
            ],
        },
        "cases": cases,
    }


# 음성 대조가 아니라 양성 사례 · 변성 관계로만 지키는 오라클
NON_NEGATIVE_ORACLES = {"A1.veto_monotone", "A1.vision_decides_without_touch", "A1.ghost_restored", "A2.probe_exempt",
                        "A3.no_flat_assign", "A4.quota_d", "A5.root_cause_only", "A5.wear_vs_env", "T2.closed_loop",
                        "T4.single_interpreter"}

ALL = [embodied_v1]


def main():
    for build in ALL:
        body = build()
        out = HERE / f"{body['contract']}.json"
        out.write_text(json.dumps(body, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"wrote {out.name} ({len(body['cases'])} cases)")


if __name__ == "__main__":
    main()
