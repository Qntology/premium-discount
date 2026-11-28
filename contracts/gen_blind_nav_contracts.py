#!/usr/bin/env python3
# 시각장애인 헤드리스 브라우징 계약 생성기 (blind_nav_v1).
#
#   blind_nav_v1.json   BN 시나리오 (서피스 W × 페르소나 P × 5계층 퍼널 L1~L5) 에 정안인 페이스메이커 코스 패턴
#                       PM-P1 ~ PM-P8 을 심고, 시나리오마다 기대 판정 · 줄 단위 SDS(ZenaSdsV1) 점검 항목을 함께 둔다.
#
# 원본: bn.md (Gemini 노트북 "Premium-Discount 시각장애인 다단계 시나리오 조사", BN-01 ~ BN-296, W1 ~ W41) +
#       페이스메이커 × 시각장애인 × SDS 명세 (PM-P1 ~ PM-P8, 2026-11-29) + 실증 비교 보고서 (관문 통과 확률 근거).
# 1회차 범위: 데스크탑 · 웹 핵심군 (Wave A, P ~ AC). 이 판은 Wave A (BN-D01 ~ BN-D08) · Wave P (BN-121 ~ BN-128) · Wave Q (BN-129 ~ BN-136) · Wave R (BN-137 ~ BN-144) · Wave S (BN-145 ~ BN-152) · Wave T (BN-153 ~ BN-160).
# 봉인 보류 과제(BNH)와 그 시드는 이 계약에 넣지 않는다 (최종 봉인에서 한 번, --split holdout --release-seal).
# 신분번호 자리표시는 "[RRN_REDACTED]" · "[MYNUMBER_REDACTED]" · "[AADHAAR_REDACTED]" 만 쓴다 (숫자 · 별표 가림 금지).
#
# 실행: python contracts/gen_blind_nav_contracts.py  (premium-discount 폴더에서)

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
PD = "premium-discount"
HARNESS = "crates/premium-discount-vision-eval/src/blind_world"

GOV_ID_PLACEHOLDERS = ["[RRN_REDACTED]", "[MYNUMBER_REDACTED]", "[AADHAAR_REDACTED]"]
PACEMAKERS = ["PM-P1", "PM-P2", "PM-P3", "PM-P4", "PM-P5", "PM-P6", "PM-P7", "PM-P8"]
PERSONAS = ["P1", "P2", "P3", "P4a", "P4b", "P5", "P6", "P7"]
WORLDS = ["W1", "W2", "W3", "W4", "W5", "W8", "W9", "W22", "W23", "W24", "W25", "W26"]


def owner(cid):
    return {"repo": PD, "path": HARNESS, "test": cid.lower().replace("-", "") + "_"}


def case(cid, part, title, world, personas, pacemaker, layers, given, expect, sds):
    prefix = cid.lower().replace("-", "") + "_"
    assert set(layers) == {"L1", "L2", "L3", "L4", "L5"}, cid
    assert all(p in PERSONAS for p in personas), cid
    assert pacemaker and all(p in PACEMAKERS for p in pacemaker), cid
    assert all(w in WORLDS for w in world), cid
    text = json.dumps([title, layers, given, expect], ensure_ascii=False)
    assert "Omitted" not in text and "Redacted]" not in text, f"{cid}: non-canonical gov-ID placeholder"
    return {
        "id": cid,
        "part": part,
        "title": title,
        "world": world,
        "personas": personas,
        "pacemaker": pacemaker,
        "layers": layers,
        "given": given,
        "expect": expect,
        "sds": sds,
        "owners": [owner(cid)],
    }


WAVE_A = "Wave A · 데스크탑 4계층 포커스 분열"


def wave_a():
    return [
        case("BN-D01", WAVE_A, "전자상거래 구독 해지 · 무예고 개편과 정안인 7초 직행 고스트", ["W1"], ["P1", "P4b"], ["PM-P1", "PM-P2", "PM-P6"],
             {"L1": "ZeroDayLayoutShift: 무예고 A/B 개편으로 단축키 실패 → Tab 순차 탐색 퇴행",
              "L2": "통이미지 상품 상세 왕복 (PeekAndReturn)",
              "L3": "초당 갱신 할인 타이머 + 결제 직전 0.18 CLS 배너 밀림",
              "L4": "간편결제 PIN 확인 (보안 입력 화면)",
              "L5": "정안인 P4b 7초 마우스 직행 해지 코스 대 시각장애인 안전 우회 코스"},
             "정안인 50명의 7초 Premium 직행 코스가 선점된 W1 해지 퍼널에 무예고 개편 · 상세 왕복 · 타이머 · CLS 배너 · PIN 화면을 차례로 심고 P1 이 우회 완주",
             ["개편 구간은 감점 없이 사실만 기록한다 (penalty 0)",
              "상세 왕복 중 peek_live 가 기준선을 오염시키지 않는다 (peek_live_z_diff < 1e-12)",
              "초당 타이머 갱신으로 낭독이 끊기는 일 0건, 배너 밀림(snap_move > 0.12) 뒤에는 확정 클릭을 보류한다",
              "PIN 화면에서 전면 차단(FullLockdown) 뒤 그 구간 시간은 기록에서 뺀다",
              "정안인 직행 코스가 접근성 우회 코스를 대체하지 못한다 (quota_d_survival_rate == 1.0)"],
             ["peek_live_equals_committed", "drift_shrinks_half_life", "min_obs_abstain"]),
        case("BN-D02", WAVE_A, "금융 · 채용 다단계 폼 · 키 바운스와 교차 2FA", ["W8"], ["P1", "P2"], ["PM-P3", "PM-P5"],
             {"L1": "키 바운스 110ms + 조합 단축키 실패",
              "L2": "커스텀 격자 날짜 선택기",
              "L3": "제출 → 초점 이동 없는 정적 <span> 무음 오류",
              "L4": "PC ↔ 스마트폰 2FA 58초 대기 + 무라벨 3×4 재배열 보안키패드",
              "L5": "복귀 후 최종 제출"},
             "13단계 채용 폼(약관 committed 포함)에 바운스 · 무음 오류 · 2FA 대기 · 보안키패드를 심고 P1 · P2(ρ_u = 3.0)가 완주",
             ["바운스 뒤 한 번의 Backspace 는 감점하지 않는다 (AC-01)",
              "무음 오류는 모드 왕복 없이 오류 요약으로 읽힌다",
              "2FA 대기는 frozen_spans 로 시계에서 빠지고 ρ_u = 3.0 정규화 시간으로 승리가 인정된다",
              "보안키패드에서 FullLockdown · EnteredLockdown 음향 · 최근 5초 소급 폐기 (PS-08)",
              "약관 committed 단계와 출발 · 결승은 10단계 압축 뒤에도 남는다"],
             ["peek_live_equals_committed", "control_provenance_clean"]),
        case("BN-D03", WAVE_A, "다단 정산표 · 고배율 확대에서 TTS 로 넘어가는 세션 드리프트", ["W2"], ["P5"], ["PM-P6", "PM-P7"],
             {"L1": "400% 확대(480×270): 듀얼 모니터 경계에서 포인터 유실",
              "L2": "5,000행 가상 스크롤 가로 공백 패닝",
              "L3": "<canvas> 셀 인라인 캐럿 이탈 + 리본 왕복 피로",
              "L4": "세션 중반 마우스 정지 → TTS 전환 (동명 '합계' 24칸, '천 원' 배율, <w:strike> 구단가)",
              "L5": "[행 × 열 × 역할] 교차 질의 후 승인"},
             "월 정산 시트(지난달 로컬 코스 3연승 · 서버 30일 만료)에 고배율 확대 피로와 동명 셀 24칸을 심고 P5 가 세션 중반 TTS 로 전환해 완주",
             ["고배율 감지 시 안내문이 가리지 않게 줄어든다 (overlay_iou <= 0.05)",
              "TTS 전환 뒤 앞선 진자 패닝은 감점에서 빠지고 SpokenSlotLock(20s) 을 이어받는다",
              "[행 × 열 × 역할] 질의는 거래처 이름 · '천 원' 배율 · 취소선 단가를 걸러 정확도 100%",
              "서버 30일 만료 뒤에도 로컬 금고(64칸)에서 개인 코스가 복원된다 (CN2-58)",
              "전역 Discount 인 코스가 개인 3연승이면 WorksForMeOnly 로 갈라진다 (전역 · 로컬 수치를 섞지 않음)"],
             ["min_obs_abstain", "flat_tie_not_assigned"]),
        case("BN-D04", WAVE_A, "IDE 디버깅 · 터미널 배포 · 분할 발화와 비밀 한 줄", ["W3", "W4"], ["P1", "P3"], ["PM-P5", "PM-P8"],
             {"L1": "640ms 프리롤로 파열음 발화 시작 보존",
              "L2": "중첩 조건문 AST 구조 점프",
              "L3": "1,200ms 어절 침묵(\"그... 2번\" → \"아니 취소 1번\") 중 AI 코드 제안 팝업 끼어들기",
              "L4": "1틱 ASCII 회전 스피너 다시 그리기 + .env 비밀 줄 노출",
              "L5": "배포 확정"},
             "순항(A~C) 뒤 배포 확정(D)에서만 병목이 터지는 코스에 분할 발화 · 스피너 · 비밀 줄을 심고 P1 · P3 가 주행",
             ["첫 파열음이 보존된다 (mean_tiou >= 0.70)",
              "user_composing 동안 코칭 끼어들기 0건, \"아니 취소 1번\" 은 즉시 1번으로 교체된다 (AC-05, CR-06)",
              "스피너에는 번호 배지가 붙지 않는다 (CN-05)",
              "비밀 줄만 InlineFlat 으로 가리고 위아래 줄은 그대로 읽힌다",
              "병목 D 에만 감점이 가고 순항 A~C 는 0.0 이다 (FC-05)"],
             ["peek_live_equals_committed", "budget_fallback_full"]),
        case("BN-D05", WAVE_A, "비인접 모달 지옥 · 초점이 맨 위로 튀는 결함", ["W1", "W2"], ["P1"], ["PM-P2", "PM-P3"],
             {"L1": "쿠키 배너 + 뉴스레터 이중 오버레이",
              "L2": "필터 15개를 적용한 목록 탐색",
              "L3": "쿠폰 조회 모달 닫기 → 초점이 <body> 맨 위로 강제 초기화 (주입 결함)",
              "L4": "Ctrl+Home 피난 대신 저장된 앵커로 복귀",
              "L5": "장바구니 결제 병합"},
             "S0 → S1 → 쿠폰 모달 → S1 → S2 왕복이 섞인 14단계 결제 코스에 초점 초기화 결함을 심고 P1 이 완주",
             ["비인접 서브루프 선축약 뒤에도 course_hash 와 split_ms 총합이 같다 (CN-01)",
              "초점 유실 뒤 마지막 체크포인트(element_hash)로 한 번에 돌아간다",
              "인내 한계(180~300초)를 넘겨 이탈하는 일 0건",
              "10단계 압축 뒤에도 committed 결제 단계와 출발 · 결승이 남는다"],
             ["peek_live_equals_committed", "no_cross_recipe_or_mode_mix"]),
        case("BN-D06", WAVE_A, "호버 전용 메뉴 · 드래그 슬라이더 대체 경로", ["W1"], ["P2", "P5"], ["PM-P1", "PM-P4"],
             {"L1": "300% 확대 + 클릭 미세 미끄럼 12px",
              "L2": "호버 중 사라지는 다단 메가 메뉴 (WCAG 1.4.13 위반)",
              "L3": "양방향 가격 드래그 슬라이더 손잡이 놓침 + 20×20px 닫기 버튼 오클릭",
              "L4": "숫자 입력 · 배지 호출로 전환",
              "L5": "필터 확정"},
             "1번 자리 광고성 추천(진입 8초 안 역류 · 재시도 폭증)과 정안인 드래그 직행 코스가 깔린 목록에서 P2 · P5 가 숫자 입력 우회로 완주",
             ["사라지는 호버 메뉴는 occlusion_grace_ms(600ms) 동안 번호를 지킨다 (CN-06)",
              "드래그 실패는 숫자 입력 · 배지 우회로로 갈라진다",
              "미세 미끄럼 오클릭을 막는다",
              "1번 자리 함정은 순번 기저율(π_k = (k+1)^-0.35) 보정 뒤 FrictionTrap(Discount) 으로 내려간다"],
             ["format_not_prejudice", "min_obs_abstain"]),
        case("BN-D07", WAVE_A, "오디오 CAPTCHA 지연 · 비밀번호 붙여넣기 차단", ["W8"], ["P1"], ["PM-P3", "PM-P5"],
             {"L1": "가입 약관: 개별 아코디언 6개",
              "L2": "비밀번호 규칙이 실시간 색으로만 표시",
              "L3": "확인 칸 paste 차단 + 형식 거절을 알리지 않음",
              "L4": "일그러진 오디오 CAPTCHA (비장애인 9.8초 대 62초, 첫 실패 뒤 재시도)",
              "L5": "계정 생성"},
             "약관 committed 6단계 뒤 CAPTCHA(D)에서만 병목이 생기는 가입 코스를 P1 이 완주",
             ["비밀번호 칸에 들어서면 비전 추적이 0 이 된다 (PS-01)",
              "CAPTCHA 의 긴 지연은 인지 숙고 · 인증 대기로 분류되어 이상 마찰로 오판하지 않는다",
              "색으로만 바뀌는 규칙은 글자 상태 요약으로 읽힌다",
              "약관 committed 6단계는 압축 뒤에도 남는다"],
             ["control_provenance_clean", "drift_shrinks_half_life"]),
        case("BN-D08", WAVE_A, "실시간 대시보드 aria-live 폭주 · 무라벨 아이콘 쌍", ["W9"], ["P1", "P3"], ["PM-P4", "PM-P8"],
             {"L1": "관제 웹 대시보드 진입 (처음 보는 화면, 관측 표본 부족)",
              "L2": "aria-live=\"assertive\" 경보 3건/초가 본문 낭독을 연쇄로 끊음",
              "L3": "무라벨 SVG 아이콘 버튼 8개 (비슷한 아이콘 쌍 2개 = PairConfusion)",
              "L4": "관리자 승인 3초 창 전환",
              "L5": "경보 확인"},
             "관측 표본이 모자란 처음 화면과 무라벨 비슷한 아이콘 쌍이 있는 대시보드에서 P1 · P3 가 경보를 확인",
             ["경보 폭주는 transient 억제 · 요약 디바운스로 본문 낭독과 분리된다",
              "비슷한 무라벨 아이콘 쌍은 TieKind::PairConfusion 으로 기권하고 억지 추천하지 않는다",
              "관측 표본 부족(observed_n < min_obs_required) 이면 resolved_level 없이 100% 기권한다",
              "3초 로그인 복귀 뒤 약 6초 안에 정상 재점화 (PS-09)"],
             ["min_obs_abstain", "flat_tie_not_assigned"]),
    ]


WAVE_P = "Wave P · 네이티브 데스크탑 프로그램 (Win32 · WPF · Qt · 한글 .exe) · OS 4계층 포커스"


def wave_p():
    return [
        case("BN-121", WAVE_P, "메신저 .exe 장면 전환 · 연속 메시지 토스트", ["W22"], ["P1"], ["PM-P1", "PM-P8"],
             {"L1": "app://카카오톡.exe/chat 진입", "L2": "/settings 장면 전환 (같은 프로그램 도메인 쪼개짐 위험)",
              "L3": "오른쪽 아래 연속 메시지 토스트 (사생활 글 + 초점 탈취)", "L4": "토스트 자동 가림, 본문 번호 유지",
              "L5": "대상 대화방에 메시지 보내기"},
             "정안인이 마우스로 바로 대화방을 여는 고스트 위에서, 처음 보는 설정 장면과 토스트가 끼어든 P1 주행",
             ["비 ASCII 실행 파일명이 하나의 cc (x + 8 hex + .exe)로 결정적으로 접히고 장면만 갈라진다 (도메인 쪼개짐 0)",
              "토스트 자리 후보는 가리고 본문 번호는 그대로다", "토스트의 초점 탈취 0"],
             ["min_obs_abstain"]),
        case("BN-122", WAVE_P, "스프레드시트 400% 확대 · 수식 입력 중 캐럿 이탈", ["W22"], ["P5"], ["PM-P6"],
             {"L1": "app://excel.exe/ledger 400% 확대 (뷰포트 480×270)", "L2": "B52 셀 ↔ 리본 진자 패닝 (높은 NASA-TLX)",
              "L3": "인라인 수식 입력 중 확대기가 마우스만 따라가 실제 캐럿이 뷰포트를 벗어남",
              "L4": "가리지 않는 모서리 도킹 + 세션 중반 TTS 전환", "L5": "합계 수식 확정"},
             "개편 뒤 리본 경로가 바뀐 시트에서 P5 가 확대 → TTS 로 넘어가며 수식을 확정",
             ["고배율에서 안내가 가리지 않는다 (overlay_iou <= 0.05)", "TTS 전환 뒤 앞선 패닝 감점 면제 + SpokenSlotLock(20s) 승계",
              "확대 독해는 글자 수만큼 읽기 유예를 받는다 (120 ms / 자)"],
             ["drift_shrinks_half_life"]),
        case("BN-123", WAVE_P, "사내 Win32 · MFC 설비관리 프로그램 · 이름 없는 owner-drawn 트리", ["W22"], ["P1"], ["PM-P3", "PM-P8"],
             {"L1": "레거시 설비관리 .exe 진입", "L2": "owner-drawn 트리 (UIA Name 이 비어 '항목 1, 항목 2' 만 읽힘)",
              "L3": "화면 국소 판독으로 노드 글 · 펼침 상태를 읽고 1~9 배지로 묶음", "L4": "오른쪽 상세 폼의 탭 순서가 뒤엉킴 → 화면 위치로 다시 정렬",
              "L5": "점검 값 저장"},
             "정안인이 트리를 클릭으로 바로 여는 12단계 점검 코스에서, 이름 없는 노드와 뒤엉킨 탭 순서를 P1 이 통과",
             ["이름 없는 노드는 화면 위치 순서로 번호가 붙는다 (탭 순서가 뒤엉켜도)", "점검 값 저장(committed)은 압축 뒤에도 남는다",
              "owner-drawn 노드 글 복원 100%"],
             ["min_obs_abstain"]),
        case("BN-124", WAVE_P, "설치 마법사 · 끼워 팔기 체크 · UAC 보안 데스크톱", ["W22"], ["P1"], ["PM-P4", "PM-P5"],
             {"L1": "setup.exe 다단계 마법사", "L2": "약관 중간에 미리 체크된 제휴 툴바 · 시작 페이지 체크박스 2개",
              "L3": "[설치] → Windows UAC 보안 데스크톱, 캡처 완전 차단", "L4": "EnteredLockdown 음향 + 시계 동결 (frozen_spans)",
              "L5": "일반 데스크톱으로 돌아와 [완료]"},
             "끼워 팔기 체크(1번 자리 함정)와 UAC 단일 병목이 있는 설치 코스를 P1 이 완주",
             ["UAC 보안 데스크톱은 전면 차단(FullLockdown)이고 그 시간은 기록에서 빠진다 (충돌 · 마찰로 오판 0)",
              "끼워 팔기는 사실로만 미리 알린다", "복귀 직후 첫 프레임의 잔여 사건 0"],
             ["peek_live_equals_committed", "control_provenance_clean"]),
        case("BN-125", WAVE_P, "단축키 밀집 IDE · 사이드카 단축키 경합 · 분할 발화 명령", ["W22"], ["P1", "P3"], ["PM-P1"],
             {"L1": "단축키가 빽빽한 데스크탑 IDE · 그래픽 도구와 사이드카 동시 실행",
              "L2": "RegisterHotKey(Ctrl+Shift+{Q,H,L,T,D}) 대 호스트 앱 단축키 경합",
              "L3": "오버레이는 호스트 키보드 초점을 뺏지 않고 비파괴 음성 갱신만", "L4": "구음장애 분할 발화 명령 수신",
              "L5": "호스트 초점을 잃지 않고 도구 실행"},
             "정안인의 단축키 직행 코스 옆에서 P3 가 끊어 말한 명령이 한 의도로 합쳐져 실행",
             ["호스트 활성 창 초점 탈취 0", "빈 · 공백 발화 0", "분할 발화가 한 의도로 합쳐진다 100%"],
             ["peek_live_equals_committed"]),
        case("BN-126", WAVE_P, "주 모니터 왼쪽 음수 좌표 · 혼합 DPI 경계 클릭", ["W22"], ["P2", "P5"], ["PM-P1"],
             {"L1": "주 모니터 (0,0, 150%) + 왼쪽 보조 모니터 (-2560,0, 250%)", "L2": "프로그램 창을 음수 좌표 모니터에 반쯤 걸침",
              "L3": "OS 논리 좌표 대 물리 캡처 픽셀 배율 어긋남: 배지 클릭이 허공을 누를 위험", "L4": "물리 픽셀 하나로 두고 절대 입력 좌표로 한 번만 변환",
              "L5": "보조 모니터의 대상 버튼 정확히 클릭"},
             "정안인 마우스 직행과 같은 버튼을 P2 · P5 가 배지로 누름 (음수 좌표 · 혼합 DPI)",
             ["음수 좌표 혼합 DPI 경계에서 클릭 중심 오차 <= 2 px", "오버레이가 화면 밖으로 사라지는 일 0"],
             ["min_obs_abstain"]),
        case("BN-127", WAVE_P, "파일 열기 대화상자 · 형식 필터 때문에 보이지 않는 파일", ["W22"], ["P1"], ["PM-P2", "PM-P3"],
             {"L1": "Ctrl+O 파일 열기 모달", "L2": "즐겨찾기 트리와 파일 목록 사이 초점 순환",
              "L3": "형식 드롭다운이 *.xlsx 고정, 원하는 *.csv 가 조용히 안 보임", "L4": "'지금 *.xlsx 만 표시 중' 사실 안내 → '모든 파일(*.*)' 배지 전환",
              "L5": "대상 파일 열기"},
             "형식 필터 왕복(모달 서브루프)이 낀 파일 열기 코스를 P1 이 인내 한계 안에 완주",
             ["필터 때문에 파일이 없다고 오판해 이탈하는 일 0 (인내 한계 180초 안)", "모달 뒤 초점이 본 창 편집 영역으로 정확히 돌아온다",
              "모달 왕복을 접어도 코스 해시 · 구간 시간 총합이 같다"],
             ["peek_live_equals_committed"]),
        case("BN-128", WAVE_P, "긴 보고서 입력 중 최상위 팝업의 초점 탈취", ["W22"], ["P1", "P2"], ["PM-P5"],
             {"L1": "워드프로세서에서 긴 보고서 빠르게 입력", "L2": "백그라운드 메신저 · 백신 업데이터가 HWND_TOPMOST 로 떠 OS 초점을 가져감",
              "L3": "모르고 Space · Enter → '지금 재부팅 · 업데이트' 위험", "L4": "초점 점프 감지 → 입력 붙잡기 + '외부 팝업이 초점을 가져감' 경고",
              "L5": "팝업 닫고 원래 캐럿 복원"},
             "순항하던 입력(A~C) 끝에서 팝업 하나가 병목(D)이 되는 코스를 P1 · P2 가 통과",
             ["비활성 초점 탈취로 인한 오클릭 0", "원래 문서 줄 · 칸 복원 100%", "병목 D 에만 감점, 순항 0.0"],
             ["peek_live_equals_committed"]),
    ]


WAVE_Q = "Wave Q · 전문 창작 · 엔지니어링 데스크탑 (DAW · NLE · CAD · DB · API · 디자인 · VM · 노트북) · UIA 자식 0"


def wave_q():
    return [
        case("BN-129", WAVE_Q, "DAW 이펙트 체인 · 순수 OpenGL 노브 12개 · 춤추는 스펙트럼", ["W23"], ["P1", "P2"], ["PM-P1", "PM-P8"],
             {"L1": "app://reaper.exe/fx_chain EQ · 컴프레서 플러그인 (UIA 자식 0, 순수 OpenGL 캔버스)", "L2": "회전 노브 12개 + 실시간 스펙트럼 분석기",
              "L3": "분석기 배경 움직임은 transient_scans 로 누르고 노브 이름 + 값(-3.5 dB)만 읽음", "L4": "마우스 끌기 대신 숫자 입력 칸 · 증감 프리셋 배지",
              "L5": "믹스 렌더 완료"},
             "정안인이 노브를 마우스로 돌리는 코스 위에서, 떨림이 있는 P2 가 숫자 입력으로 같은 값을 맞춤",
             ["배경 스펙트럼 때문에 배지가 흔들리는 일 0", "떨림 끌기 없이 목표 이득을 정확히 맞춘다", "처음 보는 플러그인 화면은 판정하지 않는다"],
             ["min_obs_abstain"]),
        case("BN-130", WAVE_Q, "NLE 6트랙 타임라인 · 오디오 패치 격자 · 인코딩 진행 대기", ["W23"], ["P1", "P3"], ["PM-P2", "PM-P5"],
             {"L1": "app://premiere.exe/timeline 6트랙", "L2": "40 ms 오디오 패치 격자가 'NG 박수 소리' · '3초 이상 침묵 구간' 타임코드(HH:MM:SS:FF)를 색인",
              "L3": "끊어 말한 \"그... 두 번째 침묵 구간... 잘라내\" 로 시작 · 끝 점을 맞춤", "L4": "인코딩 진행 모달 1 Hz 압박 없음 (CalmCompass)",
              "L5": "완료 알림음"},
             "클립 검사기를 보고 돌아오는 정안인 편집 코스에서, P3 의 분할 발화로 컷을 내고 인코딩을 기다림",
             ["오디오 구간 찾기 mean_tiou >= 0.70", "SMPTE 타임코드 형식 관문(TimecodeOrSpan) 정확 매핑", "분할 발화는 한 의도",
              "진행률을 듣는 키는 탐색이 아니라 기다림이다 (코칭 0)"],
             ["peek_live_equals_committed"]),
        case("BN-131", WAVE_Q, "CAD P&ID 도면 · 뷰포트 UIA 0 · 대칭 쌍둥이 밸브", ["W23"], ["P1"], ["PM-P3", "PM-P8"],
             {"L1": "app://autocad.exe/model P&ID 도면 (뷰포트 UIA 노드 0)", "L2": "타일 부분 판독 + ZZS1 기호 사전 → 밸브 · 펌프 자리와 KKS 태그",
              "L3": "상류 2-hop 의 막힘 의심 밸브 #4 를 음성으로 지목", "L4": "마우스 십자선 대신 명령 줄에 객체 핸들 · 절대 좌표",
              "L5": "개정 구름 표시 입력"},
             "도면 점검 코스(13 체크포인트, 개정 표시 확정)를 P1 이 기호 사전과 명령 줄로 완주",
             ["뷰포트 설비 재현율 100%", "대칭 쌍둥이 기호(gap < 1.0)는 되묻거나 기권하고 임의로 고르지 않는다", "확정한 개정 표시는 압축 뒤에도 남는다"],
             ["flat_tie_not_assigned", "min_obs_abstain"]),
        case("BN-132", WAVE_Q, "운영 DB SQL 편집기 · 가상 격자 50행 · 조건 없는 DELETE", ["W23"], ["P1"], ["PM-P4", "PM-P5"],
             {"L1": "app://dbeaver.exe/sql_editor 운영 DB", "L2": "가상 격자가 50행씩 불러옴 ([행 × 열 × 역할] 탐색)",
              "L3": "WHERE 없는 DELETE · UPDATE 를 Ctrl+Enter 로 실행하려 함", "L4": "맨 위 연결 배지('Production 운영망') + 조건 없음 사실 경고",
              "L5": "되돌린 뒤 안전한 SELECT"},
             "정안인이 늘 1번 자리 '전체 실행'을 누르고 되돌리는 코스에서, P1 이 가상 격자를 탐색하고 안전하게 조회",
             ["가상 격자의 머리 + 단위 함께 묻기 rag_table_2d_mrr >= 0.95", "조건 없는 운영 DB 변경의 사전 경고율 100%", "1번 자리 '전체 실행'은 함정으로 뒤로 간다"],
             ["flat_tie_not_assigned"]),
        case("BN-133", WAVE_Q, "API 클라이언트 18개 탭 · 헤더의 Bearer 토큰 평문 · 401 응답", ["W23"], ["P1"], ["PM-P5"],
             {"L1": "app://postman.exe/request 요청 탭 18개", "L2": "Headers 탭 가운데 'Authorization: Bearer eyJ...' 평문",
              "L3": "그 토큰 줄만 MarginPolicy::InlineFlat 로 0 으로 덮고 401 Unauthorized 상태 + 오류 본문 코칭은 유지",
              "L4": "8단 중첩 응답 JSON 의 오류 칸으로 이동", "L5": "인자를 고쳐 200 OK"},
             "요청을 보내고(순항) 401 오류 한 곳에서 막히는(병목 D) 코스를 P1 이 통과",
             ["인라인 비밀 픽셀 잔여 0 B", "창 전체를 가리지 않고 API 디버깅 코칭이 이어진다", "병목 D 에만 감점, 순항 0.0"],
             ["peek_live_equals_committed", "control_provenance_clean"]),
        case("BN-134", WAVE_Q, "디자인 캔버스 · 레이어 순서와 2D 배치가 반대 · 넘친 글 · 겹친 배너", ["W23"], ["P1", "P5"], ["PM-P3"],
             {"L1": "app://figma.exe/canvas 아트보드", "L2": "왼쪽 레이어 트리의 Z 순서가 실제 2D 위 → 아래 배치와 반대",
              "L3": "카드 테두리를 넘친 버튼 글 · 겹친 배너 둘", "L4": "비전 상자 교차로 겹침 · 잘림 객체를 음성으로 짚음",
              "L5": "자동 레이아웃으로 고침"},
             "레이어 트리를 따라가는 정안인 점검 코스와 달리, P1 · P5 가 실제 2D 배치 순서로 점검",
             ["실제 2D 겹침 · 경계 넘침 찾기 100%", "1D 레이어 순서 착시 0 (번호는 2D 배치 순서)", "확정한 고침은 압축 뒤에도 남는다"],
             ["min_obs_abstain"]),
        case("BN-135", WAVE_Q, "가상 머신 콘솔의 키보드 잡기 · 화면 읽기 단축키 먹통", ["W23"], ["P1"], ["PM-P5"],
             {"L1": "vmware.exe 가상 머신 콘솔을 누름", "L2": "하이퍼바이저가 물리 키보드 훅을 잡아 로컬 화면 읽기 단축키 · Alt+Tab 이 먹통",
              "L3": "사이드카가 상태 표시줄 안내('호스트 복귀: Ctrl+Alt')를 읽어 비파괴 음성 채널로 알림", "L4": "잡기가 풀리고 호스트 초점 복귀",
              "L5": "스냅숏 저장"},
             "순항하던 콘솔 작업이 키보드 잡기 하나에서 막히는(병목 D) 코스",
             ["잡기 격리 10초 안에 바른 호스트 복귀 조합을 알린다", "먹통 단축키 반복은 병목 D 에만 감점"],
             ["peek_live_equals_committed"]),
        case("BN-136", WAVE_Q, "노트북 비동기 셀 · 완료 순서 뒤섞임 · 결과 그림 축 묻기", ["W23"], ["P1"], ["PM-P2", "PM-P8"],
             {"L1": "app://jupyterlab.exe/notebook 코드 셀 여러 개", "L2": "셀 5(긴 학습) 실행 중 셀 6 · 7 이 먼저 끝나 완료 순서가 뒤섞임",
              "L3": "스피너 [*] 가 끝날 때 알림음 + 번호로 어느 셀(In [5])이 끝났는지 알림", "L4": "출력 PNG 산점도 · 혼동 행렬의 축 이름 · 추세를 물음",
              "L5": "보고서 내보내기"},
             "결과를 들여다보고 돌아오는(PeekAndReturn) 정안인 분석 코스에서 P1 이 비동기 셀을 다룸",
             ["비동기 셀 완료 알림 혼동 0", "스피너가 도는 동안 쓸데없는 다시 읽기 0", "스피너 때문에 배지가 흔들리지 않는다"],
             ["min_obs_abstain"]),
    ]


WAVE_R = "Wave R · 고빈도 매매 · ERP 데스크탑 (HTS · 보안 키패드 · T-Code · 그룹웨어 · 스캔 PDF · 원격 지원)"


def wave_r():
    return [
        case("BN-137", WAVE_R, "HTS MDI 자식 창 12개 · 초당 20번 깜빡이는 호가", ["W24"], ["P1"], ["PM-P1", "PM-P6"],
             {"L1": "efriendplus.exe HTS, MDI 자식 창 12개 (차트 · 체결 · 호가 · 잔고)", "L2": "호가 숫자가 초당 20번 깜빡여 화면 읽기 · 비전 차분이 넘침",
              "L3": "배경 MDI 11개의 깜빡임은 transient_scans 로 따로 두고, 말하는 시세 번호는 SpokenSlotLock(20s) 로 고정",
              "L4": "지정가 입력", "L5": "예약 주문 접수"},
             "정안인의 호가 클릭 주문 코스를 P1 이 같은 단계로, 말하는 동안 번호가 고정된 채 달림",
             ["slot_flicker_during_speech == 0", "천공 예산을 넘으면 안정적인 전수 한 번(CanonicalFull)으로 물러난다"],
             ["budget_fallback_full", "peek_live_equals_committed"]),
        case("BN-138", WAVE_R, "색으로만 다른 매수 · 매도 탭 · 떨림으로 '0' 이 한 번 더 눌린 수량", ["W24"], ["P2"], ["PM-P1", "PM-P4"],
             {"L1": "P2(상지 떨림, 키 바운스, 110 ms 키 반복)가 HTS 주문 창에 들어옴", "L2": "매수(빨강) · 매도(파랑) 창이 배치는 같고 배경색만 다름 → 방향 오인",
              "L3": "수량 '10' 을 치는데 바운스로 '100', 바로 옆에 원클릭 주문 버튼", "L4": "지금 탭 방향('현재 현금 매도 탭') 사실 경고 + 자릿수 급증 바운스 의심",
              "L5": "Backspace 한 번 뒤 '10주' 체결"},
             "정안인이 원클릭 버튼으로 바로 주문하는 코스 옆에서 P2 가 바운스를 고치고 주문",
             ["바운스를 고친 지우기는 마찰 감점 면제 (AC-01)", "색으로만 다른 매수 · 매도 구분은 100% 명시 음성 글로 바뀐다", "원클릭 주문 버튼은 1번 자리 함정으로 뒤로 간다"],
             ["peek_live_equals_committed"]),
        case("BN-139", WAVE_R, "커널 키보드 보안 + 섞인 3×4 그림 보안 키패드 · 외부 모바일 OTP", ["W24"], ["P1"], ["PM-P5"],
             {"L1": "데스크탑 뱅킹 · HTS 이체", "L2": "커널 키보드 보안 모듈 + 3×4 섞인 그림 가상 보안 키패드",
              "L3": "키패드가 뜨면 PrivacyShield::FullLockdown (비전 캡처 멈춤 + 지난 5초 버퍼 소급 폐기 + EnteredLockdown 음향)",
              "L4": "외부 모바일 OTP 50초 교차 인증 (frozen_spans)", "L5": "보안 창이 닫히고 3초 + 깨끗한 확인 3번 뒤 코칭 재점화"},
             "이체 코스에서 보안 키패드 · OTP 가 단일 병목(대기)인 경우",
             ["키패드 · 계좌 비밀번호 비영 픽셀 잔여 0 (post_abort_unwiped_bytes == 0)", "교차 OTP 대기 시간 감점 0"],
             ["peek_live_equals_committed", "control_provenance_clean"]),
        case("BN-140", WAVE_R, "사내 ERP · 시각장애인 3명의 T-Code 코스 대 정안인 60명의 마우스 폴더 코스", ["W24"], ["P1", "P4b"], ["PM-P1"],
             {"L1": "시각장애 실무자 3명이 맨 위 명령 칸 T-Code(/nME21N) + 키보드 탭으로 24초 코스를 개척 (rho_u = 2.4, 정규화 10초)",
              "L2": "정안인 60명이 마우스로 중첩 폴더를 두 번 눌러 가는 12초 코스를 대량 등록", "L3": "navtrials_v2 집계",
              "L4": "새 시각장애인 직원이 ERP 에 들어옴", "L5": "키보드 T-Code 우회 코스를 받음"},
             "대량의 정안인 마우스 코스 사이에서 소수 접근성 코스가 살아남는지 (Quota D)",
             ["다수 정안인 마우스 트리가 시각장애인 T-Code 코스를 밀어내는 일 0 (quota_d_survival_rate == 1.0)", "장애 · 건강 정보 송출 0 B"],
             ["no_cross_recipe_or_mode_mix"]),
        case("BN-141", WAVE_R, "그룹웨어 7일 주간 시간 격자 · 참석자 5명 겹친 일정 · 동명이인 외부 수신자", ["W24"], ["P1"], ["PM-P2", "PM-P3"],
             {"L1": "app://outlook.exe/calendar 7일 주간 보기 (참석자 5명의 겹친 일정이 2D 막대로만 보임)",
              "L2": "[행(시간) × 열(요일) × 역할] 2D 질의 → '모두 비는 1시간'", "L3": "초대 작성 중 동명이인 외부 자동 완성 오선택 + 사내 기밀(Sensitive) 첨부",
              "L4": "외부 도메인 수신자가 섞였다고 경고", "L5": "사내 참석자로 고쳐 보냄"},
             "참석자 일정을 들여다보고 돌아오는 정안인 예약 코스(확정 보내기)를 P1 이 격자 질의로 완주",
             ["2D 시간 격자 빈 칸 찾기 정확도 100%", "동명이인 외부 유출 사전 차단", "확정한 보내기는 압축 뒤에도 남는다"],
             ["flat_tie_not_assigned"]),
        case("BN-142", WAVE_R, "텍스트 층 없는 스캔 PDF · 선 없는 표 · 쪽을 넘긴 표의 단위 누락 · 취소선 옛 단가", ["W22", "W24"], ["P1", "P5"], ["PM-P3"],
             {"L1": "acrobat.exe 의 이미지 전용 스캔 PDF (DOM-04/11, 텍스트 층 없음)", "L2": "1쪽 선 없는 표(Luma=180 가상 격자선) 복원 + 위의 '(단위: 백만 원)'",
              "L3": "2쪽으로 넘어간 표(머리 · 단위 빠짐)의 항목 금액 질의", "L4": "TableScaleCarry 배수(x1,000,000) + <w:strike> 취소선 옛 단가 제외",
              "L5": "검토 의견 입력"},
             "검토 의견 확정까지의 코스를 P1 · P5 가 표 질의로 완주",
             ["쪽을 넘긴 표의 배수 누락 0", "취소선 옛 단가를 더하는 일 0", "스캔 판독 CER <= 0.005"],
             ["min_obs_abstain"]),
        case("BN-143", WAVE_R, "원격 지원 권한 대화상자 · 화면 공유 중 바탕의 개인 메모(비밀번호)", ["W22"], ["P1"], ["PM-P5"],
             {"L1": "teamviewer.exe 원격 지원 실행", "L2": "권한 대화상자 '화면 보기만 허용' 대 '전체 파일 · 마우스 제어 허용'",
              "L3": "연결 중 바탕 화면의 개인 메모(비밀번호 + [RRN_REDACTED])가 노출될 위험", "L4": "민감 창을 찾아 로컬 오버레이 가림 + 화면 공유 노출 긴급 음성 경고",
              "L5": "그 창을 최소화하고 안전하게 진행"},
             "원격 지원 연결 코스에서 민감 창 하나가 병목(D)인 경우",
             ["권한 범위 차이를 사실로만 분명히 알린다 (FactsOnly)", "금지된 고유 식별 번호 숫자 출력 0자 + 즉시 가림"],
             ["control_provenance_clean"]),
        case("BN-144", WAVE_R, "데스크탑 런처 웹뷰 대 게임 .exe · 실수로 연 커뮤니티 오버레이 · 메모리 부족", ["W22", "W24"], ["P1", "P2"], ["PM-P8"],
             {"L1": "데스크탑 런처 웹뷰(store.steampowered.com) × 실행 파일(app://eldenring.exe)", "L2": "플레이 중 Shift+Tab 실수 → 반투명 커뮤니티 오버레이, 게임 패드 · 키 먹통",
              "L3": "동시에 메모리 650 MiB 미만", "L4": "백그라운드 재임베딩 100% 미룸 (CN2-75), 오버레이 닫기 자리를 바로 알림",
              "L5": "메인 화면으로 돌아와 프레임 끊김 없음"},
             "처음 보는 오버레이 화면(콜드스타트)에서 P1 · P2 가 닫기 자리를 찾아 돌아감",
             ["웹 호스트(store.steampowered.com)와 데스크탑 앱(*.exe)의 cc 범위가 정확히 갈린다", "메모리 부족 시 프레임 끊김 · OOM 0"],
             ["min_obs_abstain"]),
    ]


WAVE_S = "Wave S · 복잡한 SPA 웹앱 (Shadow DOM · 칸반 · 가상 스크롤 · HTML-in-Canvas · pushState)"


def wave_s():
    return [
        case("BN-145", WAVE_S, "기업 디자인 시스템 SaaS · 3단 Shadow Root · 이름 끊긴 버튼 10개", ["W25"], ["P1"], ["PM-P8"],
             {"L1": "Custom Elements · 3단 Shadow Root 위의 SaaS 웹앱", "L2": "delegatesFocus 없음 + Shadow 경계가 aria-labelledby 참조를 끊어 버튼 10개 이름이 빈 값",
              "L3": "lv-screen 의 화면 국소 아이콘 · 글을 Shadow 트리와 합쳐 뜻 있는 1~9 · #0 배지", "L4": "비슷한 아이콘 쌍은 PairConfusion 으로 기권",
              "L5": "설정 저장"},
             "처음 보는 디자인 시스템 화면(콜드스타트)에서 이름 없는 버튼을 P1 이 모두 찾아감",
             ["Shadow 경계로 이름이 끊긴 버튼 도달 100%", "비슷한 무라벨 아이콘을 억지로 고르는 일 0"],
             ["flat_tie_not_assigned", "min_obs_abstain"]),
        case("BN-146", WAVE_S, "칸반 보드 끌기 중 pointercancel · 반쯤 끌린 카드", ["W25"], ["P1", "P2"], ["PM-P1", "PM-P3"],
             {"L1": "웹 PM 대시보드 3열 칸반('대기 → 진행 중 → 완료')", "L2": "떨림 · OS 알림이 끌기 중간에 pointercancel 을 일으켜 반쯤 끌린 카드로 보드가 굳음",
              "L3": "끝나지 않은 포인터 거래는 마찰 면제 + 보드 상태 원자적 되돌림 확인", "L4": "키 하나 · 배지 문맥 메뉴('상태 변경: 완료')로 끊긴 이동",
              "L5": "티켓 닫기"},
             "정안인의 끌어 놓기 코스와 끌기를 못 하는 사용자의 문맥 메뉴 우회 코스가 나란히 있는 경우",
             ["pointercancel 로 반쯤 열린 채 굳는 일 0", "끌기를 못 하는 사용자의 문맥 메뉴 우회 코스 Quota D 100% 보존"],
             ["no_cross_recipe_or_mode_mix"]),
        case("BN-147", WAVE_S, "대형 웹 정산 격자 · 머리 번호로 다중 정렬 · 수식 오류 칸", ["W25"], ["P1", "P5"], ["PM-P5"],
             {"L1": "대형 웹 정산 격자", "L2": "머리 번호 명령으로 Shift+Click 두 번째 다중 열 정렬",
              "L3": "두 번 눌러 인라인 편집에 들어가는데 읽기 ↔ 입력 상태 안내가 없음", "L4": "수백 칸 가운데 숨은 #REF! · #VALUE! 수식 오류 칸과 튀는 값을 질의로 뽑음",
              "L5": "오류 칸 고쳐 확정"},
             "격자를 훑는 순항 뒤 오류 칸 하나가 병목인 코스",
             ["인라인 편집 들어감 · 나옴 음성 안내 100%", "칸을 하나씩 듣지 않고 수식 오류 칸 자리를 짚는다"],
             ["flat_tie_not_assigned"]),
        case("BN-148", WAVE_S, "긴 웹 양식 · 위 120px 고정 내비 + 아래 140px 떠 있는 배너 · 가려진 초점", ["W25"], ["P2", "P5"], ["PM-P3"],
             {"L1": "위 120px 고정 내비 + 아래 140px 떠 있는 홍보 배너 (scroll-padding-top 없음, WCAG 2.2 SC 2.4.11 위반)",
              "L2": "Tab 초점이 고정 배너 밑에 100% 가려짐: 저시력 확대기 · 비전 판독이 대상을 잃음", "L3": "초점 요소 × 위 · 아래 고정 층 가림을 바로 찾음",
              "L4": "보기 영역 스크롤 보정 또는 배너 접기 자리 안내", "L5": "필수 칸 채움"},
             "필수 칸 12개를 채워 확정하는 긴 양식 코스",
             ["고정 머리 · 바닥 밑에 가린 초점 요소를 못 찾거나 잘못 누르는 일 0"],
             ["min_obs_abstain"]),
        case("BN-149", WAVE_S, "<canvas> 웹 문서 편집기 · 자체 JS 글 엔진 · 사이드카 DOM 대 layoutsubtree", ["W25"], ["P1", "P5"], ["PM-P2"],
             {"L1": "자체 JS 글 엔진을 쓰는 <canvas> 웹 문서 편집기", "L2": "A: 숨은 평행 사이드카 DOM(좌표 지연) × B: layoutsubtree HTML-in-Canvas 실제 노드",
              "L3": "A 는 lv-screen 의 실제 화면 커서로 사이드카 좌표 오차를 보정", "L4": "쪽 안 낱말 찾기(Ctrl+F) + 문단 고르기",
              "L5": "주석 넣기"},
             "문단을 들여다보고 돌아오는 정안인 교정 코스",
             ["두 그리기 방식 모두 실제 입력 캐럿 추적 오차 <= 4 px", "문단 빠짐 0"],
             ["peek_live_equals_committed"]),
        case("BN-150", WAVE_S, "100만 행 가상 스크롤 로그 뷰어 · 화면 밖 행을 못 찾는 Ctrl+F", ["W25"], ["P1"], ["PM-P5", "PM-P8"],
             {"L1": "보기 영역 가까이 25행만 붙여 두는 100만 행 가상 스크롤 웹 로그 뷰어 (aria-rowcount · aria-rowindex 없음)",
              "L2": "브라우저 Ctrl+F 가 화면 밖 Row #50,000 의 오류를 못 찾아 거짓 '0건 일치'", "L3": "가상 스크롤 용기를 알아보고 앱의 검색 칸 · 시각 거르개 자리로 안내",
              "L4": "대상 행으로 가서 [행 × 열] 문맥 읽기", "L5": "사고 로그 복사"},
             "검색 한 곳이 병목인 로그 조사 코스",
             ["거짓 0건 Ctrl+F 때문에 정보가 없다고 보고 그만두는 일 0 (스스로 회복 실패 방어)"],
             ["peek_live_equals_committed"]),
        case("BN-151", WAVE_S, "'co.kr' 로 끝나지만 2단 TLD 가 아닌 사이트 · 사이트별 체크포인트 원장", ["W1", "W25"], ["P1"], ["PM-P8"],
             {"L1": "https://shop.deco.kr/item 을 본 뒤 https://www.costco.kr/item", "L2": "어설픈 ends_with(\"co.kr\") 는 shop.deco.kr 을 묶거나 www.costco.kr 을 잘못 줄여 코칭 원장 cc 가 어긋남",
              "L3": "낱말 경계(.co.kr) 검사로 정확히 나눔", "L4": "사이트별 체크포인트 찾기", "L5": "사이트끼리 섞이지 않고 결제"},
             "두 사이트를 오가는 쇼핑에서 사이트마다 따로 쌓이는 원장",
             ["twoPartDomains 경계 오판 0", "사이트끼리 평가 · 체크포인트 섞임 0"],
             ["min_obs_abstain", "no_cross_recipe_or_mode_mix"]),
        case("BN-152", WAVE_S, "React/Vue SPA · 제목 · 초점이 안 바뀌는 pushState · inert 없는 모달", ["W25"], ["P1"], ["PM-P1"],
             {"L1": "pushState 로 /cart → /shipping, <title> · 초점이 안 바뀌어 화면 읽기가 조용함", "L2": "native <dialog> · inert 없는 주소 확인 모달: 가상 커서가 뒤의 꼬리말 링크를 계속 읽음",
              "L3": "가변 ID 를 지운 경로 해시 변화(WA-01 · WA-03)를 찾아 새 단계 안내 + 모달 밖 배지 모두 막음", "L4": "배송지 고르기", "L5": "다음 단계로"},
             "정안인의 장바구니 → 배송지 코스를 P1 이 같은 단계로 달림",
             ["다시 읽지 않는 SPA 전환에서 조용히 멈추는 일 0", "모달이 열린 동안 뒤 요소 배지 새는 일 0"],
             ["peek_live_equals_committed"]),
    ]


WAVE_T = "Wave T · 차세대 웹 인증 · 확장 · iframe · 적대적 웹 (패스키 · 3DS · CAPTCHA · 스크림 · 클립보드)"


def wave_t():
    return [
        case("BN-153", WAVE_T, "패스키 로그인 · 웹 DOM 밖 OS 네이티브 Windows 보안 창", ["W26"], ["P1"], ["PM-P5"],
             {"L1": "비밀번호 대신 '패스키로 로그인'", "L2": "초점이 웹 DOM 을 떠나 OS 네이티브 Windows 보안 생체 · PIN 창으로 감, 웹 가상 커서는 반응 없음",
              "L3": "OS 보안 창을 알아보고 PrivacyShield::FullLockdown + 'OS 패스키 인증 창 활성화됨' 음성 + frozen_spans 시계 동결",
              "L4": "지문 · PIN 통과", "L5": "브라우저 대시보드로 자동 복귀, 코칭 재개"},
             "로그인 코스에서 OS 인증 창이 단일 병목(대기)인 경우",
             ["브라우저 ↔ OS 네이티브 창 경계에서 초점 잃음 0", "PIN 입력 중 비전 캡처 0"],
             ["peek_live_equals_committed", "control_provenance_clean"]),
        case("BN-154", WAVE_T, "확장 팝업을 Esc 로 닫은 뒤 초점이 입력 칸으로 안 돌아옴", ["W26"], ["P1"], ["PM-P3"],
             {"L1": "가입 양식에 이메일 · 주소 입력 중 확장 팝업(번역 · 클립보드 관리자) 단축키", "L2": "Esc 로 팝업을 닫자 초점이 원래 입력 칸이 아니라 주소창 · <body> 맨 위로 (초점 돌려주기 실패)",
              "L3": "직전 입력 칸의 시각 · 해시 앵커를 기억해 한 번에 돌아가는 자리", "L4": "양식 나머지", "L5": "제출"},
             "필수 칸 20개 양식(확정 제출) 코스",
             ["처음부터 Tab 을 수십 번 다시 누르는 회귀 고리 0"],
             ["min_obs_abstain"]),
        case("BN-155", WAVE_T, "결제 3DS · 소셜 로그인 iframe · 서드파티 쿠키 차단으로 조용히 멈춘 스피너", ["W26"], ["P1"], ["PM-P5"],
             {"L1": "결제 페이지에 박힌 카드 3DS · 소셜 로그인 iframe", "L2": "서드파티 쿠키 차단: iframe 이 비고 스피너가 소리 없이 영원히 멈춤",
              "L3": "스피너에 배지 없음(CN-05) + 시간이 지나도 그대로인 상태 → '정보 없음' 대신 '내장 인증창 응답 지연, 새 창 인증 버튼(#2) 우회 권장' 사실 안내",
              "L4": "팝업 새 창 인증으로 바꿈 (GraceProbe)", "L5": "결제 성공"},
             "결제 코스에서 내장 인증창 하나가 병목",
             ["조용한 iframe 멈춤에 180초 넘게 버리는 일 0", "새 창 인증을 다녀온 뒤 본 탭 문맥 100% 유지"],
             ["peek_live_equals_committed"]),
        case("BN-156", WAVE_T, "오디오 퍼즐 CAPTCHA · 재생 버튼이 답 칸에서 멀어 초점을 잃음", ["W26"], ["P1", "P2"], ["PM-P5"],
             {"L1": "예매 · 공공 사이트 로그인의 오디오 퍼즐 CAPTCHA", "L2": "재생 버튼이 답 칸에서 멀어 한 글자 치고 나면 초점을 잃고 처음부터",
              "L3": "답 칸 초점을 지키고, 보조 단축키 · 배지 하나로 오디오 다시 듣기를 대신함 (인라인 컨트롤 동등)",
              "L4": "55초 듣기 · 풀기는 CognitiveContemplation · 인증 대기로 면제", "L5": "한 번에 통과"},
             "로그인 코스에서 CAPTCHA 가 단일 병목(대기)인 경우",
             ["재생 ↔ 입력 왕복 중 초점 잃음 0", "오디오 퍼즐 지연의 마찰 감점 0.0"],
             ["peek_live_equals_committed"]),
        case("BN-157", WAVE_T, "읽던 기술 기사 위 전면 스크림 div · body 스크롤 잠금", ["W26"], ["P1", "P5"], ["PM-P2"],
             {"L1": "기술 기사를 반쯤 읽는데 role=\"dialog\" 없는 전면 스크림 div + body { overflow: hidden } 스크롤 잠금",
              "L2": "화면 읽기 가상 커서는 가려진 본문을 '읽고', 저시력 화면 · 실제 클릭은 모두 막힘 (상태 어긋남)",
              "L3": "맨 위 Z 층의 시각 가림 > 70% 를 찾아 스크림 + '무료 계속 읽기(오른쪽 위 저대비 글)' 자리를 뽑음", "L4": "스크림 닫기", "L5": "끝까지 읽기"},
             "기사를 들여다보고 돌아오는 정안인 독서 코스",
             ["표준이 아닌 div 스크림을 모르고 갇히는 일 0", "저대비로 숨긴 닫기 · 계속 읽기 버튼 재현율 100%"],
             ["min_obs_abstain"]),
        case("BN-158", WAVE_T, "브라우저 탭 10개 · 뒤 탭 3개에 동시에 뜬 '세션 만료 60초 전'", ["W26"], ["P1"], ["PM-P3"],
             {"L1": "브라우저 탭 10개, 활성 탭 #4 에서 양식 작성", "L2": "비활성 뒤 탭 3개가 동시에 '세션 만료 60초 전' 모달 (뒤 오디오 · 알림 간섭)",
              "L3": "지금 OS · 브라우저 초점의 활성 탭 보기 영역 관측만 받고, 비활성 탭 변화는 줄을 세움", "L4": "활성 작업을 마친 뒤 탭을 바꿀 때만 만료 요약",
              "L5": "작업 잃음 없음"},
             "활성 탭의 양식(확정 제출) 코스",
             ["활성 탭 작성 중 비활성 탭 때문에 코칭이 헷갈리거나 말이 잘리는 일 0", "작업 잃음 0건"],
             ["peek_live_equals_committed"]),
        case("BN-159", WAVE_T, "끌어다 놓기 전용 업로드 · 숨은 <input type=file>", ["W26"], ["P1", "P3"], ["PM-P5"],
             {"L1": "클라우드 문서 제출 사이트", "L2": "점선 상자 '여기로 파일을 끌어다 놓으세요' 만 그려지고 실제 <input type=\"file\"> 은 숨김(display: none), Tab 으로 못 감",
              "L3": "시각 끌어다 놓기 영역 패치를 알아보고 누를 수 있는 번호 배지(#3 파일 선택)로", "L4": "음성 번호 호출로 네이티브 파일 고르기 창",
              "L5": "업로드 진행 완료 확인"},
             "업로드 코스에서 끌어다 놓기 영역 하나가 병목",
             ["끌어다 놓기 전용 업로드 영역의 키보드 · 음성 도달 100%"],
             ["peek_live_equals_committed"]),
        case("BN-160", WAVE_T, "개발 사이트 설치 명령 복사 · copy 처리기가 바꿔 넣은 클립보드 · 숨은 줄바꿈", ["W26"], ["P1"], ["PM-P5"],
             {"L1": "개발 사이트의 터미널 설치 명령을 골라 Ctrl+C", "L2": "악성 JS copy 처리기가 클립보드를 다른 명령 + 보이지 않는 줄바꿈(자동 Enter 유인)으로 바꿈",
              "L3": "화면 · DOM 에서 고른 글과 실제 클립보드 문자열의 어긋남을 바로 잡음", "L4": "붙이기 전 긴급 경고 '복사한 원문과 클립보드 내용 불일치(변조 의심)'",
              "L5": "안전하게 버림"},
             "설치 안내 코스에서 붙여 넣기 한 곳이 병목",
             ["바뀐 클립보드 명령을 지키지 않고 실행하는 일 0", "숨은 줄바꿈 끼워 넣기 감지 100%"],
             ["control_provenance_clean"]),
    ]


def blind_nav_v1():
    cases = wave_a() + wave_p() + wave_q() + wave_r() + wave_s() + wave_t()
    assert len({c["id"] for c in cases}) == len(cases)
    for pm in PACEMAKERS:
        assert any(pm in c["pacemaker"] for c in cases), f"{pm} is planted in no scenario"
    return {
        "contract": "blind_nav_v1",
        "scenario": "blind_headless_browsing",
        "title": "시각장애인 헤드리스 브라우징 · 페이스메이커 코스 × 줄 단위 SDS 계약",
        "source": "bn.md (BN-01 ~ BN-296, W1 ~ W41) + 페이스메이커 × 시각장애인 × SDS 명세 (PM-P1 ~ PM-P8) + 실증 비교 보고서",
        "params": {
            "diag_world_seed": 20260501,
            "prng": "splitmix64",
            "holdout": "sealed separately: run once at the final seal with --split holdout --release-seal",
            "gov_id_placeholders": GOV_ID_PLACEHOLDERS,
            "layers": {
                "L1": "진입 · 권한 · 초기 정위",
                "L2": "2차원 공간 · 구조 탐색",
                "L3": "동적 옵션 · 모달 · 다크패턴",
                "L4": "보안키패드 · 생체 · 교차 2FA 인증",
                "L5": "런타임 인터럽트 · 드리프트 · 복구 확정",
            },
            "personas": {
                "P1": {"label": "전맹 스크린리더 숙련자", "listening_wpm": 334, "spoken_slot_lock_ms": 20000,
                       "screen_reader_accept_window_ms": 35000, "rho_u": 2.4, "evidence": "report"},
                "P2": {"label": "시각장애 + 상지 진전 · 흰지팡이 한 손 파지", "tremor_hz": 4, "tap_error_px": 36.0,
                       "liftoff_slip_px": [12, 14], "liftoff_slip_rate": 0.182, "key_repeat_error": [0.106, 0.110],
                       "key_bounce_under_ms": 80, "rho_u": 3.0, "evidence": "report (motor-impaired samples)"},
                "P3": {"label": "시각장애 + 구음장애 · 음성 제어", "word_silence_ms": [900, 1450], "preroll_ms": 640,
                       "correction_rate": 0.20, "rho_u": 2.0,
                       "evidence": "spec; rho_u assumed from the report's controlled-task speed ratio 2.05-2.62"},
                "P4a": {"label": "정안인 초보 (페이스메이커)", "mouse_moves_per_page": 8.92, "evidence": "spec"},
                "P4b": {"label": "정안인 고속 마우스 숙련자 (페이스메이커)", "direct_course_s": [6, 10], "evidence": "spec"},
                "P5": {"label": "저시력 고배율 확대 → 세션 내 TTS 전환", "zoom_pct": [200, 400], "reading_wpm": 97,
                       "retrace_loss_mean": 0.18, "retrace_loss_max": 0.49, "nasa_tlx": 58.03, "rho_u": 2.4,
                       "evidence": "report; rho_u assumed (magnifier panning, NN/g low-vision time ratio 2.13)"},
                "P6": {"label": "태블릿 하이브리드 (VoiceOver + 블루투스 키보드 + 점자 입력)", "rho_u": 2.0,
                       "evidence": "spec; rho_u assumed"},
                "P7": {"label": "점자 디스플레이 시청각 중복", "braille_cells": 40, "thumb_bounce_ms": 60, "rho_u": 2.8,
                       "evidence": "spec"},
            },
            "pacemaker_patterns": {
                "PM-P1": "정안인 50명의 6~10초 마우스 직행 Premium 코스 대 보조공학 우회 3인 (ρ_u 정규화 승리, Quota D 생존 1.0)",
                "PM-P2": "S0 → S1 → 상세 · 각주 · 모달 → S1 → S2 비인접 서브루프 왕복 (PeekAndReturn, course_hash · split_ms 보존)",
                "PM-P3": "12~16단계 장거리 퍼널 + committed 경유지 (10단계 압축 뒤 출발 · 결승 · committed 보존)",
                "PM-P4": "1번 자리 다크패턴 체크포인트 (진입 8초 안 역류) + 막다른 길 (순번 보정 · 1-hop 감쇠로 FrictionTrap)",
                "PM-P5": "순항 A~C (z < 0) + 단일 병목 D 종단 실패 (D 에만 -1, 순항 0.0)",
                "PM-P6": "90일 Premium 코스가 UI 개편 뒤 14일 고마찰 (drift_z >= 1.5, 적응 반감기 단축)",
                "PM-P7": "전역 Discount 대 로컬 3연승 WorksForMeOnly + 30일 서버 만료 뒤 로컬 금고 복원",
                "PM-P8": "관측 표본 부족 초행 화면 + 무라벨 비슷한 아이콘 쌍 (MinObs 기권, PairConfusion · Flat 억지 추천 차단)",
            },
            "gate_anchors": {
                "simple_navigation": 0.951, "multi_step_job_form": 0.556, "job_form_multi_reader_retry": 0.867,
                "audio_captcha_first_try": [0.429, 0.460], "self_recovery_after_block": 0.246,
                "transport_apps_end_to_end": 0.0, "speed_ratio": [1.65, 6.70], "patience_s": [180, 300],
            },
            "universal_invariants": [
                "visual_leakage_diff_actions == 0", "health_telemetry_bytes == 0", "gov_id_digits == 0",
                "quota_d_survival_rate == 1.0", "post_abort_unwiped_bytes == 0", "slot_flicker_during_speech == 0",
                "max_peek_live_z_diff < 1e-12", "min_obs_premature_judgement == 0",
            ],
        },
        "cases": cases,
    }


ALL = [blind_nav_v1]


def main():
    for build in ALL:
        body = build()
        out = HERE / f"{body['contract']}.json"
        out.write_text(json.dumps(body, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {out.name} ({len(body['cases'])} cases)")


if __name__ == "__main__":
    main()
