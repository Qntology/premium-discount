# SDS 개선 로그 — 시각장애인 헤드리스 브라우징 (blind_nav_v1)

진단 분할만 돌린다 (`--suite blind-nav --split diag`, 시드 20260501). 봉인 보류는 최종 봉인에서 한 번.
양식: ① 실패 시나리오 · 불일치 (코드 위치) ② 원인 · 수정 ③ 작은 탐침 ④ 전후 수치 · SDS ⑤ 건드리지 않은 것과 이유.

## 2026-11-29 · Wave A (BN-D01 ~ BN-D08) 1회차

첫 실행: 시험 13개 중 8개 실패 (사례 7종 + 묶음). 원인은 엔진 2건 · 하네스 4건이었다. 고친 뒤 8종 · 판정 49개가 모두 통과했다.
원장은 63줄(ZenaSdsV1)이고 8대 불변식 위반은 0이다.

### E1. 정답 유출 검사가 샌드박스 방언에만 걸려 있었다 (엔진)
- ① 점검표 8번(제어 경로 Provenance 무오염)을 ZenaSdsV1 원장에 대 보니, `provenance_in_control = "truth" | "reference"` 인 줄을
  `verify_sds_trace_stream` 이 `SandboxFacetedV2` 일 때만 위반으로 셌다 (`crates/premium-discount-eval/src/sds_audit.rs` 불변식 7,
  요약 `provenance_control_breaches` 도 같음). 기존 시험은 ZenaSdsV1 의 `"truth"` 를 허용 사례로 두고 있었다.
- ② 평가 정답이 런타임 제어로 흘러드는 것은 어느 방언에서나 누수다. 그래서 모든 방언에서 위반으로 세게 고쳤고, 요약 개수도 같이 바꿨다.
- ③ 탐침: ZenaSdsV1 · LogisSdsV3 · LvSdsAudit 줄에 `"reference"` 를 넣으면 각각 위반 1, 요약 1.
- ④ 전: 샌드박스 밖 원장의 정답 유출 0건 탐지(놓침). 후: 탐지. Wave A 원장 63줄 위반 0.
- ⑤ 다른 불변식 7개와 SandboxFacetedV2 의 기존 의미는 그대로다. 원장 줄을 만드는 쪽은 이 하네스가 처음이라 영향받는 생산자가 없다.

### E2. 배너 밀림 뒤 확정을 붙잡는 규칙이 없었다 (엔진)
- ① BN-D01 L3 는 0.18 CLS 배너가 결제 버튼을 밀면 확정을 보류하라고 한다(`snap_move > 0.12`). 그런데 nav 에 그런 규칙이 없었다
  (`crates/premium-discount-nav/src/order.rs`).
- ② 순수 함수 `SNAP_MOVE_HOLD = 0.12`, `snap_move(prev, cur)`(창 정규화 좌표의 중심 이동 거리), `hold_confirm_after_shift` 를 추가했다.
- ③ 탐침: 0.18 밀림이면 보류, 0.004 재흐름이면 확정.
- ④ 전: 판정할 API 가 없음. 후: BN-D01 `cls_confirm_held` 통과 (snap_move 0.18).
- ⑤ 번호 매김(`StickyNumberer`)은 그대로다. 언제 보류를 부를지는 호스트(raon-zena)가 정한다.

### H1. 고스트의 시작 · 결승이 런과 달라 고스트 판정이 `None` 이었다 (하네스)
- ① BN-D01 · D02 · D06 에서 `route_marks_v2` 가 None 을 돌려줬다. 하네스가 만든 페이스메이커 코스는 기본 몸짓 `Press` 를 그대로 들고
  있었다. nav 는 런을 만들 때 그것을 지운다(`trial.rs` 의 `significant()`). 그래서 StepRef 비교가 어긋났다.
- ② 페이스메이커 코스도 실제 런처럼 `Run::from_checkpoints_with` 축약을 거쳐 만든다. 기본 몸짓이 지워지고, 10단계로 솎되 시작 ·
  결승 · 확정 단계는 남는다. 모집단 평균은 같은 체크포인트에서 잰다.
- ③ 탐침: BN-D06 드래그 → 숫자 입력이 `EquivalentPass`.
- ④ 전: 판정 3개 실패. 후: D01 `[Premium, Premium, Premium]`, D02 Discount 0, D06 EquivalentPass.
- ⑤ `route_marks_v2` 는 정규형 스텝을 비교하므로 맞게 동작한다. 그대로 뒀다.

### H2. 14단계 공개 코스와 10단계 런의 해시가 달랐다 (하네스, H1 과 같은 뿌리)
- ① BN-D05 `cn01_subloop_same_course_hash` 실패. 서버의 공개 코스는 10단계 이하인데, 하네스는 14단계 코스를 그대로 만들었다.
- ② H1 의 축약으로 해결했다.
- ③ · ④ 후: 쿠폰 모달 왕복을 접은 런과 고스트의 해시가 같다. 구간 시간 총합이 보존되고, 확정 결제 단계가 압축 뒤에도 남는다.
- ⑤ 솎기 규칙(nav)은 그대로다.

### H3. 원장 줄이 결정한 스코프가 아니라 가장 좁은 스코프의 표본 수를 적었다 (하네스)
- ① 좁은 스코프가 하한에 못 미쳐 primary 에서 결정됐는데, 줄에는 secondary 의 n · 하한을 적었다. 그래서 불변식 1(MinObs 기권)이
  거짓 양성으로 31줄 걸렸다.
- ② 줄에는 결정한 스코프의 n · 하한을 적는다. 기권했을 때는 가장 좁은 스코프의 것을 적는다.
- ③ 단위 탐침: secondary 2 < 8 이면 primary 12 ≥ 4 에서 결정.
- ④ 전: 위반 [31, 0, …]. 후: 0.
- ⑤ 백오프 규칙(`premium_discount_sds::backoff`)은 그대로다.

### H4. 경합 행렬의 방향을 거꾸로 넣었다 (하네스)
- ① BN-D08 에서 `line_tie_shape` 가 None 을 돌려줬다. 이 함수는 행이 후보, 열이 요청이다. 하네스는 후보 8개를 한 행에 넣었다.
- ② 후보를 행으로 넣었다.
- ④ 후: 비슷한 무라벨 아이콘 쌍(0.81 · 0.80, 꼬리 σ 0.14)이 `PairConfusion` 으로 기권한다.
- ⑤ 판정 규칙은 그대로다.

## 2026-11-29 · Wave A 2회차 (nav 실제 마찰 경로)

`peek_live == committed` 를 하네스 자체 기준선 대신 nav 의 실제 경로로 바꿨다. 판정은 `FrictionBaselines::peek_live` 대 `decide`,
화면 판정은 같은 앱 → 전역 백오프, 하한은 `BehaviorParams.min_obs` 다. 원장의 마찰 줄 31개가 primary(n 12~15 ≥ 4)에서 결정됐고,
peek 와 commit 의 차이는 사례마다 0.0 이다. 표본 부족 기권(PM-P8)도 nav 의 콜드스타트(기준선 없음 → 판정 없음)로 바꿨다.

### E3. 정상적인 "보고 돌아오기"가 마찰로 감점됐다 (엔진)
- ① 점검표 4번(전맹 사용자의 정상 PeekAndReturn 무감점)을 BN-D01 에 탐침으로 넣었다. 상품 상세를 두 번 보고 돌아와 목록에서 그대로
  진행한 에피소드가 같은 앱 기준선 위에서 `Discount`(z = +2.47)로 찍혔다. nav 마찰은 신호 무게의 단순 합이라
  `Hovered` · `Backtracked` 를 탐색과 실패로 구분하지 않았다 (`crates/premium-discount-nav/src/behavior.rs` `Episode::friction`).
- ② 보고 돌아오기 면제를 넣었다. 되돌아가기마다 같은 곳을 연 마지막 보기(Hovered · Picked)가 8초(`PEEK_RETURN_MAX_MS`, analytic 의
  `is_benign_peek_and_return` 과 같은 값) 안이고, 그 사이 그곳에서 다시 고침 · 광클이 없고, 돌아온 뒤 일이 이어졌으면(Engaged ·
  Submitted) 그 두 사건을 마찰 합과 병목 판정에서 뺀다.
- ③ 탐침: 상세 두 번 → 마찰 0, 병목 없음. 그 곳에서 다시 고친 경우 · 돌아와 진행하지 않은 경우 · 9초 걸린 경우는 그대로 센다.
- ④ 전: z +2.47 `Discount`. 후: z −0.49, 표시 없음. nav 시험 126개 통과(기존 시험 깨짐 없음), 원장 63줄 위반 0.
- ⑤ 다른 신호 무게와 판정 띠는 그대로다. `Searched` · 광클 · 다시 고침은 계속 마찰이다. 돌아온 뒤 진행이 없는 왕복(헤맴)도 계속
  마찰로 센다 (기존 병목 시험 `bottleneck_focus_weighs_friction_then_recency` 가 그 경우다).

### 남은 한계 (다음 회차)
- 이 탐침은 하네스에서 만든 사건 열로 본다. 실제 화면에서 같은 사건 열이 나오는지는 raon-zena `pipeline.rs` 의 에피소드 수집에서
  확인해야 한다.
- 2FA · PIN · CAPTCHA 대기 구간은 하네스가 `frozen_spans` 로 넣는다. `PrivacyStateMachine` 이 직접 구간을 내게 하는 것은 다음 회차다.
- 호스트 몫 기대 11개(CourseBrief 축약, SpokenSlotLock 승계, 프리롤 파열음, 스피너 배지, 무음 오류 요약 등)는 raon-zena ·
  louis-vision 에서 확인해야 한다. 결과의 `host_checks` 에 적어 두었고, 통과로 세지 않는다.
- 페르소나 P3 · P5 · P6 의 ρ_u 는 근거 보고서에 없는 가정값이다 (계약의 `evidence` 에 표시).
