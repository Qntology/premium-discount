# 계약 (contracts)

이 폴더는 premium-discount 가 소유하는 계약입니다. 다른 구현(서버 cron, 앱, raon-zena)은 여기에 맞춥니다.

| 파일 | 내용 |
| --- | --- |
| `gen_verdict_v1.py` | PD-Verdict v1 참조 구현. 실행하면 `verdict_v1.json` 을 다시 씁니다 |
| `verdict_v1.json` | 매개변수(`params`)와 사례 19개(입력 + 기대 결과). 구현들이 통과해야 하는 기준 |
| `gen_verdict_v2.py` | PD-Verdict v2 참조 구현. v1 의 함수를 그대로 쓰고 매개변수만 넓힙니다. 실행하면 `verdict_v2.json` 을 다시 씁니다 |
| `verdict_v2.json` | v2 매개변수와 사례 25개(v1 사례 19개 + 접근성 내비게이션 사례 6개) |
| `gen_verdict_v4.py` | PD-Verdict v4 참조 구현: v1 + 사람마다의 기준선. 실행하면 `verdict_v4.json` 을 다시 씁니다 |
| `verdict_v4.json` | v4 매개변수, v1 사례 19개(그대로), 버릇 8개, 표를 준 사람을 아는 사례 5개 |
| `gen_wallet_v1.mjs` | 인증의 지갑 갈래(사용자가 시드 구문을 보관하는 익명 계정) 참조 구현. ethers 로 `wallet_v1.json` 을 다시 씁니다 |
| `wallet_v1.json` | 시드 구문 → 주소 · 개인 키 2건, EIP-191 서명 3건, 요청 서명 2건, 거절할 시드 구문 3건. 서버(`workers/www/src/auth.ts`)와 `crates/premium-discount-identity` 가 같은 값을 냅니다 |
| `gen_analytic_blob_v1.mjs` | 웹 분석 사건 BLOB 코덱의 사례를 pako 로 만듭니다(`analytic_blob_v1.json` 을 다시 씀) |
| `analytic_blob_v1.json` | D1 `data` 칸의 여러 모양(바이트 배열 · Buffer · `{"0":…}` · base64 · JSON · 원시값) 19 사례. 서버 `workers/www/src/blob.ts` 와 `crates/premium-discount-analytic` 의 `blob` 이 같은 객체를 냅니다(logis-center BUG-RT-2/3/4 사례 포함) |
| `analytic_pug_v1.json` | 요소 → 속성 없는 PUG 13 사례. 수집 스크립트(`web/www/static/js/tracker.js` 의 `toPug`, 브라우저 DOM)와 `premium-discount-analytic` 의 `html_to_pug` 가 같은 결과를 냅니다 |
| `gen_scenario_contracts_v1.py` | 최종 개선안의 시나리오 1 ~ 6 계약 여섯 파일을 다시 씁니다 . 사례마다 입력(given) · 기대(expect) · 그것을 확인하는 시험(owners)을 적습니다 |
| `check_scenario_contracts.py` | 여섯 파일이 생성기와 같은지, 사례마다 owners 의 파일에 `<사례 id 소문자>_` 로 시작하는 시험이 있는지 봅니다(raon-zena 는 옆 폴더에 있을 때) |
| `course_nav_v1.json` | 시나리오 1 타임트라이얼 코스 내비게이션 & 고스트 코칭 CN-01 ~ 12: 서브루프 축약 · 기점 보존 압축, 무점멸 번호(StickyNumberer), 3트랙 고스트(LiveGuide), CourseBrief |
| `course_nav_v3.json` | 메타 체크포인트·코스 CN3-01 ~ 20: f64 소프트 브리지, 교차 도메인 L0 게이트, 에포크 코스 v2, 재귀 비붕괴·무재색인·카나리, 코호트 프라이버시 |
| `course_nav_team_v3.json` | 팀 합성 증류 16 계약: CN3-TEAM-01 ~ 08(문서 별칭 CN3-01 ~ 08) + CN3-81 ~ 88. 메타코스 CN3-01 ~ 20과 ID 교집합 없음 |
| `check_team_distill_contracts_v3.py` | 팀 16 계약 + CL-OVF 8 계약 소유 시험·Python 학습기·D1/런타임 배선 검사. `--run-cargo` 로 실제 시험 실행 |
| `course_overfit_isolation_v1.json` | 개인→조직 합성 증류 과적합 분리 8 계약(CL-OVF-01 ~ 08): DOM-01..18 전수, ESS 정족수 직교 병합, CORD·Quota D·N2SF/BOCPD, 다중 에폭 랭크 회수. CN4-01 ~ 12 전 슬롯 매핑 |
| `course_closed_loop_v1.json` | 실사용 체크포인트→OOV/사전→합성 감사→세대별 증류→반출 봉인→자동 복권의 CL-SD-01 ~ 10 폐루프 사슬과 소유 시험 |
| `check_closed_loop_contracts.py` | CL-SD-01 ~ 10 사슬 순서·ID 무충돌·소유 시험 존재 검사. `--run-cargo` 로 사슬 순서대로 실행 |
| `course_nn_guard_v1.json` | N:N 48개 계획의 첫 실행 슬라이스(CNN-36/43/44/48): 스텝 범위 술어, 동조 클리크 감사, 영속 원장, 카나리아 복권 |
| `check_course_nn_guard_v1.py` | 위 4개 케이스의 소유 시험 8개를 검사·실행. 나머지 CNN 범위는 계약에 `not_claimed` 로 명시 |
| `../louis-vision/contracts/vision_nn_distill_v1.json` (교차 저장소) | 18대 비전 N:N 합성 증류 폐루프 LV-VNN-01 ~ 18. 이 저장소는 LV-VNN-15/16/18을 소유(`crates/premium-discount-vision-eval/src/louis_vision_nn_bridge.rs`) |
| `../louis-vision/contracts/check_vision_nn_distill_v1.py` | 위 18대 사슬의 정적 감사 + 소유 Rust/Python 시험 실행. `--pd-root . --run-tests` 로 premium-discount 브리지 3건 포함 |
| `org_xsd_v1.json` | 조직·팀 CN4-01 ~ 12 정준 계약: 12 cases × Part A/B × 3 vectors = 72 vectors. 이전 문서의 CN4 번호는 `org_xsd_legacy_map.md` 참조 |
| `org_xsd_as_built.md` | 현재 실행 코드 기준의 헤드 구조·Sinkhorn·결정론·보안·하드웨어 정본 |
| `proactive_friction_v1.json` | 시나리오 2 실시간 마찰 · 비간섭 선제 코칭 PF-01 ~ 12: peek_live, 5중 InterruptGate · 보류 훅, 비차단 예열(45초 임대) · 서킷 브레이커, 피로도 |
| `contextual_rag_v1.json` | 시나리오 3 문맥 복원 투트랙 RAG CR-01 ~ 12: 지시어 복원, 스코프 부스트(L1 0.12 · L2 0.06), SyncLoop 양보, 교차 스코프 대체 · 격리, 무블로킹 역해석, 노출 장부 |
| `feedback_credit_v1.json` | 시나리오 4 화용 피드백 · 크레딧 · 무손실 동기화 FC-01 ~ 12: 피드백 추출, N×4 크레딧, Stance 4분화, 5초 멱등 키, 401/429 보류(E-11), 거부 알림(E-16), 큐 상한(E-17) |
| `web_analytic_v1.json` | 시나리오 5 웹 퍼널 분석 WA-01 ~ 12: PUG 정규화, DebiasedChoiceBook × FrictionTrap, CommitGuard, pd_analytic(11번째 도구), +37h 대칭 비교, 통합 묘비 |
| `privacy_shield_v1.json` | 시나리오 6 민감 화면 방어 PS-01 ~ 12: 4계층 감지, 5초 소급 제로화, 복귀 상태 기계 · ReceiptGuard · 동결 차감, 입력 PII 차단 · 종료 캡처 절단 |

```bash
python contracts/gen_scenario_contracts_v1.py   # 여섯 파일을 다시 쓴다
python contracts/check_scenario_contracts.py    # 사례마다 시험이 있는지 (없으면 종료 코드 1)
python contracts/gen_scenario_contracts_v3.py   # CN3 메타 체크포인트·코스 계약
python contracts/check_scenario_contracts_v3.py # CN3 생성기·소유 시험 대조
python contracts/check_team_distill_contracts_v3.py --run-cargo # 팀 16 + CL-OVF 8 계약 + Python/Rust 패리티
python contracts/check_closed_loop_contracts.py --run-cargo # CL-SD-01 ~ 10 폐루프 소유 시험 사슬
python contracts/check_course_nn_guard_v1.py --run-cargo # CNN-36/43/44/48 가드 슬라이스
python ../louis-vision/contracts/check_vision_nn_distill_v1.py --pd-root . --run-tests # LV-VNN-01..18 교차 저장소 사슬
python contracts/gen_org_xsd_v1.py              # CN4 조직·팀 정준 계약
python contracts/check_org_xsd_v1.py            # CN4 생성기·72 벡터·소유 시험 대조
powershell contracts/check_org_xsd_cross_runtime.ps1  # 네이티브·wasm 결정론 벡터 대조(선택)
python contracts/gen_verdict_v1.py   # premium-discount 폴더에서
python contracts/gen_verdict_v2.py
python contracts/gen_verdict_v4.py
node contracts/gen_wallet_v1.mjs     # workers/www/node_modules 의 ethers 를 씁니다
node contracts/gen_analytic_blob_v1.mjs   # workers/www/node_modules 의 pako 를 씁니다
```

## 지갑 갈래: 요청 서명 (`pd-wallet/1`)

- 지갑은 BIP-39 영어 12단어, 경로 `m/44'/60'/0'/0/0` 입니다(ethers `Wallet.createRandom` · `Wallet.fromPhrase` 의 기본값). 사용자가 시드 구문을 보관하고, 다른 기기에서는 시드 구문으로 같은 주소를 되살립니다.
- 요청마다 아래 글(줄바꿈 `\n`, 끝 줄바꿈 없음)에 EIP-191 서명을 하고, 헤더 `x-pd-address` · `x-pd-time` · `x-pd-signature` 로 보냅니다.

```text
premium.discount request v1
address: <소문자 주소>
time: <유닉스 ms>
method: <대문자 메서드>
path: <경로, 쿼리 없이>
body-sha256: <본문 바이트의 SHA-256, 소문자 hex>
```

- 서버는 시각이 5분 안이고, 서명에서 되살린 주소가 `x-pd-address` 와 같을 때만 받습니다. 같은 서명을 다시 보내는 것은 받는 쪽이 다룹니다(투표는 `request_id` 로 버리고, 타임트라이얼은 계정 없는 합계를 계정마다 코스 하나에 하루 한 번만 셉니다).
- 서명은 RFC 6979 결정적이라 같은 키 · 같은 글이면 같은 바이트입니다. 그래서 구현끼리 서명 자체를 비교해 시험합니다.

## PD-Verdict v1: 추천(premium) / 비추천(discount)

평가 한 건이 같은 범위(스코프)의 다른 평가들보다 높게 매겨지면 추천, 낮게 매겨지면 비추천입니다. 판정은 순수 함수 하나입니다. 관측, 스코프 기준선, 직전 등급을 넣으면 값 · 순위 · 등급 · grade · 이유 코드가 나옵니다.

1. **가중치와 감쇠**: 관측마다 `u = weight × credit × 2^(−age / H)` 를 구합니다. `age = now − at_ms` 이고 미래 시각은 0 으로 봅니다. `sign` 0(철회)은 세지 않습니다.
2. **근거량과 값**: `E = Σu`, `v = Σ(u × sign) / (E + k)` 입니다. v 는 −1 과 1 사이이고, 근거가 적으면 0 쪽으로 당겨집니다.
3. **기준선**: secondary(`cc` + `to`) → primary(`cc`) → global(트랙 전체) 순서로, 판정 가능한 노드 수 `n` 이 `min_obs` 이상인 첫 단계를 씁니다. 평균과 모집단 표준편차를 쓰고, 노드 자신도 포함합니다. 단계가 있으면 `r = tanh((v − mean) / (sd + eps))` 입니다.
4. **등급**은 아래 순서로 정합니다.
    - 대체된 기록은 `discount` 입니다.
    - `E < min_evidence` 이면 `unrated` 입니다.
    - `v ≥ floor` 이고 (`r ≥ enter` 또는 대결 승률 ≥ `duel_rate`)이면 `premium` 입니다.
    - `v ≤ −floor` 이고 (`r ≤ −enter` 또는 패배율 ≥ `duel_rate`)이면 `discount` 입니다.
    - 직전이 premium 이고 `v > 0`, `r ≥ exit`(r 이 없으면 승률 조건)이면 premium 을 유지합니다. discount 도 대칭으로 유지합니다.
    - 나머지는 `neutral` 입니다.
5. **grade**: premium 은 +2(`r ≥ strong`) 또는 +1, neutral 은 0, discount 는 −2(대체됨 또는 `r ≤ −strong`) 또는 −1, unrated 는 null 입니다.
6. **이유 코드**: 결정 이유 하나(`superseded` · `low_evidence` · `rank_high` · `duel_win` · `rank_low` · `duel_loss` · `held` · `floor` 중 하나, 또는 없음) 뒤에 `level:<단계>` 또는 `no_baseline` 이 붙습니다.
7. **since_ms**: 등급이 직전과 같으면 직전 값을, 바뀌면 now 를 씁니다.

대결(`duel`)은 만남이 `duel_min` 이상일 때만 봅니다. 서버는 v1 에서 대결과 대체를 쓰지 않습니다.

## PD-Verdict v2: 접근성 내비게이션의 행동 관측

v2(`pd-verdict/2`)는 규칙(위 1 ~ 7)이 v1 과 같고, 매개변수 두 가지만 더합니다. 그래서 v1 사례 19개는 v2 에서도 결과가 같습니다(`gen_verdict_v2.py` 가 확인합니다).

- **관측 종류 `implicit`(가중치 0.3)**: 접근성 내비게이션의 행동 로그가 에피소드마다 남기는 관측입니다. 번호 선택 · 화면 변화 · form change 로 에피소드의 성공과 마찰을 재고, 스코프 기준선에서 SDS 띠를 넘을 때만 +1(premium 쪽) 또는 −1(discount 쪽)을 남깁니다. 사용자가 입력하지 않아도 생기는 관측이라 표(1.0)보다 가볍습니다. 그래서 행동만으로는 에피소드 7개(E = 2.1)부터 판정됩니다.
- **트랙 `nav`**: 화면 · 영역 판정입니다. web 트랙과 같은 값(반감기 14일, `min_obs` secondary 8 · primary 4 · global 12)으로 시작합니다. 스코프는 영역이면 secondary = `cc` + 화면 키, primary = `cc` 이고, 화면이면 secondary 없이 primary = `cc` 입니다.

서버는 아직 v1 로 판정합니다. 타임트라이얼을 받는 곳(`/nav/trials`, `nav_trials` · `nav_courses` · `nav_counts` · `nav_vectors` 표)은 있고, `nav_counts`(코스 해시마다 결정이 난 런의 날짜별 개수)를 v2 `implicit` 관측으로 바꿔 판정하는 cron 은 다음 단계입니다.

## PD-Verdict v3: 순위 기준선에서 자기 제외

v3(`pd-verdict/3`)는 v2 의 매개변수 · 관측 형식 그대로 **순위 기준선만** 바꾼다: 판정 대상 자신의 값을 뺀 동료 풀로 `r = tanh((v − μ') / (σ' + ε))` 를 만든다 (교차 감사 취약점 E).

- 스코프에 자기 하나가 섞이면 `|v − μ|` 가 `(n−1)/n` 으로 줄어든다. 5표 스코프에서 20 %, 3표 스코프에서 33 % — 소표본 단계(secondary · primary)의 등급 진입 장벽이 실제로 왜곡된다.
- 자기를 빼고 남는 표가 `min_obs` 보다 적으면 그 단계는 쓰지 않는다. 옛 규칙보다 엄격하다 (완화 아님).
- 로컬 원장 `crates/premium-discount-sds` 의 `CovariateMoments::without` 이 이미 같은 규칙을 쓴다. v3 는 서버 스코프를 그 규칙에 맞춘다.
- `(n, mean, sd)` 로 합계 · 제곱합을 되감아 O(1) 로 차감한다 (`Baseline::without_value`, TS `withoutValue`). D1 은 감사와 로컬 대조를 위해 `verdict_scopes` · `nav_verdict_scopes` 에 `sum_v` · `sum_v2` 를 함께 둔다 (`workers/migrations/0017_scope_sufficient_stats.sql`).
- `nav_counts` 는 계속 `pd-verdict/2` 태그로 받는다 (기기가 보내는 관측 형식은 v2 와 같다). 판정 행 `nav_verdicts.recipe` 만 `pd-verdict/3` 으로 남긴다 (`workers/cron/src/nav_verdicts.rs` 의 `NAV_JUDGE_RECIPE`).

## PD-Verdict v4: 사람마다의 기준선

v4(`pd-verdict/4`)는 v1 의 규칙 1 · 2(근거량과 값)에 표를 준 **사람의 버릇**을 더합니다. 뭐든 좋다는 사람의 추천은 글보다 그 사람을 말하고, 뭐든 싫다는 사람의 추천은 다른 사람의 추천보다 많은 것을 말합니다.

- **버릇** `lean = Σ(표 − 같은 평가에 표를 준 다른 사람들의 평균) / (표의 수 + prior)`. 남들보다 얼마나 더 칭찬하는가입니다. `prior` 4 는 버릇이 드러나지 않은 표를 네 번 먼저 보았다고 치는 것이라, 몇 번 안 본 사람은 0 쪽에 남습니다. 혼자 준 표는 견줄 데가 없어 세지 않습니다.
- **무게** `u = weight × credit × 2^(−age / H) × (1 − share × min(|lean|, 1)²)`, **값** `v = Σ(u × (sign − lean)) / (Σu + k)`(−1..1 로 자름). `share` 0.5 는 늘 같은 표만 누르는 사람의 표가 잃는 몫입니다.
- 규칙 3 아래(기준선 · 등급 · grade · 이유)는 v1 그대로입니다. 표를 준 사람을 모르면(`lean` 0) v1 과 같은 결과입니다.
- 사람마다 최근 표 200개(임시값)를 봅니다. 확인된 로그인의 추천 · 비추천만, 자기 글에 준 표는 빼고 셉니다.
- **서버 cron(Rust)이 이 규칙으로 판정합니다.** 원본 TypeScript 는 v1 에 머뭅니다. 앱과 raon-zena 의 로컬 판정은 표를 준 사람이 한 명이라 쓰지 않습니다.
- 근거: benchmark 저장소의 표의 세계(`scripts/run_vote_world.py`). 버릇이 다른 40명이 석 달 동안 누른 표에서, 모든 사람과 장소를 아는 판정자가 뚜렷하다고 보는 평결과 같은 비율이 88 % 에서 91 % 로 올랐습니다. 매개변수를 고를 때 본 세계와 보지 않은 세계에서 같았습니다.

## 매개변수를 바꿀 때

값을 하나라도 바꾸면 `RECIPE` 를 올리고(`pd-verdict/2`) 새 파일로 냅니다. 판정 행은 recipe 를 남기므로, recipe 가 다른 판정끼리는 비교하지 않습니다. 구현들은 자기 상수가 `params` 와 같은지 시험합니다.

| 구현 | 위치 | 시험 |
| --- | --- | --- |
| 참조 (Python) | `contracts/gen_verdict_v1.py`, `gen_verdict_v2.py`, `gen_verdict_v3.py`, `gen_verdict_v4.py` | 이 파일이 기대값을 만듭니다 |
| 서버 cron (TypeScript) | `workers/cron/src/verdict.ts` | `workers/cron/test/verdict.test.ts`(v1), `workers/cron/test/verdict_v2.test.ts`(v2, 계약의 `params` 를 넘겨서), `workers/cron/test/verdict_v3.test.ts`(v3 + `withoutValue` 대조) |
| 서버 cron (Rust, 배포본) | `workers/cron/src/verdicts.rs` · `verdict.rs` | v4. `cargo test -p premium-discount-cron` (workers 폴더에서) |
| 앱 E2E 가짜 서버 | `apps/core/tests/e2e/mock_server.py` | 참조 구현을 그대로 import |
| Rust 라이브러리 | `crates/premium-discount-verdict` (`Params::v1()`, `Params::v2()`, `Params::v3()`) | `cargo test -p premium-discount-verdict` (premium-discount 폴더에서): 세 계약의 매개변수와 사례 전부, v2 가 v1 사례를 그대로 담는지, v3 의 자기 차감이 풀을 다시 읽은 값과 같은지 |
| raon-zena (Rust) | `crates/zena-verdict` | 사본(`contracts/verdict_v1.json`)의 해시, 옆 저장소 원본과의 대조, 사례 전부. `premium-discount-verdict` 로 옮길 예정 |

## 관측 종류별 기본 가중치

| 종류 | 만드는 곳 | 가중치 |
| --- | --- | --- |
| `vote` | 서버: 로그인 확인된 남의 글 표 | 1.0 (게스트 · 자기 글 표는 0) |
| `vote_outcome` | 서버: raon-zena 가 동의를 받고 보낸 결과 확인 표 | 0.5 |
| `manual` | raon-zena: ▲/▼ 수동 보정 | 2.0 |
| `feedback` | raon-zena: 대화 속 추천/비추천 | 1.0 × credit |
| `outcome` | raon-zena: 승리 · 패배 · 해결 | 1.0 × credit |
| `reaction` | raon-zena: 감사 · 환호 · 좌절 | 0.6 × credit |
| `engage` | raon-zena: 체류 · 재드롭 · 고정 | 0.2 |
| `model` | raon-zena: AI 판정(로컬 전용) | 0.3 |
| `implicit` (v2) | 접근성 내비게이션: 행동 로그의 에피소드(성공 · 마찰) | 0.3 |
