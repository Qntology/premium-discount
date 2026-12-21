# 코스 체크포인트 합성 증류 폐루프 반영 노트

`코스 체크포인트 합성 증류 고도화.md`와 `코스 체크포인트 합성 증류 검증.md`의 교차 검증 결과를 현재 `premium-discount` 소스에 반영한 내역이다.
기존 소스에 이미 있던 5슬롯 사전, MRL/Q8M1, VocabPlan, 팀 배턴-DAG, ESS/RFA/DP, CORD,
N2SF·QuarantineLedger 구현은 재사용하고, 문서가 지적한 실제 격차와 신규 검증 자산을 연결했다.

## 1. 코드 정합성 보완

### 1.1 OOV 더스트빈 퇴화 방어

`crates/premium-discount-nms/src/lexicon_overlay.rs`

- 상수 `NONE_CLASS` 열은 이중 센터링 마진에서 소거되므로, 양수 잔차 마진만으로 기존 도메인을 배정하지 않는다.
- `best_raw < tau_none`이면 즉시 OOV 후보로 보내는 **원시 바닥 가드**를 추가했다.
- 단일 스팬 잔차 붕괴와 전수 OOV 2스팬의 `+margin` 오배정을 막는다.
- 반대로 동일 기등록어의 두 스팬(0.93/0.87)이 작은 표본 잔차 때문에 OOV 큐로 새는 문제는
  고신뢰 원시 유사도(`>= 0.78`) fallback으로 분리했다.
- 회귀 시험:
  - `raw_dustbin_floor_blocks_positive_margin_all_oov_multi_span_assignment`
  - `high_raw_duplicate_known_spans_do_not_contaminate_oov_queue`

### 1.2 개인→조직 과적합 분리 (CL-OVF-01..08)

- 계약: `contracts/course_overfit_isolation_v1.json`
- 실행 하네스: `crates/premium-discount-vision-eval/src/overfit_isolation.rs`
- OrgXSD 연결: `OverfitIsolationEvidence -> OrgXdGateInput -> GateReportV1`
- CN4-01..12 슬롯과 DOM-01..18 도메인 팩을 8개 시나리오가 모두 덮는지 정적 감사한다.
- `merge_adapters_ess_guarded`가 노름 게이트를 통과한 임계치 미만 동조 클리크의 공유 SVD 투표를 박탈하고, 특이 성분별 ESS 부호 합의와 상호 직교 전문가 여공간으로 격리한다.
- `ExpertLifecycleRegistry`가 14일 감쇠·BOCPD 수축 반감기로 만료 과적합 슬롯을 퇴역시키고 직교 랭크 예산을 회수한다. Quota D(0x0003) 보호 슬롯은 영구 유지한다.
- 봉인 홀드아웃 시드 리터럴은 계약 JSON에 넣지 않고 `sealed_external_release_only`만 기록한다.

검증 범위:

| 시나리오 | 핵심 불변량 |
| --- | --- |
| CL-OVF-01 | 14일 계보 버킷 압축, solo ESS 정족수 차단, `norm_ratio > 0.15` 어댑터 rejected |
| CL-OVF-02 | 동조 쌍 ESS 감쇠, Cochran I² 계보 분기, 창 제목 경로·브랜치 소거 |
| CL-OVF-03 | 직교 전문가 기저, Koopman 반경 ≤ 0.98, 2,368B 배턴 전체 소거 |
| CL-OVF-04 | 앱↔웹/Field-3D 토픽 0 누출, CORD 사후 합리화 지름길 기각 |
| CL-OVF-05 | Quota D Slot 1 고정, PaceScale 기기 내 정규화, E3 비열등성 |
| CL-OVF-06 | Brewer-Nash·레드라인 풀링 차단, Classified→Open 0B, BOCPD 반감기 수축 |
| CL-OVF-07 | 임계치 미만 동조 3인조(ρ=0.95, 각 norm_ratio=0.13) 공유 쉘 투표 박탈, CBAM 50톤 조건 병존 |
| CL-OVF-08 | 다중 에폭 만료 과적합 슬롯 퇴역·랭크 회수, DOM-09/10/11 신규 분대 수용 |

> 검토 중 `merged_reconstruction_error`를 `deterministic_error < 1e-9`에 직접 넣으면
> 상호 직교 전문가 기저의 의도된 재구성 trade-off까지 결정론 실패로 오인함을 확인했다.
> 따라서 OrgXSD 결정론 게이트에는 **직교성 오차**를 넣고, 재구성 오차는 유한·상한 진단값으로만 사용한다.

### 1.3 실사용→세대 개선→복권 폐루프 (CL-SD-01..10)

- 계약: `contracts/course_closed_loop_v1.json`
- 실행기: `contracts/check_closed_loop_contracts.py`
- 10개 시나리오의 인과 순서와 각 단계의 소유 Rust 시험을 고정했다.
- `--run-cargo`는 CL-SD-01부터 CL-SD-10까지 순서대로 42개 소유 시험을 실행한다.
- `crates/premium-discount-vision-eval/src/closed_loop_e2e.rs`가 단일 가변 상태 원장에서 Gen 0 → Gen 1 → Gen 2 세대 승격, Gen 2b 카나리아 회귀, QuarantineLedger 자동 복권까지 연속 검증한다.

## 2. 실행 순서

```bash
# 1) OOV 더스트빈·5슬롯 회귀
cargo test -p premium-discount-nms lexicon_overlay --lib

# 2) ESS 정족수 직교 병합 및 다중 에폭 랭크 회수
cargo test -p premium-discount-distill org_merge --lib

# 3) 팀 16 + CL-OVF 8 계약, Python/Rust 패리티, OrgXSD 브리지
python contracts/check_team_distill_contracts_v3.py --run-cargo

# 4) CL-SD-01..10 폐루프 소유 시험 사슬 + 상태 전이형 E2E
python contracts/check_closed_loop_contracts.py --run-cargo
cargo test --manifest-path apps/Cargo.toml -p premium-discount-vision-eval stateful_closed_loop --lib
```

`premium-discount-vision-eval`과 `premium-discount-app`은 루트가 아니라 `apps` 워크스페이스 멤버다.
두 계약 실행기는 이 경로를 자동으로 선택한다.

## 3. 운영 불변량

- 체크포인트 해시 포맷과 `course_nav_team_v3` 고정 와이어 바이트(36/124/944/2,368/34,816B)는 바꾸지 않는다.
  사전 슬롯·속도 정규화·어댑터는 상위 오버레이 계층에서만 결합한다.
- 체크포인트 축약·사전 라우터·학생 헤드 코덱·계약이 바뀌면 이전 통과 기록을 무효화하고
  진단 시드와 외부 봉인 홀드아웃을 분리한 채 CL-SD-01..10을 처음부터 재실행한다.
- `high_impact` L1 반출은 보안관 수동 봉인 없이 허용하지 않으며,
  Classified→Open, 이해상충 풀링, 보조/비보조 혼입은 0건이어야 한다.
- 개인 과적합 계보는 `WorksForMeOnly`·ESS·I² 분기·직교 전문가 슬롯으로 격리하고,
  재주행 근거가 사라진 슬롯은 에폭 경계에서 퇴역시켜 랭크 예산을 회수한다.

## 4. 이번 검증 결과

- `premium-discount-nms` lexicon overlay: 6 passed
- `premium-discount-distill` ESS/직교 병합·랭크 회수: 5 passed
- `premium-discount-vision-eval` 전체 lib: 181 passed
- 팀 16 + CL-OVF 8 계약 및 OrgXSD 브리지: PASS
- CL-SD-01..10 폐루프 소유 시험 42개: PASS
- 상태 전이형 Gen 0 → Gen 1 → Gen 2 및 자동 복권 E2E: PASS
- workers wasm32-unknown-unknown check: PASS

## 5. N:N 가드 1차 실행 슬라이스 (CNN-36/43/44/48)

48개 전체 시나리오가 아니라, 실제 코드와 소유 시험이 있는 네 케이스만 계약으로 고정했다.

- 계약: `contracts/course_nn_guard_v1.json`
- 검증기: `contracts/check_course_nn_guard_v1.py`
- 스텝 범위 논리곱 술어: `crates/premium-discount-eval/src/course_nn.rs`
- 동조 클리크·fold-atomic 감사 v2: `crates/premium-discount-eval/src/synth_audit.rs`
- 영속 N:N 원장: `apps/core/src/course_nn_ledger.rs`

```bash
python contracts/check_course_nn_guard_v1.py --run-cargo
```

수소·전력은 0 kg 임계치(양의 질량이면 CBAM 보고서 필수), 철강은 50,000 kg부터 보고서 필수다.
`audit_team_corpus_v2`는 전역 ESS가 아니라 클리크 구성원별 ESS로 격리 대상을 판정하고,
`CourseNnLedger`는 실패한 카나리아 세대의 포인터를 움직이지 않으면서 밀려난 표준 코스를 복권한다.

## 6. 비전 N:N 합성 증류 브리지 (LV-VNN-15/16/18)

`louis-vision/contracts/vision_nn_distill_v1.json`의 18대 비전 N:N 폐루프 중
premium-discount가 소유한 3개 시나리오를
`crates/premium-discount-vision-eval/src/louis_vision_nn_bridge.rs`에 구현했다.
`apps/` 멤버이므로 `check_tier0` 경계를 넘지 않고, 기존 정준 타입
`StratifiedTeamDescriptor`(944 B), `MetaTeamBatonCarry`(2,368 B), `PaceScale`을
그대로 재사용한다.

| 시나리오 | 핵심 불변량 |
| --- | --- |
| LV-VNN-15 | Quota D(0x0003) Slot 1 고정, 정안인 60회 유입에도 생존율 1.0, P2 PaceScale 15,000 → 5,000 ms, 원시 건강 데이터 반출 0 B |
| LV-VNN-16 | Brewer-Nash 이해상충·Classified→Open·구면 DP k<5 반출 0 B, FullLockdown 2,368 B 배턴 전 바이트 0 소거, 5초 소급 프라이버시 |
| LV-VNN-18 | P1·P2·P5 쌍대 부트스트랩 CI97.5 ≤ 0.0 ms로 Gen 0 → Gen 1 → Gen 2 승격, Gen 2b 카나리아 자동 롤백, 구 표준 코스 복권, nn-panel B1/B2/B3 스냅숏 동기화 |

```bash
cargo test --manifest-path apps/Cargo.toml -p premium-discount-vision-eval lv_vnn_ --lib -- --test-threads=1
python ../louis-vision/contracts/check_vision_nn_distill_v1.py --pd-root . --run-tests
```

## 7. 비전 N:N 합성 증류 교차 검증 개선 (Part 1~4)

`개선안.md`의 G1~G8 진단에 따라 계약·수학 불변량·Tier 0 패리티·브리지 상태 전이를 보강했다.

- 계약: `sign_consensus_denominator = total_eligible_ess`, `deterministic_error_gate = 1e-9`, `cohort_spherical_dp_k_min = 5`, `org_export_min_active_cohort = 3`을 `vision_nn_distill_v1.json`에 고정하고 검증기가 누락을 거부한다.
- `louis-vision/tools/distill/ess_guarded_knots_ties.py`: 총 적격 ESS 분모 + noise floor, 영 특이값 널공간 제거, 적격 분대 사적 잔차 O-LoRA 보존, WorksForMeOnly·assisted-run 에코챔버 차단, 64자 코퍼스 지문.
- `louis-vision/crates/lv-screen/src/vision_course_nn.rs`: 2D 행 클러스터링, HiDPI 음수 좌표, 창 제목 살균, Axiom A1 물리 거부권, duration 보존 축약, Mazurkiewicz 배턴 DAG, 수소 0kg CBAM + 검열 고아 PFGW, 80ms 경련 면책, route_marks_v2, Procrustes Q8M1.
- Tier 0 `synth_audit.rs` · `org_merge.rs`: 시각 Fold-Atomic·오염 구기준선·에코챔버 감사, 결합 KnOTS 그램 고유기저·total_eligible_ess 합의·Quota D 우선 직교 슬롯.
- `louis_vision_nn_bridge.rs`: 세대별 정준 코스 맵 + `CanonicalCourse` 격리 장부, OrgXdGate 직결, nn-panel.js B1/B2/B3 실와이어(`NnPanelWireStatus`), 연속 카나리아에도 복권 유지.
- `scripts/sync_vision_nn_pins.py`: Tier 0→Tier 1→Tier 2-A 핀 단방향 동기화. `lv-vision-nn-link` feature 로 `lv_screen::vision_course_nn` 인프로세스 직결 시험 활성화.

```bash
cargo test -p premium-discount-eval --lib -- --test-threads=1
cargo test -p premium-discount-distill --lib -- --test-threads=1
cargo test -p lv-screen --lib -- --test-threads=1
cargo test --manifest-path apps/Cargo.toml -p premium-discount-vision-eval --features lv-vision-nn-link --lib -- --test-threads=1
python ../louis-vision/contracts/check_vision_nn_distill_v1.py --pd-root . --run-tests
python .github/scripts/verify-pins.py --tier 2a
```
