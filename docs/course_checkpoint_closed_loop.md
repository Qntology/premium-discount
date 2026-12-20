# 코스 체크포인트 합성 증류 폐루프 반영 노트

`코스 체크포인트 합성 증류 고도화.md`의 교차 검증 결과를 현재 `premium-discount` 소스에 반영한 내역이다.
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

### 1.2 개인→조직 과적합 분리 (CL-OVF-01..06)

- 계약: `contracts/course_overfit_isolation_v1.json`
- 실행 하네스: `crates/premium-discount-vision-eval/src/overfit_isolation.rs`
- OrgXSD 연결: `OverfitIsolationEvidence -> OrgXdGateInput -> GateReportV1`
- CN4-01..12 슬롯을 6개 시나리오가 모두 덮는지 정적 감사한다.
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

> 검토 중 `merged_reconstruction_error`를 `deterministic_error < 1e-9`에 직접 넣으면
> 상호 직교 전문가 기저의 의도된 재구성 trade-off까지 결정론 실패로 오인함을 확인했다.
> 따라서 OrgXSD 결정론 게이트에는 **직교성 오차**를 넣고, 재구성 오차는 유한·상한 진단값으로만 사용한다.

### 1.3 실사용→세대 개선→복권 폐루프 (CL-SD-01..10)

- 계약: `contracts/course_closed_loop_v1.json`
- 실행기: `contracts/check_closed_loop_contracts.py`
- 10개 시나리오의 인과 순서와 각 단계의 소유 Rust 시험을 고정했다.
- `--run-cargo`는 CL-SD-01부터 CL-SD-10까지 순서대로 39개 소유 시험을 실행한다.

## 2. 실행 순서

```bash
# 1) OOV 더스트빈·5슬롯 회귀
cargo test -p premium-discount-nms lexicon_overlay --lib

# 2) 팀 16 + CL-OVF 6 계약, Python/Rust 패리티, OrgXSD 브리지
python contracts/check_team_distill_contracts_v3.py --run-cargo

# 3) CL-SD-01..10 폐루프 소유 시험 사슬
python contracts/check_closed_loop_contracts.py --run-cargo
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
- 팀 16 + CL-OVF 6 계약 및 OrgXSD 브리지: PASS
- CL-SD-01..10 폐루프 소유 시험 39개: PASS