# premium-discount

> **Tier 0 순수 라이브러리 작업 공간** — 평가(eval) · NLP-NMS · SDS 통계 · 양자화(quant) · SIMD 커널 · 판정(verdict) 등
> 모델/도메인 리터럴이 없는 공용 Rust crate 를 모아 둔 저장소입니다. `louis-vision`(Tier 1) 과 `logis-center` 등이 **git rev 핀**으로 가져다 씁니다.
> 같은 저장소에 `premium.discount` 서비스의 앱(`apps/`) · Cloudflare Workers(`workers/`) · 계약(`contracts/`)도 함께 있습니다.

- 라이선스: Apache-2.0 ([LICENSE](LICENSE)), 저장소 `https://github.com/Qntology/premium-discount`
- Rust edition 2021, `resolver = "2"`, 현재 버전 `0.1.0` (`[workspace.package]`)
- 예전 README(평가 시스템 정리 개발 로그, 1~27절, 2026-11-19 편집)는 **[docs/DEVLOG_2026-11.md](docs/DEVLOG_2026-11.md)** 로 그대로 보관했습니다. 이 문서의 기술은 현재 소스(`Cargo.toml`, `crates/*`, `.github/scripts/verify-pins.py`, `git log`) 기준입니다(2026-12-29 확인).

---

## 1. 목적과 티어 위치

Qntology 3-repo(`louis-vision` · `premium-discount` · `logis-center`) 의 단방향 티어 구조에서 이 저장소는 **맨 아래(Tier 0)** 입니다. 위 티어가 아래 티어를 가져다 쓰고, 반대 방향 의존은 없습니다.

| 티어 | 저장소 / 위치 | 성격 |
| --- | --- | --- |
| **Tier 0** | `premium-discount` 루트 작업 공간 (`crates/premium-discount-*`) | 순수 eval / NMS / SDS / quant / kernels 라이브러리. `wasm32-unknown-unknown` 에서도 깨끗해야 하고 도메인 · 시나리오 리터럴 0 바이트 |
| **Tier 1** | `louis-vision` (`crates/lv-*`), `apps/vision/crates/sandbox-core/src/act` | Zero-Net / Zero-DB / Zero-Async 비전 · 행동 계층. Tier 0 을 git rev 로 핀 |
| **Tier 2-A** | 이 저장소의 `apps/` 작업 공간 (`apps/core`, `apps/team-coordinator`, `crates/premium-discount-vision-eval`) | Tier 1(`louis-vision`)을 핀해 Tier 0 과 결합하는 상위 작업 공간. 루트 작업 공간에서는 `exclude` |
| 소비자 | `logis-center`, `raon-zena` 등 | 필요한 Tier 0 crate 를 git rev 로 가져다 씀 |

`Cargo.toml` 의 `exclude = ["workers", "apps", "crates/premium-discount-vision-eval"]` 가 루트(Tier 0)와 Tier 2-A · wasm32 Workers 작업 공간을 가릅니다.

### 설계 원칙 (루트 `Cargo.toml` 주석 · `crates/README.md` 에서 확인)

- 라이브러리(`crates/`)는 **LanceDB · Tauri · 비동기 런타임(tokio) 에 의존하지 않습니다**. 저장은 앱이 맡습니다.
- 모델 런타임은 AI 엔진 crate(`premium-discount-nlp`, `onnxruntime*`, 선택 기능 `candle`)에만 있습니다. 판정 · 내비게이션 · 계약 · 통계 · 양자화 형식은 모델 없이 돌아갑니다.
- 네트워크는 `premium-discount-mcp` 의 블로킹 HTTP(`ureq`, `GET /graph*`) 하나뿐입니다. `premium-discount-manifest` 는 검증 규칙만 갖고 HTTP 는 부르는 쪽이 고릅니다.
- crate 이름은 약어(`pd-*`) 없이 `premium-discount-*` 입니다. `Cargo.lock` 은 하나이고 산출물은 루트 `target/` 입니다(`.cargo/config.toml` 의 `target-dir = "target"`).
- candle 은 전 생태계 공통 `Qntology/candle-rocm-vulkan` 포크의 **단일 커밋**(`b1aca5d13a68698f9861d80acae38c16b140eefd`)으로 `[patch.crates-io]` 고정입니다.

---

## 2. 아키텍처

```mermaid
flowchart TD
    subgraph T0["Tier 0 — 루트 작업 공간 (crates/, 이 저장소)"]
        eval["eval<br/>채점 · 게이트"]
        sds["sds<br/>상대 가치 통계 · CSLS · LAPJV"]
        nms["nms<br/>NLP-NMS · 렉시콘 · 구간 NMS"]
        quant["quant<br/>LVQ-4 · MRL funnel · GGUF/K-quant"]
        kern["cpu-kernels<br/>SIMD GEMM · LVQ-4 dot · MaxSim"]
        nlp["nlp (+onnxruntime)<br/>Stanza · granite"]
        relay["relay · analytic · verdict · nav · identity<br/>schema · filter · window · manifest · distill"]
        mcp["mcp-protocol · mcp<br/>MCP over stdio"]
        team["team<br/>팀 프로토콜"]
    end
    subgraph T2A["Tier 2-A — apps/ 작업 공간 (exclude)"]
        core["apps/core<br/>premium-discount-app"]
        veval["crates/premium-discount-vision-eval"]
        coord["apps/team-coordinator"]
    end
    subgraph LV["Tier 1 — louis-vision (lv-*)"]
        lv["lv-core · lv-screen · lv-doc · lv-spatial<br/>lv-domain · lv-planar · lv-router · lv-sds · lv-kernels · lv-agent"]
    end
    subgraph SVC["서비스 (같은 저장소, 별도 작업 공간)"]
        desktop["apps/desktop (Tauri) + web/desktop"]
        workers["workers/ (Cloudflare, wasm32)<br/>common · cron · www + D1 migrations"]
        contracts["contracts/ (JSON 계약 + 생성기)"]
    end
    LC["logis-center · raon-zena"]

    lv -- "git rev pin" --> T0
    LC -- "git rev pin" --> T0
    T2A --> T0
    T2A -- "git rev pin" --> lv
    desktop --> core
    workers -- "identity · verdict · nav · relay<br/>schema · nms · sds" --> T0
    contracts -. "기준값" .-> T0
    contracts -. "기준값" .-> workers
```

> `workers/` 는 wasm32 로 빌드되는 Tier 0 crate 7개(`identity` · `verdict` · `nav` · `relay` · `schema` · `nms` · `sds`)를 가져옵니다(`cron` 은 `verdict` · `sds` 만). 정확한 의존은 각 `Cargo.toml` 을 보세요.

---

## 3. 저장소 레이아웃

| 경로 | 내용 |
| --- | --- |
| `crates/` | `premium-discount-*` 라이브러리 + `onnxruntime` 벤더 사본. 루트 작업 공간 멤버 21개 ([crates/README.md](crates/README.md)) |
| `crates/premium-discount-vision-eval/` | 전 생태계 비전 채점 하니스. `apps/` 작업 공간 소속(루트에서 exclude) |
| `apps/core/` | 헤드리스 코어 `premium-discount-app` ([apps/core/README.md](apps/core/README.md)) |
| `apps/team-coordinator/` | 팀 조정자 상태를 파일로 저장 · 복원하는 라이브러리 `premium-discount-team-coordinator` (실행 파일과 네트워크 전송은 없음) |
| `apps/desktop/` | Tauri v2 셸 `premium-discount-desktop` (apps 작업 공간에서도 exclude, 자체 `Cargo.lock`) |
| `web/desktop/`, `web/www/` | 앱 웹뷰 화면(TypeScript, esbuild) · `www` Worker 가 싣는 정적 파일 |
| `workers/` | Cloudflare Workers(workers-rs, wasm32): `common` · `cron` · `www` + `migrations/` (D1 SQL 0001~0021). 자체 `Cargo.toml`/`Cargo.lock` |
| `contracts/` | 서버 · 앱 · 소비 저장소가 맞추는 JSON 계약과 Python/Node 생성기 · 검사기 ([contracts/README.md](contracts/README.md)) |
| `tools/distill/` | 오프라인 Python 자기 증류 트레이너 · shard I/O ([tools/distill/README.md](tools/distill/README.md)) |
| `scripts/` | Windows `.bat` 빌드/시험 래퍼(CUDA · ROCm · Vulkan), `workers-diff/`(원본 TS 워커 ↔ workers-rs 비교 시험대), `host_receipts.py`(저장소 사이 의무 영수증), `sync_vision_nn_pins.py`(핀 올리기), `question_means.py` · `rude_direction.py`(프로그램에 넣는 작은 표 만들기) |
| `.github/scripts/verify-pins.py` | 핀 · 순도 검증기 (아래 §7) |
| `.github/workflows/host-obligations.yml` | `raon-zena` · `louis-vision` 과 맞춘 의무를 영수증으로 확인하는 CI (아래 §7-3) |
| `HARNESS.md` | 벤치마크 하네스 안에서 이 저장소가 맡은 자리와 실패를 받아 고치는 규칙 ([HARNESS.md](HARNESS.md)) |
| `docs/` | [DEVLOG_2026-11.md](docs/DEVLOG_2026-11.md)(보관본), [workers-rs.md](docs/workers-rs.md), [course_checkpoint_closed_loop.md](docs/course_checkpoint_closed_loop.md)(코스 체크포인트 합성 증류 폐루프) |
| `contracts/course_nav_v3.json` | MCDH/MCTH·교차 도메인 CN3-01~20 계약 (`gen_scenario_contracts_v3.py`, `check_scenario_contracts_v3.py`) |
| `test-support/` | TypeScript 시험용 가짜 · resolver 보조 |

CI 는 `host-obligations.yml` 하나뿐입니다. 핀 · 계약 · 단위 시험은 아래 로컬 명령으로 돌립니다.

---

## 4. crate 표 (`crates/`, 루트 작업 공간 멤버)

역할은 각 crate 의 `Cargo.toml` `description` 과 `src/lib.rs` `//!` 문서에서 옮겼습니다.

### 4-1. 평가 · 통계 · 계산 코어 (모델 없음)

| crate | 역할 |
| --- | --- |
| `premium-discount-eval` | 모델 없는 범용 평가 코어. 시나리오 규칙, paired bootstrap E0–E3 게이트, 보정(calibration) · Platt prior 적합, gate A/B 회계, 가속기 parity 허용오차, 작업 공간 위생 검사. 모듈: `rule` `ranking` `calib` `gate_ab` `accel_tol` `hygiene` `physical_rule` `biomech_audit` `sds_audit` `synth_audit` `trajectory` `course_nn` `host_gate`. 기능 `hygiene`(= `sha2`). 실행 파일: **`judge`**(한 줄에 JSON 물음 하나를 받아 답 하나를 내는 판정 명령, 아래 §7-4), `verify_host_obligations`(저장소 사이 의무 영수증 검사) |
| `premium-discount-sds` | SDS(상대 가치 판정) 통계: 합치고 뺄 수 있는 `Moments` · `Welford`, 스코프 백오프 `Ledger`, 혼동 장부 · 전이 사전확률, 이중 센터링과 1:1 배정. **NLP-NMS v4 추가**: `csls`(CSLS · QB-Norm 허브니스 억제), `lapjv`(Jonker-Volgenant 최적 1:1 배정), `ring_moments`(링 버퍼 코사인 모멘트 · Hutch++ 적응 임계). **그 뒤 추가**: `place`(라벨과 필드를 표 전체로 한 번에 배정하고, 가르기 어려우면 표시), `language`(질문 벡터에서 언어의 몫을 덜어 어느 언어의 글이든 뜻으로 찾기), 팀 통계(`consensus` `pool` `team_ess` `team_drift`), `cross_domain`(교차 도메인 게이트), `det_math`(플랫폼마다 같은 수를 내는 수학 함수). 기능 `audit` |
| `premium-discount-cpu-kernels` | 이식 가능 SIMD(AVX-512 / AVX2+FMA / NEON / scalar) PackedW GEMM, 64-key 스트리밍 어텐션, RMSNorm · LayerNorm · GELU, dot/cosine, 이미지 patchify. 비트 동일(bit-identity) 계약. **v4 추가**: `dot_lvq4`(LVQ-4 오버플로 없는 정수 SIMD 내적), `integral_gram`(적분 Gram + 타일 MaxSim). `packed_quant` 는 압축된 Q8_0 · BF16 가중치를 CPU 명령어 집합마다 따로 컴파일해 바로 곱함 |
| `premium-discount-quant` | safetensors mmap · GGUF v3 리더/라이터 · imatrix · K-quant(Q4_K~Q8_0) 인코더 · 융합 dequant-dot 커널 · 어휘 잘라 내기(ColdGuard 정확 arg-max). **v4 추가**: `lvq4`(LVQ-4 인코더/디코더, 34 KiB 프로브 스케치), `mrl_funnel`(64d → 256d LVQ-4 → 256d Q8_0 2단 funnel, `PrefixCsBound` 가지치기, QB-Affine 보정 `QbProbeStats`). 어휘 계획과 잘라 낸 모델 만들기(`vocab_plan` · `artifact_trim`), MRL Q8 블록(`mrl_q8m1`), 1-pass 피라미드 규칙(`pyramid`). 기능 `mine` `candle` + `cuda`/`rocm`/`vulkan`/`metal` |
| `premium-discount-distill` | 자기 증류 코덱(`GDG2`/`GDR1`/`GDT1`/`KPM2`/`MCD1`/`MCT1`), BLAKE3 역할 캐시 키, MRL 256d F64 단위 정규화, masked partial DWConv3x3, norm watchdog, 경량 증류 head 추론(`causal_distill` · `jev_dag` · `mrl_bank` · `shards`). MCDH-X/MCTH-X 정확한 manifest 추론, 블록 직교 Procrustes 폴딩(`mcdh` · `mcth` · `procrustes` · `meta_shards`). 팀 증류 커널과 어댑터 합치기(`team_distill` · `org_merge`), Q8_0 캐시(`q8_cache`). 욕설 판정: `safety`(프로그램에 든 40KB 표와 벡터를 내적하는 `RudeDirection`, 따로 둔 가중치를 읽는 `SafetyHead`)와 `tidy`(띄우거나 닮은 글자로 숨긴 낱말 되돌리기). 기능 `candle` + 가속기 기능 |

### 4-2. 자연어 · 의미 (NLP-NMS 계열)

| crate | 역할 |
| --- | --- |
| `premium-discount-nms` | 도메인 중립 NLP-NMS: 조사 · 서술격 떼기, 역할 · 부정 분석(긴 부정 · 이중 부정 · 역접 절), 384차원 해시 / granite 임베더, 제네릭 `DomainBank<M, E>`, 구간(창 + 구문 압축 구간) · 시간 의미 · 공간-글 NMS. **v4**: `lexicon`(Daachorse 이중 배열 Aho-Corasick 통합 다국어 렉시콘, 한 번의 O(C+Z) 패스), `morph`(12+2 언어 형태 정규화 · 체코어 `ne-` 보호 · 아랍어 proclitic 등), `span`(WIS 구간 NMS), `abc_index` · `surface`. 새 도메인 낱말을 모아 겹쳐 끼우는 5칸 사전(`lexicon_overlay`), 검색 결과 합치기(`fusion`), 메타 체크포인트 다리(`meta_bridge`). 기능 `neural`, `stanza` |
| `premium-discount-nlp` | 다국어 텍스트 이해: Stanza(ONNX, 12개 언어) 형태소 · 구문 분석 + granite-embedding-97m-multilingual-r2 임베딩, 모델 위치 탐색(`models`). 기본 기능 `stanza`, `granite` + 가속기 기능 |
| `premium-discount-relay` | Relay Key(고유명사 · 식별자 · 기호 · 복합 명사 · 따옴표 이름) 추출과 다국어 키 묶기, 문장 맞추기, 바뀐 주장으로 신구 대체(Supersedes) · 중복 · 의미 연결 판정, 교차 스코프 큐레이션. 기능 `stanza`, `neural` |
| `premium-discount-analytic` | 웹 행동 분석 코어: 수집 사건 → 웹 체크포인트 · 선택 대조 · 마찰 에피소드, 속성 없는 PUG, 결정론적 시간 해석, 분석 질의 사전(`query`), 사건 BLOB 코덱, 부정 처리(`negation`), 리포트 문장(`report`), 지운 사건 다시 들이지 않기(`forget`) |
| `onnxruntime-sys`, `onnxruntime` | Microsoft ONNX Runtime 의 unsafe / safe 바인딩(벤더 사본). 기능 `runtime-load` 는 링크 대신 실행 시 로드 |

### 4-3. 판정 · 내비게이션 · 계약 · 프로토콜

| crate | 역할 |
| --- | --- |
| `premium-discount-verdict` | PD-Verdict: premium(추천) / discount(비추천) 판정 규칙(`pd-verdict/1` ~ `/4`). `/2` 는 접근성 행동 관측, `/3` 은 기준선에서 자기 빼기, `/4` 는 표를 준 사람마다의 버릇 덜기. 기준 `contracts/verdict_v*.json` |
| `premium-discount-nav` | 접근성 내비게이션 코어: 후보 영역 합치기 · 번호(1~9) 매기기 · 이름의 개인정보 거르기 · 마찰 SDS · 타임트라이얼(`navmap/1`, `navmark/1`, `trial/1`) · 갈림길 선택지(`ForkChoice`) · 코치마크 계산(`coachmark`) · 개인정보 잠금 상태 기계 · 메타 코스(`meta_course`) · 팀 코스(`team`) |
| `premium-discount-identity` | 익명 계정(ethers 호환 BIP-39 지갑) · `hashId` · EIP-191 서명 · 요청 서명 · 글 속 시드 구문 감지 · `zeroize`. 기준 `contracts/wallet_v1.json` |
| `premium-discount-schema` | `cc` 정규화(envelope), `to` · `bcc` 콘텐츠 주소(address), 앱 명령 인자 · 결과 · 오류 계약(contract), 메타 코스 · 조직 · 팀 전송 형식의 값 타입(`meta` · `org` · `team_wire`) |
| `premium-discount-filter` | 사전 기반 로컬 욕설 필터(한국어 어간 · 영어 낱말). 모델 · 네트워크 없음. 어느 언어에서든 욕설인 낱말(`Word::Sure`)과 다른 언어에서는 평범할 수 있는 낱말(`Word::Perhaps`)을 가른다. 벡터를 만드는 앱은 저장할 벡터를 `premium-discount-distill` 의 방향 하나와 내적해 나머지를 거른다 |
| `premium-discount-manifest` | 고정 파일(이름 · 크기 · SHA-256) 내려받기 검증 규칙(`.part`, 확인 뒤 이름 바꾸기, 안전한 상대 경로)과 세 앱이 함께 쓰는 모델 폴더 찾기 · 잠금(`models`, 환경 변수 `PD_MODELS_DIR`). HTTP 없음 |
| `premium-discount-window` | 오버레이 창 계산(3단계 크기 · 자리 · 누르기/끌기 · 확장 스타일 · 알파 · 제자리 복귀)과 Win32 창 식별. 기본 기능 `win32` |
| `premium-discount-mcp-protocol` | 최소 MCP(JSON-RPC 2.0, stdio 한 줄 한 메시지): `McpClient` · `serve()`. 스레드만, async 런타임 없음 |
| `premium-discount-mcp` | `premium.discount` 용 헤드리스 MCP 서버(`pd_*` 도구 11개 — 상세는 [crates/premium-discount-mcp/README.md](crates/premium-discount-mcp/README.md)) 와 동기화 클라이언트 |
| `premium-discount-team` | 팀 프로토콜(`coordinator` 상태 기계): 가린 값만 받는 안전 합산(`secagg` · `shamir`), 익명 에포크 토큰(`privacy_pass`), 이상값에 강한 합치기(`rfa`), 차등 프라이버시(`team_dp`), 사전 연합(`lexicon_federation`). 전송 · 저장 · 키 보관은 부르는 쪽이 맡음 |

### 4-4. 루트 작업 공간 밖 (`exclude`)

| crate | 역할 |
| --- | --- |
| `premium-discount-vision-eval` | `louis-vision`(`lv-core` · `lv-screen` · `lv-doc` · `lv-spatial` · `lv-domain` · `lv-planar` 등)을 핀해 `premium-discount-eval` 로 정밀도 · 보정 · gate A/B 절감 · WORM 릴리스 봉인 · 소스 트리 위생을 채점하는 하니스. `--suite answers --answers <JSONL>` 은 바깥에서 준 문서 답을 정답과 견주어 맞음 · 틀림 · 놓침 · 지어냄으로 가르고, 다르게 적은 같은 값(통화 · 날짜 · 큰 수)은 같은 값으로 본다. 다른 묶음: `blind-nav` `embodied-sds` `blind-desktop-web` `meta-nav`. `apps/Cargo.toml` 소속. 소스: `answers` `blind_desktop_web` `blind_world` `closed_loop_e2e` `coachmark_eval` `cross_hygiene` `doc_eval` `embodied_sds` `louis_vision_nn_bridge` `meta_nav_gate` `org_xsd_gate` `overfit_isolation` `release_seal` `screen_eval` `spatial_doc_eval` `spatial_eval` `synth_6axes_gate` `vision_sim_v2` |

---

## 5. 앱 · Workers · 계약

### apps/

- **`apps/core`** (`premium-discount-app`, lib `premium_discount_app`): 헤드리스 코어. 평가 입력 → 낱말 필터 → 임베딩(EmbeddingGemma 2) → 저장할 벡터로 욕설 판정 → 계약 검사 → 전송 파이프라인, 오프라인 대기열, 투표 · 판정 캐시, 내비게이션 타임트라이얼, 로컬 보관(LanceDB), 세션, 모델 내려받기, 표준 입출력 JSON 줄 프로토콜(`serve_lines`). 서버에 닿지 못하면 5~60초 동안 다시 부르지 않고 기기의 답을 먼저 주고, 검색 질문에서는 언어의 몫을 덜고, 보관함의 작은 파일이 쌓이면 합칩니다. `staging`(먼저 받아 적기) · `worker`(뒤에서 벡터 만들기) · `items_draft`(쇼핑 페이지 초안)도 앱이 씁니다. 반면 `meta_runtime` · `idle_distill` · `idle_lexicon_worker` · `distill_basket` · `course_nn_ledger` · `course_summary` · `org_cost_book` · `nav_live` 는 모듈과 시험만 있고 앱의 시작점이 아직 부르지 않습니다. 가속기 기능 `cuda` `rocm` `vulkan` `metal`. 구조 설명: [apps/core/README.md](apps/core/README.md)
- **`apps/desktop`** (`premium-discount-desktop`): Tauri v2 데스크톱 · 모바일 셸(lib `premium_discount_desktop_lib`, `staticlib`+`cdylib`+`rlib`). 화면은 `web/desktop`. 모델은 세 앱이 함께 쓰는 폴더에서 찾습니다(없으면 예전 앱 폴더). Windows 에서는 앞 창의 요소를 읽어 갈림길 선택지를 보여 주고(`cmd_nav_fork_choices`), 고른 곳을 비추고(spotlight), 사용자가 실행을 고르면 UIA 로 누릅니다(`cmd_nav_execute_choice`). 브라우저 확장(`extension/`)과 `--native-messaging` 표준 입출력 호스트는 코드만 있습니다. 확장 ID 와 레지스트리를 손으로 등록해야 하고, 설치본에는 연결되어 있지 않습니다. 설치본에 `premium-discount-app` · `premium-discount-mcp` 를 사이드카로 묶는 `sidecars.mjs` / `tauri.sidecar.conf.json` 이 있습니다.
- `apps/Cargo.toml` 은 Tier 2-A 작업 공간(멤버 `core`, `team-coordinator`, `../crates/premium-discount-vision-eval`)이며 `louis-vision` 을 rev 핀하고, 그쪽이 다시 끌어오는 Tier 0 crate 를 `[patch."https://github.com/Qntology/premium-discount"]` 로 로컬 `../crates/*` 에 겹쳐 **단일 인스턴스**를 강제합니다.

### workers/ (Cloudflare Workers, workers-rs, wasm32)

- `common`(`premium-discount-worker-common`: JS 값 모형 · D1 · Vectorize · fetch · gzip · aws4fetch · ethers), `cron`(`scheduled`: 평가 대기열 · 평가 판정(`pd-verdict/4`) · 내비게이션 판정(`pd-verdict/3`) · 타임트라이얼 정리), `www`(`fetch`: 세션 · 인증 · 요청 제한 · evaluations · navtrials · graph · analytic …; TypeScript 원본과 Rust 판이 공존하며, 두 Worker 모두 `wrangler.json` 이 Rust 판을 빌드해 배포).
- `workers/migrations/` D1 스키마 0001~0021을 두 Worker 가 공유합니다. 0020 은 팀 코스 표(표와 `www` 의 `team_distill` 모듈만 있고, 두 Worker 의 요청 처리기와 cron 은 아직 쓰지 않습니다), 0021 은 `pd-verdict/4` 가 쓰는 사람별 투표 색인입니다. 원본 TS 동작과의 차이 · 고친 버그는 [docs/workers-rs.md](docs/workers-rs.md), 비교 시험대는 `scripts/workers-diff/`.
- 별도 작업 공간이라 루트 `cargo` 명령에는 포함되지 않습니다(`workers/` 안에서 따로 빌드).
- `workers/www/README.md` 는 Cloudflare D1 템플릿 기본 문서이며 이 프로젝트 고유 설명이 아닙니다.

### contracts/

서버 · 앱 · 소비 저장소가 맞추는 기준값입니다: `verdict_v1~v4.json`(PD-Verdict), `wallet_v1.json`(요청 서명 `pd-wallet/1`), `analytic_blob_v1.json` · `analytic_pug_v1.json`, 시나리오 계약(`course_nav_v1~v3` · `proactive_friction` · `contextual_rag` · `feedback_credit` · `web_analytic` · `privacy_shield`), `accessible_nav_v1` · `blind_*` 계열, `course_overfit_isolation_v1`(CL-OVF-01~08) · `course_closed_loop_v1`(CL-SD-01~10) · `course_nav_team_v3`(팀 증류 16건) · `course_nn_guard_v1`(CNN 4건) · `org_xsd_v1`(조직 · 팀 CN4-01~12), 그리고 `host_obligations_v1`(다른 저장소가 지킬 의무 6건)입니다. `benchmark_mc_harness_v1`(MC-01~12)은 사양만 정했고 실행은 아직 청구하지 않습니다(`not_claimed`). 생성기(`gen_*.py` / `*.mjs`)와 검사기(`check_*.py`)가 같이 있습니다. 자세한 사용법: [contracts/README.md](contracts/README.md).

### tools/distill/

`premium-discount-distill` 과 맞물리는 오프라인 Python 트레이너(`distill_gemma_dense.py`, `distill_pd_eval_nav.py`, `distill_reflex_gmo.py`, `distill_stanza_nms.py`, `train_mcdh_mcth.py`, `distill_team_mcth.py`, `vha_flashmask.py`)와 재귀 합성 샤드 생성기(`meta_recursive_synth.py`). 트레이너는 기본 `--seed 20260501` 이며 홀드아웃 시드는 `--release-seal` 없이는 거부합니다([tools/distill/README.md](tools/distill/README.md)). `distill_team_mcth.py` 만은 기본 `--seed 20261220` 이고, 진단 시드(`20260501`)와 홀드아웃 시드를 모두 거부합니다(`--release-seal` 없음).

---

## 6. 최근 하이라이트 (병합된 PR, 2026-12-05 ~ 2026-12-28)

| 날짜 | PR | 내용 |
| --- | --- | --- |
| 12-28 | #70 · #71 | 평가기가 서류 번호 · 분기 · 월이 먼저인 날짜를 다르게 적어도 같은 값으로 봄. `louis-vision` 핀 올림 |
| 12-27 | #69 | 압축된 가중치 곱셈이 CPU 의 빠른 명령어를 씀(답은 비트까지 같음). 평가기가 바깥에서 준 문서 답을 채점(`--suite answers`) |
| 12-26 | #68 | 저장할 벡터 하나로 욕설을 판정(`RudeDirection`). 다른 언어에서 평범한 낱말 때문에 막던 글을 살림. 대기열과 MCP 로 온 글도 같은 기준 |
| 12-25 | #65 ~ #67 | 서버가 없을 때 기다리지 않음, 세 앱이 모델 폴더 하나를 함께 씀, 보관함의 작은 파일 합치기. `HARNESS.md` 추가 |
| 12-25 | #64 | 표를 준 사람의 버릇을 더는 `pd-verdict/4`(D1 0021), 질문에서 언어의 몫 덜기, 표 전체 배정(`sds::place`), 판정 명령 `judge` |
| 12-24 | #63 | 바로 저장하는 길에서 임베딩으로 욕설 판정(`SafetyHead`, 가중치는 저장소에 없음), 숨긴 글자 되돌리기(`tidy`) |
| 12-20 ~ 12-21 | #55 ~ #62 | 팀 증류 v3 보완과 D1 0020(#55), 도메인 사전 겹쳐 끼우기, 과적합 분리(CL-OVF)와 폐루프(CL-SD) 계약, N:N 코스 술어, `louis-vision` 과 잇는 비전 N:N 시험(LV-VNN) |
| 12-19 | #53 · #54 | 메타 체크포인트 · 코스 head(MCDH-X / MCTH-X), 조직 · 팀 계약과 `premium-discount-team`, 팀 증류 v3 |
| 12-14 ~ 12-15 | #50 ~ #52 | 저장소 사이 의무 게이트와 CI, 갈림길 내비게이션(선택 카드 · 실시간 UIA 연결 · 스포트라이트 · 실행) |
| 12-05 ~ 12-10 | #37 ~ #48 | NLP-NMS v4(LVQ-4 · MRL funnel · 통합 사전 · CSLS · LAPJV), Tier 2-A 에 `louis-vision` 연결, 모델 없이 녹화와 동의 기반 동기화, 코치마크 UI |

---

## 7. 핀(pin) 관계와 검증

### 7-1. 핀 현황 (소스에서 확인한 값)

| 대상 | 핀 값 | 위치 |
| --- | --- | --- |
| candle (`Qntology/candle-rocm-vulkan`) | `b1aca5d13a68698f9861d80acae38c16b140eefd` | 루트 `Cargo.toml` `[patch.crates-io]`, `verify-pins.py` `EXPECTED_CANDLE_REV` |
| louis-vision (Tier 1) | `19ee78eceb951088fcac798e4b5b083a1d3dcdc0` | `apps/Cargo.toml` `lv-*` 전부, `verify-pins.py` `EXPECTED_LV_REV` |
| 이 저장소(`premium-discount`)를 핀하는 쪽 | `louis-vision` 과 `logis-center` 모두 `e153760bcf681fdf55b4e59f555132c9e8334b3d` (`logis-center` 의 `louis-vision` 핀은 위와 같은 `19ee78ec…`) | 각 저장소의 `Cargo.toml` (2026-12-29 에 읽은 값) |

- `verify-pins.py` 의 `EXPECTED_PD_REV` 는 아직 `d8b84a52c46fdd3f83db2149125f157bc7d870f8` 이라 위의 실제 핀과 다릅니다. 이 값을 맞추기 전에는 옆 저장소까지 보는 `--tier 2a` · `--tier 2b` · `--all` 이 실패합니다. 소비 저장소 핀을 올릴 때는 `EXPECTED_PD_REV` 도 함께 갱신해야 합니다.
- 핀을 올릴 때는 `python scripts/sync_vision_nn_pins.py --pd-rev <40자리>` (`louis-vision` 과 `EXPECTED_PD_REV`) · `--lv-rev <40자리>` (`apps/Cargo.toml` 과 `EXPECTED_LV_REV`)를 씁니다.
- 이 저장소 안의 `Cargo.toml` 에는 `branch =` 부동 참조, 저장소 밖 경로 `path`, 옛 candle rev(`ebaf93d`, `3abdfab7`)가 있으면 안 됩니다(검증기가 거부).

### 7-2. 검증 명령

`verify-pins.py` 는 상위 폴더에서 `premium-discount` · `louis-vision` · `logis-center` 를 형제 디렉터리로 찾습니다(`noto-sandbox` 는 있을 때만 봅니다). 체크아웃 폴더 이름이 `premium-discount` 여야 합니다. 이름이 다르고 옆에 `premium-discount` 폴더가 있으면 지금 폴더가 아니라 그 폴더를 검사하고, 없으면 `apps/` 의 경로를 위반으로 잘못 봅니다.

```powershell
# premium-discount 폴더에서
python .github/scripts/verify-pins.py --tier 0    # Tier 0: 부동 branch 0, 저장소 밖 path 0, candle 단일 rev, Tier 0 에 lv-*/sensor/vision 의존 0
python .github/scripts/verify-pins.py --tier 2a   # + louis-vision rev · premium-discount rev 일치
python .github/scripts/verify-pins.py --all       # logis-center 까지 (noto-sandbox 는 있으면)
```

- 종료 코드 2 = 위반. `--tier` 선택지: `0` `1` `2a` `2b` `all`(기본 `0`).
- `check_tier0` 는 `crates/premium-discount-sensor`, `crates/premium-discount-vision` 디렉터리가 **없어야** 하고(옛 센서 · 비전은 `louis-vision/crates/lv-screen` 으로 이관), Tier 0 매니페스트에 `louis-vision` · `lv-*` 의존이 없어야 한다고 검사합니다(`apps/` 멤버인 vision-eval 은 제외).

### 7-3. 계약 검증

```powershell
python contracts/check_scenario_contracts.py      # 시나리오 계약 ↔ 생성기 일치, 사례마다 시험 존재 (없으면 종료 코드 1)
python contracts/check_scenario_contracts_v2.py   # course_nav_v2 · accessible_nav_v1 소유 시험
python contracts/check_scenario_contracts_v3.py   # CN3 메타 체크포인트·코스 20사례 + MCDH/MCTH manifest
python contracts/check_team_distill_contracts_v3.py --run-cargo # 팀 16 + CL-OVF 8 + OrgXSD 브리지
python contracts/check_closed_loop_contracts.py --run-cargo      # CL-SD-01~10 폐루프 소유 시험 사슬
python contracts/check_course_nn_guard_v1.py --run-cargo        # CNN 가드 4건
python contracts/check_org_xsd_v1.py                             # CN4 조직 · 팀 계약
python ../louis-vision/contracts/check_vision_nn_distill_v1.py --pd-root . --run-tests # LV-VNN-01..18 교차 저장소 비전 N:N 사슬
python contracts/gen_verdict_v1.py                # 계약 JSON 재생성 (기준 변경 시)
python contracts/gen_verdict_v2.py                # v3 · v4 도 같은 방식
python tools/distill/train_mcdh_mcth.py --out-dir <dir> --synthetic-smoke
cargo run -p premium-discount-distill --features candle --example verify_meta_heads -- --dir <dir>
cargo run -p premium-discount-distill --example verify_meta_shards -- --dir <dir>
cargo run -p premium-discount-distill --features candle --example verify_q8_cache -- --dir <dir>
python scripts/host_receipts.py                   # 저장소 사이 의무 6건: 시험을 돌려 영수증을 만들고 검사 (--verify-only 는 검사만)
```

그 밖의 `check_blind_*` · `check_embodied_sds_contracts.py` 사용법은 해당 스크립트 상단과 [contracts/README.md](contracts/README.md) 를 확인하세요. `host_receipts.py` 는 옆에 `raon-zena` · `louis-vision` 체크아웃이 있어야 하며, `.github/workflows/host-obligations.yml` 이 `crates/` · `workers/` 를 바꾸는 PR 에서 같은 일을 합니다.

### 7-4. 판정 명령 `judge`

이득이 우연인지 같은 물음에 늘 같은 답을 내는 모델 없는 명령입니다. 한 줄에 JSON 물음 하나를 받아 한 줄에 답 하나를 냅니다. 답할 수 없으면 짐작하지 않고 `error` 를 냅니다.

```powershell
'{"ask":"first_miss","expected":["read","split"],"observed":["read"]}' | cargo run -q -p premium-discount-eval --bin judge
```

| `ask` | 묻는 것 |
| --- | --- |
| `gain` | 같은 과제에서 `after` 가 `before` 보다 정말 나은가. `slice`(조각마다 나빠지지 않았는가), `group`(함께 움직이는 과제), `min_gain`, `also_tried`(함께 재 본 다른 변경)를 줄 수 있음 |
| `corpus` | 합성 자료가 무엇을 증명할 수 있는가(정답이 물음에 새지 않았는가) |
| `trace` | 상대 가치 원장이 규칙을 지켰는가 |
| `threshold` | 틀린 것을 정해진 몫(`fpr`)까지만 통과시키는 문턱 |
| `first_miss` | 기대한 단계 가운데 처음 놓친 곳 |

---

## 8. 빌드 · 시험 (Rule 1: OOM-safe 직렬 실행)

이 작업 공간의 빌드는 메모리 · 디스크가 크게 듭니다. **항상 직렬로** 돌립니다.

- 빌드 전 여유 디스크 **≥ 10 GB** 확인
- `CARGO_BUILD_JOBS=1` (또는 `-j 1`), 시험은 `-- --test-threads=1`
- `CARGO_PROFILE_DEV_DEBUG=0` (루트 `[profile.dev]` 에도 `debug = 0` 이 이미 있음)

```powershell
# 디스크 여유 확인 (GB)
[math]::Round((Get-PSDrive C).Free / 1GB, 1)

$env:CARGO_BUILD_JOBS = "1"
$env:CARGO_PROFILE_DEV_DEBUG = "0"

# 루트(Tier 0) 작업 공간 — crate 단위로
cargo test -p premium-discount-verdict -j 1 -- --test-threads=1
cargo test -p premium-discount-nms -j 1 -- --test-threads=1
cargo test -p premium-discount-sds -j 1 -- --test-threads=1
cargo test -p premium-discount-eval -j 1 -- --test-threads=1

# 가속기 기능이 필요한 crate 는 기능 플래그를 명시 (cuda / rocm / vulkan / metal)
```

- `cargo test -p <crate>` 형태는 `crates/README.md` · `contracts/README.md` 가 안내하는 방식입니다. 위 crate 목록은 예시이며, 필요한 crate 만 골라 하나씩 돌리세요.
- 작업 공간 전체 한 번에 빌드/시험은 피하세요(`onnxruntime-sys` 빌드 스크립트 · candle 가속기 기능이 무겁습니다. `scripts/check_cargo*.bat` 는 `--workspace --exclude onnxruntime-sys` 를 씁니다).
- `scripts/*.bat` (`build_` · `check_` · `dev_` · `test_` 각 `cargo` / `cargo_rocm` / `cargo_vulkan`)은 Windows 에서 MSVC · CUDA/ROCm/Vulkan 환경(`_env_*.bat`)을 잡고 `cargo` 를 호출하는 래퍼입니다. 이 스크립트들은 `-j 1` 을 자동으로 넣지 않으므로 환경 변수 `CARGO_BUILD_JOBS=1` 을 먼저 설정하세요. `test_cargo*.bat` 은 아직 루트에서 `premium-discount-app` 을 찾는데 이 crate 는 `apps/` 작업 공간에 있으므로, 앱 시험은 `apps/` 폴더에서 `cargo test -p premium-discount-app -j 1` 로 돌리세요.
- 프로필: `release` = `opt-level 3`, thin LTO, `codegen-units = 1`, `panic = "unwind"`(`accel_check` 의 `catch_unwind` 가 릴리스에서 동작하도록).
- 다른 작업 공간은 각자 폴더에서 따로 빌드합니다: `apps/`(Tier 2-A, `apps/.cargo/config.toml`), `apps/desktop/`, `workers/`(wasm32, `workers/.cargo/config.toml`).

### 웹 · 워커 쪽 (npm 사용 영역)

| 위치 | 명령 (각 `package.json` `scripts`) |
| --- | --- |
| `web/desktop/` | `npm run build` (esbuild), `npm run dev`, `npm test` (`node --experimental-strip-types --test *.test.ts`) |
| `workers/www/` | `npm run check` (`tsc && wrangler deploy --dry-run`), `npm run dev`, `npm run deploy` |
| `scripts/workers-diff/` | `npm run cron`, `npm run www`, `npm run www:render-vectors` (`:raw` 변형 있음) |

> 위 npm 사용은 이 저장소의 서비스 영역(`web/desktop`, `workers/`, `scripts/workers-diff`)에 이미 있는 구성입니다. Rule 6(Zero-npm 정적 UI)을 새 UI 에 적용할 때는 해당 UI 영역의 범위를 먼저 확인하세요.

---

## 9. 가드레일 요약 (8개 불변식)

| # | 규칙 | 핵심 |
| --- | --- | --- |
| 1 | OOM-safe 직렬 실행 | 디스크 ≥ 10 GB, `CARGO_BUILD_JOBS=1` / `-j 1`, `--test-threads=1`, `debug = 0` |
| 2 | 4-Tier 단방향 순도 | **Tier 0**(이 저장소 `premium-discount-{eval,nms,sds,…}`)은 `wasm32-unknown-unknown` clean 이고 도메인 · 시나리오 리터럴 0 바이트. Tier 1(`lv-*`, `sandbox-core/src/act`)은 Zero-Net/DB/Async(`tokio` `reqwest` `hyper` `sqlx` `lancedb` `tauri` 금지) 및 평가 · 홀드아웃 역참조 0 |
| 3 | 하위 호환 | `DocsDomainPack::ALL.len() == 7`, 고정 `required_fields()` 21개, `stage6_nn` 시그니처 유지 |
| 4 | Zero-Digit 정부 ID | RRN · MyNumber · Aadhaar 는 `"[RRN_REDACTED]"` · `"[MYNUMBER_REDACTED]"` · `"[AADHAAR_REDACTED]"` 만 출력 |
| 5 | 루프백 · RFC1918 | 합성 MCP 서버(`:8787` `:8788` `:0`)는 `127.0.0.1` / `::1` 만, 쇼/모바일 WebRTC 는 RFC1918 사설 LAN 만 허용(공인 IP 는 `Err`) |
| 6 | Zero-npm 정적 UI · Haring 불변식 | 순수 HTML/CSS/ES 모듈, 외부 CDN · inline script 0, `HaringDancerRig` 시각 불변식 |
| 7 | 홀드아웃 봉인 | Session 0~5 에는 `--split holdout` · 시드 `20261126` 금지, `--split diag`(`20260501`)만. 홀드아웃은 Session 6 `--release-seal` 에서 한 번만 |
| 8 | 치팅 금지 | `assert!` · 허용오차(`delta_max`) · E3 경계 · `ZeroToleranceViolations` 임계를 완화하지 않음, 기존 미커밋 변경은 `git diff` 백업 후 hunk 병합 |

> 저장소 안에는 `CLAUDE.md` / `AGENTS.md` 가 없습니다. 이 표가 기준이고, [HARNESS.md](HARNESS.md) 도 이 여덟 가지를 따릅니다.

---

## 10. 문서 링크

| 문서 | 내용 |
| --- | --- |
| [HARNESS.md](HARNESS.md) | 벤치마크 하네스에서 이 저장소가 맡은 갈래와 단계, 앱이 닿는 길, 실패를 받는 법 |
| [crates/README.md](crates/README.md) | crate 목록 · 원칙. 도메인 경계 · 이관 이력 *(일부 값은 오래됨 — 아래 주의)* |
| [crates/premium-discount-mcp/README.md](crates/premium-discount-mcp/README.md) | MCP 서버 · `pd_*` 도구 · 동기화 구조 |
| [apps/core/README.md](apps/core/README.md) | `premium-discount-app` 모듈 구조 · 임베딩 입력 규칙 |
| [contracts/README.md](contracts/README.md) | 계약 파일 · 생성기 · PD-Verdict v1~v4 · 요청 서명 |
| [tools/distill/README.md](tools/distill/README.md) | 증류 트레이너와 시드 규칙 |
| [docs/workers-rs.md](docs/workers-rs.md) | TypeScript → workers-rs 이식 기록 |
| [docs/course_checkpoint_closed_loop.md](docs/course_checkpoint_closed_loop.md) | 코스 체크포인트 OOV 방어·과적합 분리·CL-SD 폐루프 반영 및 실행 순서 |
| [docs/DEVLOG_2026-11.md](docs/DEVLOG_2026-11.md) | **보관본**: 평가 시스템 정리(초안) 1~27절, 2026-11-19 |
| `workers/www/README.md` | Cloudflare D1 템플릿 기본 문서(프로젝트 고유 내용 아님) |

> **주의 (문서 간 불일치)**
> - `crates/README.md` 의 crate 표에는 `cpu-kernels` · `distill` · `team` 이 없고, `verdict` 는 `/2` 까지만 적혀 있습니다. 위 §4 와 코드가 기준입니다.
> - `apps/core/README.md` · `crates/README.md` 가 가리키는 "루트 README 의 N절"은 이제 [docs/DEVLOG_2026-11.md](docs/DEVLOG_2026-11.md) 의 절 번호입니다.

---

## 11. 라이선스

Apache-2.0. 전문은 [LICENSE](LICENSE). `premium-discount-nms` 는 원 설계(Qntology/logis-center 자연어 검색 + NMS)에 대한 고지를 `crates/premium-discount-nms/NOTICE` 에 둡니다. `onnxruntime` · `onnxruntime-sys` 는 벤더 사본으로 원 저자 표기를 유지합니다.
