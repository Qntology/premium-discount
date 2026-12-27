# 하네스: 자식 — 재는 자 (premium-discount)

부모는 [benchmark/HARNESS.md](https://github.com/Qntology/benchmark/blob/main/HARNESS.md)다. 부모는 문항마다 세 프로젝트에서 알맞은 조합을 골라 풀고 처음 깨진 마디를 찾는다. 이 저장소는 맡은 마디의 실패를 **제 N:N 세계에서 되살려 고친 뒤** 올려 보낸다. 부모와 자식은 같은 일곱 걸음을 걷고, 세 프로젝트는 서로를 쓰는 고리다. 이 문서는 그 자리와 규칙을 정한다. 형제는 [louis-vision](https://github.com/Qntology/louis-vision/blob/main/HARNESS.md)과 [logis-center](https://github.com/Qntology/logis-center/blob/main/HARNESS.md)다.

`loop.py` 명령은 모두 benchmark 저장소의 폴더에서 돌린다. 갈래의 정의와 배운 것은 그곳의 `projects/premium-discount.json`이, 지금 상태는 `python scripts/loop.py show premium-discount.<갈래>`가 답한다.

## 1. 이 저장소의 자리

**재는 자.** 정말 나아졌는지, 뜻이 같은지, 배운 것을 올려도 되는지를 되풀이해도 같은 답으로 정한다.

- **고리의 맨 아래이면서 위쪽이다.** 라이브러리는 층 0이다. 여기 온 실패는 더 내려갈 곳이 없으므로 여기서 고치거나 "새 접근 필요"로 쉰다. 앱과 눈 평가기(`crates/premium-discount-vision-eval`)는 `louis-vision` 위에 서므로 층 2다. 거기서 드러난 실패의 원인은 `louis-vision`에 있을 수 있다.
- **`louis-vision`과 서로를 쓴다.** `louis-vision`은 이 저장소의 자로 재고, 이 저장소의 앱은 `louis-vision`의 글 인코더(`lv-core`)로 뜻을 견주고, 눈 평가기는 `louis-vision`이 본 것을 잰다. 크레이트로 보면 원이 아니다: 나머지 라이브러리는 위의 둘을 모른다. 그래서 합치는 차례가 라이브러리 → `louis-vision` → 앱과 평가기다.
- **여기 하나가 위 여럿을 움직인다.** 표 전체 배정을 고치자(IL-042) `louis-vision`의 라벨 읽기와 `logis-center`의 필드 배정이 함께 올랐다(IL-044, IL-049).
- **선수이면서 심판이다.** 답의 일부를 맡으면서 판정도 한다. 하네스는 고리가 쉴 때의 `judge`를 보관해 두고, `judge`가 바뀌었으면 그때의 것도 같은 답을 내야 채택한다.

**빌려준 것의 주인.** 위의 둘이 직접 쓰는 크레이트 가운데 제 갈래가 없는 것은 고장이 어디서 드러나는지를 정해 두었다(benchmark의 `projects/premium-discount.json`의 `lends`).

| 크레이트 | 드러나는 곳 |
|---|---|
| `premium-discount-cpu-kernels`, `-quant`, `-manifest` | `louis-vision.encode` |
| `premium-discount-identity`, `-nav`, `-window` | `louis-vision.documents` |
| `premium-discount-nlp`, `-relay` | `logis-center.search` |
| `premium-discount-schema` | `logis-center.fields` |

이 크레이트를 고쳤으면 그 갈래의 세계를 다시 돌린다.

하지 않는 것: 화면과 문서를 보는 일(`louis-vision`), 쪽을 구조로 바꾸고 업무 자료를 잇는 일(`logis-center`), 욕설이나 도메인 낱말을 소스에 적는 일.

## 2. 갈래와 단계

실패는 앞 단계부터 본다. "앱이 닿는 길"은 2026-12-25에 소스를 읽어 확인했다.

### 판정하는 자 — `premium-discount.judge`

받는 것은 한 줄에 물음 하나인 JSON, 내는 것은 한 줄에 답 하나다. 답할 수 없으면 `error`를 낸다. 짐작하지 않는다.

| 단계 | 코드 | 앱이 닿는 길 |
|---|---|---|
| 자료 감사 | `crates/premium-discount-eval/src/synth_audit.rs::audit_synthetic_corpus` | `judge`의 `{"ask":"corpus"}` |
| 통계 감사 | `crates/premium-discount-eval/src/sds_audit.rs::verify_sds_trace_stream` | `{"ask":"trace"}` |
| 이득의 구간 | `crates/premium-discount-eval/src/ranking.rs::paired_bootstrap_bca_ci` | `{"ask":"gain"}`. 묶음을 주면 `paired_group_bootstrap_ci` |
| 조각마다 견주기 | `crates/premium-discount-eval/src/ranking.rs::check_e3_slices` | `{"ask":"gain","slice":…}`. "나빠졌다"를 정하는 것은 `slices_shown_worse`다 |
| 문턱 정하기 | `crates/premium-discount-eval/src/calib.rs::threshold_for_fpr` | `{"ask":"threshold"}` |
| 처음 깨진 곳 | `crates/premium-discount-eval/src/trajectory.rs::score_trajectory` | `{"ask":"first_miss"}`. **부모가 마디를 나누는 계산이다** |

### 상대 가치로 고르기 — `premium-discount.relative`

받는 것은 필드 × 라벨의 점수표, 내는 것은 필드마다 라벨 하나와 다음 후보와의 차이, 또는 기권이다.

| 단계 | 코드 | 앱이 닿는 길 |
|---|---|---|
| 기준선 쌓기 | `crates/premium-discount-sds/src/ledger.rs::Ledger` | 없다. 여는 것은 `louis-vision`의 시험 프로그램뿐이다 |
| 이중 중심화 | `crates/premium-discount-sds/src/matrix.rs::double_center` | `louis-vision`과 `logis-center`의 라벨 읽기가 `place_scores`를 거쳐 쓴다 |
| 허브 누르기 | `crates/premium-discount-sds/src/csls.rs::csls_score` | `louis-vision`의 문서 찾기가 `Mrl256Bank::search_top_k`를 거쳐 쓴다 |
| 하나씩 배정 | `crates/premium-discount-sds/src/place.rs::place_by_scores` | `logis-center`의 `label_table.rs`, `louis-vision`의 `meaning.rs` |
| 모르면 기권 | `crates/premium-discount-sds/src/place.rs::open_rivals` | 위와 같다 |

### 뜻 견주기 — `premium-discount.meaning`

받는 것은 글이나 질문, 내는 것은 저장된 상태와 순위다. 벡터는 768차원이고 글과 질문의 접두어가 다르다.

| 단계 | 코드 | 앱이 닿는 길 |
|---|---|---|
| 검사와 거르기 | `apps/core/src/pipeline.rs::check_and_filter_standalone` | 데스크톱의 저장. 시나리오가 재는 화면 없는 앱은 같은 파일의 `check_and_filter`를 지난다. 글만 보고는 어느 언어에서든 욕설인 낱말만 막는다 |
| 뜻 벡터 | `apps/core/src/pipeline.rs::embed_checked_standalone` | `cmd_submit_evaluation`. 데스크톱은 뒤에서 도는 `worker.rs`가 만든다 |
| 욕설 점수 | `crates/premium-discount-distill/src/safety.rs::RudeDirection` | `filter.rs::check_vector`. 저장할 벡터를 프로그램에 든 방향 하나와 내적하고, 그 언어의 점잖은 글과 거친 글이 놓인 자리로 잰다(표 40KB, `scripts/rude_direction.py`). 바로 저장하는 길(`pipeline.rs::embed_if_clean`)과 대기열(`worker.rs::run_vectorizer_cycle`)이 모두 묻는다. 모델 폴더에 큰 헤드(`SafetyHead`) 파일이 있으면 바로 저장하는 길에서만 그것이 대신 정한다 |
| 저장하고 보내기 | `apps/core/src/api.rs::send` | `cmd_submit_evaluation`, `cmd_flush_outbox` |
| 내 글에서 찾기 | `apps/core/src/pipeline.rs::search_local` | `cmd_search_local` |
| 합쳐 보여 주기 | `apps/core/src/pipeline.rs::search_merged` | `cmd_search_merged` |

### 배운 것을 올리고 되돌리기 — `premium-discount.promotion`

| 단계 | 코드 | 앱이 닿는 길 |
|---|---|---|
| 근거의 무게 | `crates/premium-discount-verdict/src/lib.rs::evidence_by_person` | 서버의 cron → `workers/cron/src/verdicts.rs` |
| 평결 | `crates/premium-discount-verdict/src/lib.rs::judge_in` | 위와 같다. 앱은 `cmd_verdicts`로 읽는다 |
| 배울 자료 고르기 | `crates/premium-discount-distill/src/causal_distill.rs::check_safe_learn_gates` | 없다 |
| 쉬는 동안 배우기 | `apps/core/src/idle_distill.rs::run_idle_distill` | 없다. 배우는 일은 부르는 쪽이 넣어 주어야 하고, Rust로 된 학습기는 없다 |
| 승격과 되돌리기 | `apps/core/src/idle_distill.rs::promote_if_canary` | 없다. 앞 세대를 남기지 않으므로 되돌릴 곳도 아직 없다 |

### 보는 눈 재기 — `premium-discount.eyesight`

받는 것은 `louis-vision`이 답한 문서, 화면, 공간과 그 정답, 내는 것은 맞은 수와 놓친 수다. 재는 자가 눈을 빌려 그 눈을 다시 재는 곳이라, 고리가 여기서 닫힌다.

| 단계 | 코드 | 앱이 닿는 길 |
|---|---|---|
| 문서 재기 | `crates/premium-discount-vision-eval/src/answers.rs::judge_answers` | 평가기의 명령 `--suite answers --answers 파일`. 바깥에서 준 답과 정답을 한 줄에 하나씩 받아 맞음, 틀림, 놓침, 지어냄으로 가른다. 평가기 프로그램이 곧 이 갈래의 제품이라, 그 프로그램이 닿으면 닿은 것이다 |
| 화면 재기 | `crates/premium-discount-vision-eval/src/screen_eval.rs::run_screen_eval_suite` | 없다 |
| 공간 재기 | `crates/premium-discount-vision-eval/src/spatial_eval.rs::run_spatial_eval_suite` | 없다 |

`louis-vision`을 고친 바퀴는 버전을 올리기 **전의** 평가기로 잰다. 눈과 자가 함께 바뀌면 저절로 나아 보인다.

## 3. N:N 세계 (자식 시나리오)

부모가 넘긴 실패는 아래 세계의 **새 검사**가 된다. 정답은 사람이 적지 않고 세계가 계산한다.

| 세계 | 갈래 | 무엇이 얽히나 | 앱을 지나나 | 돌리는 법 (benchmark 저장소) |
|---|---|---|---|---|
| 판정의 세계: 36가지 상황 × 200번 | judge | 함께 움직이는 과제, 열두 언어, 맞고 틀림뿐인 점수, 크게 흔들리는 몇 쪽, 여럿 중 고른 것 | `judge` 명령 그대로 | `python scripts/run_judge_world.py --seed 20260501` |
| 라벨표의 세계: 화면 240장 × 라벨 다섯 벌 | relative | 라벨 × 필드 × 열두 언어, 뜻이 겹치는 라벨, 필드가 없는 라벨 | 아니다. 표는 `logis-center`가 쓰고 배정은 예제 `place_labels`가 한다 | `scripts/count_labels.py count` |
| 뜻의 세계: 주장 56가지 × 열두 언어 | meaning | 같은 주제의 반대 주장, 거친 글과 점잖은 글, 닿지 않다가 돌아오는 서버, 그 서버에서 찾는 다른 사람 | 화면 없는 앱과 이 저장소의 서버 | `scripts/run_meaning_world.py` |
| 표의 세계: 사람 40명 × 평가 120개 × 석 달 | promotion | 버릇이 다른 사람들, 분위기가 다른 장소, 도중에 바뀌는 값어치, 두 번 누른 표 | 서버의 cron과 앱의 읽기 | `scripts/run_vote_world.py` |
| 눈의 세계: 문서 200건의 답 1,328개와 값 쌍 754개 | eyesight | `louis-vision`이 낸 답, 맞는 답을 일부러 망친 것(한 글자 다름, 같은 문서의 다른 값, 빠뜨림, 지어냄), 다르게 적은 같은 값. 맞은 것은 받고 틀린 것은 잡아내는가. 화면과 공간은 만들 것 | 평가기의 명령 그대로 | `scripts/run_eyes_world.py` |

**계약으로 적힌 N:N은 자식 시나리오로 세지 않는다.** `contracts/`의 CNN, CL-SD, CL-OVF, CN, CN2, CN3, CN4, BN 같은 묶음은 라이브러리 시험이다. 앱을 지나지 않으므로 어느 단계가 깨졌는지 알려 주지 못한다. 지키는 데는 계속 쓰고, 그 능력이 앱에 이어지는 날 위의 세계로 올린다. 어느 갈래도 아닌 큰 묶음(코스 내비게이션)은 갈래를 새로 정한 뒤에 다룬다.

개발에는 진단 씨앗 `20260501`만 쓴다. 봉인 씨앗은 열지 않는다. 판정에는 처음 보는 씨앗을 쓰고, 쓴 씨앗은 카드에 적는다.

## 4. 맡은 마디

| 부모의 마디 | 갈래 · 단계 | 세계에서 되살리는 곳 |
|---|---|---|
| `one-world.3` | relative · 하나씩 배정 | 라벨표의 세계. 틀린 화면의 점수표를 세계의 표로 더한다 |
| `webmainbench.4` | relative · 이중 중심화 | 아직 없다. 한 쪽의 상자들을 행, 고르는 기준들을 열로 둔 표를 만든다 |
| `webmainbench.5` | promotion · 승격과 되돌리기 | 아직 없다. 좋은 세대와 오염된 세대가 번갈아 오는 석 달을 만든다 |
| `belebele.2` | meaning · 검사와 거르기 | 뜻의 세계의 점잖은 글. 막히면 모두 헛막음이다 |
| `belebele.3` | meaning · 뜻 벡터 | 뜻의 세계. 같은 주장이 열두 언어에서 앞에 오는가 |
| `belebele.4` | meaning · 내 글에서 찾기 | 뜻의 세계의 짧은 질문 |
| `profanity-12.3` | meaning · 뜻 벡터 | 뜻의 세계의 거친 글 |
| `profanity-12.4` | meaning · 욕설 점수 | 뜻의 세계를 배포되는 모델 폴더 그대로 돌린다. 큰 헤드의 몫은 헤드가 있는 폴더로 따로 잰다 |
| `profanity-12.5` | judge · 문턱 정하기 | 판정의 세계의 문턱 두 가지. 언어마다 기준이 다른 상황을 더한다 |
| `profanity-12.6` | meaning · 저장하고 보내기 | 뜻의 세계. 막은 글이 서버에 가지 않는가 |
| `minecraft-like.4` | relative · 기준선 쌓기 | 아직 없다. 본 지 오래된 것과 방금 본 것이 어긋나는 기록을 만든다 |
| `mind2web1-elements.4` | relative · 허브 누르기 | 라벨표의 세계. 거기서는 이중 중심화보다 못했다 |
| `screenspot.4` | relative · 허브 누르기 | 위와 같다. 아무 이름에나 가까운 조각이 섞인 표를 더한다 |

부모의 판정은 모두 이 저장소의 `judge`가 맡는다. 판정은 답을 만들지 않으므로 마디가 아니다.

## 5. 실패를 받는 법

부모는 마디의 이름으로 바로 넘긴다: `python scripts/loop.py hand one-world.3 --why "어떤 실패인가"`. 아래는 갈래에서 갈래로 넘기는 명령이다. 바로 이어진 갈래끼리만 된다.

| 받는 갈래 | 넘기는 명령 |
|---|---|
| relative | `python scripts/loop.py hand logis-center.fields --to premium-discount.relative --why "one-world.3: …"` (`logis-center`의 세 갈래, `louis-vision.documents`, `louis-vision.find` 어디서나) |
| meaning | `python scripts/loop.py hand logis-center.search --to premium-discount.meaning --why "…"` |
| promotion | `python scripts/loop.py hand premium-discount.meaning --to premium-discount.promotion --why "…"` |
| judge | 부모의 마디 `profanity-12.5`만 넘긴다. 잘못된 판정은 하네스의 빚이다: `python scripts/loop.py miss --why "…" --found-by harness` |
| eyesight | `python scripts/loop.py hand louis-vision.documents --to premium-discount.eyesight --why "이것을 재 달라: …"` (`louis-vision.find`도) |

1. 넘어온 말에 벤치마크의 과제가 들어 있으면 받지 않는다. 종류로 다시 적어 달라고 한다.
2. 그 종류를 세계에 넣는다. 다른 낱말, 다른 언어, 다른 배치로도 되살아나야 한다.
3. 되살아나면 `python scripts/loop.py take premium-discount.<갈래> --check "<기록에 남는 새 검사의 말>"`. 예전 기록에 이미 있던 말을 대지 않는다.
4. 되살아나지 않으면 돌려보낸다. 까닭을 적는다: 이미 맞는 단계인가, 앞 마디의 실패인가.
5. 그다음은 갈래의 한 바퀴다. 점수표가 필요한 실패는 `logis-center`나 `louis-vision`의 세계에서 표를 다시 뽑는다. 벤치마크에서 뽑지 않는다.
6. **앱에서 드러났지만 원인이 벡터에 있으면 `louis-vision`으로 넘긴다:** `python scripts/loop.py hand premium-discount.meaning --to louis-vision.encode --about belebele.3 --why "…"`. `--about`은 무엇 때문인지를 잇는다. 실패는 지나온 자리로 되돌아가지 못한다.

## 6. 고친 것을 올리는 법

1. 라이브러리의 고침을 먼저 합친다. `crates/`에는 앱, 저장소, 화면, 비동기 런타임이 들어오지 않는다.
2. `louis-vision`이 이 저장소의 새 버전으로 고정을 올린다.
3. 이 저장소의 `apps/`와 눈 평가기가 `louis-vision`의 새 버전으로 고정을 올린다(`scripts/sync_vision_nn_pins.py`).
4. `logis-center`가 둘을 올린다.
5. 곳마다 `python .github/scripts/verify-pins.py`가 통과해야 한다. 버전은 이 문서에 적지 않는다. `Cargo.toml`이 답이다.
6. 바퀴를 닫으면 위 갈래와 부탁한 이어달리기에 "다시 재기"가 붙는다([올리는 쪽지](https://github.com/Qntology/benchmark/blob/main/HARNESS.md#notes)). `place.rs`나 `matrix.rs`를 고쳤으면 위의 여섯 갈래가 모두 다시 잰다. 버전이 뒤처졌는지는 `python scripts/loop.py ring`이 알려 준다.

나아지지 않았으면 되돌린다. 부모가 나빠졌다고 하면 이 저장소만 앞 버전으로 되돌린다. 위의 고침은 그대로 둔다.

## 7. 지킬 것

- [README의 가드레일](README.md) 여덟 가지가 먼저다. 빌드는 한 번에 하나씩, 봉인 자료는 열지 않고, 합격선을 낮추지 않는다.
- 엔진 코드에 벤치마크의 이름이 나오지 않는다. 고침은 어느 벤치마크가 묻든 같아야 한다.
- 벤치마크의 글, 문항, 그것으로 배운 가중치를 저장소에 넣지 않는다. 욕설은 소스에 적지 않는다.
- 시험이 통과해도 앱이 닿지 않으면 고친 것이 아니다.
- 평결의 매개변수를 바꾸면 새 계약 파일을 만든다(`contracts/`). 옛 계약은 그대로 통과해야 한다.

## 8. 지금 고칠 것 (2026-12-25)

| 곳 | 무엇이 문제인가 |
|---|---|
| meaning · 뜻 벡터 | 이 저장소에서 가장 약한 단계다. 2,016개 중 1,447 |
| meaning · 욕설 점수 | 배포되는 앱은 처음 보는 실제 댓글에서 거친 글의 13%만 막는다(방향을 넣기 전 7%). 프랑스어 18%, 스페인어 11%이고 일본어와 중국어는 거의 막지 못한다. 문턱을 당기면 33%까지 오르지만 점잖은 댓글의 1.8%가 함께 막혀, 거친 글이 스물에 하나라면 점잖은 글을 더 많이 잃는다. 우리 글만으로 배운 방향의 가르는 힘은 AUC 0.85, 공개할 수 없는 자료로 배운 헤드는 0.91이다. 나머지는 서버가 거른다 |
| promotion의 뒤 세 단계 | 앱이 닿지 않는다. 배운 것을 올리는 마디(`webmainbench.5`)가 여기서 막힌다. 쉬는 동안 무엇을 보고 배울지는 사용자가 정한다 |
| eyesight · 화면, 공간 재기 | 바깥에서 준 답을 재지 못한다. 문서는 2026-12-27부터 잰다: 7,722개 중 7,694 |
| meaning · 앱의 다른 길 | 코드를 읽어서 안 것이고 재지 않았다(추론). laya 필터가 설치되어 있으면 벡터의 판정을 묻지 않는다. 그렇게 정한 일이지만(`filter.rs`), 전에는 목록의 낱말이 먼저 막던 글이 이제는 laya에만 달렸다. 큰 욕설 헤드는 데스크톱의 대기열에서 묻지 않는다. 화면 없는 앱이 대기열에 넣은 글은 데스크톱 앱을 열 때까지 처리되지 않는다 |
| meaning · 보고서의 찾기 | 코드를 읽어서 안 것이고 재지 않았다(추론). `cmd_analytic_report`는 `embed_question`을 지나지 않아, 질문에서 언어의 몫을 더는 일(IL-051)이 요약글 찾기에는 닿지 않는다. MCP와 명령줄만 부르므로 몫은 작다 |
| judge | 판정 스크립트가 함께 재 본 변경(`also_tried`)을 `judge`에 보내지 않는다. 지금은 하네스가 카드의 `dev.tried`(함께 재 본 변경의 수)로 따로 막는다. 두 계산을 하나로 합친다 |
| 길 찾기 | 하네스의 자동 길 찾기는 이름으로 찾아 두 곳이 틀린다: 기준선 쌓기, 이중 중심화. 2장의 표가 맞다 |
