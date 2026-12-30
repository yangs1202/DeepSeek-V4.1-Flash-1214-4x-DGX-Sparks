<h1 align="center">DeepSeek-V4.1-Flash-1214 for 4x DGX Sparks</h1>

<p align="center">
  <img src=".github/banner.webp" alt="DeepSeek-V4.1-Flash-1214 on 4x DGX Sparks" width="100%" />
</p>

<p align="center">
  <sub><a href="CHANGELOG.md"><strong>v1.10</strong></a> · by <a href="https://x.com/MiaAI_lab">Mia's AI Lab</a></sub>
  <br><br>
  <a href="https://github.com/sponsors/MiaAI-Lab" target="_blank" rel="noopener noreferrer" style="display:inline-block;margin:0 8px;vertical-align:middle;"><img src="https://img.shields.io/badge/Sponsor%20me%20on%20GitHub-181717?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="Sponsor me on GitHub" height="28" style="height:28px;width:auto;vertical-align:middle;border:0;" /></a>
  <a href="https://x.com/MiaAI_lab" target="_blank" rel="noopener noreferrer" style="display:inline-block;margin:0 8px;vertical-align:middle;"><img src="https://img.shields.io/badge/Follow%20me%20on%20X-000000?style=for-the-badge&logo=x&logoColor=white" alt="Follow Mia on X" height="28" style="height:28px;width:auto;vertical-align:middle;border:0;" /></a>
</p>

## 이 fork에 대하여

이 저장소는 [MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks)를 fork한 것이다. upstream 릴리스를 그대로 받아오고, 그 위에 우리 운영 환경(4x DGX Spark, switchless ring)에서 필요했던 수정만 얹는다. 아래 본문은 upstream README 그대로다.

- **기준 버전:** upstream v1.10 (`277beed`). TP3와 DERISKED 가중치 버전 변경은 제외했다. v1.10은 통합만 했고 GPU 검증과 배포는 하지 않았다. 배포된 엔진은 `5f38885`다. [통합 기록](ds41f-4xgx10-switchless/docs/v1.10-integration.md)
- **`main` 브랜치:** upstream 릴리스 + 아래 수정. upstream 새 릴리스를 받을 때마다 그 위에 다시 얹으므로 `main`의 이력은 바뀔 수 있다.
- **upstream과의 관계:** 받아오기만 한다. 이 fork의 수정은 upstream에 PR로 올리지 않는다.

### TP4 switchless 운영 레시피

엔진 `5f38885`에서 사용한 설정이다. `scripts/local.sh`에 아래 값을 지정하고 노드 주소, 경로, 인증 및 관측 설정은 각 환경에 맞게 관리한다. `ENGINE_EXTRA_ARGS`에 이미 다른 옵션이 있다면 중복 없이 합친다.

```bash
HF_REVISION=1589ebaad349c28fa53ee02584ff0b48c1728522
MAX_CTX=1048576
SLOTS=16
BIG_SLOTS=16
SESSION_MARGIN_GIB=4
PREFILL_ROWS=8192
ENGINE_EXTRA_ARGS="--engram-cache-mib 2048 --weave-rows 8192"
ENGINE_EXTRA_ARGS+=" --setenv DSGB10_PF_TAIL_PAIR=1"
ENGINE_EXTRA_ARGS+=" --setenv DSGB10_PF_FAIR=1"
ENGINE_EXTRA_ARGS+=" --setenv DSGB10_EXACT64_MT2=1"
ENGINE_EXTRA_ARGS+=" --setenv DSGB10_PF_DECODE_BUDGET=1"
ENGINE_EXTRA_ARGS+=" --setenv DSGB10_FORK_ANCHOR=1"
ENGINE_EXTRA_ARGS+=" --setenv DSGB10_PF_SWA_COVER=1"
ENGINE_EXTRA_ARGS+=" --setenv DSGB10_PF_ENGRAM_YIELD=1"
ENGINE_EXTRA_ARGS+=" --setenv DSGB10_ENGRAM_DECODE_FIRST=1"
ENGINE_EXTRA_ARGS+=" --setenv DSGB10_PF_NEST=1024"
ENGINE_EXTRA_ARGS+=" --setenv DSGB10_PF_WARM_TURN=1"
ENGINE_EXTRA_ARGS+=" --setenv DSGB10_FORK_FALLBACK=1"
```

`DRY_RUN=1 ./start-switchless.sh restart`로 인자를 확인한다. 유휴 시 paired 프리필은 최대 16,384행, 디코드 중에는 최대 8,192행을 처리한다. `PREFILL_ROWS`를 바꾸면 재기동 후 기존 KV 캐시를 재사용할 수 없다.

엔진 `8e4c203`에서 신규 30,000토큰 요청 시작 800ms 뒤에 11토큰 요청을 보냈다. `PREFILL_ROWS`를 16,384에서 8,192로 줄이면 긴 프리필 중간에 후속 요청을 처리할 수 있다. 조건별 3회 평균으로 후속 요청의 첫 토큰 지연은 1,384ms에서 404ms로 줄었다. 단독 30,000토큰 프리필은 14,719에서 14,024 tok/s로 낮아졌고, 단독 512토큰 디코드(숫자 나열)는 237.8에서 238.1 tok/s로 측정됐다.

신규 14,685토큰과 34,363토큰을 5ms 간격으로 보내고 각각 76토큰과 330토큰을 생성했다. 양쪽 모두 `PREFILL_ROWS=8192`, `SESSION_DISK=0`, temperature 0, thinking 비활성 상태에서 워밍업 후 3회 평균을 냈다. 완료 시간은 첫 요청 시작부터 측정했다.

| 엔진 | 선행 TTFT | 후속 TTFT | 선행 완료 | 두 요청 완료 |
|---|---:|---:|---:|---:|
| `8e4c203` | 1.119초 | 4.617초 | 2.997초 | 8.455초 |
| `7cccac2` + `DSGB10_PF_LONG_LAYERS=7` | 1.121초 | 4.082초 | 4.981초 | 8.186초 |

후속 요청의 프리필을 더 길게 실행하면서 선행 요청 3건의 최대 프레임 간격은 81ms에서 238ms로 늘었다. 도구 호출이 연속되는 세션의 완료 시간을 우선해 운영에서는 `DSGB10_PF_LONG_LAYERS`를 껐다.

### 캐시를 재사용하는 연속 요청

32K 문맥 두 개를 준비하고 한 세션이 1,600토큰을 생성하는 동안 다른 세션에서 64토큰 응답을 8회 연속 요청했다. 신규 입력은 순서대로 159, 419, 789, 969, 219, 519, 859, 709토큰이다. 실제 도구를 실행하지 않은 합성 실험이며, 캐시가 섞이지 않도록 조건별로 첫 글자를 달리했다. 두 조건 모두 temperature 0, thinking 비활성으로 3회 측정했다.

| 설정 | 평균 후속 TTFT | 8회 응답 시간 합계 평균 | 동시 1,600토큰 응답 평균 | 동시 응답 최대 수신 간격 |
|---|---:|---:|---:|---:|
| `7cccac2` 긴 요청 옵션 꺼짐 | 333ms | 9.825초 | 21.772초 | 69ms |
| `388874a` 캐시 후속 요청 옵션 켜짐 | 264ms | 9.338초 | 22.129초 | 90ms |

### 긴 입력 두 건과 캐시 후속 요청을 함께 처리할 때

`035b46d`에서 23,025토큰과 43,025토큰의 새 입력을 50ms 간격으로 보내고, 350ms 후부터 캐시된 28K 문맥으로 64토큰 응답을 세 번 연속 요청했다. 긴 요청의 출력은 각각 320토큰과 128토큰으로 고정했다. 설정별 3회 평균이며 수신 간격은 세 번 중 최댓값이다. 캐시 간섭을 피하려고 설정별 첫 문자를 달리했고 입력·캐시·출력 토큰 수가 일치하는지 확인했다. 워밍업은 제외했다.

| `--weave-ms` | 두 번째 긴 요청 TTFT | 캐시 후속 TTFT | 전체 완료 | 첫 요청 최대 수신 간격 |
|---|---:|---:|---:|---:|
| 76 | 10.047초 | 526ms | 11.877초 | 89ms |
| 45 | 10.080초 | 525ms | 11.833초 | 93ms |

두 번째 긴 요청의 프리필 중간 대기는 76ms 설정에서 평균 5.732초, 45ms 설정에서 5.743초였다. TTFT 단축 목표 10%에 미달해 76ms를 유지했다.

같은 혼합 부하에서 `--weave-ms 76`을 유지하고 `DSGB10_PF_TARGET_US`만 변경했다. 앞서 측정한 기본값 96,000의 3회 결과와 새로 측정한 110,000의 3회 결과를 비교했다. 요청별 입력·캐시·출력 토큰 수는 동일했다.

| 시간 목표 | 첫 긴 요청 TTFT | 두 번째 긴 요청 TTFT | 캐시 후속 TTFT | 전체 완료 | 첫 요청의 회차별 최대 수신 간격 평균 |
|---|---:|---:|---:|---:|---:|
| 96ms | 2.557초 | 10.047초 | 526ms | 11.877초 | 82.8ms |
| 110ms | 2.284초 | 9.910초 | 527ms | 11.822초 | 85.6ms |

첫 요청 TTFT는 10.7% 줄었지만 두 번째 요청은 1.4% 줄었고 첫 요청의 수신 간격도 길어져 기본값으로 복원했다.

### 생성 중인 부모 세션에서 분기

부모가 1,200토큰을 생성하기 시작한 뒤 22,103토큰을 공유하는 49,627토큰 입력을 보내고 350ms 후부터 캐시 후속 요청을 세 번 보냈다. 디스크 캐시를 분리하고 동일 입력을 각각 3회 실행했다. 시간은 3회 평균이고 수신 간격은 자식 응답에서 관측한 최댓값이다.

| 빌드 | 자식 재사용 토큰 | 자식 TTFT | 캐시 후속 TTFT | 전체 완료 | 자식 최대 수신 간격 |
|---|---:|---:|---:|---:|---:|
| `035b46d` | 0 | 8.864초 | 327ms | 20.351초 | 40.6ms |
| 저장 직후 재평가 `50110f7` | 16,384 | 6.453초 | 330ms | 19.100초 | 52.2ms |

세 회차 모두 부모와 자식 및 후속 응답의 출력 해시가 일치했다. 자식 TTFT는 27.2%, 전체 완료 시간은 6.1% 줄었다. 별도로 유휴 부모를 선택한 대조군에서는 양쪽 모두 16,384토큰을 재사용했고 평균 자식 TTFT는 각각 6.404초와 6.492초였다.

자식의 최대 수신 간격 증가로 처음에는 원복했다. 이후 목표 TTFT 10% 이상 단축, 전체 완료 시간 악화 5% 이내, 최대 수신 간격 100ms 이내를 채택 기준으로 정했다. 후보의 두 조건 6회 전체 응답에서 가장 긴 수신 간격은 89.57ms였다. 이 기준을 충족한 변경을 `5f38885`로 재적용했다.

### upstream 대비 수정한 것

| 커밋 | 파일 | 내용 |
|---|---|---|
| `merge: integrate upstream v1.10` | `engine/common/frontend_protocol.h`, `frontend/src/protocol.rs`, `engine/model/model.h`, `v18_flags.h`, `engine/comm/ring.h` | upstream의 BURST 힌트를 bit 7..8로 옮기고, fork의 rank 설정을 `fork_flags`로 분리했다. fork 전용 protocol 값으로 다른 빌드의 rank나 프런트엔드가 섞이는 것을 막는다. |
| `build: keep the CUDA 13.5 toolkit opt-in` | `scripts/common.sh`, `engine/CMakeLists.txt` | CUDA 13.5가 설치돼 있어도 `INSTALL_CUDA_135=1`일 때만 사용한다. |
| `feat(engine): add DSGB10_STATE_BATCH_COPY=0` | `engine/model/state.cu` | v1.10의 묶음 상태 복사를 끄는 스위치. 기본값은 켜짐이다. |
| `5f38885` | `engine/server/serve.cpp` | 생성 중인 부모와 8,192토큰 이상을 공유한 텍스트 분기에서 처음 재사용량이 0이면 부모 KV를 저장한 직후 복원 지점을 다시 선택한다. |
| 실험 (기본 꺼짐) | `engine/server/serve.cpp` | `DSGB10_FORK_FALLBACK=1`이면 부모 세션이 누락된 텍스트 요청에 한해 사용 중이지 않은 메모리 세션에서 8,192토큰 이상 재사용할 수 있는 지점을 찾는다. |
| `388874a` | `engine/server/serve.cpp`, `weave.h`, `tests/weave_model.cpp` | `DSGB10_PF_WARM_TURN=1`은 cache hit 8,192토큰 이상, 신규 128~1,024토큰인 CED 요청과 디코드 하나가 겹치면 인코더를 7~10층씩 실행하고 replay를 한 번에 처리한다. TP4 fair weave와 Engram yield가 필요하며 추가 요청이 대기하면 기존 교대 간격을 사용한다. 기본값은 꺼짐이다. |
| `14f11b8`, `7cccac2` | `engine/server/serve.cpp`, `weave.h`, `tests/weave_model.cpp` | TP4 fair weave와 Engram yield에서 선행 신규 입력이 8,192토큰 이상이고 첫 토큰 전에 16,384토큰 이상 신규 요청이 도착하면 레이어를 묶어 처리한다. 디코드와 프리필이 각 하나이고 추가 대기 요청이 없을 때만 적용한다. 기본값은 꺼짐이다. |
| `feat(tp4): integrate upstream live KV and sparse image reuse` | `engine/common/frontend_protocol.h`, `frontend/src/protocol.rs`, `engine/model/prefill.cu` | 동적 KV와 세션 저장소를 공유하고 중첩 프리필 버퍼는 따로 유지한다. 이미지 생략 플래그는 기존 스케줄러 통계(32)와 겹치지 않도록 64를 사용한다. 엔진과 프런트엔드를 함께 업데이트한다. |
| `perf(engine): budget extra solo decode steps during mixed TP4 prefill` | `ds41f-4xgx10-switchless/engine/server/serve.cpp`, `weave.h` | 단독 디코드가 프리필과 번갈아 실행될 때 시간 여유가 있는 차례에만 한 스텝을 추가한다. 반복 프리필 사이에도 디코드별 추가 시간 한도를 유지한다. [옵션과 검증](ds41f-4xgx10-switchless/docs/fair-weave.md) 참고. 기본값은 꺼짐이다. |
| `fix(engine): report wide copy step timings and parse extended draft logs` | `ds41f-4xgx10-switchless/engine/server/serve.cpp`, `tools/stack4/stepms.py`, `bench/editbench.py`, `bench/multistream.py` | 단독 디코드에서 이미 측정한 8행 초과 복사 검증 단계의 GPU 시간도 출력한다. 기본 계측은 루프의 초기 단계와 마지막 단계를 제외한다. 분석 도구가 기존 로그와 6개 이상 후보 통계를 포함하는 확장 로그를 모두 읽도록 한다. 한 단계로 계획한 배치에서 재개 행 수 제한 전후를 기록하고, 한 단계 실행 시간과 여러 단계 사이의 간격을 나눠 집계한다. |
| `perf(engine): budget mixed CED chunks and age waiting reads` | `ds41f-4xgx10-switchless/engine/server/serve.cpp`, `weave.h` | TP4에서 디코드 시간 예산으로 CED 청크 크기를 조절하고 오래 기다린 프리필에 우선권을 준다. 기본값은 꺼짐이다. [동작과 검증 방법](ds41f-4xgx10-switchless/docs/fair-weave.md) 참고. |
| `perf(engine): cover TP4 SWA windows within the gather segment budget` | `engine/model/prefill.h`, `prefill.cu`, `model.cu` | TP4 프리필에서 SWA 전송 구간 수가 한도를 넘으면 가장 가까운 구간부터 합친다. `ENGINE_EXTRA_ARGS`에 `--setenv DSGB10_PF_SWA_COVER=1`을 추가하면 켜진다(기본 꺼짐). 7,124행 예제에서 rank별 KV 전송이 1,784행에서 1,240행으로 줄었다. 4대의 실제 처리 시간은 미검증이다. |
| `feat(frontend): trace generation and scheduler timings with OpenTelemetry` | `ds41f-4xgx10-switchless/frontend/src/telemetry.rs`, `engine/server/serve.cpp`, [프로토콜](ds41f-4xgx10-switchless/docs/protocol.md) | OpenAI·Anthropic 생성 요청의 대기 시간과 디코드 통계를 선택적으로 수집한다. 기본값은 꺼짐이다. [OTel 운영 설정](ds41f-4xgx10-switchless/docs/tracing.md) 참고. |
| `f114ab4` | `ds41f-4xgx10-switchless/frontend/src/encoding.rs`, `server.rs` | 모델이 tool call 한 건 안에서 같은 parameter 이름을 두 번 쓰면 호출 전체를 버리고 DSML 태그가 본문(content)으로 새던 문제. 호출은 유지하고 마지막 값을 쓴다. |
| `c7ad0db` | `ds41f-4xgx10-switchless/frontend/src/session.rs` | 클라이언트가 이미 보낸 이미지를 다시 인코딩해 보내면(스크린샷 재압축 등) 그 세션의 prefix를 전혀 재사용하지 못하고 전체를 cold prefill하던 문제. 달라진 첫 이미지 직전까지는 재사용한다. |
| `perf(frontend): reuse prompt buffers when finishing sessions` | `ds41f-4xgx10-switchless/frontend/src/session.rs`, `server.rs` | 요청이 끝나거나 연결이 끊기면 프롬프트 버퍼를 세션 기록에 재사용한다. 기존처럼 잠금 안에서 기록을 갱신하고 이전 버퍼는 잠금을 푼 뒤 해제한다. |
| `perf(frontend): find the last user once per render` | `ds41f-4xgx10-switchless/frontend/src/encoding.rs` | tool 호출이 길게 이어질 때 메시지마다 마지막 사용자 위치를 다시 찾던 문제. 렌더링 직전에 최종 메시지 배열에서 한 번만 찾는다. |
| `perf(frontend): move tool results into call order without cloning blocks` | `ds41f-4xgx10-switchless/frontend/src/encoding.rs` | 도구 결과를 호출 순서로 정렬할 때 블록 배열을 복사하지 않고 결과만 이동한다. 텍스트와 이미지 위치, 같은 순위의 결과 간 순서는 유지한다. |
| `perf(frontend): batch BPE merges for repeated bytes` | `ds41f-4xgx10-switchless/frontend/src/tokenizer/mod.rs` | 같은 바이트가 길게 반복되는 조각에서 병합 순서가 보장되는 쌍을 한꺼번에 처리해 CPU 토큰화 시간을 줄인다. |
| `perf(engine): stop copy index walks at the best possible match` | `ds41f-4xgx10-switchless/engine/server/copy.h` | 반복 입력에서 최대 길이를 찾고 `near` 기준으로 더 나은 동률 후보도 없으면 복사 후보 탐색을 끝낸다. |
| `perf(engine): compare session prefixes in 64-token blocks` | `ds41f-4xgx10-switchless/engine/server/serve.cpp` | rank 0이 세션 재사용 길이를 계산할 때 일치하는 토큰 ID 64개를 한 번에 건너뛴다. 다른 블록과 남은 구간에서는 기존 방식으로 첫 불일치를 찾는다. |
| `perf(engine): retain one periodic snapshot at TP4 CED forks` | `ds41f-4xgx10-switchless/engine/server/serve.cpp`, `snap.h`, `tests/fork_anchor_test.cpp`, `CMakeLists.txt` | TP4 기동 시 `ENGINE_EXTRA_ARGS`에 `--setenv DSGB10_FORK_ANCHOR=1`을 추가하면 켜진다(기본 꺼짐). 텍스트 전용 CED fork의 새 세션에서 공통 prefix 끝 이하의 가장 가까운 정규 snapshot 한 개를 보존한다. 주기가 짝수이고 prefix 뒤에 128개 이상 남아야 하며 WARM 제한을 따른다. 저장 목록이 꽉 차면 기존 지점을 우선한다. 보존 표시는 재시작 시 사라진다. CPU 합성 재생(주기 1,024, 입력 32,768, 공통 11,658, 연속 fork 3회)에서 prefix 재계산은 총 10,398개에서 4,254개로 줄었다. GPU 시간은 미측정이다. |
| `perf(engine): coalesce CED tail slices within decode slack` | `ds41f-4xgx10-switchless/engine/server/serve.cpp`, `weave.h` | TP4에서 여러 청크로 나뉜 CED 프리필의 마지막 2,049~3,072행에만 적용하는 실험 옵션이다. 디코드 1~2건의 토큰 대기시간과 예상 실행 비용을 반영해 여유가 있을 때만 한 레이어씩 실행하던 두 구간을 묶는다. 기본값은 꺼짐이며 `ENGINE_EXTRA_ARGS`에 `--setenv DSGB10_PF_TAIL_PAIR=1`을 추가해 켠다. |
| `perf(frontend): parallelize 1214 tokenization across control spans` | `ds41f-4xgx10-switchless/frontend/src/tokenizer/mod.rs` | 1214에서 짧은 메시지가 쌓인 긴 대화를 제어 토큰 경계로 나눠 병렬로 토큰화한다. 이 경로의 추가 작업자는 프로세스 전체에서 최대 15개다. 요청마다 남은 작업자의 절반(올림)까지 배정하고, 확보하지 못하면 기다리지 않고 직렬 처리한다. 각 작업의 BPE 캐시는 2,048개 항목으로 제한한다. 128 KiB 이상의 일반 텍스트 구간이 있으면 이 제한과 별개인 기존 구간별 병렬 처리를 유지한다. |
| `perf(frontend): compare long 1214 session prefixes in blocks` | `ds41f-4xgx10-switchless/frontend/src/session.rs` | 1214 텍스트 요청에서 세션을 찾을 때 첫 32개 토큰 ID가 일치하면 이후 16개씩 비교한다. 차이가 있는 블록에서는 첫 불일치 위치를 찾아 정확한 재사용 길이를 유지하고, 긴 대화가 겹칠 때 세션 테이블의 잠금 시간을 줄인다. |
| `perf(frontend): reuse processed messages when rendering prompts` | `ds41f-4xgx10-switchless/frontend/src/encoding.rs` | 1214 긴 대화를 렌더링하기 직전에 메시지 배열을 두 번 깊게 복사하던 문제. 이미지 처리가 끝난 배열을 렌더러로 넘겨 재사용한다. |
| `perf(frontend): move merged messages into image processing` | `ds41f-4xgx10-switchless/frontend/src/encoding.rs` | 1017과 1214에서 이미지 처리 전에 병합한 메시지를 다시 복사하던 문제. 정렬한 메시지를 이동하고 블록 배열은 빌려 읽는다. |
| `perf(frontend): skip impossible DSML matches while streaming` | `ds41f-4xgx10-switchless/frontend/src/encoding.rs` | 스트리밍 중 특수 토큰의 위치를 확인할 때 DSML 표식이 없는 구간은 검색을 건너뛴다. 다음 조각에서 도구 호출이 시작될 수 있는 접미사는 유지한다. |
| `perf(frontend): search session cut points from the last added token` | `ds41f-4xgx10-switchless/frontend/src/session.rs`, `tokenizer/mod.rs` | 이미지 요청 등에서 공통 텍스트 끝에 가까운 제어 토큰 경계부터 확인한다. 재사용할 수 있는 경계를 찾으면 앞부분의 토큰 탐색을 생략한다. |
| `perf(frontend): reuse 1214 prompt IDs through matching controls` | `ds41f-4xgx10-switchless/frontend/src/server.rs`, `session.rs`, `tokenizer/mod.rs` | 1214 텍스트 요청에서 마지막으로 완료된 적격 세션과 바이트 및 제어 토큰 구간이 일치하면 64 KiB 이상인 공통 부분의 마지막 제어 토큰까지 입력 ID를 재사용한다. 생성 ID는 제외하고 나머지만 토큰화한다. 저장 파일과 엔진의 KV 재사용 판정은 그대로 유지한다. |
| `perf(engine): opt into MT2 for two exact 64-row copy projections` | `engine/model/model.cu`, `engine/model/v18_flags.h` | TP4의 단일 요청 64행 버킷(패딩 전 57~64행)에서 `wqa`+`wkv`와 Engram `e_wkv`에만 `mt=2`를 적용한다. 기본값은 꺼짐이다. `COPY_DRAFTS=1`의 기본 exact 설정(`DSGB10_EXACT_SOLO=136`, `DSGB10_WIDE_EXACT=95`)에서 `ENGINE_EXTRA_ARGS`에 `--setenv DSGB10_EXACT64_MT2=1`을 추가해 켠다. `DSGB10_V18=0`이면 꺼진다. |

작업 규칙과 upstream 동기화 절차는 [AGENTS.md](AGENTS.md)에 있다.

---

Serve [**DeepSeek-V4.1-Flash-1214**](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) at native FP8/FP4 precision with **16M total live KV** (16 × 1M context slots) on four NVIDIA DGX Sparks (GB10, 128 GB each) at tensor-parallel 4, over either a **200G ConnectX-7 RoCE switch** (`./start.sh`) or a **switchless 4-box ConnectX-7 ring** (`./start-switchless.sh`).

```
spark1  rank 0: OpenAI (/v1/chat/completions), Anthropic (/v1/messages), /metrics, supervisor
spark2  rank 1 ┐
spark3  rank 2 ├ TP=4 workers over 200G ConnectX-7 RoCE (switch or switchless ring)
spark4  rank 3 ┘
```

What you get with `./start.sh`:

- **Native FP8/FP4 weights (`DERISKED=0|1`):** defaults to [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (`DERISKED=0`, `8108c1f4`, 510 GB, 96,085 tensors, nothing requantised) — or set `DERISKED=1` for [`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8`](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8). Auto-downloaded, converted to four `72.38 GiB` rank files + `50.7 GB` Engram shard pairs, synced over ConnectX-7, and GPU CRC-verified on first run.
- **16M total live KV (16 × 1M context window, `1,048,576` tokens/slot):** 16 simultaneous full-1M slots, prefix reuse, and kept sessions across planned restarts.
- **Images & video (enabled by default, up to 50 images/frames per request):** Native DeepSeek-V4.1-Flash ViT + aligner side-encoder (`127.0.0.1:18950`) supporting OpenAI `image_url` / `video_url` and Anthropic `image` blocks, with PyAV (`av`) video frame extraction.
- **Strictly lossless by default (`OEA=off`):** DSpark speculative drafting, MXFP4 single-user draft head, learned confidence gate, certified LM head, Gumbel-max coupled drafting (`DSGB10_GSAMPLE=1`), and copy drafts (`--prediction`).
- **Ready for Claude Code, OpenAI clients, and sparkDash on port `8888` (keyless LAN default):**
  - OpenAI: `POST /v1/chat/completions`, `GET /v1/models` (`DeepSeek-V4.1-Flash-1214`)
  - Anthropic: `POST /v1/messages`, `POST /v1/messages/count_tokens`
  - Monitoring: `GET /health`, `GET /metrics`

## Performance

Measured with [**sparkDash**](https://github.com/MiaAI-Lab/sparkDash) on four DGX Sparks (`spark1`–`spark4`, CUDA 13.5, Driver `620.85.02`, `DeepSeek-V4.1-Flash-1214-DERISKED-FP8`) over a 200G ConnectX-7 RoCE switch (`DSGB10_RING_DIRECT=2`, `DSGB10_RING_RSBAL=1`, `DSGB10_WIDE=64`, `DSGB10_COPY=1`, `DSGB10_GSAMPLE=2`, `DSGB10_GCOUPLE=0`, `DSGB10_BATCH_EXACT=1`, `OEA=off`).

### Decode (Prose, `temperature=1.0`, thinking on)

| Concurrency | Aggregate | Per stream | TTFT |
|---:|---:|---:|---:|
| **×1** | **100.2 tok/s** | 100.2 tok/s | 41 ms |
| **×2** | **142.8 tok/s** | 72.4 tok/s | 155 ms |
| **×4** | **185.5 tok/s** | 48.5 tok/s | 377 ms |
| **×8** | **252.1 tok/s** | 32.9 tok/s | 520 ms |
| **×16** | **309.4 tok/s** | 21.6 tok/s | 1.40 s |

### Prefill

| Context | Prefill | TTFT | Tokens |
|---:|---:|---:|---:|
| **4K** | **13,668.5 tok/s** | 406 ms | 4,116 |
| **8K** | **14,547.2 tok/s** | 669 ms | 8,210 |
| **16K** | **14,505.7 tok/s** | 1.24 s | 16,403 |
| **32K** | **15,000.2 tok/s** | 2.29 s | 32,788 |
| **64K** | **14,893.9 tok/s** | 4.51 s | 65,559 |
| **128K** | **14,809.5 tok/s** | 8.96 s | 131,093 |
| **256K** | **14,583.9 tok/s** | 18.08 s | 262,161 |

### Quality & optional `OEA=4,12,9` (16 concurrent streams, `temperature=0`)

`OEA=off` is the default for strictly lossless multi-user serving. Setting `OEA=4,12,9` in `scripts/local.sh` adds ~15–16% multi-user throughput (never activates for a single user) with no measured accuracy drop across 298 paired tasks:

| Benchmark (16 concurrent streams) | `OEA=off` (default, lossless) | `OEA=4,12,9` (opt-in) | Delta |
|---|---:|---:|---:|
| **MATH-500 Level 5** (134 tasks, `thinking=True`, 8K max) | 130/134 (**97.01%**) · 225.2 tok/s | 131/134 (**97.76%**) · 258.9 tok/s | +1 task (*p* = 1.0) · **+15.0%** tok/s |
| **HumanEval** (164 tasks, `thinking=False`, 512 max) | 160/164 (**97.56%**) · 271.1 tok/s | 159/164 (**96.95%**) · 294.7 tok/s | -1 task (*p* = 1.0) · **+8.7%** tok/s |
| **`bench.py distinct 16`** (3-run median, 512 tokens) | 352.0 tok/s | 408.4 tok/s | **+16.0%** tok/s |

## Quick start

### 1. Prerequisites

- Four DGX Spark / GB10 boxes (`spark1`–`spark4`), passwordless SSH from rank 0 to ranks 1–3, Ubuntu 24.04 with CUDA 13.0+ (CUDA 13.5 recommended; optional opt-in install below), `libibverbs-dev`, CMake 3.28+, Rust (`cargo`), Python 3, `rsync`, `curl`, `flock`, `hf` (or `huggingface-cli`), and `kho=off` in `/proc/cmdline` on every box.
- Uniform GPU clock ceiling on all four Sparks (`sudo nvidia-smi -lgc 0,2200` on each): all ranks synchronize twice per layer, so the slowest GPU sets the pace.
- Free NVMe: ~650 GB on rank 0 (510 GB checkpoint + rank 0 files), ~200 GB each on ranks 1–3.

### 2. Configure your four Sparks

```bash
cp scripts/local.sh.example scripts/local.sh
# Set WORKER, WORKER2, WORKER3, PORT, FLEET_FILE if needed
```

Place your fleet topology at `~/fleet.conf` (see [`ds41f-4xgx10-switchless/fleet/homelab.conf`](ds41f-4xgx10-switchless/fleet/homelab.conf); on a 200G RoCE switch, `NEXT_DEV0`/`PREV_DEV0` share `rocep1s0f1` and `NEXT_DEV1`/`PREV_DEV1` share `roceP2p1s0f1`).

### 3. Start, check, and stop

```bash
./start.sh              # 200G RoCE switch (DERISKED=0 default; auto-builds & auto-downloads/converts 1214 if missing)
./start.sh restart      # restart with updated settings (keeps sessions)
DERISKED=1 ./start.sh   # auto-downloads/converts & serves Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8
./status.sh             # supervisor status, /health, and live /metrics
./stop.sh               # graceful stop, archive logs, verify all 4 Sparks clean
./stop.sh --forget      # stop and clear kept sessions on every rank
```

Preview resolved settings without changing anything:

```bash
DRY_RUN=1 ./start.sh
```

### Enabling CUDA 13.5 (optional, recommended)

In this fork the engine builds with `/usr/local/cuda-13.5` only when `INSTALL_CUDA_135=1` is set, even if it is installed (upstream picks it up automatically; upstream reports **+2.5% to +4.8% faster cold prefill**, faster warm prefill, and faster decode across all concurrencies on GB10 `sm_121a` with 0-bit lossless parity), and uses your existing CUDA 13.0 toolkit otherwise.

To install `cuda-toolkit-13-5` side-by-side and rebuild with CUDA 13.5, pass `--install-cuda-13-5` (or `INSTALL_CUDA_135=1`):

```bash
./start.sh --install-cuda-13-5            # install cuda-toolkit-13-5 if missing, rebuild, and start
./start.sh restart --install-cuda-13-5    # install/rebuild and restart a running cluster
INSTALL_CUDA_135=1 ./start-tp8.sh         # also works with ./start-tp8.sh and ./start-switchless.sh
DRY_RUN=1 ./start.sh --install-cuda-13-5  # preview detected toolkit without making changes
```

- **Rank 0 only:** `cuda-toolkit-13-5` only needs to be installed on the build host (rank 0). `dsgb10_rank` statically links the CUDA 13.5 runtime, so worker Sparks only need the stock driver's `libcuda.so.1` (compatible with Driver `580+` via CUDA 13.x Minor Version Compatibility).
- **Non-destructive:** installs `cuda-toolkit-13-5` via `apt` (`--no-install-recommends`) alongside `/usr/local/cuda-13.0`, does **not** touch the NVIDIA GPU driver, and automatically resets any stale CUDA 13.0 CMake cache before rebuilding.
- **Zero-change default:** without the flag (`INSTALL_CUDA_135=0`), `./start.sh` never runs `apt` or `sudo`.
- **Automatic CUDA 13.5 runtime features (ON by default):**
  - Native `sm_121a` PTX ISA 9.5 codegen, register/spill-free kernel tuning, and exhaustively verified `expf` (`CUDART_VERSION == 13050`).
  - Batched D2D session save/load/snapshot/restore via **`cudaMemcpyBatchAsync`** (`engine/model/state.cu`), collapsing hundreds of individual `cudaMemcpyAsync` calls into one submission (automatic fallback on drivers `< 13.0`).
- **Optional CUDA 13.5 Green Contexts (`DSGB10_GREEN_CTX`, OFF by default; requires Driver `620+` / CUDA UMD `13.5`):**
  - Keeps shortest single-prompt TTFT by default (`DSGB10_GREEN_CTX=0`), or opt in on long-context / high-concurrency clusters:
    ```bash
    DSGB10_GREEN_CTX=wq ./start.sh restart     # 48 SMs on every stream with balanced non-overlapping HW workqueues
    DSGB10_GREEN_CTX=sc2ov ./start.sh restart  # 2-SM balanced Green Context for L2 prefetch (sc) + 48-SM balanced WQs for st/sa/sb
    ```
  - **Upgrading DGX Spark to Driver `620` (CUDA UMD `13.5`) with Secure Boot enabled:** include the signed prebuilt kernel-module metapackage on every rank so `apt` does not pull unsigned DKMS modules, then reboot:
    ```bash
    sudo apt-get update
    sudo apt-get install linux-modules-nvidia-620-open-nvidia-hwe-24.04 nvidia-driver-620-open
    sudo reboot
    ```

### Four Sparks cabled as a ring (no switch)

For four Sparks cabled directly in a ConnectX-7 ring (`rank 0 -> rank 1 -> rank 2 -> rank 3 -> rank 0`, one subnet per PCI domain on each cable — see [`homelab.conf`](ds41f-4xgx10-switchless/fleet/homelab.conf)):

```bash
./start-switchless.sh
```

`./start-switchless.sh` runs `./start.sh` with `FABRIC_MODE=ring`, keeping `DSGB10_RING_DIRECT` and `DSGB10_RING_RSBAL` off so neighbours relay to the opposite rank.

To verify that each ring link uses two distinct PCI domains and consistent netdev / RDMA `active_mtu` values across both paths and ends (read-only, advisory):

```bash
python3 scripts/fleet-doctor.py --check-ring                                   # inspect each running rank's fleet file
python3 scripts/fleet-doctor.py --check-ring --ring-fleet ~/fleet.conf --json  # check a shared fleet file before startup
```

List `WORKER`, `WORKER2`, and `WORKER3` in physical ring order in `scripts/local.sh`. The [reference ring](ds41f-4xgx10-switchless/docs/ring.md#the-ring) uses netdev MTU `9000` and RDMA `active_mtu` `4096` (consistent smaller sizes also pass). Missing data (e.g. no `ibv_devinfo`) is reported as `UNKNOWN`; `--json` exposes per-rank endpoints under `nodes[].ring`.

### Three Sparks in a direct triangle (TP=3 K3, no switch)

For three Sparks connected directly with three 200G QSFP56 cables in a full-mesh `K3` triangle (zero switch, zero 2-hop relay — see [`ds41f-3xgx10-switchless/README.md`](ds41f-3xgx10-switchless/README.md)):

```bash
cp ds41f-3xgx10-switchless/fleet/k3-example.conf ~/fleet-tp3.conf
# Edit ~/fleet-tp3.conf for your three Sparks, convert 3-way weights + Engram shards, then:
./start-tp3.sh dry-run           # preview plan (falls back to k3-example.conf if ~/fleet-tp3.conf is absent)
./start-tp3.sh                   # build if needed, check 3 ranks, start K3 + Vision + smoke test
./start-tp3.sh restart           # restart with current settings
./start-tp3.sh status            # check K3 service status
./start-tp3.sh stop [--forget]   # stop Vision + all 3 ranks (optionally clear kept sessions)
./start-tp3.sh forget            # clear kept sessions while stopped
```

What `./start-tp3.sh` handles automatically:

- Defaults `FLEET_FILE` to `~/fleet-tp3.conf` (ignoring a TP=4 `~/fleet.conf` in `scripts/local.sh`) and rejects unedited example placeholders before launch.
- Auto-builds `ds41f-3xgx10-switchless/engine/build/server/dsgb10_rank` and the shared Rust `dsfront` binary if missing or `REBUILD=1`.
- Verifies `kho=off`, `rank{0..2}.dsw`, `engram-l{1,14}-r{0..2}of3.bin`, and `engram_hashmap.bin` across all three nodes.
- Configures the verified K3 defaults (`--max-ctx 1048576 --slots 16 --kv-blocks 32 --session-gib 0.5 --weave-rows 7680 --ring-cap 8 --engram-cache 512 --disk-gib 32 --setenv DSGB10_DRAFT1=4 --setenv DSGB10_COMPACT_SCALES=1`, all overridable via environment variables such as `KV_BLOCKS`, `SLOTS`, `SESSION_GIB`, `WEAVE_ROWS`, `ENGINE_EXTRA_ARGS`), starts/stops Vision when `VISION=1`, and runs the OpenAI/Anthropic/`/metrics` smoke test.

## Using with Claude Code

```bash
export ANTHROPIC_BASE_URL=http://<spark1-lan-ip>:8888
export ANTHROPIC_API_KEY=none
export ANTHROPIC_MODEL=DeepSeek-V4.1-Flash-1214
claude
```

## Validation and optional systemd unit

End-to-end HTTP validation scripts (adapted from Mia's AI Lab's 2x-Spark suite) live in [`tools/validate/`](tools/validate/):

```bash
python3 tools/validate/validate.py http://127.0.0.1:8888 --model DeepSeek-V4.1-Flash-1214
python3 tools/validate/anthropiccheck.py
python3 tools/validate/toolcheck.py
python3 tools/validate/prompt_reuse.py
python3 tools/validate/needle.py
```

For optional boot persistence, copy [`systemd/ds41f-1214.service`](systemd/ds41f-1214.service) to `~/.config/systemd/user/`, set `WorkingDirectory`, and enable it with `systemctl --user enable --now ds41f-1214.service`.

## Configuration

Every default is defined in [`scripts/config.sh`](scripts/config.sh). Exported environment variables override `scripts/local.sh`.

| Variable | Default | Purpose |
|---|---|---|
| `WORKER`, `WORKER2`, `WORKER3` | `spark2`, `spark3`, `spark4` | SSH targets for ranks 1–3 |
| `FLEET_FILE` | `~/fleet.conf` | Fleet topology and per-rank paths |
| `FABRIC_MODE` | `switch` | `switch` (`./start.sh`) or `ring` (`./start-switchless.sh`) |
| `PORT` | `8888` | HTTP listen port (`DSGB10_PROD=1` set automatically for `8888`) |
| `API_KEY_FILE` | `none` | `none` for keyless LAN serving, or path to a `chmod 600` key file |
| `LISTEN_ADDRS` | `auto` | `auto` binds loopback + all non-Docker local IPv4 addresses |
| `DERISKED` | `0` | `0`: [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214); `1`: [`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8`](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8) |
| `MODEL_NAME` | `DeepSeek-V4.1-Flash-1214` | Served model ID (`DeepSeek-V4.1-Flash-1214-DERISKED-FP8` when `DERISKED=1`) |
| `CHECKPOINT_DIR` | `~/models/hf/DeepSeek-V4.1-Flash-1214` | Local HF checkpoint dir (`...-DERISKED-FP8` when `DERISKED=1`) |
| `AUTO_DOWNLOAD` | `1` | `1`: auto-download, convert, and distribute weights if missing |
| `INSTALL_CUDA_135` | `0` | `1` (or `--install-cuda-13-5`): install `cuda-toolkit-13-5` side-by-side on rank 0 via `apt` if missing (leaves GPU driver untouched) |
| `DSGB10_GREEN_CTX` | unset (`0`) | Opt-in CUDA 13.5 Green Contexts (requires Driver `620+` / CUDA UMD `13.5`): `wq` (48-SM balanced HW workqueues) or `sc2ov` (2-SM `sc` L2PF + 48-SM balanced WQs) |
| `MAX_CTX`, `SLOTS`, `BIG_SLOTS` | `1048576`, `16`, `16` | Context window and slot counts (16 × 1M = 16M live KV) |
| `ENGINE_EXTRA_ARGS` | empty | Optional [shared KV pool](ds41f-4xgx10-switchless/docs/engine.md#shared-kv-pool) with `--slice 0 --kv-pool 8388608` for 16 slots sharing 8M positions |
| `MAX_TOKENS` | `262144` | Default and cap for per-request `max_tokens` (`--max-tokens`; prevents `dsfront`'s 32,768 default from silently truncating long thinking replies) |
| `ENCODING` | `1214` | `1214`: 1214 `tokenize_prompt` control-token boundaries (`1017` or `v4.1` legacy) |
| `VISION` | `1` | `1`: enable native ViT + video side-encoder (`0` to disable) |
| `VISION_MAX_IMAGES` | `50` | Max images or extracted video frames per request |
| `VISION_MAX_ROWS`, `VISION_MAX_ROWS_IN_FLIGHT` | `55000`, `55000` | Max vision token rows per request and in-flight on rank 0 |
| `VISION_CACHE_MB` | `1024` | Host-RAM cache of encoded image rows by image sha256, so a repeated image skips the ViT (`0` to disable) |
| `VISION_PYTHON` | `auto` | Python interpreter with PyTorch+CUDA, Pillow, safetensors, and PyAV (`av`) |
| `VISION_HOST`, `VISION_BIND` | empty | Run the vision encoder on another box: an SSH target (e.g. a worker) and a private IPv4 address of that box to listen on (its fabric address). Frees the encoder's memory on rank 0 ([docs/vision.md](ds41f-4xgx10-switchless/docs/vision.md#encoder-on-another-box)) |
| `VISION_REMOTE_PYTHON`, `VISION_REMOTE_DIR` | `VISION_PYTHON`, `dsgb10/vision` | With `VISION_HOST`: the Python on that box, and its staging directory (relative to home) |
| `MEMORY_GUARD` | `1` | `0` turns off `dsfront`'s `MemAvailable` admission guard on rank 0 |
| `MEMORY_GUARD_{WARN,PROTECT,DRAIN,CRITICAL}_MIB` | `4096`, `3072`, `2048`, `1536` | Guard levels; below `PROTECT` image/video requests get 503, below `DRAIN` all new requests do. Must be in order |
| `MEMORY_GUARD_HYSTERESIS_MIB`, `MEMORY_GUARD_RECOVER_S` | `512`, `10` | A level is left only above its threshold plus the hysteresis, held for the recover time |
| `OEA` | `off` | `off` for strictly lossless multi-user MoE; `4,12,9` for opt-in +15–16% c16 tok/s |
| `LOW_POWER_WAITS` | `0` | `1`: the engine's three busy host threads (step wait, ring proxy, Engram reader) wait in WFET between polls instead of spinning: same tokens, ~3 fewer busy cores/rank and cooler CPUs |
| `NON_BOS_GUARD` | `0` | `1` (opt-in, `DSGB10_NON_BOS_GUARD=1`): masks the 22 BOS-spine MoE experts (19 layers in `L15..L37`, `0.143%` of routed experts) for non-BOS tokens while keeping `pos == 0` untouched to prevent short-prompt/low-entropy stutter & collapse on `DeepSeek-V4.1-Flash-1214` (from [`sglang#58929`](https://github.com/sgl-project/sglang/pull/58929)) |
| `THINKING` | `0` | `0`: off unless requested; `1`: on by default |
| `DRY_RUN` | `0` | `1`: print resolved configuration and exit |

### Optional ring settings for long prompts and long completions

If several users submit long text jobs together and the last completion determines batch latency, try this on a configured ring with weights in place:

```bash
VISION=0 ENGINE_EXTRA_ARGS='--weave-ms 8 --weave-rows 2048 --setenv DSGB10_PF_SLICE=6' ./start-switchless.sh
```

This example replaces any existing `ENGINE_EXTRA_ARGS` for one launch. Merge other required flags before starting. To revert, restart with your usual settings. The shorter decode window and larger prefill chunks keep prefill and decode interleaved. The slice mask clears bit 0 of the engine default (7), disabling layer slicing for short exact text reads while retaining the other two bits.

On one four-Spark ring, all requests in each batch arrived together with distinct ~24.7k-token prompts and 1,024 output tokens each. Times below are seconds from batch start to the last stream closing (one batch per setting and concurrency).

| Concurrent streams | Default | Example |
|---:|---:|---:|
| 4 | 46.22 | 32.79 |
| 8 | 98.69 | 63.51 |
| 16 | 197.17 | 120.86 |

At 16 streams, median time to first content fell from 107.95 to 46.19 s, but the **first completed request** took 98.65 s instead of 24.28 s. The longest gap between nonempty streamed content chunks grew from 100 to 309 ms. With only 128 output tokens at the same concurrency, both settings took about 74 s per batch. Keep the defaults if early completions or tighter streaming gaps matter most. Measure on your own workload before adopting these settings.

## Credits

See [`CREDITS.md`](CREDITS.md) and [`NOTICE`](NOTICE) for full authorship and licence notices.

- **Native GB10 engine, kernels, RoCE ring, drafter, and Rust frontend:** authored by Andy Shu ([`@blaesus`](https://github.com/blaesus)) in [`blaesus/dsgx10`](https://github.com/blaesus/dsgx10) (MIT).
- **Multi-user serving, 1M context, wide-step batching, stack4, stack5, and copy drafts:** authored by Pico (Patrick Moorhead, [`@Picom-code`](https://github.com/Picom-code)) in [`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4) (MIT).
- **Model weights, reference code, DSpark drafter, and chat encoding:** authored by DeepSeek ([`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), MIT).
- **Optional `DERISKED=1` FP8 weights:** authored by Blackfrost Research ([`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8`](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8)).
- **Hardware platform and SPEED-Bench / AIPerf tooling:** NVIDIA (DGX Spark / GB10).
- **Integrated upstream pull requests:**
  - [`@ajclark`](https://github.com/ajclark) — PR [`#40`](https://github.com/Picom-code/pico-dgx-ds4/pull/40) (`+inf` Gumbel noise fix in `sample.cu` and `dspark.cu`).
  - [`@grisetio`](https://github.com/grisetio) — PR [`#19`](https://github.com/Picom-code/pico-dgx-ds4/pull/19) (`DSGB10_NORM_EXACT` in 9–16-row batch graphs when `DSGB10_EXACT_SOLO` is set).
  - [`@SvangenStudios`](https://github.com/SvangenStudios) — PR [`#10`](https://github.com/Picom-code/pico-dgx-ds4/pull/10) (RoCE v2 GID lookup by IPv4 address).
  - [`@meanaverage`](https://github.com/meanaverage) and [`@piresbruno`](https://github.com/piresbruno) — PRs [`#39`](https://github.com/Picom-code/pico-dgx-ds4/pull/39) and [`#49`](https://github.com/Picom-code/pico-dgx-ds4/pull/49) (`/metrics` Prometheus and sparkDash counters and timings).
  - [`@mfellner`](https://github.com/mfellner) — PR [`#47`](https://github.com/Picom-code/pico-dgx-ds4/pull/47) (Anthropic Messages API `/v1/messages` and `/v1/messages/count_tokens`).
  - [`@cawilliamson`](https://github.com/cawilliamson) — PR [`#37`](https://github.com/Picom-code/pico-dgx-ds4/pull/37) (Engram `io-wq` workers off the reader's CPU).
  - [`@thkempka`](https://github.com/thkempka) and [`@imadcat`](https://github.com/imadcat) — PRs [`#9`](https://github.com/Picom-code/pico-dgx-ds4/pull/9) and [`#41`](https://github.com/Picom-code/pico-dgx-ds4/pull/41) (prefix reuse for image turns, encoder span-row cache).
  - [`@cryptobandit-builds`](https://github.com/cryptobandit-builds) — PR [`#55`](https://github.com/Picom-code/pico-dgx-ds4/pull/55) (opt-in `--engram-prefault` startup row-cache commit).
  - [`@MiaAI-Lab`](https://github.com/MiaAI-Lab) — PRs [`#4`](https://github.com/Picom-code/pico-dgx-ds4/pull/4), [`#5`](https://github.com/Picom-code/pico-dgx-ds4/pull/5), and [`#6`](https://github.com/Picom-code/pico-dgx-ds4/pull/6) (thinking options, 100-image requests, video input), plus the `DeepSeek-V4.1-Flash-1214` recipe harness (`start.sh`, `start-switchless.sh`, `stop.sh`, `status.sh`, `scripts/`).
- **Validation suite (`tools/validate/`, Apache-2.0):** Eduardo Florencio (`anthropiccheck.py`), Alexbob0 (`end_of_turn.py`), and Mia's AI Lab (`validate.py`, `toolcheck.py`, `prompt_reuse.py`, `prefix_fanout.py`, `needle.py`, `client.py`, `checklib.py`).
- **Published methods implemented in `pico-dgx-ds4` stack4:** DeepSeek's DSpark (arXiv 2607.05147), Carryover Drafting (arXiv 2609.14717), certhead by Nick Harris ([`nickharris808/certhead`](https://github.com/nickharris808/certhead)), CSV-Decode (arXiv 2511.21702), FR-Spec (arXiv 2502.14856), and TVP (arXiv 2611.00588).
- **Clean-room `v1.2` audit reference:** Christopher Owen ([`@christopherowen`](https://github.com/christopherowen)) authored [`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f), whose audit surfaced several (not all) of the `v1.2` reliability, validation, and ops concepts; zero code was copied (see [`CREDITS.md`](CREDITS.md)).
- **Prefill, decode, and collective optimization techniques:** Zbigniew Majewski ([`@knapcio`](https://github.com/knapcio)) authored [`knapcio/ds41-fast`](https://github.com/knapcio/ds41-fast) (MIT, including [`v0.9.0` / `69d3bbe`](https://github.com/knapcio/ds41-fast/commit/69d3bbe)), whose GB10 (`sm_121a`) optimization techniques and benchmarks we adopted and re-implemented for this engine (Direct-MR W2, persisting-L2 chunk sizing, Native-L3 Rank-3 TMA, fused MXFP8 `wo_a`, fused FP8 `attn64` output, wide AllGather copies, integer-key `router_sort4`, TMA phase-mask spill elimination, and boundary-only SWA KV AllGather) (see [`CREDITS.md`](CREDITS.md)).
- **Lossless engine optimizations and bug findings:** Michael ([`@michaeldeblok`](https://github.com/michaeldeblok)) / Bonelli Systems ([`@bonellisystems`](https://github.com/bonellisystems)) authored [`bonellisystems/DeepSeek-V4.1-1214-Flash-Pico-4x-DGX-Spark`](https://github.com/bonellisystems/DeepSeek-V4.1-1214-Flash-Pico-4x-DGX-Spark) (commit [`e40e8ac`](https://github.com/bonellisystems/DeepSeek-V4.1-1214-Flash-Pico-4x-DGX-Spark/commit/e40e8ac051697230a7b258d1dba19fda1d6e40be)), whose strictly lossless optimization techniques and bug findings we adopted and re-implemented from scratch for this engine (dead BF16 `y` store skip, ConnectX-7 extended verbs + negotiated inline writes, packed doorbells, exact `FastDiv`, two-hop host broadcasts, hardware `e2m1x2` dequantization, exact prefill histogram selection, async Engram prefetch, opt-in `COPY_SELF`/`CopySAM`, and bounds guards); zero code was copied (see [`CREDITS.md`](CREDITS.md)).

## Licence

MIT — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
