# AGENTS.md

이 저장소에서 작업하는 에이전트와 사람을 위한 규칙이다.

## 이 저장소가 무엇인가

- [MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks)의 fork다.
- 4대의 DGX Spark를 switchless ring으로 묶어 DeepSeek-V4.1-Flash-1214를 서빙하는 운영용 사본이다.
- 구성 요소: `ds41f-4xgx10-switchless/engine`(C++/CUDA 엔진 `dsgb10_rank`), `ds41f-4xgx10-switchless/frontend`(Rust 프런트엔드 `dsfront`), `scripts/`와 `start*.sh`(기동·배포).
- 3대 구성(`ds41f-3xgx10-switchless/`, `start-tp3.sh`)과 `altar1-4xgx10-switchless/`는 쓰지 않는다. 건드리지 않는다.

## upstream과의 관계

- upstream은 **받아오기만 한다.** upstream에 PR, 이슈, 코멘트를 올리지 않는다.
- 우리 수정은 최소로 유지한다. upstream이 같은 문제를 고치면 우리 커밋을 빼고 upstream 것을 쓴다.
- 우리 수정 목록은 `README.md`의 "이 fork에 대하여" 표가 기준이다. 수정을 추가·제거하면 그 표도 같이 고친다.

## 브랜치

- `main`: upstream 최신 릴리스 + 우리 수정. 서빙 중인 빌드와 같은 내용이어야 한다.
- `ops/v<버전>-dsml`: 해당 upstream 버전 위에 수정을 얹은 작업 브랜치. 검증이 끝나면 `main`을 여기에 맞춘다.
- upstream 새 릴리스 위에 다시 얹으므로 `main`은 force push될 수 있다. `--force-with-lease`를 쓴다.

## upstream 새 릴리스를 받는 절차

1. `git fetch`로 upstream `main`을 받고, 우리가 쓰는 4대 구성에 해당하는 변경인지 `CHANGELOG.md`와 `git diff --stat`으로 확인한다. 해당 사항이 없으면 올리지 않아도 된다.
2. 서빙 중인 디렉터리와 **별도 디렉터리**에 새 릴리스를 받는다. 서빙 중인 작업 트리에서 직접 rebase하지 않는다.
3. 새 릴리스 위에 우리 커밋을 `git cherry-pick`으로 얹는다. 충돌이 나면 upstream 코드를 기준으로 우리 변경을 다시 적용한다.
4. upstream이 같은 문제를 이미 고쳤는지 확인하고, 고쳤으면 그 커밋은 얹지 않는다.
5. 아래 "빌드와 테스트"를 통과시킨다.
6. 재기동하고 "배포 후 확인"을 수행한다. 문제가 있으면 이전 디렉터리에서 다시 기동해 롤백한다.
7. 문제가 없으면 작업 브랜치와 `main`을 push하고 README의 기준 버전과 커밋 표를 갱신한다.

## 빌드와 테스트

프런트엔드:

```bash
cd ds41f-4xgx10-switchless/frontend
cargo test            # 변경 후 항상 실행
cargo build --release
```

- `src/session.rs`의 일부 테스트는 `TOKENIZER` 상수 경로에 토크나이저 파일이 없으면 **아무것도 검사하지 않고 통과한다.** 세션 매칭을 고쳤다면 그 상수를 실제 `tokenizer.json` 경로로 잠깐 바꿔 한 번 더 돌리고, 바꾼 것은 커밋하지 않는다.
- 새 테스트는 가능하면 모델 파일 없이 도는 형태로 쓴다(`session.rs`의 `byte_tokenizer()` 참고).

엔진:

```bash
cmake -S ds41f-4xgx10-switchless/engine -B ds41f-4xgx10-switchless/engine/build -DDSGB10_RANKS=4
cmake --build ds41f-4xgx10-switchless/engine/build -j2
```

- 빌드는 서빙 중인 노드에서 돌기 때문에 `nice`와 낮은 `-j`로 실행한다.

## 설정

- 노드 주소, 포트, 경로 등 환경별 값은 `scripts/local.sh`에 둔다. 이 파일은 gitignore 대상이며 **커밋하지 않는다.** 형식은 `scripts/local.sh.example`, 전체 설정과 기본값은 `scripts/config.sh`를 본다.
- 설정을 바꾸기 전에 `local.sh`를 백업하고, `DRY_RUN=1 ./start-switchless.sh restart`로 엔진 인자가 의도대로 나오는지 먼저 확인한다.
- 메모리가 가장 빠듯한 rank가 session store 크기를 정한다. `PREFILL_ROWS`, `SESSION_MARGIN_GIB`, `ENGINE_EXTRA_ARGS`(`--engram-cache-mib` 등)를 바꾸면 기동 로그의 `session store:` 줄을 반드시 확인한다. `0.00 GiB`면 같은 대화도 매번 전체를 다시 prefill한다.

## 배포

```bash
./start-switchless.sh restart   # 빌드 → 설치 → 엔진·프런트엔드 재기동 → smoke test
./stop.sh
./status.sh
```

- 재기동은 서비스가 약 1분 끊기고 실행 중인 요청이 끊긴다. **사용자 승인 없이 재기동하지 않는다.**
- 재기동 전에 `/metrics`의 `tensorfold:requests_running`으로 실행 중인 요청을 확인한다.

## 배포 후 확인

- `/health`가 200이고 기동 스크립트의 smoke test가 통과했는가.
- 서비스 로그(`rank.0.log`, `front.log`, `service.log`)에 `watchdog`, `posted gap`, `Traceback`, `CUDA error`가 없는가.
- `rank.0.log`의 `session store:` 줄이 0이 아닌가. `no room for ... session state`가 반복되지 않는가.
- 같은 프롬프트를 두 번 보냈을 때 두 번째 응답의 `usage.prompt_tokens_details.cached_tokens`가 프롬프트 대부분을 덮는가.
- 고친 문제를 실제 요청으로 재현해 본다. 테스트 통과만으로 끝내지 않는다.

## 성능을 볼 때 주의할 점

- 로그 한두 건이나 한 번의 실행으로 "빨라졌다/느려졌다"를 말하지 않는다. 같은 조건에서 여러 번 재고, 재지 못했으면 재지 못했다고 쓴다.
- 클라이언트가 보는 tok/s는 prefill 시간을 포함한다. 디코드 속도는 `rank.0.log`의 요청별 줄(`N tokens in M ms`)로 본다.
- 디코드 속도는 출력 내용에 따라 크게 달라진다(긴 추론은 느리고 짧은 tool call은 빠르다). 버전 비교에는 같은 프롬프트를 쓴다.
- 갑자기 느려졌다면 먼저 `front.log`의 `plan:` 줄에서 큰 프롬프트가 `cached 0`으로 반복되는지 본다. 원인은 대개 엔진이 아니라 캐시가 맞지 않는 요청이다.

## 커밋

- upstream과 같은 형식의 영어 메시지를 쓴다: `fix(frontend): ...`, `docs: ...`.
- 한 커밋에는 한 가지 수정만 담는다. upstream 새 버전 위에 하나씩 다시 얹을 수 있어야 한다.
- 로그 파일(`*.log`), `scripts/local.sh`, 키, 대화 내용이 담긴 파일은 커밋하지 않는다. 이 저장소는 공개 저장소다. 내부 호스트명, IP, 사용자 요청 내용을 문서나 커밋 메시지에 쓰지 않는다.
