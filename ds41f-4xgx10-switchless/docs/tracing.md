# 생성 요청 추적

TP4 프런트엔드가 인증을 통과한 OpenAI 및 Anthropic 생성 요청을 OTLP/HTTP protobuf로 전송한다. 엔진은 외부로 연결하지 않는다.

## 설정

서비스 실행 환경에서만 다음 변수를 주입한다. 주소나 인증 값은 소스, 실행 인자, Git 추적 파일에 저장하지 않는다.

- `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`에 경로를 포함한 전체 HTTPS 주소를 지정한다. 값이 없으면 계측을 시작하지 않는다. URL 안의 사용자 정보, 쿼리 문자열, 프래그먼트와 리다이렉트는 허용하지 않는다.
- `OTEL_SERVICE_NAME`과 `OTEL_RESOURCE_ATTRIBUTES`로 서비스 이름과 배포 버전을 구분한다. 인증이 필요한 경우 `OTEL_EXPORTER_OTLP_TRACES_HEADERS`는 비밀 설정에서 주입한다.
- `OTEL_TRACES_SAMPLER`와 `OTEL_TRACES_SAMPLER_ARG`로 샘플링을 제어한다. 예를 들어 `parentbased_traceidratio`와 `0.1`은 부모의 결정을 따르고 새 트레이스는 10% 표본을 뽑는다.
- 중지하려면 `OTEL_SDK_DISABLED=true`를 설정하거나 전송 주소를 제거한다. 변경 사항은 다음 기동부터 반영된다.

SDK의 제한된 배치 큐와 전용 스레드를 사용한다. 전송 시도당 HTTP 제한 시간은 3초다. 수집기가 지연되거나 큐가 차면 일부 span이 유실될 수 있다. 기동 로그는 초기화 여부만 표시하므로 수집기에서도 도착을 확인한다.

## 해석

수신한 `traceparent`에서 상위 요청을 연결한다. 요청 본문, 응답, 토큰 ID, 세션 ID, 오류 원문, 인증 헤더와 baggage는 전송하지 않는다. HTTP 생성 요청의 측정은 엔진 완료 처리까지이며 클라이언트가 마지막 바이트를 읽는 시점은 포함하지 않는다.

- `frontend.prepare`는 요청 수신부터 엔진 제출 직후까지다. 입력 처리, 게이트 대기, 토큰화와 세션 계획을 포함한다.
- `inference.wait_first_token`과 `inference.decode`는 프런트엔드가 관측한 구간이다. `inference.ttft_us`는 입력 처리까지 포함한다.
- `engine.queue_us`, `engine.prefill_us`, `engine.decode_us`는 rank 0의 측정값이다. `scheduler.prefill_wait_us`와 `scheduler.decode_paused_us`는 해당 단계에 이미 포함되어 있다. 구형 엔진에서는 스케줄러 속성이 생략된다.
- `scheduler.prefill_chunks`와 `scheduler.tail_pairs`는 초기 프리필 청크 수와 실제 추가 병합 횟수다. 강제 Engram 쌍은 제외한다.
- `engine.frame_gap_p95_ms`, `engine.frame_gap_p99_ms`는 요청별 엔진 프레임 도착 간격이다. 1ms 단위로 내림하며 255 이상은 마지막 구간에 모은다. 최대치는 `engine.frame_gap_max_us`에 기록한다. 한 프레임은 여러 토큰을 포함할 수 있다.
- `inference.outcome`은 정상 완료, 취소, 제출 전 거절, 엔진 오류를 구분한다. 샘플링과 별개로 기존 전체 요청 집계는 `/metrics`에서 확인할 수 있다.
