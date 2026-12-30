# Changelog

Detailed upstream engine history is preserved in [`CHANGES.md`](CHANGES.md).

## v1.10 (2026-12-30)

- **Strictly lossless TP=8 & TP=4 `v19–v24` prefill, prompt-packing, and decode optimizations (`73fb1d4`..`84fbfc6`):**
  - **Cold prompt packing & small-M prefill (TP=8 & TP=4):** Added 4-way cold prompt packing (`PF_PACK4`) with pre-drain early emit, batched pack head (`PF_PACK_HEAD`), phase-batched prefill accept (`PF_ACCEPT_BATCH`), paired short prefill (`M <= 127` with exact `pair_toa`), TOA `alltoall` (`M <= 512`), `m16` small-M MoE kernels (`k_moe_up_p_m16`/`k_moe_down_g_m16`), 2-aligned `q_rows`, merged FFN AllGather, fused FP32→BF16 Reduce-Scatter, and contiguous accept coalescing (`PF_SMALL_OPT`).
  - **Medium & long prefill scaling:** Ungated paired 2-chunk prefill (`DSGB10_PF_PAIRED=1`), ragged `AB_FFN` (`DSGB10_PF_AB_RAGGED=1`), `AB_2K` down to `M >= 2048`, 2K MoE unfuse, and overlapped Engram RDMA pre-AllGather behind `up2x` (`+17–20%` TP=8 cold prefill: `64K` `20.2K tok/s`, `195K` `20.5K tok/s`).
  - **Decode & speculative scheduling:** Added unfused `wq_b`/gate for `R >= 5` (`UNFUSED_R5`), `M=1` `up_jobs=9`, packetized Markov drafting (`DSGB10_MARKOV_PKT=1`), gated `poll_mesh`, `S=1..4` step-cost refits (`v19`/`v20`/`v23`), TP=8 `C=1..4` L2PF `c0`/`c1` plans, `8192 B` single-rail threshold, and refit TP=8 P95 Gumbel MLP (`DSGB10_TP8_GUMBEL_V20`). All applicable wins ported to TP=4 (`84fbfc6`) with 0-bit greedy parity.
- **CUDA 13.5 seamless integration & opt-in installer (`CMakeLists.txt`, `start.sh`, `start-tp8.sh`, `start-switchless.sh`, `scripts/common.sh`, `scripts/config.sh`):**
  - Auto-prefers `/usr/local/cuda-13.5/bin/nvcc` when present (falling back cleanly to `/usr/local/cuda` or `/usr/local/cuda-13.0`), automatically resets stale non-13.5 CMake caches in `ensure_built()`, and adds opt-in `--install-cuda-13-5` / `INSTALL_CUDA_135=1` (default `0`, zero-change unless passed) to install `cuda-toolkit-13-5` side-by-side on rank 0 via `apt --no-install-recommends` without modifying the NVIDIA GPU driver. Workers need no toolkit update because `dsgb10_rank` statically links `libcudart_static.a`.
  - Fixed `cuTensorMapEncodeTiled` driver entry-point version query in `engine/kernels/prefill.cu` to `min(driver_version, CUDART_VERSION)` (fallback `12000u`) for full CUDA 13.x Minor Version Compatibility on Driver `580+`.
  - Exhaustively verified `sm_121a` `expf` on CUDA 13.5 (`13.5.79`) across all `2,139,095,041` nonpositive finite FP32 inputs (`0` failures) and added `CUDART_VERSION == 13050` to `kVerifiedExpfToolkit` (`engine/model/v17_flags.h`).
- **Strictly lossless CUDA 13.5 `sm_121a` kernel & register optimizations (`moe.cu`, `prefill.cu`, `common.cuh`, `dspark.cu`, `model.cu`, `mhc.cu`, `indexer.cu`):**
  - Added `mma_e4m3_e4m3_bid<BID_A, BID_B>`, vectorized `e2m1x8_expand` + 16-bit `sfa` in `moe.cu`, upgraded `k_moe_up_96x192` `setmaxnreg` to `32/160` (`STACK: 24..32 -> 0`), unrolled `BM <= 64` K-loops by `STAGES` in `k_gemm_fp8`/`k_gemm16`, added `__launch_bounds__` (`STACK:0`) to `k_moe_down_g_m16`/`k_moe_up_p_m16`/`hc_partial_kernel`, split `score_kernel_r1` (`REG 48 -> 40`), warp-parallelized `cf_mlp_kernel`/`cf_mlp_batch_kernel` (`STACK: 88 -> 0`, 0-bit exact), vectorized all 5 FP8 Markov loops with `e4m3x2_to_f2` (`STACK: 8 -> 0`), and upgraded `gemv_fp4w_f32`/`gemv_fp8w_f32` warp tiles (`wk=8`).
  - Measured strictly lossless (`8/8` oracle `max_lp_diff = 0.0`, `57/57` decode hashes) gains at uniform clocks vs CUDA 13.0: **+2.5% to +4.8% cold prefill**, **-26.3% warm prefill**, and **+0.14% to +1.10% decode** across 8/8 cases.
- **CUDA 13.5 runtime & Driver `620+` features (`engine/model/state.cu`, `engine/model/model.cu`, `engine/model/impl.h`):**
  - **Batched D2D session copies (`cudaMemcpyBatchAsync`, ON by default on CUDA 13.0+ drivers):** Collapsed 96–500+ individual `cudaMemcpyAsync` calls in `state_save`/`state_load`/`state_snap`/`state_restore`/`state_snap_end`/`state_restore_end` into a single `cudaMemcpyBatchAsync` submission (`D2DBatch`) with clean fallback on older drivers.
  - **Opt-in CUDA 13.5 Green Contexts (`DSGB10_GREEN_CTX=wq|sc2ov`, default off; requires Driver `620+` / CUDA UMD `13.5`):** Supports balanced non-overlapping hardware workqueues across `st`/`sa`/`sb`/`sc` (`wq`, all 48 SMs on every stream) and 2-SM L2-prefetch isolation (`sc2ov`) captured cleanly inside conditional CUDA graphs (`+1.0–1.1%` 16K cold prefill, `-0.33..-0.56 ms` at `R=16`).
- **Merged PRs, memory efficiency, & reliability fixes (`#66`..`#77`, `2e698ac`):**
  - **Unified VMM memory & peer-loss recovery (PR `#70`, `@christopherowen`):** Made engine KV memory follow actual use via unified VMM live-KV + session-store pooling, freed temporary weight groups, added `mallopt` `dsfront` arena release (~16 GiB/rank more free memory) + `memwatch.h`, and added automatic service recovery after a lost Spark (`ring.cpp`, `service.sh`).
  - **Vision, K3 memory, & exact sampling (PRs `#71`, `#72`, `#75`, `@aleka07`):** Skipped re-encoding and re-transferring prefix-cached images (`FLAG_IMAGES_SPARSE`) across TP=4 and K3, added exact 192-bit full-vocab sampling recovery for TP=3 uneven shards, and reclaimed ~2.0 GiB/rank on K3 with GB10 `MemAvailable` gating.
  - **Admission control, supervisor lock, metrics, & build fixes:** Added opt-in `DSGB10_SERIAL_REQ` serial request admission with FIFO fairness regression test (PR `#73`, `@Stellargibbon`), fixed dead-supervisor `service.sh restart` ring-lock release and exported memory-guard transitions/counters on `/metrics` (PRs `#76`, `#77`, `@coderb`), fixed `ensure_built` to build `dsw_load` and added `numpy` to vision interpreter checks/docs (PRs `#68`, `#69`, `@bpamiri`), pinned `DERISKED=1` to Blackfrost v2 `492de513` (PR `#66`, `@x1ee7`), and fixed `start-tp3.sh` `cfmlp_cml.bin` copy + fd-9 close + Warp 0 guard in `k_allreduce_hc_wide` (`2e698ac`).
- **Verification:** TP=4 & TP=8 builds clean (0 warnings); `peers_model`, `spec_batch_test`, `sample_exact_test`, `test_pattn mhcrows`, `tests/test_ensure_built.py` (9/9), and all 5 live HTTP validation suites (`validate.py`, `toolcheck.py`, `anthropiccheck.py`, `prompt_reuse.py`, `needle.py` 195K CORRECT) passed on 4× DGX Spark running Driver `620.85.02` + CUDA `13.5`.

## v1.9.1 (2026-12-24)

- **Fix vision side-encoder CUDA OOM on unified-memory GB10 (`start.sh`, `start-tp3.sh`, `scripts/common.sh`):**
  - Start and warm `vision_encoder.py` **before** `dsgb10_rank` claims ~107 GiB/rank of unified memory (and on `restart`, stop the engine first before launching vision). Previously, launching vision after the engine left `zone Normal` fragmented with zero order-9+ (≥2 MiB) contiguous pages under `vm.compaction_proactiveness=0`, causing NVRM `kgrctxAllocMainCtxBuffer` to fail with `NV_ERR_NO_MEMORY` (`CUDA error: out of memory`) during CUDA context creation even with 5–6 GiB `MemAvailable`.
  - Upgraded vision startup readiness checks (`start_vision_encoder` / `start_remote_vision_encoder`) from a bare TCP connect (which returned before `warm()` ran) to the `{"ping": true}` RPC (`_vision_ping`), guaranteeing CUDA context creation and weight loading finish before `dsgb10_rank` starts, and warning if `warm-up failed` is logged.
  - Added `vision_is_running()` so idempotent `./start.sh` / `./start-tp3.sh` calls on an already-serving cluster leave a healthy vision sidecar running instead of restarting it against fragmented memory.
- **Classify CUDA / GPU vision encoder failures as HTTP 503 instead of HTTP 400 (`vision_encoder.py`, `frontend/src/vision.rs`):**
  - Tag CUDA/GPU runtime exceptions (`torch.AcceleratorError`, `torch.cuda.OutOfMemoryError`, `CUDA error` / `cudaErrorMemoryAllocation`) with `"code": "encoder_error"` in `vision_encoder.py`, and map both `"code": "encoder_error"` and legacy CUDA OOM messages in `dsfront` (`vision.rs`) to `"image encoder: ..."` (`HTTP 503 server_error`) instead of `"cannot read the image: ..."` (`HTTP 400`).
  - Verified with `test_vision_hardening.py` (6/6), `test_start_sequence.py` (13/13, 192 universe points), and `cargo test` (89/89).

## v1.9 (2026-12-23)

- **Strictly lossless (0-ULP) TP=3 K3 prefill & decode acceleration (`ds41f-3xgx10-switchless/`, `start-tp3.sh`):**
  - **Paired 2-chunk encoder prefill (`DSGB10_PF_PAIRED=1`) & ragged `AB_FFN`:** Ported paired 2-chunk W1/W3 prefill (up to `32,640` rows at `PREFILL_ROWS=16320`, reading all 384 routed W1/W3 experts once across 2 chunks with separate L2-hot Direct-MR W2 per chunk), ragged `AB_FFN`, `SwaGather` boundary-only SWA KV AllGather (`AgSeg::out_stride`), `kSlots = 6` / `kDmrDepth = 3` pipelined Direct-MR bands, 64-key FP4 `sparse_attn_p64`, persistent 48-CTA `R=16` L2-hot `hc_boundary_p` + `skip_x_write`, 1024-thread 4×-unrolled rank-order `k_rs_finish_bf16_all` (`DSGB10_PF_DMR_RSB=1`, `DSGB10_PF_L2_MISS_NORM=2`, DMR L2 discard), and TP=3-aware `engram_partial_all`.
  - **Lossless multi-stream decode kernels:** Ported single-wave 46-CTA `k_moe_down_rg_compact64` (`DSGB10_DOWN_RG64=1`, `DSGB10_DRAFT_RG64=1`) with 12-bit packed scale flags for TP=3 (`kP2=12`, `99,024 B <= 101,376 B` smem) for `M = 33..64`, plus `gemv_fp8_r16_mt2` + `DSGB10_TARGET_MT2=227` for `wq_b` and `wo_b` across `R = 9..32`.
  - **`start-tp3.sh` fixes & production defaults:** Fixed `--engram-cache` → `--engram-cache-mib` and `RING_CAP=8` (bytes) → `16777216` (16 MiB); enabled `PREFILL_ROWS=16320`, `WEAVE_ROWS=8160`, `DSGB10_WIDE=64`, `DSGB10_WIDE_SH=1`, `DSGB10_WIDE_AR=2`, `--draft-head4`, `--draft-markov8`, `DSGB10_HEAD4_C1=1`, `DSGB10_CF_MLP`, `DSGB10_CERT=1`, `DSGB10_TOP2`, `DSGB10_COPY=1`, `DSGB10_GSAMPLE=2`, `DSGB10_L2PF`, `DSGB10_PF_TUNE=hc,small,down=2560`, and `SPARK_ATTIC=1`.
  - **Switched & switchless TP=3 support:** Added `ds41f-3xgx10-switchless/fleet/k3-switch-example.conf` for standard 200G ConnectX-7 RoCE switch fabrics alongside the switchless 3-cable triangle template (`k3-example.conf`).
  - **Measured TP=3 K3 performance (`3× DGX Spark`, CUDA 13.0, `OEA=off`, 0-ULP lossless):**
    - Cold prefill: **8K `10,477`**, **16K `11,433`** (+64%), **32K `11,846`**, **64K `12,153`** (+80–180%), **128K `12,199`**, **256K `11,951 tok/s`**.
    - Decode (512 tok, Prose, `T=1.0`, thinking on): **×1 `66.2`** (`125.3 tok/s` Code `thinking=off`), **×2 `91.9`** (`51.0/str`), **×4 `123.0`** (`32.5/str`), **×8 `174.4`** (`24.0/str`), **×16 `224.7 tok/s`** (`16.3/str`).
  - **Verification:** 0-ULP cold prefill & `C=1` vs `C=16` greedy decode parity, 13/13 K3 CTests, `test_pattn` (`0` failing checks), `k3_dmr_test`, and 14/14 concurrent mixed live stress test passed with `0` restarts.
  - **Credits:** Updated `README.md`, `CREDITS.md`, and `ds41f-3xgx10-switchless/README.md` with full attribution to `@aleka07`, Zbigniew Majewski (`@knapcio` / `knapcio/ds41-fast`), Michael (`@michaeldeblok` / Bonelli Systems), Bertholomus (`@bertholomus` / `spark-attic`), Andy Shu (`@blaesus`), and Pico (`@Picom-code`).

## v1.8 (2026-12-23)

- **Strictly lossless (0-ULP) TP=4 prefill acceleration (`3771474`):**
  - **Paired 2-chunk encoder prefill (`DSGB10_PF_PAIRED=1`):** Halves MoE W1/W3 weight reads across 2×16K chunks, hides `ag(B1)` behind `sh_w1w3(C0)`, overlaps `sh_w2(C0) + sh(C1)` and `L01`/`L14` Engram `wait_seq + allgather` on the comm stream behind joint `up2x`, isolates C0/C1 `topk`/`tok_h`/Engram dedup buffers, and prevents `prefill_lookup()` from overwriting in-flight paired Engram sets.
  - **Direct-MR Reduce-Scatter & L2 persistence:** Upgraded `k_rs_finish_bf16_all` to 1,024 threads with 4×-unrolled rank-order FP32 fold, defaulted `DSGB10_PF_L2_MISS_NORM=2` (`hitRatio=1.0`, `Normal` miss policy), and updated TP=4 defaults to `PREFILL_ROWS=16384` + `DSGB10_PF_DMR_RSB=1`.
  - **64-key FP4 `sparse_attn_p64`, persistent L2-hot mHC (`DSGB10_PF_MHC_PERS=1`), `HIST=0` + `batch=96` indexer (`DSGB10_PF_IDX_HIST=0`), fused Engram partial combine, and ragged `grouped_pq` WO fix.**
  - **Measured sparkDash TP=4 performance (Prose / Prefill):**
    - Prefill: **4K `14,290.7`** (`406 ms`), **8K `15,136.6`** (`661 ms`), **16K `14,585.1`** (`1.24 s`), **32K `14,920.5`** (`2.32 s`), **64K `12,960.5`** (`5.18 s`), **128K `12,992.9`** (`10.21 s`), **256K `12,822.7 tok/s`** (`20.56 s`).
    - Decode (Prose, `T=1.0`, thinking on): **×1 `92.9`**, **×2 `129.6`** (`66.5/str`), **×4 `174.4`** (`46.4/str`), **×8 `228.8`** (`31.5/str`), **×16 `286.6 tok/s`** (`20.3/str`).
- **Unified-memory GB10 gating fix (`94b1937`):**
  - Uses `MemAvailable` via `effective_device_free()` on unified-memory GB10 for `PF_TOA` and session-store gating so Linux page cache does not falsely starve `PF_TOA` or the session store.
- **Vision, frontend, & ops ports from 2× Spark (`12ff4b8`):**
  - Vision encoder `pread`/streaming load, `POSIX_FADV_DONTNEED`, adaptive token cap (`VISION_ADAPTIVE_TOKENS`), idle unload (`VISION_IDLE_UNLOAD_S`), malloc arena tuning (`VISION_MALLOC_TUNING`), and startup health ping.
  - Prefix-preserving `tool_choice=none`, nested/unspaced/orphan DSML tool parsing, `408` request body timeout (`BODY_TIMEOUT_S`), RAM-only `SESSION_DISK=0` privacy mode, and configurable server default `TEMPERATURE` / `TOP_P`.

## v1.7 (2026-12-23)

- **Multi-topology cluster support (TP=8 & TP=3):**
  - Added native 8-Spark switched TP=8 engine (`DSGB10_RANKS=8`, dual-rail switch mesh, `start-tp8.sh`, 16 full slots, RAM-preloaded Engram shards, rank-sized Direct-MR W2, TMA `PF_UP96`, `AB_FFN`/`AB_WOB3` overlap, and automatic TP=4/TP=8 detection in `stop.sh`).
  - Added native 3-Spark full-mesh TP=3 engine under `ds41f-3xgx10-switchless/` (PR #44, `@aleka07`).
- **Strictly lossless performance (TP=8 & TP=4 v16–v19 + `ds41-fast` v0.9.0 ports):**
  - TP=8 & TP=4 lossless optimizations: generalized fused RS, wide AR race fix, exact sampling recovery, packed-288 / compact56 / unified compact64 W2 (`Target+DraftTop3`) + `Rb=64` refit, CED A2A, small-M `up9` & local `WO_B`, TOA transpose, L39 compaction, DMR all-band L2 discard, P95 Gumbel MLP, `m16` small-M MoE, `PF_AB_4K` + `WO_K0=1` + `DMR_RSB=4`, ragged `AB`/`SWA`, sort4 384-expert router, and 4-vector ring staging pipeline.
  - Strictly lossless Phase 1/2 engine wins: pipelined 2-hop host broadcasts, inline RC verbs with thread-domain proxy chains, exact E2M1 half-pair sparse attention decode, fused long-prefill scans, solo Engram prefetching, opt-in per-session self-copy, and dead BF16 attention store skipping.
- **Reliability, Direct-MR, Vision, & frontend fixes:**
  - Restored 3-band Direct-MR prefill with 6 ring slots (`kSlots = 6 >= 2 * kDmrDepth`), explicit NIC CQE completion tracking, and `peers_model` verification, fixing the 120 s step-watchdog hangs across TP=4 and TP=8.
  - Fixed `pending_replay_serial_` CED replay livelock (PR #57), `whole()` concurrent-image prefill slowdown (PR #53), odd local-pair `Session::clo` rewinds (PR #48), and scaled CED `weave::slice_end()` boundaries (PR #47).
  - Fixed cold-vs-warm prefill divergence under `DSGB10_REUSE_EXACT >= 2` by defaulting `DSGB10_PF_WOA_FP8` off and hashing both flags into `run_id()` (Issue #42).
  - Added `Session::img_spans` image-prefix hash clamping & `DSGB10S2` restart persistence (upstream PR #52), `state_unspill()` page-for-snapshot exchange under memory pressure (upstream PR #21), remote `VISION_HOST` SSH detach fix (Issue #41), and Vision encoder startup warm-up + listen queue 64 (PR #18, Issue #33).
  - Fixed `LoopGuard` false tool-call aborts and raw DSML leaks (`check_in_tool()` + explicit error on incomplete tool abort, upstream Issue #35), added omitted `string=` DSML parameter inference, and attached trailing `<system-reminder>` blocks to `tool_result` on Anthropic `/v1/messages` (PR #22).
- **Opt-in memory, power, scheduling, & tooling features:**
  - Added opt-in `DSGB10_PF_SCRATCH=1` prefill `ScratchArena` (~1.37 GiB/rank saved, PR #46), opt-in `--kv-pool` shared KV reservations (PR #51), opt-in `LOW_POWER_WAITS=1` WFET host waits (PR #26), opt-in `DSGB10_WHOLE_EXACT_ROWS` (PR #59), and opt-in `DSGB10_FQ_RENORM` (PR #23).
  - Added host-only `dsw_patch` overlay tool + test suite (upstream PR #60), `model.safetensors.index.json` `weight_map` overlay support (upstream PR #58), per-rank `RANK<r>_NEXT_DEV`/`PREV_DEV` RDMA overrides (upstream PR #57), `fleet-doctor.py` subshell `local.sh` worker resolution (PR #31), and ring scheduling docs (PR #58).

## v1.6 (2026-12-18)

- **Lossless multi-concurrency decode speed, TTFT reduction, & `C=16` streaming smoothness (`0a1a656`..`e6f8d01`, 5 unattended rounds):**
  - **Decode kernels & collectives:** Added `gemv_fp8_r16_mt2` and expanded `DSGB10_TARGET_MT2` from `3` to `227` (`wq_b`/`wo_b` `9..16` and exact wide `wq_b` `17..32`), appended `c3` wide collective post-arrival L2 prefetch (`p4=16, q4=gate`) in `scripts/common.sh`, added SM-balanced `T=7` compact MoE down kernels (`DSGB10_DOWN_GEOM=1,1,1`, `grid=46`, `STACK:0`, eliminating pre-existing `STACK:24/32` spill on `k_moe_down_compact<16,4,true,6>`), and added 40-CTA warp-striped fused FFN RS+AG+HC collective (`DSGB10_AR_FUSE_RS=2` default, `STACK:0`, with `3/10/11` kept opt-in).
  - **Short-context decode attention & indexer elision (`DSGB10_ATTN_ELIDE=127`):** Added compile-time `<kRowBound, kShort>` `index_dense_kernel` + `empty_target_split` in `sparse_attn.cu`, plus upstream `ix_wqb`/`ix_wproj` elision and `Queue2` L2PF filtering (`STACK:0`).
  - **Two-session segmented cold exact prefill (`DSGB10_PF_SEGMENT=2`):** Coalesces pairs of queued cold short prompts into one exact prefill slice with per-segment Engram hashing, KV/compressor/sparse attention/ring writeback, second BOS routing bias at `g=M0`, sequential terminal head sampling, packed DSpark `accept`, deadline-gated 10L/5L slicing, and full cancellation/shutdown drain protection.
  - **Ramp-up efficiency & deadline-gated verified publish:** Suppressed unusable outgoing DSpark proposals during 1-step high-`S` ramp turns (`DSGB10_RAMP_SKIP_DRAFT=2`), added transport-only early token publication after target verification completes ahead of trailing work (`DSGB10_VERIFIED_PUBLISH=2`, `T=97 ms`, with mid-flight cancellation reconciliation), and added a 52-byte 4-rank `RankConfig` startup handshake in `main.cpp` to reject mismatched cross-rank runtime flags.
  - **Hygiene & diagnostics:** Guarded prefill deadline slack arithmetic against unsigned underflow/truncation, added opt-in rank-0 `DSGB10_GAP_TRACE` (`SLICE_TRACE`/`GAP_TRACE`) and `DSGB10_SSE_ZERO_TRACE` (both default off).
  - **Measured decode (`v1.5.2` → `v1.6`, full production `bench_v11.py --suites ALL`, aggregate tok/s):**
    - **`T=1.0` thinking prose:** `C=1` `83.5 → 84.6` (`+1.3%`), `C=4` `152.8 → 160.8` (`+5.2%`), `C=8` `190.5 → 205.9` (`+8.1%`), `C=16` `229.1 → 243.9` (`+6.5%`).
    - **Code:** `C=1` `101.3 → 102.3` (`+1.0%`), `C=4` (`p95`) `178.6 → 187.8` (`+5.1%`), `C=4` (`T=1.0`) `179.1 → 188.0` (`+5.0%`), `C=8` (`p95`) `202.5 → 219.5` (`+8.4%`), `C=16` (`p95`) `236.0 → 255.7` (`+8.3%`).
    - **Prose & mixed:** `C=1` (`T=1.0`) `83.4 → 85.9` (`+2.9%`), `C=8` (`p95`) `184.4 → 197.9` (`+7.3%`), `C=16` (`p95`) `223.8 → 246.3` (`+10.1%`), mixed `C=4 + 16K` `94.9 → 97.7` (`+2.9%`); 64K cold prefill intact (`14,339 → 14,213` raw tok/s, `-0.9%`).
  - **Measured TTFT & smoothness (`0` `>100 ms` gaps through `C=8`, staggered `C=4`, and mixed `C=4 + 16K`):** Combined `C=16` `>100 ms` gaps dropped **`667 → 95` (`-85.8%`)** — prose `161 → 9` (`-94.4%`, `p99 98.0 ms`), code `163 → 26` (`-84.0%`, `p99 99.3 ms`, `max 102.3 ms`), `T=1.0` thinking `343 → 60` (`-82.5%`, `max 108.0 ms`). `C=16` max TTFT fell to **`3,895 ms`** prose (`-1,275 ms` vs `5,170 ms` in `v1.5.2`), **`3,899 ms`** code (`-1,073 ms` vs `v14`), **`4,384 ms`** `T=1.0` thinking (`-943 ms` vs `v14`); `C=8` `T=1.0` thinking max TTFT `2,367 → 1,507 ms`; mixed 16K cold prefill TTFT `9,374 → 8,958 ms`.
  - **Validation:** `122/122` full-suite exact hashes (`378/378` in final 3× counterbalanced A/B), `8/8` `concurrent == solo`, `validate.py`, `toolcheck.py`, `anthropiccheck.py`, `needle.py` (195K CORRECT), `logprobs.py`, and `smoothness.py` (Steady `C=4` `p95=36.5 / p99=51.2 / max=61.2 ms`; Mixed `C=4 + 20K + 3×3.5K` `p95=85.7 / p99=88.1 / max=91.6 ms`, `0 >100`) all PASS.

## v1.5.2 (2026-12-17)

- **Prevent `0.00 GiB` session store on tight 4× GB10 clusters:**
  - Raised `DSGB10_PF_TOA` (token-owner 64-head attention, `~1.44 GiB`/rank) minimum free-memory guard in `engine/model/prefill.cu` from `6.5 GiB` to `10.0 GiB` (logging when skipped) so it no longer starves the session store on clusters without `spark-attic`.
  - Lowered default `SESSION_MARGIN_GIB` in `scripts/common.sh` from `6`/`4` GiB to `4`/`2` GiB (`VISION=1`/`0`), and added automatic margin relaxation in `engine/server/main.cpp` down toward a `2.0 GiB` floor whenever the session store would fall below `1.0 GiB` (plus an explicit `WARN` if `0.00 GiB` remains).
- **`fleet-doctor.py` env-mismatch fix:** Excluded rank-0-only `DSGB10_MEMORY_GUARD*` variables when hashing `DSGB10_*` numerical env across ranks so `v1.5.1+` no longer reports a false `2 distinct` mismatch.

## v1.5.1 (2026-12-17)

- **Raised default `MAX_TOKENS` to `262144`:** Exposed `MAX_TOKENS` in `scripts/config.sh` (passed as `--max-tokens` to `dsfront`) so long thinking replies are no longer silently clamped to `dsfront`'s built-in `32768` cap.
- **Opt-in non-BOS MoE router guard (`NON_BOS_GUARD=1` / `DSGB10_NON_BOS_GUARD=1`, off by default):** Precomputes masked `gate_bias_non_bos` (and `gate_bias_vl_non_bos`) at load time on the 19 guarded layers (`L15, L16, L18, L20–L31, L33–L35, L37`; 22 experts total, `-10000.0` bias penalty, `L36 E370` excluded) to prevent short-prompt and low-entropy output stutter/collapse on `DeepSeek-V4.1-Flash-1214` while keeping `pos == 0` (BOS) bitwise untouched across prefill and decode/verify CUDA graphs. Hashed into `run_id()` only when enabled so existing kept KV caches remain valid when off. Based on [`sgl-project/sglang#58929`](https://github.com/sgl-project/sglang/pull/58929) by `@yudian0504`.
- **Vision encoder on another box (`VISION_HOST`):** `VISION_HOST` + `VISION_BIND` (+ `VISION_REMOTE_PYTHON`, `VISION_REMOTE_DIR`) run the vision/video side-encoder on a worker instead of rank 0, freeing its ~1 GiB GPU memory, image cache and RSS on the box `dsfront`'s memory guard measures. `start.sh` validates the bind address (private IPv4 that belongs to the host) and the remote Python, stages a vision-only checkpoint copy with the new dependency-free [`tools/vision/stage_vision_weights.py`](ds41f-4xgx10-switchless/tools/vision/stage_vision_weights.py) (copied once, re-copied only when the checkpoint changes), and passes `--vision-addr` to `dsfront`; `stop.sh` and `status.sh` follow the remote encoder. Default (empty) keeps today's behaviour.
- **Configurable memory guard:** `DSGB10_MEMORY_GUARD_{WARN,PROTECT,DRAIN,CRITICAL,HYSTERESIS}_MIB` and `DSGB10_MEMORY_GUARD_RECOVER_S` (set through `MEMORY_GUARD_*` in `scripts/local.sh`) override the 4096/3072/2048/1536/512 MiB and 10 s defaults. Values are validated as a set (critical < drain < protect < warn); a bad value keeps all defaults and is logged. `dsfront` logs the effective thresholds at start. `MEMORY_GUARD=0` maps to the existing `DSGB10_MEMORY_GUARD=0`.
- `VISION_CACHE_MB` is now kept from the environment like the other `VISION_*` settings when `scripts/local.sh` is loaded.

## v1.5 (2026-12-17)

- **0-ULP cold prefill acceleration to `15.0K` raw tok/s (`+54.0%`, `797f024`..`11b4147`, `4461ecf`):**
  - Adopts several prefill optimization techniques from Zbigniew Majewski's [`knapcio/ds41-fast`](https://github.com/knapcio/ds41-fast), re-implemented from scratch for this engine's `.dsw` L3 layout and `comm::Ring` transport (zero code copied; zero `.dsw` weight repacking; zero decode `moe.cu` changes; see [`CREDITS.md`](CREDITS.md)).
  - Added token-owner 64-head encoder attention (`DSGB10_PF_TOA=1`), 64-head shared-KV sparse attention (`sparse_attn_p64`) with **fused FP8+UE8M0 output quantization** and **asymmetric single-producer softmax** (1 pair barrier vs 4, 50% fewer `expf`/softmax ops), pre-quantized MXFP8×MXFP8 `gemm_woa_fp8_pq_p`, fused rank-order `sum4` in the 4th `wo_b` GEMM (`gemm_fp8_sum4_p`), and packed `cvt.rn.satfinite.e4m3x2.f32` quantization across `quant8` and `prefill_mhc.cu`.
  - Added **1-launch continuous Direct-MR `k_moe_down_p24a`** (`DSGB10_PF_W2_DMR=1`, eliminating 960 MiB `b.dout` and 20 inter-band barriers), **Native-L3 Rank-3 TMA** with `L2_128B` promotion for `W1/W3` and `W2` (`DSGB10_PF_TMA=1`), permuted `hq` + `ldmatrix.x4` on `A` in Direct-MR W2 (`DSGB10_PF_LDSM_A=1`), warp-specialized `96×192` `k_moe_up_96x192` with parallel `k_moe_prep_96` sort, L2 `evict_first` on single-use `a.shout`, and `AB_FFN` + `wo_b(3)`-AB overlap (`DSGB10_PF_AB_FFN=1`, `DSGB10_PF_AB_WOB3=1`).
  - Overlapped QKV and index top-k `allgather` with local `wq_b` (`DSGB10_PF_WQB_OV=1`, `DSGB10_PF_WPF_FUSE=1`), overlapped Engram `allgather` behind `L00`/`L13` `fbnd`, added batch-local `batch_scan` and L2-fit `kIdxBatch=64` for `>32K` scans, and tuned exact 48-SM wave chunk size **`--prefill-rows 12288 --ring-cap 16777216`** (`scripts/common.sh`) with `2 MiB` `DSGB10_AG_PIECE`.
  - **Measured unprofiled cold prefill (`4× DGX Spark`):** **16K** `13,821` engine (`1.18 s`, `+43.4%`), **32K** `14,508` engine (`15,115` cal, `+50.1%`), **64K** `14,965` engine (`15,284` cal, `+50.9%`), **128K** **`15,025` engine / `14,998` HTTP** (`8.56 s`, `+54.0%` vs `9,756` baseline), **195K needle** `13,855` tok/s (`14.2–14.4 s`, CORRECT).
- **Concurrent streaming smoothness & lossless decode speed (`d8c75eb`..`db1e92a`, 5 unattended rounds):**
  - Added unified interruptible prefill slicing across exact `9..127`, CED encoder, and separated CED replay (`kPfReplayOnly`, `DSGB10_PF_SLICE=7`, `weave_rows=512`), persistent `DecodeDeadline` across terminal slices (`DSGB10_PF_DEADLINE=1`), due-decode-first scheduling ahead of new admissions (`DSGB10_PF_DUE_FIRST=1`), and productive `kCtlPause` queued-step drain (`DSGB10_PAUSE_DRAIN=1`) with `kSpecHostVerify` continuation preservation.
  - Added unified nonlinear `S=2..16` & Wide64 batch allocator (`DSGB10_BATCH_ALLOC_V7=1`), nonlinear solo Dinkelbach gate (`DSGB10_SOLO_NET=1`), urgent SSE FIFO prefix flush (`DSGB10_SSE_URGENT_PREFIX=1`), multi-token `Tokens` burst framing (`DSGB10_TOKENS_BURST=1`), and provenance-aware SSE holdback (`DSGB10_SSE_AUTH_HOLDBACK=1`).
  - Added lossless decode kernel/comm wins: early mHC residual mix (`DSGB10_HC_RES_EARLY=1`), hoisted 2nd BF16 router weight load (`DSGB10_ROUTER_PRE2=1`), predicated narrow MoE up activation loads (`DSGB10_MOE_UP_PRED=1`), compact single-fold Wide64 MoE down for `M=17..32` (`DSGB10_DOWN_RG32=1`), bank-conflict-free SMEM XOR reduction in `k_moe_up*`, `DSGB10_TARGET_MT2=3`, and `DSGB10_DRAFT_AR_BULK=32,0`.
  - **Measured smoothness (`v1.4` → `v1.5`, `0` `>100 ms` gaps through `C=8` and mixed `C=4 + 20K`):** Mixed `C=4 + 20K + 3×3.5K` ITL `p95` `173.9 → 85.0 ms` (`-51.1%`), `p99` `191.2 → 88.7 ms` (`-53.6%`), `max_gap` `223.4 → 91.4–93.4 ms` (`-58%`, `10 → 0` `>200 ms` gaps); Steady `C=4` `max_gap` `126.3 → 65.1–71.0 ms` (`-44–48%`); `C=8` `max_gap` `174.3 → 88.8–94.6 ms` (`-46–49%`); `C=16` `>100 ms` gaps `466 → ~122–137` (`-71%`), `max_gap` `198.6 → 108.1 ms` (`-45.6%`); first tool delta `320 → 300 ms`.
  - **Measured decode (`T=0.7, p95`):** `C=1` prose `79.3 → 80.8` agg (`82.5` strm, `+1.8%`), `C=2` `107.4 → 116.9` agg (`+8.8%`), `C=4` `39.2 → 40.2` strm (`+2.4%`), `C=8` `27.4 → 28.5` strm (`+4.1%`), `C=16` `17.1 → 17.9` strm (`225.2` agg, `+4.7%`).
  - **Validation:** 45/45 bit-exact non-greedy hashes, `8/8` `concurrent == solo`, `validate.py`, `toolcheck.py`, `anthropiccheck.py`, `needle.py` (195K CORRECT), `logprobs.py`, `smoothness.py`, and `80/80` Rust `cargo test` all PASS.
- **Reliability, lifecycle, & tooling fixes (integrated with PR triage):**
  - **Pre-submit disconnect & session preservation (adapted PR #19, thanks `@habituallyidle`; supersedes #14):** Wrapped `start()` in `frontend/src/server.rs` with a biased `tokio::select!` on `tx.closed()`, moved `engine.release()` of evicted sessions inside both `spawn_blocking` planning closures so evictions are never lost on drop, added `SessionTable::unplan()` in `PlanGuard::drop` so pre-submit disconnects/rejections preserve existing conversation prefixes instead of wiping them, and added the 200K-token disconnect check to `frontend/tools/smoke_test.py`.
  - **SSE pacing clamp fix:** Fixed `DSGB10_SSE_PACE_MS` values `1..=5` panicking in `.clamp(6.0, pace_cap_ms)` in `frontend/src/server.rs` (`sse_pace_ms()` helper + unit tests).
  - **Cached-image continuation weaving & slicing (adapted PR #21, closes #20, thanks `@Muwahhidun`):** Tracked per-read `owns_images` in `engine/server/serve.cpp` (recomputed on every `begin()`/`resume()`, cleared only by the installing read) and updated both `whole()` and `v1.5`'s `want_slice` guard (`DSGB10_PF_SLICE=7`) so long text continuations behind fully cached images weave and layer-slice instead of blocking the scheduler (`weave_model` `image_turns()` + `tools/vision/cached_weave_test.py`).
  - **Fast peer-death detection (hardened PR #17, thanks `@habituallyidle`):** Added 10 ms `poll()` monitoring of neighbour ring sockets in `engine/comm/ring.cpp` (with `peers.h`, `peers_model`, `peers_mutants.py` 22/22 killed) so a killed rank triggers exit in `~0.4 s` instead of the `120 s` watchdog; hardened `leave()` to shut down both neighbour sockets *before* logging, bound exit to `200 ms` (both losing threads and a fatal `ITIMER_REAL` guard on blocked `stderr`), and print atomic proxy counter snapshots to a stack buffer instead of racy `describe()`.
  - **Switchless ring diagnostics (hardened PR #28, thanks `@David-zju`):** Added opt-in `scripts/fleet-doctor.py --check-ring` (and `--ring-fleet`) via `scripts/ring_probe.py` to detect shared PCI domains and mismatched peer/rail MTUs; hardened `probe_node()` to cancel asymmetric remote probe duration in `clock_offset_s` via remote midpoint `(ts + ts_end) / 2` and catch `subprocess.TimeoutExpired` / `JSONDecodeError`.
  - **Qualification harness fixes (fixes #27):** Forwarded `API_URL`, `MODEL`, and `API_KEY` across all child gates in `tools/validate/qualify.py` (including `toolcheck.py`, `anthropiccheck.py`, `logprobs.py`, `prompt_reuse.py`, `prefix_fanout.py`, and `needle.py`), fixed `qualify.py --profile release` crashing `needle.py` by adding `--url`/`--model` flag parsing alongside positional args, and added offline tests in `tests/test_qualify_harness.py`.
- **Chore (`73ca65c`):** Added `handoff_v*.md` to `.gitignore`.

## v1.4 (2026-12-16)

- **Concurrent streaming smoothness & zero-freeze prefill scheduling (`35d0b77`, `d5c3add`, `99a8e88`):**
  - Added **adaptive, replay-aware prefill chunking** (`--weave-rows 1088 --weave-ms 76`): keeps full `8,192`-row chunks when idle (`21.8K` cold prefill `2.4 s`), drops to `1,088` rows while decoders are active, splits final CED chunks `> 512` rows, and yields to active decoders with a brief grace window between consecutive admissions.
  - Added **deterministic planned weave step budgets** (`Cmd::max_steps`) for both `spec_batch_loop` and `spec_loop` so ahead-of-time speculative verify steps stop cleanly on the final planned step (zero wasted GPU steps per weave pause), persisted deterministic batch rate EMAs (`btok/bms`) across woven resumes, and skipped unused `copy_init()`/`feed()` when `DSGB10_COPY_SHARED=0`.
  - Added **incremental DSML tool-call streaming** on both OpenAI `/v1/chat/completions` and Anthropic `/v1/messages` SSE routes (hardened against truncation, malformed delimiters, and duplicate params): first visible tool-call delta **`3,868 ms → 302 ms`** (`1 → 251` streamed deltas).
  - Upgraded `dsfront` delivery: encoded `Frame::Submit` outside the shared `conn` mutex, enabled `TCP_NODELAY`, added immediate disconnect cancellation (`tx.closed()`), fixed quadratic string copies in Anthropic block accumulation, and added a decoupled adaptive per-stream SSE jitter buffer (`DSGB10_SSE_PACE_MS=24`, `0` = off, `<= 35 ms` max hold).
  - Measured live via [`tools/validate/smoothness.py`](tools/validate/smoothness.py) (`DERISKED=1`, `8/8` `concurrent == solo` PASS): steady C=4 max gap **`2,114 ms → 129 ms`** (`16.3×` lower, `0` gaps `> 200 ms`); C=4 during 20K + 3×3.5K prefills max freeze **`2,295 ms → 212 ms`** (`10.8×` lower, `p99` `689 → 195 ms`, `0` gaps `> 500 ms`).
- **Native `spark-attic` display-carveout support & rank-0 memory headroom (`fb36d28`, `f0702f0`):**
  - Integrated [`bertholomus/spark-attic`](https://github.com/bertholomus/spark-attic) cleanly in `engine/model/attic.{h,cpp}` (`ATTIC=auto|1|0`): borrows up to **`2,044 MiB/rank` (`+8.0 GiB` cluster-wide)** of unused GB10 display carveout via `SOCK_SEQPACKET` + `SCM_RIGHTS` + `libcuda.so.1` VMM into the contiguous session store without consuming `MemAvailable`. Fails closed silently to `cudaMalloc` when `spark-attic` is not installed or a display is active.
  - Defaulted `SESSION_MARGIN_GIB=6` with `VISION=1` (`4` with `VISION=0`) in `scripts/{config,common}.sh` so `spark1` keeps comfortable headroom above `dsfront`'s `3,072 MiB` `Protect` threshold even when Engram, session store, and vision are all warm.

## v1.3 (2026-12-15)

- **Copy-draft `cudaGraphLaunch` hang fix & watchdog hardening (`#9`, `b0fb9d8`, `69c7035`, `b4f6ffe`):**
  - Fixed the solo copy-draft `cudaGraphLaunch` deadlock when `DSGB10_DRAFT1=4` and `DSGB10_DRAFT_MAXB=4` clamped `draft1_min()` to `0` (`engine/model/spec.cu`, `scripts/common.sh` `DSGB10_DRAFT1=5`), restoring the `11,489`-node copy graph.
  - Kept single-switch topology in `cgraphs[ctx]` when `cert_b == 0` (`spec.cu`).
  - Replaced L1-cacheable `cert.fb_flag` access in `k_sample` with L2-coherent `atomicExch` (`sample.cu`) and expanded nesting-safe `WatchdogGuard` coverage across graph launches and `issue()` (`cmd.h`, `cmd.cpp`, `serve.cpp`).
- **Image turns reuse their prefix (`#8`, closes `#4`, `frontend/src/{session,server,vision}.rs`, `engine/server/serve.cpp`, `docs/vision.md`):**
  - Ported upstream [`Picom-code/pico-dgx-ds4#41`](https://github.com/Picom-code/pico-dgx-ds4/pull/41) (`@imadcat`, rebase of `@thkempka`'s `#9`, fixed & verified by `@habituallyidle`). A request with images now plans against the session table (`plan_images`), reusing a prefix only when every image span inside it has the same `(start, rows, sha256)`; the session is kept (`kFlagKeep`) and `serve.cpp images()` skips broadcasting reused spans over the ring.
  - Session table format bumped `DSFT0001` → `DSFT0002` (first start after upgrading drops old table cleanly).
- **Prefill interleave (`#7`, `engine/server/{serve,weave}.*`, `engine/model/prefill.cu`):**
  - Added `--weave-ms` (default `250`, `0` = off) so multi-chunk prompt reads interleave with concurrent decode steps instead of blocking active streams (`@habituallyidle`).
- **Vision robustness & memory cleanup (`#13`, `93d1e11`):**
  - Added isolated truncated-JPEG recovery subprocess (`tools/vision/jpeg_recovery.py`, `@Suoriks`).
  - Unified encoder span-row cache under `--cache-mb` (`VISION_CACHE_MB=1024`, `0` = off) with low-`MemAvailable` eviction, and released PyTorch CUDA activation cache (`gc.collect()` + `torch.cuda.empty_cache()`) after non-cached encodes.
- **Operations & tooling (`#10`, `#11`, `93d1e11`):**
  - Added 2 ms sleep + 10 s rate-limited log in `serve.cpp` when all flights in `rot_` wait on slots, plus `scripts/hang-capture.sh` (`@njs-io`).
  - Made `scripts/fleet.sh` honor `FLEET_FILE` from `scripts/local.sh` (`@njs-io`) and imported `client` in `tools/validate/validate.py` so `API_KEY` / `API_KEY_FILE` is sent automatically.

## v1.2 (2026-12-15)

*Note: All `v1.2` code was written clean-room from scratch for this C++/CUDA and Rust engine — zero code was copied from external repositories. All decode/prefill kernel optimizations were developed independently; several (not all) of the reliability, validation, and operational feature ideas below were surfaced by auditing Christopher Owen's [`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f) (see [`CREDITS.md`](CREDITS.md)).*

### Correctness, Reliability & Production Hardening

- **Strict batch invariance (`8/8` `C=8 == solo`):**
  - Decoupled `DSGB10_BATCH_EXACT=1` from copy-graph layout (`DSGB10_EXACT_SOLO=136`) in `engine/model/model.cu` and `scripts/common.sh` so shared wide batches (`R > 16`) use the exact wide row-group kernels and fused RMSNorm order. `tools/validate/validate.py` `concurrent == solo` improved from `4/8` to **`8/8` equal**.
- **Exact sampling coverage & 192-bit radix primitives (`engine/model/{sample.cu,sample_exact.cuh}`):**
  - Tightened `k_sample` coverage certification to catch candidate exhaustion without crossing `top_p`, `top_k > exact`, and `n_top > exact`, and normalized `top_k >= kVocab` to unrestricted vocabulary.
  - Added clean-room `ExactSum192` + 8-bit distributed radix key primitives (`sample_exact.cuh`) and adversarial unit test `engine/model/tests/sample_exact_test.cu` (`5/5` PASS, including flat 122,816-token nuclei and `K > 256`).
- **Per-request numerical corruption quarantine (`engine/model/{ops.h,sample.cu}`, `engine/server/{cmd.h,cmd.cpp,serve.cpp}`, `frontend/src/server.rs`):**
  - Added inline register `!isfinite` detection (`__syncthreads_or`) and rank-consistent `kSampNumerical` propagation with zero extra DRAM traffic or collectives.
  - Quarantines only the affected request with typed HTTP `503` `numerical_error` (`numerical_corruption`), excludes poisoned sessions from KV/prefix reuse, and leaves healthy concurrent requests bit-identical.
- **1214 tool namespace parity & output token-ID provenance (`frontend/src/{encoding.rs,server.rs}`):**
  - Fixed `tool_payload()` in `server.rs` to preserve nested `function.namespace`.
  - Added authenticated special-token provenance (`ControlMarker::{ThinkEnd, Eos, Dsml}`) through `StopMatcher` and `StreamParser::with_tools_provenance` so ordinary BPE text quoting `</think>` or `｜DSML｜` delimiters cannot terminate reasoning or trigger forged tool calls.
  - Moved `LoopGuard::check` inside the per-token loop in `Gen::next` so repetition detection is invariant to speculative token frame boundaries.
- **Unified-memory pressure guard & capacity ledger (`frontend/src/pressure.rs`, `scripts/capacity.py`):**
  - Added zero-fork `/proc/meminfo` 5-state hysteresis monitor (`Normal → Warn → Protect → Drain → Critical`) integrated into `server.rs::admit()` *before* `video::expand` (`DSGB10_MEMORY_GUARD=1` default).
  - Added `scripts/capacity.py` grounded in exact per-rank unified-memory allocation formulas (`13.992 GiB` for 16×1M main KV + Engram + vision) without double-counting host and CUDA memory.
- **Cryptographic integrity, fleet doctor & release qualification (`scripts/{weights-integrity.py,fleet-doctor.py,qualify.sh}`, `tools/validate/qualify.py`):**
  - Added `scripts/weights-integrity.py` (`--generate` / `--verify --mode fast|full`) generating canonical JSON SHA-256 manifests and a cluster-wide `generation_id` across all 4 Sparks (`0.4s` fast check).
  - Added read-only `scripts/fleet-doctor.py` checking 4-rank binary/env hashes, kernel/page size, GPU thermals/clocks, RoCE link/error counters, clock skew, and ext4 extents (`0.5s`).
  - Added single-command `./scripts/qualify.sh --profile smoke|numerical|release` with frozen baseline hashes (`tools/validate/fixtures/v4_baseline.json`) and JSON receipts (`9/9` PASS).

### API, Cache & Operational Upgrades

- **OpenAI HTTP & SSE `logprobs` + `log1p` numerical stability (`frontend/src/server.rs`, `engine/model/sample.cu`, `tools/validate/logprobs.py`):**
  - Exposed `logprobs: true` and `top_logprobs: 0..=20` over both non-streaming and SSE streaming responses using original token bytes (zero retokenization, zero generated-token drift, HTTP `400` validation on out-of-range values).
  - Upgraded `sample.cu` log-probability computation to `(x - M) * invT - log1pf(Z - 1)` to eliminate catastrophic cancellation near `p ≈ 1.0`.
- **Engram 2-bit CLOCK prefill pollution shield (`engine/engram/{cache.h,store.cpp}`):**
  - Reused the existing 1-byte reference array (zero extra memory) for a phase-aware 2-bit CLOCK (`DSGB10_CLOCK_BITS=2` default: decode hits saturate at `3`, prefill hits at `2`, newly admitted prefill rows start at `0`) so burst prefills do not evict decode-hot Engram rows.
- **3-tier adaptive deep-idle RoCE proxy (`engine/comm/ring.cpp`):**
  - Added a deep-idle sleep tier (`DSGB10_PROXY_DEEP_IDLE=1` default, up to `5 ms` poll after extended inactivity) while preserving dedicated busy-polling on all active traffic.
- **Repeated-image vision LRU cache (`tools/vision/vision_encoder.py`):**
  - Added a byte-bounded (`VISION_CACHE_MIB=128`), memory-pressure-evicted CPU LRU cache keyed by full 32-byte `SHA-256(raw)` before `measure()`/`encode()`, reducing repeated-image encode latency from `62 ms` to **`0.0 ms` (`CACHED`)** with byte-identical embeddings.

### Lossless Decode & Prefill Performance Improvements (4× DGX Spark GB10)

- **Throughput gains (strictly lossless, `OEA=off`, exact `T=0.7` / `T=0.0` parity):**
  - **Prose C=1 (`T=0.7`):** `80.32 → 83.67 tok/s` (`top_p=0.95`, `+4.2%`), `80.18 → 84.97 tok/s` (`top_p=1.0`, `+6.0%`).
  - **Prose C=2 / C=4 (`T=0.7, top_p=0.95`):** `101.18 → 114.11 agg` (`+12.8%`), `131.96 → 148.75 agg` (`+12.7%`, `R=16` step latency `66.8 → 56.0 ms`).
  - **Long-Context Prose 16K / 64K (`T=0.7`):** `80.72 → 84.88 tok/s` at 16K (`+5.2%`), up to **`83.80 tok/s`** at 64K (`+14.5%` vs 3-seed baseline).
  - **Code C=1 / C=4 (`T=0.7`):** up to **`128.45 tok/s`** (C=1) and **`196.74 agg`** (C=4, peak `198.4`).
  - **Cold Prefill (`reused=0`):** 4K `6,403 → 7,133–7,310 tok/s`, 16K `6,363 → 9,423 tok/s`, 32K `6,712 → 9,986 tok/s`, 64K `7,958 → 10,308–10,527 tok/s` (`5.61 s` TTFT).
- **Key engine optimizations:**
  - Extended certified LM head (`DSGB10_CERT=1`, `99.7%` 1st-pass certified) to non-greedy `T > 0` (`top_p=1.0` and `<1.0`) up to `R <= 16` with shared graph bodies (`-220–320 MiB/rank` VRAM).
  - Greedy drafts under lossless shared-Gumbel target sampling (`GCOUPLE=0`, `GSAMPLE=2`) + conditional exact-Gumbel Top-2 draft switcher (`DSGB10_TOP2`).
  - Standalone non-PDL routing + `FusedRouter=false` MoE specialization (`0 B` stack) + compact 7-slot `k_moe_down` (`4 CTAs/SM` at `R=1`, single barrier at `R <= 16`) + native 4-slot compact DSpark top-3 MoE.
  - Batched `HEAD4` (`R16`/`R32`), `DSGB10_DRAFT_MAXB=4`, batched `Draft::accept_batch()`, fused DSpark `all_reduce_hc`, nonlinear Dinkelbach `R <= 16` batch row allocator, and `k_gemv_fp8<MT=2>` stack-spill elimination.
  - Packed BF16×2 decode `indexer.cu`, tensor-core prefill compressor (`compressor_emit_p`), strided prefill `index_p` (`DSGB10_PF_IDX_STRIDE=1`), small-chunk `ffn_p` fusion (`ced_replay -4 ms`), and compressed `w2` scales in `k_moe_down_g`.

## v1.1 (2026-12-14)

- **`ENCODING=1214` default (`tokenize_prompt` control-token boundaries):**
  - Added `Encoding::V41_1214` (`ENCODING=1214`, default) in `dsfront`, porting DeepSeek-V4.1-Flash-1214's `tokenize_prompt()` semantics: template-emitted control tokens and genuine `<｜deepseek_image｜>` placeholders retain their special token IDs, while special-token spellings inside user text or tool results tokenize as ordinary BPE text (preventing control-token prompt injection). The 8 grounding markers (`<｜ref｜>`, `<｜box｜>`, `<｜point｜>`, `<｜polygon｜>`, and their closing tags) remain special only in assistant content, reasoning, and tool arguments.
  - Added `Tokenizer::encode_plain*` and `Tokenizer::encode_prompt` (parallel BPE without added-token splitting on non-control slices) and `SessionTable::plan_ids` (token-ID prefix matching for `1214`, preventing control-vs-literal collisions in the session cache).
- **`DERISKED=0|1` weight selection flag:**
  - Added `DERISKED=0|1` (default `0`): `0` auto-downloads and serves [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (`8108c1f4`, 48 shards); `1` auto-downloads and serves [`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8`](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8) (`aa419736`, 48 shards) under `~/models/hf/DeepSeek-V4.1-Flash-1214-DERISKED-FP8` and `~/dsgb10/{weights,engram}/ds41f-1214-derisked/`, auto-deriving a matching runtime fleet file from `FLEET_FILE`.
  - Forwarded resolved `DERISKED`, `HF_REPO`, `HF_REVISION`, `CHECKPOINT_DIR`, and `WEIGHTS_SUBDIR` explicitly into `scripts/prepare-weights.sh` during auto-download, and added Blackfrost Research to [`CREDITS.md`](CREDITS.md) and [`README.md`](README.md).
- **Images & video enabled by default (up to 50 images/frames per request):**
  - Enabled the checkpoint's native ViT + aligner side-encoder (`vision_encoder.py` + `video_frames.py`) by default (`VISION=1`, `VISION_PORT=18950`, `VISION_MAX_IMAGES=50`, `VISION_MAX_ROWS=55000`, `VISION_MAX_ROWS_IN_FLIGHT=55000`), preferring a CUDA Python environment with PyAV (`av`) for video frame extraction.
  - Clamped `frame_budget` in `vision_encoder.py` to `min(budget, a.max_images)` so `dsfront`'s 100-frame budget works cleanly with `--max-images 50`.
- **16M total live KV & docs:**
  - Defaulted `BIG_SLOTS=16` (16 × 1M = **16M total live KV**), highlighted 16M KV and `v1.1` in [`README.md`](README.md), and merged PR `#2` (`FoundTheWei`, fixing the `OEA=4,12,9` heading).

## v1.0 (2026-12-14) — Initial Mia's AI Lab 4x DGX Spark Release

### Full Adversarial Review Remediation (Codex `gpt-6.3-astra`)

- **Deployment integrity (`scripts/`, `start.sh`, `stop.sh`):**
  - Atomic `.tmp` staging + revision-bound per-rank manifests (`rank<r>.manifest` with `REPO`, `REVISION`, and verified file byte sizes) so interrupted transfers or revision changes are never treated as ready.
  - Added fleet consistency validation (`check_fleet_consistency`), standalone locking in `prepare-weights.sh`, stale-binary auto-rebuild detection (`REBUILD=1` or newer sources), RFC1918+Tailscale private-IP filtering for `LISTEN_ADDRS=auto`, strict smoke-test timeouts/assertions, and clearing switch-only vars in `ring` mode.
- **Frontend & engine session safety (`frontend/src/`, `engine/server/main.cpp`):**
  - Added refcounted `fork_pins` in `SessionTable` so concurrent `plan()` calls cannot evict a fork parent before submission; added `PlanGuard` RAII cleanup to prevent leaked `busy` sessions on cancellation; enforced table limits after `finish()`.
  - Hashed computation-changing env flags (`DSGB10_OEA`, `DSGB10_WIDE_OEA`, `DSGB10_NORM_EXACT`, `DSGB10_EXACT_SOLO`, `DSGB10_WIDE_EXACT*`, `DSGB10_GSAMPLE`, `DSGB10_GCOUPLE`) into `run_id()` so kept KV state invalidates across semantic flag changes.
  - Prevented malformed Anthropic tool arguments from executing as `{}` (emitted as non-executable text without logging raw argument bytes).
- **Validation suite, systemd & credits (`tools/validate/`, `frontend/tools/smoke_test.py`, `systemd/`, `CREDITS.md`):**
  - Updated `smoke_test.py` for `session_table_sessions`/`session_table_tokens`; fixed `checklib.py` plain `"ok"` `/health` parsing, `anthropiccheck.py` warm-cache `count_tokens` comparison, `validate.py` optional vision skip, and `prompt_reuse.py` strict counter check.
  - Updated `systemd/ds41f-1214.service` timeouts and `ExecReload`, and added full validation-suite author credits (Eduardo Florencio, Alexbob0, Mia's AI Lab) to `CREDITS.md` and `README.md`.

### Engine Spill Hardening & Engram Polish (`#37`, `#55`)

- **Spill & restore safety (`engine/model/{spill.cpp,state.cu}`, `engine/server/serve.cpp`):**
  - Check `fdatasync()` return value in `spill.cpp` buffered fallback.
  - Fail closed on any spill checksum mismatch in `state.cu` (prevents silent cross-rank divergence on corrupted spills).
  - Skip impossible disk restores in `serve.cpp` using `choose()` before reading from disk, avoiding wasted I/O on cold forks and cold replacements.
- **Engram I/O & memory polish:**
  - `#37` (`cawilliamson`): keep `io-wq` workers off the Engram reader's CPU.
  - `#55` (`cryptobandit-builds`): opt-in `--engram-prefault` flag (off by default).

### Stability, Prompt Cache & Mixed-Load Hardening (Codex `gpt-6.3-astra` audit)

- **Deployment stability (`start.sh`, `stop.sh`, `scripts/`):**
  - Fixed `ssh -n` stdin-consumption bug in `run_on_rank` / `ensure_cfmlp` so rank loops always verify all 4 Sparks (`spark1`–`spark4`).
  - Hardened `stop.sh` to validate `FLEET_FILE`, reject unknown arguments, propagate `service.sh stop` failures, and fail if any worker is unreachable during verification.
  - Added lifecycle `flock` (`~/dsgb10/lifecycle.lock`), GPU-busy guard before weight conversion, `--revision` pinning on HF downloads, SHA-256 verification for `cfmlp_cml.bin` across all 4 ranks, and explicit `unset DSGB10_OEA` when `OEA=off`.
- **Prompt cache & prefix reuse (`frontend/src/{session.rs,server.rs,main.rs}`):**
  - Fixed 256-session fork-base eviction bug in `SessionTable::evict` so a fork parent is never evicted before its child submits, plus unit test `evict_protects_fork_base_at_capacity`.
  - Made equal-length prefix tie-breaking deterministic (`longest -> idle in-place -> most recent -> session ID`).
  - Added configurable `--table-sessions` (default `512`) and `--table-tokens` (default `16777216`), bound TCP listeners before loading the saved session table, and exported `tensorfold:session_table_sessions` / `tensorfold:session_table_tokens` in `/metrics`.
- **Mixed-workload throughput:** enabled `DSGB10_END_EARLY=1` (`END_EARLY=1` default) so finished streams close immediately without waiting for longer requests in the same batch.

### Core Recipe Harness & Upstream PR Integrations

- **Weights:** switched default checkpoint to [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (`8108c1f4`, 510 GB, 96,085 tensors). Verified identical `config.json`, `tokenizer.json`, `engram_hashmap.bin` (`2405ae1d…`), and tensor inventory against 1017.
- **Engine fixes integrated:**
  - `#40` (`ajclark`): fix `+inf` Gumbel noise in `sample.cu` and `dspark.cu`.
  - `#19` (`grisetio`): apply `DSGB10_NORM_EXACT` in 9–16-row batch graphs when `DSGB10_EXACT_SOLO` is set.
  - `#10` (`SvangenStudios`): RoCE v2 GID lookup by IPv4 address fallback (including direct-mode opposite QPs).
- **Frontend features integrated:**
  - `#39` (`meanaverage`) + `#49` (`piresbruno`): `GET /metrics` (Prometheus / sparkDash counters, TTFT/prefill/queue/decode timings, in-flight context).
  - `#47` (`mfellner`): Anthropic Messages API (`POST /v1/messages`, `POST /v1/messages/count_tokens`), reconciled with `#49` so both OpenAI and Anthropic requests feed `/metrics`.
- **Operations & recipe harness:**
  - Added `DSGB10_KEY_FILE=none` support to `ds41f-4xgx10-switchless/engine/server/service.sh` for keyless LAN serving on port `8888`.
  - Added Mia's AI Lab top-level scripts: `start.sh` (200G RoCE switch), `start-switchless.sh` (direct ring), `stop.sh` (with open-request warning, log archiving, and process verification), `status.sh`, and `scripts/{config.sh,common.sh,local.sh.example,prepare-weights.sh}`.
