# Qwen4-35B-A3B on B300, round 9 (temporary, delete before merge)

**Keep an opt-in draft-private NVFP4 lm_head (`SGLANG_ENABLE_DRAFT_LM_HEAD_NVFP4=1`, `67b2002efc`).** The MTP draft read its
131,072-row BF16 lm_head three times per verify step through cuBLAS at 84 us, 4.1% of the step with nothing else running. The
draft now reads a private NVFP4 copy through FlashInfer's BF16 x FP4 cute-dsl GEMM (31.6 us in serving). The target still verifies
with its BF16 head, so outputs keep the target's distribution, and both gates pass every KL limit and both evals. At AgentX c32
(1,200 s) on NVFP4, E2E-normalized p90 moves **196.9 -> 206.8 tok/s/user (+5.0%, FASTER)** pinned and **197.6 -> 201.6 (+2.0%,
FASTER per `compare.py`, inside the +-3% noise band)** with real acceptance (AL 2.654 -> 2.624). Tokens/GPU-s rise +2.5% and
+0.8%. On FP8 it does not lose: pinned 164.4 -> 171.2 (+4.2%, FASTER), real acceptance 163.4 -> 161.3 (-1.3%, INVALID because
base 7068 has its own error, flat). Final launch on both tracks: round 8's plus `SGLANG_ENABLE_DRAFT_LM_HEAD_NVFP4=1`.

Task 1 first: round 8's profile shares summed kernel durations (130.37% of the window); the disjoint audit below replaces them.

| Track | Pinned p90 | Pinned tokens/GPU-s | Real p90 | Real tokens/GPU-s | Real AL | GSM8K / MMMU-Pro (unpinned gate) |
|---|---:|---:|---:|---:|---:|---:|
| NVIDIA NVFP4 + draft NVFP4 head (final) | 206.8 | 211,771 | 201.6 | 216,215 | 2.624 | 98.5 / 78.0 |
| NVIDIA NVFP4 (base: round 8 final) | 196.9 | 206,706 | 197.6 | 214,598 | 2.654 | 98.0 / 77.5 (7060) |
| FP8 + draft NVFP4 head (final) | 171.2 | 203,099 | 161.3 | 202,606 | 2.602 | 97.0 / 79.0 |
| FP8 (base: round 8 final) | 164.4 | 201,655 | 163.4 | 203,065 | 2.610 | 98.0 / 77.0 (7062) |

## Reproduction

One B300 (SM103), TP1, AgentX 1.0.14, `semianalysis_cc_traces_weka_062126`, c32, one warmup, one replay per arm, image
`lmsysorg/sglang:nightly-dev-cu13-20261215-2e64d25d` (the image of every reused base run), container `relay-q4v9-ab`, rig
`~/work/ab-qwen4-sota/v9-*` mounted at `/ab`. Every v9 rig has its own copy of the current `ab.sh`, `compare.py`, `plot.py`,
`rig_guard.sh`, `rig_state.py`, `log_proxy.py` and `coverage.py` from `~/relay-memory/skills/sglang-change` (byte-identical to
round 8's), staged by `v9-mktree.sh` (temporary directory, then rename; `TOOLS_SHA256.txt` in each rig). Jobs go through
`v9-submit.sh` (round 8's launch helper; `NV=1` = NVIDIA NVFP4 track, `PIN=1` = pinned acceptance, `XENV` = extra server env)
and `v9-bench.sh` (1-GPU benches). The client venv `/opt/agentx-venv` was rebuilt with uv from the round 7 freeze (155
packages, identical). The round starts at `6954d3df28` (round 8 final).

Reused, unchanged bases (round 8 final configuration = round 7 launch + `SGLANG_ENABLE_QSA_PREFILL_TOPK_CUDA=1` on
`e15a149f3f`, same serving code as `6954d3df28`): NVIDIA NVFP4 pinned 7061, real acceptance 7063, gate 7060; FP8 pinned 7064,
real acceptance 7068, gate 7062. Verdicts are the current `compare.py` only (`v9-compare.sh`); it marks a point INVALID when
one arm has a request error the other arm served, which already applies to 7063, 7064 and 7068 (each has the
`117ebe75:43` keep-alive error on its own). The rounds 4-8 `--exclude 117ebe75:43` reading is not used.

Commands (from `~/work/ab-qwen4-sota`; `X="SGLANG_ENABLE_QSA_PREFILL_TOPK_CUDA=1 SGLANG_ENABLE_DRAFT_LM_HEAD_NVFP4=1"`;
`G="PATH_GREP=Draft lm_head quantized to NVFP4"`; `P="CONCS=32 DURATION=1200 ARMS=pr KL=0 EVAL=none SMOKE=0"`):

```
uv run --no-project --with numpy --with orjson python v9-scripts/trace_load.py \
  v8-qsascore/results-profile/1-pr/c32/profile/1797527024.9233348-TP-0.trace.json.gz v9-bench/7069-trace.npz
uv run --no-project --with numpy python v9-scripts/trace_audit.py v9-bench/7069-trace.npz > v9-bench/7069-audit.txt
./v9-mktree.sh v9-head pr 6954d3df28
./v9-bench.sh lmhbench 00:45:00 v9-head/pr bench_draft_lmhead.py                                           # 7070
./v9-mktree.sh v9-lmh pr 67b2002efc
NV=1 XENV="$X" ./v9-submit.sh lmh-gate 01:00:00 v9-lmh CONCS=none ARMS=pr BASE_FROM=/ab/v7-nvbase/results-gate \
  PREV_FROM=/ab/v8-qsascore/results-gate OUT=/ab/v9-lmh/results-gate \
  UNIT_TESTS=test/registered/unit/spec/test_draft_lm_head_nvfp4.py "$G"                                    # 7071
PIN=1 NV=1 XENV="$X" ./v9-submit.sh lmh-c32 01:45:00 v9-lmh $P OUT=/ab/v9-lmh/results-c32 "$G"            # 7072
NV=1 XENV="$X" ./v9-submit.sh lmh-c32-realal 01:45:00 v9-lmh $P REAL_AL=1 OUT=/ab/v9-lmh/results-c32-realal "$G"  # 7073
XENV="$X" ./v9-submit.sh lmh-gate-fp8 01:00:00 v9-lmh CONCS=none ARMS=pr BASE_FROM=/ab/v6-a/results-gate \
  PREV_FROM=/ab/v8-qsascore/results-gate-fp8 OUT=/ab/v9-lmh/results-gate-fp8 "$G"                         # 7084
PIN=1 XENV="$X" ./v9-submit.sh lmh-c32-fp8 01:45:00 v9-lmh $P OUT=/ab/v9-lmh/results-c32-fp8 "$G"         # 7085
XENV="$X" ./v9-submit.sh lmh-c32-fp8-realal 01:45:00 v9-lmh $P REAL_AL=1 OUT=/ab/v9-lmh/results-c32-fp8-realal "$G"  # 7086
NV=1 XENV="$X" SCRIPT=/ab/v9-scripts/ab-profile.sh ./v9-submit.sh lmh-profile 01:15:00 v9-lmh REAL_AL=1 DURATION=900 \
  PROFILE_DELAY=480 PROFILE_STEPS=1500 'PROFILE_ACTIVITIES=["GPU"]' CONCS=32 ARMS=pr KL=0 EVAL=none \
  OUT=/ab/v9-lmh/results-profile "$G"                                                                        # 7087
./v9-compare.sh v8-qsascore/results-c32/1-pr v9-lmh/results-c32/1-pr     # also the 7063 / 7064 / 7068 pairs
bash v9-scripts/klgate.sh v9-lmh/results-gate v7-nvbase/results-gate        # FP8: v9-lmh/results-gate-fp8 v6-a/results-gate
```

Final NVFP4 launch (the FP8 track is the same without the two draft flags and with `--model-path Qwen/Qwen4-35B-A3B-FP8
--served-model-name Qwen/Qwen4-35B-A3B-FP8`):

```
SGLANG_ENABLE_QSA_INDEX_SCORE_DECODE_CUDA=1 SGLANG_ENABLE_QSA_PREFILL_TOPK_CUDA=1 SGLANG_ENABLE_DRAFT_LM_HEAD_NVFP4=1 \
python3 -m sglang.launch_server --trust-remote-code --model-path nvidia/Qwen4-35B-A3B-NVFP4 \
  --served-model-name nvidia/Qwen4-35B-A3B-NVFP4 --tp 1 --qsa-indexer-dtype fp8_e4m3 \
  --linear-attn-prefill-backend flashinfer --linear-attn-decode-backend flashinfer \
  --mamba-ssm-dtype bfloat16 --enable-linear-replayssm-spec --max-running-requests 128 \
  --max-mamba-cache-size 1024 --speculative-algorithm NEXTN --speculative-num-steps 3 \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 --reasoning-parser qwen4 \
  --tool-call-parser qwen4 --enable-cache-report --kv-cache-dtype fp8_e4m3 --enable-metrics \
  --strip-thinking-cache --speculative-token-map /ab/v3-tokmap/hot_swerank_131072.pt \
  --speculative-draft-model-path Qwen/Qwen4-35B-A3B-FP8 \
  --speculative-draft-model-revision 96ea0a8503cae69ab63ba4710bce595e50d2998e
```

## 1. Audit of the round 8 profile (job 7069)

Round 8's category table summed kernel durations over the trace window, so its five shares add to 114.8% (all ten to 129.6%).
`v9-scripts/trace_load.py` compacts the trace and `v9-scripts/trace_audit.py` sweeps every GPU op boundary, so each
microsecond of the window is counted once: idle, one op running, or several ops running (split evenly between them). Output:
`v9-bench/7069-audit.txt`.

| Denominator (7069, 10,736.0 ms window) | ms | % window |
|---|---:|---:|
| Summed op durations (kernels + memcpy + memset), round 8's base | 13,996.1 | 130.37 |
| GPU busy (union of all ops) | 10,174.5 | 94.77 |
| GPU idle | 561.5 | 5.23 |
| Counted twice by summing | 3,821.7 | 35.60 |
| ... concurrent across streams (CUDA graph branches) | 1,912.3 | 17.81 |
| ... concurrent on one stream (programmatic dependent launch tails) | 944.6 | 8.80 |
| Time with 1 / 2 / 3 / >= 4 ops running | 7,317.6 / 2,115.1 / 519.2 / 222.6 | 68.16 / 19.70 / 4.84 / 2.07 |
| Concurrent time mixing prefill and decode ops | 0.0 | 0.00 |

No event is duplicated. Phases come from graph-launch size (target verify graphs have >= 500 kernels per launch, draft graphs
90-499, breakable prefill pieces < 90) and, for eager ops, from the neighbouring graph launches. Round 8's phase script filed
the small prefill pieces under the verify and draft graphs and the decode-step compact commit under prefill.

| Phase | Disjoint ms | % window |
|---|---:|---:|
| Decode: target verify graph | 6,755.0 | 62.92 |
| Decode: draft graphs (draft decode + draft extend) | 1,279.1 | 11.91 |
| Decode: eager (sampling, verify, compact commit, metadata) | 555.1 | 5.17 |
| Decode: idle | 232.4 | 2.16 |
| Prefill: target graph pieces | 872.4 | 8.13 |
| Prefill: draft (MTP) graph pieces | 22.5 | 0.21 |
| Prefill: eager (attention, QSA scoring and top-k, GDN chunked prefill, PLE gather, setup) | 690.5 | 6.43 |
| Prefill: idle | 324.7 | 3.02 |
| Prefill-to-decode idle | 4.4 | 0.04 |

Decode is 82.17% of the window (1,473 verify steps, 5,989 µs per step including its idle), prefill 17.79% (23 runs).

| Category | Disjoint % | Decode % | Prefill % | Sole % | Summed % (round 8 style) | Decode µs per verify step |
|---|---:|---:|---:|---:|---:|---:|
| MoE, routed + shared (NVFP4 target, FP8 draft) | 23.93 | 21.28 | 2.64 | 15.51 | 35.74 | 1,551 |
| Dense BF16 projections (GDN in/out, attention q/k/v/o, router, shared expert) | 16.29 | 13.29 | 3.00 | 8.87 | 26.24 | 969 |
| GDN (linear attention) | 8.84 | 6.78 | 2.06 | 8.24 | 9.44 | 494 |
| HC mix GEMMs (sglang `dense_bf16` split-K) | 8.06 | 8.06 | 0.00 | 3.77 | 13.32 | 588 |
| Other elementwise and copies | 7.53 | 6.42 | 1.12 | 6.62 | 8.62 | 468 |
| HC combine, inject, gate | 7.48 | 5.83 | 1.65 | 4.27 | 12.18 | 425 |
| LM heads (target verify + draft) | 5.60 | 5.60 | 0.00 | 5.53 | 5.68 | 408 |
| Full attention (QSA layers) | 5.00 | 3.35 | 1.66 | 4.90 | 5.11 | 244 |
| QSA decode scoring and metadata | 4.03 | 3.93 | 0.09 | 3.30 | 4.90 | 287 |
| Sampling and verify | 2.29 | 2.27 | 0.02 | 2.28 | 2.31 | 166 |
| QSA top-k (gvr_2) | 2.00 | 1.59 | 0.42 | 1.95 | 2.05 | 116 |
| Norms and RoPE | 1.96 | 1.13 | 0.82 | 1.25 | 2.90 | 83 |
| QSA prefill scoring | 0.92 | 0.00 | 0.92 | 0.91 | 0.92 | 0 |
| Memcpy and memset | 0.56 | 0.42 | 0.14 | 0.52 | 0.59 | 30 |
| PLE | 0.27 | 0.05 | 0.22 | 0.22 | 0.36 | 4 |
| Idle | 5.23 | | | | | |
| Total | 100.00 | | | | | |

"Sole" is time with no other op running, a lower bound on what removing the category saves. Round 8 also counted the MoE
shared-expert gate (`_fused_gate_sigmoid_mul_add`) under HC and `grouped_gemma_rmsnorm` under BF16.

Dispatch on the adopted NVFP4 launch (dispatch table at the end of `7069-audit.txt`): decode runs at ~3.8 running requests
(server log of 7063: `#running-req` mean 3.83), so a verify step is ~16 tokens. MoE is trtllm-gen `bmm_E2m1` t128x8 FC1 and
FC2 (one 1,087-1,459 kernel graph per verify), with `routingIndicesDynBlock` / `Cluster` routing; dense projections are
FlashInfer warp split-K and SM100 split-K plus cuBLAS `nvjet`; the HC mix is sglang's split-K epilogue GEMM; QSA prefill
scoring is `score_kernel<true>` (1,210 calls; TileLang `kernel_kernel` 22 calls below the dispatch threshold); the draft is the
FP8 MTP layer (`bmm_E4m3`); the draft lm_head is cuBLAS `nvjet_sm103_tst_128x8` over the 131,072 hot rows (2.78 + 0.22 calls per
verify step at 84 µs, 246 µs of sole time per step, 4.1% of the step); the target lm_head is `nvjet 192x{8,16,32}` at ~160 µs
once per step. Largest sole items per verify step: MoE FC1 543 µs and FC2 304 µs (near HBM bandwidth; tactics measured in
rounds 5-7), HC mix 254 µs (out of scope), draft lm_head 246 µs, GDN replay-SSM verify 214 µs, target lm_head ~140 µs.

Upstream since round 8's check (`6883d8d09e`..`origin/main` `80dfd04e14`, 11 commits): nothing for Qwen4 on SM103 (#56577 is
the DeepSeek-V4 mHC Sinkhorn kernel). Not in our tree: #58344 (`5d2d0b1fbe`, the SM120 single-request port) with #58047, a
draft-private NVFP4 lm_head through Marlin, gated to SM 12.0.

## 2. Candidate: a draft-private NVFP4 lm_head (`67b2002efc`)

CUPTI (job 7070, `v9-scripts/bench_draft_lmhead.py`, `v9-bench/lmhbench.jsonl`; CUDA graph, cold L2), the draft lm_head GEMM
`[M, 2048] x [131072, 2048]^T` on the checkpoint's real hot rows, µs:

| Kernel | M=1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 cuBLAS (today) | 80.7 | 79.6 | 80.4 | 80.9 | 81.7 | 84.2 | 92.0 |
| FP8 W8A16, FlashInfer `mm_bf16_fp8` | 72.0 | 70.1 | 70.9 | 65.3 | 60.3 | 48.9 | 50.2 |
| NVFP4 W4A16, FlashInfer `mm_bf16_fp4` cute-dsl | 29.7 | 29.9 | 30.1 | 29.4 | 29.1 | 29.5 | 33.0 |
| NVFP4 W4A16, blackwell-native | 131.4 | 131.6 | 131.7 | 131.6 | 132.1 | 258.5 | 508.4 |
| NVFP4 W4A16, blackwell-tiled | 207.9 | 208.0 | 208.0 | 208.2 | 208.3 | 233.3 | 149.6 |
| NVFP4 W4A16, cudnn | 184.9 | 185.0 | 185.0 | 185.2 | 168.2 | 539.0 | 279.8 |
| NVFP4 W4A16, sglang Marlin (upstream #58047's kernel) | 61.2 | 61.1 | 61.3 | 61.4 | 66.9 | 74.1 | 113.7 |

Logit error against the BF16 GEMM on synthetic hidden states (indicative only; the real-acceptance replay decides): NVFP4 relative
RMS 9.5% on Gaussian inputs and 3.3% on inputs aligned with one hot row, top-1 agreement 77% and 100%; FP8 2.7% / 1.0%, 93% / 100%.
Potential: three draft lm_head calls per verify step at ~84 -> ~30 µs = ~160 µs of the 5,989 µs step (~2.7%).

The change (side branch `qwen4-sota-v9-lmhnvfp4`, `67b2002efc` on `6954d3df28`): with `SGLANG_ENABLE_DRAFT_LM_HEAD_NVFP4=1`,
after the draft shares the target's BF16 lm_head (sliced to the token-map rows), `EagleDraftWorker` replaces the draft's head with
a private NVFP4 copy (FlashInfer `nvfp4_quantize`, global scale amax / (448 x 6), 16-element blocks) run by `mm_bf16_fp4`
cute-dsl. The target keeps its BF16 head, so verification and outputs keep the target's distribution; only the accept length can
move. SM100 / SM103 only, opt-in.

### Correctness gates (unpinned, `CONCS=none`)

Each against its track's base gate reference and same-server noise capture, limits as in rounds 6-8 (`v9-scripts/klgate.sh`,
`kl_limits.txt` in each gate dir), evals against the base gate with `compare.py`'s bar (`v9-scripts/eval_bars.py`). Unit tests:
`test_draft_lm_head_nvfp4.py` 5 passed on SM103 in job 7071 (`unit_test.log`). Path proof: `Draft lm_head quantized to NVFP4
for the draft: 131072 rows, 0.54 GB -> 0.15 GB.` in every server log of jobs 7071-7087 (ab.sh `PATH_GREP`, path lines 1).

| Metric | Limit NVFP4 | Round 8 (7060) | **Draft NVFP4 head (7071)** | Limit FP8 | Round 8 FP8 (7062) | **Draft NVFP4 head FP8 (7084)** |
|---|---:|---:|---:|---:|---:|---:|
| Text prefill fwd_mean | 0.01409 | 0.00785 | 0.01150 | 0.01331 | 0.00594 | 0.00960 |
| Text prefill jsd_mean | 0.00416 | 0.00187 | 0.00271 | 0.00400 | 0.00143 | 0.00227 |
| Text prefill top1 | 3.81% | 2.20% | 2.68% | 4.28% | 1.91% | 3.03% |
| Text decode fwd_mean | 0.02267 | 0.01443 | 0.01007 | 0.00871 | 0.00537 | 0.00541 |
| Text decode fwd_p99 | 0.41912 | 0.19189 | 0.16634 | 0.09773 | 0.07660 | 0.08580 |
| Text decode jsd_mean | 0.00580 | 0.00310 | 0.00235 | 0.00291 | 0.00121 | 0.00123 |
| Text decode top1 | 3.36% | 2.44% | 1.56% | 3.06% | 1.17% | 1.56% |
| Image (9 metrics) | | pass (decode 0.0) | pass (decode 0.0) | | pass (decode 0.0) | pass (decode 0.0) |
| GSM8K 200q (base gate; bar) | | 98.0 | 98.5 (97.5; 1.5) | | 98.0 | 97.0 (98.0; 1.6) |
| MMMU-Pro 200q (base gate; bar) | | 77.5 | 78.0 (77.0; 4.2) | | 77.0 | 79.0 (77.5; 4.1) |

Medians are 0.0 everywhere. The change never touches target logits (the draft's head is a private copy), so the prefill KL
movement against 7060 / 7062 is capture-to-capture variation (gvr_2 breaks top-512 ties non-deterministically, round 8).

## 3. A/B

Candidate = `67b2002efc` + `SGLANG_ENABLE_QSA_PREFILL_TOPK_CUDA=1 SGLANG_ENABLE_DRAFT_LM_HEAD_NVFP4=1`, against the reused round 8
bases, pr arms alone (`ARMS=pr`), verdict = the current `compare.py` (`verdict-<base job>.txt`, `paired-<base job>/pareto.png` in
each results dir). Columns: E2E-normalized p90 (tok/s/user), tokens/GPU-s, AL, matched raw E2E p50 / p90, TTFT p90 and ITL p90.
CPU check (`v9-scripts/cpu_check.sh`, `v9-bench/cpu-check-lmh*.txt`): tokenizer CPU-s per request within -3.6..+3.1% and scheduler
CPU-s within 1.3% of each base, so no run was contaminated.

| Pair (job) | E2E-norm p90 | Tokens/GPU-s | AL | Raw p50 / p90 (s) | TTFT ms | ITL ms | Matched | Verdict |
|---|---|---|---|---|---|---|---:|---|
| NVFP4 pinned, 7061 -> 7072 | 196.9 -> 206.8 (**+5.0%**) | 206,706 -> 211,771 (+2.5%) | 2.32 / 2.32 | 1.5 / 8.5 -> 1.5 / 7.8 | 658 -> 718 | 3.9 -> 3.6 | 1,351 | FASTER |
| NVFP4 real acceptance, 7063 -> 7073 | 197.6 -> 201.6 (+2.0%) | 214,598 -> 216,215 (+0.8%) | 2.654 -> 2.624 | 1.5 / 7.4 -> 1.4 / 7.2 | 290 -> 285 | 4.0 -> 3.9 | 1,380 | FASTER (one shared workload error, valid); flat by the +-3% rule |
| FP8 pinned, 7064 -> 7085 | 164.4 -> 171.2 (**+4.2%**) | 201,655 -> 203,099 (+0.7%) | 2.32 / 2.32 | 1.7 / 10.1 -> 1.7 / 10.0 | 733 -> 655 | 4.5 -> 4.4 | 1,310 | FASTER (one shared workload error, valid) |
| FP8 real acceptance, 7068 -> 7086 | 163.4 -> 161.3 (-1.3%) | 203,065 -> 202,606 (-0.2%) | 2.610 -> 2.602 | 1.8 / 9.8 -> 1.8 / 9.4 | 321 -> 326 | 5.0 -> 4.9 | 1,308 | INVALID (7068's own `117ebe75:43` error, pr 0 errors; not retried); flat |

The pinned pairs measure the kernel: +5.0% and +4.2% p90 with the accept length held at 2.32. With real acceptance the NVFP4
copy costs 1.1% of NVFP4 AL (2.654 -> 2.624) and 0.3% on FP8, which takes back part of the gain; the NVFP4 real pair is +2.0%,
the FP8 real pair is inside noise and its matched raw latency improves (p50 -1.4%, p90 9.8 -> 9.4 s). The NVFP4 pinned TTFT p90
rises 658 -> 718 ms while matched raw latency falls: the faster arm reaches later, longer turns in the fixed 1,200 s replay.

## 4. Re-profile of the final NVFP4 configuration (job 7087)

`v9-lmh/results-profile` (round 8's `ab-profile.sh`: real acceptance, GPU-only, 1,500 steps from 480 s of a 900 s replay, AL 2.621),
same disjoint audit (`v9-bench/7087-audit.txt`). The draft lm_head is now FlashInfer's `Sm100DenseGemmBf16Fp4Kernel`: 4,444 calls,
31.6 µs mean, all inside draft graphs; the 4,446 cuBLAS `nvjet 128x{8,16}` draft-head calls of 7069 (84.4 µs) are gone.

| Category (disjoint % of window) | 7069 (round 8) | 7087 (final) |
|---|---:|---:|
| MoE, routed + shared | 23.93 | 25.13 |
| Dense BF16 projections | 16.29 | 18.15 |
| GDN | 8.84 | 8.75 |
| HC combine, inject, gate | 7.48 | 7.96 |
| Other elementwise and copies | 7.53 | 7.37 |
| HC mix GEMMs | 8.06 | 6.15 |
| Full attention | 5.00 | 5.22 |
| QSA decode scoring and metadata | 4.03 | 4.43 |
| LM heads (target + draft) | 5.60 | 3.27 |
| Draft graphs (phase) | 11.91 | 9.57 |
| Idle | 5.23 | 5.24 |

This window carries heavier decode batches (6,395 µs per verify step against 5,989 in 7069; MoE and dense projections per step
grow with the batch), so the shares rank the next targets; they do not measure the speedup (the A/B does).

## 5. Next candidates (measured bounds, none attempted this round)

| Item | Bound per verify step (7069) | Why not this round |
|---|---|---|
| MoE routing (`routingIndicesDynBlock`) on the critical path between the router GEMM and FC1 | 5.9 µs median, 9.9 µs p90 per layer after the router GEMM ends; ~230 µs/step over 40 layers (3.8%) | No drop-in replacement: FC1 consumes trtllm-gen's permutation layout, so a faster router needs a compatible routing kernel |
| GDN verify `gdn_replayssm_spec_circular` | 214 µs sole (30 x 7.1 µs at ~0.6 TB/s for ~4 MB of state at 4 requests) | Latency-bound Triton kernel from the replay-SSM stack; a re-tiling is a kernel project of its own |
| Target lm_head (BF16, `nvjet 192x*`) | ~140 µs sole (160 µs per call) | The cute-dsl W4A16 GEMM would cut it to ~55 µs, but it changes target logits (KL); not tried |
| `_qsa_fused_kv_prepare` | 98 µs sole (10 x 9.8 µs) | ~1% bound |
| Graph-head metadata (~30 one-thread torch kernels at the start of each verify graph) | ~60 µs | ~1% bound |
| Draft head accept-length cost | AL -1.1% on NVFP4 | A BF16 head for the draft-extend step only (the step that sets the first draft token) would trade part of the saving for AL |

Previous negatives not repeated: HC mix kernels, MoE and BF16 dense GEMM tactics (incl. the 7028 / 7029 dispatch check), MTP
depth, QSA tie variants, and round 8's small items (compact-commit overlap, top-p on top-k survivors, MTP draft-extend
attention, PLE in HBM).

## Limitations

- One run per arm; about +-3% is noise. The NVFP4 real-acceptance gain (+2.0%) is inside it; the pinned gains are outside.
- Two of the four pairs share one errored request with their base (counted as a workload error by `compare.py`); the FP8
  real pair is INVALID under the current tool because only base 7068 errored. No pair was retried.
- No online weight update refreshes the private head (upstream #58344 adds that hook for SM120); with the flag on, a weight
  update leaves the draft on the old head. The flag is off by default and the cookbook page is unchanged.
- The bench's per-kernel CUPTI attribution (`cupti_util.py`) picked a memset group, so only per-iteration totals are reported;
  the serving traces confirm them (84.4 µs BF16, 31.6 µs W4A16 per call).
- The logit-error figures use synthetic hidden states; the accept lengths of the real-acceptance runs are the measured effect.
- The re-profile window has heavier decode batches than 7069's, so its shares are not a before/after speedup.
