# Qwen4-35B-A3B on B300, round 8 (temporary, delete before merge)

**Keep the tcgen05 QSA prefill scorer with the base top-512 on the NVIDIA NVFP4 track.** Round 7's fused #55099 selector missed
four text KL limits because it broke rank-512 score ties toward the lowest key index. Scores, padding and order were not the
cause. The kept change (`e15a149f3f`, on `qwen4-sota-v8` as `b38bf13407` + `25dcab22df`) scores with #55099's tcgen05 kernel
and leaves the selection to the base gvr_2 top-k. It passes every KL limit and both evaluations on both tracks. At AgentX c32
(1,200 s) on NVFP4 it moves E2E-normalized p90 **187.8 -> 196.9 tok/s/user (+4.8%)** pinned and **185.8 -> 197.6 (+6.4%)** with
real acceptance. Tokens/GPU-s rise +0.2% and +1.9%. Launch: the round 7 NVFP4 launch plus `SGLANG_ENABLE_QSA_PREFILL_TOPK_CUDA=1`.
On FP8 it does not lose: pinned is flat (164.5 -> 164.4), and real acceptance reads 154.5 -> 163.4 (+5.8%), not confirmed by the
pinned pair. No other >= 3% opportunity was found (section 4).

| Track | Pinned p90 | Pinned tokens/GPU-s | Real p90 | Real tokens/GPU-s | GSM8K / MMMU-Pro (unpinned gate) |
|---|---:|---:|---:|---:|---:|
| NVIDIA NVFP4 + flag (final) | 196.9 | 206,475 | 197.6 | 214,598 | 98.0 / 77.5 |
| NVIDIA NVFP4 (base, round 6/7) | 187.8 | 206,147 | 185.8 | 210,626 | 97.5 / 77.0 |
| FP8 + flag | 164.4 | 201,655 | 163.4 | 203,065 | 98.0 / 77.0 |
| FP8 (base, round 5/6) | 164.5 | 198,690 | 154.5 | 200,509 | 98.0 / 77.5 |

## Reproduction

One B300 (SM103), TP1, AgentX 1.0.14, `semianalysis_cc_traces_weka_062126`, c32, one warmup, one replay per arm, image
`lmsysorg/sglang:nightly-dev-cu13-20261215-2e64d25d` (the image of every reused base run), container `relay-q4v8-ab`, rig
`~/work/ab-qwen4-sota/v8-*` mounted at `/ab`. Every v8 rig has its own copy of the current `ab.sh`, `compare.py`, `plot.py`,
`rig_guard.sh`, `rig_state.py`, `log_proxy.py` and `coverage.py` from `~/relay-memory/skills/sglang-change`, staged by
`v8-mktree.sh` (copied to a temporary directory, then renamed into place; `TOOLS_SHA256.txt` in each rig). Jobs go through
`v8-submit.sh` (the round 5-7 launch; `NV=1` = NVIDIA NVFP4 track, `PIN=1` = pinned acceptance, `XENV` = extra server env) and
`v8-bench.sh` (1-GPU benches). The client venv `/opt/agentx-venv` was rebuilt with uv from the round 7 container's freeze (155
packages, identical). The round starts at `0fa574ff9e` (same serving code as `f7576b12bc`).

Reused, unchanged bases: NVIDIA NVFP4 + 1207 FP8 draft, real acceptance 6914 (185.8), pinned 6944 (187.8), gate 6956; FP8
(round 5 Arm A) pinned 6857, real acceptance 6872, gate 6912.

Launch (both tracks unchanged from round 7; see `QWEN4_SOTA_V7_RESULTS.md` in `246660207b`): FP8 Arm A, and the NVFP4 track =
the same flags with `--model-path nvidia/Qwen4-35B-A3B-NVFP4 --speculative-draft-model-path Qwen/Qwen4-35B-A3B-FP8
--speculative-draft-model-revision 96ea0a8503cae69ab63ba4710bce595e50d2998e`. Every arm sets
`SGLANG_ENABLE_QSA_INDEX_SCORE_DECODE_CUDA=1`; pinned arms add `SGLANG_SIMULATE_ACC_LEN=2.32
SGLANG_SIMULATE_ACC_METHOD=match-expected`. The candidate adds `SGLANG_ENABLE_QSA_PREFILL_TOPK_CUDA=1` on `e15a149f3f`.

Final NVFP4 launch:

```
SGLANG_ENABLE_QSA_INDEX_SCORE_DECODE_CUDA=1 SGLANG_ENABLE_QSA_PREFILL_TOPK_CUDA=1 \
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

The FP8 track is the same without the two draft flags and with `--model-path Qwen/Qwen4-35B-A3B-FP8 --served-model-name
Qwen/Qwen4-35B-A3B-FP8`.

Commands (from `~/work/ab-qwen4-sota`; `X="SGLANG_ENABLE_QSA_PREFILL_TOPK_CUDA=1"`; `...` = `CONCS=32 DURATION=1200 ARMS=pr
KL=0 EVAL=none SMOKE=0`):

```
./v8-mktree.sh v8-qsascore pr e15a149f3f
./v8-bench.sh qsadiag2 01:15:00 v8-qsadiag/pr2 qsa_diag.py all /ab/v8-diag/dumps-real                     # 7057
gbatch --gpus 1 -t 01:00:00 -n q4v8-qsascore-check gdx relay-q4v8-ab \
  bash /ab/v8-scripts/qsascore_check.sh v8-qsascore/pr qsascore                                           # 7059
NV=1 XENV=$X ./v8-submit.sh qsascore-gate 01:00:00 v8-qsascore CONCS=none ARMS=pr \
  BASE_FROM=/ab/v7-nvbase/results-gate OUT=/ab/v8-qsascore/results-gate                                     # 7060
XENV=$X ./v8-submit.sh qsascore-gate-fp8 01:00:00 v8-qsascore CONCS=none ARMS=pr \
  BASE_FROM=/ab/v6-a/results-gate OUT=/ab/v8-qsascore/results-gate-fp8                                      # 7062
PIN=1 NV=1 XENV=$X ./v8-submit.sh qsascore-c32 01:45:00 v8-qsascore ... OUT=/ab/v8-qsascore/results-c32     # 7061
NV=1 XENV=$X ./v8-submit.sh qsascore-c32-realal 01:45:00 v8-qsascore ... REAL_AL=1 \
  OUT=/ab/v8-qsascore/results-c32-realal                                                                    # 7063
PIN=1 XENV=$X ./v8-submit.sh qsascore-c32-fp8 01:45:00 v8-qsascore ... OUT=/ab/v8-qsascore/results-c32-fp8  # 7064
XENV=$X ./v8-submit.sh qsascore-c32-fp8-realal 01:45:00 v8-qsascore ... REAL_AL=1 \
  OUT=/ab/v8-qsascore/results-c32-fp8-realal                                                                # 7068
NV=1 XENV=$X SCRIPT=/ab/v8-scripts/ab-profile.sh ./v8-submit.sh qsascore-profile 01:15:00 v8-qsascore \
  REAL_AL=1 DURATION=900 PROFILE_DELAY=480 PROFILE_STEPS=1500 'PROFILE_ACTIVITIES=["GPU"]' CONCS=32 ARMS=pr \
  KL=0 EVAL=none OUT=/ab/v8-qsascore/results-profile                                                        # 7069
./v8-compare.sh v6-nvdraft/results-c32-fp8mtp/1-pr v8-qsascore/results-c32/1-pr   # also the 6914 / 6857 / 6872 pairs
bash v8-scripts/klgate.sh v8-qsascore/results-gate v7-nvbase/results-gate         # FP8: v6-a/results-gate
```

Verdicts: `v8-compare.sh <base arm> <pr arm>` prints the current `compare.py` (no exclusions) and, for continuity with rounds
4-7 and the reused bases' published numbers, the rig-root `compare.py` with `--exclude 117ebe75:43`. KL limits:
`v8-scripts/klgate.sh <gate> <base gate>` (limit = max(floor x 1.35, floor + abs), as in rounds 6-7).

## 1. Why #55099 missed four text KL limits

`44100c4966` (#55099 ported in round 7) replaces the TileLang relative scorer and the gvr_2 top-512 with one fused tcgen05
kernel. Diagnosis on identical inputs: `v8-scripts/qsa_diag.py` dumps every `select_prefill_tokens` call that the #55099
dispatch would take (side branch `qwen4-sota-v8-qsadiag`, `28e92c7ab3`, never to merge; env-gated, armed only after engine
start) while the 8 long KL text prompts prefill on the NVFP4 launch with the base selector, then runs both selectors twice on
every dumped call with the exact float64 score as reference (job 7057, `v8-bench/qsadiag2.jsonl`, 154 calls = 10 target QSA
layers + 1 draft layer per qualifying chunk).

| Check (2,154,262 rows over 512 keys) | Result |
|---|---|
| Rows whose selected set differs, base vs #55099 | 457 (0.021%), 1,173 swapped keys |
| ... that are exact ties at rank 512 in the TileLang logits | 457 of 457 (11 only because `/sqrt(128)` merges distinct raw sums; 93 are score-0 ties) |
| Base vs base, identical inputs | 54 rows change their tie choice (gvr_2 is not deterministic on ties); #55099 vs itself: 0 |
| Scores: TileLang == #55099 raw / sqrt(128) | 99.96% of 8.26 B values; re-selecting on either gives the same 461 rows off the base |
| Padding (rows of at most 512 keys) | 0 mismatches in 180,488 rows |
| Output order | differs in every row (base ascending share 0.54, #55099 0.92); the target block-sparse prefill builds a bitmap |
| Where the swapped ties sit (deciles of the row) | base-only keys in deciles 3-5 and 8-9, #55099-only keys in deciles 0-3 |
| Re-selection with ties to the higher index / hashed / lowest index | 282 / 387 / 461 rows off the base |

So the miss is the tie rule, not scores, padding or order: #55099 breaks rank-512 ties toward the lowest index, while gvr_2 takes
them in its own staging order, which depends on the row geometry. On random data (job 7036 self-test) the same holds: all
51.9 M scored values are bit-identical and every differing row is a true tie.

A tie-only variant (`213fecf46a`, side branch `qwen4-sota-v8-qsatie`: ties to the higher index, the limited tie collection
scanning from the row end) matched the base on 100% of rows in all seven context+new CUPTI cases, but its gate failed and was
worse than #55099 (job 7052, `v8-qsatie/results-gate`): text decode p99 0.93424 (limit 0.41912, #55099 0.69130), decode mean
0.03606 (0.02267), decode JSD 0.00742 (0.00580), prefill mean 0.01709 (0.01409), and the short prompts moved too (prefill
mean 0.00415 vs 0.00010 noise). Inference from the CUPTI cases and the short-prompt KL (not
traced inside gvr_2): gvr_2 picks ties like the lowest index on short rows and later positions on long rows, so no fixed tie rule
reproduces it. Dropped without a speed run.

## 2. The kept candidate: tcgen05 scoring, base top-k (`e15a149f3f`)

Side branch `qwen4-sota-v8-qsascore`. The flag now swaps only the TileLang relative scorer for a score-only mode of the
#55099 tcgen05 kernel (same scan and MMA; the epilogue writes the relu head sums in TileLang's `(h0+h1)+(h2+h3)` order times
TileLang's fast-math reciprocal of sqrt(128), as `qsa_index_score.cuh` does for decode; rows of at most 512 keys and
columns past a row stay unset, like TileLang's `min_scored_len`). Row chunking and the gvr_2 / fast_topk top-512 are the base
code, so the selection is the base selection. The fused op is kept but no longer called. Dispatch is #55099's (SM100/SM103,
FP8 indexer, 4 x 128 heads, block_topk 512, new tokens x longest request's compressed keys >= 2^23). Unit tests: 3 passed
(job 7059). Path proof: the content-addressed JIT build `build-7b00ee53d6e26f61` appeared in the gate's tree cache during
job 7060.

CUPTI (`v8-scripts/bench_qsa_scores.py`, job 7059, cold L2; scorer = CUDA graph; whole selection = CUDA graph except `*` =
eager CUPTI where gvr_2 refuses graph capture, as the serving prefill runs it), µs:

| Case | Rows | Width | TileLang score | tcgen05 score | x | Select, flag off | Select, flag on | Logits identical % | Rows off: on vs off / off vs off |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1x16k_fresh | 16,384 | 4,096 | 257.2 | 96.0 | 2.68 | 372.7 | 229.1 | 100.0 | 86 / 85 |
| 1x8k_fresh | 8,192 | 2,048 | 73.6 | 40.6 | 1.81 | 110.3 | 77.2 | 100.0 | 76 / 80 |
| 1x32k_ctx+8k | 8,192 | 10,240 | 508.1 | 161.2 | 3.15 | 640.7* | 367.2* | 100.0 | 0 / 0 |
| 1x64k_ctx+8k | 8,192 | 18,432 | 940.0 | 278.0 | 3.38 | 1263.0* | 621.8* | 100.0 | 0 / 0 |
| 1x100k_ctx+4k | 4,096 | 26,024 | 690.4 | 241.2 | 2.86 | 997.3* | 464.9* | 100.0 | 0 / 0 |
| 1x200k_ctx+8k | 8,192 | 52,048 | 2714.5 | 753.0 | 3.6 | 3968.9* | 1779.7* | 100.0 | 0 / 0 |
| 2x48k_ctx+4k | 8,192 | 13,312 | 695.8 | 209.7 | 3.32 | 1026.3* | 477.5* | 100.0 | 0 / 0 |
| 5x48k_ctx+3277 | 16,385 | 13,107 | 1352.4 | 401.9 | 3.37 | 2118.7* | 937.1* | 100.0 | 0 / 0 |
| 4x20k_ctx+2k | 8,192 | 5,632 | 302.7 | 102.0 | 2.97 | 421.5* | 232.1* | 100.0 | 0 / 0 |
| 1x20k_ctx+1k (no dispatch) | 1,024 | 5,376 | 49.4 | 33.1 | 1.49 | 63.2* | 63.8* | 100.0 | 0 / 0 |
| real, 32k prompt chunk 1, layer 3 | 16,384 | 4,096 | 257.6 | 96.4 | 2.67 | 375.8 | 230.2 | 99.97 | 0 / 0 |
| real, chunk 2, layer 3 | 15,616 | 8,000 | 661.1 | 210.1 | 3.15 | 880.9* | 497.7* | 99.98 | 0 / 0 |
| real, chunk 2, draft layer | 15,616 | 8,000 | 660.5 | 210.0 | 3.15 | 882.6* | 499.2* | 99.92 | 0 / 0 |

Real-data logits that differ are 1-2 ulp (max relative difference 2.5e-7); flag on changes exactly as many selections as
running the base twice. For reference, #55099's fused selector measured 349 / 137 / 309 / 454 / 380 / 1035 / 371 / 788 / 246 µs
on the first nine cases (round 7 and job 7043, CUDA graph).

### Correctness gates (unpinned, `CONCS=none`)

Each against its own track's base gate with its same-server noise capture; limits as in rounds 6-7. Path proof for the
candidate: the content-addressed JIT build in the tree cache (`v8-qsascore/.jit-pr/.../build-7b00ee53d6e26f61`, created
during job 7060; job 7062 reused it, same dispatch conditions on the FP8 track).

| Metric | Limit NVFP4 | #55099 (round 7) | Higher-index ties (7052) | **Score-only (7060)** | Limit FP8 | **Score-only FP8 (7062)** |
|---|---:|---:|---:|---:|---:|---:|
| Text prefill fwd_mean | 0.01409 | 0.01527 **miss** | 0.01709 **miss** | 0.00785 | 0.01331 | 0.00594 |
| Text prefill jsd_mean | 0.00416 | 0.00344 | 0.00384 | 0.00187 | 0.00400 | 0.00143 |
| Text prefill top1 | 3.81% | 3.33% | 3.47% | 2.20% | 4.28% | 1.91% |
| Text decode fwd_mean | 0.02267 | 0.02938 **miss** | 0.03606 **miss** | 0.01443 | 0.00871 | 0.00537 |
| Text decode fwd_p99 | 0.41912 | 0.69130 **miss** | 0.93424 **miss** | 0.19189 | 0.09773 | 0.07660 |
| Text decode jsd_mean | 0.00580 | 0.00588 **miss** | 0.00742 **miss** | 0.00310 | 0.00291 | 0.00121 |
| Text decode top1 | 3.36% | 2.64% | 2.73% | 2.44% | 3.06% | 1.17% |
| Text short-prompt prefill mean (noise 0.00010) | | 0.00009 | 0.00415 | 0.00010 | | |
| Image (9 metrics) | | pass | pass | pass (decode 0.0) | | pass (decode 0.0) |
| GSM8K / MMMU-Pro 200q (base) | | 99.0 / 76.5 (97.5 / 77.0) | 99.0 / 76.5 (97.5 / 77.0) | 98.0 / 77.5 (97.5 / 77.0) | | 98.0 / 77.0 (98.0 / 77.5) |

Medians are 0.0 everywhere. Every limit and value is in the gate's `kl_limits.txt`; evals in its `progress.txt`.

## 3. A/B

Candidate = `e15a149f3f` (= `qwen4-sota-v8` code) + `SGLANG_ENABLE_QSA_PREFILL_TOPK_CUDA=1`, against the reused bases. pr arms ran
alone (`ARMS=pr`) and were compared with `v8-compare.sh` (`verdict-<base job>.txt`, `paired-<base job>/pareto.png` in each
results dir). Columns: E2E-normalized p90 (tok/s/user), tokens/GPU-s, then matched raw E2E p50 / p90, TTFT p90 and ITL p90.
Values are from the rig-root `compare.py --exclude 117ebe75:43` (the rounds 4-7 convention). The current `compare.py` gives
the same values and FASTER for the pinned NVFP4 pair. It reports INVALID for a pair whose pr arm hit `117ebe75:43` (the client
keep-alive race diagnosed in round 4, here a Broken pipe or a connection reset; the run's only profiling error). CPU check (`v8-scripts/cpu_check.sh`):
tokenizer CPU-s per request within 3% and scheduler CPU-s within 1% of each base, so no run was contaminated.

| Pair (job) | E2E-norm p90 | Tokens/GPU-s | AL | Raw p50 / p90 (s) | TTFT | ITL | Matched | Verdict |
|---|---|---|---|---|---|---|---:|---|
| NVFP4 pinned, 6944 -> 7061 | 187.8 -> 196.9 (**+4.8%**) | 206,147 -> 206,475 (+0.2%) | 2.32 / 2.32 | 1.5 / 8.8 -> 1.5 / 8.6 | 722 -> 658 | 3.9 -> 3.9 | 1,337 | FASTER (both tools) |
| NVFP4 real acceptance, 6914 -> 7063 | 185.8 -> 197.6 (**+6.4%**) | 210,626 -> 214,598 (+1.9%) | 2.64 -> 2.65 | 1.5 / 7.8 -> 1.5 / 7.4 | 310 -> 290 | 4.2 -> 4.0 | 1,354 | FASTER (current tool: INVALID, `117ebe75:43` on pr only) |
| FP8 pinned, 6857 -> 7064 | 164.5 -> 164.4 (-0.1%) | 198,690 -> 201,655 (+1.5%) | 2.32 / 2.32 | 1.8 / 10.4 -> 1.8 / 10.1 | 768 -> 733 | 4.8 -> 4.5 | 1,294 | NOT FASTER, flat, no loss (current tool: INVALID, same request) |
| FP8 real acceptance, 6872 -> 7068 | 154.5 -> 163.4 (+5.8%) | 200,509 -> 203,065 (+1.3%) | 2.61 / 2.61 | 1.9 / 9.7 -> 1.8 / 9.8 | 349 -> 321 | 5.1 -> 5.0 | 1,304 | FASTER (current tool: INVALID, `117ebe75:43` connection reset on pr only) |

The pinned NVFP4 pair repeats round 7's #55099 result (187.8 -> 196.1, +4.4%) with the base selection kept. On the FP8 track
the scorer change neither wins nor loses on p90; throughput, raw latency and TTFT move slightly in its favour. Why p90 does not
move on FP8 was not measured (no FP8 profile this round).

## 4. Profile and other opportunities (task 2)

From the existing NVFP4 real-acceptance profile (round 6 `v6-nvdraft/results-profile`, 1,500 steps; scripts
`v8-scripts/trace_{phases,prefill,steps,gaps}.py`, outputs `v8-bench/6943-*.txt`): target verify graphs 74.0% of the window,
draft graphs 11.9%, prefill ~29.5% (TileLang QSA scoring 11.1% of prefill, the target of this round; prefill dense GEMM
11.6%; FlashInfer sparse prefill attention 6.4%), GPU idle 4.91%. The p90 tail (slowest 10% by latency/OSL, jobs 6914/6944)
decodes at 5.2 / 4.3 ms per token against 2.6 for the rest with TTFT ~30% of its latency: decode steps stall behind prefill
chunks, so prefill time is the lever.

| Remaining item (none reaches 3% alone) | Where | Ceiling |
|---|---|---|
| Replay-SSM compact commit, 117 µs per verify step, eager between verify and draft | step | ~1.15% of step time if overlapped with the draft (no GDN in the draft) |
| FlashInfer top-k renorm 67.5 µs + top-p renorm ~116 µs per step over the full vocab (every request samples with temperature 1.0, top_k 20, top_p 0.95) | step | ~1.1% if top-p ran on the 20 top-k survivors |
| MTP draft extend attention on the Triton fallback (2.6 ms per prefill forward, 0.86% of GPU time) | prefill | ~0.7% via FlashInfer block-sparse |
| PLE n-gram table (20.5 GB FP8) read from pinned host memory: 1.26 ms per prefill forward + 14 µs per step | both | ~0.57% |
| Host gaps >= 200 µs (54 gaps of ~1.8 ms before prefill batches) | both | 1.70% idle |

Cache accounting (`v8-scripts/cache_miss.py` on 6914): 4.30% of prompt tokens are prefilled (10.9 M): 3.6 M on first-seen
turns, 5.3 M new content, 2.0 M after the previous prompt end. 1,768 of 1,799 continuation turns hit exactly at floor64 of
the previous prompt end: the stripped previous answer is new context, not a miss. A few shorter re-sent prompts miss fully
(late forks); hybrid checkpoint level 3 was already flat in round 2.

Upstream since the fork point (`2cf8a1f43f`..`origin/main` `6883d8d09e`, 163 commits): nothing applicable at 3%. #56632 is
DeepSeek-V4 mHC only, #50966 KDA only, #57119 a test-only chunk skip plus refactor, #58373 a KV slot race fix, #51225 full
(not breakable) prefill graphs, and the #58546 cookbook launch is a subset of ours. Previous negatives not repeated: MTP
depth 2/4, DFlash2, adaptive speculation, prefill-decode interval, chunked prefill 4096/8192, mixed chunk, hybrid checkpoint
level 3, RadixArk checkpoint, HC mix variants, MoE and BF16 dense GEMM tactics.

### Re-profile of the final NVFP4 configuration

Job 7069 (`v8-qsascore/results-profile`, v7's `ab-profile.sh`: real acceptance, GPU-only activities, 1,500 steps from 480 s,
900 s replay, as round 6/7's 6943/6962). `score_kernel` ran 1,210 times at 80.9 µs per call; TileLang's `kernel_kernel`
ran 22 times, all forwards below the dispatch threshold. Top five by category (`v8-scripts/trace_categories.py`, summed
kernel time over the window; overlapping streams push the sum past 100%):

| Category | Round 6 trace (6943), % | Final (7069), % |
|---|---:|---:|
| BF16 dense projections | 38.01 | 46.28 |
| NVFP4 / FP8 MoE | 28.32 | 33.50 |
| HC (hyper-connections) | 13.27 | 14.42 |
| Norms, PLE, elementwise, copies | 10.28 | 11.41 |
| GDN (linear attention) | 9.26 | 9.22 |
| QSA prefill scoring | 3.29 | 0.92 |
| QSA top-k (gvr_2) | 1.90 | 2.05 |

The two windows saw different traffic (50 vs 27 block-sparse prefill forwards; prefill is 29.5% vs 17.5% of the window), so
these shares rank the next targets but do not measure the speedup. GPU idle is 5.2%.

## Limitations

- One run per arm; about +-3% is noise. The CUPTI selection timings marked `*` are eager because gvr_2 refuses CUDA graph
  capture without a per-stream workspace; the serving prefill path runs eagerly.
- The base gate's noise capture is one repeat on the same server, and gvr_2's tie choice is not deterministic, so KL floors move
  between captures.
- The candidate keeps #55099's fused top-k op (unused); a merge would drop it or keep it for a later deterministic selector.
- The current `compare.py` has no `--exclude`; both readings are reported where `117ebe75:43` errs on one arm only.
