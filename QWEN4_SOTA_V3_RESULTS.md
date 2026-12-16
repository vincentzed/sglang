# Qwen4-35B-A3B-FP8 on B300: v3 hill-climb round (temporary, delete before merge)

Branch `qwen4-sota-v3` (vincentzed/sglang). One B300 (SM103), TP1. Workload: AgentX replay
(`semianalysis_cc_traces_weka_062126`, agentx 1.0.14), c32, 1200 s per arm, warmup 1, one run per arm.
Image `lmsysorg/sglang:nightly-dev-cu13-20261215-2e64d25d` (torch 2.15.0+cu134, flashinfer 0.7.7,
sglang-kernel 0.4.12), container `relay-q4v3-ab`. Rig `~/work/ab-qwen4-sota/v3-*` (mounted at `/ab`), each
result under the rig's `results-*` dir. Arm A = `2b2a44e9ad` (= fork/qwen4-sota-v2) with the v2 launch plus
`--strip-thinking-cache`.

**Result:** against Arm A at AgentX c32 (pinned AL 2.32, one run per arm), the v3 head with a 131,072-row draft
token map moves E2E-normalized p90 interactivity 94.5 -> 98.0 tok/s/user (+3.8%, compare.py FASTER) at flat
throughput, 176,071 -> 176,299 tokens/GPU-s (+0.1%). With real acceptance the draft accepts as well as before
(AL 2.62 -> 2.63) and the pair reads 92.1 -> 93.6 (+1.6%) and 176,422 -> 180,295 (+2.2%). The gate passes (text KL
decode-TF p99 0.22885 against a 0.306 limit, image KL 0.0, GSM8K 98.0 -> 99.0, MMMU-Pro 77.0 -> 78.5). The only
code change is open #58651, cherry-picked. Every target-side kernel candidate either failed the image-KL gate (#55227
as merged, #53986, #53258, MoE finalize mode 2) or measured flat (#55227 without its M<=32 mix, BF16 GEMM autotune to
M = 32, both together).

## Trees

| Tree | SHA | What | Where |
|---|---|---|---|
| Arm A | `2b2a44e9ad` | round-2 best stack (v2 head) | qwen4-sota-v3 |
| #58651 cherry-pick | `daace09733` | open #58651 `04eb18698a` (kaitzu868): EAGLE topk=1 chain fast path keeps working with a hot-token map | qwen4-sota-v3 (kept) |
| #55227 merge | `f594faaaf5` | Arm A + merge of open #55227 `de50fe30c4` (LiRunGuo); conflicts with opt1 resolved to opt1's `kApplyThreads` helper (same thread counts) | local branch `v3-hc55227` |
| #55227 minus M<=32 mix | `2165f4ac66` | `f594faaaf5` with `hc_mix_splitk` kept at M <= 24 | local branch `v3-hc55227` |
| #53986 merge | `a2a504ded3` | Arm A + merge of open #53986 `3d133cc3cf` (leonardHONG); conflicts resolved as unions | local branch `v3-hc53986` |
| #53258 merge | `c554154466`, fix `1acf528d87` | Arm A + merge of open #53258 `4c4a6fe42e` (leonardHONG); decode top-k stays opt2's gvr_2 call; the fix sends the non-fast decode branch through the PR's deterministic helper and points its dispatch test at the kept call | local branch `v3-qsa53258` |
| bf16m32 | `ef8a0e5a0c` | Arm A + autotuned FlashInfer CuTe DSL BF16 GEMMs up to M = 32 under CUDA graphs (was 16) | local branch `v3-bf16m32` |
| combo | `5db44bb619` | Arm A + `2165f4ac66` + bf16m32 | local branch `v3-combo` |
| format | `f303205387` | black/ruff formatting of the cherry-pick (pre-commit), no code change | qwen4-sota-v3 |
| final | branch head | `f303205387` + this file; code = the measured `daace09733` plus the formatting commit | qwen4-sota-v3 |

The side branches stay local (the round pushes only `qwen4-sota-v3`). Measured trees are `git archive` copies under
each rig's `pr/` (`TREE_SHA` inside).

## Launch

Every arm (v2 launch + `--strip-thinking-cache`):

```
python3 -m sglang.launch_server --trust-remote-code --model-path Qwen/Qwen4-35B-A3B-FP8 \
  --served-model-name Qwen/Qwen4-35B-A3B-FP8 --tp 1 --qsa-indexer-dtype fp8_e4m3 \
  --linear-attn-prefill-backend flashinfer --linear-attn-decode-backend flashinfer \
  --mamba-ssm-dtype bfloat16 --enable-linear-replayssm-spec --max-running-requests 128 \
  --max-mamba-cache-size 1024 --speculative-algorithm NEXTN --speculative-num-steps 3 \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 --reasoning-parser qwen4 \
  --tool-call-parser qwen4 --enable-cache-report --kv-cache-dtype fp8_e4m3 --enable-metrics \
  --strip-thinking-cache
```

The final configuration adds `--speculative-token-map <hot_swerank_131072.pt>` (how the map is built:
"Draft token map" below). Speed arms add `SGLANG_SIMULATE_ACC_LEN=2.32 SGLANG_SIMULATE_ACC_METHOD=match-expected`;
real-acceptance arms (`REAL_AL=1`) and every correctness gate run unpinned. Launch-flag candidates append their flag.

Jobs were submitted with `~/work/ab-qwen4-sota/v3-submit.sh <name> <time> <rig> VAR=value ...` (one `gbatch --gpus 1 ...
gdx relay-q4v3-ab env MODEL=... SERVER_ARGS="<launch above>" ... bash /ab/ab.sh` per job; `EXTRA_ARGS` appends flags).
Host-side comparisons against another rig's arm: `~/work/ab-qwen4-sota/v3-compare.sh <base arm dir> <pr arm dir>`
(compare.py on the two dirs).

## Correctness gates (unpinned; vs Arm A's gate base, job 6737: GSM8K 98.0, MMMU-Pro 77.0)

KL = llm-parity-kl decode-mode teacher-forced; text noise floor decode-TF p99 0.22684 (limit 0.306); image decode-TF
noise floor 0.0 (limit p99 0.02; prefill top-1 limit 2.14%). GSM8K and MMMU-Pro are 200 q greedy; MMMU-Pro bar about 4.2 points at 77%
(one standard error of the difference), GSM8K bar 1.5 points.

| Candidate | Job | Unit tests | Text KL decode-TF p99 | Image KL | GSM8K | MMMU-Pro | Verdict |
|---|---|---|---|---|---|---|---|
| #55227 merge | 6739 | 71 passed | 0.19075 | FAIL: decode-TF p99 0.07242 | 98.0 | 76.5 | **FAIL** |
| #55227 minus M<=32 mix | 6747 | (as 6739) | 0.27122 | 0.0 | 98.5 | 76.0 | PASS |
| #53986 merge | 6740 | 69 passed, 23 subtests | FAIL: 0.32262 | FAIL: prefill top-1 5.15%, decode-TF p99 0.59545 | 97.0 | 79.5 | **FAIL** |
| #53258 merge + fix | 6756 | rc=0 (first run 6741: 3 failed, see verdicts) | 0.25128 | FAIL: prefill top-1 4.90%, decode-TF p99 0.49581 | 98.0 | 79.5 | **FAIL** |
| 32k token map + #58651 | 6742 | rc=0 | 0.18643 | 0.0 | 98.5 | 74.0 | PASS |
| 131k token map + #58651 | 6771 | (as 6742) | 0.22885 | 0.0 | 99.0 | 78.5 | PASS |
| bf16m32 | 6757 | none | 0.28141 | 0.0 | 98.5 | 76.5 | PASS |
| combo (#55227 minus M32 + bf16m32) | 6769 | rc=0 | 0.25095 | 0.0 | 99.0 | 76.5 | PASS |
| `--prefill-decode-interval 1` (+32k map) | 6764 | none | 0.21544 | 0.0 | 98.5 | 77.5 | PASS |
| `--enable-mixed-chunk` | 6758 | none | 0.21279 | 0.0 | 0.0 (server crashed) | not run | **FAIL** |
| `SGLANG_OPT_QWEN_MOE_FINALIZE_GATE_MODE=2` (+32k map) | 6766 | none | 0.15698 | FAIL: prefill top-1 5.20%, decode-TF p99 0.69880 | 99.0 | 76.5 | **FAIL** |
| `--speculative-adaptive` (+131k map) | 6783 | none | 0.16474 | 0.0 | 98.5 | 78.0 | PASS |

The image set's decode-TF noise floor is exactly 0 (the base's second capture matches its first), so a change to the
target's numerics on the paths those 8 prompts exercise fails it; every target-side kernel candidate this round that was not bit-exact failed
there (#55227's M<=32 split-K mix, #53986, #53258, MoE mode 2). Changes that only touch the draft or the scheduler, and
bf16m32's M 17-32 GEMMs, passed with image KL 0.0.

## AgentX A/B (c32, pinned AL 2.32 unless noted, one run per arm)

Arm A ran twice (jobs 6736 and 6750, 94.0 / 174,992 and 94.5 / 176,071) because both runs hit the same client-side
`ClientOSError(32, 'Broken pipe')` on conversation 117ebe75 turn 43 in the profiling phase (the request round-2 runs
6705 and 6712 also lost). compare.py marks a point INVALID when only one arm has that error, so the verdict column says
when the flag comes from it; the retry 6750 is the base for every pinned row. Real-acceptance rows compare with Arm A's
real-acceptance run 6752.

| Step | Jobs | E2E-norm p90 tok/s/user | tokens/GPU-s | matched E2E p50 / p90 s | TTFT p90 ms | ITL p90 ms | AL | compare.py | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| A -> #55227 minus M32 mix | 6750, 6748 | 94.5 -> 95.8 (+1.3%) | 176,071 -> 176,586 (+0.3%) | 2.6 / 16.5 -> 2.6 / 16.5 | 968 -> 967 | 8.1 -> 8.3 | 2.32 / 2.32 | INVALID (base-only client error) | flat, dropped |
| A -> 32k map + #58651 | 6750, 6749 | 94.5 -> 100.2 (+6.0%) | 176,071 -> 177,146 (+0.6%) | 2.6 / 16.5 -> 2.4 / 15.6 | 968 -> 925 | 8.1 -> 8.0 | 2.32 / 2.32 | INVALID (base-only client error) | faster pinned, but see real AL |
| A -> 32k map, **real AL** | 6752, 6753 | 92.1 -> 88.8 (-3.5%) | 176,422 -> 176,228 (-0.1%) | 2.6 / 15.8 -> 2.6 / 16.7 | 531 -> 483 | 9.0 -> 9.2 | **2.62 -> 2.30** | INVALID (pr-only client error) | slower, dropped |
| A -> bf16m32 | 6750, 6763 | 94.5 -> 94.8 (+0.3%) | 176,071 -> 176,657 (+0.3%) | 2.6 / 16.5 -> 2.6 / 16.8 | 968 -> 993 | 8.1 -> 8.2 | 2.32 / 2.32 | NOT FASTER | flat, dropped |
| A -> combo (#55227 minus M32 + bf16m32) | 6750, 6770 | 94.5 -> 94.6 (+0.2%) | 176,071 -> 176,796 (+0.4%) | 2.6 / 16.5 -> 2.5 / 16.3 | 968 -> 995 | 8.1 -> 8.3 | 2.32 / 2.32 | NOT FASTER | flat, dropped |
| 32k map -> + `--prefill-decode-interval 1` | 6749, 6765 | 100.2 -> 100.8 (+0.6%) | 177,146 -> 177,887 (+0.4%) | 2.4 / 15.6 -> 2.3 / 15.2 | 925 -> 1,024 | 8.0 -> 7.9 | 2.32 / 2.32 | INVALID (pr-only client error) | flat, dropped |
| A -> MTP depth 4, **real AL** | 6752, 6768 | 92.1 -> 87.2 (-5.4%) | 176,422 -> 177,732 (+0.7%) | 2.6 / 16.2 -> 2.7 / 15.2 | 531 -> 465 | 9.0 -> 9.5 | 2.62 -> 2.87 | SLOWER | dropped |
| A -> MTP depth 2, **real AL** | 6752, 6774 | 92.1 -> 97.4 (+5.8%) | 176,422 -> 182,770 (+3.6%) | 2.7 / 16.1 -> 2.5 / 14.6 | 531 -> 484 | 9.0 -> 8.6 | 2.62 -> 2.29 | INVALID (pr-only client error) | faster |
| **A -> 131k map + #58651** | 6750, 6772 | **94.5 -> 98.0 (+3.8%)** | **176,071 -> 176,299 (+0.1%)** | 2.6 / 16.5 -> 2.5 / 16.5 | 968 -> 978 | 8.1 -> 8.1 | 2.32 / 2.32 | **FASTER** | **kept** |
| A -> 131k map, **real AL** | 6752, 6773 | 92.1 -> 93.6 (+1.6%) | 176,422 -> 180,295 (+2.2%) | 2.6 / 16.1 -> 2.6 / 14.5 | 531 -> 514 | 9.0 -> 8.8 | **2.62 -> 2.63** | INVALID (pr-only client error) | acceptance kept |
| 131k map -> + MTP depth 2, **real AL** | 6773, 6785 | 93.6 -> 95.2 (+1.7%) | 180,295 -> 183,947 (+2.0%) | 2.6 / 14.5 -> 2.5 / 14.5 | 514 -> 505 | 8.8 -> 8.5 | 2.63 -> 2.28 | INVALID (base-only client error) | inside noise, not adopted |
| A -> 131k map + MTP depth 2, **real AL** | 6752, 6785 | 92.1 -> 95.2 (+3.4%) | 176,422 -> 183,947 (+4.3%) | 2.6 / 16.1 -> 2.4 / 14.5 | 531 -> 505 | 9.0 -> 8.5 | 2.62 -> 2.28 | FASTER | see verdicts |
| 131k map -> + MTP depth 1, **real AL** | 6773, 6786 | 93.6 -> 96.5 (+3.2%) | 180,295 -> 178,735 (-0.9%) | 2.6 / 14.3 -> 2.5 / 15.5 | 514 -> 483 | 8.8 -> 8.3 | 2.63 -> 1.76 | FASTER (p90 only) | not adopted (verdicts) |
| 131k map -> + `--speculative-adaptive`, **real AL** | 6773, 6784 | 93.6 -> 92.6 (-1.0%) | 180,295 -> 177,650 (-1.5%) | 2.6 / 14.5 -> 2.4 / 16.0 | 514 -> 478 | 8.8 -> 8.9 | 2.63 -> 2.74 | FLAT (NOT FASTER) | dropped |

**Final A/B (Arm A `2b2a44e9ad` vs the v3 head):** jobs 6750 vs 6772, the 131k-map row above (pinned): 94.5 -> 98.0
E2E-norm p90 (+3.8%), 176,071 -> 176,299 tokens/GPU-s (+0.1%), compare.py FASTER; real-acceptance pair 6752 vs 6773.
The head's code is the measured tree `daace09733` plus the formatting-only commit, so the arm was not run again (one
run per arm). Final gate: job 6771 (PASS, row above).

c32 is not KV-bound: running average 5.3-5.8 of 32 and queue 0 in every finished arm's run.txt.

## Draft token map

`--speculative-token-map` is sglang's existing FR-Spec hot-vocabulary path for EAGLE/NEXTN drafts: the draft's
lm_head keeps only the listed rows and its top-k indices are mapped back to target ids; verification is unchanged, so
it cannot change the output, only acceptance. It works for Qwen4's NEXTN draft as is. Without open #58651 a map turns
off the topk=1 chain fast path, so the map ships with that cherry-pick.

Maps (`~/work/ab-qwen4-sota/v3-tokmap/`, scripts in `~/work/ab-qwen4-sota/v3-scripts/`, CPU only, in the container):

1. `build_token_map.py /ab/v3-tokmap 2000 1000`: token frequency of the assistant turns (content + tool-call
   arguments) of the first 2,000 rows of `nebius/SWE-rebench-openhands-trajectories`, Qwen4 tokenizer; all 33 special
   tokens always kept. `hot_freq_32768.pt` = top 32,768: 99.3% of the held-out 1,000 rows' tokens (BPE-rank prefix of
   the same size: 92.1%). All 44,729 tokens seen: 99.7%.
2. The 32k map lost real acceptance on AgentX (2.62 -> 2.30), so job 6767 logged 980 finished requests of an Arm A
   replay (`--log-requests --log-requests-level 3`, real AL 2.635) and `outlog_coverage.py /ab/v3-outlog/reqlog
   /ab/v3-tokmap` measured each map against the 725,064 generated tokens: 32k map 91.2% (the model writes Chinese
   reasoning tokens such as `为什么`, `选择`, `？` on these prompts), all SWE-rebench tokens 93.6%, the SWE-rebench set
   padded with the lowest BPE ranks to 98,304 rows 97.7%, to 131,072 rows 99.80%, to 163,840 rows 99.94%
   (`agentx_output_coverage.json`). The AgentX outputs only chose the size; the map's contents come from SWE-rebench
   and BPE rank order.
3. `hot_swerank_131072.pt` (131,072 rows, 53% of the 248,320-row head) is the one kept.

## Where the time goes after the round (v3 head + 131k map, c32)

GPU-only torch profile, job 6781 (`v3-map131k/results-profile`, `v3-scripts/ab-profile.sh` = ab.sh + a profile of
1,500 forward steps 480 s into a 900 s pinned replay; `v3-scripts/prof_share.py`, full table in
`v3-scripts/profile_map131k_share.txt`). Window 8.29 s, GPU busy 98.4%, host gaps 1.6%; kernel shares sum past 100%
because of PDL and stream overlap.

| Kernel | Share | us/call |
|---|---|---|
| BF16 dense warp split-K linears (GDN, attention, shared expert, FlashInfer `dense_bf16_gemm_warp_splitk`) | 20.9% | 6.2 |
| HC mix split-K pair (`dense_bf16_gemm_sm100_splitk_epilogue`) | 17.4% | 5.3 |
| MoE FC1 + FC2 (trtllm-gen FP8 `bmm_*`, six tile variants) | 22.9% | 11-23 |
| MoE small kernels: finalize 4.8%, gate-sigmoid-mul-add 4.7%, activation 4.3%, input quant 3.8%, routing 3.6%, shared-expert act 2.2%, router 1.7% | 25.1% | 2-6 |
| HC combine (split gate 5.5% + apply 2.8%) + grouped Gemma RMSNorm 3.6% | 11.8% | 1.8-3.5 |
| Draft lm_head, 131,072 rows (`nvjet_sm103_tst_128x8`, 3 per step) | 4.6% | 85.0 |
| QSA scoring (TileLang `kernel_kernel`) + gvr_2 decode top-k | 6.1% | 20.2 / 10.1 |
| GDN ReplaySSM spec + verify conv | 5.8% | 7.1 / 3.6 |
| Target lm_head (`nvjet_sm103_tst_192x8`) | 2.2% | 157.8 |

The token-map path ran: the draft head is 85.0 us per call (156 us with the full vocabulary, round-2 profile) and
#58651's `_draft_topk1_finalize_kernel` ran 2,994 times. #55227's path also ran in its own profile (job 6762,
`v3-hc55227b/results-profile`): `hc_combine_norm_decode_kernel` 25,330 calls at 3.0 us plus the gate on the side stream
at 4.9 us, replacing split combine + RMSNorm; it still measured flat end to end.

## Candidate 3: BF16 dense linears at decode M

`v3-scripts/bench_bf16_linears.py` (CUPTI, `bench_gpu_time_with_cupti`, CUDA graph, cold L2; output
`v3-scripts/bench_bf16_linears.jsonl`, job 6744) at Qwen4's TP1 shapes. Arm A's dispatch: M <= 16 under a CUDA graph ->
FlashInfer `mm_bf16` cute-dsl, autotuned; M 17-48 -> sglang TGV when its shape rule allows, else cuBLAS.

- M <= 16: the serving path (cute-dsl) is the fastest backend measured on every shape except GDN in_proj at M = 2, 8, 12 and
  16, where cuBLAS is 0.1-0.6 us faster.
- M 20-32: cute-dsl or cuDNN beat TGV/cuBLAS by up to 2.8 us per call (GDN in_proj 12352x2048: 11.2 -> 10.1 us;
  o_proj 2048x4096: 7.1 -> 6.0 us; shared gate_up 1024x2048: 4.7-5.8 -> 3.5 us; QSA index_qk 640x2048: 5.8-5.9 ->
  3.0-3.4 us; shared down_proj only 0.03-0.06 us), 153-197 us per verify step summed over the layers with the best
  backend per shape (109-160 us with cute-dsl alone).
- No backend (cuBLAS, cuDNN, CUTLASS, TGV, tinygemm, cute-dsl, DeepGEMM `bf16_gemm_nt`) runs GDN in_proj below 9.9 us.

bf16m32 moved M 17-32 to the autotuned cute-dsl path; it passed the gate and measured flat (+0.3% / +0.3%).

## Verdicts

- **#55227 (HC decode combine/norm at hidden 2048, M <= 32): dropped.** As merged it fails the image-KL gate (decode-TF
  p99 0.07242 > 0.02). Without its M<=32 split-K mix (`2165f4ac66`) the gate passes with image KL 0.0 and the
  path runs, but it is flat (+1.3% / +0.3%), alone and together with bf16m32 (+0.2% / +0.4%). opt1's split combine
  (`e431ffe558`) is the same thread-count change as #55227's and stays on the branch.
- **#53986 (fused HC combine/norm + tcgen05 hc_mix): dropped.** Fails text KL (p99 0.32262 > 0.306) and image KL
  (prefill top-1 5.15%). Not measured for speed.
- **#53258 (QSA FlashInfer block-sparse prefill, metadata caching, gvr_2 top-k): dropped.** After the merge fix its
  unit tests pass (test_eagle_binding's two subtest failures are pre-existing: the same on Arm A, job 6755), but it fails
  image KL (prefill top-1 4.90%, decode-TF p99 0.49581). opt2's gvr_2 decode top-k (`f24058ab3c`) stays; both call the
  same FlashInfer kernel for decode.
- **Draft lm_head via `--speculative-token-map`: kept, with a 131,072-row map and the #58651 cherry-pick.** Pinned
  +3.8% E2E-norm p90 (FASTER) at flat throughput; real acceptance unchanged (2.62 -> 2.63). The 32,768-row map was
  faster pinned (+6.0%) but cut real acceptance to 2.30 and measured -3.5% unpinned, so it was dropped.
- **BF16 dense linears (candidate 3): dropped.** At decode M <= 16 the dispatch already runs the fastest kernel measured;
  moving M 17-32 to the autotuned cute-dsl path passed the gate and measured flat (+0.3% / +0.3%).
- **MTP depth (real acceptance):** depth 4 is slower (-5.4% p90, AL 2.87). Depth 2 beat Arm A in both real-AL runs
  (no map: +5.8% / +3.6%; with the map: +3.4% / +4.3%, FASTER), but against the kept depth-3 + map arm it is +1.7% /
  +2.0%, inside the noise band, so the launch keeps depth 3. Depth 1 with the map reads +3.2% p90 / -0.9% throughput
  against depth 3 + map (compare.py FASTER on p90 only, just past the band) at AL 1.76; not adopted on one real-AL run
  per arm and no gate run for it.
- **`--speculative-adaptive`: dropped** (gate passes; real-AL flat, -1.0% / -1.5% against depth 3 + map).
- **`--prefill-decode-interval 1`: dropped** (gate passes; flat, +0.6% / +0.4% on top of the 32k map).
- **`--enable-mixed-chunk`: dropped**, the server crashes in the breakable prefill graph (device-side assert, then
  CUBLAS_STATUS_EXECUTION_FAILED in the PLE forward) once GSM8K starts.
- **MoE finalize mode 2 (`SGLANG_OPT_QWEN_MOE_FINALIZE_GATE_MODE=2`, existing opt-in): dropped**, fails image KL
  (prefill top-1 5.20%). Mode 1 already failed it in #55496's own gate.

## Not done (next candidates)

- **MTP depth 2 with the 131k map.** Real-AL runs say +3.4% / +4.3% over Arm A (FASTER) and +1.7% / +2.0% over depth 3
  + map; a 3600 s real-AL pair would settle whether it clears the noise band. Golden pinned ALs (2.06 / 2.32) undercount
  this workload's real acceptance (2.29 / 2.62), so depth is only comparable unpinned.
- **The image-KL gate blocks every non-bit-exact target kernel.** Its noise floor is 0.0, so a reordered reduction on the
  paths the 8 image prompts reach fails it (#55227's M<=32 mix, #53986, #53258, MoE mode 2). The largest target costs left
  are the HC mix split-K pair (17.4%, two kernels of 5.3 us per mix), the MoE small kernels
  (25%) and the BF16 split-K linears (20.9%). A win there needs either a bit-exact fusion (same accumulation order, fewer
  launches) or an owner decision that a calibrated image-KL floor, not exact equality, is the bar.
- **Bit-exact trims are below the noise floor one at a time.** #55227 minus its mix change and bf16m32 each save
  measurable kernel time (profile above; 109-160 us per verify step at M 20-32 for bf16m32's cute-dsl path by the CUPTI
  bench) but neither alone nor together moved E2E more than +1.3%. They need a longer run (3600 s) or a stack of several to show.
- **Prefill.** `_sparse_gqa_chunk_prefill` is still the largest prefill kernel (1.8 ms per call in the profile); #53258's
  FlashInfer path is faster but changes numerics. A BF16-Q variant of it was not tried.
- **Arm A's client-side Broken pipe** on conversation 117ebe75 turn 43 recurs (both Arm A runs, several arms); it flags
  compare.py INVALID whenever one arm hits it and the other does not. It is raised on the client (aiohttp `ClientOSError`); fixing it in
  agentx or excluding that request in compare.py would make one-run verdicts valid again.

## Refused by a hook

- `git revert e431ffe558` (drop opt1 before merging #55227) was refused by the safety hook (a measured perf commit is
  reverted only on Vincent's say-so). Not worked around: the merges kept opt1/opt2 in their conflict hunks, and opt1 and
  opt2 stay on the branch. The two HC PRs and #53258 were dropped on their own gates, so no drop of opt1/opt2 was needed.

## Round 2 (kept from QWEN4_SOTA_V2_RESULTS.md, deleted on this branch)

- v2 trees: main `2cf8a1f43f`; stack `6a3963065e` = main + #55440 `0605865545` + #55496 `b8c8b55092` + #55441
  `927c54b0d9` + #55481 `ee50fb78ba` + #55489 `f48529fb6a` + #55533 `b9794bfcf2` + #55680 `25184bdae8`; opt1 split HC
  combine at 4x2048 `e431ffe558`; opt2 gvr_2 decode top-k `f24058ab3c`; opt4 prompt-end recurrent state under
  `--strip-thinking-cache` `8b0f9a30e0`; PD gate fix `ca8c84ac97`; opt3 (`d2b6a8935e`) reverted in `2b2a44e9ad`.
- v2 final A/B (main -> v2 + `--strip-thinking-cache`, jobs 6639 / 6715): E2E-norm p90 57.0 -> 96.6 (+69.5%),
  tokens/GPU-s 154,546 -> 175,715 (+13.7%); gate vs main (6713) passed.
- Upstream from round 2: #58648 (draft, stacked on #55555), the `--strip-thinking-cache` prompt-end layer.
