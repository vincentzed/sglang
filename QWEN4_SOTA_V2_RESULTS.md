# Qwen4-35B-A3B-FP8 on B300: v2 hill-climb round (temporary, delete before merge)

Branch `qwen4-sota-v2` (vincentzed/sglang). One B300 (SM103), TP1. Workload: AgentX replay
(`semianalysis_cc_traces_weka_062126`, agentx 1.0.14), 1200 s per arm, warmup 1, one run per arm.
Image `lmsysorg/sglang:nightly-dev-cu13-20261215-2e64d25d` (torch 2.15.0+cu134, flashinfer 0.7.7,
sglang-kernel 0.4.12). Rig `~/work/ab-qwen4-sota/v2-*`, results under each `results-*` dir.

**Result:** against main at AgentX c32 (pinned AL 2.32, one run per arm), the branch with `--strip-thinking-cache`
moves E2E-normalized p90 interactivity 57.0 -> 96.6 tok/s/user (+69.5%) and throughput 154,546 -> 175,715
tokens/GPU-s (+13.7%); TTFT p90 1,705 -> 954 ms, ITL p90 13.7 -> 8.3 ms. Correctness gate vs main passes (text and
image KL, GSM8K 99.0 -> 98.0, MMMU-Pro 77.0 -> 75.5, inside their bars). Almost all of it is opt4: each follow-up
turn now resumes at the previous prompt's end, which halves the prefilled tokens.

## Trees

| Tree | SHA | What |
|---|---|---|
| main | `2cf8a1f43f` | origin/main at the start of the round |
| stack | `6a3963065e` | main + #55440 `0605865545` + #55496 `b8c8b55092` + #55441 `927c54b0d9` + #55481 `ee50fb78ba` + #55489 `f48529fb6a` + #55533 `b9794bfcf2` + #55680 `25184bdae8` |
| opt1 | `e431ffe558` | split HC combine for 4x2048 rows |
| opt2 | `f24058ab3c` (measured as `5de1297079` = stack + opt2) | QSA decode top-k through FlashInfer gvr_2 |
| opt3 | `d2b6a8935e` (measured as `af73f51019` = stack + opt3 + test fix) | Qwen4 override: hybrid checkpoint level 3 |
| test fix | `8c9f4d6ede` | Qwen4 override test config lacked the Mamba sizing fields (failed on the stack) |
| opt4 | `8b0f9a30e0` (measured as `cec64a0ff4` = stack + opt4) | publish the prompt-end recurrent state under `--strip-thinking-cache` |
| level fix | `d9b23dd4a8` (same content as the measured `416e5d6476`) | Qwen4 override keeps level 2 under `--strip-thinking-cache` (at level 3 a retracted re-prefill publishes outputs the finish frees) |
| final | measured at `416e5d6476`, launched with `--strip-thinking-cache` | everything above |
| PD gate fix | `ca8c84ac97` (branch HEAD) | strip-thinking prompt-end publication on unified servers only (PD decode workers keep deferring); docs and help text; no effect on this unified launch |
| opt5 (not merged) | open upstream #55555 `73cd63d393` (measured as `8a137e29f3` = stack + #55555) | `--enable-hybrid-cache-prompt-end-checkpoint` |

Merge notes: #55440 and #55496 conflicted on `_consume_pre_quant_ready` (kept #55440's newer
`ready` signature and ported #55496's test to it). #55680's QSA output-gate fusion is already on main
(it landed with #55684), so that merge changes no content. #55441's default (`mamba_full_memory_ratio
0.4`) does not apply to this launch, which pins `--max-mamba-cache-size 1024`.

## Launch (every arm unless noted)

```
python3 -m sglang.launch_server --trust-remote-code --model-path Qwen/Qwen4-35B-A3B-FP8 \
  --served-model-name Qwen/Qwen4-35B-A3B-FP8 --tp 1 --qsa-indexer-dtype fp8_e4m3 \
  --linear-attn-prefill-backend flashinfer --linear-attn-decode-backend flashinfer \
  --mamba-ssm-dtype bfloat16 --enable-linear-replayssm-spec --max-running-requests 128 \
  --max-mamba-cache-size 1024 --speculative-algorithm NEXTN --speculative-num-steps 3 \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 --reasoning-parser qwen4 \
  --tool-call-parser qwen4 --enable-cache-report --kv-cache-dtype fp8_e4m3 --enable-metrics
```

Speed arms add `SGLANG_SIMULATE_ACC_LEN=2.32 SGLANG_SIMULATE_ACC_METHOD=match-expected`.
Correctness arms run unpinned. The opt4 and final arms add `--strip-thinking-cache`; the opt5 arm adds
`--enable-hybrid-cache-prompt-end-checkpoint`.
DFlash2 arms replace the NEXTN flags with `--speculative-algorithm DFLASH --speculative-draft-model-path
RadixArk/Qwen4-35B-A3B-Dflash2 --speculative-dflash-block-size 8 --speculative-draft-kv-cache-dtype bf16
--speculative-use-block-verification` and run with real acceptance (`REAL_AL=1`) on both arms.

## Correctness gates (unpinned; KL = llm-parity-kl decode-mode teacher-forced, GSM8K and MMMU-Pro 200 q greedy)

| Gate | Job | Text KL decode-TF p99 (noise) | Image KL decode-TF p99 (noise) | GSM8K | MMMU-Pro | Verdict |
|---|---|---|---|---|---|---|
| main -> stack | 6638 | 0.23043 (0.18253) | 0.01487 (0.0) | 99.0 -> 98.5 | 77.0 -> 77.5 | PASS |
| stack -> opt1 | 6648 | 0.13987 (0.15498) | 0.0 (0.0) | 99.0 -> 98.0 | 78.5 -> 77.5 | PASS |
| stack -> opt2 | 6698 | 0.13881 (0.15498) | 0.0 (0.0) | 99.0 -> 99.0 | 78.5 -> 78.0 | PASS |
| stack -> opt3 | 6702 | 0.13499 (0.15498) | 0.0 (0.0) | 99.0 -> 98.5 | 78.5 -> 76.5 | PASS |
| stack -> opt4 (+ `--strip-thinking-cache`) | 6706 | 0.13149 (0.15498) | 0.0 (0.0) | 99.0 -> 98.0 | 78.5 -> 77.5 | PASS |
| main -> final (`416e5d6476` + `--strip-thinking-cache`) | 6713 | 0.17592 (0.18253) | 0.01487 (0.0) | 99.0 -> 98.0 | 77.0 -> 75.5 | PASS |
| stack MTP -> stack DFlash2 | 6704 | 0.13239 (0.15498) | 0.0 (0.0) | 99.0 -> 98.5 | 78.5 -> 79.0 | PASS |

Eval bars: GSM8K 1.5 points, MMMU-Pro about 4.1-4.3 points at 75-78% on 200 questions (compare.py rule).
Unit tests: touched CPU tests 148 passed (stack), GPU kernel tests 657 passed / 1 skipped (stack); final tree
`test_hybrid_cache_checkpoints_level.py`, `test_hc_combine.py`, `test_qsa.py`: 350 passed / 1 skipped (job 6713).
opt4's retract test (`test_strip_thinking_publishes_nothing_past_the_prompt`) fails on its first `>=` version and
passes on `8b0f9a30e0`; the prompt-end publication test fails on the stack.

## AgentX A/B (c32, pinned AL 2.32 unless noted, one run per arm)

c32 is not KV-bound with FP8 KV (running avg 6.6-6.8 of 32, queue 0). The same stack tree ran 55.5 and
57.9 E2E-norm p90 in two jobs (4.3% apart), so anything inside +-3% is flat.

| Step | Jobs | E2E-norm p90 tok/s/user | tokens/GPU-s | matched E2E p50 / p90 s | TTFT p90 ms | ITL p90 ms | cache % | Verdict |
|---|---|---|---|---|---|---|---|---|
| main -> stack | 6639 | 57.0 -> 55.5 (-2.7%) | 154,546 -> 155,210 (+0.4%) | 3.7 / 26.7 -> 3.6 / 24.6 | 1,705 -> 1,748 | 13.7 -> 13.1 | 91.3 / 91.3 | flat |
| stack -> opt1 | 6649 base, 6697 pr | 57.9 -> 56.5 (-2.4%) | 156,282 -> 153,239 (-1.9%) | 3.7 / 25.1 -> 3.8 / 26.2 | 1,655 -> 1,667 | 13.4 -> 13.6 | 91.2 / 91.0 | flat |
| stack -> opt2 | 6649 base, 6699 pr | 57.9 -> 56.3 (-2.7%) | 156,282 -> 156,978 (+0.4%) | 3.7 / 25.3 -> 3.5 / 25.5 | 1,655 -> 1,726 | 13.4 -> 12.7 | 91.2 / 91.0 | flat |
| stack -> opt3 | 6649 base, 6703 pr | 57.9 -> 57.0 (-1.6%) | 156,282 -> 156,764 (+0.3%) | 3.7 / 25.2 -> 3.2 / 24.8 | 1,655 -> 2,332 | 13.4 -> 11.0 | 91.2 / 92.5 | flat |
| stack -> opt4 | 6649 base, 6711 pr (retry) | 57.9 -> 88.8 (+53.4%) | 156,282 -> 173,153 (+10.8%) | 3.7 / 25.3 -> 2.8 / 16.8 | 1,655 -> 1,068 | 13.4 -> 9.1 | 91.2 / 95.5 | **faster** |
| stack -> opt5 (#55555, not merged) | 6649 base, 6709 pr | 57.9 -> 78.6 (+35.7%) | 156,282 -> 166,870 (+6.8%) | 3.7 / 25.3 -> 2.9 / 19.9 | 1,655 -> 1,360 | 13.4 -> 9.7 | 91.2 / 94.2 | faster |
| stack MTP -> stack DFlash2, real AL | 6707 base, 6708 pr | 58.0 -> 59.4 (+2.5%) | 160,587 -> 158,605 (-1.2%) | 3.5 / 23.6 -> 3.8 / 23.4 | 977 -> 992 | 13.6 -> 13.5 | 91.5 / 91.3 | flat (AL 2.65 -> 2.90) |
| **main -> final** | 6639 base, 6715 pr (retry) | **57.0 -> 96.6 (+69.5%)** | **154,546 -> 175,715 (+13.7%)** | 3.7 / 26.7 -> 2.5 / 15.1 | 1,705 -> 954 | 13.7 -> 8.3 | 91.3 / 95.5 | **faster** |
| opt4 -> final (adds opt1 + opt2; opt3 inactive under strip) | 6711 base, 6715 pr | 88.8 -> 96.6 (+8.8%) | 173,153 -> 175,715 (+1.5%) | 2.8 / 18.2 -> 2.5 / 16.6 | 1,068 -> 954 | 9.1 -> 8.3 | 95.5 / 95.5 | faster |
| final -> final + `--chunked-prefill-size 4096 --prefill-decode-interval 1` | 6715 base, 6716 pr | 96.6 -> 88.9 (-8.0%) | 175,715 -> 174,937 (-0.4%) | 2.6 / 17.0 -> 2.8 / 16.3 | 954 -> 1,226 | 8.3 -> 8.8 | 95.5 / 95.5 | slower, not adopted |

opt4's first pr arm (6705: 91.0, 172,803, +57.2% / +10.6%) and the final's first pr arm (6712: 96.8, 175,818) each lost one
request (conversation `117ebe75`, turn 43) to a client-side `Broken pipe` that never reached the server; compare.py
marks a point with a one-sided error INVALID, so each was retried once.

## Where the time goes (stack, c32)

- Scheduler idle 2% of the 1230 s run; every forward ran in a CUDA graph (92,940 decode-graph and 2,839
  prefill-graph passes, 0 eager).
- GPU-only torch profile (job 6700, 1500 steps over 8.66 s at 1-2 running): GPU busy 98.4%, idle gaps 1.6%
  (all under 2 ms). Not host-bound. The 600 us per-step gaps in the CPU+GPU trace were profiler overhead.
- Prefill vs decode: per-request `prefill_forward` stage latency sums to 521 s (about 40% of wall time; prefill
  batches mostly hold one request); decode takes most of
  the rest (92,940 passes). A 2.3k-token prefill on a long cached prefix takes 64 ms of GPU.
- The requests that set E2E-norm p90 (p85-p95 of latency/OSL) spend 35% of their latency in TTFT and decode
  at 14.2 ms per token, against 4.8 ms for the fastest half: they stall behind other requests' prefills.
- Prefix cache: 13.2M of 182M prompt tokens were prefilled (7.2%; AgentX's theoretical floor is 3.6%).
  7.3M of them (56%) re-prefilled the previous turn's prompt: the next prompt drops the previous answer's
  reasoning, so it leaves the cached path at the previous prompt's end, and checkpoint level 2 keeps no
  recurrent state there. Another 3.6-3.9M came from about 40 turns per run that lost their whole prefix.

After opt4 (job 6705): `prefill_forward` stage latency 519 s -> 285 s, chunked-prefill stage 410 s -> 132 s,
decode-graph passes 90,625 -> 107,957, scheduler idle 2.7%. The p85-p95 band's TTFT fell 405 -> 157 ms and its
decode 14.2 -> 9.5 ms per token (fastest half 4.0 ms): decode now takes about 70% of the GPU, so the next levers are
the decode step itself and the remaining prefill stalls.

Top kernels in the GPU-only window (share of window; sum 140% because of PDL and stream overlap):

| Kernel | Share | us/call |
|---|---|---|
| BF16 dense warp-split-K linears (GDN, attention, shared expert projections) | 19.2% | 5.9 |
| HC mix split-K pair (`dense_bf16_gemm_sm100_splitk_epilogue`) | 15.7% | 5.0 |
| `hc_combine` (one CTA per row) | 11.2% | 7.5 |
| lm_head (`nvjet_sm103_tst_192x8`, 4 per step) | 10.8% | 156 |
| MoE FC1 + FC2 (trtllm-gen FP8) | 19.0% | 11-20 |
| MoE finalize + gate-sigmoid-add + activation + quant + routing | 19.5% | 4-6 |
| QSA decode top-k (`fast_topk`) + scoring (TileLang) | 7.4% | 21 / 17.5 |
| GDN ReplaySSM spec | 3.6% | 6.9 |

## Recommended launch (what the final row measured)

The launch above plus `--strip-thinking-cache`, on branch `qwen4-sota-v2`. Without that flag the branch runs
opt3's level 3 and gets none of opt4's gain.

## Verdicts

- opt1 split HC combine: path ran (gate 3.34 + apply 1.92 us per call vs 7.5 us), gate passed. Alone on the
  stack, E2E was flat (-2.4% / -1.9%). Together with opt2 on top of opt4, where decode is about 70% of the GPU,
  the final run is +8.8% / +1.5% over opt4 alone. Kept (a measured perf commit is reverted only on the
  owner's call).
- opt2 gvr_2 decode top-k: path ran (gvr_2 10.95 us per call vs 21-35 us), gate passed. Alone on the stack,
  flat (-2.7% / +0.4%; matched p50 -4.5%, ITL p90 -5%); part of the +8.8% above. Kept. Review warning, not
  fixed: on eager decode (batches above the graph range) gvr_2 JIT-compiles per page-table width.
- opt3 checkpoint level 3: 1410 of 1487 turns now resume at the previous prompt end (337 before), but the
  decode-boundary states fill the 1024 Mamba slots and 18 large sessions (5.35M tokens, median TTFT 7.3 s)
  lost their whole prefix; E2E flat (-1.6% / +0.3%), TTFT p90 +41%, ITL p90 -18%. Superseded by opt4 and
  inactive under `--strip-thinking-cache` (d9b23dd4a8). Revert approved; the revert commit is not on the
  branch yet because the repo tooling holds reverts of measured perf commits for a direct confirmation. When it
  lands, d9b23dd4a8 goes with it: it only switches opt3 off under `--strip-thinking-cache`. The final measured
  configuration ran with `--strip-thinking-cache`, where opt3 was inactive, so the final numbers stand without it.
- opt4 prompt-end state under `--strip-thinking-cache`: KEPT. On the retry run (6711), prefilled tokens 13.2M ->
  6.5M (3.2% of prompt tokens; AgentX's theoretical floor is 3.6%), whole-prefix misses 41 -> 1, 1,547 -> 1,665
  requests served in 1200 s; +53.4% E2E-norm p90, +10.8% tokens/GPU-s, gate passed. Needs `--strip-thinking-cache` in the launch:
  Qwen4's chat template drops the previous answer's reasoning, so cached output KV is never reused.
- opt5 (#55555 alone): +35.7% / +6.8% on the same base. Not merged: same mechanism as opt4, and opt4 also frees
  the unused output KV (cache 95.5% vs 94.2%).
- DFlash2 instead of MTP (launch change): real AL 2.65 -> 2.90 but E2E flat (+2.5% / -1.2%); not adopted.
- Smaller prefill chunks with a decode round between prefill batches (launch change): -8.0% / -0.4%; not adopted.
- Host overhead and CUDA-graph coverage: no action; the GPU is busy 98.4% of the decode window and every
  forward already runs in a graph.

## Not done (next candidates, by expected size)

- Decode is now about 70% of the GPU. Its largest kernels are the BF16 dense split-K linears (19%), the HC mix
  split-K pair (16%, 7 us per mix in isolation and about 10 us in serving, against a sub-microsecond
  weight read) and the lm_head (11%, four calls per
  step, three of them for MTP drafts). A fused HC mix and a cheaper draft lm_head are the largest single targets.
- MTP depth was not re-measured with real acceptance: going from 3 to 5 steps adds two draft forwards (each one
  MTP layer plus a 156 us lm_head on a step of about 6 ms) for an accept-length gain of about 10%, so it was
  judged a wash; DFlash2 (real AL 2.90 vs 2.65) measured flat.
- Prefill is now about 23% of the GPU; the Triton sparse-attention kernel (`_sparse_gqa_chunk_prefill`, about 1 ms
  per QSA layer for 2.3k tokens) is 21% of a typical prefill's kernel time, the largest single kernel there. Open PR #53258 moves it to FlashInfer's
  block-sparse prefill.

## Upstream

- **#58648** (draft, stacked on #55555): `--strip-thinking-cache` keeps #55555's prompt-end checkpoint on a unified
  server. A/B on its own tree, main `0ca374b100` vs main + #55555 + the layer, both with `--strip-thinking-cache`, c32,
  pinned AL 2.32, one run per arm (jobs 6718 / 6719): E2E-norm p90 51.7 -> 86.3 (+66.8%), tokens/GPU-s 146,252 ->
  167,962 (+14.8%), cache 88.6% -> 95.1%. Gate (job 6722): text KL PASS (decode p99 0.193 vs noise 0.227), image KL
  0.0, GSM8K 99.0 -> 98.0, MMMU-Pro 75.0 -> 75.0. opt4's standalone version is branch
  `mamba-strip-thinking-prompt-end-standalone` (not opened).
- **opt1 + opt2:** no PR. On top of #58648 (job 6721) they measured +4.3% / +2.1%, but that point is INVALID (one
  client-side error the base did not have), and both overlap open PRs: #55227 and #53986 (HC combine and mix at
  hidden 2048) and #53258 (gvr_2 decode top-k).
