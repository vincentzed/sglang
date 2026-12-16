# Qwen4-35B-A3B-FP8 on B300: v5 hill-climb round (temporary, delete before merge)

Branch `qwen4-sota-v5` (vincentzed/sglang). One B300 (SM103), TP1. Workload: AgentX replay
(`semianalysis_cc_traces_weka_062126`, agentx 1.0.14), c32, one run per arm, warmup 1. Image
`lmsysorg/sglang:nightly-dev-cu13-20261215-2e64d25d` (torch 2.15.0+cu134, flashinfer 0.7.7, sglang-kernel 0.4.12),
container `relay-q4v5-ab`. Rig `~/work/ab-qwen4-sota/v5-*` (mounted at `/ab`); every number below is in the named result
dir or file. Arm A = round 4's head `eee26e16d6` (code `098d255f9f`) with round 4's shipped launch; its pinned speed run is
round 4's job 6829 and its real-acceptance run is job 6831 (linked, not rerun); its gate base was captured fresh this round
(job 6853).

**Result:** one change measured a win and is on the branch: open #58716 (blankhoney, bit-exact early HC inject gates for
M > 32). Against Arm A at AgentX c32 with the accept length pinned at 2.32, the v5 head (`75c64129fd` measured; final code `9800979451` adds whitespace-only formatting; same launch) moves
E2E-normalized p90 interactivity **157.4 -> 164.5 tok/s/user (+4.5%)** at **197,899 -> 198,690 tokens/GPU-s (+0.4%)**
(compare.py FASTER; matched raw E2E p50/p90 1.8/10.5 -> 1.8/10.4 s, TTFT p90 710 -> 768 ms, ITL p90 4.7 -> 4.8 ms). With real
acceptance it is flat: **154.2 -> 154.5 (+0.2%)** and 200,972 -> 200,509 (-0.2%) at AL 2.59 -> 2.61 (NOT FASTER). The gate
passes every KL metric against Arm A and both evals (GSM8K 97.5, MMMU-Pro 77.5 vs 98.5 / 77.0). So the round's code gain is
small and only the pinned pair shows it past the 3% band. The two kernel candidates have no faster existing path: the MoE
GEMMs already run the best trtllm-gen tactic (FC1 at 5.0-6.1 TB/s of weight bandwidth at M = 16-64; Triton is 1.4-1.6x
slower, CUTLASS and DeepGEMM cannot run this format on SM103), and the BF16 split-K sites (HC mix down-projection past 24
rows, MoE router past 32) gain at most 1.3 us per call from any existing kernel. MTP depth 4 (-6.9%), DFlash2 (-7.1%) and
`--chunked-prefill-size 8192` (-2.9%) all lost; MTP depth 2 is flat against depth 3 (-0.2% / -1.1%, real AL, 3600 s), so the launch stays at depth 3. The **NVFP4 cell** (`nvidia/Qwen4-35B-A3B-NVFP4` on Arm A's
stack and launch) is the big number of the round: **157.4 -> 187.3 (+19.0%)**, 197,899 -> 206,259 (+4.2%) pinned and 154.2
-> 165.4 (+7.3%) with real acceptance (AL 2.59 -> 2.35), evals inside the bars (GSM8K 97.5, MMMU-Pro 78.0).

## Trees

| Tree | SHA | What | Where |
|---|---|---|---|
| Arm A | `eee26e16d6` (code `098d255f9f`) | round-4 head: `ae136b4e1a` + #53258 merge `e8bb25f2b8` + trims merge `13e0f064a0` + #55098 `4204e654db` + comment trim `098d255f9f` + v4 results | fork/qwen4-sota-v4 |
| #58716 | `75c64129fd` | Arm A + net diff of open #58716 `0959c6c27e` (blankhoney, bit-exact early HC inject gates for M > 32); one conflict in `test_hc_combine.py` (both sides appended tests, both kept); the measured code | **qwen4-sota-v5 (kept)** |
| formatting | `9800979451` | pre-commit (clang-format, black) on the #58716 files, whitespace only; `test_hc_combine.py` reran on it: 85 passed (job 6882, `v5-scripts/unit_test_fmt.log`); the final code | qwen4-sota-v5 |
| NVFP4 cell | `eee26e16d6` | Arm A's tree serving `nvidia/Qwen4-35B-A3B-NVFP4` (snapshot `8e5a3e908c`) | rig `v5-nvfp4/pr` |

Measured trees are `git archive` copies under each rig's `pr/` or `base/` (`TREE_SHA` inside); `v5-mktree.sh` makes them.
`v5-hc58716/pr`, `v5-final/pr`, `v5-mtp/pr` and `v5-dflash/pr` are all `75c64129fd`.

## Launch

Shipped v5 launch = round 4's shipped launch (unchanged flags; the code adds #58716, which needs no flag):

```
SGLANG_ENABLE_QSA_INDEX_SCORE_DECODE_CUDA=1 \
python3 -m sglang.launch_server --trust-remote-code --model-path Qwen/Qwen4-35B-A3B-FP8 \
  --served-model-name Qwen/Qwen4-35B-A3B-FP8 --tp 1 --qsa-indexer-dtype fp8_e4m3 \
  --linear-attn-prefill-backend flashinfer --linear-attn-decode-backend flashinfer \
  --mamba-ssm-dtype bfloat16 --enable-linear-replayssm-spec --max-running-requests 128 \
  --max-mamba-cache-size 1024 --speculative-algorithm NEXTN --speculative-num-steps 3 \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 --reasoning-parser qwen4 \
  --tool-call-parser qwen4 --enable-cache-report --kv-cache-dtype fp8_e4m3 --enable-metrics \
  --strip-thinking-cache --speculative-token-map /ab/v3-tokmap/hot_swerank_131072.pt
```

(`/ab/v3-tokmap` = `~/work/ab-qwen4-sota/v3-tokmap`; ab.sh adds `--enable-metrics`.) Arm A's launch is the same. Pinned speed
arms add `SGLANG_SIMULATE_ACC_LEN=2.32 SGLANG_SIMULATE_ACC_METHOD=match-expected`; real-acceptance arms (`REAL_AL=1`) and every
gate run unpinned. The NVFP4 cell swaps only `--model-path`/`--served-model-name` to `nvidia/Qwen4-35B-A3B-NVFP4`. Depth 4 =
`--speculative-num-steps 4 --speculative-num-draft-tokens 5`. DFlash2 replaces the four NEXTN flags and the token map with
`--speculative-algorithm DFLASH --speculative-draft-model-path RadixArk/Qwen4-35B-A3B-Dflash2 --speculative-dflash-block-size 8
--speculative-draft-kv-cache-dtype bf16 --speculative-use-block-verification` (the cookbook's DFlash2 flags).

Jobs: `~/work/ab-qwen4-sota/v5-submit.sh <name> <time> <rig> VAR=value ...` (one `gbatch --gpus 1 ... gdx relay-q4v5-ab env
MODEL=... SERVER_ARGS="<launch>" SERVER_ENV="SGLANG_ENABLE_QSA_INDEX_SCORE_DECODE_CUDA=1 ..." ... bash /ab/ab.sh` per job; host env
`PIN=1` adds the pinned AL, `NSTEPS` sets the MTP depth, `SPEC`/`NOMAP` swap the speculative flags, `MODEL` the checkpoint,
`DEP`/`DEPALL` chain jobs, `SCRIPT=/ab/v5-scripts/ab-profile.sh` profiles). Speed arms: `CONCS=32 ARMS=pr
BASE_FROM=/ab/v5-a/results-c32 KL=0 EVAL=none SMOKE=0 COMPARE_ARGS="--exclude 117ebe75:43"` (real AL:
`BASE_FROM=/ab/v5-a/results-c32-realal REAL_AL=1`). Gates: `CONCS=none ARMS=pr BASE_FROM=/ab/v5-a/results-gate`. Host
comparisons: `v5-compare.sh <base arm dir> <pr arm dir>`; KL limits: `v5-scripts/klgate.sh <gate dir>`; eval bars:
`v5-scripts/eval_bars.py`. Arm A's speed runs are linked, not rerun: `v5-a/results-c32/1-base` -> `v4-final/results-c32/2-pr`
(job 6829) and `v5-a/results-c32-realal/1-base` -> `v4-final/results-c32-realal-d3/2-pr` (job 6831).

Rig changes this round, none of which touches the server or the AgentX request stream: the v5 scripts are copies of v4's
(`v5-submit.sh` bakes the #55098 env into `SERVER_ENV` for every arm instead of `ARM_ENV_pr`, the same env either way), and
`xgrammar` 0.2.9 was added to the client venv (`/opt/agentx-venv`, with uv) because the NVIDIA checkpoint's tokenizer code
imports it (first NVFP4 attempt, job 6859, died at tokenizer load: `v5-nvfp4/results-c32-failed-tokenizer`). Both
checkpoints' tokenizers encode identically (vocab 248,320). The container `relay-q4v5-ab` uses the same image as Arm A's
runs (`nightly-dev-cu13-20261215-2e64d25d`, still the newest local nightly), so Arm A's runs stay comparable and were not
rerun. One command was refused by a safety hook (it also tested for the Hugging Face token file while starting the NVFP4
download); recorded, not retried another way, and the download ran on its own.

## Correctness gates (unpinned; vs Arm A's own gate base, job 6853)

Policy for this round (brief): every candidate is gated against Arm A's tree with a fresh same-server noise capture, so a
candidate only fails KL on what it adds; GSM8K and MMMU-Pro bars are hard (an eval miss, a crash or wrong output fails it).
Arm A's gate base (`v5-a/results-gate`, `eee26e16d6`, shipped launch): GSM8K 98.5, MMMU-Pro 77.0 (200 q, greedy, sgl-eval);
llm-parity-kl decode-mode teacher-forced, reference + second capture on the same server as the noise floor
(`v5-a/results-gate/kl_floor.txt`). Limit = max(floor x 1.35, floor + abs) (abs 0.005 for median/mean KL, 0.02 for p99, 0.002 for
JSD; top-1: floor + 1.5 points). Floors -> limits that decide most rows: text decode-TF p99 0.05425 -> 0.07425 (round 4's base
had 0.15992 -> 0.21589), text decode-TF top-1 1.46% -> 2.96%, text prefill top-1 2.51% -> 4.01%; image decode-TF all 0.0 ->
p99 0.02 / mean 0.005 / JSD 0.002 / top-1 1.50%; image prefill top-1 0.64% -> 2.14%. Every metric of every candidate, with its
limit, is in that candidate's `results-gate/kl_limits.txt`; eval bars in `eval_bars.txt` (compare.py's: 1.5 points, or one
standard error of the difference if larger). Arm A itself carries #53258's image-KL misses against round 4's base (7 of 9,
accepted in round 4); against this base they no longer show.

| Candidate | Job | Unit tests | Text KL (decode-TF p99 vs 0.07425) | Image KL (decode-TF p99 vs 0.02) | GSM8K | MMMU-Pro | Verdict |
|---|---|---|---|---|---|---|---|
| **#58716 = v5 head `75c64129fd`, shipped launch** | 6856 | test_hc_combine.py 85 passed | 0.05439, all 9 inside (top-1 1.46% vs 2.96%, prefill fwd_mean 0.00733 vs 0.01340) | 0.0, all 9 inside (prefill fwd_mean 0.00385 vs 0.00810, prefill top-1 0.54% vs 2.14%) | 97.5 (bar 1.5) | 77.5 (bar 4.2) | **PASS** (also the final head's gate: same code and launch) |
| DFlash2 on the head | 6873 | none | 0.05234, all 9 inside (top-1 1.86%) | 0.0, all 9 inside (prefill top-1 0.59%) | 97.5 (bar 1.5) | 75.0 (bar 4.3) | PASS |
| MTP depth 4 on the head | 6880 | none | 0.03257, all 9 inside (top-1 1.37%, prefill fwd_mean 0.00582) | 0.0, all 9 inside (prefill top-1 0.44%) | 99.0 (bar 1.5) | 77.0 (bar 4.2) | PASS; not adopted (depth 4 lost on speed) |
| MTP depth 2 on the head | 6884 | none | 0.07338, all 9 inside (top-1 2.15%, prefill fwd_mean 0.00740) | 0.0, all 9 inside (prefill top-1 0.54%) | 98.5 (bar 1.5) | 78.5 (bar 4.2) | PASS; not adopted (flat on speed) |
| NVFP4 cell (`nvidia/Qwen4-35B-A3B-NVFP4` on Arm A's tree) | 6858 | none | 8 of 9 miss vs the FP8 reference: decode-TF p99 0.49786, fwd_mean 0.03521 vs 0.00924, JSD 0.00836 vs 0.00308, top-1 7.23% vs 2.96%; prefill fwd_median 0.00898 vs 0.00505, fwd_mean 0.04530 vs 0.01340, JSD 0.01018 vs 0.00396, top-1 7.62% vs 4.01% (decode-TF fwd_median 0.00438 inside) | 7 of 9 miss: decode-TF p99 1.22273, fwd_mean 0.09173 vs 0.005, JSD 0.01849 vs 0.002, top-1 7.03% vs 1.50%; prefill fwd_mean 0.08550 vs 0.00810, JSD 0.01768 vs 0.00276, top-1 6.81% vs 2.14% | 97.5 (bar 1.5) | 78.0 (bar 4.2) | evals PASS; KL reported only (a different checkpoint against the FP8 reference, as the brief says) |

#58716's path ran: the head's profile has `hc_inject_gate_exact_kernel` (121,571 calls) and `hc_combine_apply_exact_kernel`
(120,142) in place of Arm A's `hc_combine_kernel` (120,140), and its gate leaves every image decode-TF value at 0.0 (bit-exact
there; the M > 32 path runs in the prompts' prefill).

## AgentX A/B (c32, 1200 s unless noted, one run per arm)

Base for every pinned row: Arm A job 6829 (`v5-a/results-c32/1-base`); for real-acceptance rows: Arm A job 6831
(`v5-a/results-c32-realal/1-base`). Every row is `compare.py --exclude 117ebe75:43` via `v5-compare.sh`, saved as each result
dir's `verdict-excl.txt` (or the named file). About +-3% is noise (brief); compare.py's own band is 1.5%. Matched E2E = raw
request latency over the requests both arms finished. No arm was repeated. Every run: running average 3.9-4.9 of 32 and
queue 0 (not KV-bound); tokenizer CPU-seconds per request within 4.2% and scheduler CPU-seconds within 1.7% of the run each
is compared with (`v5-scripts/cpu_check_all.txt`), so no run was contaminated by box load.

| Step | Jobs | E2E-norm p90 tok/s/user | tokens/GPU-s | matched E2E p50 / p90 s | TTFT p90 ms | ITL p90 ms | AL | compare.py | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| **A -> #58716 (v5 head), pinned** | 6829, 6857 | **157.4 -> 164.5 (+4.5%)** | **197,899 -> 198,690 (+0.4%)** | 1.8 / 10.5 -> 1.8 / 10.4 | 710 -> 768 | 4.7 -> 4.8 | 2.32 / 2.32 | FASTER | **kept**; final pinned A/B |
| **FINAL, real AL: A -> v5 head** | 6831, 6872 | **154.2 -> 154.5 (+0.2%)** | **200,972 -> 200,509 (-0.2%)** | 1.9 / 10.3 -> 1.9 / 9.7 | 342 -> 349 | 5.2 -> 5.1 | 2.59 -> 2.61 | NOT FASTER | flat |
| head -> `--chunked-prefill-size 8192`, pinned | 6857, 6879 | 164.5 -> 159.7 (-2.9%) | 198,690 -> 197,706 (-0.5%) | 1.8 / 10.4 -> 1.8 / 10.4 | 768 -> 721 | 4.8 -> 4.7 | 2.32 / 2.32 | SLOWER | dropped (A -> it: +1.4% / -0.1%) |
| head depth 3 -> DFlash2, real AL | 6872, 6874 | 154.5 -> 143.5 (-7.1%) | 200,509 -> 194,068 (-3.2%) | 1.9 / 9.8 -> 2.1 / 11.8 | 349 -> 322 | 5.1 -> 5.8 | 2.61 -> 2.89 | SLOWER | dropped (A -> it: -6.9% / -3.4%) |
| head depth 3 -> depth 4, real AL, **3600 s** | 6870, 6871 | 167.3 -> 155.8 (-6.9%) | 233,492 -> 230,621 (-1.2%) | 2.0 / 8.9 -> 2.1 / 9.7 | 326 -> 325 | 4.6 -> 5.1 | 2.63 -> 2.88 | SLOWER | dropped (`v5-mtp/verdict-d4-vs-d3-excl.txt`, also `--exclude 00200129:121`) |
| head depth 3 -> depth 2, real AL, **3600 s** | 6870, 6881 | 167.3 -> 166.8 (-0.2%) | 233,492 -> 230,866 (-1.1%) | 2.0 / 8.9 -> 2.1 / 9.5 | 326 -> 316 | 4.6 -> 4.6 | 2.63 -> 2.28 | NOT FASTER | flat, not adopted (`v5-mtp/verdict-d2-vs-d3-excl.txt`) |
| head depth 3 -> depth 2, real AL, 1200 s | 6872, 6885 | 154.5 -> 146.5 (-5.2%) | 200,509 -> 198,244 (-1.1%) | 1.9 / 9.7 -> 2.0 / 11.1 | 349 -> 349 | 5.1 -> 5.4 | 2.61 -> 2.27 | SLOWER | queued before the 3600 s verdict (`v5-final/results-c32-realal-d2/verdict-vs-d3.txt`) |
| **NVFP4 cell, pinned**: A -> NVFP4 checkpoint | 6829, 6866 | **157.4 -> 187.3 (+19.0%)** | **197,899 -> 206,259 (+4.2%)** | 1.8 / 10.5 -> 1.6 / 8.8 | 710 -> 746 | 4.7 -> 3.9 | 2.32 / 2.32 | FASTER | separate cell |
| **NVFP4 cell, real AL** | 6831, 6867 | **154.2 -> 165.4 (+7.3%)** | **200,972 -> 201,438 (+0.2%)** | 1.9 / 10.3 -> 1.8 / 9.6 | 342 -> 313 | 5.2 -> 4.8 | 2.59 -> 2.35 | FASTER | separate cell |

Notes. The depth-4 run lost conversation 00200129 turn 121 ("no content", the workload's known empty-content trace) that the
depth-3 run served as a 1-token reply; plain compare.py marked the pair INVALID, so that request is dropped from both arms
(the verdict and numbers barely move: 167.2 -> 155.8 without the exclusion). The 3600 s runs read far higher tokens/GPU-s
than 1200 s ones (cache hit rate 97.0% vs 95.5-95.8%), as in round 4. #58716's pinned +4.5% is not confirmed by the real-AL
pair (+0.2%), and the profile shows its per-call combine time at 9.7 us vs 10.0 us: the change is bit-exact and kept on the
pinned verdict, but its size is uncertain (likely smaller than 4.5%).

## Candidate 1: MoE FC1/FC2 (CUPTI only; no E2E run)

**Why 128x8 tiles.** trtllm-gen's FP8 block-scale MoE runs swap-AB (`transO`): the 128 in `t128x8x128` is the weight-row side
(the tcgen05 MMA M), the 8 is the token tile. At decode an expert sees 0.6-1.5 rows on average (4.6 running requests in run 6829 to 11.8 in round 4's
heavy profile window, x 4 verify rows x top-8 / 256 experts), and 8 is the smallest token tile the kernel family has; the autotuner picks it at every decode M (16 at M = 8).
So the tile is already the smallest; the cost is streaming each touched expert's weights.

**Bench** (`v5-scripts/bench_moe_fp8.py`, job 6854, output `bench_moe_fp8.out`): `flashinfer.fused_moe.trtllm_fp8_block_scale_moe`
at E=256, top-8, H=2048, I=512, 128x128 FP8 blocks, random weights, uniform random routing (an upper bound on unique
experts), CUPTI with CUDA graph and cold L2, whole call (routing, FC1, activation, FC2, finalize) plus a per-kernel split from
the same CUPTI records (`cupti_util.py`). Then every valid `(tile_N, config)` tactic explicitly (48 at decode M).

| M (tokens) | unique experts | autotuned whole call us | best explicit tactic us | FC1 us (TB/s) | FC2 us (TB/s) | Triton fp8 block us |
|---|---|---|---|---|---|---|
| 4 | 31 | 35.5 | 35.6 (8, 5) | 19.4 (3.35) | 16.2 (2.00) | 40.2 |
| 8 | 57 | 51.0 | 50.2 (8, 5) | 31.6 (3.78) | 19.6 (3.06) | 66.9 |
| 16 | 106 | 72.3 | 72.4 (8, 5) | 44.8 (4.97) | 25.5 (4.36) | 102.9 |
| 24 | 143 | 89.4 | 89.4 (8, 5) | 51.6 (5.81) | 31.2 (4.80) | 123.4 |
| 32 | 158 | 97.5 | 97.7 (8, 5) | 56.9 (5.83) | 33.5 (4.95) | 154.3 |
| 48 | 197 | 115.3 | 115.3 (8, 5) | 68.6 (6.02) | 39.5 (5.23) | 178.8 |
| 64 | 228 | 129.1 | 126.9 (8, 7) | 78.0 (6.13) | 44.1 (5.42) | 205.0 |
| 128 | 248 | 141.3 | 141.0 (8, 5) | 83.9 (6.20) | 47.3 (5.50) | - |
| 16384 (prefill) | 256 | 1103.1 | 1099.7 (128, 7) | 595.4 | 299.1 | - |

(Triton column: job 6863, `bench_moe_alt_triton.out`, its unique-expert counts differ slightly: different random routing
draw.) Findings:
- The autotuner's pick is within 1.7% of the best explicit tactic at every M (largest gaps: M = 64, 129.1 vs 126.9 us;
  M = 8, 51.0 vs 50.2 us). No tile or config change is worth a run.
- Activation, finalize and routing hide under PDL (whole call 72.3 vs FC1 + FC2 70.3 us at M = 16). The cost is the two GEMMs.
- FC1 streams weights at 5.0-6.1 TB/s at M = 16-64 (B300 HBM ~8 TB/s): not at roofline, but no existing kernel does better.
- Other paths: sglang's Triton fused_experts (fp8_w8a8, block [128, 128], default config) is 1.4-1.6x slower at every decode
  M; FlashInfer's CUTLASS fused MoE raises "FP8 block scaling not yet implemented for Blackwell"; DeepGEMM
  `fp8_m_grouped_gemm_nt_masked` (sgl-deep-gemm 0.3.0) dies with an unspecified launch failure inside its UE8M0 scale transform
  on SM103 (job 6862, `bench_moe_alt_dg.out`) and would round the weight scales to powers of two anyway; FlashInfer's CuTe DSL
  MoE is NVFP4-only and its block-FP8 small-batch kernels (`monomoe`, `smallt_sm90`, `fp8_blockscale_moe_sm120`) are SM90/SM120.
  FlashInfer's distribution-aware autotune (`FLASHINFER_DIST_AWARE_AUTOTUNE`) needs precomputed routing, which this launch
  does not use (Qwen4's softmax-renormalize routing runs inside the kernel), and cannot go below tile_N = 8.
- Open PRs: none for TP1 FP8 block-scale trtllm-gen decode. #56723 (SM103 FC1 L2 prefetch) is wide-EP NVFP4 CuTe DSL with
  all-to-all; FlashInfer #8721 changes activation/finalize from 64 tokens; #10633 changes only untuned default tiles.
- The only lever on this path is fewer weight bytes: the NVFP4 cell below (+19.0% pinned).

**Verdict: no change, no E2E run.**

## Candidate 2: BF16 GEMMs on cuBLAS split-K (CUPTI only; no E2E run)

**Call sites** (resolved from the v4 final profile's kernel order, `v5-scripts/kernel_context.py` on
`v4-final/results-profile-d3`): of 168,140 `nvjet_sm103 ... splitK` launches, 104,084 follow the HC norm
(`grouped_gemma_rmsnorm`) and precede `triton_poi_fused_div_silu` / `nvjet 128x32` / `triton_poi_fused_mean_mul_sigmoid` = the
HC mix down-projection (N=256, K=8192) inside `GatedResidual._mix_compute`, which runs past M = 24 (`hc_mix_splitk` covers M <=
24); the rest sit on the routed-MoE stream between the previous MoE's finalize and the next routing kernel = the MoE router
GEMM (N=256, K=2048) past the M = 32 low-M CuTe DSL path (tiny_gemm covers M <= 16).

**Bench** (`v5-scripts/bench_hc_bf16.py`, job 6855, `bench_hc_bf16.jsonl`; CUPTI, CUDA graph, cold L2):

| Site | M | Arm A path us | best alternative us |
|---|---|---|---|
| HC mix (whole chain) | 28 / 32 | compile+cuBLAS 13.76 / 14.08 | hc_mix_splitk 13.15 / 13.12 |
| HC mix (whole chain) | 40 / 48 / 64 / 128 | compile+cuBLAS 14.05 / 14.05 / 14.78 / 15.55 | hc_mix_splitk 18.85 / 21.70 / 24.32 / 46.75 (slower: 32-row chunks) |
| HC down GEMM N=256 K=8192 | 40-128 | cuBLAS 6.50-6.75 | cudnn 6.37-6.65 |
| router GEMM N=256 K=2048 | 40-128 | cuBLAS 5.57-5.92 | FlashInfer tgv 4.58-4.83 |
| gdn_in_proj N=12352 K=2048 | 40 / 64 | cuBLAS 11.93 / 11.39 | cudnn 10.59 / 10.85 |
| attn_qkv N=9216 K=2048 | 40 / 64 | cuBLAS 8.54 / 8.77 | cudnn 8.22 / 8.22 |
| o_proj / gdn out_proj | 40-128 | sglang TGV (best already) | - |

The CuTe DSL low-M backend refuses M > 32 and FlashInfer's split-K dense policy is M <= 32, so "extend the existing faster
path" means hc_mix_splitk to M <= 32 (v4's dropped #55227 M<=32 mix: -0.6 to -1.0 us per site, not bit-exact) or swapping the
router and gdn_in_proj backends past 32 (-1.1 to -1.3 us per call). Together that is under 100 us of a ~12 ms heavy verify
step (the v4 profile window: 18.3 s over 1,500 steps), only on steps past 32 rows: under 1% E2E. Lifting the existing
persistent Triton `fused_hc_mix` past its 16-row cap does not help either (job 6875, `bench_hc_mix_rows.jsonl`: M=40/48/64
16.54/16.54/16.64 us vs 14.30/14.82/14.49 on Arm A's path; ROWS=128 exceeds shared memory).

**Verdict: no change, no E2E run.**

## Candidate 3: HC combine, open #58716

#58716 (blankhoney, head `0959c6c27e`) splits `hc_combine` for M > 32 into an L2-hot inject-gate precompute right after
`mix()` (`hc_inject_gate_exact`) and a barrier-free per-branch combine after the sublayer (`hc_combine_apply_exact`), bit-exact
to `hc_combine`. Applied onto Arm A as `75c64129fd` (one conflict: both sides appended tests to `test_hc_combine.py`, both
kept). The other open HC PRs are not bit-exact on this path or not for this GPU: #55227's M <= 32 mix (round 4 dropped it for
image KL), #56489 (fixed-order split-K partials), #58752 (prefill-size up-projection tiling), #53986 (round 4: +1.0% on
#53258), #50538 (below), and AMD / NPU / SM90 / SM120 ports. Gate PASS (table above), pinned +4.5% / +0.4% FASTER, real AL
+0.2% / -0.2% flat. Its kernels per call in the head's profile: gate 5.7 us + apply 4.0 us vs Arm A's `hc_combine_kernel` 10.0
us. A per-site CUPTI bench cannot show the cold-read saving it targets, because nothing runs between mix and combine there
(`v5-scripts/bench_hc_fi.py`, job 6869: 22.1-22.2 us per site at M = 40-64 on both trees). **Kept** (bit-exact, gate passes,
pinned FASTER past the band); the real-AL pair says the gain is small.

Open #50538 (StudyingShao, FlashInfer HC sum backend, `SGLANG_ENABLE_FLASHINFER_HC_SUM=1`) was the bigger HC candidate: the
backend ships in this image as `flashinfer.hyperconnection`, but `hc_sum_support_reason(hidden 2048, lowrank 256, bf16, B300)`
returns "L must be 64-aligned with room for four Inject rows in padded scratch" (it needs L + 4 <= ceil(L/128) x 128; it was
built for Qwen3.8-Flash's lowrank 320). It does not apply to Qwen4-35B-A3B; not merged.

## Candidate 4: MTP depth on the final code (real acceptance, 3600 s)

Depth 3 (job 6870) vs depth 4 (`--speculative-num-steps 4 --speculative-num-draft-tokens 5`, job 6871) on `75c64129fd`:
depth 4 accepts more (AL 2.63 -> 2.88) but is slower, -6.9% / -1.2% (row above). Depth 4's gate (job 6880) passes
(all 18 KL metrics inside, text decode-TF p99 0.03257; GSM8K 99.0, MMMU-Pro 77.0), but it is not faster, so it is not adopted. Depth 4 lost, so depth 2 ran too: depth 2 (`--speculative-num-steps 2 --speculative-num-draft-tokens 3`, job 6881) is flat against depth 3: -0.2% / -1.1% at AL
2.63 -> 2.28 (NOT FASTER), and a 1200 s depth-2 arm queued before that verdict (job 6885) reads -5.2% / -1.1% against the
head's depth-3 run 6872. Depth 2's gate (job 6884) passes (text decode-TF p99 0.07338 vs 0.07425, image all inside, GSM8K
98.5, MMMU-Pro 78.5), but it is not faster. **The launch stays at depth 3.** (Round 4: depth 2 won the 3600 s pair on round 4's Arm A, +3.6%, and was
-0.9% / -1.6% at 1200 s on the v4 head; round 4's likely reason was the TileLang scorer paying per verify row before #55098.)

## Candidate 5: NVFP4 cell

Model id from origin/main's cookbook (`docs/src/snippets/configs/Qwen/qwen4.jsx`, quant `nvfp4-nvda`, added by #58546
`dc5de9605c`; the B300 rows are marked "verification in progress"): `nvidia/Qwen4-35B-A3B-NVFP4` (snapshot `8e5a3e908c`,
ModelOpt `MIXED_PRECISION`: the routed experts NVFP4 group 16, one PLE n-gram embedding FP8, everything else including the MTP
layer BF16). Served on Arm A's tree with Arm A's launch (only the model path changes; FP8 KV cache as in Arm A), so the
difference is the checkpoint. Gate: GSM8K 97.5 and MMMU-Pro 78.0 inside Arm A's bars (98.5 / 77.0); KL against the FP8
reference misses as a different checkpoint should (table above). Speed: **+19.0% / +4.2% pinned** (ITL p90 4.7 -> 3.9 ms: the
decode MoE streams half the expert bytes), **+7.3% / +0.2% with real acceptance**, where its AL drops 2.59 -> 2.35. The drop is
measured; its cause is not isolated (this checkpoint's MTP layer is BF16 while its target experts are NVFP4; the FP8
checkpoint's MTP experts are FP8). Kept as a separate cell; Arm A stays FP8.

## Candidate 6: re-profile and what is on top

Profiles: Arm A (job 6864, `v5-scripts/profile_armA_share.txt`) and the v5 head (job 6876, `v5-scripts/profile_final_share.txt`),
both `v5-scripts/ab-profile.sh` (GPU-only torch profile of 1,500 forward steps 480 s into a 900 s real-AL c32 replay). Both
windows are heavy (FC1 at 52-55 us per call = verify batches past 32 rows), like round 4's: these are the periods that set
the slow requests behind E2E-norm p90 (Arm A run 6829: the slowest 10% by latency/OSL decode at 5.65 ms/token vs 3.11 for the
rest and spend 32% of their latency in TTFT; `v5-scripts/p90_anatomy_armA.txt`).

What was tried for the top items, in order: MoE (candidate 1, no existing path); HC (#58716 kept; #50538 does not support
lowrank 256; lifting `fused_hc_mix`'s 16-row cap is slower, job 6875); then three launch-level ideas that attack the same heavy
periods without a kernel: DFlash2 (more tokens per verify), MTP depth 4 / depth 2, and a smaller prefill chunk (the slow
requests decode behind 8-16k-token prefill chunks: 1,018 of run 6829's prefill batches). None was faster (rows above).

## Where the time goes after the round (v5 head, shipped launch, c32)

Job 6876, `v5-final/results-profile`, window 20.1 s, GPU busy 95.0%, host gaps 5.0%; shares sum past 100% (PDL, side streams).

| Kernel | Arm A (job 6864) | v5 head (job 6876) | us/call (head) |
|---|---|---|---|
| MoE FC1, trtllm-gen FP8 `bmm_E4m3...t128x8` | 14.85% | **15.65%** | 54.9 |
| MoE FC2, `bmm_Bf16_E4m3...t128x8` | 8.52% | **8.90%** | 31.2 |
| HC combine: `hc_combine_kernel` -> #58716 gate + apply | 5.91% | 3.47% + 2.41% | 5.7 + 4.0 |
| HC mix past 24 rows (cuBLAS split-K + reduce, incl. the router GEMM; triton mean_mul_sigmoid; nvjet up; silu) | 3.74 + 2.95 + 2.33 + 1.84 + 0.94% | 4.20 + 3.01 + 2.25 + 2.05 + 0.93% | 4.5 / 3.2 / 3.7 / 3.6 / 1.5 |
| HC norm `grouped_gemma_rmsnorm` | 2.12% | 2.05% | 3.1 |
| TGV BF16 GEMM | 3.18% | 3.41% | 6.2 |
| trtllm-gen FMHA (prefill) | 3.24% | 3.08% | 43.4 |
| MoE activation / finalize / routing | 2.57 / 2.38 / 1.62% | 2.57 / 2.44 / 1.78% | 8.0 / 8.0 / 6.4 |
| prefill MoE FC1 / FC2 (`t128x64`) | 2.53 / 1.42% | 2.24 / 1.26% | 305.3 / 171.0 |
| `_fused_gate_sigmoid_mul_add` / QSA `_qsa_fused_kv_prepare` / GDN replayssm | 2.14 / 2.02 / 2.00% | 2.08 / 2.03 / 2.00% | 6.5 / 23.8 / 9.4 |

Top-5 after the round: MoE decode GEMMs (24.6%), HC (~19% across mix, norm and combine: 21.6% counting every split-K launch,
about 2.7 points of which are the router by round 4's call-site split), TGV BF16 GEMM (3.4%), prefill FMHA
(3.1%), MoE activation/finalize (5.0% together).

## Verdicts

- **Candidate 1, MoE FC1/FC2: no change.** 128x8 is already the smallest token tile; the autotuned tactic is within 1.7% of
  the best of 48; Triton is 1.4-1.6x slower; CUTLASS FP8 block-scale is unimplemented on Blackwell; DeepGEMM masked crashes on
  SM103; no open PR for this path. FC1 reaches 5.0-6.1 TB/s at decode M, so a better small-M kernel or fewer bytes (NVFP4)
  are the only levers.
- **Candidate 2, BF16 split-K GEMMs: no change.** Call sites resolved (HC mix down-projection past 24 rows, MoE router past 32);
  the existing faster kernels stop at M = 32 and the best swaps past it save at most 1.3 us per call (under 1% E2E).
- **Candidate 3, #58716: kept.** Bit-exact, gate passes, pinned +4.5% / +0.4% (FASTER); real AL +0.2% / -0.2% (flat).
  #50538 does not support this model's HC lowrank (256).
- **Candidate 4, MTP depth: stays 3.** Depth 4 -6.9% / -1.2% (real AL, 3600 s); depth 2 -0.2% / -1.1% (flat, 3600 s) and -5.2% / -1.1% (1200 s). Both gates pass; neither is faster.
- **Candidate 5, NVFP4 cell: +19.0% / +4.2% pinned, +7.3% / +0.2% real AL, evals inside the bars.** Reported as its own cell.
- **Candidate 6:** HC past 24 rows is the open item (no existing kernel, no applicable PR); DFlash2 -7.1% / -3.2% (real AL)
  and `--chunked-prefill-size 8192` -2.9% / -0.5% (pinned) dropped.

## Not done (next candidates)

- **A small-M FP8 block-scale MoE kernel for SM103** (FC1 + FC2 are 24.6% of the heavy window): trtllm-gen streams expert
  weights at 5.0-6.1 TB/s at M = 16-64 and 1.7-3.8 TB/s at M = 1-8 (B300 ~8 TB/s). A weight-streaming kernel that keeps
  more bytes in flight per expert (or fuses FC1, activation and FC2 per expert) is the largest code lever left on the FP8
  checkpoint; nothing open does it for this format.
- **A fused HC mix for 25-128 rows** (HC is ~19% of the window with norm and combine): the chain is five kernels and 14-15 us per site past 24 rows
  (`bench_hc_bf16.jsonl`) against ~8 MB of weights; FlashInfer's HC sum backend would need lowrank 256 support (pad Down+Inject
  to 384 rows) to cover this model.
- **NVFP4 with a matched draft**: the NVFP4 cell is +19% pinned but loses AL (2.59 -> 2.35); an MTP layer quantized or trained
  against the NVFP4 target, or the token map rebuilt for it, could recover the real-AL gap.
- The router (FlashInfer tgv, -1.1 to -1.3 us per call past M = 32) and gdn_in_proj (cudnn, -1.3 us at M = 40-64) swaps, and
  hc_mix_splitk to M <= 32, only as a bundle with a bigger change (each well under 1%).
- The NVFP4 cell's own profile (job 6883, `v5-scripts/profile_nvfp4_share.txt`, a lighter window: FC1 21.6 us/call) puts
  the NVFP4 MoE at 8.96% + 3.80% + 2.19% and the BF16 linears and HC on top: FlashInfer warp split-K dense GEMMs 8.48%,
  hc_mix_splitk 6.16%, hc_combine_gate 3.64%, FlashInfer split-K dense 3.47%, hc_combine 3.32%. On NVFP4 the next round's
  targets are the BF16 projections and HC, not the MoE.
- Carried from round 4: mixed chunk needs speculative verify in mixed steps; #55098 is the user's own open PR (this round adds
  no new number for it).

## Round 4 (kept from QWEN4_SOTA_V4_RESULTS.md, deleted on this branch)

- v4 trees: Arm A of round 4 = `ae136b4e1a` (= fork/qwen4-sota-v3); kept: open #53258 (leonardHONG, QSA FlashInfer
  block-sparse prefill, merge `e8bb25f2b8` incl. the v3 fix `1acf528d87`), the bit-exact trims (`13e0f064a0` = #55227
  `de50fe30c4` with `hc_mix_splitk` kept at M <= 24 (`2165f4ac66`) + BF16 CuTe DSL autotune to M = 32 (`ef8a0e5a0c`)), open
  #55098 (vincentzed, tcgen05 QSA decode index scoring for the FP8 indexer cache, `4204e654db`, on only with
  `SGLANG_ENABLE_QSA_INDEX_SCORE_DECODE_CUDA=1`), comment trim `098d255f9f`. Pushed as fork/qwen4-sota-v4 `eee26e16d6`.
- v4 final A/B (Arm A `ae136b4e1a` -> `098d255f9f`, c32, 1200 s): pinned (6772 -> 6829) E2E-norm p90 98.0 -> 157.4
  (+60.6%), tokens/GPU-s 176,299 -> 197,899 (+12.3%); real AL (6773 -> 6831) 93.6 -> 154.2 (+64.8%), 180,295 -> 200,972
  (+11.5%), AL 2.63 -> 2.59. Final gate 6838: text KL pass, image KL 7 of 9 misses all from #53258's prefill (decode-TF p99
  0.49581 vs 0.02), GSM8K 98.5, MMMU-Pro 75.0; accepted under Vincent's 2026-12-02/03 precedent (KL-only misses, evals pass).
- Dropped in round 4: #53986 (fused HC combine/norm + tcgen05 hc_mix: +4.0% alone, +1.0% on #53258), #55227 as merged (+2.7%,
  inside the band), MoE finalize mode 2 (+0.2%), #58750 (grouped TileLang verify scorer, +34.3% on stack A but #55098 is faster
  on the same base), MTP depth 2 on the final code (-0.9% / -1.6% real AL vs depth 3), `--enable-mixed-chunk` (-12.2%: mixed
  steps decode without speculation).
- Rig fix kept from round 4: every `ClientOSError(32, 'Broken pipe')` of rounds 2-3 was the keep-alive race on conversation
  117ebe75 turn 43 (sglang closes idle keep-alive sockets after 5 s, aiperf kept them 300 s); `ab.sh` runs agentx with
  `AIPERF_HTTP_KEEPALIVE_TIMEOUT=4`, and every comparison uses `compare.py --exclude 117ebe75:43` (drops that request from both
  arms; Arm A's 157.4 / 197,899 and 154.2 / 200,972 are computed that way).
- `--enable-mixed-chunk` crash (QSA `_qsa_build_write_plan` alignment assert on 1-token MIXED rows; main too, issue #55772): fixed
  by open #56050, pushed as fork/qwen4-mixed-chunk-fix `28a03d71e8` (origin/main `e1eea10b07` + #56050 `d2279aaf17`); not on
  this branch (two designs for the same QSA rows with #53258, and the flag measured -12.2%).
- Rounds 2-3 in one line each: round 3 = v2 head `2b2a44e9ad` + `--strip-thinking-cache` + #58651 `daace09733` (EAGLE topk=1
  chain fast path with the hot-token map) and the 131,072-row FR-Spec map `hot_swerank_131072.pt` (built from
  `nebius/SWE-rebench-openhands-trajectories` assistant turns; scripts in `~/work/ab-qwen4-sota/v3-scripts/`); round 2 = main
  `2cf8a1f43f` -> v2 stack + `--strip-thinking-cache`: E2E-norm p90 57.0 -> 96.6 (+69.5%), tokens/GPU-s 154,546 -> 175,715
  (+13.7%), jobs 6639 / 6715.
