# Qwen4-35B-A3B-FP8 on B300: v4 hill-climb round (temporary, delete before merge)

Branch `qwen4-sota-v4` (vincentzed/sglang). One B300 (SM103), TP1. Workload: AgentX replay
(`semianalysis_cc_traces_weka_062126`, agentx 1.0.14), c32, one run per arm, warmup 1. Image
`lmsysorg/sglang:nightly-dev-cu13-20261215-2e64d25d` (torch 2.15.0+cu134, flashinfer 0.7.7, sglang-kernel 0.4.12),
container `relay-q4v4-ab`. Rig `~/work/ab-qwen4-sota/v4-*` (mounted at `/ab`); every number below is in the named
result dir. Arm A = `ae136b4e1a` (= fork/qwen4-sota-v3) with round 3's final launch (v3 launch +
`--speculative-token-map hot_swerank_131072.pt`); its pinned speed run is round 3's job 6772 and its real-acceptance
run is round 3's job 6773.

**Result:** against Arm A at AgentX c32, the v4 head (code `098d255f9f`, launch = Arm A's + `SGLANG_ENABLE_QSA_INDEX_SCORE_DECODE_CUDA=1`)
moves E2E-normalized p90 interactivity **98.0 -> 157.4 tok/s/user (+60.6%)** and **tokens/GPU-s 176,299 -> 197,899
(+12.3%)** with the accept length pinned at 2.32 (compare.py FASTER; matched raw E2E p50/p90 2.5/16.6 -> 1.8/10.4 s, TTFT
p90 978 -> 710 ms, ITL p90 8.1 -> 4.7 ms). With real acceptance (vs Arm A's real-AL run 6773) it reads 93.6 -> 154.2
(+64.8%) and 180,295 -> 200,972 (+11.5%) at AL 2.63 -> 2.59. Three changes carry it: open #53258 (QSA FlashInfer
block-sparse prefill, +13.6% / +3.0% alone), the two bit-exact trims from round 3 (+4.7% / +0.9% on top of it), and open
#55098 (tcgen05 QSA decode scorer, bit-exact; +35.0% / +8.0% on top of those). The gate at the shipped launch passes text
KL and both evals (GSM8K 98.5, MMMU-Pro 75.0 vs 99.0 / 77.0, inside the bars) and misses image KL on 7 of 9 metrics, all
from #53258's prefill (decode-TF values identical to #53258 alone); every kept change proceeded under the 2026-12-02/03
precedent (KL-only misses, evals pass). MTP depth 2 won the 3600 s real-AL pair on Arm A (+3.6%) but is flat to slightly
slower on the final code (-0.9% / -1.6%), so the launch stays at depth 3. The client Broken pipe was a keep-alive race,
fixed in the rig. `--enable-mixed-chunk` crashed on a QSA alignment assert (main too); the fix is open #56050, pushed as
fork/qwen4-mixed-chunk-fix, and the flag measured -12.2%.

## Trees

| Tree | SHA | What | Where |
|---|---|---|---|
| Arm A | `ae136b4e1a` | round-3 head: v2 stack `2b2a44e9ad` + #58651 cherry-pick `daace09733` + formatting `f303205387` + v3 results | fork/qwen4-sota-v3 |
| #53258 merge | `e8bb25f2b8` | Arm A + v3's #53258 merge `c554154466` (open #53258 `4c4a6fe42e`, leonardHONG) and its fix `1acf528d87` | qwen4-sota-v4 (kept) |
| stack B (trims) | `13e0f064a0` | `e8bb25f2b8` + v3-combo `5db44bb619` = #55227 `de50fe30c4` merge with `hc_mix_splitk` kept at M <= 24 (`2165f4ac66`) + BF16 CuTe DSL autotune to M = 32 (`ef8a0e5a0c`, as `5db44bb619`) | qwen4-sota-v4 (kept) |
| #55098 | `4204e654db` | net diff of open #55098 `f70cba0018` (vincentzed, tcgen05 QSA decode index scoring for the FP8 indexer cache), registration rewritten in the stack's `_register_op` form; off unless `SGLANG_ENABLE_QSA_INDEX_SCORE_DECODE_CUDA=1` | qwen4-sota-v4 (kept) |
| comment trim | `098d255f9f` | bf16m32's comment cut to one line (review pass); the final measured code | qwen4-sota-v4 |
| #55227 as merged | `35d6e95f17` | Arm A + v3's #55227 merge `f594faaaf5` (incl. its M<=32 split-K mix) | local `v4-hc55227` |
| #53986 | `fd29cd9fc6` | Arm A + v3's #53986 merge `a2a504ded3` (open #53986 `3d133cc3cf`) | local `v4-hc53986` |
| #53258 | `e8bb25f2b8` | as above, measured alone | local `v4-qsa53258` |
| stack A | `38cf87122d` | `e8bb25f2b8` + #53986 + bf16m32 | local `v4-stackA` |
| #55098 on stack A | `10d41a7622` | stack A + #55098 net diff | local `v4-s5-55098` |
| #58750 on stack A | `afb7d25ca6` | stack A + net diff of open #58750 `453db52e78` (blankhoney, grouped verify TileLang scorer for d in {2,3,4,8}) | local `v4-s5-58750` |
| mixed-chunk fix | `28a03d71e8` | origin/main `e1eea10b07` + merge of open #56050 `d2279aaf17` (zzh-SJTU) | **fork/qwen4-mixed-chunk-fix** |
| mixed-chunk fix on v4 | `3de3554ab5` | Arm A + cherry-pick of `28a03d71e8` (one conflict in `qsa_indexer.py`) | local `v4-mixedfix` |

Measured trees are `git archive` copies under each rig's `pr/` (`TREE_SHA` inside); `v4-mktree.sh` makes them.
MoE finalize mode 2 is Arm A's tree with `SGLANG_OPT_QWEN_MOE_FINALIZE_GATE_MODE=2`.

## Launch

Shipped v4 launch = Arm A's launch + the #55098 env:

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

(`/ab/v3-tokmap` = `~/work/ab-qwen4-sota/v3-tokmap`.) Arm A's launch is the same without the env. Candidates ran Arm A's
launch plus their own flag or env; depth-2 rows add `--speculative-num-steps 2 --speculative-num-draft-tokens 3`. Pinned
speed arms add `SGLANG_SIMULATE_ACC_LEN=2.32 SGLANG_SIMULATE_ACC_METHOD=match-expected`; real-acceptance arms
(`REAL_AL=1`) and every gate run unpinned.

Jobs: `~/work/ab-qwen4-sota/v4-submit.sh <name> <time> <rig> VAR=value ...` (one `gbatch --gpus 1 ... gdx relay-q4v4-ab env
MODEL=... SERVER_ARGS="<Arm A launch>" ... bash /ab/ab.sh` per job; `EXTRA_ARGS` appends flags, `DEP`/`DEPALL` chain
jobs, `SCRIPT` swaps in `v4-scripts/ab-profile.sh`). Speed arms: `CONCS=32 ARMS=pr BASE_FROM=/ab/v4-a/results-c32 KL=0
EVAL=none SMOKE=0 COMPARE_ARGS="--exclude 117ebe75:43"`. Gates: `CONCS=none ARMS=pr BASE_FROM=/ab/v4-a/results-gate`.
Host comparisons: `v4-compare.sh <base arm dir> <pr arm dir>` (compare.py, always with `--exclude 117ebe75:43`). KL
limits: `v4-scripts/klgate.sh <gate dir>` (writes `kl_limits.txt`); eval bars: `v4-scripts/eval_bars.py`.

## Candidate 0: the client Broken pipe (rig fix)

Every `ClientOSError(32, 'Broken pipe')` in the v2/v3 runs (13) is conversation 117ebe75 turn 43, the only request whose
think gap after its previous turn is 5.000 s (+-1 ms); it failed 0.6 ms after the send, 13 of the 21 times it was sent
(`v4-scripts/pipe_gaps.py`, output `v4-scripts/pipe_gaps.txt`). sglang closes an idle keep-alive connection after 5 s
(`SGLANG_TIMEOUT_KEEP_ALIVE = EnvInt(5)`, the same on origin/main `e1eea10b07`), while aiperf 1.0.14 keeps pooled
connections for 300 s and aiohttp reuses one while it has been idle no longer than that. So at a 5.000 s gap the client
writes a 281,647-token request onto a socket the server is closing. That is a client/rig race, not a server bug: the
server's close is legal and aiohttp does not retry a POST.

- Rig fix: `ab.sh` runs agentx with `AIPERF_HTTP_KEEPALIVE_TIMEOUT=4`, so the client retires idle sockets before the
  server's 5 s. Every v4 run has 0 profiling errors, and 117ebe75 turn 43 is served on a fresh connection
  (`http_req_connection_reused` 0 in `v4-qsa53258/results-c32`).
- Comparisons with pre-fix runs (Arm A 6772 and 6773 both lost the request): `compare.py --exclude 117ebe75:43` drops
  that request from BOTH arms, ignores its error, and recomputes every axis from the per-request records without it. The
  recompute reproduces aiperf's aggregates exactly when nothing is excluded (6772: 98.0387 / 176,299.5), and the exclusion
  moves an arm that served the request by -0.01% on E2E-norm p90 and -0.13% on tokens/GPU-s
  (`v4-scripts/recompute_check.txt`). Every v4 A/B in this file uses it.
- Upstream note: the skill's `ab.sh` still runs with aiperf's 300 s keep-alive; the same one-line env fixes any rig
  against sglang's 5 s default.

## Correctness gates (unpinned; vs Arm A's gate base, job 6789)

Arm A's gate base (`v4-a/results-gate`, `ae136b4e1a` + 131k map, depth 3): GSM8K 99.0, MMMU-Pro 77.0 (200 q, greedy);
llm-parity-kl decode-mode teacher-forced, reference + a second capture on the same server as the noise floor. A metric
passes when it is at most max(floor x 1.35, floor + abs) (abs 0.005 for median/mean KL, 0.02 for p99, 0.002 for JSD;
top-1 diff: floor + 1.5 points). Floors and limits for the two that decide most rows: text decode-TF p99 0.15992 ->
limit 0.21589; image decode-TF p99 0.0 -> limit 0.02; image prefill top-1 0.59% -> limit 2.09%. Every gated metric of
every candidate, with its limit, is in that candidate's `results-gate/kl_limits.txt`; the table lists every miss and
the decode-TF p99 of both sets. Eval bar: compare.py's (1.5 points, or one standard error of the difference if larger).

| Candidate | Job | Unit tests | Text KL (decode-TF p99 vs 0.21589) | Image KL | GSM8K | MMMU-Pro | Verdict |
|---|---|---|---|---|---|---|---|
| #55227 as merged | 6794 | 71 passed | 0.12983, all 9 inside | miss: decode-TF p99 0.07242 vs 0.02 (other 8 inside) | 98.5 (bar 1.5) | 75.5 (bar 4.3) | KL miss 0.07242 vs limit 0.02; evals pass; proceeds under the 2026-12-02/03 precedent |
| #53986 | 6795 | 69 passed, 23 subtests | **miss: 0.22208** | 7 of 9 miss: prefill fwd_mean 0.04506 vs 0.00987, prefill JSD 0.00938 vs 0.00311, prefill top-1 5.05% vs 2.09%, decode-TF fwd_mean 0.03544 vs 0.005, decode-TF p99 0.59545 vs 0.02, decode-TF JSD 0.00782 vs 0.002, decode-TF top-1 5.27% vs 1.50% | 98.0 (bar 1.5) | 77.5 (bar 4.2) | KL misses (text p99 0.22208 vs 0.21589 and the 7 image misses); evals pass; proceeds under the precedent |
| #53258 + v3 fix | 6796 | 337 passed, 25 subtests | 0.21354, all 9 inside | 7 of 9 miss: prefill fwd_mean 0.04296, prefill JSD 0.00943, prefill top-1 5.05%, decode-TF fwd_mean 0.03019, decode-TF p99 0.49581, decode-TF JSD 0.00651, decode-TF top-1 3.91% (limits as above) | 98.0 (bar 1.5) | 75.5 (bar 4.3) | KL misses (image, 7); evals pass; proceeds under the precedent |
| MoE finalize mode 2 | 6797 | none | 0.19488, all 9 inside | 7 of 9 miss: prefill fwd_mean 0.04252, prefill JSD 0.00940, prefill top-1 5.29%, decode-TF fwd_mean 0.04362, decode-TF p99 0.69880, decode-TF JSD 0.00965, decode-TF top-1 6.05% | 98.0 (bar 1.5) | 76.0 (bar 4.2) | KL misses (image, 7); evals pass; proceeds under the precedent |
| `--enable-mixed-chunk` + fix (`3de3554ab5`) | 6801 | 358 passed | 0.19521, all 9 inside | 0.0, all 9 inside | 98.0 (bar 1.5) | 76.0 (bar 4.2) | PASS (no crash; 242 of 1,917 prefill batches mixed) |
| MTP depth 2 (Arm A tree) | 6814 | none | 0.17558, all 9 inside | 0.0, all 9 inside | 98.5 (bar 1.5) | 76.5 (bar 4.2) | PASS |
| stack A = #53258 + #53986 + bf16m32 | 6813 | 406 passed, 48 subtests | 0.19811, all 9 inside | 7 of 9 miss: prefill fwd_mean 0.04177, prefill JSD 0.00938, prefill top-1 5.54%, decode-TF fwd_mean 0.04078, decode-TF p99 0.60886, decode-TF JSD 0.00885, decode-TF top-1 5.27% | 98.0 (bar 1.5) | 78.0 (bar 4.2) | KL misses (image, 7); evals pass; proceeds under the precedent |
| stack B = #53258 + #55227 minus M32 mix + bf16m32 | 6819 | 408 passed, 25 subtests | **miss: 0.27177** | 7 of 9 miss, identical decode-TF values to #53258 alone: prefill fwd_mean 0.04350, prefill JSD 0.00957, prefill top-1 5.00%, decode-TF fwd_mean 0.03019, decode-TF p99 0.49581, decode-TF JSD 0.00651, decode-TF top-1 3.91% | 98.5 (bar 1.5) | 79.0 (bar 4.1) | KL misses (text p99 0.27177 vs 0.21589 and the 7 image misses); evals pass; proceeds under the precedent |
| #55098 on stack A (env on) | 6822 | 6 passed | 0.20157, all 9 inside | 7 of 9 miss, decode-TF values identical to stack A (p99 0.60886, fwd_mean 0.04078, JSD 0.00885, top-1 5.27%); prefill fwd_mean 0.04297, JSD 0.00955, top-1 5.78% | 98.0 (bar 1.5) | 76.0 (bar 4.2) | KL misses (stack A's); evals pass; proceeds under the precedent |
| #58750 on stack A | 6823 | 45 passed | 0.19811, all 9 inside | 7 of 9 miss, decode-TF values identical to stack A; prefill fwd_mean 0.04121, JSD 0.00931, top-1 5.83% | 98.0 (bar 1.5) | 78.5 (bar 4.2) | KL misses (stack A's); evals pass; proceeds under the precedent |
| **FINAL head `098d255f9f`, shipped launch (depth 3 + env)** | 6838 | (414 passed in 6828) | 0.15335, all 9 inside | 7 of 9 miss, decode-TF identical to #53258 alone (p99 0.49581, fwd_mean 0.03019, JSD 0.00651, top-1 3.91%); prefill fwd_mean 0.04197, JSD 0.00917, top-1 4.80% | 98.5 (bar 1.5) | 75.0 (bar 4.3) | KL misses only (all #53258's); evals pass; proceeds under the precedent |
| head, depth 2 + env | 6828 | 414 passed, 25 subtests | 0.20407, all 9 inside | 7 of 9 miss, the same decode-TF values; prefill fwd_mean 0.04304, JSD 0.00950, top-1 5.25% | 99.5 (bar 1.5) | 79.5 (bar 4.1) | KL misses only; evals pass |

Unit tests are the candidates' own test files, run in the pr tree inside the job (`UNIT_TESTS`, `results-gate/unit_test.log`).
The precedent (Vincent, 2026-12-03 "KL misses on ML4 gates whose evals pass -> accepted"; 2026-12-02 "image KL slightly
over a very tight same-server floor ... with MMMU-Pro inside the base's range -> accepted") is what let the KL-only rows
proceed; none of them had an eval miss, a crash or wrong output. Two things in the image KL column: the image set's
decode-TF floor is exactly 0, so any change to target numerics on those 8 prompts fails it; and the bit-exact additions
show up as identical decode-TF values (stack B = #53258 alone; #55098 and #58750 = stack A), which is the path-ran and
bit-exactness evidence for them. The text decode-TF p99 is not deterministic run to run (same-server floor 0.15992), so
#53258 alone reads 0.21354 and stack B, whose extra changes are bit-exact, reads 0.27177.

## AgentX A/B (c32, 1200 s, pinned AL 2.32 unless noted, one run per arm)

Base for every pinned row: Arm A, job 6772 (`v4-a/results-c32/1-base` -> `v3-map131k/results-c32/2-pr`). Every row is
`compare.py --exclude 117ebe75:43` (that request dropped from both arms; see candidate 0), saved as each result dir's
`verdict-excl.txt` (or the named file). The brief's noise band is about +-3%: compare.py's own band is 1.5%, so a
compare.py FASTER inside 3% is called flat here. Matched E2E = raw request latency over the requests both arms finished.
No run was repeated; no v4 run has a client error (the rig fix), so no row is INVALID.

| Step | Jobs | E2E-norm p90 tok/s/user | tokens/GPU-s | matched E2E p50 / p90 s | TTFT p90 ms | ITL p90 ms | AL | compare.py | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| A -> #55227 as merged | 6772, 6802 | 98.0 -> 100.7 (+2.7%) | 176,299 -> 178,751 (+1.4%) | 2.5 / 16.5 -> 2.4 / 15.8 | 978 -> 909 | 8.1 -> 7.9 | 2.32 / 2.32 | FASTER | flat (inside 3%), dropped |
| A -> #53986 | 6772, 6809 | 98.0 -> 101.9 (+4.0%) | 176,299 -> 178,106 (+1.0%) | 2.5 / 16.6 -> 2.4 / 15.7 | 978 -> 826 | 8.1 -> 8.1 | 2.32 / 2.32 | FASTER | faster -> stacked (stack A) |
| **A -> #53258** | 6772, 6807 | **98.0 -> 111.4 (+13.6%)** | **176,299 -> 181,625 (+3.0%)** | 2.5 / 16.6 -> 2.2 / 14.6 | 978 -> 859 | 8.1 -> 7.6 | 2.32 / 2.32 | FASTER | **kept** |
| A -> MoE finalize mode 2 | 6772, 6812 | 98.0 -> 98.2 (+0.2%) | 176,299 -> 176,947 (+0.4%) | 2.5 / 16.6 -> 2.5 / 16.3 | 978 -> 958 | 8.1 -> 8.0 | 2.32 / 2.32 | NOT FASTER | flat, dropped |
| A -> `--enable-mixed-chunk` + fix | 6772, 6810 | 98.0 -> 86.1 (-12.2%) | 176,299 -> 174,064 (-1.3%) | 2.5 / 16.6 -> 2.7 / 16.4 | 978 -> 855 | 8.1 -> 8.8 | 2.32 / 2.32 | SLOWER | dropped |
| A -> stack A (#53258 + #53986 + bf16m32) | 6772, 6815 | 98.0 -> 112.5 (+14.8%) | 176,299 -> 183,214 (+3.9%) | 2.5 / 16.6 -> 2.2 / 14.0 | 978 -> 669 | 8.1 -> 7.5 | 2.32 / 2.32 | FASTER | see stack B |
| #53258 -> stack A | 6807, 6815 | 111.4 -> 112.5 (+1.0%) | 181,625 -> 183,214 (+0.9%) | 2.2 / 14.5 -> 2.2 / 13.7 | 859 -> 669 | 7.6 -> 7.5 | 2.32 / 2.32 | NOT FASTER | #53986 adds nothing on #53258 |
| **A -> stack B (#53258 + #55227 minus M32 mix + bf16m32)** | 6772, 6821 | **98.0 -> 116.6 (+19.0%)** | **176,299 -> 183,187 (+3.9%)** | 2.5 / 16.6 -> 2.1 / 14.2 | 978 -> 752 | 8.1 -> 7.3 | 2.32 / 2.32 | FASTER | **kept** |
| stack A -> stack B | 6815, 6821 | 112.5 -> 116.6 (+3.7%) | 183,214 -> 183,187 (-0.0%) | 2.2 / 13.6 -> 2.2 / 14.2 | 669 -> 752 | 7.5 -> 7.3 | 2.32 / 2.32 | FASTER | B over A |
| #53258 -> stack B (the trims) | 6807, 6821 | 111.4 -> 116.6 (+4.7%) | 181,625 -> 183,187 (+0.9%) | 2.2 / 14.5 -> 2.2 / 14.2 | 859 -> 752 | 7.6 -> 7.3 | 2.32 / 2.32 | FASTER | trims kept in the stack |
| **stack A -> + #55098 (env on)** | 6815, 6824 | **112.5 -> 158.5 (+40.8%)** | **183,214 -> 198,270 (+8.2%)** | 2.2 / 13.6 -> 1.8 / 10.3 | 669 -> 635 | 7.5 -> 4.7 | 2.32 / 2.32 | FASTER | **kept** (A -> it: 98.0 -> 158.5, +61.6% / +12.5%) |
| stack A -> + #58750 | 6815, 6825 | 112.5 -> 151.2 (+34.3%) | 183,214 -> 195,322 (+6.6%) | 2.2 / 13.6 -> 1.9 / 10.9 | 669 -> 592 | 7.5 -> 5.1 | 2.32 / 2.32 | FASTER | not taken (#55098 faster on the same base) |
| depth 3 -> depth 2, both + map, **real AL, 3600 s** | 6790, 6791 | 108.5 -> 112.4 (+3.6%) | 217,441 -> 217,493 (+0.0%) | 2.7 / 12.7 -> 2.6 / 12.5 | 430 -> 418 | 7.4 -> 7.0 | 2.63 -> 2.29 | FASTER | depth 2 adopted |
| stack B -> head (+ #55098, env on) | 6821, 6829 | 116.6 -> 157.4 (+35.0%) | 183,187 -> 197,899 (+8.0%) | 2.2 / 14.2 -> 1.8 / 10.2 | 752 -> 710 | 7.3 -> 4.7 | 2.32 / 2.32 | FASTER | kept |
| **FINAL: A -> head `098d255f9f` (depth 3 + env)** | 6772, 6829 | **98.0 -> 157.4 (+60.6%)** | **176,299 -> 197,899 (+12.3%)** | 2.5 / 16.6 -> 1.8 / 10.4 | 978 -> 710 | 8.1 -> 4.7 | 2.32 / 2.32 | **FASTER** | **final A/B** |
| FINAL, **real AL**: A (6773) -> head, depth 3 | 6773, 6831 | 93.6 -> 154.2 (+64.8%) | 180,295 -> 200,972 (+11.5%) | 2.6 / 14.5 -> 1.8 / 10.1 | 514 -> 342 | 8.8 -> 5.2 | 2.63 -> 2.59 | FASTER | shipped launch |
| FINAL, **real AL**: A (6773) -> head, depth 2 | 6773, 6830 | 93.6 -> 152.8 (+63.3%) | 180,295 -> 197,714 (+9.7%) | 2.6 / 14.5 -> 1.9 / 10.2 | 514 -> 342 | 8.8 -> 5.2 | 2.63 -> 2.29 | FASTER | |
| head depth 3 -> depth 2, **real AL** | 6831, 6830 | 154.2 -> 152.8 (-0.9%) | 200,972 -> 197,714 (-1.6%) | 1.9 / 10.3 -> 1.9 / 10.4 | 342 -> 342 | 5.2 -> 5.2 | 2.59 -> 2.29 | SLOWER | depth stays 3 |

c32 is not KV-bound: running average 4.8-5.3 of 32 and queue 0 in every v4 run.txt checked (`v4-a/results-c32-realal-3600`,
`v4-mtp2/...`, `v4-qsa53258/results-c32`, `v4-stackA/results-c32`). The box-contention check (tokenizer/detokenizer/
scheduler CPU-seconds from `server_metrics_export.csv`, `v4-scripts/cpu_check.sh`; `cpu_check.txt` in each result dir,
`v4-final/cpu_check.txt`) is clean: scheduler CPU-seconds stay at 1,214-1,236 per 1200 s run, and tokenizer CPU-seconds per
request served are within 10% of the matching Arm A run (largest: real-AL depth 2, 0.0720 vs 6773's 0.0658 s).

## Candidate 4: `--enable-mixed-chunk`

**Root cause** (job 6792, `v4-mixed/results-repro`, servers with `CUDA_LAUNCH_BLOCKING=1`, GSM8K as the load). A MIXED
batch runs every running request as a 1-token extend row, so its prefix is `seq_len - 1`, which is almost never a
multiple of the QSA compress ratio (4). `QwenSparseAttnBackend._qsa_build_write_plan` asserts
`torch._assert_async((prefix_lens % ratio == 0).all())` (radix prefixes are page-aligned, so pure extends always pass),
the assert fires device-side, and the next host-synchronising op dies (round 3 saw it as CUBLAS_STATUS_EXECUTION_FAILED
in the PLE forward). Synchronous trace: `qwen_sparse_attn_backend.py:798` on origin/main `e1eea10b07`
(`1-base/c0/server.log`) and `:800` on Arm A (`3-pr/c0/server.log`), both at the first mixed batch, GSM8K 0.0.
**main has it too** (open issue #55772, Qwen4-35B-A3B-FP8 on H200).

**Open PRs for the same crash:** #55780 (Parrotools; relaxes the assert for 1-token MIXED rows and compresses the
straddling group from the ring; conflicts with main in 3 files), #56050 (zzh-SJTU; plans only whole groups from
`ceil(prefix / ratio)` and compresses groups that straddle any unaligned extend prefix from ring + chunk: MIXED decode
rows, chunked-prefill continuations off the grid, streaming-session turns; clean on main) and #38180 (disables mixed
chunk for compressed QSA). The fix is #56050, merged unmodified: **fork/qwen4-mixed-chunk-fix `28a03d71e8`** = origin/main
`e1eea10b07` + #56050 `d2279aaf17` (no PR opened). In the same job: main + fix served GSM8K 98.5 with 89 of 96 prefill
batches mixed, and Arm A + the cherry-pick (`3de3554ab5`; one conflict in `qsa_indexer.py`'s `project_qk` call:
v4's `keys_cached` guard and decode-only `q_heads_padded` kept, #56050's `fused_store` condition taken) served it with 84
of 91 mixed, no crash (GSM8K 96.5 there; the full gate 6801 then read 98.0 with 242 of 1,917 prefill batches mixed).
Open #57810 (folds the GDN ReplaySSM ring before mixed steps) only matters for an fp32 SSM state: this launch's bf16
ring folds on every commit.

**Gate:** PASS (row above). **Speed:** SLOWER, -12.2% / -1.3% (job 6810): 1,868 of 2,365 prefill batches were mixed, and
in a mixed step the running requests decode 1 token without speculation (ITL p90 8.1 -> 8.8 ms), which costs more than
the shorter prefill stalls save (TTFT p90 978 -> 855 ms).

**Not carried into the final head.** The cherry-pick was gated and measured on Arm A (local `v4-mixedfix`). The kept
#53258 brings its own unaligned-prefix handling for MIXED batches (`has_unaligned_prefix` in `_qsa_build_write_plan`), and
#56050 on top of it conflicts in 5 hunks of `qwen_sparse_attn_backend.py` and 2 of `qsa_indexer.py`: two designs for the
same rows. Merging them would redesign the QSA write plan on the hot path for a flag the launch does not use, so the fix
stays on fork/qwen4-mixed-chunk-fix.

## Candidate 3: MTP depth 2 with the 131k map, real acceptance, 3600 s

Jobs 6790 (depth 3 + map, `v4-a/results-c32-realal-3600`) and 6791 (depth 2 = `--speculative-num-steps 2
--speculative-num-draft-tokens 3` + map, `v4-mtp2/results-c32-realal-3600`), Arm A's tree, unpinned, 3600 s, c32, the
fixed rig (0 errors on both): E2E-norm p90 108.5 -> 112.4 (+3.6%, past the 3% band), tokens/GPU-s 217,441 -> 217,493
(+0.0%), TTFT p90 430 -> 418 ms, ITL p90 7.4 -> 7.0 ms, AL 2.63 -> 2.29, compare.py FASTER
(`verdict-vs-depth3.txt`). Gate 6814 passes, so depth 2 was adopted for the stack. (The 3600 s runs read far higher
tokens/GPU-s than 1200 s ones: Arm A real-AL is 217,441 here and 180,295 in the 1200 s job 6773, as the cache hit rate
keeps rising: 96.8% vs 95.5%.)

**Then dropped on the final code.** On the head (`v4-final`, 1200 s, real AL) depth 2 reads 154.2 -> 152.8 (-0.9%) and
200,972 -> 197,714 (-1.6%) against depth 3 (compare.py SLOWER at its 1.5% band, flat at 3%). The likely reason: depth 2's
edge on Arm A came from the TileLang scorer, which reads a request's compressed keys once per verify row (4 rows at depth 3,
3 at depth 2); #55098 reads them once per request group. The shipped launch stays at depth 3.

## Where the time goes after the round (final head, shipped launch, c32)

GPU-only torch profile, job 6839 (`v4-final/results-profile-d3`, `v4-scripts/ab-profile.sh` = `ab.sh` + a profile of 1,500
forward steps 480 s into a 900 s real-acceptance replay; `v4-scripts/prof_share.py`, full table
`v4-scripts/profile_final_d3_share.txt`). Window 18.3 s, GPU busy 96.1%, host gaps 3.9%; shares sum past 100% (PDL, side
streams). The window is a heavy one: 11.8 running requests and 2.51M context tokens per decode step on average, against
the run's 4.2 running. The round-start comparison is the same kind of window on stack A + depth 2 before #55098 (job 6820,
`v4-scripts/profile_stackA_d2_share.txt`: 13.9 running, 2.97M tokens); round 3's profile (light window) is in
`v3-scripts/profile_map131k_share.txt`.

| Kernel | Share (stack A, before #55098) | Share (final head) | us/call (final) |
|---|---|---|---|
| QSA decode scorer: TileLang `kernel_kernel` -> #55098 `qsa_index_score::decode_kernel` | 27.5% (370.8 us) | 1.8% (other TileLang kernels 1.5%) | 20.8 |
| MoE FC1, trtllm-gen FP8 `bmm_E4m3...t128x8` | 12.3% | **16.6%** | 52.1 |
| MoE FC2, `bmm_Bf16_E4m3...t128x8` | 7.1% | **9.5%** | 29.9 |
| HC combine (`hc_combine_kernel`; stack A used #53986's `hc_combine_logits` 4.4%) | - | **5.6%** | 9.5 |
| BF16 GEMMs on cuBLAS split-K (`nvjet ... 64x32 splitK` + `splitKreduce`; call sites not resolved here: HC mix past M = 24 or linears past M = 32) | 2.4% | **7.3%** | 4.4 / 3.2 |
| TGV BF16 GEMM | 2.6% | 3.1% | 6.4 |
| trtllm-gen FMHA (prefill, persistent grouped) | 1.9% | 3.1% | 43.3 |
| MoE activation / finalize / gate-sigmoid-mul-add | 2.2% / 2.0% / 1.8% | 2.8% / 2.7% / 2.4% | 7.9 / 7.9 / 6.8 |
| GDN ReplaySSM spec | 1.7% | 2.1% | 8.7 |

Path proof for the kept changes: #55098's `qsa_index_score::decode_kernel` ran 15,862 times (the 1,705 TileLang `kernel_kernel`
calls left, 161 us each, are other TileLang QSA kernels such as prefill scoring); #53258's prefill path shows in its gate (prefill KL moved) and
in TTFT; the #55227 trim's `hc_combine_norm_decode_kernel` ran 38,407 times in the depth-2 profile of the same head
(`profile_final_d2_share.txt`).

## Verdicts

- **Candidate 0, the Broken pipe: fixed in the rig.** A keep-alive race between aiperf (300 s) and sglang (5 s) on the
  one request with a 5.000 s think gap; `AIPERF_HTTP_KEEPALIVE_TIMEOUT=4` in `ab.sh` removes it, and `compare.py
  --exclude 117ebe75:43` keeps the pre-fix Arm A runs comparable. Not a server bug (main has the same 5 s default).
- **#53258 (QSA FlashInfer block-sparse prefill, metadata caching, gvr_2 top-k): kept.** Image KL misses only (7 of 9),
  evals pass, precedent; +13.6% / +3.0% alone, FASTER. It is most of the prefill gain (TTFT p90 978 -> 859 ms).
- **#55227 minus its M<=32 mix + bf16m32 (the bit-exact trims): kept, inside the stack.** Measured as one change on top
  of #53258: +4.7% / +0.9% (stack B vs #53258), and they leave every image decode-TF value of #53258 unchanged.
- **#55098 (tcgen05 QSA decode scorer, env `SGLANG_ENABLE_QSA_INDEX_SCORE_DECODE_CUDA=1`): kept.** The re-profile put
  the TileLang decode scorer on top (27.5% of a heavy window); #55098 is bit-exact on the image decode-TF set and measured
  +40.8% / +8.2% on stack A, ITL p90 7.5 -> 4.7 ms. Applied to stack B for the final head.
- **MTP depth 2 (with the map): not shipped.** It won the 3600 s real-AL pair on Arm A (+3.6% / +0.0%, gate passes) but
  is -0.9% / -1.6% against depth 3 on the final head, so the launch stays at depth 3.
- **#53986 (fused HC combine/norm + tcgen05 hc_mix): dropped.** Alone +4.0% / +1.0% (FASTER), but on top of #53258 it
  adds +1.0% / +0.9% (stack A vs #53258), stack B measured +3.7% over stack A, and it conflicts with the #55227 trim in
  `hyperconnection.py`. It also misses text KL (0.22208 vs 0.21589).
- **#55227 as merged: dropped.** +2.7% / +1.4%, inside the 3% band (compare.py FASTER at its own 1.5%).
- **MoE finalize mode 2: dropped.** +0.2% / +0.4%, NOT FASTER.
- **#58750 (grouped TileLang verify scorer): not taken.** +34.3% / +6.6% on stack A, but #55098 is faster on the same base
  and, once on, takes every FP8 scoring call #58750 would speed up.
- **`--enable-mixed-chunk`: dropped from the launch; crash fixed on fork/qwen4-mixed-chunk-fix.** Root cause above; with
  the fix the gate passes and the speed is -12.2% / -1.3% (mixed steps decode without speculation). The fix is not carried
  into the head (two designs for the same QSA rows with #53258).

## Not done (next candidates)

- **MoE FC1/FC2 (trtllm-gen FP8 `bmm_*`) is now the top cost: 26.1% of a heavy window** (16.6% + 9.5%, 52.1 / 29.9 us per
  call at about 12 running requests x 4 rows). Look for an open MoE-runner PR for Qwen4 FP8 at small M on SM103 (tile
  choice for M = 24-64, or fusing FC1's input quant and FC2's finalize) before writing a kernel.
- **BF16 GEMMs on cuBLAS split-K grew to 7.3%** of the heavy window (nvjet split-K 4.1% + `splitKreduce` 3.2%; TGV 3.1%
  more), against 2.4% in stack A's window. At about 47 verify rows they are past both the HC split-K mix (M <= 24 after the
  trim) and bf16m32's CuTe DSL path (M <= 32). First resolve which call sites they are (a profile with CPU stacks), then a
  CUPTI bench at M = 33-64 (`v3-scripts/bench_bf16_linears.py`) says whether raising either limit pays.
- **HC combine** (`hc_combine_kernel` 5.6% in the final window) and #58716 (bit-exact early inject gate,
  M > 32, opened 2026-12-16) are the next HC trims; #53986's tcgen05 HC mix cut TTFT p90 further than stack B (669 vs 752 ms)
  but lost on E2E-norm p90, so a prefill-only use of its mix (large M) on top of stack B is worth one run.
- **MTP depth on the final code**: depth 3 and depth 2 are flat at 1200 s (depth 2 -0.9% / -1.6%). A 3600 s real-AL pair
  on the head would settle it, and depth 4 is worth one run now that the scorer no longer pays per verify row.
- **#58750** (grouped TileLang verify scorer) is the fallback if #55098 cannot land: +34.3% / +6.6% on stack A.
- **Mixed chunk** loses because mixed steps decode without speculation (-12.2%). A speculative-verify-in-mixed-step path
  (open #49424 does it for DSPARK on NPU) is the precondition for it to help.
- **Upstream**: #55098 is the user's own open PR; this round is a second AgentX result for it (Qwen4-35B-A3B-FP8, c32,
  +40.8% / +8.2% on stack A). The keep-alive fix belongs in the skill's `ab.sh` too.

## Round 3 (kept from QWEN4_SOTA_V3_RESULTS.md, deleted on this branch)

- v3 trees: Arm A of round 3 = `2b2a44e9ad` (v2 head) + `--strip-thinking-cache`; kept: open #58651 `04eb18698a`
  (kaitzu868) cherry-picked as `daace09733` (EAGLE topk=1 chain fast path with a hot-token map) + formatting `f303205387`.
- v3 final A/B (`2b2a44e9ad` -> v3 head + 131,072-row map, jobs 6750 vs 6772, pinned): E2E-norm p90 94.5 -> 98.0 (+3.8%),
  tokens/GPU-s 176,071 -> 176,299 (+0.1%); real acceptance 2.62 -> 2.63 (6752 vs 6773); gate 6771 passed.
- Draft token map (`--speculative-token-map`, sglang's FR-Spec hot-vocabulary path for the NEXTN draft; it cannot change
  the output, only acceptance): `~/work/ab-qwen4-sota/v3-tokmap/hot_swerank_131072.pt` = token frequency of the assistant
  turns of the first 2,000 rows of `nebius/SWE-rebench-openhands-trajectories` (Qwen4 tokenizer, all 33 special tokens),
  padded with the lowest BPE ranks to 131,072 rows (53% of the 248,320-row head); 99.80% coverage of 725,064 tokens Arm A
  generated on AgentX. Scripts: `~/work/ab-qwen4-sota/v3-scripts/build_token_map.py`, `outlog_coverage.py`.
- Round 2 (v2): main `2cf8a1f43f` -> v2 stack + `--strip-thinking-cache` (jobs 6639 / 6715): E2E-norm p90 57.0 -> 96.6
  (+69.5%), tokens/GPU-s 154,546 -> 175,715 (+13.7%). The v2 stack = main + #55440, #55496, #55441, #55481, #55489,
  #55533, #55680 + opt1 split HC combine `e431ffe558`, opt2 gvr_2 decode top-k `f24058ab3c`, opt4 prompt-end recurrent
  state under `--strip-thinking-cache` `8b0f9a30e0`, PD gate fix `ca8c84ac97`.
