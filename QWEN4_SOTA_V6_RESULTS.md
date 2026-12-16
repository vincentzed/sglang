# Qwen4-35B-A3B on B300: v6 hill-climb round (temporary, delete before merge)

Branch `qwen4-sota-v6` (vincentzed/sglang). One B300 (SM103), TP1. Workload: AgentX replay
(`semianalysis_cc_traces_weka_062126`, agentx 1.0.14), c32, 1200 s, one run per arm, warmup 1. Image
`lmsysorg/sglang:nightly-dev-cu13-20261215-2e64d25d` (torch 2.15.0+cu134, flashinfer 0.7.7, sglang-kernel 0.4.12; still the
newest local nightly and the image of Arm A's runs), container `relay-q4v6-ab`. Rig `~/work/ab-qwen4-sota/v6-*` (mounted at
`/ab`); every number below is in the named result dir or file. Arm A (FP8) = the v5 head `e92752dee2` (code `9800979451`) with
round 5's launch; its speed runs are round 5's jobs 6857 (pinned) and 6872 (real acceptance), linked as
`v6-a/results-c32/1-base` and `v6-a/results-c32-realal/1-base`; its gate base was captured fresh (job 6912). The NVFP4 cell's base
was rerun on the v5 head (not reused from 6866/6867, which ran on the v4 tree): jobs 6910 (real AL), 6913 (pinned), 6911 (gate).

**Result.** The round's win is the NVFP4 cell's draft. Its acceptance gap (real AL 2.59 -> 2.35 in round 5) has one cause:
`nvidia/Qwen4-35B-A3B-NVFP4` ships the pre-2026-12-07 MTP head, while Qwen re-released a retrained MTP head ("Update MTP
weights (1207)") that the FP8 checkpoint carries. Serving the NVFP4 target with the FP8 checkpoint's 1207 MTP layer as the draft
(launch flags only, `--speculative-draft-model-path Qwen/Qwen4-35B-A3B-FP8 --speculative-draft-model-revision 96ea0a8503...`)
moves the NVFP4 cell, with real acceptance, **161.6 -> 185.8 tok/s/user E2E-norm p90 (+14.9%)** at **203,022 -> 210,626
tokens/GPU-s (+3.7%)**, AL 2.31 -> 2.64 (compare.py FASTER); pinned it is flat (190.4 -> 187.8, -1.4%), as it should be. Its
gate passes all 18 KL metrics against the NVFP4 base and both evals (GSM8K 99.0, MMMU-Pro 78.0 vs 98.0 / 77.5). Against FP8 Arm A
the adopted NVFP4 cell is **154.5 -> 185.8 (+20.3%)**, 200,509 -> 210,626 (+5.0%) with real acceptance and 164.5 -> 187.8
(+14.2%), 198,690 -> 206,147 (+3.8%) pinned. The reverse check confirms the cause: the FP8 target with the old MTP head drops
to AL 2.32 and 136.8 (-11.4%). On the FP8 track no change measured a win: a deterministic fused HC mix kernel for 25-128 rows
(three designs) and open #53986's tcgen05 mix all stay within -45% to +8% of Arm A's path per site (bar: 20%), the MoE FC1+FC2
gap to the measured streaming bandwidth is 20-21% at the heavy-window M (bar: 25%), and running the M > 32 exact inject gate
on the HC side stream is bit-exact and passes its gate but is flat (-0.6% / +0.2% pinned). The FP8 head is therefore unchanged
(final FP8 A/B = Arm A against itself).

## Trees

| Tree | SHA | What | Where |
|---|---|---|---|
| Arm A = final FP8 head | `e92752dee2` (code `9800979451`) | v5 head: round 4 head + #58716 (bit-exact M > 32 HC combine) + formatting | fork/qwen4-sota-v5; this branch's code |
| NVFP4 cell base | `e92752dee2` | Arm A's tree serving `nvidia/Qwen4-35B-A3B-NVFP4` (snapshot `8e5a3e908c`) | rig `v6-nvfp4/base` |
| NVFP4 adopted config | `e92752dee2` | NVFP4 cell + the FP8 checkpoint's 1207 MTP as draft (launch only) | rig `v6-nvdraft/pr` |
| async exact gate | `27b8a224ec` (`356dd12f0d` + fix) | v5 head + the M > 32 `hc_inject_gate_exact` on the HC gate stream outside the prefill runner | side branch fork/qwen4-sota-v6-asyncgate (not merged: flat) |
| fused HC mix | `dd6a17e3f3` (v1, measured as tree `v6-hcmix/v1`), `280b2603a6` (v2), `3df16b8959` (v3, fused), `be7f11b026` (formatting) | `hc_mix_rows`: deterministic HC mix for 25..128 rows (three PDL-chained mma.sync kernels; v3 adds one persistent kernel with two grid barriers) + `test_hc_mix_rows.py` (11 passed on `be7f11b026`, job 6955, `v6-hcmix/unit_test_final.log`) | side branch fork/qwen4-sota-v6-hcmix (not merged: CUPTI bar missed) |

Speed and gate trees are `git archive` copies under each rig's `pr/` or `base/` (`TREE_SHA` inside); `v6-mktree.sh` makes them.
CUPTI benches import the trees `v6-hcmix/v1`, `v2`, `v3` (rsync copies of the commits above; `TREE_SHA` inside) and
`v4-hc53986/pr` (#53986 `fd29cd9fc6`, from round 4).

## Launch

FP8 (Arm A, unchanged from round 5):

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

NVFP4 cell, adopted: the same launch with `--model-path nvidia/Qwen4-35B-A3B-NVFP4 --served-model-name
nvidia/Qwen4-35B-A3B-NVFP4` and two added flags:

```
  --speculative-draft-model-path Qwen/Qwen4-35B-A3B-FP8 \
  --speculative-draft-model-revision 96ea0a8503cae69ab63ba4710bce595e50d2998e
```

(sglang accepts a separate draft path for Qwen4-Exp NEXTN and logs "DeepSeek MTP does not require setting
speculative_draft_model_path"; the draft then loads `Qwen4ExpForCausalLMMTP` with `quant=fp8`, 2.70 GB, from the FP8 checkpoint.)
`/ab/v3-tokmap` = `~/work/ab-qwen4-sota/v3-tokmap`; ab.sh adds `--enable-metrics`. Pinned speed arms add
`SGLANG_SIMULATE_ACC_LEN=2.32 SGLANG_SIMULATE_ACC_METHOD=match-expected`; real-acceptance arms (`REAL_AL=1`) and every gate run
unpinned. Variants measured: the 1207 head in BF16 as draft = `--speculative-draft-model-path Qwen/Qwen4-35B-A3B
--speculative-draft-model-revision c93e56b88723044caa5fb44d752795e41f7a0cc8`; no token map = the adopted launch without
`--speculative-token-map`; the reverse check = the FP8 launch with `--speculative-draft-model-path Qwen/Qwen4-35B-A3B-FP8
--speculative-draft-model-revision 4d35041fcd017a5608bd83bb65388757919d029c` (the pre-1207 FP8 snapshot).

Jobs: `~/work/ab-qwen4-sota/v6-submit.sh <name> <time> <rig> VAR=value ...` (copy of v5's: one `gbatch --gpus 1 ... gdx
relay-q4v6-ab env MODEL=... SERVER_ARGS="<launch>" SERVER_ENV="SGLANG_ENABLE_QSA_INDEX_SCORE_DECODE_CUDA=1 ..." ... bash /ab/ab.sh`;
host env `PIN=1`, `MODEL`, `EXTRA_ARGS`, `NOMAP=1`, `DEP`, `SCRIPT=/ab/v6-scripts/ab-profile.sh`). Speed: `CONCS=32 ARMS=pr|base
KL=0 EVAL=none` (+ `REAL_AL=1`); gates: `CONCS=none ARMS=pr BASE_FROM=/ab/<base rig>/results-gate` (NVFP4 gates pass the FP8
KL prompt files, same tokenizer). Host comparisons: `v6-compare.sh <base arm dir> <pr arm dir>` (compare.py `--exclude
117ebe75:43`); KL limits `v6-scripts/klgate.sh <gate dir> <base gate dir>`; floors `v6-scripts/klfloor.sh`; eval bars
`v6-scripts/eval_bars.py`; CPU contamination `v6-scripts/cpu_check.sh`. The client venv (`/opt/agentx-venv`) was built with uv
and includes xgrammar 0.2.9 (the NVIDIA tokenizer imports it, round 5). Arm A's symlinks are relative
(`../../v5-hc58716/results-c32/2-pr`, `../../v5-final/results-c32-realal/2-pr`) so they resolve on the host and in the container.

## Correctness gates (unpinned)

Policy (brief): each candidate is gated against its own base tree with a fresh same-server noise capture; GSM8K and MMMU-Pro
bars are hard. Bases: FP8 = v5 head + Arm A launch (job 6912, `v6-a/results-gate`: GSM8K 98.0, MMMU-Pro 77.5); NVFP4 = v5 head +
NVFP4 checkpoint (job 6911, `v6-nvfp4/results-gate`: GSM8K 98.0, MMMU-Pro 77.5). Limit = max(floor x 1.35, floor + abs) (abs
0.005 median/mean, 0.02 p99, 0.002 JSD; top-1 floor + 1.5 points); floors in each base's `kl_floor.txt`. FP8 floors -> limits that
decide most rows: text decode-TF p99 0.07239 -> 0.09773, top-1 1.56% -> 3.06%, prefill top-1 2.78% -> 4.28%; image decode-TF all
0.0 -> 0.02 / 0.005 / 0.002 / 1.50%, image prefill top-1 0.54% -> 2.04%. NVFP4 floors -> limits: text decode-TF p99 0.12172 ->
0.16432, fwd_mean 0.00698 -> 0.01198, top-1 1.37% -> 2.87%, prefill top-1 2.70% -> 4.20%; image decode-TF all 0.0, prefill top-1
-> 2.38%. Every metric with its limit is in the candidate's `results-gate*/kl_limits.txt`; eval bars in `eval_bars.txt`.

| Candidate | Job | Unit tests | Text KL (9 metrics) | Image KL (9 metrics) | GSM8K | MMMU-Pro | Verdict |
|---|---|---|---|---|---|---|---|
| **NVFP4 + 1207 FP8 draft** (adopted NVFP4 config), vs NVFP4 base | 6920 | none (launch only) | all inside: decode-TF p99 0.16170 vs 0.16432, fwd_mean 0.00930 vs 0.01198, JSD 0.00215 vs 0.00361, top-1 1.95% vs 2.87%; prefill fwd_mean 0.00580 vs 0.01599, top-1 1.80% vs 4.20% | all inside: decode-TF 0.0 on every metric; prefill fwd_mean 0.00627 vs 0.01301, top-1 0.74% vs 2.38% | 99.0 (base 98.0, bar 1.5) | 78.0 (base 77.5, bar 4.2) | **PASS**; logged AL on the gate traffic 2.50 -> 2.91 |
| async exact gate `27b8a224ec`, vs FP8 base | 6948 | test_hc_combine.py 85 passed | all inside: decode-TF p99 0.09435 vs 0.09773, fwd_mean 0.00484 vs 0.00871, top-1 1.37% vs 3.06%; prefill fwd_mean 0.00921 vs 0.01331, top-1 2.47% vs 4.28% | all inside: decode-TF 0.0 on every metric; prefill fwd_mean 0.00482 vs 0.00880, top-1 0.88% vs 2.04% | 98.0 (base 98.0, bar 1.5) | 79.5 (base 77.5, bar 4.1) | PASS (bit-exact kernel; not adopted: flat) |
| **final FP8 head** = Arm A code | 6912 | - | base itself: noise capture vs reference = the floors above (all inside) | floors above (decode-TF 0.0) | 98.0 | 77.5 | gate base (unchanged code) |

`async exact gate` first attempt (`356dd12f0d`, jobs 6946/6947, `v6-asyncgate/results-*-failed-prefillgraph`) died at prefill
CUDA graph capture ("captureEnd called with no active capture": the breakable prefill graph ends a segment inside the sublayer,
before combine() joins the side stream); `27b8a224ec` keeps the prefill runner on the main stream. The hcmix side branch was
not gated (it missed the CUPTI bar); its held A/B jobs 6932/6933 were cancelled.

## AgentX A/B (c32, 1200 s, one run per arm)

Every row is `compare.py --exclude 117ebe75:43` via `v6-compare.sh`, saved as the named `verdict-*.txt`. About +-3% is noise
(brief); compare.py's band is 1.5%. Matched E2E = raw request latency over the requests both arms finished. CPU check
(`cpu_check.txt` in each dir): scheduler CPU-seconds within 2% and tokenizer CPU-seconds per request within 7% of the run each
is compared with, so no run was contaminated by box load. No arm was repeated.

| Step | Jobs | E2E-norm p90 tok/s/user | tokens/GPU-s | matched E2E p50 / p90 s | TTFT p90 ms | ITL p90 ms | AL | compare.py | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| **NVFP4 base -> + 1207 FP8 draft, real AL** | 6910, 6914 | **161.6 -> 185.8 (+14.9%)** | **203,022 -> 210,626 (+3.7%)** | 1.7 / 9.5 -> 1.5 / 8.0 | 330 -> 310 | 4.9 -> 4.2 | 2.31 -> 2.64 | FASTER | **adopted** (`v6-nvdraft/results-c32-realal-fp8mtp/verdict-vs-nvfp4-base.txt`) |
| **NVFP4 base -> + 1207 FP8 draft, pinned** | 6913, 6944 | 190.4 -> 187.8 (-1.4%) | 207,305 -> 206,147 (-0.6%) | 1.5 / 8.5 -> 1.5 / 8.8 | 767 -> 722 | 3.8 -> 3.9 | 2.32 / 2.32 | NOT FASTER | flat at a fixed AL, as expected (`v6-nvdraft/results-c32-fp8mtp/verdict-vs-nvfp4-base.txt`) |
| + 1207 FP8 draft -> 1207 BF16 draft, real AL | 6914, 6916 | 185.8 -> 187.0 (+0.7%) | 210,626 -> 210,406 (-0.1%) | 1.5 / 7.8 -> 1.6 / 8.0 | 310 -> 307 | 4.2 -> 4.1 | 2.64 -> 2.62 | NOT FASTER | flat; not adopted (vs NVFP4 base: +15.7% / +3.6%) |
| + 1207 FP8 draft -> same without the token map, real AL | 6914, 6917 | 185.8 -> 180.4 (-2.9%) | 210,626 -> 209,149 (-0.7%) | 1.5 / 7.9 -> 1.6 / 8.5 | 310 -> 306 | 4.2 -> 4.3 | 2.64 -> 2.65 | SLOWER | the map costs no acceptance; kept (vs base: +11.6% / +3.0%) |
| reverse check: Arm A -> FP8 target + pre-1207 draft, real AL | 6872, 6915 | 154.5 -> 136.8 (-11.4%) | 200,509 -> 192,976 (-3.8%) | 1.9 / 9.7 -> 2.1 / 12.3 | 349 -> 350 | 5.1 -> 6.0 | 2.61 -> 2.32 | SLOWER | confirms the cause (`v6-mtpver/.../verdict-vs-armA.txt`) |
| async exact gate, pinned | 6857, 6949 | 164.5 -> 163.6 (-0.6%) | 198,690 -> 198,999 (+0.2%) | 1.8 / 10.4 -> 1.8 / 10.4 | 768 -> 681 | 4.8 -> 4.6 | 2.32 / 2.32 | NOT FASTER | dropped (`v6-asyncgate/results-c32/verdict-vs-armA.txt`) |
| **FINAL FP8: Arm A -> final FP8 head** | 6857 / 6872 | 164.5 pinned, 154.5 real AL | 198,690 / 200,509 | - | 768 / 349 | 4.8 / 5.1 | 2.32 / 2.61 | - | identical code (no FP8 change kept) |
| cross-cell: FP8 Arm A -> adopted NVFP4 config, real AL | 6872, 6914 | 154.5 -> 185.8 (+20.3%) | 200,509 -> 210,626 (+5.0%) | 1.9 / 9.7 -> 1.5 / 8.2 | 349 -> 310 | 5.1 -> 4.2 | 2.61 -> 2.64 | FASTER | `verdict-vs-armA-fp8.txt` (different checkpoint) |
| cross-cell: FP8 Arm A -> adopted NVFP4 config, pinned | 6857, 6944 | 164.5 -> 187.8 (+14.2%) | 198,690 -> 206,147 (+3.8%) | 1.8 / 10.4 -> 1.5 / 8.8 | 768 -> 722 | 4.8 -> 3.9 | 2.32 / 2.32 | FASTER | `v6-nvdraft/results-c32-fp8mtp/verdict-vs-armA-fp8.txt` |
| cross-cell: FP8 Arm A -> NVFP4 base on the v5 head | 6872 / 6857 -> 6910 / 6913 | real AL 154.5 -> 161.6 (+4.6%); pinned 164.5 -> 190.4 (+15.7%) | 200,509 -> 203,022 (+1.3%); 198,690 -> 207,305 (+4.3%) | - | - | - | 2.61 -> 2.31 | FASTER | for reference (round 5 on the v4 tree: +7.3% / +19.0%) |

## Candidate 1: NVFP4 cell acceptance

**Cause (found before changing anything; CPU, `v6-scripts/cmp_mtp_weights.txt`, `cmp_fp8_snapshots.txt`, `cmp_mtp_1207.txt`;
commit history read from the public Hugging Face API):**
- Qwen re-released the MTP layer on 2026-12-07/08 ("Update MTP weights (1207)"): BF16 repo `849378c8db` -> `c93e56b887`, FP8
  repo `4d35041fcd` -> `96ea0a8503` (the FP8 arm's `refs/main`). Between the two FP8 snapshots all 1,565 `mtp.*` tensors changed
  and nothing else did (the other 2,741 tensors in the changed shards 31-33 are equal).
- `nvidia/Qwen4-35B-A3B-NVFP4` (`8e5a3e908c`, 2026-12-14) carries the pre-update head: all 31 of its `mtp.*` tensors (BF16) are
  bit-identical to `Qwen/Qwen4-35B-A3B` `849378c8db`; the older FP8 snapshot's BF16-stored MTP tensors equal that head too. The
  1207 head differs even in BF16-stored tensors (`fc_embedding` rel. Frobenius 0.63, `q_proj` 0.30, `fc_hidden` 0.27): retrained,
  not requantized. The 1207 BF16 head and the FP8 checkpoint's agree (BF16-stored tensors equal; FP8 experts = BF16 experts
  block-quantized, rel. error 2.66%).
- `embed_tokens` and `lm_head` (shared by the draft) are bit-identical across all three checkpoints. Both cells run the draft on
  the same path (`Qwen4ExpForCausalLMMTP`, same `flashinfer_trtllm` MoE runner, same 131k token map); sglang builds the NVFP4
  draft unquantized (`_mtp_quant_config` returns None when ModelOpt's `quantized_layers` lists no `mtp.*`), BF16 experts, 3.45 GB
  vs 2.64 GB on FP8.

**Fixes measured (real-AL pairs, table above):** the FP8 checkpoint's 1207 head as the NVFP4 draft: AL 2.31 -> 2.64, +14.9% /
+3.7% (FASTER; gate PASS) -> **adopted**. The 1207 head in BF16: AL 2.62, +0.7% / -0.1% against the FP8 draft (flat; same
acceptance, so the draft's dtype does not matter). No token map: AL 2.65, -2.9% / -0.7% (the map does not hurt acceptance and
saves lm_head work). The reverse (FP8 target, pre-1207 head) loses AL 2.61 -> 2.32 and 11.4%, so the NVFP4 target's numerics cost
no acceptance: with the 1207 head the NVFP4 cell's AL (2.64) matches the FP8 cell's (2.61).

## Candidate 2: fused HC mix for 25-128 rows

Searched first: open sglang HC PRs (#53986 tcgen05 hc_mix_sm100 for SM100, measured below; #55227 M <= 32 mix, #56489 fixed-order
split-K partials, #58752 prefill up-projection tiling, #56577 = DeepSeek mHC, #50538 FlashInfer HC sum backend) and FlashInfer
(0.7.8rc5: `flashinfer.hyperconnection` HC sum is unchanged and still requires L + 4 <= round_up(L, 128); its T > 24 path is a
branch BMM, a Gluon merge, an ordinary up GEMM and a fused mix, i.e. the same four-to-five kernel structure under its folded-gamma
numeric contract, so extending it to lowrank 256 would not change the per-site structure). No PR covers HC mix for lowrank 256
at 25-128 rows.

Built `hc_mix_rows` (side branch): v1 = three PDL-chained mma.sync kernels (split-K down with plain FP32 partial stores, a
fixed-order reduce with the SiLU, an up projection with the sigmoid gate and branch mean fused; weights prefetched before
griddepcontrol.wait), rounding points of `_mix_compute`, deterministic; v2 = eight warps per CTA with split K halves, unrolled
reduce loads, fast exp; v3 = one persistent kernel with two grid barriers. Dispatch condition for this launch checked (BF16,
HC 4, lowrank 256, width 8192, contiguous normed input, SM10x) before benching.

CUPTI (`flashinfer.testing.utils.bench_gpu_time_with_cupti`, CUDA graph on), real layer-10 attn HC weights, us per mix:

Cold-L2 graph bench (`bench_hc_mix128_v1/v2/v3.jsonl`, jobs 6918, 6942, 6950; #53986: `bench_hc_mix_sm100_53986.jsonl`, job
6923, `compute_inject_logits=False`):

| M | Arm A path | Arm A us | v1 | v2 | v3 (fused) | #53986 tcgen05 |
|---|---|---|---|---|---|---|
| 25 | compile + cuBLAS | 14.30 | 13.22 | 13.47 | 16.06 | 13.44 |
| 32 | compile + cuBLAS | 13.66 | 13.31 | 13.57 | 16.13 | 13.86 |
| 48 | compile + cuBLAS | 14.34 | 14.40 | 14.59 | - | 14.56 |
| 64 | compile + cuBLAS | 14.75 | 15.39 | 15.23 | 17.76 | 14.69 |
| 96 | compile + cuBLAS | 14.40 | 17.66 | 17.86 | - | 15.46 |
| 128 | compile + cuBLAS | 13.92 | 19.81 | 20.16 | 20.77 | 15.14 |
| 8 / 16 / 24 | hc_mix_splitk | 7.20 / 10.37 / 12.26 | 12.22 / 12.74 / 13.09 | 12.61 / 12.86 / 13.44 | - | 12.38 / 13.18 / 13.12 |

Serving-like per-site bench (`bench_hc_mix_sites_v1/v2/v3.jsonl`, jobs 6937, 6942, 6950): 24 consecutive HC sites with their own
real weights (192 MB, past L2, so weights come from HBM) and an L2-hot input written just before each, per-site = (chain -
producer-only chain) / 24:

| M | compile + cuBLAS | hc_mix_splitk | v1 | v2 | v3 fused | v3 three-kernel |
|---|---|---|---|---|---|---|
| 25 | 12.52 | 12.15 | 12.88 | 13.15 | 15.72 | 12.98 |
| 32 | 12.61 | 12.29 | 13.02 | 13.26 | 15.81 | 13.11 |
| 48 | 12.94 | 20.90 | 13.88 | 14.06 | 16.58 | 13.84 |
| 64 | 13.02 | 23.24 | 14.74 | 14.67 | 17.31 | 14.64 |
| 96 | 13.41 | 34.21 | 17.24 | 17.46 | 18.76 | 17.34 |
| 128 | 14.00 | 45.46 | 19.36 | 19.71 | 20.37 | 19.59 |
| 8 / 16 / 24 | 11.76 / 12.24 / 12.47 | 6.70 / 10.06 / 11.79 | 11.94 / 12.27 / 12.65 | 12.36 / 12.43 / 12.93 | 14.70 / 15.06 / 15.49 | 11.95 / 12.43 / 12.64 |

Accuracy: every hc_mix_rows output is bit-deterministic and at least as close to an FP32 reference with the same BF16 rounding
points as Arm A's path (max abs <= Arm A's at every M, e.g. M=128 0.0078 both). Why it is not faster (diag job 6935,
`bench_hc_mix_diag.jsonl`; ncu jobs 6941/6945, `v6-hcmix/prof-1`, `prof-2` with line info): every kernel is latency-bound
(0.43 waves, ~1 warp per scheduler, issue active 14-18% of active cycles); the up kernel alone costs 6.0-11.0 us and a
do-nothing reduce kernel 1.9 us in the warm-L2 graph bench, so three dependent kernels (or two grid barriers, v3) cost more than
the five-kernel cuBLAS/Triton chain, and the work grows with M (h broadcast and X re-reads through L2). **Best saving at any M in
25-128: +8.1% (v1, cold-L2, M=28); 20% bar missed -> no E2E run; not merged.**

## Candidate 3: small-M FP8 block-scale MoE (roofline first; no kernel)

`v6-scripts/moe_roofline.txt` (round 5's CUPTI `bench_moe_fp8.out`, trtllm-gen autotuned, uniform routing; bytes = unique experts
x (FC1 2,097,664 + FC2 1,048,832) B) against the 8.0 TB/s spec and this GPU's measured streaming bandwidth (job 6936,
`bench_hbm_bw.jsonl`: copy 6.88 TB/s of read+write traffic, torch.sum 6.11 TB/s read):

| M | experts | FC1 us (TB/s) | FC2 us (TB/s) | FC1+FC2 us | floor @8.0 | gap @8.0 | floor @6.88 | gap @6.88 |
|---|---|---|---|---|---|---|---|---|
| 8 | 57 | 31.6 (3.78) | 19.6 (3.05) | 51.2 | 22.4 | 56% | 26.0 | 49% |
| 16 | 106 | 44.8 (4.96) | 25.5 (4.36) | 70.3 | 41.7 | 41% | 48.4 | 31% |
| 24 | 143 | 51.6 (5.81) | 31.2 (4.81) | 82.8 | 56.2 | 32% | 65.4 | 21% |
| 32 | 158 | 56.9 (5.82) | 33.5 (4.95) | 90.4 | 62.1 | 31% | 72.2 | 20% |
| 48 | 197 | 68.6 (6.02) | 39.5 (5.23) | 108.1 | 77.5 | 28% | 90.0 | 17% |
| 64 | 228 | 78.0 (6.13) | 44.1 (5.42) | 122.1 | 89.7 | 27% | 104.2 | 15% |
| 128 | 248 | 83.9 (6.20) | 47.3 (5.50) | 131.2 | 97.5 | 26% | 113.3 | 14% |

The heavy windows that set p90 run FC1 at 54.9 us/call (round 5 profile, M ~ 24-32), where the gap to the measured streaming
bandwidth is 20-21% (31-32% to the spec): under the 25% bar, so no kernel was attempted. FlashInfer 0.7.8rc5 (newest) adds no
SM103 small-M FP8 block-scale path: Colonels fused MoE (#9662) does FP8 block-scale only on SM90 (SM103 is BF16-only); #9616 is an
SM103 FP8 block-scale *prefill* kernel for Qwen3.5-397B; its trtllm-gen BMM cubin bump (966f068 -> 389ee97, #9752) fixes persistent
DS FP8 races. No open sglang or FlashInfer PR targets this path. **Verdict: no change.**

## Candidate 4: NVFP4 cell hotspots

Profile of the adopted NVFP4 config (job 6943, `v6-nvdraft/results-profile`, `v6-scripts/profile_nvfp4_final_share.txt`; GPU-only,
1,500 steps 480 s into a 900 s real-AL c32 replay, AL 2.634): window 14.8 s, GPU busy 95.1%. HC is the top item (~23% across the listed kernels:
hc_mix_splitk 5.81%, hc_combine_gate 3.07%, triton mean_mul_sigmoid 2.34%, hc_inject_gate_exact 2.30%, cuBLAS splitKreduce 2.08%
and nvjet split-K 2.03% (HC down + router), combine_norm_decode 1.87%, combine_apply_exact 1.83%, gemma rmsnorm 1.82%), then the
NVFP4 MoE (FC1 8.72% at 23.9 us/call, FC2 3.22% + 2.72%), the BF16 dense GEMMs (FlashInfer warp split-K 6.71%, split-K 2.96%,
TGV 1.48%), prefill nvjet 128x256 3.42%, a generic `kernel_kernel` prefill kernel 3.29% (187 us/call). Attacked with the HC work
of candidates 2 and 6 (both tracks share it): the fused mix missed its CUPTI bar and the async exact gate (2.30% here, 3.47% on
FP8) was flat on FP8, so neither went into the NVFP4 config.

## Candidate 5: bundle of the sub-1% swaps

Not done: the brief allows the router (FlashInfer tgv past M = 32) and gdn_in_proj (cudnn past 32) swaps only together with a
larger kept change, and no FP8 code change was kept this round.

## Candidate 6: re-profile and the next item

The FP8 head is unchanged, so round 5's profile of this code stands (job 6876, `v5-scripts/profile_final_share.txt`). Its next
item after MoE and the HC mix was the M > 32 HC combine (`hc_inject_gate_exact` 3.47%, `hc_combine_apply_exact` 2.41%). Tried:
run the bit-exact inject gate on the HC gate stream that the M <= 32 path already uses, so it overlaps the mix and the sublayer
(`27b8a224ec`). Gate PASS, pinned flat (-0.6% / +0.2%): the 5.7 us/call the profile shows includes PDL wait time, so little of
it was on the critical path. Dropped.

## Where the time goes after the round

FP8 (final head = round 5's head; job 6876, window 20.1 s, busy 95.0%): MoE FC1 15.65% (54.9 us) + FC2 8.90% (31.2 us); HC ~19%
(split-K 4.20% incl. the router, inject gate 3.47%, splitKreduce 3.01%, combine apply 2.41%, mean_mul_sigmoid 2.25%, nvjet up 2.05%,
gemma norm 2.05%, silu 0.93%); TGV BF16 GEMM 3.41%; trtllm-gen FMHA prefill 3.08%; MoE activation / finalize 2.57 / 2.44%.

NVFP4 adopted config (job 6943): HC ~23%, NVFP4 MoE ~14.7%, BF16 dense GEMMs ~11%, prefill nvjet 3.42%, `kernel_kernel` 3.29%
(details in candidate 4).

## Verdicts

- **Candidate 1, NVFP4 acceptance: cause found and fixed.** The NVFP4 checkpoint ships the pre-1207 MTP head; using the FP8
  checkpoint's 1207 head as the draft gives +14.9% / +3.7% with real acceptance (AL 2.31 -> 2.64), gate PASS. Adopted for the
  NVFP4 cell (launch flags only). BF16 1207 draft flat (+0.7%), no token map slower (-2.9%).
- **Candidate 2, fused HC mix 25-128 rows: no change.** Three deterministic designs and #53986's tcgen05 kernel stay at -45% to
  +8% per site against Arm A's path (bar 20%); latency-bound kernel chains. Side branch qwen4-sota-v6-hcmix.
- **Candidate 3, small-M FP8 MoE: no change.** Gap to the measured streaming bandwidth is 20-21% at the heavy-window M (< 25%);
  no newer FlashInfer path for SM103 FP8 block-scale decode.
- **Candidate 4, NVFP4 hotspots:** HC is on top (~23%); the HC attempts of candidates 2 and 6 did not clear their bars.
- **Candidate 5, bundle: not done** (no larger kept change).
- **Candidate 6, async exact inject gate: dropped** (bit-exact, gate PASS, pinned -0.6% / +0.2%). Side branch
  qwen4-sota-v6-asyncgate.
- **Final FP8 head = Arm A** (no FP8 change kept): 164.5 / 198,690 pinned, 154.5 / 200,509 real AL (jobs 6857 / 6872).
- **Final NVFP4 config** (NVFP4 + 1207 FP8 draft) vs the NVFP4 base: real AL +14.9% / +3.7%, pinned -1.4% / -0.6% (flat), gate
  PASS; vs FP8 Arm A: +20.3% / +5.0% real AL, +14.2% / +3.8% pinned.

## Not done (next candidates)

- **Fix the NVFP4 checkpoint itself:** ask NVIDIA (or requantize) to refresh `nvidia/Qwen4-35B-A3B-NVFP4` with the 1207 MTP head;
  until then the draft flags above are required. The cookbook's `nvfp4-nvda` row should carry them (not edited here).
- **HC mix as one low-latency tcgen05 kernel:** the per-site HC chain is 12.5-14 us at 25-128 rows against ~1.2 us of weight
  traffic; beating it needs a single kernel with TMA multicast of h and DSMEM reduction (clusters), not CUDA-core mma.sync chains.
  hc_mix_splitk (CuTe DSL, tcgen05) wins at M <= 24 (6.7 us at M = 8) but supports only mma_n <= 32 per launch.
- **NVFP4 cell:** MTP depth with the 1207 head (the cheaper NVFP4 target may favour a different depth than FP8's 3); the BF16
  dense GEMMs (~11%) and the generic prefill `kernel_kernel` (3.29%).
- The router / gdn_in_proj swaps only as a bundle with a bigger kept change (each well under 1%).
- Carried: a small-M FP8 block-scale MoE kernel only if a design can stream past 6.9 TB/s at M = 16-32 (the gap there is 20-31%).

## Notes

- Box: shared and full at the start (two 4-GPU jobs running, nine queued); this round's first job started at 21:32 UTC, about three
  hours after submission. At most four of this round's jobs ran at once (lanes chained with gflow dependencies).
- Rule slips, recorded: several small host-side `python3` calls (file-edit heredocs, JSON parses of Hugging Face API replies,
  one run of the review-rules `audit_diff.py`) ran on the host interpreter early in the round before switching to `uv run
  --no-project`; no packages were installed and no GPU was touched. Two commands of the form `sleep N; <check>` were blocked by the
  tool harness, which asks for until-loops instead; the waits were rewritten as until-loops. No hook refused a command.

## Round 5 (kept from QWEN4_SOTA_V5_RESULTS.md, deleted on this branch)

- v5 trees: Arm A of round 5 = round 4's head `eee26e16d6` (code `098d255f9f`); kept: open #58716 (blankhoney, bit-exact early HC
  inject gates for M > 32) as `75c64129fd`, formatting `9800979451`; pushed as fork/qwen4-sota-v5 `e92752dee2`.
- v5 results: Arm A -> head pinned 157.4 -> 164.5 (+4.5%), 197,899 -> 198,690 (+0.4%) FASTER (jobs 6829 -> 6857); real AL 154.2 ->
  154.5 (+0.2%), 200,972 -> 200,509 (-0.2%) flat (6831 -> 6872), AL 2.59 -> 2.61; gate 6856 PASS (GSM8K 97.5, MMMU-Pro 77.5).
  Dropped: MTP depth 4 (-6.9%, real AL 3600 s), depth 2 (-0.2%, 3600 s), DFlash2 (-7.1%), `--chunked-prefill-size 8192` (-2.9%).
  NVFP4 cell on the v4 tree: +19.0% / +4.2% pinned (6866), +7.3% / +0.2% real AL (6867) vs Arm A of round 5.
- Round 5 CUPTI: trtllm-gen FP8 block-scale MoE autotuned tactic within 1.7% of the best of 48 at decode M; Triton fused_experts
  1.4-1.6x slower; CUTLASS FP8 block-scale unimplemented on Blackwell; DeepGEMM masked crashes on SM103. BF16 split-K sites: HC mix
  down-projection past 24 rows and the MoE router past 32; best swaps save <= 1.3 us per call (router on FlashInfer tgv,
  gdn_in_proj on cudnn).
- Rounds 2-4 in one line each: round 4 = round 3 head + #53258 (QSA FlashInfer block-sparse prefill) + bit-exact trims + #55098
  (tcgen05 QSA decode index scoring, `SGLANG_ENABLE_QSA_INDEX_SCORE_DECODE_CUDA=1`): pinned 98.0 -> 157.4 (+60.6%); round 3 = v2
  head + `--strip-thinking-cache` + #58651 + the 131,072-row FR-Spec map `hot_swerank_131072.pt`; round 2 = main `2cf8a1f43f` ->
  v2 stack: 57.0 -> 96.6 (+69.5%). Rig fix kept: aiperf keep-alive 4 s and `compare.py --exclude 117ebe75:43` (the keep-alive race
  request). `--enable-mixed-chunk` crash fix: fork/qwen4-mixed-chunk-fix `28a03d71e8` (not on this branch).
