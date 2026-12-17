# Qwen4-35B-A3B on B300, round 10 (temporary, delete before merge)

**No change kept in round 10 (reused round 9 final configuration stands on both tracks).** Starting from the round 9 re-profile (`7087`, `v9-bench/7087-audit.txt`) and section 5 of the round 9 report, round 10 audited the remaining critical-path targets (MoE routing, GDN ReplaySSM verification, and the rest of the 11.29 s disjoint trace), inspected upstream (`80dfd04e14..25f3a2c048`), and measured CUPTI bounds on SM103 (`jobs 7096, 7098, 7100, 7102`). Neither MoE routing (`<1.8%` step ceiling) nor GDN ReplaySSM verify + gated RMSNorm (`~1.9%` step ceiling) nor any other target without a target-numerics change reaches the >=3% E2E potential bar, so no redundant A/B was submitted.

Final configuration (reused from round 9, unchanged): `67b2002efc` code + `SGLANG_ENABLE_QSA_INDEX_SCORE_DECODE_CUDA=1 SGLANG_ENABLE_QSA_PREFILL_TOPK_CUDA=1 SGLANG_ENABLE_DRAFT_LM_HEAD_NVFP4=1`.

| Track | Pinned p90 | Pinned tokens/GPU-s | Real p90 | Real tokens/GPU-s | Real AL | GSM8K / MMMU-Pro (unpinned gate) |
|---|---:|---:|---:|---:|---:|---:|
| NVIDIA NVFP4 + draft NVFP4 head (final, reused) | 206.8 (`7072`) | 211,771 | 201.6 (`7073`) | 216,215 | 2.624 | 98.5 / 78.0 (`7071`) |
| NVIDIA NVFP4 (round 8 final base) | 196.9 (`7061`) | 206,706 | 197.6 (`7063`) | 214,598 | 2.654 | 98.0 / 77.5 (`7060`) |
| FP8 + draft NVFP4 head (final, reused) | 171.2 (`7085`) | 203,099 | 161.3 (`7086`, INVALID) | 202,606 | 2.602 | 97.0 / 79.0 (`7084`) |
| FP8 (round 8 final base) | 164.4 (`7064`) | 201,655 | 163.4 (`7068`) | 203,065 | 2.610 | 98.0 / 77.0 (`7062`) |

Reused round 9 A/B verdicts under current `compare.py`: `7061 -> 7072` **FASTER** (+5.0% p90, +2.5% tok/GPU-s, 1,351 matched); `7063 -> 7073` **FASTER** (+2.0% p90 inside +-3% noise, +0.8% tok/GPU-s, 1 shared workload error, 1,380 matched); `7064 -> 7085` **FASTER** (+4.2% p90, +0.7% tok/GPU-s, 1 shared workload error, 1,310 matched); `7068 -> 7086` **INVALID** (-1.3% p90 flat, metrics disagree with matched E2E p50 -1.4%, base `7068` has 1 unshared error, 1,308 matched).

## Reproduction

One B300 (SM103), TP1, AgentX 1.0.14 (`semianalysis_cc_traces_weka_062126`, c32, 1,200 s), image `lmsysorg/sglang:nightly-dev-cu13-20261215-2e64d25d`, fresh container `relay-q4v10-ab` (client venv rebuilt with uv from `v8-scripts/agentx-venv-freeze-v7.txt`), rig `~/work/ab-qwen4-sota/v10-head` staged by `v10-mktree.sh` (atomic temp dir + rename for `ab.sh`, `compare.py`, `plot.py`, `rig_guard.sh`, `rig_state.py`, `log_proxy.py`, `coverage.py` from `~/relay-memory/skills/sglang-change`). Round 10 starts from `e07d65bc78` (code identical to `67b2002efc`).

Commands (from `~/work/ab-qwen4-sota`):
```
./v10-mktree.sh v10-head pr e07d65bc78
./v10-bench.sh explore3 00:25:00 v10-head/pr bench_explore.py      # 7096
./v10-bench.sh gdn-tune2 00:20:00 v10-head/pr bench_gdn_tune.py    # 7098
./v10-bench.sh gdn-mma2 00:20:00 v10-head/pr bench_gdn_mma.py      # 7100
./v10-bench.sh bounds2 00:20:00 v10-head/pr bench_bounds.py        # 7102
```

Final NVFP4 launch (the FP8 track is the same without `--speculative-draft-model-*` and with `--model-path Qwen/Qwen4-35B-A3B-FP8 --served-model-name Qwen/Qwen4-35B-A3B-FP8`):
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

## 1. Trace 7087 critical-path audit and upstream check

Disjoint trace `v9-bench/7087-trace.npz` (`v9-bench/7087-audit.txt`, 11,287.4 ms window, 94.76% GPU busy, 5.24% idle; decode 83.40% across 1,472 verify steps at 6,395 us/step incl. idle; prefill 16.56% across 23 runs). To reach >=3% of a decode step (>=192 us/step sole) or >=3% of the window (>=230 us/step sole across 1,472 steps):

- **MoE routing (`270.4 us/step` total across 40 layers):** `routingIndicesClusterKernel` runs on 989 verify steps (26.88/step, 6.32 us mean, 6.05 us median, 6.69 us p90) and `routingIndicesDynBlockKernel` runs on 483 verify steps (13.12/step, 7.66 us mean, 6.18 us median, 11.58 us p90); draft graphs add 7.0 us per graph (2 graphs/step). FlashInfer's SM10x `SmallBatchKernel` (`trtllm_fused_moe_routing_custom.cuh:canUseSmallBatchKernel`) does not fire for Qwen4 because it gates `fromScores` to `SigmoidBias + ScaledSumNormalize` (DeepSeekV3/MiniMax2), whereas Qwen4 uses `Renormalize`. On the stream timeline, the shared expert (`gate_up` + `act_and_mul` + `down_proj`, ~7.5 us on `st=6710`) runs concurrently with `routingIndices*` (`5.9-7.7 us` on `st=6709/13`), so shortening routing below ~7.5 us shifts `FC1` to contend with shared expert GEMMs for SMs/Tensor Cores.
- **GDN ReplaySSM verification (`303.8 us/step` sole for `verify + norm`, `391.7 us/step` sole with `conv`):** `gdn_replayssm_spec_circular_kernel` runs 30/step at 7.71 us mean (`231.3 us/step` sum, `216.9 us/step` sole = 2.83% of window), immediately followed on the same stream by `_layer_norm_fwd_1pass_kernel` (`rms_norm_gated`, 30/step at 2.63 us mean, `74.1 us/step` sole = 0.97% of window), preceded by `gdn_verify_conv` (30/step at 4.71 us mean, `86.4 us/step` sole = 1.13% of window). `SGLANG_ENABLE_GDN_REPLAYSSM_VERIFY_CUDA` (`#55046`, `gdn_replayssm_verify.cuh`) is `False` by default and gated to `B > 8`, so Triton ran on every step in `7087`. `gdn_replayssm_compact_commit_tiled_kernel` adds `97.4 us/step` sole (1.27% of window).
- **Upstream (`80dfd04e14..origin/main` `25f3a2c048`, 4 commits):** `#58138` (Qwen3.8-Flash-Next cookbook), `#59136` (Pi0.5 doc), `#59131` (SM103 mHC Sinkhorn `register_op`), `#58493` (CI FlashInfer script). Nothing applies to Qwen4 on SM103. Upstream `#58344`/`#58047` (SM120 Marlin draft head) remains unmerged in this tree.
- **Prior negatives not repeated (v2-v9):** HC mix/early combine (`v6-hcmix` +8.1%, `v7-hcearly` +16.3%, <20% site bar), BF16 dense GEMM and MoE tactics (`v5-v7`, `7028`), MTP depths 1/2/4 and adaptive (`v3`, `v5`, `v7`), DFlash2 (`v5`), chunked prefill 8k (`v5`), level-3 checkpoints (`v2`), QSA tie variants (`v8`), compact-commit overlap and top-p on top-k survivors (`v8`, ~1.1% each), PLE in HBM (`v8`, ~0.57%), and target `lm_head` quantization (changes target numerics).

## 2. CUPTI measured bounds (separate from serving numbers)

All CUPTI timings below use `flashinfer.testing.utils.bench_gpu_time_with_cupti` (`use_cuda_graph=True, cold_l2_cache=True`) via `v10-bench.sh` on B300 (SM103).

### MoE routing (`E=256, K=8, tile_n=8`, BF16 logits, `v10-bench/explore3.jsonl`, `bounds2.jsonl`)

| M | FlashInfer `Renormalize` (us) | FlashInfer `DeepSeekV3` `SmallBatch` (us) | Custom 1-CTA `Renormalize` (us) | Custom delta vs FI `Renorm` |
|---:|---:|---:|---:|---:|
| 1 | 3.94 | 4.06 | - | - |
| 4 | 4.10 | 4.22 | 3.90 | -0.19 us |
| 8 | 4.77 | 4.35 | 4.26 | -0.51 us |
| 12 | 5.34 | 4.71 | 6.31 | +0.96 us |
| 16 | 5.98 | 5.15 | 6.69 | +0.70 us |
| 20 | 5.70 | 5.15 | 8.58 | +2.88 us |
| 24 | 5.82 | 5.41 | 9.09 | +3.26 us |
| 32 | 5.95 | 5.89 | 11.30 | +5.34 us |
| 48 | 5.95 | 6.98 | - | - |

Custom single-CTA `Renormalize` (`fast_renorm_route_256_k8_t8_kernel`, `w_diff=0.0`, `pad_match=True`, `cta_match=True`) hits the cold-L2 floor at `3.90-4.26 us` for `M <= 8` (`-0.19..-0.51 us`), and FlashInfer's `SmallBatchKernel` saves at most `0.90 us` at `M=16` (`36 us/step` = 0.56% of step). Even holding a `~3.9 us` floor across all 40 layers at `M=8..16` saves `<110 us/step` (`<1.8%` of verify step, `<1.5%` of window) before shared-expert contention.

### GDN ReplaySSM verify + `rms_norm_gated` (`H=16, HV=32, D=128, L=16, S=4`, `v10-bench/explore3.jsonl`, `gdn-tune2.jsonl`, `gdn-mma2.jsonl`, `bounds2.jsonl`)

| B | Triton verify (us) | `rms_norm_gated` (us) | Triton + norm paired (us) | CUDA `#55046` `k1` 2-head/CTA (us) | CUDA `#55046` `H=32` 1-head/CTA (us) | Custom warp-MMA + fused norm (us) | `gdn_verify_conv` (us) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 9.18 | - | 11.20 | 8.00 | - | 11.68 | - |
| 2 | 9.28 | 2.66 | 11.71-12.16 | 7.97 | 6.69 | 11.97 | - |
| 4 | 9.15 | 2.72 | 12.00-12.19 | 8.13 | 7.30 | 11.90 | 3.04 |
| 6 | 9.63 | - | 12.74 | 8.26 | - | 12.35 | - |
| 8 | 9.86 | 2.88 | 12.54-13.22 | 8.34 | 7.81 | 12.29 | 3.23 |
| 12 | 10.88 | - | 14.18 | 9.02 | - | 13.54 | - |
| 16 | 11.62 | 2.85 | 14.34-14.62 | 9.63 | 10.37 | 14.24 | 3.62 |

- Triton tuning (`bv=128, nw=4, nk=1`, without norm) improves `B=4` slightly (`9.15 -> 8.67 us`) but regresses at `B=16` (`11.62 -> 17.06 us`).
- Existing SM103 tcgen05 `gdn_replayssm_verify_cuda` (`#55046`): its `auto` (`k0`) picks `k2` (`sets_body<3>`, `9.31 us` at `B=4`), slower than `k1` (`unit_body`, `8.13 us`). Running 1 CTA per `(B, HV)` (`H=32, HV=32` proxy, `cuda_hv1`) drops `B=4` to `7.30 us` (`6.69` at `B=2`, `7.81` at `B=8`). Fusing `rms_norm_gated` into `cuda_hv1` (`~7.5 us` cold L2, `~6.3 us` in serving vs `10.34 us` in `7087`) yields `~4.0 us/layer x 30 = ~120 us/step` (`1.9%` of the 6,395 us verify step, `1.6%` of window) — below the 3% bar.
- Custom `mma.sync.m16n8k16` + `cp.async` + fused `RMSNormGated` measured `11.90 us` at `B=4` (`1.01x` vs `12.00 us` paired), with `cp.async` + scalar `d_cache` packing slower than TMA + tcgen05.

## Next candidates (if the bar is lowered below 3%)

1. **1-head-per-CTA tcgen05 `gdn_replayssm_verify_cuda` + fused `RMSNormGated` + skipped `k_lo`/`d_lo` reads:** `~120-135 us/step` sole (`~1.9-2.1%` of verify step, `~1.6-1.8%` of window).
2. **`_qsa_fused_kv_prepare` (`98-132 us/step` sole) and `gdn_replayssm_compact_commit_tiled_kernel` (`97.4 us/step` sole):** `~1.2-2.0%` each.
3. **BF16 head for MTP draft-extend only:** recovers part of the `-1.1%` NVFP4 AL delta at `+~53 us/step` cost.

## Limitations

- Reused round 9 serving numbers (`7072, 7073, 7085, 7086`) had one run per arm (`+-3%` noise band); `7086` is `INVALID` under `compare.py` because `7068` has one unshared error.
- **Static-weight limitation on adopted draft head:** `SGLANG_ENABLE_DRAFT_LM_HEAD_NVFP4=1` (`67b2002efc`) quantizes a private static NVFP4 copy of the draft `lm_head` once at load time and has no online weight-update hook; any RL / online weight update leaves the draft head stale (the flag is off by default; upstream `#58344` adds the update hook for SM120 only).
- Round 10 CUPTI microbenchmarks (`7096, 7098, 7100, 7102`) isolate single ops with cold L2 under CUDA graph and must not be conflated with serving E2E speedups.
