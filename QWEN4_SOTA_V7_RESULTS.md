# Qwen4-35B-A3B on B300, round 7 (temporary, delete before merge)

**Keep both round 6 configurations.** The fastest qualified 1,200-second result with real acceptance remains NVIDIA NVFP4 with the December 7 FP8 draft, at 185.8 normalized p90 tokens/s/user. The fused QSA candidate gained 4.4% with pinned acceptance but missed four text KL limits. It stays on a side branch pending Vincent’s approval. There is no new real-acceptance gain to claim.

## Reproduction and final configurations

One B300 (SM103), TP1, AgentX 1.0.14, semianalysis_cc_traces_weka_062126, c32, one warmup, one replay per arm, image `lmsysorg/sglang:nightly-dev-cu13-20261215-2e64d25d`. The round starts at `f7576b12bc` and ends with the same code as `9800979451`. Reuse the unchanged baselines below. The separate 3,600-second depth sweep covers more of the trace and cannot be compared directly with these 1,200-second runs.

| Track | Pinned p90 | Pinned tokens/GPU-s | Real p90 | Real tokens/GPU-s | GSM8K / MMMU-Pro |
|---|---:|---:|---:|---:|---:|
| FP8 | 164.5 | 198,690 | 154.5 | 200,509 | 98.0 / 77.5 |
| NVIDIA NVFP4 | 187.8 | 206,147 | 185.8 | 210,626 | 97.5 / 77.0 |

The evaluations above use the FP8 reference from round 6 and the fresh NVFP4 reference from round 7. Both unchanged configurations previously passed their adoption gates. The inherited #53258 image KL exception from round 4 remains separate.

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
unpinned.

For RadixArk, replace the target and served name with `RadixArk/Qwen4-35B-A3B-NVFP4`, add `--revision b5e5f103d0413640b83981af5b9cb932fd0e6d53` and omit both separate draft options. Depth 2 uses 2 steps and 3 draft tokens, depth 4 uses 4 and 5. Fused QSA adds `SGLANG_ENABLE_QSA_PREFILL_TOPK_CUDA=1` on `44100c4966` (#55099 at `2f3ea00b63` ported onto the baseline).

## Paired AgentX results

Each pair lists baseline → candidate. Normalized p90 is in tokens/s/user. Raw end-to-end latencies use matched requests. TTFT and ITL are p90 in ms. Both arms exclude the established keep-alive race at `117ebe75:43`. This was the sole measured request error in the QSA candidate. Differences inside 3% count as flat.

| Pair | Normalized p90 | Tokens/GPU-s | Acceptance | Raw p50 / p90 (s) | TTFT | ITL | Matched |
|---|---|---|---|---|---|---|---|
| NVIDIA → RadixArk, real | 185.8 → 190.8 | 210,626 → 211,972 | 2.64 → 2.60 | 1.5 / 7.8 → 1.5 / 8.1 | 310 → 302 | 4.2 → 4.2 | 1,352 |
| NVIDIA → RadixArk, pinned | 187.8 → 188.8 | 206,147 → 205,990 | 2.32 → 2.32 | 1.5 / 8.8 → 1.5 / 8.8 | 722 → 682 | 3.9 → 3.9 | 1,335 |
| NVIDIA → fused QSA, pinned | 187.8 → 196.1 | 206,147 → 206,098 | 2.32 → 2.32 | 1.5 / 8.8 → 1.5 / 8.6 | 722 → 730 | 3.9 → 3.8 | 1,337 |
| Depth 4 → 2, real, 3,600 s | 185.1 → 202.1 | 237,274 → 237,028 | 2.91 → 2.28 | 1.8 / 8.1 → 1.8 / 8.2 | 301 → 298 | 4.2 → 3.7 | 3,145 |

Depth 2 beat depth 4 by 9.2% on normalized p90 with flat throughput. Both comparisons against depth 3 were **invalid**. Depth 3 returned no content for `00200129:121`, which both alternatives served. Its descriptive numbers were 203.1 and 241,084, AL 2.66, TTFT 311 and ITL 3.7, matched p50/p90 1.6/7.5 s. Keep depth 3 without claiming it won.

RadixArk was within noise (+2.7% real, +0.5% pinned). All 31 MTP tensors matched Qwen’s updated BF16 head. All 1,023 non-expert, non-visual tensors checked matched NVIDIA. Sampled routed expert weights and block scales differed. This checkpoint passed both evaluation bars despite its KL differences. Its real matched p90 latency rose by 0.3 s.

## Round 7 accuracy checks against NVIDIA NVFP4 at MTP depth 3

All checks used real acceptance. Depth 2 matched depth 3 on both 200-question evaluations (97.5% GSM8K and 77.0% MMMU-Pro).

| Input | Phase | Metric | Limit | MTP depth 2 | RadixArk | Fused QSA | MTP depth 4 |
|---|---|---|---:|---:|---:|---:|---:|
| Text | prefill | fwd_median | 0.00500 | 0.00000 | 0.01014 **miss** | 0.00000 | 0.00000 |
| Text | prefill | fwd_mean | 0.01409 | 0.01099 | 0.05336 **miss** | 0.01527 **miss** | 0.01009 |
| Text | prefill | jsd_mean | 0.00416 | 0.00261 | 0.01160 **miss** | 0.00344 | 0.00238 |
| Text | prefill | top1 | 3.81% | 2.78% | 8.29% **miss** | 3.33% | 2.51% |
| Text | decode | fwd_median | 0.00500 | 0.00000 | 0.00680 **miss** | 0.00000 | 0.00000 |
| Text | decode | fwd_mean | 0.02267 | 0.01520 | 0.06162 **miss** | 0.02938 **miss** | 0.01534 |
| Text | decode | fwd_p99 | 0.41912 | 0.26138 | 0.94660 **miss** | 0.69130 **miss** | 0.30210 |
| Text | decode | jsd_mean | 0.00580 | 0.00345 | 0.01335 **miss** | 0.00588 **miss** | 0.00348 |
| Text | decode | top1 | 3.36% | 1.76% | 8.30% **miss** | 2.64% | 1.46% |
| Image | prefill | fwd_median | 0.00500 | 0.00000 | 0.00092 | 0.00000 | 0.00000 |
| Image | prefill | fwd_mean | 0.01160 | 0.00939 | 0.09828 **miss** | 0.00764 | 0.00531 |
| Image | prefill | jsd_mean | 0.00348 | 0.00215 | 0.01962 **miss** | 0.00168 | 0.00120 |
| Image | prefill | top1 | 2.33% | 1.23% | 7.89% **miss** | 1.27% | 0.88% |
| Image | decode | fwd_median | 0.00500 | 0.00000 | 0.00019 | 0.00000 | 0.00000 |
| Image | decode | fwd_mean | 0.00500 | 0.00000 | 0.07627 **miss** | 0.00000 | 0.00000 |
| Image | decode | fwd_p99 | 0.02000 | 0.00000 | 1.29515 **miss** | 0.00000 | 0.00000 |
| Image | decode | jsd_mean | 0.00200 | 0.00000 | 0.01599 **miss** | 0.00000 | 0.00000 |
| Image | decode | top1 | 1.50% | 0.00% | 6.25% **miss** | 0.00% | 0.00% |

Depth 4 scored 98.5% on GSM8K and 77.0% on MMMU-Pro.

RadixArk and fused QSA each scored 99.0% GSM8K and 76.5% MMMU-Pro. The gates use 16 text and 8 image prompts, a same-server repeat for noise, 256 generated tokens and 64 teacher-forced decode steps.

## HyperConnection on B300

CUPTI CUDA graph time in µs per site, 24 sites with distinct weights and the stand-in cost subtracted. The first probe used FP32 norm weights by mistake. All reported measurements used BF16. The threshold is a 20% reduction in full-site time.

| Rows | Base | Decode to 128 | Early gate | Early gate + PDL |
| --- | --- | --- | --- | --- |
| 8 | 8.56 | 8.56 | 9.67 | 9.64 |
| 16 | 12.04 | 12.05 | 12.88 | 12.85 |
| 24 | 13.91 | 13.94 | 14.77 | 14.73 |
| 28 | 14.91 | 14.9 | 15.37 | 17.43 |
| 32 | 16.0 | 15.98 | 16.29 | 17.69 |
| 40 | 19.95 | 16.66 | 16.7 | 18.46 |
| 48 | 20.08 | 17.03 | 17.11 | 19.56 |
| 56 | 20.25 | 17.41 | 17.45 | 20.44 |
| 64 | 20.29 | 17.77 | 17.87 | 21.26 |
| 96 | 20.93 | 19.44 | 19.59 | 24.5 |
| 128 | 21.74 | 21.23 | 21.59 | 28.11 |

- `048a524238` extends fused decode combine and normalization through 128 rows. Best saving 16.5% at 40 rows, all 11 residual hashes matched.
- `d5fd6ff8af` schedules the gate as soon as the normalized input is ready. 107 tests passed, all hashes matched. Best saving 16.3% at 40 rows.
- `4a17c3bc5d` adds the PDL-chained mix from `dd6a17e3f3`. 118 tests passed. The down, reduce and up kernels ran. Residual hashes differed at all eight measured sizes above 24. Best saving 7.5% at 40 rows. No HC variant qualified for serving tests.

The split-K tactic sweep below covers mix alone. Even its fastest exact pair saved less than 20%.

| Rows | Serving µs | Best exact µs | Saving % |
| --- | --- | --- | --- |
| 1 | 6.49 | 6.37 | 1.8 |
| 2 | 6.64 | 6.54 | 1.5 |
| 4 | 6.67 | 6.42 | 3.7 |
| 8 | 7.07 | 6.57 | 7.1 |
| 12 | 9.95 | 8.93 | 10.3 |
| 16 | 10.22 | 9.04 | 11.5 |
| 20 | 11.79 | 10.15 | 13.9 |
| 24 | 12.03 | 10.17 | 15.5 |
| 28 | 12.6 | 12.31 | 2.3 |
| 32 | 12.7 | 12.31 | 3.1 |

## QSA prefill

In the NVIDIA trace, 2,519 of 2,596 `kernel_kernel` calls in the four most frequent neighbor pairs were immediately followed by FlashInfer GVR2 top-k, consistent with TileLang QSA prefill scoring. #55099 replaces both operations. Two unit tests passed. The fused module compiled in the serving run. CUPTI measured dispatch in nine of ten shapes, with the final short extension falling back. Differences in the selected sets warrant investigation before adoption.

| Case | Baseline µs | Candidate µs | Identical rows % |
| --- | --- | --- | --- |
| 1x16k_fresh | 372.7 | 348.5 | 99.18 |
| 1x8k_fresh | 109.9 | 137.0 | 98.39 |
| 1x32k_ctx+8k | 637.7 | 308.6 | 99.95 |
| 1x64k_ctx+8k | 1258.3 | 454.6 | 99.91 |
| 1x100k_ctx+4k | 992.1 | 379.1 | 99.95 |
| 1x200k_ctx+8k | 3957.5 | 1035.3 | 99.93 |
| 2x48k_ctx+4k | 1021.1 | 371.0 | 99.89 |
| 5x48k_ctx+3277 | 2110.0 | 788.2 | 99.96 |
| 4x20k_ctx+2k | 419.3 | 245.9 | 99.94 |
| 1x20k_ctx+1k | 63.6 | 63.6 | 100.0 |

## BF16 projection sweep

Cold-L2 CUDA graph CUPTI measurements on the NVFP4 track. The table shows the largest isolated savings per projection for M ≥ 16. Large gains at individual sizes do not establish an end-to-end improvement. The checkpoint uses BF16 for these dense weights. The serving path generally uses autotuned CuTe DSL through 32 rows and TGV or cuBLAS above that.

| Projection | M | Serving µs | Fastest | µs | Saving % |
| --- | --- | --- | --- | --- | --- |
| attn_qkv_proj | 20 | 10.72 | cublas | 8.54 | 20.3 |
| gdn_in_proj_qkvz_ba | 20 | 16.16 | mm_auto | 9.98 | 38.2 |
| indexer_qk_proj | 48 | 6.08 | sglang_tgv | 4.7 | 22.7 |
| out_proj_o_proj | 16 | 5.47 | mm_cute-dsl | 5.47 | 0.0 |
| router_gate | 64 | 5.95 | mm_auto | 3.36 | 43.5 |
| shared_down | 32 | 3.2 | cublas | 3.14 | 1.9 |
| shared_gate_up | 48 | 4.74 | cublas | 4.67 | 1.5 |

## Profile and follow-up

The final serving paths did not change, so the existing profiles apply. NVIDIA’s top five were HC (~23%), NVFP4 MoE (~14.7%), BF16 dense projections (~11%), prefill NVJET (3.42%) and QSA scoring (3.29%). FP8’s were MoE FC1+FC2 (24.55%), HC (~19%), TGV (3.41%), prefill FMHA (3.08%) and MoE activation (2.57%). The separate RadixArk trace had 4.5% idle time, 13.4% in the two NVFP4 BMM kernels and 2.2% in QSA scoring.

### GDN projection follow-up on B300

Three fresh processes each measured seven BF16 shapes at M=20, 24 and 48 with cold L2 and CUDA graphs. For GDN (N=12352, K=2048), starting at M=20 gave 16.10 µs for FlashInfer cute-dsl in all three runs versus 10.69–10.72 µs for the fastest alternative. At M=24 the same backend already matched the best time of 10.75 µs.

A separate synthetic check called SGLang’s BF16 dispatcher with automatic backend selection and capture mode enabled, tuning M=16 before M=20. At M=20 the dispatcher took 10.848 µs, cuBLAS took 10.880 µs and TGV took 10.720 µs. All three produced identical BF16 values on that input. The two setups differed in both call path and tuning order. The 33% saving did not reproduce through the dispatcher. Keep the existing dispatch unless a serving trace confirms the slow path. These timings measure individual calls only.
