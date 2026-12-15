# Lamport L1/L2 results (temporary: delete before merge)

Branch `ml4-lamport-l1l2` on `ml4-pr5-lamport` (`ed0d03a14f`): L1 two-shot all-reduce + RMSNorm for 49-512 rows, L2 NVFP4 out-quant from the one-shot kernel, workspace setup that every rank agrees on.

## Correctness
- `test_ml4_lamport.py`, TP4 and TP8 on B300 (`fa71c88190`): 9/9 pass at TP4, including the one-rank setup-failure cases (allocate, rendezvous, multicast, compile); 6/6 at TP8 on `310256c0e0`.
- NVFP4 out-quant codes and scales are bit-identical to `fp4_quantize` on the same norm output (rows 1-48).

## Per call, TP4, hidden 6144, median us (`ovn/bench_ml4_ar.py`, `fa71c88190`)

| rows | FlashInfer fused | Lamport one-shot | Lamport two-shot |
|---:|---:|---:|---:|
| 1 | 4.35 | 5.31 | 5.96 |
| 48 | 6.72 | 8.00 | 7.14 |
| 64 | 7.22 | - | 7.40 |
| 128 | 8.19 | - | 9.56 |
| 256 | 11.92 | - | 16.82 |
| 512 | 21.82 | - | 27.14 |

L2 NVFP4 out-quant: 5.50-8.14 us vs Lamport + `fp4_quantize` 6.33-9.39 and FlashInfer + `fp4_quantize` 5.46-8.21 (rows 1-48).

## AgentX, NVFP4 TP4 + DSpark, accept length 2.63, c8, 15 min per arm, one run each

| run | E2E-norm p90 tok/s/user | tokens/GPU-s | verdict |
|---|---|---|---|
| L2 only vs layer 5 | 118.4 -> 118.9 (+0.3%) | 9,369 -> 9,350 (-0.2%) | FLAT |
| L1 + L2 vs layer 5 | 117.4 -> 123.0 (+4.8%) | 9,561 -> 9,259 (-3.2%) | TRADE |

c16 and c64 are KV-bound at TP4 on this replay (3.3 of 16 running), so they cannot measure L1. Both swings are inside the ~5% shared-box spread.
