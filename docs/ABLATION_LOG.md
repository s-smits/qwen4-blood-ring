# Qwen4 Blood Ring Ablation Log

Every measured 4-host (`PP=4`, `4/12/12/12`, `16/16/8/8 GB` Apple M1 7-core, `conc=8`, `max_tokens=512`, `QWEN4_WAVE_TRACE=0`, cool start `<= 70°C` CPU/SoC) run is tied to a clean git commit and a short description of what was ablated.

Primary throughput metric: concurrent 8-stream aggregate speed (`conc_agg_tps`) over the full-overlap window `[max(t_first), min(t_last_tok)]` (excluding single-stream tail drain).

| UTC Date | Commit | Suite | Arm / What Was Ablated | Conc TPS | Wall TPS | R0 / R1 / R2 / R3 (ms) | Net / Draft (ms) | Acc% / TPR | ZH Prompt (Acc% / TPR) | SHA | Thermal & Swap Audit |
|---|---|---|---|---:|---:|---|---|---|---|---|---|
| 2026-12-29 18:36Z | `0c87324` | prose | **BASE_0C87**: clean baseline (`lag_bias=1.5`) | **150.32** | 127.58 | 15.6 / 28.6 / 28.6 / 27.1 | 11.5 / 10.22 | 41.4% / 2.25 | 47.3% / 2.35 | `6da4a4868e50aca3` | CPU 58->78C (SoC 75C, th=0); R2:-8.2M/so+3572 |
| 2026-12-29 18:34Z | `e58c7d2` | prose | **V12_E58_LAG15**: v12 + P1 fixes + `h16_m4` + 2-band CJK (`lag_bias=1.5`) | **151.24** | 129.33 | 15.6 / 28.5 / 28.6 / 26.9 | 11.6 / 12.20 | 42.8% / 2.32 | 39.4% / 2.26 | `fbebd040e5d742aa` | CPU 50->63C (SoC 64C, th=0); R2:+7.6M/so+5092 |
| 2026-12-29 18:35Z | `e58c7d2` | prose | **V12_E58_LAG00**: v12 + P1 fixes + `h16_m4` + 2-band CJK (`lag_bias=0.0`) | **153.83** | 134.34 | 15.6 / 28.7 / 28.9 / 27.1 | 12.5 / 12.19 | 44.4% / 2.37 | 48.3% / 2.50 | `b43ed99ea70ddc1b` | CPU 62->80C (SoC 77C, th=0); R2:+4.6M/so+7464 |
| 2026-12-29 18:38Z | `e58c7d2` | code | **V12_E58_LAG00**: v12 + P1 fixes + h16_m4 + 2-band CJK + lag_bias=0.0 | **162.42** | 137.32 | 15.6 / 28.5 / 29.1 / 27.1 | 14.7 / 12.31 | 50.6% / 2.54 | 45.5% / 2.42 | `bbed29b568b1cca7` | CPU 56->84C (SoC 78C, th=0); R2:+161.7M/so+26224 |
| 2026-12-29 18:39Z | `e58c7d2` | code | **V12_E58_LAG15**: v12 + P1 fixes + h16_m4 + 2-band CJK + lag_bias=1.5 | **157.08** | 129.49 | 15.7 / 28.7 / 29.2 / 27.4 | 16.0 / 12.20 | 48.4% / 2.49 | 38.1% / 2.31 | `a4a32aefe8328de6` | CPU 62->71C (SoC 74C, th=0); R2:+145.8M/so+24180 |
| 2026-12-29 18:40Z | `0c87324` | code | **BASE_0C87**: clean baseline 0c87324 (lag_bias=1.5) | **161.80** | 113.64 | 15.9 / 28.8 / 29.1 / 27.5 | 13.8 / 10.21 | 48.7% / 2.51 | 24.1% / 2.00 | `29137579a04294e9` | CPU 63->65C (SoC 65C, th=0); R2:+142.4M/so+22436 |
