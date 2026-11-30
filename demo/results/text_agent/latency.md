# Latency

30 CAPTDURE captions + 30 ESC-50 labels, one query at a time, after a warm-up call. CPU: 20-thread laptop CPU; GPU: RTX 3070 Ti Laptop (8 GB), fp16.

| planner | p50 ms | p95 ms | model load s | refined end to end p50 ms (plan + retrieval) |
|---|---|---|---|---|
| rules | 0.0 | 0.0 | - | 30 |
| qwen0.5b-cuda | 2056.2 | 3096.5 | 9.5 | 2086 |
| qwen1.5b-cuda | 2374.2 | 3691.9 | 3.5 | 2404 |
| qwen3b-cuda | 4587.3 | 5714.3 | 6.4 | 4617 |
| qwen0.5b-cpu | 6273.5 | 9103.6 | 2.4 | 6303 |
| qwen1.5b-cpu | 13923.3 | 19428.9 | 3.0 | 13953 |

Stage 1 (instant) end to end on 1044 clips, CLAP text encoder on CPU: p50 28.8 ms, p95 39.2 ms. Refine retrieval alone (captions embedded + fusion): p50 29.9 ms, p95 42.0 ms.
