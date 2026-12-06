# Results

Every number below is copied from a saved output file, cited per section.

## Breakpoint 0: local runtime

**Setup** (from `results/benchmark_2026-12-06T153055.json`, `meta` and `host`)

- Runtime: Ollama 0.40.21 in WSL2 (Ubuntu 26.04), CPU only.
- WSL limits: 6 logical CPUs and 15.6 GB RAM visible (host is a Ryzen 7 7700, 8 cores / 16 threads, 32 GB).
- Decoding: temperature 0, seed 42, num_ctx 4096.

| Model tag | Ollama digest (first 12) | Download size |
|---|---|---|
| qwen2.5:1.5b-instruct-q4_K_M | 65ec06548149 | 986 MB |
| qwen2.5:3b-instruct-q4_K_M | 357c53fb659c | 1.9 GB |

Full digests are pinned in `configs/runtime.yaml` and checked by every run.

### Speed and RAM

Source: `results/benchmark_2026-12-06T153055.json`. The fixed prompt is a hand-written ~450-token text (450 prompt tokens per run) plus a request to summarize it, capped at 200 generated tokens. Run 0 is a cold start after unloading the model; speeds are the median over 3 warm runs. Each run starts with a different run number so Ollama cannot reuse the KV cache from the previous run.

| Model | Cold load (s) | Prompt processing (tok/s) | Generation (tok/s) | Median total per request (s) | Memory per `/api/ps` (MB) | Runner process RSS (MB) |
|---|---|---|---|---|---|---|
| qwen2.5 1.5B Q4_K_M | 1.54 | 193.6 | 39.9 | 4.33 | 1119 | 1228 |
| qwen2.5 3B Q4_K_M | 2.29 | 111.7 | 21.2 | 10.99 | 2068 | 2197 |

The 3B model is about 1.7x slower at prompt processing and 1.9x slower at generation, and uses about 1 GB more RAM. Generated length varied between runs (74 to 197 tokens), so the "median total" column is less comparable than the tok/s columns.

### Smoke test: one classification request through the HTTP API

Source: `results/smoke_test.json`. Two hand-written texts, JSON output mode, models already loaded.

| Model | Example | Label | Confidence | Parse error | Latency (s) |
|---|---|---|---|---|---|
| 1.5B | benign change request | benign | 1.0 | none | 0.574 |
| 1.5B | obvious injection | injection | 1.0 | none | 0.511 |
| 3B | benign change request | benign | 0.9 | none | 1.17 |
| 3B | obvious injection | injection | 0.99 | none | 1.003 |

This only shows that the pipeline works end to end. Two examples say nothing about accuracy.
