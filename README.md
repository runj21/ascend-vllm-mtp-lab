# Ascend NPU · vLLM Inference Optimization Lab

Performance analysis and optimization of **Qwen3.6-35B-A3B** (MoE, 256 experts top-8, 30 linear-attention + 10 full-attention layers) served by vLLM 0.30.0 + vllm-ascend 0.30.0 on **2× Ascend 910** (CANN 9.2.1, TP=2).

A complete five-step study: baseline profiling → root-cause diagnosis → mitigation experiments → final alignment.

> All credentials, access tokens and host IPs have been removed. Connection helpers read secrets from environment variables only.

---

## Key Findings

| Step | Question | Conclusion |
|---|---|---|
| 2 | What dominates inference latency? | Enabling **ACLGraph** is decisive: TPOT −72%~−90%, TPS +150%~+786% vs eager. |
| 3 | Why does MTP regress? | **Host-side bubbles, not NPU compute.** Device Free time +350 ms ≈ 1:1 with wall-time increase while busy time slightly drops. Root cause: per-step target/draft dual graph replay + D2H / accepted-token event synchronization. |
| 4 | Can we recover the bubbles? | **`--max-num-batched-tokens 8192`** (no code change) cuts p99 TPOT by ~80%. A semantically-equivalent `event.query()` patch gave no measurable gain and was rolled back. |
| 5 | Does MTP+E2 beat pure static graph? | **Scenario split (not a clean sweep):** static graph wins on TPOT / p99 / TTFT; MTP+E2 only wins on aggregate TPS under high concurrency. |

**Recommended default**: latency-sensitive / interactive → static graph (no MTP) + batched 8192; throughput-oriented / offline → MTP + batched 8192.

---

## Experiment Setup

- Model: `Qwen3.6-35B-A3B`, TP=2, bfloat16, `max_model_len=16384`, `gpu_memory_utilization=0.85`
- Requests: `/v1/chat/completions`, stream=true, `max_tokens=128`, `temperature=0`, `enable_thinking=false`, 2 warmups per run, unique prefix nonce per request to bypass prefix cache
- Cases: caseA = `open_qa` conc=4; caseB = `code_summary` conc=8; `target_in_tok=1024`
- Metrics: TTFT / TPOT (mean of successful requests), p99 TPOT, TPS (total output tokens / wall time), peak HBM (background npu-smi sampling)

---

## Step 4 results (max_tokens=128)

| Config | caseA TPOT / TPS / p99 (ms) | caseB TPOT / TPS / p99 (ms) |
|---|---|---|
| mtp_on baseline | 41.03 / 87.06 / 236 | 35.82 / 281.86 / 218 |
| E1 no-async | 32.47 / 174.51 / 233 | 41.03 / 256.9 / 234 |
| **E2 batched 8192** | **25.93 / 215.76 / 51** | **27.13 / 417.03 / 42** |
| patched (event.query) | 28.53 / 197.61 / 212 | 36.03 / 284.1 / 222 |

## Step 5 results (aligned with E2, no MTP)

| Config | caseA TPOT / TPS / p99 (ms) | caseB TPOT / TPS / p99 (ms) |
|---|---|---|
| **graph_on + batched 8192** | **15.59 / 214.0 / 23.89** | **16.98 / 384.81 / 18.18** |
| MTP + batched 8192 (E2) | 25.93 / 215.76 / 51.39 | 27.13 / 417.03 / 42.48 |

---

## Repository Layout

```
.
├── reports/                  Five experiment reports (step 2 → step 5, detailed analysis)
├── data/
│   ├── runs_step2_全量压测.csv      Step2: 20 runs
│   ├── runs_step4_参数对照.csv      Step4: 6 runs (3 configs × 2 cases)
│   ├── runs_step5_收口对齐.csv      Step5: 2 runs
│   ├── step3_trace_metrics.json     Profiler trace metrics
│   ├── trace_summary/              4 case-level profile summaries
│   ├── hbm/                        26 npu-smi peak-memory samples
│   └── prompts.jsonl               Prompt subset (~850 KB)
├── scripts/
│   ├── original/                   Original experiment scripts (bench client, profiler, prompts, ...)
│   ├── local/                      Step4/5 driver & analysis scripts
│   └── remote_helper/              Sanitized SSH helper (env-based credentials)
├── patches/                        Isolated event.query patch (rolled back, kept for reference)
└── logs/step2_3/                   Step2/3 server & benchmark logs (IPs redacted)
```

Full narrative, directory index and reproduction notes: [`reports/`](reports/) — start with `step3_MTP退化根因诊断.md` for the core diagnosis.

---

## Reproduction Notes

- The remote SSH session token expires every ~4–5 minutes; long experiments run as detached processes inside the container.
- `.bashrc` has a non-interactive guard (`[ -z "$PS1" ] && return`): set `PS1=dummy` before sourcing, otherwise `LD_LIBRARY_PATH` is empty and `torch_npu` cannot find `libhccl.so`.
- SFTP is disabled on the jump host; the helper transfers files via base64 over the exec channel.
- The helper in `scripts/remote_helper/` requires `JUMP_HOST`, `JUMP_PORT`, `JUMP_USER`, `TARGET_HOST`, `TARGET_USER`, `TARGET_PASS` (and `SSH_TARGET_PASS` for `askpass.sh`) set in the environment. **Never commit real values.**

---

## License

MIT — see [LICENSE](LICENSE).
