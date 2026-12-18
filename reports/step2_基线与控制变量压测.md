# 第二步：Qwen3.6-35B-A3B (TP=2) 基线与控制变量压测汇总

- 数据源：`/workspace/ascend_lab/results/runs.csv`（20 条 run 记录）
- 模型：`/workspace/shared_assets/models/Qwen/Qwen3.6-35B-A3B`，TP=2，bf16，max_model_len=16384，gpu_memory_utilization=0.85
- 请求：`/v1/chat/completions`，stream=true，max_tokens=128，temperature=0，`enable_thinking=false`；每 run 前 2 次 warmup（max_tokens=16，不计入统计），每个请求带唯一前缀 nonce 以规避 Prefix Cache
- 指标口径：ttft_ms/tpot_ms 为成功请求均值；p99_tpot_ms 为本次 run 所有 token 间隔 P99；tps 为本次 run 总输出 token / 墙钟时间；peak_hbm 为后台 npu-smi 采样峰值（含约 3.1/2.9 GB 基线占用）

## 1. 各组成功率与关键结论

| 配置组 | 说明 | runs | 成功/部分/失败 | 成功率 | 峰值 HBM npu0/npu1 (MB) | 结论 |
|---|---|---:|---|---:|---|---|
| baseline_eager | TP=2, --enforce-eager（关闭 ACLGraph） | 6 | 6/0/0 | 100% | 55210/54870 | 全部跑通 |
| graph_on | TP=2, 默认 ACLGraph（FULL_AND_PIECEWISE, VLLM_COMPILE） | 6 | 6/0/0 | 100% | 55583/55245 | 全部跑通 |
| chunked_prefill | graph_on + --enable-chunked-prefill --max-num-batched-tokens 2048 | 2 | 2/0/0 | 100% | 55578/55244 | 全部跑通 |
| mtp_on | graph_on + --speculative-config '{"method":"mtp","num_speculative_tokens":1}' | 6 | 6/0/0 | 100% | 56032/55694 | 全部跑通 |

## 2. 明细结果表

| config | dataset | conc | target_in_tok | out_tok | TTFT(ms) | TPOT(ms) | P99 TPOT(ms) | TPS | HBM0/1(MB) | status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| baseline_eager | open_qa | 1 | 1024 | 128.0 | 133.1 | 120.07 | 128.78 | 8.32 | 55208/54867 | ok |
| baseline_eager | open_qa | 4 | 1024 | 128.0 | 453.0 | 126.43 | 142.79 | 30.61 | 55210/54870 | ok |
| baseline_eager | open_qa | 8 | 1024 | 128.0 | 797.6 | 120.71 | 159.22 | 61.84 | 55210/54870 | ok |
| baseline_eager | open_qa | 1 | 4096 | 128.0 | 564.2 | 123.53 | 135.19 | 7.88 | 55210/54870 | ok |
| baseline_eager | open_qa | 4 | 4096 | 128.0 | 1328.1 | 123.62 | 173.99 | 29.18 | 55210/54870 | ok |
| baseline_eager | open_qa | 8 | 4096 | 128.0 | 2180.1 | 124.61 | 162.58 | 53.20 | 55210/54870 | ok |
| graph_on | open_qa | 1 | 1024 | 128.0 | 204.7 | 12.08 | 17.89 | 73.61 | 55500/55163 | ok |
| graph_on | open_qa | 4 | 1024 | 128.0 | 541.8 | 17.84 | 198.03 | 180.05 | 55502/55165 | ok |
| graph_on | open_qa | 8 | 1024 | 128.0 | 969.2 | 23.33 | 216.66 | 256.79 | 55522/55185 | ok |
| graph_on | open_qa | 1 | 4096 | 128.0 | 826.6 | 12.02 | 12.58 | 54.40 | 55522/55185 | ok |
| graph_on | open_qa | 4 | 4096 | 128.0 | 1793.0 | 22.56 | 221.80 | 108.52 | 55583/55245 | ok |
| graph_on | open_qa | 8 | 4096 | 128.0 | 3129.2 | 34.74 | 225.84 | 133.01 | 55583/55245 | ok |
| chunked_prefill | mixed | 4 | mixed_1024_4096 | 128.0 | 1126.6 | 22.43 | 232.40 | 126.98 | 55559/55224 | ok |
| chunked_prefill | mixed | 8 | mixed_1024_4096 | 128.0 | 1903.8 | 30.36 | 214.85 | 174.16 | 55578/55244 | ok |
| mtp_on | open_qa | 1 | 1024 | 128.0 | 218.2 | 19.94 | 26.11 | 82.35 | 56030/55691 | ok |
| mtp_on | open_qa | 4 | 1024 | 128.0 | 2997.2 | 41.03 | 235.94 | 87.06 | 56031/55693 | ok |
| mtp_on | open_qa | 8 | 1024 | 128.0 | 993.3 | 37.50 | 222.53 | 274.84 | 56032/55694 | ok |
| mtp_on | code_summary | 1 | 1024 | 128.0 | 220.4 | 19.39 | 20.24 | 79.15 | 56032/55694 | ok |
| mtp_on | code_summary | 4 | 1024 | 128.0 | 544.1 | 27.13 | 217.99 | 202.35 | 56032/55694 | ok |
| mtp_on | code_summary | 8 | 1024 | 128.0 | 973.2 | 35.82 | 218.34 | 281.86 | 56032/55694 | ok |

## 3. 控制变量对比（TTFT / TPOT / TPS）

### 3.1 graph_on 相对 baseline_eager（open_qa，同 conc/长度）

| dataset | conc | in_tok | baseline TPOT | graph TPOT | TPOT 变化 | baseline TPS | graph TPS | TPS 变化 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| open_qa | 1 | 1024 | 120.07 | 12.08 | -89.9% | 8.32 | 73.61 | +784.7% |
| open_qa | 4 | 1024 | 126.43 | 17.84 | -85.9% | 30.61 | 180.05 | +488.2% |
| open_qa | 8 | 1024 | 120.71 | 23.33 | -80.7% | 61.84 | 256.79 | +315.2% |
| open_qa | 1 | 4096 | 123.53 | 12.02 | -90.3% | 7.88 | 54.40 | +590.4% |
| open_qa | 4 | 4096 | 123.62 | 22.56 | -81.8% | 29.18 | 108.52 | +271.9% |
| open_qa | 8 | 4096 | 124.61 | 34.74 | -72.1% | 53.20 | 133.01 | +150.0% |

- graph_on 相对 baseline_eager：TPOT 最大下降 -90.3%（最好 90.3%），TPS 最大提升 784.7%。

### 3.2 chunked_prefill（conc=4/8，1024/4096 混合批次）

| conc | mixed target | TTFT(ms) | TPOT(ms) | P99 TPOT(ms) | TPS | status |
|---:|---|---:|---:|---:|---:|---|
| 4 | mixed_1024_4096 | 1126.6 | 22.43 | 232.40 | 126.98 | ok |
| 8 | mixed_1024_4096 | 1903.8 | 30.36 | 214.85 | 174.16 | ok |
- 说明：mixed 为每个 run 内 1024/4096 各半混合并发；max_num_batched_tokens=2048 使 4096 输入被切为 2 个 chunk。

### 3.3 mtp_on 相对 graph_on（in=1024，conc=1/4/8）

| dataset | conc | graph TPOT | mtp TPOT | TPOT 变化 | graph TPS | mtp TPS | TPS 变化 |
|---|---:|---:|---:|---:|---:|---:|---:|
| open_qa | 1 | 12.08 | 19.94 | +65.1% | 73.61 | 82.35 | +11.9% |
| open_qa | 4 | 17.84 | 41.03 | +130.0% | 180.05 | 87.06 | -51.6% |
| open_qa | 8 | 23.33 | 37.50 | +60.7% | 256.79 | 274.84 | +7.0% |

- mtp_on 相对 graph_on：TPOT 变化范围 +60.7% ~ +130.0%，TPS 变化范围 -51.6% ~ +11.9%。
- 服务日志中的 SpecDecoding 指标（3 个统计窗口）：Mean acceptance length 1.77~1.89，Avg Draft acceptance rate 77.2%~88.6%。

## 4. 失败 / OOM / 报错排查

- **baseline_eager**：OOM_hits=0；no fatal startup/runtime error
- **graph_on**：OOM_hits=0；no fatal startup/runtime error
- **chunked_prefill**：OOM_hits=0；no fatal startup/runtime error
- **mtp_on**：OOM_hits=0；no fatal startup/runtime error
- 所有组均未出现 OOM 或启动失败；无失败 run（20/20 status=ok）。
- 备注：组 A（baseline_eager）首次冷启动从 FUSE.GLUSTERFS 加载 30 个权重分片耗时约 14 分钟（日志持续有进度，非失败）；后续组命中页缓存，启动约 2.7~4.2 分钟。组 B/C/D 停机日志中的 EngineDeadError 为 SIGTERM 触发 shutdown 时 APIServer 强杀 EngineCore 的竞态输出，非运行期故障。

## 5. 产物与清理

- 服务日志：`/workspace/ascend_lab/logs/srv_{baseline_eager,graph_on,chunked_prefill,mtp_on}.log`
- 压测日志：`/workspace/ascend_lab/logs/bench_*.log`；HBM 采样：`/workspace/ascend_lab/logs/hbm/*.json`
- 每次压测后均确认 8000 端口释放、无 vllm/EngineCore/hbm_sampler 残留进程，npu-smi 无占用进程且 HBM 回落至约 3165/2896 MB 基线。
