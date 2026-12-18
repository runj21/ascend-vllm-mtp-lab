# 昇腾 NPU · vLLM 推理优化实验室

本项目对运行在 **2× Ascend 910**（CANN 9.2.1，TP=2）上的 vLLM 0.30.0 + vllm-ascend 0.30.0 进行性能分析与优化，模型为 **Qwen3.6-35B-A3B**（MoE，256 专家 top-8，30 层 linear-attention + 10 层 full-attention 混合结构）。

完整的五步研究：基线压测 → 根因诊断 → 缓解实验 → 收口对齐。

> 所有凭据、访问 token 与主机 IP 均已移除。连接辅助脚本仅从环境变量读取密钥。

---

## 核心结论

| 步骤 | 问题 | 结论 |
|---|---|---|
| 2 | 什么主导推理延迟？ | 开启 **ACLGraph** 是决定性因素：相较 eager，TPOT 下降 72%~90%，TPS 提升 150%~786%。 |
| 3 | MTP 为什么退化？ | **是 host 侧空泡，而非 NPU 算力。** 设备 Free 时间增加约 350ms，与墙钟时间增量近似 1:1，而 busy 时间反而略降。根因是每步 target/draft 双图回放 + D2H / accepted-token 事件同步。 |
| 4 | 能否回收空泡？ | **`--max-num-batched-tokens 8192`**（无改码）把 p99 TPOT 砍掉约 80%。一个语义等价的 `event.query()` 补丁实测无收益，已回滚。 |
| 5 | MTP+E2 是否彻底反超纯静态图？ | **场景分化（非全面反超）：** 静态图在 TPOT / p99 / TTFT 上占优；MTP+E2 仅在高并发聚合 TPS 上略胜。 |
| 6 | 封箱补证：空泡真被回收？TPS 差异显著？ | **设备侧证实**：batched 8192 使静态图 Device Free 53.2%→19.5%；但 n=3 证明 caseB TPS 优势不显著。53% 的 Free 主要是"没喂饱"（c8→c32 TPS +122%）。 |

**推荐默认配置（封箱版）**：默认一律 `graph_on_batched8192`（静态图 + batched 8192）+ 并发≥16；MTP 仅在明确需要其名义吞吐增益且能接受长尾抖动时考虑。

> 完整中文分析见 [`reports/完整分析报告.md`](reports/完整分析报告.md)。其中第四步、第五步为详细分析（执行过程 / 关键发现 / 问题原因 / 影响范围 / 改进建议），第二步、第三步仅保留结论速览。

### 结果速览

![配置性能对比](reports/figures/fig1_perf_compare.svg)

![设备空泡占比](reports/figures/fig2_device_bubble.svg)

![最终配置推荐](reports/figures/fig3_recommendation.svg)

---

## 实验设置

- 模型：`Qwen3.6-35B-A3B`，TP=2，bfloat16，`max_model_len=16384`，`gpu_memory_utilization=0.85`
- 请求：`/v1/chat/completions`，stream=true，`max_tokens=128`，`temperature=0`，`enable_thinking=false`，每 run 2 次 warmup，每个请求带唯一前缀 nonce 绕过 Prefix Cache
- 用例：caseA = `open_qa` conc=4；caseB = `code_summary` conc=8；`target_in_tok=1024`
- 指标：TTFT / TPOT（成功请求均值）、p99 TPOT、TPS（总输出 token / 墙钟时间）、峰值 HBM（后台 npu-smi 采样）

---

## 第四步结果（max_tokens=128）

| 配置 | caseA TPOT / TPS / p99 (ms) | caseB TPOT / TPS / p99 (ms) |
|---|---|---|
| mtp_on baseline | 41.03 / 87.06 / 236 | 35.82 / 281.86 / 218 |
| E1 关 async | 32.47 / 174.51 / 233 | 41.03 / 256.9 / 234 |
| **E2 batched 8192** | **25.93 / 215.76 / 51** | **27.13 / 417.03 / 42** |
| patched（event.query） | 28.53 / 197.61 / 212 | 36.03 / 284.1 / 222 |

## 第五步结果（与 E2 同口径，关 MTP）

| 配置 | caseA TPOT / TPS / p99 (ms) | caseB TPOT / TPS / p99 (ms) |
|---|---|---|
| **graph_on + batched 8192** | **15.59 / 214.0 / 23.89** | **16.98 / 384.81 / 18.18** |
| MTP + batched 8192（E2） | 25.93 / 215.76 / 51.39 | 27.13 / 417.03 / 42.48 |

---

## 仓库结构

```
.
├── reports/
│   ├── 完整分析报告.md              中文总报告（step2/3 速览 + step4/5/6 详细）
│   ├── closure_证据补齐与封箱.md     第六步封箱报告（并发/n=3/trace/干净baseline）
│   ├── figures/                     3 张 SVG 图表（性能对比 / 设备空泡 / 配置推荐）
│   ├── step2_基线与控制变量压测.md   第二步完整报告
│   ├── step3_MTP退化根因诊断.md      第三步根因诊断（核心）
│   ├── step3_Trace指标分析.md        第三步 trace 指标
│   ├── step4_空泡验证与优化.md       第四步详细分析（执行/发现/原因/影响/建议）
│   └── step5_收口对齐.md             第五步详细分析（执行/发现/原因/影响/建议）
├── data/
│   ├── runs_step2_全量压测.csv       第二步：20 个 run
│   ├── runs_step4_参数对照.csv       第四步：6 个 run（3 配置 × 2 case）
│   ├── runs_step5_收口对齐.csv       第五步：2 个 run
│   ├── runs_step6_closure_n3.csv     第六步：探针2 + n=3×4 + 干净baseline = 15 行
│   ├── closure_trace_metrics.json    第六步：batched 8192 后的 trace 指标
│   ├── step3_trace_metrics.json      profiler trace 指标
│   ├── trace_summary/               4 个 case 级 profile 摘要
│   ├── hbm/                         26 个 npu-smi 峰值显存采样
│   └── prompts.jsonl                提示词子集（约 850 KB）
├── scripts/
│   ├── original/                    原始实验脚本（压测客户端、profiler、提示词等）
│   ├── local/                       第四步/第五步驱动与分析脚本
│   ├── figures/                     图表生成脚本（纯标准库，可复现 SVG）
│   └── remote_helper/               脱敏 SSH 辅助脚本（环境变量读取凭据）
├── patches/                         隔离的 event.query 补丁（已回滚，仅留档）
└── logs/step2_3/                    第二步/第三步服务与压测日志（IP 已脱敏）
```

---

## 复现注意事项

- 远程 SSH 会话 token 每 4–5 分钟过期；长实验以容器内后台独立进程运行。
- `.bashrc` 有非交互 guard（`[ -z "$PS1" ] && return`）：source 前需设置 `PS1=dummy`，否则 `LD_LIBRARY_PATH` 为空，`torch_npu` 找不到 `libhccl.so`。
- 跳板机禁用 SFTP；辅助脚本通过 exec 通道以 base64 传输文件。
- `scripts/remote_helper/` 中的脚本需要环境变量 `JUMP_HOST`、`JUMP_PORT`、`JUMP_USER`、`TARGET_HOST`、`TARGET_USER`、`TARGET_PASS`（`askpass.sh` 还需 `SSH_TARGET_PASS`）。**切勿提交真实值。**

---

## 许可证

MIT — 见 [LICENSE](LICENSE)。
