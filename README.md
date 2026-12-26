# 昇腾 NPU · vLLM 推理优化实验室

本项目对运行在 **2× Ascend 910**（CANN 9.2.1，TP=2）上的 vLLM 0.30.0 + vllm-ascend 0.30.0 进行性能分析与优化，模型为 **Qwen3.6-35B-A3B**（MoE，256 专家 top-8，30 层 linear-attention + 10 层 full-attention 混合结构）。

完整的五阶段研究：基线压测 → 根因诊断 → 缓解实验 → 收口对齐 → 封箱补证。

> 所有凭据、访问 token 与主机 IP 均已移除。连接辅助脚本仅从环境变量读取密钥。

---

## 核心结论

| 阶段 | 问题 | 结论 |
|---|---|---|
| 阶段 1 · 基线压测 | 什么主导推理延迟？ | 开启 **ACLGraph** 是决定性因素：相较 eager，TPOT 下降 72%~90%，TPS 提升 **150%~784.7%**（最高 +784.7%）。 |
| 阶段 2 · 根因诊断 | MTP 为什么退化？ | **是 host 侧空泡，而非 NPU 算力。** 设备 Free 时间增加约 350ms，与墙钟时间增量近似 1:1，而 busy 时间反而略降。根因是每步 target/draft 双图回放 + D2H / accepted-token 事件同步。 |
| 阶段 3 · 缓解实验 | 能否回收空泡？ | **`--max-num-batched-tokens 8192`**（无改码）把 p99 TPOT 砍掉约 80%。一个语义等价的 `event.query()` 补丁实测无收益，已回滚。 |
| 阶段 4 · 收口对齐 | MTP+E2 是否彻底反超纯静态图？ | **场景分化（非全面反超）：** 静态图在 TPOT / p99 / TTFT 上占优；MTP+E2 仅在高并发聚合 TPS 上略胜。 |
| 阶段 5 · 封箱补证 | 空泡真被回收？TPS 差异显著？ | **设备侧证实**：batched 8192 使静态图 Device Free **53.2%→19.5%**；但 n=3 证明 caseB TPS 优势不显著（MTP 标准差 11.5×）。残余空泡主要是「没喂饱」（c8→c32 TPS **861.32，+122%**）。 |

**推荐默认配置（封箱版）**：默认一律 `graph_on_batched8192`（静态图 + batched 8192）+ 并发≥16；MTP 仅在明确需要其名义吞吐增益且能接受长尾抖动时考虑。

> 对外统一按「阶段 1–5」编号；仓库内报告与数据文件名沿用原始步骤号（step2–step6），对应关系为阶段 1=步骤 2、阶段 2=步骤 3、阶段 3=步骤 4、阶段 4=步骤 5、阶段 5=步骤 6。
> 完整中文分析见 [`reports/完整分析报告.md`](reports/完整分析报告.md)。其中阶段 3、阶段 4（原第四、第五步）为详细分析（执行过程 / 关键发现 / 问题原因 / 影响范围 / 改进建议），阶段 1、阶段 2 仅保留结论速览。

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

## 阶段 3 结果：缓解实验（原第四步，max_tokens=128）

| 配置 | caseA TPOT / TPS / p99 (ms) | caseB TPOT / TPS / p99 (ms) |
|---|---|---|
| mtp_on baseline | 41.03 / 87.06 / 236 | 35.82 / 281.86 / 218 |
| E1 关 async | 32.47 / 174.51 / 233 | 41.03 / 256.9 / 234 |
| **E2 batched 8192** | **25.93 / 215.76 / 51** | **27.13 / 417.03 / 42** |
| patched（event.query） | 28.53 / 197.61 / 212 | 36.03 / 284.1 / 222 |

## 阶段 4 结果：收口对齐（原第五步，与 E2 同口径，关 MTP）

| 配置 | caseA TPOT / TPS / p99 (ms) | caseB TPOT / TPS / p99 (ms) |
|---|---|---|
| **graph_on + batched 8192** | **15.59 / 214.0 / 23.89** | **16.98 / 384.81 / 18.18** |
| MTP + batched 8192（E2） | 25.93 / 215.76 / 51.39 | 27.13 / 417.03 / 42.48 |

## 阶段 5 结果：并发扩展与 n=3 统计收口（原第六步）

| 验证维度 | 对照口径 | 实测结果 | 判定 |
|---|---|---|---|
| **并发扩展（c8→c32）** | `graph_on_batched8192`，同模型 / 输入 1024 / max_tokens=128，仅变并发 | TPS **388.27 → 861.32（+122%）**；TPOT 16.98→29.50ms；峰值 HBM 56276→56277 MB 不变，无 OOM | 此前的高 Device Free 主要是「decode 没喂饱」，部署并发上限应 ≥16 |
| **n=3 复测（caseB TPS）** | 静态图 vs MTP+E2，各独立重复 3 次 | 388.27±2.33 vs 397.57±26.90，均值差仅 +2.4%；MTP 标准差为静态图的 **11.5×** | MTP 的 TPS 优势不显著；静态图 TPOT / p99 以极小方差全面占优 |
| **Device Free（batched 8192）** | 静态图：无 batched → batched 8192（rank0 msprof timeline） | **53.2% → 19.5%（-33.7pp）**；MTP 63.8% → 45.8% | 设备侧直接证实空泡被回收；MTP 仍为静态图的 2.35 倍 |

> MTP 的 45.8% 来自约 1 秒极短 trace 窗口（`task_time` idle 41.6% 独立交叉印证），数量级可信，精确稳态值需更长 trace。完整数据见 [`reports/closure_证据补齐与封箱.md`](reports/closure_证据补齐与封箱.md) 与 [`data/runs_step6_closure_n3.csv`](data/runs_step6_closure_n3.csv)。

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

- `.bashrc` 有非交互 guard（`[ -z "$PS1" ] && return`）：source 前需设置 `PS1=dummy`，否则 `LD_LIBRARY_PATH` 为空，`torch_npu` 找不到 `libhccl.so`。
- 长实验以容器内独立后台进程运行，通过日志与端口状态检查进度，避免依赖交互式会话。
- `scripts/remote_helper/` 中的脚本仅从环境变量读取连接参数与凭据，不落盘、不入库。**切勿提交真实值。**

---

## 许可证

MIT — 见 [LICENSE](LICENSE)。
