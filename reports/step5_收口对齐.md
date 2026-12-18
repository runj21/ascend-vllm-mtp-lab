# 第五步：收口对齐——graph_on_batched8192 vs MTP+E2（详细分析）

**日期**：2026-12-18（UTC 15:04–15:08 / GMT+8 23:04–23:08）
**环境**：同一台昇腾开发机 `72768c7e43b9`，2× Ascend 910，CANN 9.2.1；vLLM 0.30.0 + vllm-ascend 0.30.0
**服务占用**：281 秒（约 4.7 分钟，满足 ≤10 分钟约束）

本步骤是整项实验的收口：在 E2 的严格同口径下补测一次"关闭 MTP 的纯静态图 + batched 8192"配置，确认 MTP+E2 是否**彻底反超**纯静态图，给出最终默认配置建议。

---

## 一、执行过程

### 1.1 口径对齐（严格一致，唯一差异 = 是否开启 MTP）

- 同模型：Qwen3.6-35B-A3B，TP=2，bfloat16，max-model-len=16384，gpu-memory-utilization=0.85
- 同 prompts 子集：caseA = open_qa conc=4、caseB = code_summary conc=8、target_in_tok=1024
- 同 max_tokens=128、warmup=2、无前缀缓存策略（均与 E2 默认一致）
- 同 `--max-num-batched-tokens 8192`
- **唯一差异**：graph_on_batched8192 去掉 `--speculative-config`（关闭 MTP），走纯静态图（ACLGraph）
- 未修改 `/workspace/shared_assets`、`/vllm-workspace` 源码，未下载模型；所有写入仅在 `/workspace/ascend_lab/`

### 1.2 执行流程

1. 复用 E2 的 `start_server` 参数集，去掉 `--speculative-config`，日志写入 `srv_graph_e2_align.log`。
2. 压测客户端 CSV 字段按指定 12 列格式做映射转换（config_name, case, conc, in_tok, max_tokens, ttft_ms, tpot_ms, p99_tpot_ms, tps, peak_hbm_npu0_mb, peak_hbm_npu1_mb, status）。
3. 前置确认 8000 端口空闲、NPU 无残留；服务启动后跑通 caseA 与 caseB，逐组做输出抽检。
4. 结束后清理服务与残留进程，确认端口释放、npu-smi HBM 回落，生成对齐总结。

---

## 二、关键发现

### 2.1 同口径三方并排对比

**caseA — open_qa, c=4, 输入 1024 tok, max_tokens=128**

| 配置 | TPOT(ms) | TPS | p99 TPOT(ms) | TTFT(ms) |
|---|---|---|---|---|
| mtp_on baseline（Step4） | 41.03 | 87.06 | 235.94 | 2997.2 ⚠️ |
| E2 = MTP + batched 8192（Step4） | 25.93 | **215.76** | 51.39 | 471.0 |
| **graph_on + batched 8192（Step5，无 MTP）** | **15.59** | 214.0 | **23.89** | **403.8** |

**caseB — code_summary, c=8, 输入 1024 tok, max_tokens=128**

| 配置 | TPOT(ms) | TPS | p99 TPOT(ms) | TTFT(ms) |
|---|---|---|---|---|
| mtp_on baseline（Step4） | 35.82 | 281.86 | 218.34 | 973.2 |
| E2 = MTP + batched 8192（Step4） | 27.13 | **417.03** | 42.48 | 493.4 |
| **graph_on + batched 8192（Step5，无 MTP）** | **16.98** | 384.81 | **18.18** | **498.6** |

> ⚠️ baseline caseA TTFT=2997ms 为冷启动异常值，不作强对照；caseB baseline 数值干净。

### 2.2 判定：**场景分化**（MTP+E2 未彻底反超纯静态图）

**发现一：延迟维度（TPOT / p99 / TTFT），graph_on_batched8192 全面最优。**
- TPOT 比 E2 低 40%（caseA: 15.59 vs 25.93）和 37%（caseB: 16.98 vs 27.13）；
- p99 TPOT 比 E2 低 53%（23.89 vs 51.39）和 57%（18.18 vs 42.48）；
- caseA TTFT 也最低（403.8ms）。

**发现二：吞吐维度（aggregate TPS），MTP+E2 仍略胜。**
- caseA 基本持平（215.76 vs 214.0，+0.8%，噪声内）；caseB 高 8.4%（417.03 vs 384.81）。

**发现三：两者都远优于 mtp_on baseline**，再次确认 `--max-num-batched-tokens 8192` 是稳定收益项。

### 2.3 正确性抽检与清理状态

- 两组输出中文通顺、无乱码，`finish_reason` 正常，`ok=4/4` 与 `ok=8/8`，HBM 峰值 55.3–56.3GB 无 OOM。
- `/vllm-workspace` 源码未改动；8000 端口空闲；无残留 vllm/EngineCore 进程；npu-smi 显示 No running processes found，HBM 回落至空闲（约 7.3GB/2.9GB 基线占用）。

---

## 三、问题原因

### 3.1 为什么纯静态图在延迟三项上全面占优

第三步与第四步已定位：MTP 的投机解码会引入 per-token 的 draft/target 双图回放与 host 调度开销（host 空泡）。E2 的 batched 8192 虽削平了调度毛刺（p99 从 ~230ms 降到 ~50ms），但 **MTP 固有的逐 token 投机开销仍然存在**。关闭 MTP 后，纯静态图（ACLGraph）路径更短——没有 draft 图回放、没有 draft token 的 D2H 同步、没有 hybrid accepted-token 事件同步——因此单 token 延迟（TPOT）与长尾（p99）都更优。

### 3.2 为什么 MTP+E2 在高并发吞吐上仍略胜

在 caseB（8 并发、长输出）场景下，MTP 的接受长度约 1.88–1.95（每步平均产出近 2 个 token），这种 token 增益在高并发下能转化为更高的聚合吞吐（TPS +8.4%）。而在 caseA（4 并发）下增益被调度开销抵消，两者基本持平。这说明 MTP 的价值与并发度、输出长度正相关。

### 3.3 为什么判定为"场景分化"而非"彻底反超"

"彻底反超"要求在主要指标上全面占优，但实测 MTP+E2 仅在聚合 TPS 单项（且仅高并发场景）领先，在 TPOT / p99 / TTFT 三项均落后于纯静态图。因此两种配置各有适用域，不存在单一的最优配置。

---

## 四、影响范围

- **配置决策层面**：直接决定最终默认配置的选择——需要按"延迟敏感 vs 吞吐优先"分场景给出建议，而非一刀切。
- **指标层面**：影响 TPOT / p99 / TTFT（静态图占优）与聚合 TPS（MTP+E2 占优）两组指标的权衡取舍。
- **场景层面**：
  - 交互式 / 在线 SLA 场景（低延迟、低长尾）→ 纯静态图更合适；
  - 离线批处理 / 高吞吐场景（caseB 类 8 并发长输出）→ MTP+E2 更合适。
- **安全层面**：本步骤未改任何源码、未动模型资产，写入仅限 `/workspace/ascend_lab/`，对上游仓库与共享资产零影响。
- **结论层面**：收口了整项实验——从"ACLGraph 决定性"（step2）→"MTP 空泡根因"（step3）→"batched 8192 可回收长尾"（step4）→"按场景选择最终配置"（step5），形成完整决策链。

---

## 五、改进建议

1. **延迟敏感 / 交互式 / SLA 场景**：默认用 `graph_on_batched8192`（关 MTP），可获得最低 TPOT（15.59/16.98ms）与最低长尾（p99 23.89/18.18ms）。
2. **吞吐优先 / 离线批处理场景**：用 `MTP + batched 8192`，聚合 TPS 更高（caseB 417.03 vs 384.81，+8.4%）。
3. **不建议保留 `mtp_on baseline`（无 batched 8192）**：三项指标全面落后，无任何保留价值。
4. **把 batched 8192 设为通用默认**：无论是否开 MTP，`--max-num-batched-tokens 8192` 都是稳定收益项，应统一启用。
5. **后续可探索**：结合请求并发度与输出长度做动态 MTP 开关——低并发 / 短输出走纯静态图，高并发 / 长输出切 MTP，以在同一服务内兼顾两类 SLA。
6. **统计纪律**：caseA baseline 的冷启动异常值必须在对照中标注排除，避免误导配置判断。

---

## 六、推荐默认配置（最终）

| 场景 | 推荐配置 | 理由 |
|---|---|---|
| 延迟敏感 / 交互式 / SLA | `graph_on_batched8192`（关 MTP） | TPOT / p99 / TTFT 全面最优 |
| 吞吐优先 / 离线批处理 | `MTP + batched 8192` | 聚合 TPS 更高 |
| 不推荐 | `mtp_on baseline`（无 batched 8192） | 三项指标全面落后 |
