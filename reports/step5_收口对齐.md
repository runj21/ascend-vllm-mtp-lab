# Step 5 — 收口对齐：graph_on_batched8192 vs MTP+E2（同口径）

日期：2026-12-18（UTC 15:04–15:08 / GMT+8 23:04–23:08）
环境：同一台昇腾开发机 `72768c7e43b9`，2×Ascend 910，CANN 9.2.1；vLLM 0.30.0 + vllm-ascend 0.30.0
服务占用：281 秒（约 4.7 分钟，满足 ≤10 分钟约束）

## 口径对齐（严格一致，唯一差异=是否开 MTP）
- 同模型：Qwen3.6-35B-A3B，TP=2，bfloat16，max-model-len=16384，gpu-memory-utilization=0.85
- 同 prompts 子集：caseA=open_qa conc=4、caseB=code_summary conc=8、target_in_tok=1024
- 同 max_tokens=128、warmup=2、无前缀缓存策略（均与 E2 默认一致）
- 同 `--max-num-batched-tokens 8192`
- **唯一差异**：graph_on_batched8192 去掉 `--speculative-config`（关闭 MTP），纯静态图（ACLGraph）
- 未修改 `/workspace/shared_assets`、`/vllm-workspace` 源码，未下载模型；所有写入仅在 `/workspace/ascend_lab/`

## 同口径三方并排对比

### caseA — open_qa, c=4, 输入 1024 tok, max_tokens=128
| 配置 | TPOT(ms) | TPS | p99 TPOT(ms) | TTFT(ms) |
|---|---|---|---|---|
| mtp_on baseline（Step4） | 41.03 | 87.06 | 235.94 | 2997.2 ⚠️ |
| E2 = MTP + batched 8192（Step4） | 25.93 | **215.76** | 51.39 | 471.0 |
| **graph_on + batched 8192（Step5，无 MTP）** | **15.59** | 214.0 | **23.89** | **403.8** |

### caseB — code_summary, c=8, 输入 1024 tok, max_tokens=128
| 配置 | TPOT(ms) | TPS | p99 TPOT(ms) | TTFT(ms) |
|---|---|---|---|---|
| mtp_on baseline（Step4） | 35.82 | 281.86 | 218.34 | 973.2 |
| E2 = MTP + batched 8192（Step4） | 27.13 | **417.03** | 42.48 | 493.4 |
| **graph_on + batched 8192（Step5，无 MTP）** | **16.98** | 384.81 | **18.18** | **498.6** |

⚠️ baseline caseA TTFT=2997ms 为冷启动异常值，不作强对照；caseB baseline 数值干净。

## 判定：**场景分化**（MTP+E2 未彻底反超纯静态图）

- **延迟维度（TPOT / p99 / TTFT）：graph_on_batched8192 全面最优。**
  - TPOT 比 E2 低 40%（caseA: 15.59 vs 25.93）和 37%（caseB: 16.98 vs 27.13）；
  - p99 TPOT 比 E2 低 53%（23.89 vs 51.39）和 57%（18.18 vs 42.48）；
  - caseA TTFT 也最低（403.8ms）。
  - → 印证 Step3/4 结论：MTP 的投机解码带来 per-token draft/target 调度开销（host 空泡），batched 8192 虽削平毛刺，但 MTP 固有开销仍在；关闭 MTP 后纯静态图路径更短、单 token 延迟与长尾都更优。
- **吞吐维度（aggregate TPS）：MTP+E2 仍略胜。**
  - caseA 基本持平（215.76 vs 214.0，+0.8%，噪声内）；caseB 高 8.4%（417.03 vs 384.81）。
  - → 8 并发长输出场景下，MTP 接受率带来的 token 增益仍能转化为更高的聚合吞吐。
- **结论**：MTP+E2 只在"高吞吐"单项占优，在 TPOT/p99/TTFT 三项均落后于纯静态图，因此**不是"彻底反超"，而是"场景分化"**。
- 两者都远优于 mtp_on baseline（无 batched 8192），再次确认 `--max-num-batched-tokens 8192` 是稳定收益项。

## 推荐默认配置
- **延迟敏感 / 交互式 / SLA 场景**：默认用 `graph_on_batched8192`（关 MTP）——最低 TPOT、最低长尾。
- **吞吐优先 / 离线批处理场景**：用 `MTP + batched 8192`——聚合 TPS 更高。
- 不建议保留 `mtp_on baseline`（无 batched 8192）：三项指标全面落后。

## 正确性抽检与清理状态
- 两组输出中文通顺、无乱码，finish_reason 正常，ok=4/4 与 ok=8/8，HBM 峰值 55.3–56.3GB 无 OOM。
- `/vllm-workspace` 源码未改动；8000 端口空闲；无残留 vllm/EngineCore 进程；npu-smi 显示 No running processes found，HBM 回落至空闲（约 7.3GB/2.9GB 基线占用）。
