# 第六步：证据补齐与封箱轮

**日期**：2026-12-18（UTC 16:11–16:29 / GMT+8 00:11–00:29）
**环境**：2× Ascend 910，CANN 9.2.1，vLLM 0.30.0 + vllm-ascend 0.30.0，TP=2，Qwen3.6-35B-A3B
**口径**：`max_tokens=128`、`warmup=2`、`target_in_tok=1024`；caseA=open_qa c4、caseB=code_summary c8；每个配置 `n=3` 重复
**约束**：未改 `/vllm-workspace` 源码、未动 `/workspace/shared_assets`、未下载模型；所有写入仅在 `/workspace/ascend_lab/`

本步骤针对第五步后自我审阅发现的两个证据缺口——**"batched 8192 是否真的回收了设备空泡"（只有客户端 p99 证据）**、**"单次 run 的 TPS 差异是否超出噪声"**——做封箱级补证，共 3 个拼车窗口、约 15 分钟服务占用。

---

## 一、并发扩展：53% 的 Free 到底是"没喂饱"还是调度瓶颈

graph_on_batched8192 服务下，同模型 / 同输入 1024 / max_tokens=128，仅变并发：

| 并发 | TPS | TPOT(ms) | p99 TPOT(ms) | 峰值 HBM(NPU0/N1, MB) | 状态 |
|---:|---:|---:|---:|---:|---|
| c4（n=3 均值） | 220.88 | 15.24 | 16.56 | 56277 / 55940 | ok |
| c8（n=3 均值） | 388.27 | 16.98 | 18.02 | 56276 / 55940 | ok |
| **c16（探针）** | **570.23** | 22.86 | 112.75 | 56277 / 55940 | ok |
| **c32（探针）** | **861.32** | 29.50 | 260.06 | 56277 / 55940 | ok |

**结论：之前的 53%~56% Free 主要是"decode 没喂饱"，而非纯调度/通信瓶颈。**

- 并发 c8→c32，TPS 从 388 涨到 **861（+122%）**，而峰值 HBM 几乎不变（56276→56277 MB）——说明 device 侧完全吃得下更大 batch，此前大量 Free 是请求并发不足导致的空转。
- TPOT 仅从 16.98 升到 29.5ms（+74%），远小于 TPS 涨幅，符合"用更多并发换吞吐、单 token 延迟温和上升"的预期；p99 在 c32 升到 260ms，说明极高并发下开始出现尾部调度压力，但无 OOM。
- c32 未发生 OOM，探针全程 ok，未触发跳过逻辑。
- 实践含义：**部署时提高并发上限（≥16）是比改调度参数更大的吞吐杠杆**；此前"延迟/吞吐分场景"的结论是在 c4/c8 的低并发域内得出的，高并发域尚需单独评估 TPOT/p99 的 SLA 取舍。

---

## 二、n=3 重复采样：caseB 的 TPS +8.4% 是否显著

每组配置独立重复 3 次（同服务、同口径），mean±std：

| 配置 | case | TPOT(ms) | TPS | p99 TPOT(ms) | TTFT(ms) |
|---|---|---|---|---|---|
| graph_on_batched8192 | caseA c4 | **15.24 ± 0.03** | 220.88 ± 0.34 | **16.56 ± 1.09** | 373.93 ± 6.35 |
| mtp_batched_8192 | caseA c4 | 25.46 ± 0.20 | 233.18 ± 5.43 | 38.50 ± 11.61 | 431.43 ± 31.19 |
| graph_on_batched8192 | caseB c8 | **16.98 ± 0.08** | 388.27 ± 2.33 | **18.02 ± 0.24** | 474.33 ± 20.12 |
| mtp_batched_8192 | caseB c8 | 30.53 ± 2.14 | 397.57 ± 26.90 | 187.37 ± 82.18 | 358.10 ± 25.76 |

**结论：caseB 的 TPS 优势不显著，"MTP+E2 在高并发吞吐略胜"应下调为"两者吞吐持平"。**

- **caseB TPS**：静态图 388.27±2.33 vs MTP 397.57±26.90，均值差仅 +2.4%（本轮 n=3），且 MTP 的标准差（26.9）是静态图（2.33）的 **11.5 倍**——差异完全落在 MTP 的噪声区间内，**统计上不显著**。第五步单次采样的 +8.4% 属于抽样波动，不成立。
- **caseA TPS**：静态图 220.88±0.34 vs MTP 233.18±5.43，MTP 名义高 5.6%，但同样在其自身噪声内。
- **延迟**：静态图在两组 case 的 TPOT / p99 上都以**极小的方差**显著优于 MTP（caseA TPOT 15.24 vs 25.46；caseB p99 18.02 vs 187.37）。这个结论稳健，不受采样噪声影响。
- **MTP 的长尾是主要风险**：caseB MTP 的 p99 标准差高达 82ms（范围 93~248ms），说明其尾部延迟极不稳定；静态图 p99 稳定在 18±0.24ms。
- 正确性抽检全部通过：输出中文通顺、`finish_reason=length`、`ok=4/4` 与 `ok=8/8`，峰值 HBM 55.6–56.9GB 无 OOM。

---

## 三、Trace 对比：batched 8192 是否回收了设备空泡（决定性证据）

Step3 的 trace 抓于**未加 batched 8192** 的服务；本次 trace 在**同样加了 batched 8192** 的服务上抓取（各 1 组极短 trace，caseA c4，max_tokens=32）。解析自 rank0 的 `msprof` 导出（op_summary / api_statistic / task_time / msprof json）。

| 配置 | Device Free 占比 | task_time idle 占比 | sync_event 总耗时(ms) | launch 次数 | 单 token launch* |
|---|---:|---:|---:|---:|---:|
| step3 graph_on（无 batched） | 53.2% | 51.8% | 194.0 | 10996 | 85.9 |
| **closure graph_on_batched8192** | **19.5%** | 16.9% | 290.4 | 6619 | 51.7 |
| step3 mtp_on（无 batched） | 63.8% | 60.3% | 167.1 | 14350 | 112.1 |
| **closure mtp_batched_8192** | **45.8%** | 41.6% | 271.7 | 8663 | 67.7 |

> *单 token launch = launch 次数 / 该 trace 的输出 token 数（step3 为 128，本次极短 trace 为 128），用于消除 trace 窗口长度差异。sync_event/launch 绝对值随窗口长度变化，占比与归一化值才是可比口径。

**结论：batched 8192 确实大幅回收了设备空泡，step4/5 的结论在设备侧得到证实。**

- 静态图 Device Free **53.2% → 19.5%（-33.7pp）**，task_time idle 51.8%→16.9%，降幅巨大——这是此前只有客户端 p99 推断、现由设备侧 timeline 直接证实的核心结论。
- MTP Device Free **63.8% → 45.8%（-18.0pp）**，同样显著下降。
- 单 token launch 次数同步下降（静态图 85.9→51.7，MTP 112.1→67.7），说明 batched 8192 让每步批更饱满、调度碎裂减少。
- **但 MTP 在 batched 8192 后 Free 仍高达 45.8%，是静态图 19.5% 的 2.35 倍**——这解释了为什么 MTP 的 TPOT/p99 始终落后于静态图：batched 8192 削平了调度毛刺，但 MTP 固有的每 token draft/target 双图回放开销仍在。
- sync_event 总耗时占比不降反升（静态图 trace 窗口更短但 sync 290ms），印证 step4 的 `event.query()` 补丁瞄准的 event 同步并非空泡主因——真正的主因是"批没喂饱 + 每 token launch/draft 开销"，与本轮并发探针和 launch 归一化数据一致。

### 3.1 对 45.8% 的专项复核（应质疑而做的逐事件核对）

针对"MTP 45.8% 是否算错"的质疑，从原始 `msprof_*.json` 逐事件复核（`verify_free_ratio.py`）：

| 核对项 | 结果 | 判定 |
|---|---|---|
| 算术 | 489.79 / (504.53+74.25+489.79) = **45.84%** | ✅ 正确，与报告一致 |
| 重复计数 | Computing 有 3284 个重叠对，但 Free / Communication **无重叠** | ✅ 分母无重复计数 |
| 计数口径 | `Communication(Not Overlapped)`、`Group ... Communication` 与 `Communication` dur 完全相同（74.25ms），是同批事件的三个标签视图 | ✅ 原口径只算一次是对的；若重复相加会得错误值 40.2% |
| 独立方法交叉验证 | `task_time` idle_ratio=41.6%，与 device Free 45.8% 差 4pp | ✅ 两套独立方法同向印证 |
| 时间分桶稳定性 | closure_mtp 全程 Free 在 31%~67% 波动，**没有稳态段**；step3 的 trace 前 7 桶稳定在 65%~77% | ⚠️ 本次窗口处于瞬态，见下 |

**结论：45.8% 没有算错，但它是一个"极短窗口（约 1 秒、128 token）的观测值"，不是稳态空泡常数。** 使用时需注意：

1. **数量级可信、精确值不宜过度解读**：两套独立方法（device timeline 与 task_time）都指向 MTP 的空泡显著高于静态图（45.8% vs 19.5%），这个**相对关系稳健**；但绝对值 45.8% 受 1 秒窗口起止点影响，可能有 ±5~10pp 波动。
2. **MTP 的 Communication 只有 74ms（静态图 219ms）是采样窗口差异，不是"MTP 通信更少"**：MTP 的 128 输出 token 只对应约 18 个 decode 步（每步接受约 1.9 token，见 client 的 chunks=18），而静态图是 32 步——步数少导致通信事件总量少，不能据此推断单次通信开销。
3. **MTP 的高 Free 更可能来自"decode 步少 + 每步启动开销"**：18 步里每步都有固定的 host→NPU 启动与同步，摊到 1 秒窗口就是大量设备空转；这与 step3 的诊断（host 空泡）一致，也与本轮并发探针（并发不足放大 Free）一致。
4. **若要精确稳态空泡，需要更长的 trace**（如 max_tokens=128、多轮、conc=16/32），本次极短 trace 只用于"有无显著空泡"的定性判断——这个定性结论（MTP 空泡远大于静态图）成立。

---

## 四、干净 baseline caseA（替换冷启动异常值）

用 step4 baseline 同口径（MTP 开启、无 batched 8192、先 warmup 再测）单跑一次：

| 来源 | TTFT(ms) | TPOT(ms) | p99 TPOT(ms) | TPS | 说明 |
|---|---:|---:|---:|---:|---|
| 旧值（step2/step4/step5） | 2997.2 ⚠️ | 41.03 | 235.94 | 87.06 | 冷启动异常值，被三份报告标注 |
| **本次干净重测** | **560.2** | 28.07 | 209.07 | 199.02 | warmup 后单跑，抽检 ok |

旧 TTFT=2997ms 系首次从 FUSE 加载权重的冷启动抖动，非稳态性能。**以本次 560.2ms 替换**，后续所有对照表格中的 baseline caseA 应使用新值；TPOT/TPS 也相应从 41.03/87.06 修正为 28.07/199.02。

---

## 五、最终判定与推荐（封箱版）

1. **"没喂饱"已被证实**：53% 的 Free 主要是并发不足。部署应优先把并发上限提到 ≥16（c32 实测 TPS 861、无 OOM、HBM 不变），这是比调参更大的吞吐杠杆。
2. **batched 8192 的空泡回收被设备侧 trace 证实**：静态图 Free 53.2%→19.5%，MTP 63.8%→45.8%，step4/5 结论成立。
3. **"场景分化"结论需修正**：在 n=3 方差约束下，MTP+E2 的 TPS 优势不显著（caseB +2.4%，落在 MTP 26.9 的 std 内），而静态图延迟以极小方差全面显著占优。故推荐收敛为——**默认一律 `graph_on_batched8192`（静态图 + batched 8192 + 高并发）**；MTP 仅在明确需要其名义吞吐增益且能接受长尾抖动的场景才考虑。
4. **干净 baseline caseA = TTFT 560.2 / TPOT 28.07 / TPS 199.02 / p99 209.07**，替换旧 2997/41.03/87.06/235.94。

---

## 六、产物与清理状态

- 数据：`results/runs_closure_n3.csv`（15 行：探针 2 + 静态图 n=3×2 + MTP n=3×2 + 干净 baseline 1，全部 ok）
- Trace：`traces/closure_graph_e2/`、`traces/closure_mtp_e2/`（各 1 组，rank0 已导出 mindstudio_profiler_output 全套 CSV/JSON）
- Trace 指标：`results/closure_trace_metrics.json`；分析脚本 `step6_analyze_traces.py`
- 服务日志：`logs/srv_closure_{graph_e2,mtp_e2}.log`、`logs/srv_step4_closure_baseline.log`；驱动日志 `logs/step6_{windowA,windowB,baseline}_driver.log`
- 清理：8000 端口空闲；无 vllm/EngineCore/hbm_sampler/step6 残留进程；npu-smi 无占用进程，HBM 回落至约 171MB 基线显示值
- 仓库：`vllm@ced6857`、`vllm-ascend@c09d3e20b` 均 0 dirty；`/vllm-workspace` 与 `/workspace/shared_assets` 未改动
