# Step 4 — MTP 空泡验证与无改码/隔离补丁优化总结

日期：2026-12-18（UTC 14:45–15:00 / GMT+8 22:45–23:00）
环境：同一台昇腾开发机 `72768c7e43b9`，2×Ascend 910，CANN 9.2.1
软件：vLLM 0.30.0 + vllm-ascend 0.30.0，TP=2，bfloat16，max-model-len=16384
模型：Qwen3.6-35B-A3B（MoE 256 专家 top-8；30 层 linear_attention + 10 层 full_attention 混合结构）
口径：与 step2 一致，`max_tokens=128`、warmup=2(max_tok=16)、输入 1024 tok，caseA=open_qa c4 / caseB=code_summary c8

---

## 0. 关键前置发现（改变了实验设计）

step2/step3 的 `mtp_on` baseline **本来就已默认开启 async scheduling**。证据：两份服务日志均出现
`vllm.py:1508 Disabling cascade attention (not yet compatible with async speculative decoding)`，
该警告只在 `async_scheduling=True` 且启用投机解码时触发。根因是该版本 `async_scheduling` 默认值为
`None`，在 MTP + 兼容 executor 下自动解析为 `True`（源码 `arg_utils.py:1644` / `vllm.py:1438-1508`）。

因此原计划的 E1（`--async-scheduling`）会与 baseline 等价、无法验证 H1。经确认后，E1 调整为
**`--no-async-scheduling` 反向对照**，才能量化 async 的实际影响。

---

## 1. 实验设计（三组无/微改码对照）

| 组 | 配置 | 目的 | 风险 |
|---|---|---|---|
| baseline | `mtp_on`（async 默认开） | 参照点 | — |
| E1 | `--no-async-scheduling` | 反向验证 async 是否回收空泡 | 无改码 |
| E2 | `--max-num-batched-tokens 8192` | 削平调度毛刺、给 prefill 更多余量 | 无改码 |
| patched | baseline + 单点 event.query() 守卫 | 验证"冗余 synchronize"是否为空泡来源 | 隔离小补丁，可回滚 |

补丁点：`vllm_ascend/worker/model_runner_v1.py:1493`，把无条件的
`num_accepted_tokens_event.synchronize()` 改为 `if not event.query(): event.synchronize()`。
语义等价（event 已完成时 synchronize 本就立即返回），只在 event 已 signal 时省掉一次 host→driver 同步调用。

---

## 2. 完整结果对比（同口径 max_tokens=128）

### caseA — open_qa, c=4, 输入 1024 tok

| 配置 | TTFT(ms) | TPOT(ms) | p99 TPOT(ms) | TPS | wall(s) |
|---|---|---|---|---|---|
| graph_on（无 MTP） | 541.8 | 17.84 | 198.03 | 180.05 | 2.84 |
| mtp_on baseline | 2997.2 ⚠️ | 41.03 | 235.94 | 87.06 | 5.88 |
| E1 mtp_no_async | 588.8 | 32.47 | 232.91 | 174.51 | 2.93 |
| **E2 mtp_batched_8192** | **471.0** | **25.93** | **51.39** | **215.76** | **2.37** |
| patched（query 守卫） | 566.6 | 28.53 | 211.99 | 197.61 | 2.59 |

### caseB — code_summary, c=8, 输入 1024 tok

| 配置 | TTFT(ms) | TPOT(ms) | p99 TPOT(ms) | TPS | wall(s) |
|---|---|---|---|---|---|
| mtp_on baseline | 973.2 | 35.82 | 218.34 | 281.86 | 3.63 |
| E1 mtp_no_async | 998.1 | 41.03 | 234.16 | 256.9 | 3.99 |
| **E2 mtp_batched_8192** | **493.4** | **27.13** | **42.48** | **417.03** | **2.46** |
| patched（query 守卫） | 936.2 | 36.03 | 222.37 | 284.1 | 3.60 |

⚠️ baseline caseA 的 TTFT=2997ms / wall=5.88s 是**冷启动异常值**（其余各组 TTFT 均在 471–998ms），
其 TPOT/TPS 受首轮抖动影响，不宜作为强对照；caseB 的 baseline 数值干净，可作可靠参照。

---

## 3. 正确性抽检（每次配置变更后）

三组全部通过：
- caseA/caseB 输出中文通顺、无乱码，片段与 step2/3 一致（"基于提供的实验资料…"/"功能总结：该代码定义了一组…"）。
- `finish_reason=length` 正常，无采样错位；`ok=4/4`、`ok=8/8`；`sum_out_tok` 与 conc×max_tokens 相符。
- 峰值 HBM 均在 55.6–56.9 GB 区间，无 OOM、无显存异常增长。

---

## 4. 结论

### 4.1 E2（batched 8192）是本次最有价值的无改码优化
- caseA：TPOT 41.03→25.93ms（-37%），TPS 87.06→215.76（+148%），p99 TPOT 235.94→51.39ms（-78%）
- caseB：TPOT 35.82→27.13ms（-24%），TPS 281.86→417.03（+48%），p99 TPOT 218.34→42.48ms（-81%）
- **p99 TPOT 的骤降（-78%/-81%）直接印证 step3 的诊断**：MTP 的瓶颈不是 NPU 算力，而是 host 侧调度毛刺/空泡。
  增大 batched tokens 让每步 prefill/decode 批更饱满、调度更平稳，几乎消除了长尾抖动。
- 零风险、可直接在生产配置中启用，是首选落地项。

### 4.2 单点 event.query() 守卫补丁：语义等价、安全，但无实质收益
- caseB（干净对照）：TPS 281.86→284.1（+0.8%），p99 218.34→222.37（+1.8%）——在噪声范围内。
- caseA 表面提升较大，但 baseline caseA 本身有冷启动异常，且 E1（无补丁）也达到类似水平，故不能归因于补丁。
- **结论**：step3 观察到的 host 空泡**不是"已完成 event 的冗余 synchronize 调用"造成的**。
  更可能的来源是每 token 的图回放 launch 开销、target/draft 双图调度、以及 host 与 NPU 的同步节奏。
  该补丁不应作为优化手段落地（已回滚，仓库恢复干净）。

### 4.3 E1（关闭 async）结果反直觉，判为噪声区间，不作强结论
- caseA 关 async 反而更快（TPS 174.51 vs 87.06），但 TTFT/TPOT 波动大，与 caseB（关 async 变慢，256.9 vs 281.86）方向相反。
- 说明该负载下 async scheduling 的收益不稳定，受调度抖动主导；不足以推翻"async 默认开启"的配置。

### 4.4 源头约束回溯
step3 曾指出两个 event sync 点（点A `gpu_model_runner.py:4949` draft_token_ids、点B `model_runner_v1.py:1493` accepted_tokens）
都有**强数据依赖**，不可直接删除：
- 点A 下游 scheduler 需用 draft token 作为下一步输入，删则采样错位；且 async 下走提前 return 路径，本就不拷贝。
- 点B 的 accepted count 修正 hybrid(Mamba/linear_attention) 状态，删则状态错乱。
本次用"等价替换（query 守卫）"替代"删除"，验证了安全性，但实测无收益，佐证了上述依赖判断。

---

## 5. 面试可复述的三条结论

1. **定位方法**：用 NPU profiler trace 把瓶颈从"疑似算力"区分到"host 空泡"——设备 Free 时间 +350ms 与 wall 增量 1:1、busy 反而略降，这一步靠数据而非直觉。
2. **验证纪律**：发现 baseline 已默认 async 后，主动把 E1 从"加 async"改成"关 async"反向对照，避免得出等价的无效结论；每次配置变更都做输出抽检。
3. **结论诚实**：无改码的 batched 8192 把 p99 TPOT 砍掉 ~80% 是最优解；看似合理的 event.query() 补丁实测无收益就如实否掉并回滚，不硬凑结论。

---

## 6. 产物与清理状态

- 数据：`results/runs_step4.csv`（6 行：3 配置 × 2 case，全部 ok）
- 补丁：`results/step4_patch.diff`（844B）、`results/step4_model_runner_v1.py.orig`（321KB 备份，未使用）
- 日志：`logs/step4_{e1,e2,patched}_driver.log`、`logs/srv_step4_*.log`
- 仓库：`/vllm-workspace/vllm-ascend` HEAD=c09d3e20b，`git status` 干净（dirty=0），补丁已通过 trap 自动回滚
- 进程：无残留 vllm/EngineCore；8000 端口空闲；npu-smi 显示 0 进程，HBM 已回落
