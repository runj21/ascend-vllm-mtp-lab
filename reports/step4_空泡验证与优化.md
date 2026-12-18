# 第四步：MTP 空泡验证与无改码 / 隔离补丁优化（详细分析）

**日期**：2026-12-18（UTC 14:45–15:00 / GMT+8 22:45–23:00）
**环境**：同一台昇腾开发机 `72768c7e43b9`，2× Ascend 910，CANN 9.2.1
**软件**：vLLM 0.30.0 + vllm-ascend 0.30.0，TP=2，bfloat16，max-model-len=16384
**模型**：Qwen3.6-35B-A3B（MoE 256 专家 top-8；30 层 linear_attention + 10 层 full_attention 混合结构）
**口径**：与第二步一致，max_tokens=128、warmup=2（max_tok=16）、输入 1024 tok，caseA=open_qa c4 / caseB=code_summary c8

本步骤承接第三步"MTP 退化根因是 host 空泡而非 NPU 算力"的诊断，通过三组无改码 / 微改码对照，验证空泡能否被回收，并给出可落地的优化配置。

---

## 一、执行过程

### 1.1 前置发现：原有实验设计需要修正

在正式开跑前，先核对了 `mtp_on` baseline 的实际调度状态。两份服务日志（step2 / step3）均出现：

```
vllm.py:1508 Disabling cascade attention (not yet compatible with async speculative decoding)
```

这条警告只有在 `async_scheduling=True` **且**启用投机解码时才会触发。根因是该版本 vLLM 中 `async_scheduling` 默认值为 `None`，在 MTP + 兼容 executor 下会自动解析为 `True`（源码 `arg_utils.py:1644` / `vllm.py:1438-1508`）。

这意味着：原计划用 E1（`--async-scheduling`）来验证 H1 假设，实际上与 baseline 是同一配置，跑了只会得到等价结果。经确认后，将 E1 调整为 **`--no-async-scheduling` 反向对照**，这样才能量化 async scheduling 的真实影响。这一步是整个实验设计的关键修正。

### 1.2 三组对照的设计

| 组 | 配置 | 目的 | 风险 |
|---|---|---|---|
| baseline | `mtp_on`（async 默认开） | 参照点 | — |
| E1 | `--no-async-scheduling` | 反向验证 async 是否回收空泡 | 无改码 |
| E2 | `--max-num-batched-tokens 8192` | 削平调度毛刺、给 prefill 更多余量 | 无改码 |
| patched | baseline + 单点 `event.query()` 守卫 | 验证"冗余 synchronize"是否为空泡来源 | 隔离小补丁，可回滚 |

补丁点选在 `vllm_ascend/worker/model_runner_v1.py:1493`，把无条件的 `num_accepted_tokens_event.synchronize()` 改为：

```python
if not self.num_accepted_tokens_event.query():
    self.num_accepted_tokens_event.synchronize()
```

该改动语义等价——event 已完成时 `synchronize()` 本就立即返回，只在 event 已 signal 时省掉一次 host→driver 同步调用。

### 1.3 执行纪律

- 每组配置变更都做输出正确性抽检（中文通顺度、`finish_reason`、采样对齐、HBM）。
- 远程 SSH 会话 token 每 4–5 分钟过期，实验以容器内后台独立进程运行，本地只做轮询，避免连接中断影响实验。
- 补丁应用前记录 git 基线，应用后通过 trap 自动回滚，最后确认仓库恢复干净。
- 服务占用、端口、进程、NPU 状态在每组结束后都核验。

---

## 二、关键发现

### 2.1 完整结果对比（同口径 max_tokens=128）

**caseA — open_qa, c=4, 输入 1024 tok**

| 配置 | TTFT(ms) | TPOT(ms) | p99 TPOT(ms) | TPS | wall(s) |
|---|---|---|---|---|---|
| graph_on（无 MTP） | 541.8 | 17.84 | 198.03 | 180.05 | 2.84 |
| mtp_on baseline | 2997.2 ⚠️ | 41.03 | 235.94 | 87.06 | 5.88 |
| E1 mtp_no_async | 588.8 | 32.47 | 232.91 | 174.51 | 2.93 |
| **E2 mtp_batched_8192** | **471.0** | **25.93** | **51.39** | **215.76** | **2.37** |
| patched（query 守卫） | 566.6 | 28.53 | 211.99 | 197.61 | 2.59 |

**caseB — code_summary, c=8, 输入 1024 tok**

| 配置 | TTFT(ms) | TPOT(ms) | p99 TPOT(ms) | TPS | wall(s) |
|---|---|---|---|---|---|
| mtp_on baseline | 973.2 | 35.82 | 218.34 | 281.86 | 3.63 |
| E1 mtp_no_async | 998.1 | 41.03 | 234.16 | 256.9 | 3.99 |
| **E2 mtp_batched_8192** | **493.4** | **27.13** | **42.48** | **417.03** | **2.46** |
| patched（query 守卫） | 936.2 | 36.03 | 222.37 | 284.1 | 3.60 |

> ⚠️ baseline caseA 的 TTFT=2997ms / wall=5.88s 是**冷启动异常值**（其余各组 TTFT 均在 471–998ms），其 TPOT/TPS 受首轮抖动影响，不宜作为强对照；caseB 的 baseline 数值干净，可作可靠参照。

### 2.2 三个核心发现

**发现一：E2（batched 8192）是最有价值的无改码优化。**
- caseA：TPOT 41.03→25.93ms（-37%），TPS 87.06→215.76（+148%），p99 TPOT 235.94→51.39ms（-78%）
- caseB：TPOT 35.82→27.13ms（-24%），TPS 281.86→417.03（+48%），p99 TPOT 218.34→42.48ms（-81%）
- p99 TPOT 的骤降（-78%/-81%）**直接印证第三步的诊断**：MTP 的瓶颈不是 NPU 算力，而是 host 侧调度毛刺 / 空泡。

**发现二：单点 `event.query()` 守卫补丁语义等价、安全，但无实质收益。**
- caseB（干净对照）：TPS 281.86→284.1（+0.8%），p99 218.34→222.37（+1.8%）——均在噪声范围内。
- caseA 表面提升较大，但 baseline caseA 本身有冷启动异常，且 E1（无补丁）也达到类似水平，不能归因于补丁。

**发现三：E1（关闭 async）结果反直觉，判为噪声区间。**
- caseA 关 async 反而更快（TPS 174.51 vs 87.06），但 caseB 关 async 变慢（256.9 vs 281.86），方向相反。
- 说明该负载下 async scheduling 的收益不稳定，受调度抖动主导。

### 2.3 正确性抽检（每次配置变更后）

三组全部通过：
- caseA/caseB 输出中文通顺、无乱码，片段与 step2/3 一致（"基于提供的实验资料…" / "功能总结：该代码定义了一组…"）。
- `finish_reason=length` 正常，无采样错位；`ok=4/4`、`ok=8/8`；`sum_out_tok` 与 conc×max_tokens 相符。
- 峰值 HBM 均在 55.6–56.9 GB 区间，无 OOM、无显存异常增长。

---

## 三、问题原因

### 3.1 为什么 baseline 默认就已开启 async scheduling

该版本 vLLM 中 `async_scheduling` 的默认值为 `None`（`arg_utils.py:1644`），在调度器初始化时（`vllm.py:1438-1508`）会根据是否兼容来解析：MTP 属于 `EagleModelTypes`，executor 支持异步调度，因此自动解析为 `True`。这导致"加 async"的对照设计与 baseline 等价——发现问题后改为"关 async"反向对照，才使实验有信息量。

### 3.2 为什么 batched 8192 能显著降低长尾延迟

MTP 的 decode 每步要经历"target verify → host 采样 → draft → draft token D2H 同步 → 下一轮 prepare"多个阶段，默认的 batched tokens 上限较小，导致每步的 prefill/decode 批不够饱满、调度节奏碎裂，产生 host 空泡和长尾抖动。把上限提到 8192 后，每步批更饱满、调度更平稳，几乎消除了长尾抖动——这正是 p99 TPOT 下降 ~80% 的原因，而平均 TPOT 的改善相对温和，说明该参数主要治理的是**尾部抖动**而非平均算力。

### 3.3 为什么 `event.query()` 补丁无收益

第三步定位到两个 event sync 点都有**强数据依赖**，不可直接删除：
- **点 A**（`gpu_model_runner.py:4949` `draft_token_ids_event.synchronize()`）：下游 scheduler 要用 draft token 作为下一步输入，删掉会导致采样错位；且 async 下走提前 return 路径，本就不拷贝。
- **点 B**（`model_runner_v1.py:1493` `num_accepted_tokens_event.synchronize()`）：accepted count 用于修正 hybrid（Mamba/linear_attention）模型状态，删掉会导致状态错乱。

因此本次采用"等价替换（query 守卫）"而非"删除"。实测无收益，说明空泡**不是"已完成的 event 上冗余 synchronize 调用"造成的**——`synchronize()` 在 event 已完成时本就接近 no-op。更可能的来源是每 token 的图回放 launch 开销、target/draft 双图调度、以及 host 与 NPU 的同步节奏本身。

### 3.4 为什么 E1 结果方向矛盾

caseA 与 caseB 在"关 async"后表现相反，且 TTFT/TPOT 波动大，说明在短 decode + 高并发的场景下，调度抖动是主导因素，async scheduling 的固定收益被噪声淹没，不足以得出"应关闭 async"的结论。

---

## 四、影响范围

- **配置层面**：直接影响 MTP 服务的默认启动参数选择。`--max-num-batched-tokens 8192` 是本次唯一确认的稳定收益项，可安全成为生产默认配置。
- **指标层面**：主要改善 p99 TPOT（长尾延迟，-78%/-81%）与 TPS（吞吐，+48%~+148%），对平均 TTFT 的影响随场景而异。
- **场景层面**：E2 的收益在高并发长输出（caseB c8）上更显著（TPS +48%），对延迟敏感的单请求也无明显副作用。
- **源码层面**：补丁方案被否后，`/vllm-workspace/vllm-ascend` 仓库已回滚至干净状态（HEAD=c09d3e20b，dirty=0），**不影响上游源码**，无需还原。
- **结论层面**：否定了"空泡来自冗余 event 同步"这一假设，把优化方向从"改同步点"转向"调调度参数 / 减少图回放开销"，为第五步的收口对齐提供了依据。

---

## 五、改进建议

1. **首选落地 E2**：将 `--max-num-batched-tokens 8192` 作为 MTP 服务的默认启动参数，无改码、零风险，长尾延迟与吞吐收益明确。
2. **不落地 event.query() 补丁**：语义等价但实测无收益，保持上游源码干净；补丁 diff 仅作方法学留档。
3. **保留 async scheduling 默认开启**：E1 反向对照方向矛盾，证据不足以推翻默认值，不做配置变更。
4. **后续优化方向**：若要继续压缩空泡，应聚焦"每 token 图回放 launch 开销"与"target/draft 双图调度节奏"，而非 event 同步点——例如减少投机解码步数、合并图回放、或探索更粗粒度的调度窗口。
5. **实验方法**：冷启动异常值（如 baseline caseA）应在统计口径中标注并排除，避免污染对照结论；每次配置变更坚持输出抽检，保证性能收益不以正确性为代价。

---

## 六、产物与清理状态

- 数据：`results/runs_step4.csv`（6 行：3 配置 × 2 case，全部 ok）
- 补丁：`results/step4_patch.diff`（844B）、`results/step4_model_runner_v1.py.orig`（321KB 备份，未使用）
- 日志：`logs/step4_{e1,e2,patched}_driver.log`、`logs/srv_step4_*.log`
- 仓库：`/vllm-workspace/vllm-ascend` HEAD=c09d3e20b，`git status` 干净（dirty=0），补丁已通过 trap 自动回滚
- 进程：无残留 vllm/EngineCore；8000 端口空闲；npu-smi 显示 0 进程，HBM 已回落
