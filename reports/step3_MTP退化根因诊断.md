# 第三步：mtp_on 相对 graph_on 退化根因定位（Trace + 源码路径核对）

## 0. 结论速览

- **主因指向**：**采样/回传同步 + 每步 host 调度开销（逻辑上的“图断链”）**。MTP 每 decode step 拆成「target verify FULL graph → host 采样/拒绝 → draft FULL graph → draft token D2H 同步 → 下一轮 prepare（混合模型 accepted token event 同步）」，device 侧计算量没有增加（甚至略降），但 host 空泡显著增加，几乎 1:1 对应端到端变慢。
- **Draft 过重是次要放大因素**：MTP draft 层是一个完整 full-attention + 256 专家 top-8 MoE + shared expert + fc + 248k vocab LM head 的解码层，每步 kernel 数比 target 单步多约 17~20%；但因接受长度 1.88~1.95，按输出 token 归一后 device busy 反而略降。
- **Rejection 采样算子本身不是瓶颈**：trace 中 `rejection_greedy_sample_spec_len_1_triton` 仅 18 次、合计 0.14 ms；代价在它前后的 host 同步/拷贝/发射，而不是拒绝采样 kernel 计算。
- **不是图捕获失败/EAGER 回退**：两组 `enforce_eager=False`、`Mode=FULL_AND_PIECEWISE`；decode 均命中 FULL graph，prefill 均为 NONE runtime mode；draft 也被包进 `ACLGraphWrapper(runtime_mode=FULL, use_eagle=True)`。
- **下一步值得做 1 个小补丁/开关验证**：优先验证「消除/异步化每步 draft token D2H 与 hybrid accepted-token 同步」（例如 `--async-scheduling` 或小补丁跳过/延后 `draft_token_ids_event.synchronize()` / `num_accepted_tokens_event.synchronize()`），预期可回收大部分 ~340 ms host 空泡。

---

## 1. 用例选择与执行方式

从第二步 `runs.csv` 选 2 个对比度最高的用例；为控制 trace 大小，第三步统一用 `max_tokens=32` 极短 decode（端到端耗时/TPS 与 128-token 的第二步数值不可直接混比，但两组同条件可比）：

| 用例 | 数据集 | conc | in_tok | 选型理由（基于第二步 runs.csv） |
|---|---|---:|---:|---|
| caseA | open_qa | 4 | 1024 | 第二步 mtp_on 相对 graph_on 退化最明显：TPOT +130.0%（17.84→41.03 ms），TPS -51.6%（180.05→87.06） |
| caseB | code_summary | 8 | 1024 | 第二步 mtp_on 绝对 TPS 最高（281.86）；但注意第二步未跑 graph_on code_summary c8，第三步补了 matched graph_on 对照 |

服务配置与第二步一致：TP=2，bf16，max_model_len=16384，gpu_memory_utilization=0.85，默认 chunked prefill，`--cudagraph-metrics`，`--profiler-config`（torch / NPU profiler，ignore_frontend=true，with_stack=false），`temperature=0`，`enable_thinking=false`，每请求唯一前缀 nonce。Trace 抓取：warmup 2 次（不抓）→ `/start_profile` → 1 个 batch（conc 个请求，max_tokens=32）→ `/stop_profile`；rank0 用 `msprof --export=on` 离线导出。

> 说明：第三步 matched 结果显示 caseB 下 graph_on 仍比 mtp_on 快（见下表），第二步“收益最好”是跨 dataset/缺少 matched baseline 造成的表象；在 128-token 的第二步 open_qa c8 上 mtp_on TPS 确实略高（274.84 vs 256.79，+7.0%），但 TPOT/单步延迟仍更差，说明长 decode 只能摊薄部分固定 host 开销。

---

## 2. 端到端、接受长度与图/Eager 统计（已从日志/Trace 证实）

### 2.1 端到端指标（step3_profile_client，max_tokens=32）

| case | config | conc | wall(s) | TTFT(ms) | 单请求均值(ms) | decode≈ms/tok | TPS | chunks/req | 相对变化 |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| caseA | graph_on | 4 | 1.766 | 749.6 | 1719.0 | 31.27 | 72.47 | 32,32,32,32 | baseline |
| caseA | mtp_on | 4 | 2.030 | 905.8 | 1937.7 | 33.29 | 63.04 | 17,17,17,18 | wall +14.9%, TTFT +20.8%, TPS -13.0% |
| caseB | graph_on | 8 | 2.840 | 1295.8 | 2769.3 | 47.53 | 90.15 | 32×8 | baseline |
| caseB | mtp_on | 8 | 3.179 | 1448.1 | 3067.2 | 52.23 | 80.52 | 19,20,20,19,19,20,19,19 | wall +11.9%, TTFT +11.7%, TPS -10.7% |

- `decode≈ms/tok = (单请求均值 latency - TTFT) / (32 - 1)`；MTP 的流式 chunk 含多 token（chunks 17~20 对应 32 tokens），不能直接用 chunk 间隔当 per-token TPOT。
- **接受长度（服务日志 SpecDecoding metrics）**：
  - caseA 窗口（09:21:24）：Mean acceptance length **1.95**，Accepted 19 / Drafted 20，Draft acceptance **95.0%**。
  - caseB 窗口（09:21:34）：Mean acceptance length **1.88**，Accepted 84 / Drafted 96，Draft acceptance **87.5%**。
  - 与 chunks 数一致：32 tokens 在 ~17~20 个 step 内完成，平均每 step 约 1.7~1.9 token。
- graph_on 无 SpecDecoding 指标（未开启投机解码）。

### 2.2 实际走图/Eager 统计（服务日志核对）

| 项目 | graph_on | mtp_on |
|---|---|---|
| enforce_eager | False | False |
| CUDAGraph Mode / Capture sizes | FULL_AND_PIECEWISE；1..256 | FULL_AND_PIECEWISE；1..512 |
| prefill 实际 runtime mode | NONE（1051~1058 tokens，eager/piecewise 未按 FULL 走） | NONE（1052~1061 tokens） |
| decode 实际 runtime mode | FULL（caseA 4 tokens FULL 25+2+1+1；caseB warmup 1 token FULL 31，caseB decode 统计窗口未在停机前 flush） | FULL（caseA 2 tokens FULL 18；caseB 8 tokens FULL 12、6/8 padded 2、4 tokens 2、2 tokens 23） |
| draft 模型 | 无 | 日志明确：`Wrapping draft model with ACLGraphWrapper: runtime_mode=FULL, use_eagle=True, enable_enpu=False` |
| 其他日志 | — | 警告 `max_num_scheduled_tokens is set to 2048 ... suboptimal`；警告 `no KV cache group could be identified as the draft model's`（MTP 共享 target KV/cache 组，非启动失败） |
| 停机日志 | EngineDeadError 出现在 SIGTERM shutdown 阶段（非运行期故障） | 同左 |

结论：**没有 EAGER fallback，也没有 draft 退化为 eager**；prefill 在两组都走 NONE。所谓“图断链”不是 capture 失败，而是 MTP 每步需要 target FULL graph 与 draft FULL graph 两次回放，中间夹着 host 侧采样、拒绝、D2H 同步与下一轮 prepare。

---

## 3. Trace 证据（rank0，已证实）

完整数据见 [step3_trace_metrics.md](file:///workspace/ascend_lab/results/step3_trace_metrics.md) / `step3_trace_metrics.json`。

### 3.1 Host 空泡/等待占比与设备忙碌

设备时间线（trace JSON 中 device 线程 `Free / Computing / Communication` 切片）：

| case | config | 设备 Free(ms) | Computing(ms) | Communication(ms) | **Free 占比** | task_time idle 占比 | wall(ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| caseA | graph_on | 934.4 | 696.3 | 125.6 | **53.2%** | 51.8% | 1766 |
| caseA | mtp_on | 1288.7 | 614.8 | 115.1 | **63.8%** | 61.8% | 2030 |
| caseB | graph_on | 1591.3 | 1053.2 | 184.5 | **56.2%** | 55.8% | 2840 |
| caseB | mtp_on | 1947.8 | 1029.0 | 192.6 | **61.5%** | 60.3% | 3179 |

- caseA：Free +354.3 ms，设备 busy（Computing+Comm）反而 -92.0 ms，wall +264 ms（≈ +354 - 92）。
- caseB：Free +356.5 ms，设备 busy -16.1 ms，wall +339 ms（≈ +356 - 16）。
- **即 MTP 的端到端退化几乎完全由 host 空泡/等待增加解释，不是 NPU 算力变慢。**

### 3.2 Host 同步 / 发射开销

| case | config | launch 次数/时间 | syncEvent 次数/时间 | syncStream 次数/时间 | mdlRIExecuteAsync 次数/时间 | launch 每输出 token | syncEvent 每输出 token |
|---|---|---|---:|---:|---:|---:|---:|
| caseA | graph_on | 10996 / 122.9ms | 74 / 194.0ms | 32 / 13.5ms | 32 / 75.8ms | 85.9 | 0.578 |
| caseA | mtp_on | 14350 / 147.3ms | 109 / 167.1ms | 18 / 0.2ms | 36 / 90.2ms | 112.1 (+30.5%) | 0.852 (+47%) |
| caseB | graph_on | 19795 / 189.3ms | 82 / 254.0ms | 32 / 63.5ms | 32 / 61.2ms | 77.3 | 0.320 |
| caseB | mtp_on | 25957 / 274.3ms | 134 / 259.5ms | 19 / 0.9ms | 38 / 68.2ms | 101.4 (+31.1%) | 0.523 (+63%) |

- `aclmdlRIExecuteAsync` 次数 32 → 36/38，符合「每 decode step target verify 一次 + draft 一次」的双图回放；`aclrtSynchronizeEvent` 每 step 从约 2.4~2.6 次升到 6.6~8.1 次（按 chunks 估算 step 数）。
- `aclrtLaunchKernelWithHostArgs` 次数 +30%，host 侧发射总时间 caseA +19.9%、caseB +44.9%。

### 3.3 Top-10 算子与热点差异

两组共同热点（caseA，按 Task Duration 汇总）：
- `allreduceAicpuKernel`（TP all-reduce）：graph 453.6ms / 2916 次；mtp 295.5ms / 1848 次（占比 35.4%→28.5%）。
- `aclnnGroupedMatmulV5`（MoE grouped GEMM）：graph 209.0ms / 2880 次；mtp 183.2ms / 1804 次（16.3%→17.7%）。
- `aclnnMatmul_MatMulCommon_MatMulV2`：graph 119.2ms / 9596 次；mtp 91.0ms / 5974 次。
- `ChunkGatedDeltaRuleFwd`（GDN prefill）：两组完全一致 43.8ms / 120 次（同 prompt prefill）。
- `RecurrentGatedDeltaRule`（GDN decode）：graph 25.5ms / 1050 次；mtp 18.8ms / 630 次（decode step 减少）。
- MoE 相关：`MoeInitRoutingV3` 33.8→27.1ms；`MoeGatingTopK` 13.5→11.0ms；`AddRmsNormBias` 21.2→18.8ms。
- **MTP 额外算子（只在 mtp 显著出现）**：`aclnnInplaceIndexCopy_ScatterUpdate` 0→14.39ms/180 次（caseB 达 34.04ms/420 次）；`aclnnIndexSelect_GatherV3` 0→6.08ms/702 次；`aclnnArgMax` 1.09→2.00ms/36→65 次；`aclnnIndex` 5.25→8.14ms/434→626 次。
- `rejection_greedy_sample_spec_len_1_triton` 仅 18 次 / 0.14ms（device/host 时间均可忽略）。

按 step 归一（用 chunks 估算 engine step 数，graphA≈31、mtpA≈16.5）：
- GroupedMatmul 每 step ≈92.9 → 109.3 次（+17.6%）；Matmul ≈309.5 → 362.1（+17.0%）；allreduce ≈94.1 → 112.0（+19.0%）；MoeGatingTopK ≈46.5 → 54.7（+17.6%）。
- 但按输出 token 归一后，device busy 反而下降（见 3.1）；说明 draft/verify 额外算力被“每步产出 ~1.9 token”抵消，真正的代价是每步额外的 host 编排/同步。

分类占比（按算子名关键字归类，趋势参考）：
- caseA：TP 通信 45.6%→40.6%，MoE 20.9%→22.2%，Attention/GDN 9.9%→10.0%，Sampler/Index/Scatter **0.9%→4.3%**。
- caseB：TP 通信 40.0%→35.5%，MoE 23.9%→24.7%，Attention/GDN 12.1%→11.8%，Sampler/Index/Scatter **0.9%→5.7%**。

---

## 4. 源码路径核对（vllm-ascend / vllm）

> 本次未修改 `/vllm-workspace` 源码，无需 diff/恢复。

| 环节 | 位置 | 与退化的关系 |
|---|---|---|
| MTP draft 模型结构 | `/vllm-workspace/vllm/vllm/model_executor/models/qwen3_5_mtp.py:67,147,217,289,303,326`（`Qwen3_5MultiTokenPredictor` / `Qwen3_5MTP` / `Qwen3_5MoeMTP`） | 每步 draft 是一个 full-attention decoder layer + 256 专家 top-8 MoE + shared expert + `fc(2H→H)` + 248k vocab LM head；模型权重含 19 个 `mtp.*` 张量（含 `mtp.layers.0.mlp.experts.gate_up_proj/down_proj`、`shared_expert`、`self_attn`、`fc`）。这是每步 kernel/launch 增多的来源。 |
| MTP 方法映射 | `/vllm-workspace/vllm-ascend/vllm_ascend/spec_decode/__init__.py:41-70` | `method=="mtp"` → `AscendEagleProposer`（EAGLE 系合并路径）。 |
| draft 图封装 | `/vllm-workspace/vllm-ascend/vllm_ascend/spec_decode/llm_base_proposer.py:640-651`；`_propose` 1010；`_run_merged_draft` 1451；`_sample_draft_from_logits` 1397；K=1 early exit 1634 | draft 被包成 `ACLGraphWrapper(runtime_mode=FULL, use_eagle=True)`；每步 draft graph 回放 + draft logits/argmax（或采样）再返回 draft token ids。 |
| ACLGraph 回放同步 | `/vllm-workspace/vllm-ascend/vllm_ascend/compilation/acl_graph.py:66,156,293-300` | target FULL graph（非 draft eagle）回放前会 `torch.npu.current_stream().synchronize()`（line 296）；draft eagle 跳过该 sync（line 293-295），但 target 与 draft 两次 replay 仍是串行 host 调用。 |
| 每步 target verify + 采样/拒绝 + draft 提议 | `/vllm-workspace/vllm-ascend/vllm_ascend/worker/model_runner_v1.py:2763`（`sample_tokens`），2819（`sampling_done_event.record`），2827-2900（`propose_draft_token_ids` 调用），2987（`AscendRejectionSampler`），3009（`_bookkeeping_sync`） | 每步顺序：target forward（FULL graph）→ rejection sampler → bookkeeping/CPU 回传 → draft propose（FULL graph）→ 下一轮 prepare；中间没有与 device 重叠，形成 host 空泡。 |
| draft token D2H 同步 | `/vllm-workspace/vllm-ascend/vllm_ascend/worker/model_runner_v1.py:2161`（`_copy_draft_token_ids_to_cpu`，side stream + event）；`/vllm-workspace/vllm/vllm/v1/worker/gpu_model_runner.py:4898,4941,4949`（`take_draft_token_ids` → `draft_token_ids_event.synchronize()`） | 非 async scheduling 下，每步 scheduler 取 draft token ids 都要等待 D2H event，并 `.tolist()` 回 CPU；这是 graph_on 没有的额外 host 同步。 |
| 混合模型 accepted-token 同步 | `/vllm-workspace/vllm-ascend/vllm_ascend/worker/model_runner_v1.py:4608`（`need_accepted_tokens = kv_cache_config.has_mamba_layers`），997-1034（`_update_states_after_model_execute` + `num_accepted_tokens_event.record`），1492-1495（`num_accepted_tokens_event.synchronize()`） | Qwen3.6-35B-A3B 文本层为 30 层 `linear_attention` + 10 层 `full_attention`（混合/Mamba 类缓存）；开启 MTP 后每步 prepare_inputs 都要同步 accepted token event 并修正 GDN/mamba 状态，这是 graph_on 没有的额外每步同步。 |
| 拒绝采样实现 | `/vllm-workspace/vllm-ascend/vllm_ascend/sample/rejection_sampler.py:513`（`rejection_greedy_sample_with_triton`）、798（pytorch fallback） | greedy 下走 Triton kernel；trace 证实 kernel 本身 ~0.14ms，可忽略；同步与 host 编排才是主要成本。 |
| 调度上限告警 | `/vllm-workspace/vllm/vllm/config/scheduler.py:42,49`（默认 `max_num_batched_tokens=2048`）；`/vllm-workspace/vllm/vllm/config/vllm.py:2127-2138`（警告）；`/vllm-workspace/vllm/vllm/config/speculative.py:1853-1894`（MTP 非并行额外 draft slots=0） | 日志 `max_num_scheduled_tokens is set to 2048` 来源于默认 2048；对 c4/c8 1024 输入，prefill 组批/调度余量偏小，可能放大 host 调度开销；需后续调参验证。 |
| 模型配置事实 | `/workspace/shared_assets/models/Qwen/Qwen3.6-35B-A3B/config.json` | text_config: 40 层（30 linear_attention + 10 full_attention）、hidden 2048、256 experts top-8、moe_intermediate 512、vocab 248320、mtp_num_hidden_layers=1。 |

---

## 5. 根因假设清单（区分已证实 vs 待验证）

### 5.1 已从日志/Trace 证实

1. **Host 空泡/等待是主因**：设备 Free 占比 +10.6pp（caseA）/ +5.3pp（caseB），Free 绝对增加 +354/+356 ms，与 wall 增加 +264/+339 ms 基本对应；设备 busy 未增加（-92/-16 ms）。
2. **每步 host 同步/发射显著增加**：launch 每输出 token +30%；`aclrtSynchronizeEvent` 次数 +47%/+63%；`aclmdlRIExecuteAsync` 32→36/38（双图回放）；源码确认 `draft_token_ids_event.synchronize()`（每步）与 `num_accepted_tokens_event.synchronize()`（hybrid mamba 层每步）存在。
3. **图模式正常，不是 EAGER fallback**：两组 `enforce_eager=False`、`FULL_AND_PIECEWISE`；target decode FULL、draft FULL；prefill 两组都 NONE。
4. **Rejection 采样 kernel 本身不重**：`rejection_greedy_sample_spec_len_1_triton` 18 次合计 0.14ms；额外 `ScatterUpdate/IndexSelect/ArgMax` 等算子合计占 4.3%~5.7%（caseA 44.97ms，caseB 91.56ms），属于 MTP 采样/状态更新的附带开销，不是第一主因。
5. **Draft 层偏重但按 token 不增加 device busy**：每 step kernel 数 +17~20%，但接受长度 1.88~1.95 使每输出 token 的 device busy 略降；draft 主要通过“多一次图回放 + 更多 launch/sync”放大 host 空泡。
6. **调度告警真实存在**：`max_num_scheduled_tokens=2048`（默认 2048 导致 warning）；但对 c4/c8 1024 的具体影响尚未做对照实验。

### 5.2 待验证假设（下一步实验）

- **H1（最高优先，采样同步）**：启用 `--async-scheduling` 或小补丁延后/去掉每步 `draft_token_ids_event.synchronize()` / `num_accepted_tokens_event.synchronize()`，可回收大部分 ~340 ms host 空泡，使 MTP TPOT/TPS 回到接近或优于 graph_on。
  - 验证：同一 caseA/caseB，同 max_tokens=32 抓 trace，对比 Free 占比、syncEvent 次数、wall/TPS。
- **H2（采样同步，hybrid 特化）**：`need_accepted_tokens=has_mamba_layers` 使 Qwen3.6 的 30 层 linear_attention 在 MTP 下每步同步 accepted token；可测试 `mamba_cache_mode=align` 的 fused postprocess 路径或把同步挪出关键路径是否能降低空泡（注意当前 align 仍 record event + prepare_inputs synchronize）。
- **H3（调度开销）**：把 `--max-num-batched-tokens` 从默认 2048 提到 8192（消除 warning 并给 prefill/混合批次更多余量），观察 caseB conc=8 及 mixed 批次是否改善；这是纯参数验证，无需改源码。
- **H4（Draft/图断链优化）**：尝试合并/重叠 target verify 与 draft graph 的执行，或调整 draft graph 的 update/replay 顺序（如 `enable_enpu`/super_kernel 等），降低每步 2 次 `aclmdlRIExecuteAsync` 与 launch 次数；需要确认 Ascend 上 correctness。
- **H5（Draft 轻量化）**：若允许改 draft 精度/结构（例如 draft head 精简、减少 vocab logits 开销），可降低每 step draft 计算；当前模型 MTP 层是完整 MoE 层，收益上限受 acceptance 与 host 开销共同限制。

---

## 6. 产物与清理确认

- Trace：`/workspace/ascend_lab/traces/step3_graph/{caseA_openqa_c4_1024,caseB_codesum_c8_1024}/`、`/workspace/ascend_lab/traces/step3_mtp/{caseA_openqa_c4_1024,caseB_codesum_c8_1024}/`（rank0 已导出 `mindstudio_profiler_output/op_summary*.csv / task_time*.csv / api_statistic*.csv / msprof_*.json`，rank1 保留原始采集）。
- 客户端结果：`/workspace/ascend_lab/results/step3_{graph,mtp}_case{A,B}.json`；服务日志：`/workspace/ascend_lab/logs/srv_step3_{graph,mtp}_on.log`。
- 汇总：[step3_trace_metrics.md](file:///workspace/ascend_lab/results/step3_trace_metrics.md)。
- 清理：8000 端口已释放，无 vllm/EngineCore/hbm_sampler 残留进程；npu-smi 无占用进程，HBM 回落至约 3165/2896 MB 基线。总服务占用约 9~10 分钟（≤15~20 分钟约束）。
- `/workspace/shared_assets` 与 `/vllm-workspace` 源码均未修改。
