# 第三步 Trace 指标汇总（rank0）

| case | config | conc | wall(s) | TTFT(ms) | 单请求均值(ms) | decode ms/tok | TPS | 设备 Free 占比 | task_time idle 占比 | launch 次数 | syncEvent 次数 | mdlRIExecute 次数 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| caseA | graph_on | 4 | 1.766 | 749.6 | 1719.0 | 31.27 | 72.47 | 53.2% | 51.8% | 10996 | 74 | 32 |
| caseB | graph_on | 8 | 2.84 | 1295.8 | 2769.3 | 47.53 | 90.15 | 56.2% | 55.8% | 19795 | 82 | 32 |
| caseA | mtp_on | 4 | 2.03 | 905.8 | 1937.7 | 33.29 | 63.04 | 63.8% | 61.8% | 14350 | 109 | 36 |
| caseB | mtp_on | 8 | 3.179 | 1448.1 | 3067.2 | 52.23 | 80.52 | 61.5% | 60.3% | 25957 | 134 | 38 |

## graph_on_caseA (open_qa, conc=4, in=1024)

- 端到端：wall=1.766s, TTFT=749.6ms, 单请求均值=1719.0ms, decode≈31.27ms/tok, TPS=72.47, out_tok=128, chunks=[32, 32, 32, 32]
- 设备时间线：Free=934.4ms, Computing=696.3ms, Communication=125.6ms, Free占比=53.2%
- 主机 API：launch=10996次/122.9ms, aclrtSynchronizeEvent=74次/194.0ms, aclrtSynchronizeStreamWithTimeout=32次/13.5ms, aclmdlRIExecuteAsync=32次/75.8ms
- 每输出 token：launch=85.91次, syncEvent=0.578次
- Top-10 算子（按 Task Duration 汇总）：

| rank | op | count | sum(ms) | avg(us) |
|---:|---|---:|---:|---:|
| 1 | allreduceAicpuKernel | 2916 | 453.56 | 155.5 |
| 2 | aclnnGroupedMatmulV5_GroupedMatmul_GroupedMatmul | 2880 | 208.97 | 72.6 |
| 3 | aclnnMatmul_MatMulCommon_MatMulV2 | 9596 | 119.15 | 12.4 |
| 4 | aclnnChunkGatedDeltaRuleFwd_ChunkGatedDeltaRuleFwd_ChunkGatedDeltaRuleFwd | 120 | 43.81 | 365.1 |
| 5 | aclnnMoeInitRoutingV3_MoeInitRoutingV3_MoeInitRoutingV3 | 1440 | 33.75 | 23.4 |
| 6 | aclnnForeachAddListV2_ForeachAddListV2_ForeachAddList | 1440 | 26.63 | 18.5 |
| 7 | aclnnRecurrentGatedDeltaRule_RecurrentGatedDeltaRule_RecurrentGatedDeltaRule | 1050 | 25.47 | 24.3 |
| 8 | AddRmsNormBias | 2880 | 21.23 | 7.4 |
| 9 | aclnnInplaceCopy_TransposeAiCore_Transpose | 993 | 20.93 | 21.1 |
| 10 | CausalConv1d | 1170 | 20.00 | 17.1 |

- 分类占比：
  - TP 通信/AllReduce: 584.53ms, count=5904, share=45.6%
  - 其他: 291.12ms, count=40970, share=22.7%
  - MoE/专家: 267.08ms, count=7200, share=20.9%
  - Attention/GDN: 126.91ms, count=4620, share=9.9%
  - Sampler/Index/Scatter(含MTP额外): 11.18ms, count=1906, share=0.9%

## graph_on_caseB (code_summary, conc=8, in=1024)

- 端到端：wall=2.84s, TTFT=1295.8ms, 单请求均值=2769.3ms, decode≈47.53ms/tok, TPS=90.15, out_tok=256, chunks=[32, 32, 32, 32, 32, 32, 32, 32]
- 设备时间线：Free=1591.3ms, Computing=1053.2ms, Communication=184.5ms, Free占比=56.2%
- 主机 API：launch=19795次/189.3ms, aclrtSynchronizeEvent=82次/254.0ms, aclrtSynchronizeStreamWithTimeout=32次/63.5ms, aclmdlRIExecuteAsync=32次/61.2ms
- 每输出 token：launch=77.32次, syncEvent=0.320次
- Top-10 算子（按 Task Duration 汇总）：

| rank | op | count | sum(ms) | avg(us) |
|---:|---|---:|---:|---:|
| 1 | allreduceAicpuKernel | 3240 | 510.80 | 157.7 |
| 2 | aclnnGroupedMatmulV5_GroupedMatmul_GroupedMatmul | 3200 | 331.93 | 103.7 |
| 3 | aclnnMatmul_MatMulCommon_MatMulV2 | 10520 | 141.18 | 13.4 |
| 4 | aclnnChunkGatedDeltaRuleFwd_ChunkGatedDeltaRuleFwd_ChunkGatedDeltaRuleFwd | 240 | 87.43 | 364.3 |
| 5 | aclnnMoeInitRoutingV3_MoeInitRoutingV3_MoeInitRoutingV3 | 1600 | 49.17 | 30.7 |
| 6 | aclnnInplaceCopy_TransposeAiCore_Transpose | 1957 | 40.18 | 20.5 |
| 7 | aclnnMatmul_MatMulV3Common_MatMulV3 | 320 | 37.48 | 117.1 |
| 8 | AddRmsNormBias | 3200 | 37.02 | 11.6 |
| 9 | aclnnRecurrentGatedDeltaRule_RecurrentGatedDeltaRule_RecurrentGatedDeltaRule | 1170 | 36.51 | 31.2 |
| 10 | CausalConv1d | 1410 | 34.57 | 24.5 |

- 分类占比：
  - TP 通信/AllReduce: 701.28ms, count=6560, share=40.0%
  - MoE/专家: 419.39ms, count=8000, share=23.9%
  - 其他: 406.02ms, count=47274, share=23.1%
  - Attention/GDN: 212.07ms, count=5780, share=12.1%
  - Sampler/Index/Scatter(含MTP额外): 15.75ms, count=2113, share=0.9%

## mtp_on_caseA (open_qa, conc=4, in=1024)

- 端到端：wall=2.03s, TTFT=905.8ms, 单请求均值=1937.7ms, decode≈33.29ms/tok, TPS=63.04, out_tok=128, chunks=[17, 17, 17, 18]
- 设备时间线：Free=1288.7ms, Computing=614.8ms, Communication=115.1ms, Free占比=63.8%
- 主机 API：launch=14350次/147.3ms, aclrtSynchronizeEvent=109次/167.1ms, aclrtSynchronizeStreamWithTimeout=18次/0.2ms, aclmdlRIExecuteAsync=36次/90.2ms
- 每输出 token：launch=112.11次, syncEvent=0.852次
- Top-10 算子（按 Task Duration 汇总）：

| rank | op | count | sum(ms) | avg(us) |
|---:|---|---:|---:|---:|
| 1 | allreduceAicpuKernel | 1848 | 295.49 | 159.9 |
| 2 | aclnnGroupedMatmulV5_GroupedMatmul_GroupedMatmul | 1804 | 183.19 | 101.5 |
| 3 | aclnnMatmul_MatMulCommon_MatMulV2 | 5974 | 90.96 | 15.2 |
| 4 | aclnnChunkGatedDeltaRuleFwd_ChunkGatedDeltaRuleFwd_ChunkGatedDeltaRuleFwd | 120 | 43.82 | 365.2 |
| 5 | aclnnMoeInitRoutingV3_MoeInitRoutingV3_MoeInitRoutingV3 | 902 | 27.14 | 30.1 |
| 6 | aclnnInplaceCopy_TransposeAiCore_Transpose | 1022 | 19.99 | 19.6 |
| 7 | aclnnMatmul_MatMulV3Common_MatMulV3 | 164 | 19.10 | 116.5 |
| 8 | AddRmsNormBias | 1804 | 18.82 | 10.4 |
| 9 | aclnnRecurrentGatedDeltaRule_RecurrentGatedDeltaRule_RecurrentGatedDeltaRule | 630 | 18.80 | 29.8 |
| 10 | aclnnForeachAddListV2_ForeachAddListV2_ForeachAddList | 902 | 17.34 | 19.2 |

- 分类占比：
  - TP 通信/AllReduce: 420.50ms, count=3828, share=40.6%
  - 其他: 235.64ms, count=28806, share=22.8%
  - MoE/专家: 230.38ms, count=4510, share=22.2%
  - Attention/GDN: 104.04ms, count=3124, share=10.0%
  - Sampler/Index/Scatter(含MTP额外): 44.97ms, count=3798, share=4.3%

## mtp_on_caseB (code_summary, conc=8, in=1024)

- 端到端：wall=3.179s, TTFT=1448.1ms, 单请求均值=3067.2ms, decode≈52.23ms/tok, TPS=80.52, out_tok=256, chunks=[19, 20, 20, 19, 19, 20, 19, 19]
- 设备时间线：Free=1947.8ms, Computing=1029.0ms, Communication=192.6ms, Free占比=61.5%
- 主机 API：launch=25957次/274.3ms, aclrtSynchronizeEvent=134次/259.5ms, aclrtSynchronizeStreamWithTimeout=19次/0.9ms, aclmdlRIExecuteAsync=38次/68.2ms
- 每输出 token：launch=101.39次, syncEvent=0.523次
- Top-10 算子（按 Task Duration 汇总）：

| rank | op | count | sum(ms) | avg(us) |
|---:|---|---:|---:|---:|
| 1 | allreduceAicpuKernel | 2268 | 361.01 | 159.2 |
| 2 | aclnnGroupedMatmulV5_GroupedMatmul_GroupedMatmul | 2214 | 313.59 | 141.6 |
| 3 | aclnnMatmul_MatMulCommon_MatMulV2 | 7205 | 116.56 | 16.2 |
| 4 | aclnnChunkGatedDeltaRuleFwd_ChunkGatedDeltaRuleFwd_ChunkGatedDeltaRuleFwd | 240 | 87.48 | 364.5 |
| 5 | aclnnMoeInitRoutingV3_MoeInitRoutingV3_MoeInitRoutingV3 | 1107 | 45.06 | 40.7 |
| 6 | aclnnInplaceCopy_TransposeAiCore_Transpose | 1998 | 38.88 | 19.5 |
| 7 | aclnnMatmul_MatMulV3Common_MatMulV3 | 328 | 38.08 | 116.1 |
| 8 | AddRmsNormBias | 2214 | 35.30 | 15.9 |
| 9 | aclnnInplaceIndexCopy_ScatterUpdateAiCore_ScatterUpdate | 420 | 34.04 | 81.0 |
| 10 | aclnnRecurrentGatedDeltaRule_RecurrentGatedDeltaRule_RecurrentGatedDeltaRule | 780 | 30.30 | 38.8 |

- 分类占比：
  - TP 通信/AllReduce: 565.41ms, count=4698, share=35.5%
  - MoE/专家: 393.95ms, count=5535, share=24.7%
  - 其他: 356.24ms, count=36746, share=22.3%
  - Attention/GDN: 187.52ms, count=4404, share=11.8%
  - Sampler/Index/Scatter(含MTP额外): 91.56ms, count=6304, share=5.7%

