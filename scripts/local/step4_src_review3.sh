#!/bin/bash
echo "########## 700-720 torch.npu.synchronize context ##########"
sed -n '700,720p' /vllm-workspace/vllm-ascend/vllm_ascend/worker/model_runner_v1.py | cat -n
echo "########## 3145-3162 current_stream().synchronize context ##########"
sed -n '3145,3162p' /vllm-workspace/vllm-ascend/vllm_ascend/worker/model_runner_v1.py | cat -n
echo "########## 1855-1875 valid_sampled sync context ##########"
sed -n '1855,1875p' /vllm-workspace/vllm-ascend/vllm_ascend/worker/model_runner_v1.py | cat -n
echo "########## take_draft_token_ids callers (whole vllm-ascend) ##########"
grep -rn 'take_draft_token_ids' /vllm-workspace/vllm-ascend/ /vllm-workspace/vllm/vllm/ 2>/dev/null | grep -v '\.pyc' | head -10
echo "########## E2 status ##########"
tail -6 /workspace/ascend_lab/logs/step4_e2_driver.log
grep -c E2_FINISHED /workspace/ascend_lab/logs/step4_e2_driver.log
echo "########## done ##########"
