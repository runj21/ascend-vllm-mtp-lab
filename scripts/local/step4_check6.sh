#!/bin/bash
echo "===== vllm.py 1395-1510 async resolution ====="
sed -n '1395,1510p' /vllm-workspace/vllm/vllm/config/vllm.py
echo "===== supports_async_scheduling in ascend executor ====="
grep -rn -A6 'def supports_async_scheduling' /vllm-workspace/vllm/vllm/v1/executor/*.py /vllm-workspace/vllm-ascend/vllm_ascend/ 2>/dev/null | head -40
echo "===== arg_utils async flag context (1638-1650) ====="
sed -n '1638,1650p' /vllm-workspace/vllm/vllm/engine/arg_utils.py
echo "===== done ====="
