#!/bin/bash
echo "===== how to enable async_scheduling: usages across vllm ====="
grep -rn 'async_scheduling' /vllm-workspace/vllm/vllm/ 2>/dev/null | grep -v '\.pyc' | head -40
echo "===== where None resolves to bool ====="
grep -rn -B3 -A8 'async_scheduling is None\|async_scheduling =' /vllm-workspace/vllm/vllm/config/scheduler.py 2>/dev/null | head -60
echo "===== --config arg accepts what ====="
grep -rn -i '"--config"\|"--config-file"' /vllm-workspace/vllm/vllm/entrypoints/cli/ 2>/dev/null | head -10
echo "===== docs/tests examples of enabling async ====="
grep -rn 'async_scheduling.*true\|async-scheduling' /vllm-workspace/vllm/docs /vllm-workspace/vllm/tests 2>/dev/null | head -15
echo "===== vllm-ascend platform override ====="
grep -rn -i 'async.schedul' /vllm-workspace/vllm-ascend/ 2>/dev/null | grep -v '\.pyc' | head -20
echo "===== done ====="
