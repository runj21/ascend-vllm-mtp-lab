#!/bin/bash
echo "########## all synchronize() calls in model_runner_v1.py ##########"
grep -n '\.synchronize()' /vllm-workspace/vllm-ascend/vllm_ascend/worker/model_runner_v1.py
echo "########## num_accepted_tokens_event record context (1020-1045) ##########"
sed -n '1020,1045p' /vllm-workspace/vllm-ascend/vllm_ascend/worker/model_runner_v1.py | cat -n
echo "########## _sync_num_accepted_tokens body (1040-1075) ##########"
sed -n '1040,1075p' /vllm-workspace/vllm-ascend/vllm_ascend/worker/model_runner_v1.py | cat -n
echo "########## where prepare_inputs calls the sync block (func start) ##########"
sed -n '1440,1482p' /vllm-workspace/vllm-ascend/vllm_ascend/worker/model_runner_v1.py | grep -n -E 'def |prepare|num_accepted|event|if ' | head -20
echo "########## git diff baseline (both) ##########"
(cd /vllm-workspace/vllm && git diff --stat && git rev-parse --short HEAD)
(cd /vllm-workspace/vllm-ascend && git diff --stat && git rev-parse --short HEAD)
