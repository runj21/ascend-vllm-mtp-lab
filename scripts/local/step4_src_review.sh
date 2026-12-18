#!/bin/bash
echo "########## A) gpu_model_runner.py around 4890-4960 (draft token D2H) ##########"
sed -n '4885,4960p' /vllm-workspace/vllm/vllm/v1/worker/gpu_model_runner.py | cat -n
echo "########## A2) callers of _copy_draft_token_ids_to_cpu / take_draft_token_ids ##########"
grep -n '_copy_draft_token_ids_to_cpu\|take_draft_token_ids\|draft_token_ids_event' /vllm-workspace/vllm/vllm/v1/worker/gpu_model_runner.py | head -25
echo "########## B) model_runner_v1.py around 1480-1510 (accepted tokens sync) ##########"
sed -n '1478,1512p' /vllm-workspace/vllm-ascend/vllm_ascend/worker/model_runner_v1.py | cat -n
echo "########## B2) callers / definition of _sync_num_accepted_tokens & event ##########"
grep -n 'num_accepted_tokens_event\|_sync_num_accepted_tokens\|need_accepted_tokens' /vllm-workspace/vllm-ascend/vllm_ascend/worker/model_runner_v1.py | head -30
echo "########## C) git baseline verify ##########"
(cd /vllm-workspace/vllm && echo "vllm: $(git status --porcelain | wc -l) dirty files, HEAD $(git rev-parse --short HEAD)")
(cd /vllm-workspace/vllm-ascend && echo "vllm-ascend: $(git status --porcelain | wc -l) dirty files, HEAD $(git rev-parse --short HEAD)")
echo "########## done ##########"
