#!/bin/bash
source /workspace/ascend_lab/step4_lib.sh
TAG=e2_batched8192
echo "========== STEP4 E2: mtp + --max-num-batched-tokens 8192 =========="
date -u +%FT%TZ
start_server "$TAG" --max-num-batched-tokens 8192 || exit 1
wait_health "$TAG" 900 || { stop_server; exit 1; }

echo "--- config/async check in log ---"
grep -i -E "non-default args|max_num_batched_tokens|max_num_scheduled_tokens|suboptimal|cascade attention" /workspace/ascend_lab/logs/srv_step4_${TAG}.log | head -8

echo "--- caseA: open_qa c4 ---"
run_bench mtp_batched_8192 open_qa 4 128
sanity_check mtp_batched_8192 open_qa 4

echo "--- caseB: code_summary c8 ---"
run_bench mtp_batched_8192 code_summary 8 128
sanity_check mtp_batched_8192 code_summary 8

echo "========== E2 DONE =========="
date -u +%FT%TZ
stop_server
echo "E2_FINISHED"
