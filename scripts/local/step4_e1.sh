#!/bin/bash
source /workspace/ascend_lab/step4_lib.sh
TAG=e1_no_async
echo "========== STEP4 E1: mtp + --no-async-scheduling =========="
date -u +%FT%TZ
start_server "$TAG" --no-async-scheduling || exit 1
wait_health "$TAG" 900 || { stop_server; exit 1; }

echo "--- async status check in log ---"
grep -i -E 'cascade attention|async' /workspace/ascend_lab/logs/srv_step4_${TAG}.log | head -5 || echo "no async/cascade line (async likely OFF)"

echo "--- caseA: open_qa c4 ---"
run_bench mtp_no_async open_qa 4 128
sanity_check mtp_no_async open_qa 4

echo "--- caseB: code_summary c8 ---"
run_bench mtp_no_async code_summary 8 128
sanity_check mtp_no_async code_summary 8

echo "========== E1 DONE =========="
date -u +%FT%TZ
stop_server
echo "E1_FINISHED"
