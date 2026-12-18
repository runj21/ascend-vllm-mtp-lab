#!/bin/bash
# Apply isolated patch -> run caseA/caseB with matched config -> trace -> restore.
source /workspace/ascend_lab/step4_lib.sh
LAB=/workspace/ascend_lab
REPO=/vllm-workspace/vllm-ascend
TGT=$REPO/vllm_ascend/worker/model_runner_v1.py
BAK=$LAB/results/step4_model_runner_v1.py.orig
TAG=patched

echo "========== STEP4 PATCHED RUN =========="
date -u +%FT%TZ

echo "--- apply patch ---"
bash $LAB/step4_patch_apply.sh || { echo "PATCH_APPLY_FAILED"; exit 1; }

restore_repo() {
  echo "--- restore /vllm-workspace/vllm-ascend to clean ---"
  cp -f "$BAK" "$TGT"
  cd "$REPO" && git status --porcelain | head
  echo "restored dirty=$(git status --porcelain | wc -l)"
}
trap restore_repo EXIT

# patched config = default mtp (async on) + patch; add profiler for a short trace
echo "--- start patched server (with profiler) ---"
wait_port_free || exit 1
LOG=$LAB/logs/srv_step4_patched.log
nohup $PY -m vllm.entrypoints.cli.main serve "$MODEL" \
  --host 127.0.0.1 --port 8000 --served-model-name "$SERVED" \
  --tensor-parallel-size 2 --dtype bfloat16 --max-model-len 16384 \
  --gpu-memory-utilization 0.85 --trust-remote-code \
  --speculative-config '{"method":"mtp","num_speculative_tokens":1}' \
  > "$LOG" 2>&1 &
echo $! > "$LAB/logs/srv_step4.pid"
echo "pid=$(cat $LAB/logs/srv_step4.pid)"
wait_health "$TAG" 900 || { tail -30 "$LOG"; exit 1; }

echo "--- verify patch active in log ---"
grep -i -E "non-default args|cascade attention" "$LOG" | head -3

echo "--- caseA: open_qa c4 ---"
run_bench mtp_patched open_qa 4 128
sanity_check mtp_patched open_qa 4

echo "--- caseB: code_summary c8 ---"
run_bench mtp_patched code_summary 8 128
sanity_check mtp_patched code_summary 8

echo "========== PATCHED DONE =========="
date -u +%FT%TZ
stop_server
echo "PATCHED_FINISHED"
