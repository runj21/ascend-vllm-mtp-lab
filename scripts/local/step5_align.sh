#!/bin/bash
# STEP5 收口对齐: graph_on + --max-num-batched-tokens 8192, NO MTP.
# Strictly aligned with STEP4 E2 config except MTP removed.
# Writes only under /workspace/ascend_lab/. Uses /usr/local/python3.12.16/bin/python3.
source /workspace/ascend_lab/step4_lib.sh
LAB=/workspace/ascend_lab
CFG=graph_on_batched8192
TAG=graph_e2_align
LOG=$LAB/logs/srv_graph_e2_align.log
RAW=$LAB/results/runs_step5_raw.csv
OUT=$LAB/results/runs_step5_align.csv

echo "========== STEP5: $CFG (NO MTP, batched 8192, E2-aligned) =========="
date -u +%FT%TZ
T0=$(date +%s)

echo "--- [pre] ensure port 8000 free and no stale procs ---"
stop_server
wait_port_free || { echo "[FATAL] port busy before start"; exit 1; }

echo "--- [1] start server: NO speculative-config, batched 8192 ---"
nohup $PY -m vllm.entrypoints.cli.main serve "$MODEL" \
  --host 127.0.0.1 --port 8000 --served-model-name "$SERVED" \
  --tensor-parallel-size 2 --dtype bfloat16 --max-model-len 16384 \
  --gpu-memory-utilization 0.85 --trust-remote-code \
  --max-num-batched-tokens 8192 \
  > "$LOG" 2>&1 &
echo $! > "$PIDF"
echo "[start] pid=$(cat $PIDF) log=$LOG"
T_START=$(date +%s)

wait_health "$TAG" 900 || { tail -40 "$LOG"; stop_server; echo "STEP5_FAILED"; exit 1; }

echo "--- config verification in log (no MTP / batched 8192 / prefix cache) ---"
grep -i -E "non-default args|max_num_batched_tokens|max_num_scheduled_tokens|prefix.cach|speculative|mtp|suboptimal" "$LOG" | head -12

: > "$RAW"

echo "--- [2a] caseA: open_qa c4 ---"
$PY $LAB/scripts/bench_client.py --config-name "$CFG" --dataset open_qa \
  --conc-list 4 --target-list 1024 --max-tokens 128 --warmup 2 \
  --runs-csv "$RAW" 2>&1 | tee "$LAB/logs/bench_step5_open_qa_c4.log" | tail -8
echo "[sanity] open_qa/c4"; sanity_check "$CFG" open_qa 4 | grep SANITY_JSON

echo "--- [2b] caseB: code_summary c8 ---"
$PY $LAB/scripts/bench_client.py --config-name "$CFG" --dataset code_summary \
  --conc-list 8 --target-list 1024 --max-tokens 128 --warmup 2 \
  --runs-csv "$RAW" 2>&1 | tee "$LAB/logs/bench_step5_code_summary_c8.log" | tail -8
echo "[sanity] code_summary/c8"; sanity_check "$CFG" code_summary 8 | grep SANITY_JSON

echo "--- [2c] convert to requested schema -> runs_step5_align.csv ---"
$PY - "$RAW" "$OUT" <<'PYEOF'
import csv, sys
raw, out = sys.argv[1], sys.argv[2]
cols = ["config_name","case","conc","in_tok","max_tokens","ttft_ms","tpot_ms",
        "p99_tpot_ms","tps","peak_hbm_npu0_mb","peak_hbm_npu1_mb","status"]
rows = list(csv.DictReader(open(raw, encoding="utf-8")))
f = open(out, "w", newline="", encoding="utf-8")
w = csv.writer(f); w.writerow(cols)
for r in rows:
    w.writerow([r["config_name"], r["dataset"], r["conc"], r["target_in_tok"], 128,
                r["ttft_ms"], r["tpot_ms"], r["p99_tpot_ms"], r["tps"],
                r["peak_hbm_npu0_mb"], r["peak_hbm_npu1_mb"], r["status"]])
f.close()
print("converted rows:", len(rows))
PYEOF
cat "$OUT"

echo "--- [3] stop server + cleanup ---"
T_STOP=$(date +%s)
stop_server
echo "SERVICE_UPTIME_S=$((T_STOP - T_START))"
echo "port8000:"; (ss -ltn 2>/dev/null || netstat -ltn 2>/dev/null) | grep -w 8000 || echo FREE
echo "npu-smi after cleanup:"; npu-smi info 2>/dev/null | sed -n '1,24p'

echo "========== STEP5 DONE =========="
date -u +%FT%TZ
echo "STEP5_FINISHED total_s=$(( $(date +%s) - T0 ))"
