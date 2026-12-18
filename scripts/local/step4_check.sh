#!/bin/bash
PY=/usr/local/python3.12.16/bin/python3
echo "===== whoami/host/time ====="
whoami; hostname; date -u +%FT%TZ
echo "===== /workspace/ascend_lab tree (depth 2) ====="
find /workspace/ascend_lab -maxdepth 2 -printf '%y %10s %p\n' 2>/dev/null | sort | head -80
echo "===== key files ====="
for f in \
  /workspace/ascend_lab/results/runs.csv \
  /workspace/ascend_lab/results/prompts.jsonl \
  /workspace/ascend_lab/results/step3_mtp_diagnosis.md \
  /workspace/ascend_lab/results/step3_trace_metrics.json \
  /workspace/ascend_lab/scripts/bench_client.py \
  /workspace/ascend_lab/scripts/step3_profile_client.py \
  /workspace/ascend_lab/scripts/analyze_step3_traces.py \
  /workspace/ascend_lab/scripts/hbm_sampler.py ; do
  if [ -f "$f" ]; then echo "OK  $(stat -c%s "$f")  $f"; else echo "MISSING  $f"; fi
done
echo "===== port 8000 ====="
(ss -ltnp 2>/dev/null || netstat -ltnp 2>/dev/null) | grep -w 8000 || echo "port 8000 FREE"
echo "===== residual procs ====="
ps -eo pid,ppid,cmd | grep -E 'vllm|EngineCore|hbm_sampler' | grep -v grep || echo "no residual procs"
echo "===== npu-smi ====="
npu-smi info 2>/dev/null | grep -E 'Ascend910|HBM-Usage|No running|Process' | head -12 || echo "npu-smi unavailable"
echo "===== vllm version ====="
$PY -c 'import vllm, vllm_ascend; print("vllm",vllm.__version__,"vllm_ascend",vllm_ascend.__version__)' 2>&1 | tail -3
echo "===== async-scheduling flag in help ====="
$PY -m vllm.entrypoints.cli.main serve --help 2>/dev/null | grep -i -A2 -B1 'async.schedul' | head -20 || \
  (command -v vllm >/dev/null && vllm serve --help 2>/dev/null | grep -i -A2 -B1 'async.schedul' | head -20) || echo "flag not found via cli help"
echo "===== /vllm-workspace git baseline ====="
if [ -d /vllm-workspace ]; then
  cd /vllm-workspace && git status --porcelain 2>&1 | head -40 && echo "--- HEAD ---" && git rev-parse HEAD 2>&1
else
  echo "/vllm-workspace MISSING"
fi
echo "===== done ====="
