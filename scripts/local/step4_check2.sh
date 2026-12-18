#!/bin/bash
PY=/usr/local/python3.12.16/bin/python3
echo "===== version (with autoload disabled) ====="
TORCH_DEVICE_BACKEND_AUTOLOAD=0 $PY -c 'import vllm; print("vllm",vllm.__version__)' 2>&1 | tail -3
TORCH_DEVICE_BACKEND_AUTOLOAD=0 $PY -c 'import vllm_ascend; print("vllm_ascend",vllm_ascend.__version__)' 2>&1 | tail -3
echo "===== vllm CLI entrypoints ====="
command -v vllm || true
ls -la /usr/local/python3.12.16/bin/ | grep -i vllm | head -10
echo "===== async-scheduling in cli help (correct command) ====="
TORCH_DEVICE_BACKEND_AUTOLOAD=0 $PY -m vllm.entrypoints.cli.main serve --help 2>&1 | grep -i -B2 -A3 'async.schedul' | head -30
echo "===== actual serve command from step3 log ====="
grep -m1 -i 'cmd\|command\|vllm serve' /workspace/ascend_lab/logs/srv_step3_mtp_on.log | head -3
head -30 /workspace/ascend_lab/logs/srv_step3_mtp_on.log | grep -iE 'vllm|args|config|serving' | head -12
echo "===== /vllm-workspace layout ====="
ls -la /vllm-workspace/ 2>/dev/null | head -30
echo "===== git repos under /vllm-workspace ====="
find /vllm-workspace -maxdepth 3 -name .git -type d 2>/dev/null | head -20
echo "===== git status for each repo ====="
for d in $(find /vllm-workspace -maxdepth 3 -name .git -type d 2>/dev/null | sed 's#/.git$##'); do
  echo "--- $d ---"
  (cd "$d" && git status --porcelain 2>&1 | head -20 && echo "HEAD=$(git rev-parse --short HEAD 2>&1)")
done
echo "===== target source files ====="
for f in \
  /vllm-workspace/vllm/vllm/v1/worker/gpu_model_runner.py \
  /vllm-workspace/vllm-ascend/vllm_ascend/worker/model_runner_v1.py ; do
  if [ -f "$f" ]; then echo "OK $(stat -c%s "$f") $f"; else echo "MISSING $f"; fi
done
echo "===== sync lines ====="
sed -n '4944,4952p' /vllm-workspace/vllm/vllm/v1/worker/gpu_model_runner.py 2>/dev/null | cat -n
echo "---"
sed -n '1489,1497p' /vllm-workspace/vllm-ascend/vllm_ascend/worker/model_runner_v1.py 2>/dev/null | cat -n
echo "===== done ====="
