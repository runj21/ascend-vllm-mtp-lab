#!/bin/bash
PY=/usr/local/python3.12.16/bin/python3
echo "===== pip show versions ====="
$PY -m pip show vllm vllm-ascend 2>/dev/null | grep -E '^Name:|^Version:' | head -8
echo "===== async scheduling support in source ====="
grep -rn -i 'async.scheduling\|async_scheduling' /vllm-workspace/vllm/vllm/config/scheduler.py 2>/dev/null | head -20
echo "--- all args with async ---"
grep -rn -i 'async-scheduling\|async_scheduling' /vllm-workspace/vllm/vllm/entrypoints/ 2>/dev/null | head -15
echo "--- vllm serve --help via vllm entrypoint (head) ---"
head -5 /usr/local/python3.12.16/bin/vllm
echo "===== CANN env setup ====="
for f in /usr/local/Ascend/cann-9.2.1/bin/setenv.bash /usr/local/Ascend/ascend-toolkit/setenv.sh /etc/profile.d/ascend.sh /root/.bashrc; do
  [ -f "$f" ] && echo "EXISTS $f" && grep -i -m2 'setenv\|ASCEND_HOME\|source' "$f" 2>/dev/null | head -4
done
echo "===== how step2/3 server was launched (shell history) ====="
grep -i -m5 'vllm serve' /root/.bash_history 2>/dev/null | head -5 || echo "no bash history"
echo "--- grep launch pattern in logs ---"
grep -ri -m2 'nohup\|TORCH_DEVICE\|setenv' /workspace/ascend_lab/logs/srv_mtp_on.log 2>/dev/null | head -5 || echo "none"
echo "===== current shell env for ASCEND/LD_LIBRARY ====="
echo "ASCEND_HOME_PATH=$ASCEND_HOME_PATH"
echo "LD_LIBRARY_PATH head=$(echo $LD_LIBRARY_PATH | cut -c1-160)"
echo "VLLM_PLUGINS=$VLLM_PLUGINS"
echo "===== done ====="
