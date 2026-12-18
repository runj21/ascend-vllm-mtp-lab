#!/bin/bash
echo "===== async_scheduling definition (scheduler.py 180-290) ====="
sed -n '180,290p' /vllm-workspace/vllm/vllm/config/scheduler.py | grep -n -i -E 'async|default|if |False|True|validator|VLLM' | head -50
echo "===== is async_scheduling a CLI flag? ====="
grep -rn -i 'async.scheduling' /vllm-workspace/vllm/vllm/entrypoints/cli/ 2>/dev/null | head -20
grep -rn -i 'async.scheduling' /vllm-workspace/vllm/vllm/config/ 2>/dev/null | grep -i 'arg\|argument\|add\|flag\|cli' | head -20
echo "===== async scheduling in step3 log ====="
grep -i 'async.schedul' /workspace/ascend_lab/logs/srv_step3_mtp_on.log | head -10
echo "===== with CANN env sourced: vllm serve --help async ====="
source /root/.bashrc >/dev/null 2>&1
export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:/usr/local/Ascend/cann-9.2.1/lib64:/usr/local/Ascend/driver/lib64"
vllm serve --help 2>&1 | grep -i -B1 -A3 'async.schedul' | head -30
echo "===== scheduler config validator detail ====="
sed -n '185,220p' /vllm-workspace/vllm/vllm/config/scheduler.py
echo "===== done ====="
