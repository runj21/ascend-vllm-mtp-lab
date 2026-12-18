#!/bin/bash
# Sourced by step4 run scripts. Do not execute directly.
export PY=/usr/local/python3.12.16/bin/python3
LAB=/workspace/ascend_lab
# .bashrc has a non-interactive guard `[ -z "$PS1" ] && return`; force PS1 so
# the CANN/torch_npu environment exports actually run in this non-tty shell.
export PS1="${PS1:-dummy}"
source /root/.bashrc >/dev/null 2>&1

MODEL=/workspace/shared_assets/models/Qwen/Qwen3.6-35B-A3B
SERVED=qwen3.6-35b-a3b
LOGDIR=$LAB/logs
PIDF=$LOGDIR/srv_step4.pid

port_free() {
  if (ss -ltn 2>/dev/null || netstat -ltn 2>/dev/null) | grep -qw 8000; then return 1; else return 0; fi
}

wait_port_free() {
  for i in $(seq 1 60); do
    port_free && return 0
    sleep 2
  done
  echo "[FATAL] port 8000 still busy after 120s"
  return 1
}

stop_server() {
  echo "[stop] stopping server if any"
  if [ -f "$PIDF" ]; then
    PID=$(cat "$PIDF")
    kill -TERM "$PID" 2>/dev/null
    for i in $(seq 1 20); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
    kill -KILL "$PID" 2>/dev/null
    rm -f "$PIDF"
  fi
  pkill -f 'VLLM::EngineCore' 2>/dev/null
  pkill -f 'vllm serve' 2>/dev/null
  pkill -f 'hbm_sampler.py' 2>/dev/null
  sleep 3
  wait_port_free || echo "[WARN] port busy after stop"
  echo "[stop] done; npu-smi:"
  npu-smi info 2>/dev/null | grep -E 'Ascend910|No running|Process memory' | head -6
}

wait_health() {
  local tag=$1
  local maxwait=${2:-900}
  echo "[health] waiting for $tag (max ${maxwait}s) ..."
  local start=$(date +%s)
  while true; do
    if curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; then
      echo "[health] OK after $(( $(date +%s) - start ))s"
      return 0
    fi
    # 检测进程崩溃
    if [ -f "$PIDF" ]; then
      P=$(cat "$PIDF"); if ! kill -0 "$P" 2>/dev/null; then
        echo "[FATAL] server pid $P died. tail log:"
        tail -30 "$LOGDIR/srv_step4_${tag}.log" 2>/dev/null
        return 1
      fi
    fi
    if [ $(( $(date +%s) - start )) -ge $maxwait ]; then
      echo "[FATAL] health timeout after ${maxwait}s. tail log:"
      tail -30 "$LOGDIR/srv_step4_${tag}.log" 2>/dev/null
      return 1
    fi
    sleep 5
  done
}

start_server() {
  local tag=$1; shift
  local extra="$*"
  echo "[start] $tag extra=[$extra]"
  wait_port_free || return 1
  local log="$LOGDIR/srv_step4_${tag}.log"
  nohup $PY -m vllm.entrypoints.cli.main serve "$MODEL" \
    --host 127.0.0.1 --port 8000 --served-model-name "$SERVED" \
    --tensor-parallel-size 2 --dtype bfloat16 --max-model-len 16384 \
    --gpu-memory-utilization 0.85 --trust-remote-code \
    --speculative-config '{"method":"mtp","num_speculative_tokens":1}' \
    $extra > "$log" 2>&1 &
  echo $! > "$PIDF"
  echo "[start] pid=$(cat $PIDF) log=$log"
}

run_bench() {
  local cfg=$1 dataset=$2 conc=$3 maxtok=$4
  $PY $LAB/scripts/bench_client.py \
    --config-name "$cfg" --dataset "$dataset" \
    --conc-list "$conc" --target-list 1024 \
    --max-tokens "$maxtok" --warmup 2 \
    --runs-csv "$LAB/results/runs_step4.csv" \
    2>&1 | tee "$LOGDIR/bench_step4_${cfg}_${dataset}_c${conc}.log" | tail -8
}

sanity_check() {
  local cfg=$1 dataset=$2 conc=$3
  # 正确性抽检：非流式请求，检查输出非空、无乱码/重复退化
  echo "[sanity] $cfg/$dataset/c$conc"
  $PY - "$cfg" "$dataset" "$conc" <<'PYEOF'
import sys, json, urllib.request
cfg, dataset, conc = sys.argv[1], sys.argv[2], sys.argv[3]
prompts=[json.loads(l) for l in open('/workspace/ascend_lab/results/prompts.jsonl',encoding='utf-8') if l.strip()]
rec=[p for p in prompts if p['dataset']==dataset and p['target_in_tok']==1024][0]
body=json.dumps({"model":"qwen3.6-35b-a3b","messages":[{"role":"user","content":rec['prompt']}],
  "max_tokens":64,"temperature":0,"stream":False,
  "chat_template_kwargs":{"enable_thinking":False}}).encode()
req=urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions",data=body,
  headers={"Content-Type":"application/json"})
try:
    r=json.load(urllib.request.urlopen(req,timeout=120))
    txt=r['choices'][0]['message']['content'] or ''
    fin=r['choices'][0].get('finish_reason')
    out={"config":cfg,"ok":bool(txt.strip()),"finish_reason":fin,
         "len":len(txt),"head":txt[:120].replace('\n',' ')}
    print("SANITY_JSON="+json.dumps(out,ensure_ascii=False))
except Exception as e:
    print("SANITY_JSON="+json.dumps({"config":cfg,"ok":False,"error":str(e)[:200]},ensure_ascii=False))
PYEOF
}
