#!/bin/bash
# Isolated minimal patch on ONE point: model_runner_v1.py:1493
# Change: unconditional num_accepted_tokens_event.synchronize()
#      -> guarded by event.query() (semantically identical: skip a sync call
#         whose event has already signalled; reduces redundant host->driver
#         synchronize calls in the per-step prepare path).
set -e
PY=/usr/local/python3.12.16/bin/python3
LAB=/workspace/ascend_lab
REPO=/vllm-workspace/vllm-ascend
TGT=$REPO/vllm_ascend/worker/model_runner_v1.py
DIFF=$LAB/results/step4_patch.diff
BAK=$LAB/results/step4_model_runner_v1.py.orig

echo "===== 1. verify clean baseline ====="
cd "$REPO"
DIRTY=$(git status --porcelain | wc -l)
HEAD=$(git rev-parse --short HEAD)
echo "HEAD=$HEAD dirty=$DIRTY"
if [ "$DIRTY" != "0" ]; then echo "[ABORT] repo not clean"; exit 2; fi
if [ "$HEAD" != "c09d3e20b" ]; then echo "[WARN] HEAD changed from baseline c09d3e20b"; fi

echo "===== 2. backup original ====="
cp -f "$TGT" "$BAK"
echo "backup -> $BAK ($(stat -c%s "$BAK") bytes)"

echo "===== 3. apply patch (exact one-line context) ====="
$PY - "$TGT" <<'PYEOF'
import sys
p=sys.argv[1]
s=open(p,encoding='utf-8').read()
old="""        if self.num_accepted_tokens_event is not None:
            self.num_accepted_tokens_event.synchronize()
            self._sync_num_accepted_tokens("""
new="""        if self.num_accepted_tokens_event is not None:
            # [step4 patch] skip redundant synchronize when event already signalled
            if not self.num_accepted_tokens_event.query():
                self.num_accepted_tokens_event.synchronize()
            self._sync_num_accepted_tokens("""
n=s.count(old)
print("occurrences:",n)
if n!=1:
    print("[FATAL] expected exactly 1 occurrence, found",n); sys.exit(3)
s=s.replace(old,new)
open(p,'w',encoding='utf-8').write(s)
print("PATCH_APPLIED")
PYEOF

echo "===== 4. export diff ====="
git diff -- "$TGT" > "$DIFF" || true
cat "$DIFF"
echo "diff bytes: $(stat -c%s "$DIFF")"

echo "===== 5. verify syntax ====="
/usr/local/python3.12.16/bin/python3 -c "import ast; ast.parse(open('$TGT').read()); print('SYNTAX_OK')"

echo "PATCH_READY"
