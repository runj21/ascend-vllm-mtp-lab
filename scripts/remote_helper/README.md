# Remote helper (sanitized)

`rexec.py` / `askpass.sh` are thin helpers used during the experiments to run commands and transfer files on the remote container through a jump host. **All connection details are read from environment variables** — no host, token or password is stored in this repository.

Set these before use (example for POSIX shells):

```bash
export JUMP_HOST='<jump-host>'
export JUMP_PORT=2234
export JUMP_USER='<jump-user>:<token>'
export TARGET_HOST='<dev-host>'
export TARGET_PORT=22
export TARGET_USER='root'
export TARGET_PASS='<password>'          # used by rexec.py
export SSH_TARGET_PASS="$TARGET_PASS"    # used by askpass.sh
```

Requires `paramiko` (`pip install paramiko`). Usage:

```bash
python rexec.py cmd  "hostname && uptime"
python rexec.py put  ./local.sh /workspace/ascend_lab/foo.sh
python rexec.py get  /workspace/ascend_lab/results.csv ./results.csv
```

> The helper only transports data; the caller is responsible for what runs remotely.
