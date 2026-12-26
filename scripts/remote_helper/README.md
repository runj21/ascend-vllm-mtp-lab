# 远程执行辅助脚本（脱敏）

`rexec.py` / `askpass.sh` 是实验期间用于在远程容器执行命令与传输文件的轻量辅助脚本。**所有连接参数与凭据均从环境变量读取，不落盘、不入库。**

使用前按需设置（占位示例，勿填真实值）：

```bash
export JUMP_HOST='<jump-host>'
export JUMP_PORT='<jump-port>'
export JUMP_USER='<jump-user>'
export TARGET_HOST='<target-host>'
export TARGET_PORT='<target-port>'
export TARGET_USER='<target-user>'
export TARGET_PASS='<password>'          # rexec.py 使用
export SSH_TARGET_PASS="$TARGET_PASS"    # askpass.sh 使用
```

依赖 `paramiko`（`pip install paramiko`）。用法：

```bash
python rexec.py cmd  "hostname && uptime"
python rexec.py put  ./local.sh /workspace/ascend_lab/foo.sh
python rexec.py get  /workspace/ascend_lab/results.csv ./results.csv
```

> 脚本仅提供传输与执行通道，具体远程操作由调用方决定。
