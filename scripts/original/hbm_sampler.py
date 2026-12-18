#!/usr/bin/env python3
"""轻量后台采样 npu-smi info 峰值 HBM（MB），由 bench_client.py 启停。"""
import argparse
import json
import os
import re
import signal
import subprocess
import time

STOP = False


def _handle_signal(signum, frame):
    global STOP
    STOP = True


def parse_hbm(output: str):
    """解析 npu-smi info，返回 {chip_id: used_mb}。"""
    res = {}
    lines = output.splitlines()
    for i, line in enumerate(lines):
        if re.match(r"^\|\s*\d+\s+Ascend\S*\s+\|", line) and i + 1 < len(lines):
            nxt = lines[i + 1]
            m = re.match(r"^\|\s*(\d+)\s+\d+\s+\|", nxt)
            if not m:
                continue
            chip = int(m.group(1))
            pairs = re.findall(r"(\d+)\s*/\s*(\d+)", nxt)
            if pairs:
                res[chip] = int(pairs[-1][0])
    return res


def sample():
    try:
        out = subprocess.run(
            ["npu-smi", "info"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        ).stdout
        return parse_hbm(out)
    except Exception:
        return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--interval", type=float, default=0.5)
    args = ap.parse_args()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    peak = {0: 0, 1: 0}
    last = {0: 0, 1: 0}
    samples = 0
    tmp = args.out + ".tmp"

    def flush():
        data = {
            "peak_hbm_npu0_mb": peak.get(0, 0),
            "peak_hbm_npu1_mb": peak.get(1, 0),
            "last_hbm_npu0_mb": last.get(0, 0),
            "last_hbm_npu1_mb": last.get(1, 0),
            "samples": samples,
        }
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f)
        os.replace(tmp, args.out)

    flush()
    while not STOP:
        cur = sample()
        for chip, used in cur.items():
            if chip in (0, 1):
                last[chip] = used
                if used > peak[chip]:
                    peak[chip] = used
        samples += 1
        flush()
        time.sleep(args.interval)
    flush()


if __name__ == "__main__":
    main()
