#!/usr/bin/env python3
"""统一流式压测客户端：请求 /v1/chat/completions (stream=true, max_tokens=128)。

指标口径：
- ttft_ms: 成功请求首 token 到达时间的均值
- tpot_ms: 成功请求 (末 token 时间 - 首 token 时间) / (chunks - 1) 的均值
- p99_tpot_ms: 本次 run 所有请求的 token 间隔（inter-token latency）的 P99
- tps: 本次 run 所有成功请求总输出 token 数 / 总墙钟时间（aggregate throughput）
- actual_out_tok: 成功请求输出 token 数的均值（来自 usage.completion_tokens，缺失时用 chunk 数）
- peak_hbm_npu*_mb: 压测期间后台 npu-smi 采样峰值
"""
import argparse
import asyncio
import csv
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import uuid

import aiohttp

CSV_FIELDS = [
    "run_id",
    "config_name",
    "dataset",
    "conc",
    "target_in_tok",
    "actual_out_tok",
    "ttft_ms",
    "tpot_ms",
    "p99_tpot_ms",
    "tps",
    "peak_hbm_npu0_mb",
    "peak_hbm_npu1_mb",
    "status",
    "notes",
]


def percentile(vals, p):
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * p / 100.0
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] * (c - k) + s[c] * (k - f)


def redact(text: str) -> str:
    text = re.sub(r"eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+", "***JWT***", text)
    text = re.sub(r"(?i)(api[_-]?key|token|secret|password)\s*[:=]\s*\S+", r"\1=***", text)
    return text


class HbmSampler:
    def __init__(self, out_path, interval=0.5):
        self.out_path = out_path
        self.interval = interval
        self.proc = None

    def start(self):
        os.makedirs(os.path.dirname(self.out_path), exist_ok=True)
        if os.path.exists(self.out_path):
            os.remove(self.out_path)
        cmd = [
            sys.executable,
            "/workspace/ascend_lab/scripts/hbm_sampler.py",
            "--out",
            self.out_path,
            "--interval",
            str(self.interval),
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        # 等首帧落盘
        for _ in range(20):
            if os.path.exists(self.out_path):
                break
            time.sleep(0.1)

    def stop(self):
        if self.proc is not None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    self.proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pass
            self.proc = None

    def read_peak(self):
        try:
            with open(self.out_path, encoding="utf-8") as f:
                d = json.load(f)
            return int(d.get("peak_hbm_npu0_mb", 0)), int(d.get("peak_hbm_npu1_mb", 0))
        except Exception:
            return 0, 0


def load_prompts(path):
    grouped = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            grouped.setdefault((r["dataset"], r["target_in_tok"]), []).append(r)
    for k in grouped:
        grouped[k].sort(key=lambda x: x["id"])
    return grouped


async def stream_one(session, url, model, content, max_tokens, timeout):
    t0 = time.perf_counter()
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "stream": True,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    token_times = []
    first_chunk_t = None
    first_token_t = None
    usage_out = None
    finish_reason = None
    try:
        async with session.post(url, json=payload, timeout=timeout) as resp:
            if resp.status != 200:
                body = await resp.text()
                return {
                    "ok": False,
                    "error": f"HTTP {resp.status}: {redact(body[:500])}",
                }
            async for raw in resp.content:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                now = time.perf_counter()
                if first_chunk_t is None:
                    first_chunk_t = now
                choices = obj.get("choices") or []
                if choices:
                    ch = choices[0]
                    delta = ch.get("delta") or {}
                    text = delta.get("content")
                    if text is None:
                        text = delta.get("reasoning_content")
                    if text:
                        if first_token_t is None:
                            first_token_t = now
                        token_times.append(now)
                    if ch.get("finish_reason"):
                        finish_reason = ch.get("finish_reason")
                usage = obj.get("usage")
                if usage and usage.get("completion_tokens") is not None:
                    usage_out = int(usage["completion_tokens"])
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {redact(str(e))[:500]}"}

    t_end = time.perf_counter()
    if first_token_t is None:
        first_token_t = first_chunk_t if first_chunk_t is not None else t_end
    n_chunks = len(token_times)
    out_tok = usage_out if usage_out is not None else n_chunks
    if out_tok <= 0:
        return {"ok": False, "error": f"no output tokens; finish_reason={finish_reason}"}

    intervals = [
        (token_times[i] - token_times[i - 1]) * 1000.0
        for i in range(1, len(token_times))
    ]
    tpot = (
        (token_times[-1] - token_times[0]) * 1000.0 / (len(token_times) - 1)
        if len(token_times) > 1
        else 0.0
    )
    return {
        "ok": True,
        "ttft_ms": (first_token_t - t0) * 1000.0,
        "tpot_ms": tpot,
        "intervals": intervals,
        "out_tok": out_tok,
        "chunks": n_chunks,
        "finish_reason": finish_reason,
        "latency_ms": (t_end - t0) * 1000.0,
    }


def make_request_content(prompt_rec, run_id, req_idx):
    nonce = uuid.uuid4().hex[:8]
    return f"[run={run_id} req={req_idx} nonce={nonce}]\n" + prompt_rec["prompt"]


async def warmup(session, url, model, grouped, dataset, target, args, run_id):
    for w in range(args.warmup):
        if dataset == "mixed":
            tgt = 1024 if w % 2 == 0 else 4096
            rec = grouped[("open_qa", tgt)][10 + (w % 2)]
        else:
            rec = grouped[(dataset, target)][10 + (w % 2)]
        content = make_request_content(rec, f"{run_id}-warmup{w}", 0)
        res = await stream_one(session, url, model, content, min(args.max_tokens, 16), args.timeout_s)
        if not res.get("ok"):
            print(f"[warmup] failed: {res.get('error')}", flush=True)


async def run_one(args, grouped, run_id, dataset, target, conc):
    url = args.base_url.rstrip("/") + "/v1/chat/completions"
    timeout = aiohttp.ClientTimeout(total=args.timeout_s, sock_read=args.timeout_s)
    peak_file = f"/workspace/ascend_lab/logs/hbm/{run_id}.json"
    sampler = HbmSampler(peak_file)
    sampler.start()
    row = {
        "run_id": run_id,
        "config_name": args.config_name,
        "dataset": dataset,
        "conc": conc,
        "target_in_tok": "mixed_1024_4096" if dataset == "mixed" else target,
        "actual_out_tok": 0,
        "ttft_ms": 0,
        "tpot_ms": 0,
        "p99_tpot_ms": 0,
        "tps": 0,
        "peak_hbm_npu0_mb": 0,
        "peak_hbm_npu1_mb": 0,
        "status": "error",
        "notes": "",
    }
    try:
        connector = aiohttp.TCPConnector(limit=max(64, conc * 2))
        async with aiohttp.ClientSession(connector=connector) as session:
            await warmup(session, url, args.model, grouped, dataset, target, args, run_id)
            contents = []
            for i in range(conc):
                if dataset == "mixed":
                    tgt = 1024 if i % 2 == 0 else 4096
                    rec = grouped[("open_qa", tgt)][i % 8]
                else:
                    rec = grouped[(dataset, target)][i % 8]
                contents.append(make_request_content(rec, run_id, i))
            wall_start = time.perf_counter()
            results = await asyncio.gather(
                *[
                    stream_one(session, url, args.model, c, args.max_tokens, timeout)
                    for c in contents
                ]
            )
            wall_end = time.perf_counter()
        wall_s = max(wall_end - wall_start, 1e-6)
        ok_res = [r for r in results if r.get("ok")]
        err_res = [r for r in results if not r.get("ok")]
        if ok_res:
            all_intervals = [iv for r in ok_res for iv in r["intervals"]]
            total_out = sum(r["out_tok"] for r in ok_res)
            row["actual_out_tok"] = round(total_out / len(ok_res), 1)
            row["ttft_ms"] = round(sum(r["ttft_ms"] for r in ok_res) / len(ok_res), 1)
            row["tpot_ms"] = round(sum(r["tpot_ms"] for r in ok_res) / len(ok_res), 2)
            row["p99_tpot_ms"] = round(percentile(all_intervals, 99), 2)
            row["tps"] = round(total_out / wall_s, 2)
            row["status"] = "ok" if not err_res else "partial"
            notes = [
                f"ok={len(ok_res)}/{len(results)}",
                f"sum_out_tok={total_out}",
                f"wall_s={wall_s:.2f}",
                f"warmup={args.warmup}(max_tok=16)",
                f"max_tokens={args.max_tokens}",
            ]
            if err_res:
                notes.append("errors=" + " | ".join(e.get("error", "")[:180] for e in err_res[:2]))
            row["notes"] = redact("; ".join(notes))
        else:
            row["status"] = "error"
            row["notes"] = redact(
                "all failed: "
                + " | ".join(e.get("error", "")[:200] for e in err_res[:3])
            )
    except Exception as e:
        row["status"] = "error"
        row["notes"] = redact(f"bench exception: {type(e).__name__}: {e}")
    finally:
        sampler.stop()
        p0, p1 = sampler.read_peak()
        row["peak_hbm_npu0_mb"] = p0
        row["peak_hbm_npu1_mb"] = p1
    return row


async def main_async(args):
    grouped = load_prompts(args.prompts)
    csv_path = args.runs_csv
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    os.makedirs("/workspace/ascend_lab/logs/hbm", exist_ok=True)
    write_header = not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0
    concs = [int(x) for x in args.conc_list.split(",") if x.strip()]
    targets = [int(x) for x in args.target_list.split(",") if x.strip()]

    # 健康检查
    async with aiohttp.ClientSession() as s:
        async with s.get(args.base_url.rstrip("/") + "/health", timeout=10) as r:
            if r.status != 200:
                raise RuntimeError(f"server unhealthy: HTTP {r.status}")
            print(f"server health OK: {args.base_url}", flush=True)

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()
            f.flush()

        if args.dataset == "mixed":
            target_iter = targets[:1] if targets else [1024]
        else:
            target_iter = targets

        for target in target_iter:
            for conc in concs:
                ts = time.strftime("%Y%m%d-%H%M%S")
                tag = f"mixed{targets[0]}x{targets[-1]}" if args.dataset == "mixed" else str(target)
                run_id = f"{args.config_name}-{args.dataset}-{tag}-c{conc}-{ts}"
                print(f"=== run {run_id} ===", flush=True)
                row = await run_one(args, grouped, run_id, args.dataset, target, conc)
                writer.writerow(row)
                f.flush()
                print(json.dumps(row, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-name", required=True)
    ap.add_argument("--dataset", required=True, choices=["open_qa", "code_summary", "mixed"])
    ap.add_argument("--conc-list", default="1,4,8")
    ap.add_argument("--target-list", default="1024,4096")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--timeout-s", type=float, default=600.0)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="qwen3.6-35b-a3b")
    ap.add_argument("--prompts", default="/workspace/ascend_lab/results/prompts.jsonl")
    ap.add_argument("--runs-csv", default="/workspace/ascend_lab/results/runs.csv")
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
