#!/usr/bin/env python3
"""第三步：极短 profiling 客户端。warmup -> /start_profile -> 少量请求 -> /stop_profile。"""
import argparse
import asyncio
import json
import os
import time
import uuid

import aiohttp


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
    first_token_t = None
    usage_out = None
    finish_reason = None
    try:
        async with session.post(url, json=payload, timeout=timeout) as resp:
            if resp.status != 200:
                body = await resp.text()
                return {"ok": False, "error": f"HTTP {resp.status}: {body[:300]}"}
            async for raw in resp.content:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                now = time.perf_counter()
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
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
    t_end = time.perf_counter()
    if first_token_t is None:
        first_token_t = t_end
    n_chunks = len(token_times)
    out_tok = usage_out if usage_out is not None else n_chunks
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
        "ttft_ms": round((first_token_t - t0) * 1000.0, 2),
        "tpot_ms": round(tpot, 2),
        "latency_ms": round((t_end - t0) * 1000.0, 2),
        "out_tok": out_tok,
        "chunks": n_chunks,
        "finish_reason": finish_reason,
    }


def make_content(rec, tag, i):
    nonce = uuid.uuid4().hex[:8]
    return f"[step3 {tag} req={i} nonce={nonce}]\n" + rec["prompt"]


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-name", required=True)
    ap.add_argument("--case-name", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--target-in-tok", type=int, default=1024)
    ap.add_argument("--conc", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="qwen3.6-35b-a3b")
    ap.add_argument("--prompts", default="/workspace/ascend_lab/results/prompts.jsonl")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    grouped = load_prompts(args.prompts)
    recs = grouped[(args.dataset, args.target_in_tok)]
    url = args.base_url.rstrip("/") + "/v1/chat/completions"
    timeout = aiohttp.ClientTimeout(total=300, sock_read=300)
    connector = aiohttp.TCPConnector(limit=max(16, args.conc * 2))
    result = {
        "config_name": args.config_name,
        "case_name": args.case_name,
        "dataset": args.dataset,
        "target_in_tok": args.target_in_tok,
        "conc": args.conc,
        "max_tokens": args.max_tokens,
        "warmup": args.warmup,
    }
    async with aiohttp.ClientSession(connector=connector) as session:
        # warmup（不计入 trace）
        for w in range(args.warmup):
            content = make_content(recs[10 + (w % 2)], f"{args.case_name}-warmup{w}", 0)
            r = await stream_one(session, url, args.model, content, 16, timeout)
            if not r.get("ok"):
                print("warmup failed:", r, flush=True)
        # start profiler
        async with session.post(args.base_url.rstrip("/") + "/start_profile", timeout=60) as r:
            print("start_profile status:", r.status, flush=True)
            await r.read()
        await asyncio.sleep(0.3)
        wall_start = time.perf_counter()
        results = await asyncio.gather(
            *[
                stream_one(
                    session,
                    url,
                    args.model,
                    make_content(recs[i % 8], args.case_name, i),
                    args.max_tokens,
                    timeout,
                )
                for i in range(args.conc)
            ]
        )
        wall_end = time.perf_counter()
        # stop profiler
        async with session.post(args.base_url.rstrip("/") + "/stop_profile", timeout=120) as r:
            print("stop_profile status:", r.status, flush=True)
            await r.read()
        await asyncio.sleep(0.5)

    ok = [r for r in results if r.get("ok")]
    result["wall_s"] = round(wall_end - wall_start, 3)
    result["success"] = len(ok)
    result["total"] = len(results)
    result["results"] = results
    if ok:
        result["ttft_ms_mean"] = round(sum(r["ttft_ms"] for r in ok) / len(ok), 2)
        result["tpot_ms_mean"] = round(sum(r["tpot_ms"] for r in ok) / len(ok), 2)
        result["latency_ms_mean"] = round(sum(r["latency_ms"] for r in ok) / len(ok), 2)
        result["out_tok_sum"] = sum(r["out_tok"] for r in ok)
        result["tps"] = round(sum(r["out_tok"] for r in ok) / max(wall_end - wall_start, 1e-6), 2)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
