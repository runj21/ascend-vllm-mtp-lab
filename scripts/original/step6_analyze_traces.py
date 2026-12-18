#!/usr/bin/env python3
"""Analyze step6 closure traces (graph/MTP with batched 8192) for device-state and host-API metrics.
Reuses the parsing logic of analyze_step3_traces.py but parameterized by trace dir.
"""
import csv, glob, json, os, re, sys
from collections import defaultdict

LAB = "/workspace/ascend_lab"


def classify(n):
    n = n.lower()
    if re.search(r"allreduce|allgather|hcom_|communication", n): return "TP通信"
    if re.search(r"groupedmatmul|moeinitrouting|moegatingtopk|moetokenunpermute|expert", n): return "MoE"
    if re.search(r"attention|gateddeltarule|causalconv|fused_gdn_gating|gather_ssm|scatter_ssm", n): return "Attention/GDN"
    if re.search(r"argmax|rejection|scatterupdate|indexselect|aclnnindex_|gather|embedding", n): return "Sampler/Scatter"
    return "其他"


def analyze(trace_root, result_json):
    op_file = glob.glob(trace_root + "/**/mindstudio_profiler_output/op_summary*.csv", recursive=True)
    tt_file = glob.glob(trace_root + "/**/mindstudio_profiler_output/task_time*.csv", recursive=True)
    api_file = glob.glob(trace_root + "/**/mindstudio_profiler_output/api_statistic*.csv", recursive=True)
    trace_file = glob.glob(trace_root + "/**/mindstudio_profiler_output/msprof_*.json", recursive=True)
    if not (op_file and api_file and trace_file):
        return {"error": "missing profiler output", "op": len(op_file), "api": len(api_file), "trace": len(trace_file)}

    total_dur = 0.0
    with open(op_file[0], newline="", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            try: total_dur += float(row.get("Task Duration(us)") or 0)
            except Exception: pass

    api_time = defaultdict(float); api_cnt = defaultdict(int)
    with open(api_file[0], newline="", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            try: t = float(row.get("Time(us)") or 0)
            except Exception: t = 0.0
            api_time[row["API Name"]] += t
            api_cnt[row["API Name"]] += int(row.get("Count") or 0)

    events = json.load(open(trace_file[0], encoding="utf-8", errors="replace"))
    tname = {}
    for e in events:
        if e.get("ph") == "M" and e.get("name") == "thread_name":
            tname[(e.get("pid"), e.get("tid"))] = e.get("args", {}).get("name", "")
    state_dur = defaultdict(float)
    for e in events:
        if e.get("ph") != "X" or not e.get("dur"): continue
        nm = tname.get((e.get("pid"), e.get("tid")), "")
        if nm in ("Computing", "Free", "Communication"):
            state_dur[nm] += float(e["dur"])
    state_total = sum(state_dur.values())
    free_ratio = state_dur.get("Free", 0.0) / state_total if state_total else 0.0

    busy = 0.0; span = 0.0
    if tt_file:
        iv = []
        with open(tt_file[0], newline="", encoding="utf-8", errors="replace") as f:
            for row in csv.DictReader(f):
                if row.get("kernel_type", "") in ("PROFILING_ENABLE", "N/A", ""): continue
                try:
                    s = float(row["task_start(us)"]); e = float(row["task_stop(us)"])
                except Exception: continue
                if e > s: iv.append((s, e))
        iv.sort(); merged = []
        for s, e in iv:
            if not merged or s > merged[-1][1]: merged.append([s, e])
            else: merged[-1][1] = max(merged[-1][1], e)
        if merged:
            span = merged[-1][1] - merged[0][0]
            busy = sum(e - s for s, e in merged)

    client = {}
    if result_json and os.path.exists(result_json):
        client = json.load(open(result_json, encoding="utf-8"))

    return {
        "op_rows_total_ms": round(total_dur / 1000.0, 2),
        "trace_span_s": round(span / 1e6, 3),
        "busy_s": round(busy / 1e6, 3),
        "idle_ratio": round((span - busy) / span, 4) if span else None,
        "device_state_dur_ms": {k: round(v / 1000.0, 2) for k, v in state_dur.items()},
        "device_free_ratio": round(free_ratio, 4),
        "api": {
            "launch_cnt": api_cnt.get("aclrtLaunchKernelWithHostArgs", 0),
            "launch_ms": round(api_time.get("aclrtLaunchKernelWithHostArgs", 0) / 1000.0, 2),
            "sync_event_cnt": api_cnt.get("aclrtSynchronizeEvent", 0),
            "sync_event_ms": round(api_time.get("aclrtSynchronizeEvent", 0) / 1000.0, 2),
            "sync_stream_cnt": api_cnt.get("aclrtSynchronizeStreamWithTimeout", 0),
            "sync_stream_ms": round(api_time.get("aclrtSynchronizeStreamWithTimeout", 0) / 1000.0, 2),
            "mdl_exec_cnt": api_cnt.get("aclmdlRIExecuteAsync", 0),
        },
        "client": {k: client.get(k) for k in ("wall_s", "ttft_ms_mean", "tpot_ms_mean", "tps", "out_tok_sum", "conc")},
    }


def main():
    jobs = [
        ("graph_on_batched8192", LAB + "/traces/closure_graph_e2", LAB + "/results/closure_graph_profile.json"),
        ("mtp_batched_8192", LAB + "/traces/closure_mtp_e2", LAB + "/results/closure_mtp_profile.json"),
    ]
    out = {}
    for name, tdir, rj in jobs:
        print("analyzing", name, flush=True)
        out[name] = analyze(tdir, rj)
    path = LAB + "/results/closure_trace_metrics.json"
    json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("wrote", path)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
