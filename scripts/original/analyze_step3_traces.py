#!/usr/bin/env python3
"""解析第三步 profiling 结果：端到端指标、设备 Free/Compute、Top-10 算子、同步/发射统计。"""
import csv
import glob
import json
import os
import re
from collections import defaultdict

TRACE_ROOT = "/workspace/ascend_lab/traces"
RESULT_ROOT = "/workspace/ascend_lab/results"
CASES = [
    ("graph_on", "caseA", "open_qa", 4, 1024, "step3_graph/caseA_openqa_c4_1024", "step3_graph_caseA.json"),
    ("graph_on", "caseB", "code_summary", 8, 1024, "step3_graph/caseB_codesum_c8_1024", "step3_graph_caseB.json"),
    ("mtp_on", "caseA", "open_qa", 4, 1024, "step3_mtp/caseA_openqa_c4_1024", "step3_mtp_caseA.json"),
    ("mtp_on", "caseB", "code_summary", 8, 1024, "step3_mtp/caseB_codesum_c8_1024", "step3_mtp_caseB.json"),
]


def classify(op_name):
    n = op_name.lower()
    if re.search(r"allreduce|allgather|hcom_|communication", n):
        return "TP 通信/AllReduce"
    if re.search(r"groupedmatmul|moeinitrouting|moegatingtopk|moetokenunpermute|expert", n):
        return "MoE/专家"
    if re.search(r"attention|gateddeltarule|causalconv|fused_gdn_gating|gather_ssm|scatter_ssm|split_qkv", n):
        return "Attention/GDN"
    if re.search(r"argmax|rejection|scatterupdate|indexselect|aclnnindex_|gather|embedding|inplaceindexcopy", n):
        return "Sampler/Index/Scatter(含MTP额外)"
    return "其他"


def analyze_case(root, result_json):
    op_file = glob.glob(root + "/**/mindstudio_profiler_output/op_summary*.csv", recursive=True)[0]
    tt_file = glob.glob(root + "/**/mindstudio_profiler_output/task_time*.csv", recursive=True)[0]
    api_file = glob.glob(root + "/**/mindstudio_profiler_output/api_statistic*.csv", recursive=True)[0]
    trace_file = glob.glob(root + "/**/mindstudio_profiler_output/msprof_*.json", recursive=True)[0]

    # op_summary
    agg = defaultdict(lambda: [0, 0.0])
    total_dur = 0.0
    n_rows = 0
    with open(op_file, newline="", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            n_rows += 1
            try:
                d = float(row["Task Duration(us)"] or 0)
            except Exception:
                d = 0.0
            k = row["Op Name"] or row["OP Type"]
            agg[k][0] += 1
            agg[k][1] += d
            total_dur += d

    cat = defaultdict(float)
    cat_cnt = defaultdict(int)
    for k, (c, d) in agg.items():
        g = classify(k)
        cat[g] += d
        cat_cnt[g] += c

    top10 = sorted(agg.items(), key=lambda x: -x[1][1])[:10]

    # task_time union busy/idle
    iv = []
    with open(tt_file, newline="", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            kt = row.get("kernel_type", "")
            if kt in ("PROFILING_ENABLE", "N/A", ""):
                continue
            try:
                s = float(row["task_start(us)"])
                e = float(row["task_stop(us)"])
            except Exception:
                continue
            if e > s:
                iv.append((s, e))
    iv.sort()
    merged = []
    for s, e in iv:
        if not merged or s > merged[-1][1]:
            merged.append([s, e])
        else:
            merged[-1][1] = max(merged[-1][1], e)
    span_us = merged[-1][1] - merged[0][0] if merged else 0.0
    busy_us = sum(e - s for s, e in merged)
    idle_ratio = (span_us - busy_us) / span_us if span_us else 0.0

    # api_statistic
    api_time = defaultdict(float)
    api_cnt = defaultdict(int)
    with open(api_file, newline="", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            try:
                t = float(row.get("Time(us)") or 0)
            except Exception:
                t = 0.0
            name = row["API Name"]
            api_time[name] += t
            api_cnt[name] += int(row.get("Count") or 0)

    # trace JSON device timeline Free/Computing/Communication
    events = json.load(open(trace_file, encoding="utf-8", errors="replace"))
    tname = {}
    for e in events:
        if e.get("ph") == "M" and e.get("name") == "thread_name":
            tname[(e.get("pid"), e.get("tid"))] = e.get("args", {}).get("name", "")
    state_dur = defaultdict(float)
    for e in events:
        if e.get("ph") != "X" or not e.get("dur"):
            continue
        nm = tname.get((e.get("pid"), e.get("tid")), "")
        if nm in ("Computing", "Free", "Communication"):
            state_dur[nm] += float(e["dur"])
    state_total = sum(state_dur.values())
    free_ratio = state_dur.get("Free", 0.0) / state_total if state_total else 0.0

    res = json.load(open(result_json, encoding="utf-8"))
    out_tok = res.get("out_tok_sum", 0)
    mean_lat = res.get("latency_ms_mean", 0)
    mean_ttft = res.get("ttft_ms_mean", 0)
    decode_per_tok = (mean_lat - mean_ttft) / 31.0 if out_tok else 0

    return {
        "op_rows": n_rows,
        "total_dur_ms": total_dur / 1000.0,
        "top10": [(k, c, d / 1000.0, d / c if c else 0) for k, (c, d) in top10],
        "categories": {k: {"dur_ms": v / 1000.0, "count": cat_cnt[k], "share": v / total_dur * 100 if total_dur else 0} for k, v in cat.items()},
        "trace_span_s": span_us / 1e6,
        "busy_s": busy_us / 1e6,
        "idle_ratio": idle_ratio,
        "device_state_dur_ms": {k: v / 1000.0 for k, v in state_dur.items()},
        "device_free_ratio": free_ratio,
        "api": {
            "launch_cnt": api_cnt.get("aclrtLaunchKernelWithHostArgs", 0),
            "launch_ms": api_time.get("aclrtLaunchKernelWithHostArgs", 0) / 1000.0,
            "sync_event_cnt": api_cnt.get("aclrtSynchronizeEvent", 0),
            "sync_event_ms": api_time.get("aclrtSynchronizeEvent", 0) / 1000.0,
            "sync_stream_cnt": api_cnt.get("aclrtSynchronizeStreamWithTimeout", 0),
            "sync_stream_ms": api_time.get("aclrtSynchronizeStreamWithTimeout", 0) / 1000.0,
            "mdl_exec_cnt": api_cnt.get("aclmdlRIExecuteAsync", 0),
            "mdl_exec_ms": api_time.get("aclmdlRIExecuteAsync", 0) / 1000.0,
            "node_launch_cnt": None,
        },
        "client": {
            "wall_s": res.get("wall_s"),
            "ttft_ms": mean_ttft,
            "latency_ms": mean_lat,
            "tps": res.get("tps"),
            "out_tok": out_tok,
            "decode_ms_per_tok": decode_per_tok,
            "conc": res.get("conc"),
            "chunks": [r.get("chunks") for r in res.get("results", [])],
        },
    }


def main():
    out = {}
    for cfg, case, ds, conc, tgt, rel, rj in CASES:
        key = f"{cfg}_{case}"
        root = os.path.join(TRACE_ROOT, rel)
        print("analyzing", key, flush=True)
        out[key] = analyze_case(root, os.path.join(RESULT_ROOT, rj))
        out[key]["meta"] = {"config": cfg, "case": case, "dataset": ds, "conc": conc, "target_in_tok": tgt}

    with open(os.path.join(RESULT_ROOT, "step3_trace_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    lines = ["# 第三步 Trace 指标汇总（rank0）\n"]
    lines.append("| case | config | conc | wall(s) | TTFT(ms) | 单请求均值(ms) | decode ms/tok | TPS | 设备 Free 占比 | task_time idle 占比 | launch 次数 | syncEvent 次数 | mdlRIExecute 次数 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k, v in out.items():
        c = v["client"]
        a = v["api"]
        lines.append(
            f"| {v['meta']['case']} | {v['meta']['config']} | {v['meta']['conc']} | {c['wall_s']} | {c['ttft_ms']:.1f} | "
            f"{c['latency_ms']:.1f} | {c['decode_ms_per_tok']:.2f} | {c['tps']} | {v['device_free_ratio']*100:.1f}% | "
            f"{v['idle_ratio']*100:.1f}% | {a['launch_cnt']} | {a['sync_event_cnt']} | {a['mdl_exec_cnt']} |"
        )
    lines.append("")
    for k, v in out.items():
        c = v["client"]
        a = v["api"]
        lines.append(f"## {k} ({v['meta']['dataset']}, conc={v['meta']['conc']}, in={v['meta']['target_in_tok']})\n")
        lines.append(
            f"- 端到端：wall={c['wall_s']}s, TTFT={c['ttft_ms']:.1f}ms, 单请求均值={c['latency_ms']:.1f}ms, "
            f"decode≈{c['decode_ms_per_tok']:.2f}ms/tok, TPS={c['tps']}, out_tok={c['out_tok']}, chunks={c['chunks']}"
        )
        lines.append(
            f"- 设备时间线：Free={v['device_state_dur_ms'].get('Free',0):.1f}ms, "
            f"Computing={v['device_state_dur_ms'].get('Computing',0):.1f}ms, "
            f"Communication={v['device_state_dur_ms'].get('Communication',0):.1f}ms, Free占比={v['device_free_ratio']*100:.1f}%"
        )
        lines.append(
            f"- 主机 API：launch={a['launch_cnt']}次/{a['launch_ms']:.1f}ms, "
            f"aclrtSynchronizeEvent={a['sync_event_cnt']}次/{a['sync_event_ms']:.1f}ms, "
            f"aclrtSynchronizeStreamWithTimeout={a['sync_stream_cnt']}次/{a['sync_stream_ms']:.1f}ms, "
            f"aclmdlRIExecuteAsync={a['mdl_exec_cnt']}次/{a['mdl_exec_ms']:.1f}ms"
        )
        lines.append(f"- 每输出 token：launch={a['launch_cnt']/max(c['out_tok'],1):.2f}次, syncEvent={a['sync_event_cnt']/max(c['out_tok'],1):.3f}次")
        lines.append("- Top-10 算子（按 Task Duration 汇总）：\n")
        lines.append("| rank | op | count | sum(ms) | avg(us) |")
        lines.append("|---:|---|---:|---:|---:|")
        for i, (op, cnt, ms, avg) in enumerate(v["top10"], 1):
            lines.append(f"| {i} | {op} | {cnt} | {ms:.2f} | {avg:.1f} |")
        lines.append("\n- 分类占比：")
        for cat, d in sorted(v["categories"].items(), key=lambda x: -x[1]["dur_ms"]):
            lines.append(f"  - {cat}: {d['dur_ms']:.2f}ms, count={d['count']}, share={d['share']:.1f}%")
        lines.append("")

    with open(os.path.join(RESULT_ROOT, "step3_trace_metrics.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote step3_trace_metrics.md/json")


if __name__ == "__main__":
    main()
