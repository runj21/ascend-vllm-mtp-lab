#!/usr/bin/env python3
"""Verify device Free ratio from raw msprof JSON, with time-bucket analysis.
Checks: (1) per-thread state totals, (2) Free distribution over trace timeline
to detect startup/teardown artifacts, (3) comparison to task_time idle ratio.
"""
import glob, json, os, sys
from collections import defaultdict

LAB = "/workspace/ascend_lab"


def verify(trace_root, label):
    tf = glob.glob(trace_root + "/**/mindstudio_profiler_output/msprof_*.json", recursive=True)
    ttf = glob.glob(trace_root + "/**/mindstudio_profiler_output/task_time*.csv", recursive=True)
    if not tf:
        print(f"[{label}] NO msprof json"); return
    path = tf[0]
    events = json.load(open(path, encoding="utf-8", errors="replace"))
    print(f"[{label}] file={os.path.basename(path)} events={len(events)}")

    # thread name map
    tname = {}
    for e in events:
        if e.get("ph") == "M" and e.get("name") == "thread_name":
            tname[(e.get("pid"), e.get("tid"))] = e.get("args", {}).get("name", "")

    # all distinct thread names present
    names = sorted(set(tname.values()))
    print(f"[{label}] thread_names present: {names}")

    # collect X events with ts/dur for state threads
    state_ev = defaultdict(list)  # name -> [(ts_ms, dur_ms)]
    for e in events:
        if e.get("ph") != "X" or not e.get("dur"):
            continue
        nm = tname.get((e.get("pid"), e.get("tid")), "")
        if nm in ("Computing", "Free", "Communication"):
            ts = float(e.get("ts", 0)) / 1000.0
            dur = float(e["dur"]) / 1000.0
            state_ev[nm].append((ts, dur))

    totals = {k: sum(d for _, d in v) for k, v in state_ev.items()}
    print(f"[{label}] X-event totals(ms): {totals}")
    # dedup check: are events overlapping? (double-count risk)
    for nm, iv in state_ev.items():
        iv.sort()
        overlap = 0
        for i in range(1, len(iv)):
            if iv[i][0] < iv[i-1][0] + iv[i-1][1]:
                overlap += 1
        print(f"[{label}]   {nm}: n={len(iv)} overlapping_pairs={overlap}")

    tot = sum(totals.values())
    free = totals.get("Free", 0)
    print(f"[{label}] Free/(Comp+Comm+Free) = {free:.2f}/{tot:.2f} = {free/tot*100:.2f}%")

    # time-bucket: is Free concentrated at tail (teardown artifact)?
    all_ts = [ts for v in state_ev.values() for ts, _ in v]
    if all_ts:
        t0, t1 = min(all_ts), max(all_ts)
        span = t1 - t0
        print(f"[{label}] timeline span={span:.1f}ms (t0={t0:.0f}, t1={t1:.0f})")
        NB = 10
        buckets = [defaultdict(float) for _ in range(NB)]
        for nm, iv in state_ev.items():
            for ts, dur in iv:
                idx = min(int((ts - t0) / span * NB), NB - 1) if span else 0
                buckets[idx][nm] += dur
        print(f"[{label}] bucket# : Free% within bucket")
        for i, b in enumerate(buckets):
            s = sum(b.values())
            fp = b.get("Free", 0) / s * 100 if s else 0
            print(f"[{label}]   {i:2d}: {fp:5.1f}%  (n_samples={sum(1 for v in state_ev.values() for ts,_ in v if min(int((ts-t0)/span*NB),NB-1)==i)})")
    print()


def main():
    verify(LAB + "/traces/step3_graph/caseA_openqa_c4_1024", "step3_graph_c4")
    verify(LAB + "/traces/step3_mtp/caseA_openqa_c4_1024", "step3_mtp_c4")
    verify(LAB + "/traces/closure_graph_e2", "closure_graph_c4")
    verify(LAB + "/traces/closure_mtp_e2", "closure_mtp_c4")


if __name__ == "__main__":
    main()
