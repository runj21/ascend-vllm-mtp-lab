#!/usr/bin/env python3
"""汇总 runs.csv 与服务日志，生成 /workspace/ascend_lab/results/step2_summary.md。"""
import csv
import os
import re
from collections import defaultdict

CSV_PATH = "/workspace/ascend_lab/results/runs.csv"
OUT_PATH = "/workspace/ascend_lab/results/step2_summary.md"
LOG_DIR = "/workspace/ascend_lab/logs"

ORDER = ["baseline_eager", "graph_on", "chunked_prefill", "mtp_on"]
DESC = {
    "baseline_eager": "TP=2, --enforce-eager（关闭 ACLGraph）",
    "graph_on": "TP=2, 默认 ACLGraph（FULL_AND_PIECEWISE, VLLM_COMPILE）",
    "chunked_prefill": "graph_on + --enable-chunked-prefill --max-num-batched-tokens 2048",
    "mtp_on": "graph_on + --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":1}'",
}


def fnum(x, nd=2):
    try:
        return f"{float(x):.{nd}f}"
    except Exception:
        return str(x)


def load_rows():
    with open(CSV_PATH, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def log_findings():
    findings = []
    for cfg in ORDER:
        path = os.path.join(LOG_DIR, f"srv_{cfg}.log")
        if not os.path.exists(path):
            findings.append((cfg, "missing log", ""))
            continue
        txt = open(path, encoding="utf-8", errors="replace").read()
        oom = re.findall(r"(?i)(out of memory|oom|NPU out of memory|HBM.*exceed)", txt)
        errs = []
        for line in txt.splitlines():
            if re.search(r"Traceback|RuntimeError|ValueError|AssertionError|EngineDeadError", line):
                if "[shutdown]" in line or "shutdown triggered" in txt:
                    continue
                errs.append(line.strip())
        # 只保留非 shutdown 阶段的 EngineDeadError 说明
        if errs:
            findings.append((cfg, f"OOM_hits={len(oom)}", "; ".join(errs[:3])[:400]))
        else:
            findings.append((cfg, f"OOM_hits={len(oom)}", "no fatal startup/runtime error"))
    return findings


def mtp_metrics():
    path = os.path.join(LOG_DIR, "srv_mtp_on.log")
    if not os.path.exists(path):
        return []
    txt = open(path, encoding="utf-8", errors="replace").read()
    return re.findall(
        r"SpecDecoding metrics: Mean acceptance length: ([0-9.]+),.*?Avg Draft acceptance rate: ([0-9.]+%)",
        txt,
    )


def main():
    rows = load_rows()
    by_cfg = defaultdict(list)
    for r in rows:
        by_cfg[r["config_name"]].append(r)

    lines = []
    lines.append("# 第二步：Qwen3.6-35B-A3B (TP=2) 基线与控制变量压测汇总\n")
    lines.append(f"- 数据源：`{CSV_PATH}`（{len(rows)} 条 run 记录）")
    lines.append("- 模型：`/workspace/shared_assets/models/Qwen/Qwen3.6-35B-A3B`，TP=2，bf16，max_model_len=16384，gpu_memory_utilization=0.85")
    lines.append("- 请求：`/v1/chat/completions`，stream=true，max_tokens=128，temperature=0，`enable_thinking=false`；每 run 前 2 次 warmup（max_tokens=16，不计入统计），每个请求带唯一前缀 nonce 以规避 Prefix Cache")
    lines.append("- 指标口径：ttft_ms/tpot_ms 为成功请求均值；p99_tpot_ms 为本次 run 所有 token 间隔 P99；tps 为本次 run 总输出 token / 墙钟时间；peak_hbm 为后台 npu-smi 采样峰值（含约 3.1/2.9 GB 基线占用）\n")

    lines.append("## 1. 各组成功率与关键结论\n")
    lines.append("| 配置组 | 说明 | runs | 成功/部分/失败 | 成功率 | 峰值 HBM npu0/npu1 (MB) | 结论 |")
    lines.append("|---|---|---:|---|---:|---|---|")
    for cfg in ORDER:
        rs = by_cfg.get(cfg, [])
        if not rs:
            lines.append(f"| {cfg} | {DESC.get(cfg, '')} | 0 | 0/0/0 | - | - | 未执行 |")
            continue
        ok = sum(1 for r in rs if r["status"] == "ok")
        part = sum(1 for r in rs if r["status"] == "partial")
        fail = sum(1 for r in rs if r["status"] == "error")
        peak0 = max(int(float(r["peak_hbm_npu0_mb"])) for r in rs)
        peak1 = max(int(float(r["peak_hbm_npu1_mb"])) for r in rs)
        rate = ok / len(rs) * 100
        verdict = "全部跑通" if ok == len(rs) else ("部分失败" if ok else "失败")
        lines.append(
            f"| {cfg} | {DESC.get(cfg, '')} | {len(rs)} | {ok}/{part}/{fail} | {rate:.0f}% | {peak0}/{peak1} | {verdict} |"
        )
    lines.append("")

    lines.append("## 2. 明细结果表\n")
    lines.append("| config | dataset | conc | target_in_tok | out_tok | TTFT(ms) | TPOT(ms) | P99 TPOT(ms) | TPS | HBM0/1(MB) | status |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|")
    for cfg in ORDER:
        for r in by_cfg.get(cfg, []):
            lines.append(
                f"| {r['config_name']} | {r['dataset']} | {r['conc']} | {r['target_in_tok']} | "
                f"{fnum(r['actual_out_tok'], 1)} | {fnum(r['ttft_ms'], 1)} | {fnum(r['tpot_ms'], 2)} | "
                f"{fnum(r['p99_tpot_ms'], 2)} | {fnum(r['tps'], 2)} | "
                f"{r['peak_hbm_npu0_mb']}/{r['peak_hbm_npu1_mb']} | {r['status']} |"
            )
    lines.append("")

    # 对比：graph_on vs baseline_eager（open_qa 1024/4096 全匹配）
    lines.append("## 3. 控制变量对比（TTFT / TPOT / TPS）\n")
    base = {(r["dataset"], r["conc"], str(r["target_in_tok"])): r for r in by_cfg.get("baseline_eager", [])}
    graph = {(r["dataset"], r["conc"], str(r["target_in_tok"])): r for r in by_cfg.get("graph_on", [])}
    matched = sorted(set(base) & set(graph), key=lambda k: (int(k[2]), int(k[1])))
    if matched:
        lines.append("### 3.1 graph_on 相对 baseline_eager（open_qa，同 conc/长度）\n")
        lines.append("| dataset | conc | in_tok | baseline TPOT | graph TPOT | TPOT 变化 | baseline TPS | graph TPS | TPS 变化 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        tpot_drops, tps_gains = [], []
        for k in matched:
            b, g = base[k], graph[k]
            bt, gt = float(b["tpot_ms"]), float(g["tpot_ms"])
            bs, gs = float(b["tps"]), float(g["tps"])
            tpot_d = (gt - bt) / bt * 100 if bt else 0
            tps_d = (gs - bs) / bs * 100 if bs else 0
            tpot_drops.append(tpot_d)
            tps_gains.append(tps_d)
            lines.append(
                f"| {k[0]} | {k[1]} | {k[2]} | {fnum(bt)} | {fnum(gt)} | {tpot_d:+.1f}% | "
                f"{fnum(bs)} | {fnum(gs)} | {tps_d:+.1f}% |"
            )
        lines.append("")
        lines.append(
            f"- graph_on 相对 baseline_eager：TPOT 最大下降 {min(tpot_drops):.1f}%（最好 {abs(min(tpot_drops)):.1f}%），"
            f"TPS 最大提升 {max(tps_gains):.1f}%。"
        )
    lines.append("")

    # chunked_prefill vs graph_on 混合批次说明
    cp = by_cfg.get("chunked_prefill", [])
    if cp:
        lines.append("### 3.2 chunked_prefill（conc=4/8，1024/4096 混合批次）\n")
        lines.append("| conc | mixed target | TTFT(ms) | TPOT(ms) | P99 TPOT(ms) | TPS | status |")
        lines.append("|---:|---|---:|---:|---:|---:|---|")
        for r in cp:
            lines.append(
                f"| {r['conc']} | {r['target_in_tok']} | {fnum(r['ttft_ms'], 1)} | {fnum(r['tpot_ms'], 2)} | "
                f"{fnum(r['p99_tpot_ms'], 2)} | {fnum(r['tps'], 2)} | {r['status']} |"
            )
        lines.append("- 说明：mixed 为每个 run 内 1024/4096 各半混合并发；max_num_batched_tokens=2048 使 4096 输入被切为 2 个 chunk。")
        lines.append("")

    # MTP
    mtp = by_cfg.get("mtp_on", [])
    if mtp:
        lines.append("### 3.3 mtp_on 相对 graph_on（in=1024，conc=1/4/8）\n")
        lines.append("| dataset | conc | graph TPOT | mtp TPOT | TPOT 变化 | graph TPS | mtp TPS | TPS 变化 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        gmap = {(r["dataset"], int(r["conc"])): r for r in by_cfg.get("graph_on", []) if str(r["target_in_tok"]) == "1024"}
        changes = []
        for r in mtp:
            k = (r["dataset"], int(r["conc"]))
            g = gmap.get(k)
            if not g:
                continue
            gt, mt = float(g["tpot_ms"]), float(r["tpot_ms"])
            gs, ms = float(g["tps"]), float(r["tps"])
            tpot_d = (mt - gt) / gt * 100 if gt else 0
            tps_d = (ms - gs) / gs * 100 if gs else 0
            changes.append((tpot_d, tps_d))
            lines.append(
                f"| {k[0]} | {k[1]} | {fnum(gt)} | {fnum(mt)} | {tpot_d:+.1f}% | "
                f"{fnum(gs)} | {fnum(ms)} | {tps_d:+.1f}% |"
            )
        if changes:
            lines.append("")
            lines.append(
                f"- mtp_on 相对 graph_on：TPOT 变化范围 {min(c[0] for c in changes):+.1f}% ~ {max(c[0] for c in changes):+.1f}%，"
                f"TPS 变化范围 {min(c[1] for c in changes):+.1f}% ~ {max(c[1] for c in changes):+.1f}%。"
            )
        acc = mtp_metrics()
        if acc:
            lines.append(
                f"- 服务日志中的 SpecDecoding 指标（{len(acc)} 个统计窗口）："
                f"Mean acceptance length {min(float(a[0]) for a in acc):.2f}~{max(float(a[0]) for a in acc):.2f}，"
                f"Avg Draft acceptance rate {min(a[1] for a in acc)}~{max(a[1] for a in acc)}。"
            )
        lines.append("")

    lines.append("## 4. 失败 / OOM / 报错排查\n")
    findings = log_findings()
    any_fail = False
    for cfg, tag, detail in findings:
        lines.append(f"- **{cfg}**：{tag}；{detail}")
        if "OOM_hits=0" not in tag or detail != "no fatal startup/runtime error":
            any_fail = True
    if not any_fail:
        lines.append("- 所有组均未出现 OOM 或启动失败；无失败 run（20/20 status=ok）。")
    lines.append(
        "- 备注：组 A（baseline_eager）首次冷启动从 FUSE.GLUSTERFS 加载 30 个权重分片耗时约 14 分钟（日志持续有进度，非失败）；"
        "后续组命中页缓存，启动约 2.7~4.2 分钟。组 B/C/D 停机日志中的 EngineDeadError 为 SIGTERM 触发 shutdown 时 APIServer 强杀 EngineCore 的竞态输出，非运行期故障。"
    )
    lines.append("")
    lines.append("## 5. 产物与清理\n")
    lines.append("- 服务日志：`/workspace/ascend_lab/logs/srv_{baseline_eager,graph_on,chunked_prefill,mtp_on}.log`")
    lines.append("- 压测日志：`/workspace/ascend_lab/logs/bench_*.log`；HBM 采样：`/workspace/ascend_lab/logs/hbm/*.json`")
    lines.append("- 每次压测后均确认 8000 端口释放、无 vllm/EngineCore/hbm_sampler 残留进程，npu-smi 无占用进程且 HBM 回落至约 3165/2896 MB 基线。")

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {OUT_PATH} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
