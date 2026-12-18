#!/usr/bin/env python3
"""Generate static SVG figures for the reports. Standard library only.

Usage: python scripts/figures/gen_figures.py
Output: reports/figures/*.svg
"""
import os

FONT = "Microsoft YaHei, SimHei, PingFang SC, sans-serif"
INK = "#1f2937"
SUB = "#6b7280"
GRID = "#e5e7eb"
BG = "#ffffff"

# ---- data (from data/runs_step4.csv, runs_step5_align.csv, step3_trace_metrics.json) ----
CASES = ["caseA  open_qa c4", "caseB  code_summary c8"]
SERIES = [
    ("mtp_on baseline", "#9ca3af", {"tpot": [41.03, 35.82], "tps": [87.06, 281.86], "p99": [235.94, 218.34]}),
    ("MTP + batched 8192", "#2563eb", {"tpot": [25.93, 27.13], "tps": [215.76, 417.03], "p99": [51.39, 42.48]}),
    ("静态图 + batched 8192", "#ea580c", {"tpot": [15.59, 16.98], "tps": [214.0, 384.81], "p99": [23.89, 18.18]}),
]
PANELS = [
    ("TPOT (ms)  越低越好", "tpot", 45),
    ("TPS  越高越好", "tps", 450),
    ("p99 TPOT (ms)  越低越好", "p99", 250),
]
DEV = [
    ("静态图 c4", 39.6, 7.2, 53.2),
    ("静态图 c8", 37.3, 6.5, 56.2),
    ("MTP c4", 30.5, 5.7, 63.8),
    ("MTP c8", 32.5, 6.1, 61.5),
]


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def svg_open(w, h, title):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'font-family="{FONT}" role="img" aria-label="{esc(title)}">'
            f'<title>{esc(title)}</title>'
            f'<rect x="0" y="0" width="{w}" height="{h}" rx="14" fill="{BG}"/>')


def legend(x, y):
    out = []
    for name, color, _ in SERIES:
        out.append(f'<rect x="{x}" y="{y-9}" width="12" height="12" rx="2" fill="{color}"/>')
        out.append(f'<text x="{x+18}" y="{y+1}" font-size="12" fill="{SUB}">{esc(name)}</text>')
        x += 22 + len(name) * 8 + 24
    return "".join(out)


def fig_perf():
    W, H = 960, 600
    s = [svg_open(W, H, "配置性能对比：三方两用例三指标")]
    s.append(f'<text x="34" y="44" font-size="19" font-weight="600" fill="{INK}">配置性能对比（同口径，max_tokens=128）</text>')
    s.append(f'<text x="34" y="68" font-size="12" fill="{SUB}">唯一差异：是否开启 MTP；batched 8192 为共同基线。数据来自 runs_step4.csv / runs_step5_align.csv</text>')
    s.append(legend(34, 96))

    px_list = [34, 350, 666]
    pw = 262
    top, bottom = 140, 500
    ph = bottom - top

    for (title, key, vmax), px in zip(PANELS, px_list):
        s.append(f'<rect x="{px-10}" y="{top-40}" width="{pw+20}" height="{ph+90}" rx="10" fill="#fafafa"/>')
        s.append(f'<text x="{px}" y="{top-18}" font-size="13" font-weight="600" fill="{INK}">{esc(title)}</text>')
        # grid
        for i in range(5):
            gy = bottom - ph * i / 4
            s.append(f'<line x1="{px+30}" y1="{gy:.1f}" x2="{px+pw}" y2="{gy:.1f}" stroke="{GRID}" stroke-width="1"/>')
            s.append(f'<text x="{px+24}" y="{gy+4:.1f}" font-size="10" fill="{SUB}" text-anchor="end">{vmax*i/4:.0f}</text>')
        # groups
        group_w = (pw - 30) / 2
        bw = 20
        for gi, case in enumerate(CASES):
            gx = px + 30 + gi * group_w
            for si, (_, color, data) in enumerate(SERIES):
                v = data[key][gi]
                bh = v / vmax * ph
                bx = gx + 10 + si * (bw + 4)
                by = bottom - bh
                s.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="3" fill="{color}"/>')
                s.append(f'<text x="{bx+bw/2:.1f}" y="{by-5:.1f}" font-size="10" fill="{color}" text-anchor="middle">{v:.0f}</text>')
            s.append(f'<text x="{gx+10+1.5*bw:.1f}" y="{bottom+18}" font-size="11" fill="{SUB}" text-anchor="middle">{esc(case.split()[0])}</text>')

    s.append(f'<text x="34" y="560" font-size="11" fill="{SUB}">关键：静态图在延迟三项全面最优；MTP+E2 仅在 caseB 聚合 TPS 上领先（417 vs 385，+8.4%）。baseline caseA TTFT 为冷启动异常值，未纳入本图。</text>')
    s.append('</svg>')
    return "".join(s)


def fig_bubble():
    W, H = 780, 440
    s = [svg_open(W, H, "设备状态空泡占比")]
    s.append(f'<text x="34" y="44" font-size="19" font-weight="600" fill="{INK}">设备侧仍有 53%~64% 时间处于空泡</text>')
    s.append(f'<text x="34" y="68" font-size="12" fill="{SUB}">step3 profiler trace（batched 8192 之前）。MTP 的 Free 比静态图高约 8~10 个百分点。</text>')
    colors = [("#2563eb", "Computing"), ("#0ea5e9", "Communication"), ("#f59e0b", "Free 空泡")]
    x = 34
    for c, n in colors:
        s.append(f'<rect x="{x}" y="90" width="12" height="12" rx="2" fill="{c}"/>')
        s.append(f'<text x="{x+18}" y="101" font-size="12" fill="{SUB}">{n}</text>')
        x += 22 + len(n) * 9 + 26

    left, right = 150, 720
    barw = right - left
    y0, rowh = 140, 56
    for i, (name, comp, comm, free) in enumerate(DEV):
        y = y0 + i * rowh
        s.append(f'<text x="{left-12}" y="{y+20}" font-size="12" fill="{INK}" text-anchor="end">{esc(name)}</text>')
        vals = [(comp, "#2563eb"), (comm, "#0ea5e9"), (free, "#f59e0b")]
        cx = left
        for v, c in vals:
            w = barw * v / 100
            s.append(f'<rect x="{cx:.1f}" y="{y}" width="{w:.1f}" height="30" fill="{c}"/>')
            s.append(f'<text x="{cx+w/2:.1f}" y="{y+20}" font-size="11" fill="#ffffff" text-anchor="middle">{v:.1f}%</text>')
            cx += w
    s.append(f'<text x="34" y="404" font-size="11" fill="{SUB}">解读：即便最优静态图，设备也有一半以上时间在等待 host 喂数据。step4/5 的性能提升来自客户端 p99 的削平，尚无 batched 8192 之后的新 trace 佐证设备侧空泡是否同步下降。</text>')
    s.append('</svg>')
    return "".join(s)


def fig_reco():
    W, H = 900, 320
    s = [svg_open(W, H, "最终配置推荐")]
    s.append(f'<text x="34" y="44" font-size="19" font-weight="600" fill="{INK}">最终配置推荐：按场景选择，没有单一最优</text>')
    cards = [
        (34, "延迟敏感 / 交互式 / SLA", "#2563eb", ["静态图（关 MTP）+ batched 8192", "TPOT 15.59 / 16.98 ms", "p99 23.89 / 18.18 ms"]),
        (466, "吞吐优先 / 离线批处理", "#ea580c", ["MTP + batched 8192", "TPS 215.76 / 417.03", "接受长度约 1.9"]),
    ]
    for x, title, color, lines in cards:
        s.append(f'<rect x="{x}" y="72" width="400" height="200" rx="12" fill="#fafafa" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'<rect x="{x}" y="72" width="400" height="5" rx="2" fill="{color}"/>')
        s.append(f'<text x="{x+20}" y="108" font-size="15" font-weight="600" fill="{color}">{esc(title)}</text>')
        for j, ln in enumerate(lines):
            s.append(f'<text x="{x+20}" y="{145+j*30}" font-size="13" fill="{INK}">{esc(ln)}</text>')
    s.append(f'<text x="34" y="300" font-size="11" fill="{SUB}">不推荐 mtp_on baseline（无 batched 8192）：延迟三项与吞吐均落后。batched 8192 是两种配置都应启用的通用默认值。</text>')
    s.append('</svg>')
    return "".join(s)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.abspath(os.path.join(here, "..", ".."))
    outdir = os.path.join(repo, "reports", "figures")
    os.makedirs(outdir, exist_ok=True)
    for name, fn in [("fig1_perf_compare.svg", fig_perf),
                     ("fig2_device_bubble.svg", fig_bubble),
                     ("fig3_recommendation.svg", fig_reco)]:
        path = os.path.join(outdir, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(fn())
        print("WROTE", path)


if __name__ == "__main__":
    main()
