#!/usr/bin/env python3
"""生成第二步压测测试集 prompts.jsonl（长度分桶 + 任务分组 + 唯一前缀）。"""
import json
import os
import random
import uuid

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from transformers import AutoTokenizer

MODEL_DIR = "/workspace/shared_assets/models/Qwen/Qwen3.6-35B-A3B"
OUT_PATH = "/workspace/ascend_lab/results/prompts.jsonl"
LENGTHS = [1024, 4096, 8192]
DATASETS = ["open_qa", "code_summary"]
N_PER_BUCKET = 12
SEED = 20261218


def chat_token_count(tok, content: str) -> int:
    ids = tok.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )["input_ids"]
    return len(ids)


def make_filler_lines(dataset: str, rng: random.Random, tag: str):
    topics = [
        "分布式缓存", "任务调度", "存储副本", "网络拥塞控制", "日志聚合",
        "权限校验", "灰度发布", "指标采集", "消息队列", "流量回放",
        "索引压缩", "故障演练", "连接池复用", "批处理合并", "增量同步",
    ]
    lines = []
    if dataset == "open_qa":
        for i in range(600):
            topic = topics[(i + rng.randrange(len(topics))) % len(topics)]
            n1 = rng.randrange(10, 999)
            n2 = rng.randrange(10, 999)
            lines.append(
                f"记录 {tag}-{i:04d}：在 {topic} 方案的第 {i + 1} 轮评估中，"
                f"节点 {n1} 的吞吐提升了 {n2 % 37 + 1}%，延迟分位数保持在 {n1 % 90 + 5} ms 以内，"
                f"该结果来自编号 {tag}-{i:04d}-{n2} 的离线实验，并经过三次独立复核。"
            )
    else:
        for i in range(600):
            fn = f"handle_{tag}_{i:04d}"
            n1 = rng.randrange(10, 999)
            n2 = rng.randrange(10, 999)
            lines.append(
                f"def {fn}(items, limit={n1 % 50 + 1}):\n"
                f"    \"\"\"处理批次 {tag}-{i:04d}，返回过滤后的统计结果。\"\"\"\n"
                f"    total = {n2}\n"
                f"    result = []\n"
                f"    for idx, item in enumerate(items):\n"
                f"        if idx % {n1 % 7 + 2} == 0 and item is not None:\n"
                f"            result.append((idx, item, total + {i}))\n"
                f"    return result[:limit]\n"
            )
    return lines


def build_prompt(tok, dataset: str, target: int, idx: int):
    tag = f"{dataset[:4]}-{target}-{idx:02d}-{uuid.uuid4().hex[:8]}"
    if dataset == "open_qa":
        prefix = (
            f"【资料编号 {tag}】请阅读下面的实验资料，并回答问题："
            f"编号 {tag} 对应的系统中最终采用了哪一种缓存策略？请简要说明理由。\n\n资料：\n"
        )
        suffix = ""
    else:
        prefix = (
            f"【代码编号 {tag}】请总结下面 Python 代码的功能、输入输出与潜在问题，"
            f"并用三条要点回答。\n\n```python\n"
        )
        suffix = "\n```"

    rng = random.Random(f"{SEED}-{tag}")
    lines = make_filler_lines(dataset, rng, tag)
    filler = "\n".join(lines)

    # 二分查找可容纳的 filler 行数
    def total_for(k: int) -> int:
        return chat_token_count(tok, prefix + "\n".join(lines[:k]) + suffix)

    lo, hi, best = 0, len(lines), 0
    while lo <= hi:
        mid = (lo + hi) // 2
        if total_for(mid) <= target:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1

    content = prefix + "\n".join(lines[:best]) + suffix
    cur = chat_token_count(tok, content)

    # 用单 token 填充串 " x" 精确补齐；code_summary 放入合法注释行，open_qa 放文末
    gap = target - cur
    if gap > 0:
        def with_pad(n: int) -> str:
            pad = " x" * n
            if dataset == "code_summary":
                return prefix + "#" + pad + "\n" + "\n".join(lines[:best]) + suffix
            return prefix + "\n".join(lines[:best]) + pad + suffix

        lo, hi, best_n = 0, gap * 2, 0
        while lo <= hi:
            mid = (lo + hi) // 2
            if chat_token_count(tok, with_pad(mid)) <= target:
                best_n = mid
                lo = mid + 1
            else:
                hi = mid - 1
        content = with_pad(best_n)
        cur = chat_token_count(tok, content)

    return content, cur


def main():
    tok = AutoTokenizer.from_pretrained(
        MODEL_DIR, local_files_only=True, trust_remote_code=True
    )
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    records = []
    prefixes = set()
    for dataset in DATASETS:
        for target in LENGTHS:
            for idx in range(N_PER_BUCKET):
                content, actual = build_prompt(tok, dataset, target, idx)
                prefix_key = content[:80]
                assert prefix_key not in prefixes, f"duplicate prefix: {prefix_key}"
                prefixes.add(prefix_key)
                assert abs(actual - target) <= 2, (
                    f"token count mismatch: target={target}, actual={actual}"
                )
                records.append(
                    {
                        "id": f"{dataset}-{target}-{idx:02d}",
                        "dataset": dataset,
                        "target_in_tok": target,
                        "actual_in_tok": actual,
                        "prompt": content,
                    }
                )
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(records)} prompts to {OUT_PATH}")
    from collections import Counter
    cnt = Counter((r["dataset"], r["target_in_tok"]) for r in records)
    for k in sorted(cnt):
        print(k, cnt[k])


if __name__ == "__main__":
    main()
