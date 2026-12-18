import json
import os
import platform
import sys

print("=== Python ===")
print("executable:", sys.executable)
print("version:", sys.version)
print("platform:", platform.platform())

print("\n=== Package versions ===")
for mod in ["torch", "torch_npu", "vllm", "vllm_ascend"]:
    try:
        m = __import__(mod)
        print(f"{mod}: {getattr(m, '__version__', 'unknown')}")
    except Exception as e:
        print(f"{mod}: IMPORT_FAILED {type(e).__name__}: {e}")

print("\n=== NPU check ===")
try:
    import torch
    import torch_npu  # noqa: F401
    avail = torch.npu.is_available()
    count = torch.npu.device_count()
    print("torch.npu.is_available():", avail)
    print("torch.npu.device_count():", count)
    if avail:
        for i in range(count):
            free, total = torch.npu.mem_get_info(i)
            gib = 1024 ** 3
            print(
                f"npu:{i} mem_get_info: free={free} ({free/gib:.2f} GiB), "
                f"total={total} ({total/gib:.2f} GiB), "
                f"used={(total-free)/gib:.2f} GiB"
            )
            print(f"npu:{i} device_name: {torch.npu.get_device_name(i)}")
except Exception as e:
    print(f"NPU_CHECK_FAILED {type(e).__name__}: {e}")

print("\n=== Qwen3.6-35B-A3B config summary ===")
cfg_path = "/workspace/shared_assets/models/Qwen/Qwen3.6-35B-A3B/config.json"
try:
    c = json.load(open(cfg_path))
    tc = c.get("text_config", {})
    vc = c.get("vision_config", {})
    print("architectures:", c.get("architectures"))
    print("model_type:", c.get("model_type"))
    print("text_config keys:", sorted(tc.keys()))
    for k in [
        "model_type", "hidden_size", "num_hidden_layers", "num_attention_heads",
        "num_key_value_heads", "head_dim", "vocab_size", "max_position_embeddings",
        "dtype", "num_experts", "num_experts_per_tok", "moe_intermediate_size",
        "full_attention_interval", "mtp_num_hidden_layers", "tie_word_embeddings",
    ]:
        if k in tc:
            print(f"text_config.{k}: {tc[k]}")
    print("top-level tie_word_embeddings:", c.get("tie_word_embeddings"))
    if vc:
        print("vision_config:", {k: vc[k] for k in list(vc)[:12]})
    print("has chat_template.jinja:", os.path.exists(os.path.join(os.path.dirname(cfg_path), "chat_template.jinja")))
except Exception as e:
    print(f"CONFIG_CHECK_FAILED {type(e).__name__}: {e}")

print("\n=== Qwen3.6-35B-A3B shard index ===")
idx_path = "/workspace/shared_assets/models/Qwen/Qwen3.6-35B-A3B/model.safetensors.index.json"
try:
    d = json.load(open(idx_path))
    wm = d.get("weight_map", {})
    shards = sorted(set(wm.values()))
    print("metadata:", d.get("metadata"))
    print("num tensors in weight_map:", len(wm))
    print("num shards:", len(shards))
    print("shards:", shards)
    missing = [s for s in shards if not os.path.exists(os.path.join(os.path.dirname(idx_path), s))]
    print("missing shard files:", missing if missing else "none")
except Exception as e:
    print(f"INDEX_CHECK_FAILED {type(e).__name__}: {e}")

print("\n=== Qwen3-0.6B files ===")
p06 = "/workspace/shared_assets/models/Qwen/Qwen3-0.6B"
try:
    print("files:", sorted(os.listdir(p06)))
    print("config.json:", json.load(open(os.path.join(p06, "config.json"))))
except Exception as e:
    print(f"QWEN06_CHECK_FAILED {type(e).__name__}: {e}")
