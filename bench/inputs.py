import base64
import math
import time

from .acquire import RAW
from .files import ART, CONFIG, DATA, ROOT, digest, encode, file_hash, jsonl, read, rows, write


def message(question, contract, image_content):
    return [{"role": "user", "content": [image_content, {"type": "text", "text": contract["instruction"] + "\n" + question}]}]


def body_for(record, contract):
    start = time.perf_counter_ns()
    raw = (ROOT / record["image_path"]).read_bytes()
    if digest(raw) != record["image_sha256"]:
        raise ValueError(f"changed image {record['sample_id']}")
    loaded = time.perf_counter_ns()
    uri = "data:" + record["mime"] + ";base64," + base64.b64encode(raw).decode("ascii")
    body = encode({"model": contract["alias"], "messages": message(record["question"], contract, {
        "type": "image_url", "image_url": {"url": uri}}), **contract["generation"],
        "stream": True, "stream_options": {"include_usage": True}})
    return body, {"file_read_and_verify_ns": loaded-start, "request_build_ns": time.perf_counter_ns()-loaded}


def offline():
    import torch
    from PIL import Image
    from transformers import AutoProcessor, __version__

    torch.set_num_threads(2)
    contract = read(CONFIG / "request.json")
    processors = {k: AutoProcessor.from_pretrained(RAW / "models" / k, local_files_only=True) for k in ("B0", "Q1")}
    dev = rows(DATA / "dev_manifest.jsonl")
    records = dev + rows(DATA / "eval_manifest.jsonl")
    output = []
    for r in records:
        with Image.open(ROOT / r["image_path"]) as image:
            rgb = image.convert("RGB")
        result = {}
        for variant, proc in processors.items():
            text = proc.apply_chat_template(message(r["question"], contract, {"type": "image"}),
                                            tokenize=False, add_generation_prompt=True)
            batch = proc(text=[text], images=[rgb], return_tensors="pt",
                         images_kwargs=contract["mm_processor_kwargs"])
            grid = batch.image_grid_thw[0].tolist()
            ids = batch.input_ids[0].tolist()
            visual = math.prod(grid) // proc.image_processor.merge_size**2
            if visual != ids.count(proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")):
                raise ValueError("visual-token expansion differs from grid")
            result[variant] = {"grid_thw": grid, "visual_tokens": visual, "prompt_tokens": len(ids),
                               "processed_size": [grid[2]*proc.image_processor.patch_size, grid[1]*proc.image_processor.patch_size],
                               "rendered_chat_sha256": digest(text.encode()), "token_ids_sha256": digest(encode(ids)),
                               "pixels_sha256": digest(batch.pixel_values.contiguous().numpy().tobytes())}
        body, prep = body_for(r, contract)
        output.append({"sample_id": r["sample_id"], "image_sha256": r["image_sha256"], "request_sha256": digest(body),
                       "B0": result["B0"], "Q1": result["Q1"], "variants_equal": result["B0"] == result["Q1"],
                       "transformers": __version__, "offline_provenance": "pinned AutoProcessor on CPU"})
    jsonl(DATA / "input_metadata.jsonl", output)
    maximum = max(x["B0"]["prompt_tokens"] for x in output)
    cap = contract["generation"]["max_tokens"]
    block, seqs = 64, 4
    ctx = math.ceil((maximum + cap) / block) * block
    text_cfg = read(RAW / "models/B0/config.json")["text_config"]
    kv_per_token = 2 * 2 * text_cfg["num_hidden_layers"] * text_cfg["num_key_value_heads"] * text_cfg["head_dim"]
    min_bytes = kv_per_token * (ctx + block) * seqs
    quantum = 256 << 20
    kv_bytes = math.ceil(min_bytes / quantum) * quantum
    by_size = sorted(output[:len(dev)], key=lambda x: (x["B0"]["visual_tokens"], x["sample_id"]))
    def spread(n):
        return [by_size[round(i*(len(by_size)-1)/(n-1))]["sample_id"] for i in range(n)]
    workload = {"manifest_sha256": file_hash(DATA / "manifest.sha256"), "inputs_sha256": file_hash(DATA / "input_metadata.jsonl"),
                "contract_sha256": file_hash(CONFIG / "request.json"), "max_prompt_tokens": maximum,
                "max_model_len": ctx, "output_cap": cap, "block_size": block, "max_num_seqs": seqs,
                "kv_bytes_per_token": kv_per_token, "kv_cache_memory_bytes": kv_bytes,
                "kv_derivation": "Four maximum-length requests plus one spare block per slot, round up to 256 MiB",
                "warmup": spread(4), "profile": spread(5), "q1_inputs_equal": all(x["variants_equal"] for x in output)}
    write(CONFIG / "workload.json", workload)
    return workload
