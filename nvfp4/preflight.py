"""Validate the fixed inputs, native stack and unquantized checkpoint tensors before serving."""
import json
import math
import platform
import shutil
import struct
import sys
from collections import Counter
from importlib import metadata
from pathlib import Path

import torch
import vllm
from PIL import Image
from transformers import AutoConfig, AutoProcessor
from vllm._version import commit_id

from bench.data import verify
from bench.files import CONFIG, DATA, ROOT, digest, encode, file_hash, jsonl, keyed, read, rows, write
from bench.inputs import body_for, message
from bench.server import gpu
from .snapshot import MODEL, REVISION

HUB = Path.home()/".cache/huggingface/hub"
Q = read(ROOT/"sources.json")["models"]["Q1"]
QPATH = HUB/("models--"+Q["id"].replace("/","--"))/"snapshots"/Q["revision"]
NPATH = HUB/("models--"+MODEL.replace("/","--"))/"snapshots"/REVISION


def check_inputs(c):
    torch.set_num_threads(2)
    contract = read(CONFIG/"request.json")
    p = AutoProcessor.from_pretrained(NPATH, local_files_only=True, trust_remote_code=False)
    qp = AutoProcessor.from_pretrained(QPATH, local_files_only=True, trust_remote_code=False)
    assert type(p) is type(qp)
    frozen = keyed(rows(DATA/"input_metadata.jsonl"))
    details = []
    for page in rows(DATA/"dev_manifest.jsonl") + rows(DATA/"eval_manifest.jsonl"):
        with Image.open(ROOT/page["image_path"]) as im:
            rgb = im.convert("RGB")
        text = p.apply_chat_template(message(page["question"], contract, {"type":"image"}), tokenize=False, add_generation_prompt=True)
        batch = p(text=[text], images=[rgb], return_tensors="pt", images_kwargs=contract["mm_processor_kwargs"])
        grid = batch.image_grid_thw[0].tolist()
        ids = batch.input_ids[0].tolist()
        visuals = math.prod(grid)//p.image_processor.merge_size**2
        assert visuals == ids.count(p.tokenizer.convert_tokens_to_ids("<|image_pad|>"))
        actual = {"grid_thw":grid, "visual_tokens":visuals, "prompt_tokens":len(ids),
                  "processed_size":[grid[2]*p.image_processor.patch_size, grid[1]*p.image_processor.patch_size],
                  "rendered_chat_sha256":digest(text.encode()), "token_ids_sha256":digest(encode(ids)),
                  "pixels_sha256":digest(batch.pixel_values.contiguous().numpy().tobytes())}
        base = frozen[page["sample_id"]]
        body = body_for(page, contract)[0]
        details.append({"sample_id":page["sample_id"], "N1":actual, "Q1":base["Q1"], "inputs_equal":actual==base["Q1"],
                        "body_sha256":digest(body), "canonical_body_equal":digest(body)==base["request_sha256"]==file_hash(ROOT/"artifacts/bodies"/(base["request_sha256"]+".json"))})
    jsonl(c/"input-comparison.jsonl", details)
    qg,ng = [read(p/"generation_config.json") for p in (QPATH,NPATH)]
    ids = {k:[getattr(x.tokenizer,k) for x in (qp,p)] for k in ("all_special_ids","bos_token_id","eos_token_id","pad_token_id")}
    qc,nc = [AutoConfig.from_pretrained(x,local_files_only=True,trust_remote_code=False) for x in (QPATH,NPATH)]
    checks = {"manifest":verify(), "pages":len(details), "all_inputs_equal":all(r["inputs_equal"] and r["canonical_body_equal"] for r in details),
              "tokenizer_vocab_equal":p.tokenizer.get_vocab()==qp.tokenizer.get_vocab(), "special_tokens":ids,
              "special_tokens_equal":all(a==b for a,b in ids.values()), "architectures":[qc.architectures,nc.architectures],
              "special_config_tokens_equal":all(getattr(qc,k)==getattr(nc,k) for k in ("image_token_id","vision_start_token_id","vision_end_token_id","video_token_id")),
              "generation_differences":{k:[qg.get(k),ng.get(k)] for k in qg.keys()|ng.keys() if qg.get(k)!=ng.get(k)},
              "generation_contract":contract["generation"], "processor_class":type(p).__name__,
              "common_metadata_sha256":{f.name:[file_hash(QPATH/f.name),file_hash(f)] for f in NPATH.iterdir() if f.suffix==".json" and (QPATH/f.name).is_file()}}
    write(c/"input-check.json",checks)
    assert checks["all_inputs_equal"] and checks["tokenizer_vocab_equal"] and checks["special_tokens_equal"] and checks["special_config_tokens_equal"]
    assert qc.architectures==nc.architectures==["Qwen3VLForConditionalGeneration"] and set(checks["generation_differences"]) <= {"transformers_version"}


def installed(c):
    from vllm.model_executor.kernels.linear.nvfp4.cutlass import CutlassNvFp4LinearKernel
    from vllm.model_executor.kernels.linear.nvfp4.flashinfer import FlashInferCutlassNvFp4LinearKernel, FlashInferB12xNvFp4LinearKernel
    from vllm.config.kernel import KernelConfig
    site = Path(vllm.__file__).parent
    sources = list((site/"model_executor/kernels/linear/nvfp4").glob("*.py")) + [site/p for p in
              ("model_executor/kernels/linear/__init__.py","config/kernel.py","model_executor/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_nvfp4.py")]
    for path in sources:
        dest = c/"source/installed"/path.relative_to(site)
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,dest)
    arch = torch.cuda.get_device_capability()
    kernels = {k.__name__:k.is_supported(arch[0]*10+arch[1]) for k in (FlashInferCutlassNvFp4LinearKernel,FlashInferB12xNvFp4LinearKernel,CutlassNvFp4LinearKernel)}
    conf = KernelConfig(linear_backend_per_quant={"nvfp4_w4a4":"cutlass"})
    data = {"gpu":gpu(),"scope":"desktop-shared WSL2","capability":arch,"kernel":platform.release(),"python":platform.python_version(),
            "vllm":metadata.version("vllm"),"vllm_wheel_commit":commit_id,"source_commit":read(ROOT/"sources.json")["vllm"]["commit"],
            "torch":torch.__version__,"cuda":torch.version.cuda,"support_checks":kernels,
            "custom_ops":{k:hasattr(torch.ops._C,k) for k in ("cutlass_scaled_fp4_mm","scaled_fp4_quant","scaled_fp4_quant_out")},
            "schema_checked_override":conf.linear_backend_per_quant,"installed_sha256":{str(p.relative_to(site)):file_hash(p) for p in sources}}
    write(c/"environment.json",data)
    assert data["source_commit"]=="62d4bc3c7e33b1b6c906e233e6af2d3506c482ca" and data["source_commit"].startswith(commit_id.lstrip("g"))
    assert data["vllm"]=="0.34.0" and arch==(12,0)
    old=read(ROOT/"artifacts/encoder-compile-compatible/20261125T061619Z-b2d6d124eb/environment.json")
    assert data["torch"]==old["torch"] and data["cuda"]==old["cuda"] and data["python"]=="3.12.3" and "610.88" in data["gpu"]["device"]


def tensors(path):
    import hashlib
    result, scales = {}, {}
    for shard in sorted(path.glob("*.safetensors")):
        with shard.open("rb") as f:
            size = struct.unpack("<Q",f.read(8))[0]
            head = json.loads(f.read(size))
            for name,t in head.items():
                if name == "__metadata__":
                    continue
                key = name.removeprefix("model.")
                a,b = t["data_offsets"]
                if key.endswith(("input_global_scale","weight_global_scale")) and b-a==4 and t["dtype"]=="F32":
                    f.seek(8+size+a)
                    scales[key] = struct.unpack("<f",f.read(4))[0]
                if not any(k in key for k in ("visual.","embed_tokens.","lm_head.")):
                    continue
                f.seek(8+size+a)
                h = hashlib.sha256()
                remaining = b-a
                while remaining:
                    block = f.read(min(8<<20,remaining))
                    if not block:
                        raise IOError(shard)
                    h.update(block)
                    remaining -= len(block)
                result[key] = {"dtype":t["dtype"],"shape":t["shape"],"sha256":h.hexdigest()}
    return result,scales


def weights(c):
    snap=read(c/"provenance/snapshot.json")
    assert snap["path"]==str(NPATH) and snap["revision"]==REVISION
    qt,_=tensors(QPATH)
    nt,sc=tensors(NPATH)
    assert qt and nt
    comparison={k:{"Q1":qt.get(k),"N1":nt.get(k),"equal":qt.get(k)==nt.get(k)} for k in sorted(qt.keys()|nt.keys())}
    write(c/"provenance/unquantized-tensors.json",comparison)
    groups={}
    for group, components in {"qkv":["q_proj","k_proj","v_proj"],"gate_up":["gate_proj","up_proj"]}.items():
        for i in range(36):
            family="self_attn" if group=="qkv" else "mlp"
            for scale in ("input_global_scale","weight_global_scale"):
                keys=[f"language_model.layers.{i}.{family}.{part}.{scale}" for part in components]
                vals=[sc[k] for k in keys]
                groups[f"{i}/{group}/{scale}"]={"checkpoint_keys":keys,"values":vals,"differ":len(set(vals))!=1}
    write(c/"provenance/fused-scales.json",groups)
    write(c/"provenance/weight-check.json",{"compared_unquantized":len(comparison),"equal":sum(r["equal"] for r in comparison.values()),
          "scope":"visual backbone, mergers, embeddings and LM head; byte identity in the published checkpoints",
          "disagreeing_fused_scales":dict(Counter(k.split("/",1)[1] for k,v in groups.items() if v["differ"])),
          "unknown":"Exact source revision of community checkpoint's parent"})
    assert all(x["Q1"] and x["N1"] and x["Q1"]["dtype"]==x["N1"]["dtype"] and x["Q1"]["shape"]==x["N1"]["shape"] for x in comparison.values())


if __name__ == "__main__":
    c=Path(sys.argv[1]).resolve()
    if sys.argv[2]=="inputs":
        installed(c)
        check_inputs(c)
    else:
        weights(c)
