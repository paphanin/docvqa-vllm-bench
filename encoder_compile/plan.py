"""Seal a single comparison against the archived official FP8 configuration."""
import copy
import importlib.metadata as md
import platform
import shutil
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

from bench import server
from bench.data import verify
from bench.files import ART, CONFIG, DATA, ROOT, digest, encode, file_hash, jsonl, keyed, read, rel, rows, write
from matched_profile.analysis import payload_matches
from matched_profile.plan import check_source, load_plan, normalized_argv
from prefill_graph.campaign import differences, protected

HERE = Path(__file__).resolve().parent
ARCHIVE = ART/"prefill-graph/20261124T073503Z-0126232dcf/runs/03-pair1-Q1-0126232dcf"
WORKER = "encoder_compile.worker.EncoderWorker"
NATIVE_ARGS = server.serve_args
FLAG = "compile_mm_encoder"


def diff(q, e):
    return {k: {"Q1": v["Q1"], "E1": v["P1"]} for k,v in differences(q,e).items()}


def inventory():
    inv = protected()
    inv["prefill_graph_results"] = {rel(p):file_hash(p) for p in sorted((ART/"prefill-graph").rglob("*")) if p.is_file()}
    inv["prefill_graph_code"] = {rel(p):file_hash(p) for p in sorted((ROOT/"prefill_graph").glob("*.py"))}
    return inv


def observer_args(*args, **kwargs):
    cmd = NATIVE_ARGS(*args,**kwargs)
    pos = cmd.index("--worker-cls")+1
    assert cmd[pos] == "bench.worker.EvidenceWorker"
    cmd[pos] = WORKER
    return cmd


def initialize():
    import torch
    import vllm
    from vllm._version import commit_id
    matched = load_plan()
    check_source(matched)
    matrix = read(CONFIG/"final_comparison.yaml")
    counts = verify()
    assert (counts["dev"], counts["eval"], counts["evaluation_documents"]) == (20,200,171)
    q = matrix["configs"]["Q1"]
    archived = read(ARCHIVE/"resolved-config.json")["compilation_config"]
    assert archived[FLAG] is False and not archived["cudagraph_mm_encoder"]
    assert archived["encoder_compilation_time"] == 0 and archived["compile_ranges_endpoints"] == [8192]
    assert archived["prefill_cudagraph_capture_token_sizes"] == [1,2,4,8] and archived["decode_cudagraph_capture_request_sizes"] == [1,2,3,4]
    e = copy.deepcopy(q)
    e["compile"][FLAG] = True
    assert list(diff(q,e)) == ["compile."+FLAG]
    identity = matched["arms"]["Q1"]
    assert normalized_argv(NATIVE_ARGS(q,identity["checkpoint"],1)) == identity["base_argv"]
    package = Path(vllm.__file__).parent
    sources = ["model_executor/models/qwen3_vl.py","compilation/decorators.py","compilation/wrapper.py",
               "compilation/counter.py","compilation/piecewise_backend.py","config/compilation.py","config/vllm.py",
               "v1/worker/gpu/model_runner.py"]
    vision = (package/sources[0]).read_text()
    assert vision.count("enable_if=lambda vllm_config: vllm_config.compilation_config.compile_mm_encoder") >= 2 or (vision.count("compile_mm_encoder") >= 2 and vision.count("is_encoder=True") >= 2)
    assert all(s in (package/sources[1]).read_text() for s in ("skip_compiled","aot_compiled_fn","TorchCompileWithNoGuardsWrapper.__call__"))
    assert md.version("vllm") == "0.34.0" and torch.version.cuda == "13.0" and platform.python_version() == "3.12.3"
    nonce = uuid.uuid4().hex[:10]
    campaign = ART/"encoder-compile"/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+nonce)
    campaign.mkdir(parents=True,exist_ok=False)
    print(rel(campaign), flush=True)
    (campaign/"runtime/setup").mkdir(parents=True)
    shutil.copyfile(ART/"setup/serve-help.txt",campaign/"runtime/setup/serve-help.txt")
    dev, evaluation = (rows(DATA/n) for n in ("dev_manifest.jsonl","eval_manifest.jsonl"))
    meta = keyed(rows(DATA/"input_metadata.jsonl"))
    inputs = []
    for p in dev+evaluation:
        m=meta[p["sample_id"]]
        r={k:p[k] for k in ("sample_id","source_group","image_path","image_sha256","question_sha256","height","width")}
        r.update(processor=m["Q1"],request_path=rel(ART/"bodies"/(m["request_sha256"]+".json")),request_sha256=m["request_sha256"])
        assert payload_matches(r,p,q["contract"])
        inputs.append(r)
    jsonl(campaign/"inputs.jsonl",inputs)
    orders={"0":matched["request_order"]} | {str(o["repetition"]):o["samples"] for o in matrix["orders"]}
    assert orders["0"] == [r["sample_id"] for r in dev]
    assert all(len(orders[str(i)]) == 200 and set(orders[str(i)]) == set(keyed(evaluation)) for i in (1,2,3))
    seq=[("Q1",0,False),("E1",0,False),("E1",0,True),("Q1",0,True)]
    seq += [(arm,rep,False) for rep,arms in enumerate((("Q1","E1"),("E1","Q1"),("Q1","E1")),1) for arm in arms]
    jobs=[{"id":f"{i:02d}-{arm}-{'on' if prof else 'off'}-{nonce}", "arm":arm,"pair":rep,"profile":prof,
           "order_sha256":digest(encode(orders[str(rep)]))} for i,(arm,rep,prof) in enumerate(seq,1)]
    write(campaign/"requested-diff.json",diff(q,e))
    env={"gpu":server.gpu(),"sharing":"desktop-shared","python":sys.version,"executable":sys.executable,
         "kernel":platform.release(),"os":platform.freedesktop_os_release(),"torch":torch.__version__,"cuda":torch.version.cuda,
         "vllm":md.version("vllm"),"transformers":md.version("transformers"),"source_reference":read(ROOT/"sources.json")["vllm"],"wheel_commit":commit_id,
         "installed_vllm_root":str(package),"installed_sha256":{n:file_hash(package/n) for n in sources}}
    assert env["source_reference"]["commit"].startswith(commit_id.lstrip("g")) and "5090" in env["gpu"]["device"]
    write(campaign/"environment.json",env)
    plan={"campaign":campaign.name,"configs":{"Q1":q,"E1":e},"requested_diff":diff(q,e),"identity":identity,
          "archived_resolved":rel(ARCHIVE/"resolved-config.json"),"archived_resolved_sha256":file_hash(ARCHIVE/"resolved-config.json"),
          "archived_encoder_values":{k:archived[k] for k in (FLAG,"cudagraph_mm_encoder","encoder_compilation_time")},
          "matrix_sha256":matched["matrix_sha256"],"packages_sha256":matrix["packages"],"common_controls":matrix["controls"],
          "benchmark_source_sha256":matched["benchmark_source_sha256"],"input_sha256":file_hash(campaign/"inputs.jsonl"),
          "warmup":matrix["warmup"],"concurrency":4,"orders":orders,"seeds":[o["seed"] for o in matrix["orders"]],
          "workload":counts,"jobs":jobs,"guardrail":matrix["guardrail"],"env_sha256":file_hash(campaign/"environment.json"),
          "protocol":"Fixed previously evaluated English pages. Four development jobs followed by three fresh alternating pairs if the development gate passes. No cache clearing. Common warmups. Completed throughput over first submission through last terminal. Completed ready, first-content and HTTP p50/p95. Count failures and caps on the intended denominator. Compiler and memory snapshots at boundaries only. Use separate CPU/CUDA profiles for scoped explanation. Report every paired ratio and their geometric mean.",
          "development_gate":"Native supported patch and block call execution on real profiled requests with CUDA attribution, paired controls and interpretable traces, warmed measurement and original point quality/failure/cap limits on each matched development comparison. One EM error in 20 is five percentage points. No positive timing threshold.",
          "acceptance":"Original bench.analysis pooled guardrail with bench.study.gate tolerance 1e-12. Equal mean quality across the three equal-size runs (equivalently page-average over repetitions); sum failures and caps by arm. Per-pair checks are diagnostic. Existing page-weighted document-cluster bootstrap, seed 20261123, 2000 draws. Retain first-seen compilation in evaluation; mark warmed condition failed. Adopt only for repeatable useful end-to-end benefit, acceptable costs and passing quality.",
          "collector_sha256":{n:file_hash(HERE/n) for n in ("plan.py","collect.py","worker.py")}}
    write(campaign/"plan.json",plan)
    write(campaign/"plan-seal.json",{"sha256":file_hash(campaign/"plan.json")})
    print("Hashing archived inputs, reports and runs before the first launch.", flush=True)
    write(campaign/"preservation-before.json",inventory())
    return campaign


def checked(campaign):
    plan=read(campaign/"plan.json")
    assert file_hash(campaign/"plan.json")==read(campaign/"plan-seal.json")["sha256"]
    assert file_hash(campaign/"inputs.jsonl")==plan["input_sha256"]
    assert (campaign/"preservation-before.json").is_file()
    check_source(load_plan())
    return plan
