"""Seal the two deployments, identical request instances, common telemetry and decision rules."""
import copy
import csv
import json
import shutil
import statistics
import sys
from pathlib import Path

from bench.files import ART, CONFIG, DATA, ROOT, digest, encode, file_hash, jsonl, keyed, read, rel, rows, write

OLD = ART/"encoder-compile-compatible/20261125T061619Z-b2d6d124eb"
HIST = ART/"prefill-graph/20261124T073503Z-0126232dcf/runs/03-pair1-Q1-0126232dcf"
NATIVE = {"FlashInferCutlassNvFp4LinearKernel","FlashInferB12xNvFp4LinearKernel","CutlassNvFp4LinearKernel"}
COLLECTION = ["nvfp4/"+k+".py" for k in ("collect","worker","plan","telemetry")]
HANDOFF = ROOT/"CODEX_HANDOFF_NVFP4.md"


def inventory(c,finish):
    files = [p for folder in ART.iterdir() if folder.name!="nvfp4" for p in folder.rglob("*") if p.is_file()]
    for base in (CONFIG,DATA/"images",ROOT/"matched_profile",ROOT/"encoder_compile",ROOT/"encoder_compile_compatible",ROOT/"prefill_graph"):
        files += [p for p in base.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    files += [p for p in DATA.iterdir() if p.is_file()]
    files += [ROOT/k for k in ("PROFILE.md","BENCHMARK_REPORT.md","EXPERIMENT_PLAN.md","SMOKE_REPORT.md","TALK_NOTES.md","SCORING.md","sources.json")]
    found={rel(p):file_hash(p) for p in sorted(set(files))}
    if finish:
        orig=read(c/"preservation-before.json")
        mismatches=sorted(k for k in orig.keys()|found.keys() if orig.get(k)!=found.get(k))
        write(c/"preservation.json",{"files":len(orig),"unchanged":not mismatches,"differences":mismatches})
        assert not mismatches
    else:
        assert not (c/"preservation-before.json").exists()
        # Cross-check the encoder campaign's pre-existing seal as well as its raw runs.
        for manifest in (read(OLD/"run-evidence-sha256.json"),read(OLD/"verification.json")["derived_sha256"]):
            assert all(found.get(k)==v for k,v in manifest.items())
        write(c/"preservation-before.json",found)


def initialize(c):
    assert not (c/"plan.json").exists()
    matrix=read(CONFIG/"final_comparison.yaml")
    assert file_hash(CONFIG/"final_comparison.yaml")==(CONFIG/"final_comparison.sha256").read_text().strip()
    q=matrix["configs"]["Q1"]
    n={**copy.deepcopy(q),"variant":"N1","condition":"N1"}
    orig=read(HIST/"resolved-config.json")
    assert q["budget"]==2048 and q["runtime"]["decoder_compile_range_endpoints"]==[8192]
    assert not orig["compilation_config"]["compile_mm_encoder"] and not orig["compilation_config"]["cudagraph_mm_encoder"]
    assert read(c/"input-check.json")["all_inputs_equal"] and read(c/"provenance/weight-check.json")["compared_unquantized"]>0
    assert (c/"preservation-before.json").exists()
    samples=list(csv.DictReader((c/"telemetry-verified/gpu.csv").open()))
    assert [int(r["sequence"]) for r in samples]==list(range(8)) and all(r["query_status"]=="ok" for r in samples)
    spans=[(int(r["query_before_perf_counter_ns"]),int(r["query_after_perf_counter_ns"])) for r in samples]
    assert all(a<=b for a,b in spans) and all(b<c_ for (_,b),(c_,_) in zip(spans,spans[1:]))
    intervals=[(b[0]-a[0])/1e6 for a,b in zip(spans,spans[1:])]
    write(c/"telemetry-check.json",{"samples":8,"clock":"WSL perf_counter_ns","median_interval_ms":statistics.median(intervals),
          "min_max_interval_ms":[min(intervals),max(intervals)],"primary_client_sha256":file_hash(ROOT/"bench/replay.py"),
          "gpu_query_bracket_ms":[(b-a)/1e6 for a,b in spans],"sampler_sha256":file_hash(ROOT/"nvfp4/telemetry.py")})
    pages=keyed(rows(DATA/"dev_manifest.jsonl")+rows(DATA/"eval_manifest.jsonl"))
    meta=keyed(rows(DATA/"input_metadata.jsonl"))
    orders={0:[r["sample_id"] for r in rows(DATA/"dev_manifest.jsonl")]}
    orders.update({o["repetition"]:o["samples"] for o in matrix["orders"]})
    manifests={}
    for pair,order in orders.items():
        assert len(order)==len(set(order))==(200 if pair else 20)
        items=[]
        for repeat in range(1,6 if pair else 2):
            for pos,k in enumerate(order,1):
                items.append({"instance_id":f"pair{pair}-p{repeat}-{pos:03d}-{k}" if pair else k,
                              "page_id":k,"pass":repeat,"position":pos,"source_group":pages[k]["source_group"],
                              "request_sha256":meta[k]["request_sha256"],"expected_prompt_tokens":meta[k]["Q1"]["prompt_tokens"]})
        file=c/"instances"/f"pair-{pair}.jsonl"
        jsonl(file,items)
        manifests[str(pair)]={"file":rel(file),"sha256":file_hash(file),"count":len(items),"scheduled_prompt_tokens":sum(x["expected_prompt_tokens"] for x in items)}
    schedule=[("Q1",0,False),("N1",0,False),("N1",0,True),("Q1",0,True)]
    schedule.extend((a,k,False) for k,arms in enumerate((("Q1","N1"),("N1","Q1"),("Q1","N1")),1) for a in arms)
    jobs=[{"id":f"{i:02d}-{arm}-{'on' if prof else 'off'}-{c.name[-10:]}","arm":arm,"profile":prof,"pair":pair}
          for i,(arm,pair,prof) in enumerate(schedule,1)]
    sources=read(ROOT/"sources.json")["models"]["Q1"],read(c/"provenance/snapshot.json")
    pins={arm:{k:s[k] for k in ("id","revision")} for arm,s in zip(("Q1","N1"),sources)}
    acquisition={key:file_hash(ROOT/key) for key in COLLECTION}
    for key in COLLECTION+["nvfp4/preflight.py","nvfp4/snapshot.py"]:
        dest=c/"source"/key
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/key,dest)
    for key in ("CODEX_HANDOFF_NVFP4.md",):
        shutil.copyfile(ROOT/key,c/"source"/key)
    (c/"runtime/setup").mkdir(parents=True,exist_ok=True)
    shutil.copyfile(ART/"setup/serve-help.txt",c/"runtime/setup/serve-help.txt")
    diff={"checkpoint":pins,"quantization":{"Q1":"fp8","N1":"compressed-tensors / nvfp4-pack-quantized; native W4A4 required"},
          "observer":"nvfp4.worker.NVWorker in both arms","frozen_Q1_sha256":digest(encode(q)),"archived_resolved":rel(HIST/"resolved-config.json")}
    write(c/"requested-diff.json",diff)
    plan={"campaign":c.name,"configs":{"Q1":q,"N1":n},"pins":pins,"instances":manifests,"jobs":jobs,"source":acquisition,
          "guardrail":matrix["guardrail"],"warmup":matrix["warmup"],"seeds":[o["seed"] for o in matrix["orders"]],
          "packages_sha256":matrix["packages"],"common_controls":matrix["controls"],"historical_Q1":diff["archived_resolved"],
          "preflight_sha256":{x:file_hash(c/x) for x in ("input-check.json","input-comparison.jsonl","environment.json","telemetry-check.json","provenance/snapshot.json","provenance/weight-check.json")},
          "handoff_sha256":file_hash(HANDOFF),"primary_client_sha256":file_hash(ROOT/"bench/replay.py"),"concurrency":4,
          "backend_rule":"Automatic first. Only on observed fallback, one native CUTLASS per-quant override if the installed support check passes. Freeze before confirmation. Never select by speed.",
          "development_gate":"Matched off and on 20-page outcomes must each meet the original quality/failure/cap rule with 1e-12 tolerance. Require real-batch native activation quantization and FP4 GEMM, matching controls, worked image and token accounting. Any similar development pause (at least 2.5 s between completions while all four slots are occupied) gets a saved offline investigation before confirmation.",
          "confirmation":"Three pairs; five contiguous 200-page passes per process, one C=4 workload, no intermediate drain, resets or per-step disk writes. Keep whole makespan including failures, pauses and drain.",
          "quality":"Failure-inclusive, average 15 repeated scores per arm within page, then page-weighted paired document bootstrap with 2000 draws/seed 20261123. Count failures and caps across all repeats.",
          "timing":"Unchanged bench.replay WSL perf_counter_ns; completed answers from first submission to last terminal. Completion latency percentiles; separately report startup, warmup, compilation, memory, graph coverage and pass diagnostics.",
          "sharing":"desktop-shared RTX 5090; filesystem cache warming possible","archived_encoder_audit":rel(ART/"reviews/20261125T061619Z-b2d6d124eb-first-confirmation/REPORT.md")}
    write(c/"plan.json",plan)
    write(c/"plan-seal.json",{"sha256":file_hash(c/"plan.json")})


def checked(c):
    plan=read(c/"plan.json")
    assert file_hash(c/"plan.json")==read(c/"plan-seal.json")["sha256"]
    assert all(file_hash(ROOT/f)==v for f,v in plan["source"].items()) and file_hash(ROOT/"bench/replay.py")==plan["primary_client_sha256"]
    return plan


if __name__=="__main__":
    c=Path(sys.argv[2]).resolve()
    if sys.argv[1]=="init":
        initialize(c)
    else:
        inventory(c,sys.argv[1]=="verify")
