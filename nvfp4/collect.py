"""Run one frozen job through the existing streaming client, worker and scorer."""
import asyncio
import os
import socket
import sys
import traceback
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import httpx

from bench import server
from bench.analysis import summarize
from bench.files import DATA, ROOT, encode, file_hash, jsonl, keyed, read, rows, write
from bench.replay import preload, workload
from bench.score import score
from bench.study import check_worker, counter_snapshot, metrics
from matched_profile.collect import clocks
from prefill_graph.campaign import graph_snapshot
from prefill_graph.results import coverage
from .plan import NATIVE, checked
from .telemetry import telemetry


def extra(path):
    import json
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(30)
        sock.connect("\0nvfp4-"+path.name)
        with sock.makefile("rb") as stream:
            return json.load(stream)


def policy(path, cfg, worker, plan, arm):
    controls = check_worker(cfg,worker)
    write(path/"controls.json",controls)
    assert controls==plan["common_controls"] and file_hash(path/"packages.txt")==plan["packages_sha256"]
    launch=read(path/"launch.json")
    assert all(launch[k]==v for k,v in plan["pins"][arm].items())
    assert worker["cache"]["num_gpu_blocks"]==85 and worker["cache"]["block_size"]==64
    for file in ("pre-model-config.json","final-worker-config.json"):
        resolved=read(path/file)
        comp=resolved["compilation_config"]
        assert comp["compile_ranges_endpoints"]==[8192] and not comp["compile_mm_encoder"] and not comp["cudagraph_mm_encoder"]
        assert comp["prefill_cudagraph_capture_token_sizes"]==[1,2,4,8] and comp["decode_cudagraph_capture_request_sizes"]==[1,2,3,4]
        assert resolved["model_config"]["max_model_len"]==1152 and resolved["scheduler_config"]["max_num_batched_tokens"]==2048
        assert resolved["speculative_config"] is None and not resolved["model_config"]["trust_remote_code"]
    ident=read(path/"module-identity.json")
    assert not ident["encoder_graph_manager"] and len(ident["vision_do_not_compile"])==28 and all(ident["vision_do_not_compile"].values())
    protected={n:m for n,m in ident["modules"].items() if any(x in n for x in ("visual","embed_tokens","lm_head"))}
    assert protected and all(m["scheme"] is None and all(t["dtype"]=="torch.bfloat16" for t in m["parameters"].values()) for m in protected.values())
    if arm=="N1":
        ks=ident["nvfp4_language_kernels"]
        if not set(ks) or not set(ks)<=NATIVE:
            write(path/"fallback.json",{"kernels":ks,"observed_quantization":worker["quantization"]})
            raise RuntimeError(f"Native W4A4 gate: observed {ks!r}")
        assert worker["quantization"]=="compressed-tensors" and sum(ks.values())==144
        quant=[m for m in ident["modules"].values() if m["scheme"]]
        assert all(m["use_a16"] is False and m["group_size"]==16 and m["parameters"]["weight"]["dtype"]=="torch.uint8" and
                   {"input_global_scale","weight_scale","weight_global_scale","alpha"} <= set(m["parameters"]) for m in quant)
    else:
        assert worker["quantization"]=="fp8" and any("DeepGemm" in k or "DeepGEMM" in k for k in worker["linear_kernels"])


def prepared_instances(items, pages, cfg):
    unique=list(dict.fromkeys(x["page_id"] for x in items))
    bodies=preload([pages[k] for k in unique],{**cfg,"variant":"Q1"})
    payloads={m["sample_id"]:(body,m) for body,m in bodies}
    feed, expected=[],[]
    for x in items:
        page=x["page_id"]
        body,m=payloads[page]
        assert m["request_sha256"]==x["request_sha256"]
        meta={"sample_id":x["instance_id"],"page_id":page,"pass":x["pass"],"position":x["position"]}
        feed.append((body,{**m,**meta}))
        expected.append({**pages[page],**meta})
    assert len(set(x["sample_id"] for x in expected))==len(items)
    return feed,expected


def run(c, job, override=False):
    plan=checked(c)
    arm,rep,prof=job["arm"],job["pair"],job["profile"]
    path=c/"runs"/(job["id"]+("-cutlass" if override and (c/"runs"/job["id"]).exists() else ""))
    if rep:
        seal=read(c/"freeze.json")
        assert seal["passed"] and seal["plan_sha256"]==file_hash(c/"plan.json") and seal["gate_sha256"]==file_hash(c/"development-gate.json")
    path.mkdir(parents=True, exist_ok=False)
    print(f"Starting {path.name}",flush=True)
    try:
        cfg={**plan["configs"][arm],"stage":"nvfp4-confirmation" if rep else "nvfp4-development","repetition":rep}
        spec=plan["instances"][str(rep)]
        assert file_hash(ROOT/spec["file"])==spec["sha256"]
        items=rows(ROOT/spec["file"])
        dev=keyed(rows(DATA/"dev_manifest.jsonl"))
        pages=keyed(rows(DATA/"eval_manifest.jsonl")) if rep else dev
        feed,expected=prepared_instances(items,pages,cfg)
        warm=preload([dev[k] for k in plan["warmup"]["samples"]],{**cfg,"variant":"Q1"})
        timeout=cfg["contract"]["timeout_seconds"]
        write(path/"protocol.json",{**job,"backend":"native cutlass compatibility attempt" if override else "automatic",
              "instance_manifest":spec,"plan_sha256":file_hash(c/"plan.json"),"freeze_sha256":file_hash(c/"freeze.json") if rep else None,
              "telemetry_sha256":plan["source"]["nvfp4/telemetry.py"],"primary_client_sha256":plan["primary_client_sha256"],
              "warmup":plan["warmup"],"concurrency":4})
        native_args=server.serve_args
        def args(*a,**kw):
            argv=native_args(*a,**kw)
            argv[argv.index("--worker-cls")+1]="nvfp4.worker.NVWorker"
            if override:
                assert arm=="N1" and read(c/"environment.json")["support_checks"]["CutlassNvFp4LinearKernel"][0]
                argv.extend(["--kernel-config",encode({"linear_backend_per_quant":{"nvfp4_w4a4":"cutlass"}}).decode()])
            return argv
        sources=read(ROOT/"sources.json")
        sources["models"]["N1"]=read(c/"provenance/snapshot.json")
        with ExitStack() as stack:
            stack.enter_context(patch.object(server,"read",lambda p:sources if p==ROOT/"sources.json" else read(p)))
            stack.enter_context(patch.object(server,"serve_args",args))
            stack.enter_context(patch.object(server,"ART",c/"runtime"))
            base,worker=stack.enter_context(server.serve(cfg,path,profile=prof))
            policy(path,cfg,worker,plan,arm)
            write(path/"compiler-startup.json",extra(path))
            warm_log=[]
            for wc in plan["warmup"]["concurrencies"]:
                start=clocks()
                warm_rows=asyncio.run(workload(base,warm,path/"warmup"/f"c{wc}",wc,timeout))
                warm_log.append({"concurrency":wc,"start":start,"end":clocks(),"compiler":extra(path)})
                write(path/"warmup-boundaries.json",warm_log)
                assert all(x["status"]=="completed" for x in warm_rows)
            metrics(base,path/"metrics-before.txt")
            write(path/"counters-before.json",counter_snapshot(path))
            write(path/"compiler-before.json",extra(path))
            dispatch=graph_snapshot(path)
            write(path/"dispatch-warmup.json",dispatch)
            bounds={"after_warmup":clocks()}
            with httpx.Client(trust_env=False,timeout=180) as admin:
                if prof:
                    bounds["start_profile_sent"]=clocks()
                    admin.post(base+"/start_profile").raise_for_status()
                    bounds["start_profile_ack"]=clocks()
                begin=(path/"server.log").stat().st_size
                try:
                    with telemetry(path):
                        bounds["before_replay"]=clocks()
                        records=asyncio.run(workload(base,feed,path/"measured",4,timeout))
                        bounds["after_replay_and_buffered_writes"]=clocks()
                finally:
                    write(path/"measured-log-window.json",{"start_byte":begin,"end_byte":(path/"server.log").stat().st_size})
                    if prof:
                        bounds["stop_profile_sent"]=clocks()
                        admin.post(base+"/stop_profile").raise_for_status()
                        bounds["stop_profile_ack"]=clocks()
                    write(path/"boundaries.json",bounds)
            write(path/"compiler-after.json",extra(path))
            write(path/"counters-after.json",counter_snapshot(path))
            after=graph_snapshot(path)
            assert after["rows"][:len(dispatch["rows"])]==dispatch["rows"] and after["fields"]==dispatch["fields"]
            steps=[dict(zip(after["fields"],r,strict=True)) for r in after["rows"][len(dispatch["rows"]):]]
            jsonl(path/"dispatch.jsonl",steps)
            write(path/"graph-coverage.json",coverage(steps))
            metrics(base,path/"metrics-after.txt")
        scores=score(expected,records)
        for s,x in zip(scores,items,strict=True):
            assert s["sample_id"]==x["instance_id"]
            s.update(page_id=x["page_id"],pass_index=x["pass"])
        jsonl(path/"scores.jsonl",scores)
        summary=summarize(records,scores)
        write(path/"summary.json",summary)
        write(path/"outcome.json",{"state":"measured"})
        print(f"{path.name}: {summary['completed']}/{summary['expected']} in {summary['makespan_s']:.4f} s",flush=True)
    except BaseException as error:
        write(path/"outcome.json",{"state":"blocked","error":repr(error),"traceback":traceback.format_exc()})
        raise


if __name__=="__main__":
    c=Path(sys.argv[1]).resolve()
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    plan=checked(c)
    stage=sys.argv[2]
    for job in plan["jobs"]:
        if (stage=="dev" and not job["pair"]) or (stage=="confirm" and job["pair"]) or stage==job["id"][:2]:
            path=c/"runs"/job["id"]
            override=job["arm"]=="N1" and (c/"compatibility.json").exists()
            if path.exists() and (path/"outcome.json").is_file() and read(path/"outcome.json")["state"]=="measured":
                continue
            if path.exists() and not (override and (path/"fallback.json").exists()):
                raise RuntimeError(f"Inspect the preserved attempt at {path}")
            run(c,job,override)
