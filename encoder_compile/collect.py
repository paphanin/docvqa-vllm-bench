"""Use the archived serving, warmup, streaming, scoring and cleanup paths."""
import asyncio
import json
import os
import signal
import socket
import traceback
from unittest.mock import patch

import httpx

from bench import server
from bench.analysis import summarize
from bench.files import DATA, digest, encode, file_hash, jsonl, keyed, read, rel, rows, write
from bench.replay import preload, workload
from bench.score import score
from bench.study import check_worker, counter_snapshot, metrics, telemetry
from matched_profile.collect import clocks
from matched_profile.plan import normalized_argv
from .plan import FLAG, HERE, WORKER, observer_args


def snapshot(path, action="snapshot"):
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(30)
        sock.connect("\0encoder-"+path.name)
        sock.sendall(action.encode())
        with sock.makefile("rb") as stream:
            data=json.load(stream)
    if "error" in data:
        raise RuntimeError(data["error"])
    return data


def worker_checks(path, cfg, plan, job):
    worker=read(path/"worker.json")
    controls=check_worker(cfg,worker)
    write(path/"controls.json",controls)
    identity=plan["identity"]
    expected=list(identity["profile_argv" if job["profile"] else "base_argv"])
    expected[expected.index("--worker-cls")+1]=WORKER
    expected[expected.index("--compilation-config")+1]=encode(cfg["compile"]).decode()
    launch=read(path/"launch.json")
    assert normalized_argv(launch["argv"])==expected and launch["revision"]==identity["revision"]
    assert file_hash(path/"packages.txt")==plan["packages_sha256"] and controls==plan["common_controls"]
    assert all(worker[k]==v for k,v in identity["worker_identity"].items())
    comp=read(path/"resolved-config.json")["compilation_config"]
    assert comp[FLAG] == (job["arm"]=="E1") and comp["cudagraph_mm_encoder"] is False
    assert comp["compile_ranges_endpoints"]==[8192] and comp["prefill_cudagraph_capture_token_sizes"]==[1,2,4,8]
    v=read(path/"vision-identity.json")
    assert not v["encoder_graph_manager_present"] and len(v["supported_modules"])==v["vision_depth"]+1
    assert all(m["do_not_compile"]==(job["arm"]=="Q1") for m in v["supported_modules"].values())


def run(campaign, plan, job):
    path=campaign/"runs"/job["id"]
    path.mkdir(parents=True,exist_ok=False)
    arm, rep, prof=job["arm"],job["pair"],job["profile"]
    cfg={**plan["configs"][arm],"condition":arm,"repetition":rep,"stage":"encoder-confirmation" if rep else "encoder-development"}
    print(f"Starting {rel(path)}",flush=True)
    try:
        dev=keyed(rows(DATA/"dev_manifest.jsonl"))
        pages=keyed(rows(DATA/"eval_manifest.jsonl")) if rep else dev
        order=plan["orders"][str(rep)]
        assert digest(encode(order))==job["order_sha256"]
        manifest=[pages[k] for k in order]
        warm=preload([dev[k] for k in plan["warmup"]["samples"]],cfg)
        ready=preload(manifest,cfg)
        timeout=cfg["contract"]["timeout_seconds"]
        write(path/"protocol.json",{**job,"sample_order":order,"concurrency":4,"warmup":plan["warmup"],"plan_sha256":file_hash(campaign/"plan.json"),
              "confirmation_seal":file_hash(campaign/"freeze.json") if rep else None,
              "collector_sha256":{n:file_hash(HERE/n) for n in ("plan.py","collect.py","worker.py")}})
        with patch.object(server,"ART",campaign/"runtime"), patch.object(server,"serve_args",observer_args), server.serve(cfg,path,profile=prof) as (base,worker):
            worker_checks(path,cfg,plan,job)
            write(path/"compiler-startup.json",snapshot(path))
            warmtimes=[]
            for c in plan["warmup"]["concurrencies"]:
                start=clocks()
                out=asyncio.run(workload(base,warm,path/"warmup"/f"c{c}",c,timeout))
                warmtimes.append({"C":c,"start":start,"end":clocks(),"compiler":snapshot(path)})
                write(path/"warmup-boundaries.json",warmtimes)
                if any(r["status"]!="completed" for r in out):
                    raise RuntimeError(f"Warmup failed at C={c}")
            metrics(base,path/"metrics-before.txt")
            write(path/"counters-before.json",counter_snapshot(path))
            write(path/"compiler-before.json",snapshot(path,"arm" if prof else "snapshot"))
            bounds={"after_warmup":clocks()}
            with httpx.Client(trust_env=False,timeout=180) as admin:
                if prof:
                    bounds["start_profile_sent"]=clocks()
                    admin.post(base+"/start_profile").raise_for_status()
                    bounds["start_profile_ack"]=clocks()
                log_begin=(path/"server.log").stat().st_size
                try:
                    with telemetry(path):
                        bounds["before_replay"]=clocks()
                        records=asyncio.run(workload(base,ready,path/"measured",4,timeout))
                        bounds["after_replay_and_buffered_writes"]=clocks()
                finally:
                    write(path/"measured-log-window.json",{"start_byte":log_begin,"end_byte":(path/"server.log").stat().st_size})
                    try:
                        if prof:
                            bounds["stop_profile_sent"]=clocks()
                            admin.post(base+"/stop_profile").raise_for_status()
                            bounds["stop_profile_ack"]=clocks()
                    finally:
                        write(path/"boundaries.json",bounds)
            write(path/"compiler-after.json",snapshot(path))
            write(path/"counters-after.json",counter_snapshot(path))
            metrics(base,path/"metrics-after.txt")
        scores=score(manifest,records)
        jsonl(path/"scores.jsonl",scores)
        s=summarize(records,scores)
        write(path/"summary.json",s)
        write(path/"outcome.json",{"state":"measured"})
        print(f"{path.name}: {s['completed']}/{s['expected']} completed in {s['makespan_s']:.3f} s",flush=True)
    except BaseException as exc:
        write(path/"outcome.json",{"state":"blocked","reason":str(exc),"traceback":traceback.format_exc()})
        raise


def collect(campaign,plan,confirmation):
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    def terminate(signum,frame):
        raise KeyboardInterrupt("Interrupted during the experiment")
    signal.signal(signal.SIGTERM,terminate)
    if confirmation:
        seal=read(campaign/"freeze.json")
        assert seal["passed"] and seal["plan_sha256"]==file_hash(campaign/"plan.json") and seal["gate_sha256"]==file_hash(campaign/"development-gate.json")
    for job in plan["jobs"]:
        if bool(job["pair"])!=confirmation:
            continue
        path=campaign/"runs"/job["id"]
        if path.exists():
            if (path/"outcome.json").exists() and read(path/"outcome.json")["state"]=="measured":
                continue
            raise RuntimeError(f"Retained incomplete attempt at {path}. Inspect before resuming.")
        run(campaign,plan,job)
