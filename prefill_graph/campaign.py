"""Collect the prescribed development pair and the sealed three evaluation pairs."""
import argparse
import asyncio
import copy
import json
import os
import shutil
import signal
import socket
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import httpx

from bench import server
from bench.analysis import summarize
from bench.data import verify
from bench.files import ART, CONFIG, DATA, ROOT, digest, encode, file_hash, jsonl, keyed, read, rel, rows, write
from bench.replay import preload, workload
from bench.score import score
from bench.study import check_worker, counter_snapshot, metrics, telemetry
from matched_profile.collect import clocks
from matched_profile.plan import archive_inventory, check_source, load_plan, normalized_argv


SIZES = [1, 2, 4, 8, 32, 320, 1088, 2048]
FIELD = "prefill_cudagraph_capture_token_sizes"
WORKER = "prefill_graph.observer.CoverageWorker"
NATIVE_ARGS = server.serve_args
HERE = Path(__file__).resolve().parent
LEGACY = ("cudagraph_capture_sizes", "max_cudagraph_capture_size", "max_prefill_cudagraph_capture_tokens",
          "max_decode_cudagraph_capture_requests", "max_decode_cudagraph_capture_tokens")


def differences(left, right, key=""):
    if isinstance(left, dict) and isinstance(right, dict):
        result = {}
        for name in sorted(left.keys() | right.keys()):
            path = f"{key}.{name}" if key else name
            if name not in left or name not in right:
                result[path] = {"Q1": left.get(name, "<absent>"), "P1": right.get(name, "<absent>")}
            else:
                result.update(differences(left[name], right[name], path))
        return result
    return {} if left == right else {key: {"Q1": left, "P1": right}}


def protected():
    inv = archive_inventory()
    for name in ("matched", "reviews", "setup"):
        inv[name] = {rel(p): file_hash(p) for p in sorted((ART/name).rglob("*")) if p.is_file()}
    inv["matched_protocol"] = {rel(p): file_hash(p) for p in sorted((ROOT/"matched_profile").glob("*"))
                               if p.is_file()}
    inv["previous_reports"] = {name: file_hash(ROOT/name) for name in ("PROFILE.md", "TALK_NOTES.md")}
    return inv


def check_preservation(campaign):
    before = read(campaign/"preservation-before.json")
    after = protected()
    changes = {k: differences(v, after[k]) for k, v in before.items()}
    write(campaign/"preservation.json", {"passed": not any(changes.values()),
          "files": sum(map(len, before.values())), "changes": changes,
          "before_sha256": digest(encode(before)), "after_sha256": digest(encode(after))})
    if any(changes.values()):
        raise RuntimeError("Preservation check failed")


def observer_args(*args, **kwargs):
    result = NATIVE_ARGS(*args, **kwargs)
    pos = result.index("--worker-cls") + 1
    if result[pos] != "bench.worker.EvidenceWorker":
        raise ValueError("Frozen worker changed")
    result[pos] = WORKER
    return result


def initialize():
    matched = load_plan()
    check_source(matched)
    matrix = read(CONFIG/"final_comparison.yaml")
    workload_check = verify()
    q = matrix["configs"]["Q1"]
    p = copy.deepcopy(q)
    if q["compile"] != q["runtime"]["compilation"] or any(q["compile"].get(k) is not None for k in LEGACY):
        raise ValueError("Unexpected explicit legacy size or maximum override in frozen Q1")
    p["compile"][FIELD] = SIZES
    # runtime.compilation is the archived default recipe. Only cfg.compile is serialized to the server.
    diff = differences(q, p)
    assert list(diff) == ["compile." + FIELD] and q["compile"][FIELD] == [1, 2, 4, 8]
    assert q["budget"] == 2048 and q["variant"] == "Q1" and matrix["client_concurrency"] == 4
    checkpoint = matched["arms"]["Q1"]["checkpoint"]
    assert normalized_argv(NATIVE_ARGS(q, checkpoint, 1)) == matched["arms"]["Q1"]["base_argv"]
    nonce = uuid.uuid4().hex[:10]
    campaign = ART/"prefill-graph"/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+nonce)
    campaign.mkdir(parents=True, exist_ok=False)
    print(rel(campaign), flush=True)
    (campaign/"runtime/setup").mkdir(parents=True)
    shutil.copyfile(ART/"setup/serve-help.txt", campaign/"runtime/setup/serve-help.txt")
    write(campaign/"preservation-before.json", protected())
    manifest = rows(DATA/"dev_manifest.jsonl") + rows(DATA/"eval_manifest.jsonl")
    metadata = keyed(rows(DATA/"input_metadata.jsonl"))
    evidence = []
    for page in manifest:
        sha = metadata[page["sample_id"]]["request_sha256"]
        body = ART/"bodies"/(sha+".json")
        assert file_hash(body) == sha
        evidence.append({k: page[k] for k in ("sample_id","source_group","image_path","image_sha256")} |
                        {"body_path": rel(body), "request_sha256": sha, "prompt_tokens": metadata[page["sample_id"]]["Q1"]["prompt_tokens"]})
    jsonl(campaign/"inputs.jsonl", evidence)
    dev = matched["request_order"]
    eval_ids = set(keyed(rows(DATA/"eval_manifest.jsonl")))
    assert len(dev) == 20 and len(eval_ids) == 200
    jobs = []
    def job(arm, rep, samples):
        stage = "dev" if rep == 0 else "pair"+str(rep)
        jobs.append({"id": f"{len(jobs)+1:02d}-{stage}-{arm}-{nonce}", "arm": arm, "pair": rep,
                     "profile": rep==0, "order_sha256": digest(encode(samples))})
    for arm in ("Q1", "P1"):
        job(arm, 0, dev)
    for order, sequence in zip(matrix["orders"], (("Q1","P1"),("P1","Q1"),("Q1","P1")), strict=True):
        assert set(order["samples"]) == eval_ids and len(order["samples"]) == 200
        for arm in sequence:
            job(arm,order["repetition"],order["samples"])
    plan = {"campaign": campaign.name, "configs": {"Q1": q, "P1": p}, "launch_config_diff": diff,
            "explicit_legacy_or_caps": {k: q["compile"].get(k) for k in LEGACY},
            "shared_observer_worker": WORKER, "observer_source_sha256": file_hash(HERE/"observer.py"),
            "collector_sha256": file_hash(HERE/"campaign.py"), "identity": matched["arms"]["Q1"],
            "matrix_sha256": matched["matrix_sha256"], "wheel_sha256": matrix["build"], "packages_sha256": matrix["packages"],
            "common_controls": matrix["controls"], "guardrail": matrix["guardrail"], "warmup": matrix["warmup"],
            "concurrency": 4, "workload_check": workload_check, "inputs_sha256": file_hash(campaign/"inputs.jsonl"),
            "dev_order": dev, "eval_orders": {str(o["repetition"]):{"seed":o["seed"],"samples":o["samples"]} for o in matrix["orders"]},
            "jobs": jobs, "environment": server.gpu(), "sharing":"desktop-shared",
            "performance_protocol": "Previously evaluated fixed set. Primary completed answers per second. Report all three P1/Q1 ratios and their geometric mean. Ready and first-content latency are measured on completed requests. Record actual graph replay at one instantiated object per shape. No profiler on evaluation. Freeze after development feasibility and failure-inclusive quality checks."}
    write(campaign/"plan.json", plan)
    write(campaign/"plan-seal.json", {"sha256": file_hash(campaign/"plan.json")})
    return campaign


def graph_snapshot(path):
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(15)
        sock.connect("\0prefill-"+path.name)
        with sock.makefile("rb") as stream:
            return json.load(stream)


def validate_worker(path, cfg, worker, plan, profile):
    common = check_worker(cfg, worker)
    write(path/"controls.json", common)
    identity = plan["identity"]
    actual_args = normalized_argv(read(path/"launch.json")["argv"])
    expected_args = list(identity["profile_argv" if profile else "base_argv"])
    expected_args[expected_args.index("--worker-cls")+1] = WORKER
    expected_args[expected_args.index("--compilation-config")+1] = encode(cfg["compile"]).decode()
    assert actual_args == expected_args and file_hash(path/"packages.txt") == plan["packages_sha256"]
    assert read(path/"launch.json")["revision"] == identity["revision"] and worker["checkpoint"] == identity["checkpoint"]
    policy = cfg["compile"][FIELD]
    orig = identity["worker_identity"]
    assert all(worker[k] == value for k,value in orig.items() if k != "compile")
    comp = worker["compile"]
    assert all(comp[k] == v for k,v in orig["compile"].items() if k not in (FIELD,"capture_descriptors"))
    assert comp[FIELD] == policy and comp["capture_descriptors"]["FULL"] == orig["compile"]["capture_descriptors"]["FULL"]
    resolved = read(path/"resolved-config.json")["compilation_config"]
    assert resolved["max_prefill_cudagraph_capture_tokens"] == max(policy) == resolved["max_cudagraph_capture_size"]
    assert resolved["cudagraph_capture_sizes"] == sorted(set(policy) | {1,2,3,4})
    assert resolved["compile_ranges_endpoints"] == [8192] and resolved["max_decode_cudagraph_capture_requests"] == 4
    inv = read(path/"captured-objects.json")
    assert sorted(r["tokens"] for r in inv if r["mode"]=="PIECEWISE") == policy
    assert sorted(r["tokens"] for r in inv if r["mode"]=="FULL") == [1,2,3,4]
    assert all(r["observed_object_has_graph_exec"] and r["instantiated_objects"]>=1 for r in inv)


def collect_job(campaign, plan, job):
    path = campaign/"runs"/job["id"]
    path.mkdir(parents=True, exist_ok=False)
    print(f"Starting {rel(path)}", flush=True)
    try:
        arm, rep, prof = job["arm"], job["pair"], job["profile"]
        cfg = {**plan["configs"][arm], "condition": arm, "repetition": rep,
               "stage": "prefill-development" if prof else "prefill-evaluation"}
        dev = keyed(rows(DATA/"dev_manifest.jsonl"))
        order = plan["dev_order"] if prof else plan["eval_orders"][str(rep)]["samples"]
        pages = dev if prof else keyed(rows(DATA/"eval_manifest.jsonl"))
        samples = [pages[k] for k in order]
        assert digest(encode(order)) == job["order_sha256"]
        ready = preload(samples,cfg)
        warm = preload([dev[k] for k in plan["warmup"]["samples"]],cfg)
        timeout = cfg["contract"]["timeout_seconds"]
        write(path/"protocol.json", {**job,"sample_order":order,"warmup":plan["warmup"],"concurrency":4,
              "plan_sha256":file_hash(campaign/"plan.json"), "confirmation_seal":None if prof else file_hash(campaign/"freeze.json")})
        with patch.object(server,"ART",campaign/"runtime"), patch.object(server,"serve_args",observer_args):
            with server.serve(cfg,path,profile=prof) as (base,worker):
                validate_worker(path,cfg,worker,plan,prof)
                for c in plan["warmup"]["concurrencies"]:
                    warm_run=asyncio.run(workload(base,warm,path/"warmup"/f"c{c}",c,timeout))
                    if any(r["status"]!="completed" for r in warm_run):
                        raise RuntimeError("Warm-up failed")
                metrics(base,path/"metrics-before.txt")
                write(path/"counters-before.json", counter_snapshot(path))
                before = graph_snapshot(path)
                write(path/"dispatch-warmup.json", before)
                bounds = {"after_warmup": clocks()}
                with httpx.Client(trust_env=False,timeout=180) as admin:
                    if prof:
                        bounds["start_profile_sent"]=clocks()
                        admin.post(base+"/start_profile").raise_for_status()
                        bounds["start_profile_ack"]=clocks()
                    begin=(path/"server.log").stat().st_size
                    try:
                        with telemetry(path):
                            bounds["before_replay"]=clocks()
                            records=asyncio.run(workload(base,ready,path/"measured",4,timeout))
                            bounds["after_replay_and_buffered_writes"]=clocks()
                    finally:
                        write(path/"measured-log-window.json",{"start_byte":begin,"end_byte":(path/"server.log").stat().st_size})
                        if prof:
                            bounds["stop_profile_sent"]=clocks()
                            admin.post(base+"/stop_profile").raise_for_status()
                            bounds["stop_profile_ack"]=clocks()
                        write(path/"boundaries.json",bounds)
                after=graph_snapshot(path)
                assert before["fields"] == after["fields"] and after["rows"][:len(before["rows"])] == before["rows"]
                steps=[dict(zip(after["fields"],r,strict=True)) for r in after["rows"][len(before["rows"]):]]
                jsonl(path/"dispatch.jsonl",steps)
                write(path/"counters-after.json",counter_snapshot(path))
                metrics(base,path/"metrics-after.txt")
        scores=score(samples,records)
        jsonl(path/"scores.jsonl",scores)
        summary=summarize(records,scores)
        write(path/"summary.json",summary)
        assert all(r["prompt_tokens"] in (None,r["offline_prompt_tokens"]) for r in records)
        write(path/"outcome.json",{"state":"measured"})
        print(f"{job['id']}: {summary['completed']}/{len(samples)}, {summary['completed_per_s']:.3f} answers/s",flush=True)
    except BaseException as error:
        write(path/"outcome.json",{"state":"blocked","error":repr(error),"traceback":traceback.format_exc()})
        raise


def checked_plan(campaign):
    plan=read(campaign/"plan.json")
    assert file_hash(campaign/"plan.json")==read(campaign/"plan-seal.json")["sha256"]
    assert file_hash(campaign/"inputs.jsonl")==plan["inputs_sha256"]
    assert file_hash(HERE/"observer.py")==plan["observer_source_sha256"]
    assert file_hash(HERE/"campaign.py")==plan["collector_sha256"]
    check_source(load_plan())
    return plan


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["init","dev","confirm","report","preserve"])
    parser.add_argument("campaign",type=Path,nargs="?")
    args=parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    if args.action=="init":
        initialize()
        return
    campaign=args.campaign.resolve()
    plan=checked_plan(campaign)
    if args.action=="preserve":
        check_preservation(campaign)
        return
    from .results import development_gate, report
    if args.action=="report":
        report(campaign,plan)
        return
    if args.action=="confirm":
        freeze=read(campaign/"freeze.json")
        assert freeze["passed"] and freeze["plan_sha256"]==file_hash(campaign/"plan.json")
        assert freeze["dev_evidence_sha256"]=={f:file_hash(campaign/f) for f in freeze["dev_evidence_sha256"]}
    def stop(_signal, _frame):
        raise KeyboardInterrupt("Collector interrupted")
    signal.signal(signal.SIGTERM,stop)
    try:
        for j in plan["jobs"]:
            if j["profile"] == (args.action=="dev"):
                collect_job(campaign,plan,j)
        if args.action=="dev":
            development_gate(campaign,plan)
        else:
            report(campaign,plan)
    finally:
        write(campaign/"gpu-after.json",server.gpu())
        check_preservation(campaign)


if __name__=="__main__":
    main()
