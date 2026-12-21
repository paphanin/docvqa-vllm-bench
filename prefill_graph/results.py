"""Reconcile native replay observations, CUDA traces and frozen request outcomes."""
import csv
import gzip
import json
from collections import Counter, defaultdict
from statistics import mean

from bench.analysis import paired_scores, summarize
from bench.files import DATA, ROOT, file_hash, jsonl, keyed, read, rel, rows, write
from bench.score import score
from bench.study import gate
from matched_profile.analysis import concurrency, valid_request_clock, wire
from matched_profile.timeline import BATCH, DEVICE, ENCODER, owner, scope_index, trace_clock
from .campaign import differences


def save_csv(path, records):
    with path.open("w",encoding="utf-8",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def phase(s):
    if not s["prefill_requests"]:
        return "decode-only"
    return "mixed" if s["decode_requests"] else "prefill-only"


def coverage(steps):
    result={}
    for name in ("all","prefill-only","mixed","decode-only"):
        group=[s for s in steps if name=="all" or phase(s)==name]
        for s in group:
            assert s["dispatch_tokens"]==s["prefill_tokens"]+s["decode_tokens"] and s["padded_tokens"]>=s["dispatch_tokens"]>0
            assert s["dispatch_requests"]==s["prefill_requests"]+s["decode_requests"]<=4
            assert s["replay_marker"] in (None,[s["mode"],s["padded_tokens"]])
        replay=[s for s in group if s["replay_marker"]]
        result[name]={"steps":len(group),"modes":dict(Counter(s["mode"] for s in group)),
            "replayed_steps":len(replay),"fallback_steps":sum(s["mode"]=="NONE" for s in group),
            "graph_selected_without_marker":sum(s["mode"]!="NONE" and not s["replay_marker"] for s in group),
            "scheduled_tokens":sum(s["dispatch_tokens"] for s in group),
            "prefill_tokens":sum(s["prefill_tokens"] for s in group),"decode_tokens":sum(s["decode_tokens"] for s in group),
            "replayed_scheduled_tokens":sum(s["dispatch_tokens"] for s in replay),
            "padding_tokens":sum(s["padded_tokens"]-s["dispatch_tokens"] for s in group),
            "padded_tokens":sum(s["padded_tokens"] for s in group),
            "padded_shape_counts":dict(Counter(s["padded_tokens"] for s in group if s["mode"]!="NONE"))}
    return result


def trace_steps(path, steps):
    trace,=(path/"traces").glob("rank0.*.pt.trace.json.gz")
    with gzip.open(trace,"rt",encoding="utf-8") as src:
        data=json.load(src)
    clock=trace_clock(trace,data,read(path/"boundaries.json"),rows(path/"measured/requests.jsonl"))
    events=[e for e in data["traceEvents"] if e.get("ph")=="X"]
    scopes=sorted((e for e in events if e.get("cat")=="user_annotation" and BATCH.fullmatch(e["name"])),key=lambda e:e["ts"])
    enc=scope_index([e for e in events if e.get("cat")=="user_annotation" and e["name"]==ENCODER])
    idx=scope_index(scopes)
    for i,b in enumerate(scopes,1):
        b["step"]=i
    host={}
    launches=defaultdict(list)
    for e in events:
        if e.get("cat") not in ("cuda_runtime","cuda_driver"):
            continue
        b=owner(idx,e)
        c=e.get("args",{}).get("correlation")
        if c is None:
            continue
        step=b["step"] if b else 0
        loc=(step,bool(owner(enc,e)))
        assert c not in host or host[c]==loc
        host[c]=loc
        if "graphlaunch" in e["name"].lower():
            assert step and not loc[1]
            launches[step].append(c)
    nodes, ordinary=Counter(), Counter()
    gids=defaultdict(set)
    for e in events:
        a=e.get("args",{})
        if e.get("cat") not in DEVICE or a.get("device")!=0:
            continue
        c=a["correlation"]
        step,encoder=host[c]
        if a["graph id"]:
            assert a["graph node id"] and c in launches[step] and not encoder
            nodes[c]+=1
            gids[step].add(a["graph id"])
        elif step and not encoder and e["cat"]=="kernel":
            ordinary[step]+=1
    batch=[]
    for b in scopes:
        cq,ct,dq,dt=map(int,BATCH.fullmatch(b["name"]).groups())
        if not (ct+dt):
            continue
        s=steps[len(batch)]
        assert [cq,ct,dq,dt]==[s[k] for k in ("prefill_requests","prefill_tokens","decode_requests","decode_tokens")]
        i=b["step"]
        cs=launches[i]
        assert bool(cs)==bool(s["replay_marker"]) and all(nodes[c]>0 for c in cs)
        batch.append({"step":i,"phase":phase(s),"dispatch_tokens":s["dispatch_tokens"],"padded_tokens":s["padded_tokens"],
            "mode":s["mode"],"marker":bool(s["replay_marker"]),"graph_launches":len(cs),
            "graph_node_activities":sum(nodes[c] for c in cs),"ordinary_nonencoder_kernels":ordinary[i],
            "cuda_graph_ids":" ".join(map(str,sorted(gids[i]))),"launch_correlations":" ".join(map(str,cs)),
            "scope":b["name"],"cpu_pid":b["pid"],"cpu_tid":b["tid"],"cpu_start_us":b["ts"],"cpu_duration_us":b["dur"]})
    assert len(batch)==len(steps) and sum(r["graph_node_activities"] for r in batch)==sum(nodes.values())
    save_csv(path/"trace-batches.csv",batch)
    write(path/"trace-verification.json",{"trace":rel(trace),"clock":clock,"scope_shape_matches":len(batch),
          "all_graph_launches_correlated":True,"graph_launches":sum(map(len,launches.values())),
          "graph_node_activities":sum(nodes.values()),"phase_counts":{
              label:{"steps":len(bs),"replay_steps":sum(bool(r["graph_launches"]) for r in bs),
                     "graph_launches":sum(r["graph_launches"] for r in bs),"graph_nodes":sum(r["graph_node_activities"] for r in bs)}
              for label in ("prefill-only","mixed","decode-only") if (bs:=[r for r in batch if r["phase"]==label])}})
    return batch


def verify_run(campaign,plan,job):
    path=campaign/"runs"/job["id"]
    assert read(path/"outcome.json")["state"]=="measured"
    prof=job["profile"]
    manifest=keyed(rows(DATA/("dev_manifest.jsonl" if prof else "eval_manifest.jsonl")))
    order=plan["dev_order"] if prof else plan["eval_orders"][str(job["pair"])]["samples"]
    actual=rows(path/"measured/requests.jsonl")
    assert [r["sample_id"] for r in actual]==order
    inputs=keyed(rows(campaign/"inputs.jsonl"))
    assert all(r["request_sha256"]==inputs[r["sample_id"]]["request_sha256"] and
               r["image_sha256"]==inputs[r["sample_id"]]["image_sha256"] and valid_request_clock(r) for r in actual)
    assert all(wire(r)[0] for r in actual if r["status"]=="completed") and concurrency(actual)==4
    scores=score([manifest[k] for k in order],actual)
    summary=summarize(actual,scores)
    assert scores==rows(path/"scores.jsonl") and summary==read(path/"summary.json")
    for c in plan["warmup"]["concurrencies"]:
        warm=rows(path/"warmup"/f"c{c}"/"requests.jsonl")
        assert [r["sample_id"] for r in warm]==plan["warmup"]["samples"] and all(r["status"]=="completed" for r in warm)
    step_data=rows(path/"dispatch.jsonl")
    cov=coverage(step_data)
    if summary["completed"]==summary["expected"]:
        assert cov["all"]["prefill_tokens"]==summary["prompt_tokens"]
    if prof:
        trace_steps(path,step_data)
    else:
        assert "--profiler-config" not in read(path/"launch.json")["argv"] and not (path/"traces").exists()
        assert "start_profile_sent" not in read(path/"boundaries.json")
    write(path/"coverage.json",cov)
    return summary,cov


def development_gate(campaign,plan):
    jobs=[j for j in plan["jobs"] if j["profile"]]
    values=[verify_run(campaign,plan,j) for j in jobs]
    paths=[campaign/"runs"/j["id"] for j in jobs]
    diff=differences(*(read(p/"resolved-config.json") for p in paths))
    write(campaign/"resolved-development-diff.json",diff)
    q,p=(v[0] for v in values)
    guard=gate(q,p,plan["guardrail"])
    phases=values[1][1]
    # A stream can keep at least one decode alive at every prefill after the first.
    verified=all(phases[k]["replayed_steps"]>0 and phases[k]["modes"].get("PIECEWISE",0)>0 for k in ("mixed","prefill-only"))
    assert phases["all"]["graph_selected_without_marker"]==0
    files=[p/f for p in paths for f in ("worker.json","captured-objects.json","resolved-config.json","launch.json",
           "summary.json","dispatch.jsonl","trace-verification.json","trace-batches.csv","coverage.json","scores.jsonl")]
    files.extend([campaign/"resolved-development-diff.json"])
    verdict={"passed":guard and verified,"quality_guardrail":guard,"trace_verified_prefill_and_mixed_replay":verified,
             "plan_sha256":file_hash(campaign/"plan.json"),"frozen_Q1_P1":plan["configs"],
             "dev_evidence_sha256":{f.relative_to(campaign).as_posix():file_hash(f) for f in files},
             "development_outcomes":{"Q1":q,"P1":p},"orders":[j["id"] for j in plan["jobs"] if not j["profile"]]}
    write(campaign/"freeze.json",verdict)
    if not verdict["passed"]:
        raise RuntimeError("Development quality or capture feasibility gate failed")
    print("Development quality and trace checks passed. Candidate frozen.",flush=True)


def report(campaign,plan):
    from .report import build_report
    return build_report(campaign,plan)
