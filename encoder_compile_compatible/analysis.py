"""Analyze the two compatible arms with the existing CUPTI and wire audits."""
import csv
import gzip
import json
import re
from collections import Counter, defaultdict
from unittest.mock import patch

from bench.files import file_hash, read, write
from bench.study import gate
from encoder_compile import analysis as previous
from matched_profile.timeline import ENCODER, owner, save_csv, scope_index
from .plan import differences
from .policy import ARMS, E, ENDPOINT, FLAG, Q, validate_boundary


def config_audit(campaign,plan,qjob,ejob):
    dirs=[campaign/"runs"/j["id"] for j in (qjob,ejob)]
    worker_policy={a:read(p/"pre-model-policy.json") for a,p in zip(ARMS,dirs)}
    for rec in worker_policy.values():
        validate_boundary(rec)
    checks={}
    for a,p in zip(ARMS,dirs):
        checks[a]=worker_policy[a]["arm"]==a and read(p/"compatible-worker-check.json")["passed"]
    reasons={"compilation_config."+FLAG:"Requested native encoder compilation switch.",
             "compilation_config.cache_dir":"Native compiler cache key/path.",
             "compilation_config.local_cache_dir":"Native rank-local compiler cache.",
             "compilation_config.traced_files":"Native list of traced source dependencies.",
             "compilation_config.compilation_time":"Measured decoder compiler timing.",
             "compilation_config.encoder_compilation_time":"Measured native encoder compiler timing.",
             "instance_id":"Process identity.","profiler_config.torch_profiler_dir":"Run-specific profile destination.",
             "quant_config":"Python object address; the native Fp8Config class, actual methods and kernels are checked."}
    stages={}
    for key in ("pre-model-config.json","resolved-config.json","final-worker-config.json"):
        cfgs=[read(p/key) for p in dirs]
        changes=differences(*cfgs)
        why={k:reasons.get(k) for k in changes}
        for k in changes:
            if re.fullmatch(r"compilation_config\.(enabled|disabled)_custom_ops\.[\w.]+",k):
                # Pinned CompilationConfig stores counters here, while custom_ops
                # and pass_config contain the independently compared policy.
                why[k]="CustomOp occurrence counter from module construction or tracing. Selection, fusion policy and linear methods are compared separately."
        checked_quant=len({re.sub(r" at 0x[0-9A-Fa-f]+","",str(c["quant_config"])) for c in cfgs})==1
        dims=all(c["compilation_config"]["compile_ranges_endpoints"]==[ENDPOINT] and c["scheduler_config"]["max_num_batched_tokens"]==ENDPOINT for c in cfgs)
        checks[key]=(changes.get("compilation_config."+FLAG)=={Q:False,E:True} and all(why.values()) and checked_quant and dims)
        stages[key]={"diff":changes,"explanations":why,"unexplained":[k for k in why if not why[k]],"sha256":{a:file_hash(p/key) for a,p in zip(ARMS,dirs)}}
    vision=[read(p/"vision-identity.json") for p in dirs]
    checks["same_vision_and_parameters"]=(all(vision[0][k]==vision[1][k] for k in vision[0] if k!="supported_modules")
                                         and set(vision[0]["supported_modules"])==set(vision[1]["supported_modules"]))
    return {"arms":list(ARMS),"run_ids":[p.name for p in dirs],"stages":stages,"pre_model_policies":worker_policy,
            "checks":checks,"passed":all(checks.values())}


def vision_ops(path,dest):
    """Retain operation names actually launched by each decorated vision class."""
    with gzip.open(next((path/"traces").glob("rank0.*.pt.trace.json.gz")),"rt") as f:
        ev=[r for r in json.load(f)["traceEvents"] if r.get("ph")=="X"]
    calls=scope_index([r for r in ev if r.get("cat")=="user_annotation" and r["name"].startswith(previous.PREFIX)])
    enc=scope_index([r for r in ev if r.get("cat")=="user_annotation" and r["name"]==ENCODER])
    launch=defaultdict(set)
    for r in ev:
        if r.get("cat") not in ("cuda_runtime","cuda_driver"):
            continue
        c=r.get("args",{}).get("correlation")
        if c is None:
            continue
        marker=owner(calls,r)
        if owner(enc,r):
            tag=marker["name"][len(previous.PREFIX):].split("/") if marker else []
            launch[c].add((tag[0],tag[2]) if tag else ("outside supported calls","outer encoder"))
        else:
            launch[c].add(("outside encoder",""))
    groups=defaultdict(lambda:[0,0.])
    for r in ev:
        if r.get("cat")!="kernel" or r.get("args",{}).get("device")!=0:
            continue
        targets=launch.get(r["args"].get("correlation"),set())
        if len(targets)!=1:
            continue
        cls,branch=next(iter(targets))
        if cls=="outside encoder":
            continue
        totals=groups[cls,branch,r["name"]]
        totals[0]+=1
        totals[1]+=r["dur"]/1000
    out=[{"class":k[0],"native_branch":k[1],"kernel":k[2],"count":v[0],"summed_ms":v[1]} for k,v in sorted(groups.items())]
    save_csv(dest/"vision-operations.csv",out,["class","native_branch","kernel","count","summed_ms"])


def inspect(campaign,plan,job):
    # The existing proof parser's 'Q1' branch denotes encoder compilation off.
    # Raw records, directories, tables and decisions keep the new arm names.
    native=previous.vision_trace
    def trace(path,dest,after,arm):
        assert arm in ARMS
        return native(path,dest,after,"Q1" if arm==Q else "E1")
    with patch.object(previous,"vision_trace",trace):
        result=previous.inspect(campaign,plan,job)
    path=campaign/"runs"/job["id"]
    pre=read(path/"pre-model-policy.json")
    validate_boundary(pre)
    result["checks"]["pre_model_and_final_policy"]=(pre["arm"]==job["arm"] and pre["plan_sha256"]==file_hash(campaign/"plan.json")
        and read(path/"final-worker-config.json")["compilation_config"]["compile_ranges_endpoints"]==[ENDPOINT])
    result["compiler_counter_diff"]={k:{"before":v["Q1"],"after":v["E1"]} for k,v in result["compiler_counter_diff"].items()}
    result["pre_model_policy"]=pre
    dest=campaign/"analysis"/path.name
    if job["profile"]:
        vision_ops(path,dest)
    write(dest/"inspection.json",result)
    return result


def development_gate(campaign,plan):
    jobs=plan["jobs"][:4]
    results=[inspect(campaign,plan,j) for j in jobs]
    comparisons={}
    for side,q,e in (("off",0,1),("on",3,2)):
        audit=config_audit(campaign,plan,jobs[q],jobs[e])
        write(campaign/f"resolved-dev-{side}-diff.json",audit)
        comparisons[side]={"controls":audit["passed"],"quality":gate(results[q]["summary"],results[e]["summary"],plan["guardrail"])}
    checks={"matched_controls_and_quality":all(all(v.values()) for v in comparisons.values()),
            "all_run_checks":all(all(r["checks"].values()) for r in results),"steady_after_warmup":all(r["steady"] for r in results)}
    g={"passed":all(checks.values()),"checks":checks,"comparisons":comparisons,
       "runs":{r["job"]["id"]:{"checks":r["checks"],"warmed":r["steady"],"quality":{k:r["summary"][k] for k in ("outcome_anls","outcome_em","failures","truncations")}} for r in results}}
    write(campaign/"development-gate.json",g)
    return g
