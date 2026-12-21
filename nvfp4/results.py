"""Apply the prespecified gates and produce the NVFP4 campaign comparison."""
import csv
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import geometric_mean, mean

from bench.analysis import paired_scores
from bench.files import file_hash, jsonl, read, rel, rows, write
from bench.study import gate
from matched_profile.timeline import save_csv
from prefill_graph.campaign import differences
from .analysis import inspect
from .plan import checked


def config_diff(c, title, q, n):
    explanations={
        "model_config.model":"Different pinned checkpoint, common served alias.",
        "model_config.tokenizer":"Checkpoint-local tokenizer; all token IDs and vocabulary verified equal.",
        "model_config.quantization":"Native compressed-tensors W4A4 versus historical FP8.",
        "model_config.hf_config.transformers_version":"Exporter metadata; the installed Transformers version is the same.",
        "model_config.hf_config.dtype":"Checkpoint dtype metadata; worker compute and protected module dtypes verified.",
        "model_config.hf_config.vision_config.dtype":"Checkpoint vision dtype metadata; worker precision and tensor hashes verified.",
        "instance_id":"Fresh engine instance.","quant_config":"Quantization implementation object and process address.",
        "compilation_config.custom_ops":"Native FP8 configuration adds the quant_fp8 custom operation for Q1. N1 uses its native FP4 path; the requested compilation configuration is identical.",
        "compilation_config.pass_config.fuse_norm_quant":"Native automatic fusion resolution for the quantization path. The requested pass configuration is identical; actual activation work is described by the trace.",
        "compilation_config.cache_dir":"Model- and backend-specific compiler cache.",
        "compilation_config.local_cache_dir":"Model- and backend-specific compiler cache.",
        "compilation_config.compilation_time":"Observed compilation time.",
        "compilation_config.traced_files":"Native compiler source dependencies.",
        "profiler_config.torch_profiler_dir":"Per-run trace export location.",
        "kernel_config.linear_backend_per_quant":"Predeclared N1 compatibility selection, used only after verified fallback."}
    records={}
    unknown=set()
    for filename in ("pre-model-config.json","resolved-config.json","final-worker-config.json"):
        diff=differences(read(q/filename),read(n/filename))
        output={}
        for k,d in diff.items():
            why=explanations.get(k)
            if k.startswith(("compilation_config.enabled_custom_ops.","compilation_config.disabled_custom_ops.")):
                why="Native custom-op occurrence counts for the realized graph."
            if why is None:
                unknown.add(k)
            output[k]={"Q1":d["Q1"],"N1":d["P1"],"explanation":why}
        records[filename]=output
    a,b=(read(x/"module-identity.json") for x in (q,n))
    protected=lambda identity:{k:{key:m[key] for key in ("class","parameters","method","scheme")} for k,m in identity["modules"].items() if any(x in k for x in ("visual","embed_tokens","lm_head"))}
    checks={"common_reported_controls":read(q/"controls.json")==read(n/"controls.json"),
            "vision_attention":a["vision_attention"]==b["vision_attention"],
            "protected_module_precision_and_method":protected(a)==protected(b),
            "unexplained_differences":sorted(unknown)}
    passed=all(v for k,v in checks.items() if k!="unexplained_differences") and not unknown
    write(c/f"resolved-{title}-diff.json",{"Q1":q.name,"N1":n.name,"boundaries":records,"checks":checks,"passed":passed})
    return passed


def observed(c,plan,job):
    path=c/"runs"/job["id"]
    if (c/"startup-recovery.json").exists():
        recovery=read(c/"startup-recovery.json")
        if recovery["original"]==job["id"]:
            path=c/"runs"/recovery["measured_attempt"]
    other=path.with_name(path.name+"-cutlass")
    if other.exists():
        path=other
    record=inspect(c,plan,job,path)
    return record,path


def development(c,plan):
    pairs={}
    results=[]
    for job in plan["jobs"][:4]:
        r,path=observed(c,plan,job)
        pairs[job["profile"],job["arm"]]=(r,path)
        results.append(r)
    checks={}
    for prof in (False,True):
        name="on" if prof else "off"
        (q,qp),(n,np)=[pairs[prof,a] for a in ("Q1","N1")]
        checks[name+" paired controls"]=config_diff(c,"dev-"+name,qp,np)
        checks[name+" quality"]=gate(q["summary"],n["summary"],plan["guardrail"])
    checks["all run integrity, workload, cache and execution checks"]=all(all(r["checks"].values()) for r in results)
    checks["warmed development"]=all(r["steady"] for r in results)
    pauses=[r["directory"] for r in results if r["pause_count"]]
    if pauses:
        investigation=c/"development-pause-review.json"
        checks["development pauses investigated"]=investigation.exists() and sorted(read(investigation)["reviewed_runs"])==sorted(pauses)
    outcome={"checks":checks,"passed":all(checks.values()),"pauses_to_review":pauses,
             "outcomes":[{"run":r["directory"],"summary":r["summary"],"steady":r["steady"],"checks":r["checks"]} for r in results],
             "profile_companion_throughput_ratio":{a:pairs[True,a][0]["summary"]["completed_per_s"]/pairs[False,a][0]["summary"]["completed_per_s"] for a in ("Q1","N1")}}
    write(c/"development-gate.json",outcome)
    if outcome["passed"] and not (c/"freeze.json").exists():
        write(c/"freeze.json",{"passed":True,"plan_sha256":file_hash(c/"plan.json"),"gate_sha256":file_hash(c/"development-gate.json"),
              "native_kernels":pairs[True,"N1"][0]["kernels"],"backend":"cutlass override" if (c/"compatibility.json").exists() else "automatic",
              "inputs":plan["instances"],"sampler":plan["source"]["nvfp4/telemetry.py"]})
    return results,outcome


def confirmation(c,plan):
    results=[]
    pairs=[]
    all_scores={a:[] for a in ("Q1","N1")}
    for i in (1,2,3):
        by_arm={}
        for job in [j for j in plan["jobs"] if j["pair"]==i]:
            r,path=observed(c,plan,job)
            results.append(r)
            by_arm[job["arm"]]=(r,path)
            raw=rows(path/"scores.jsonl")
            for repeat in range(1,6):
                group=[{**s,"sample_id":s["page_id"]} for s in raw if s["pass_index"]==repeat]
                assert len(group)==len({g["sample_id"] for g in group})==200
                all_scores[job["arm"]].append(group)
        (q,qp),(n,np)=[by_arm[a] for a in ("Q1","N1")]
        a,b=q["summary"],n["summary"]
        assert config_diff(c,f"pair-{i}",qp,np) and all(q["checks"].values()) and all(n["checks"].values())
        pairs.append({"pair":i,"Q1":qp.name,"N1":np.name,"Q1_per_s":a["completed_per_s"],"N1_per_s":b["completed_per_s"],
                      "ratio":b["completed_per_s"]/a["completed_per_s"],
                      **{k[:-2]+"_delta_ms":1000*(b[k]-a[k]) for k in a if k.startswith(("p50_","p95_"))},
                      **{k+"_delta":b[k]-a[k] for k in ("outcome_anls","outcome_em","failures","truncations","prompt_tokens","output_tokens")},
                      "model_load_delta_MiB":n["resources"]["model_load_MiB"]-q["resources"]["model_load_MiB"],
                      "warmed":q["steady"] and n["steady"],"Q1_pauses":q["pause_count"],"N1_pauses":n["pause_count"]})
    assert all(len(v)==15 for v in all_scores.values())
    pg,ci=paired_scores(all_scores["Q1"],all_scores["N1"])
    assert ci["groups"]==171 and ci["unique_pages"]==200
    jsonl(c/"analysis/paired-pages.jsonl",pg)
    pooled={}
    for arm,repeats in all_scores.items():
        maps=[{s["sample_id"]:s for s in rep} for rep in repeats]
        pooled[arm]={k:mean(mean(m[sid][k] for m in maps) for sid in maps[0]) for k in ("outcome_anls","outcome_em")}
        pooled[arm].update({k:sum(r["summary"][k] for r in results if r["job"]["arm"]==arm) for k in ("failures","truncations")})
    quality={**ci,"pooled":pooled,"passed":gate(pooled["Q1"],pooled["N1"],plan["guardrail"]),"observations_per_page_per_arm":15}
    write(c/"analysis/quality.json",quality)
    save_csv(c/"analysis/paired-comparisons.csv",pairs)
    summary={"pairs":pairs,"geometric_mean":geometric_mean(r["ratio"] for r in pairs),"quality":quality}
    write(c/"analysis/comparison.json",summary)
    return results,summary


if __name__=="__main__":
    c=Path(sys.argv[1]).resolve()
    plan=checked(c)
    if sys.argv[2]=="inspect":
        job=plan["jobs"][int(sys.argv[3])-1]
        observed(c,plan,job)
    elif sys.argv[2]=="dev":
        print(development(c,plan)[1]["checks"])
    else:
        print(confirmation(c,plan)[1]["geometric_mean"])
