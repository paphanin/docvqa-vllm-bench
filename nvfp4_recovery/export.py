"""Export compact evidence tables from the completed jobs and the retained smoke."""
import csv
import json
import re
import sys
from datetime import datetime
from pathlib import Path

from bench.files import ROOT, file_hash, keyed, read, rel, rows, write


def table(path, records):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def tuning(path):
    text=(path/"server.log").read_text(errors="replace")
    time_pattern=r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+).*?\[Autotuner\]: Autotuning process (starts|ends)"
    events=re.findall(time_pattern,text)
    elapsed=None
    if [r[1] for r in events]==["starts","ends"]:
        start,end=(datetime.strptime(r[0],"%Y-%m-%d %H:%M:%S,%f") for r in events)
        elapsed=(end-start).total_seconds()
    return {"startup_autotuner_span_s":elapsed,"startup_autotuner_events":events,
            "local_flashinfer_build_modules":re.findall(r"Building JIT module ([^;\s]+)",text),
            "scale_warning_count":sum("global scale is different" in r.lower() for r in text.splitlines())}


def export(c):
    d=c/"comparison"
    out=c/"analysis"
    results=[read(p) for p in sorted((d/"analysis").glob("*/inspection.json"))]
    per,byarm=[],{}
    for r in results:
        job=r["job"]
        path=d/"runs"/r["directory"]
        s,g=r["summary"],r["graph"]["all"]
        if job["pair"]==0:
            byarm[job["arm"],job["profile"]]=path
        t=tuning(path)
        per.append({"run":path.name,"arm":job["arm"],"pair":job["pair"],"profile":job["profile"],
            **{k:v for k,v in s.items() if not isinstance(v,list)},**r["resources"],
            "startup_autotuner_span_s":t["startup_autotuner_span_s"],"target_local_build": "fp4_gemm_cutlass_sm120" in t["local_flashinfer_build_modules"],
            "num_scale_warnings":t["scale_warning_count"],"steps":g["steps"],"replayed_steps":g["replayed_steps"],
            "fallback_steps":g["fallback_steps"],"scheduled_tokens":g["scheduled_tokens"],"replayed_scheduled_tokens":g["replayed_scheduled_tokens"],
            "padding_tokens":g["padding_tokens"],"scheduled_prefill_tokens":g["prefill_tokens"],"scheduled_decode_tokens":g["decode_tokens"],
            "executed_image_items":r["images"]["executed_image_items"],"steady":r["steady"],"measured_notices":json.dumps(r["measured_notices"]),
            "pause_count":r["pause_count"],"longest_four_busy_no_terminal_s":r["longest_full_gap_s"],
            "inspection":rel(d/"analysis"/path.name/"inspection.json"),"run_directory":rel(path)})
    if per:
        table(out/"per-run.csv",per)
    dev=[]
    modes=[p for p in (False,True) if all((a,p) in byarm for a in ("Q1","N1"))]
    changed={}
    for prof in modes:
        label="on" if prof else "off"
        q,n=[keyed(rows(byarm[a,prof]/"scores.jsonl")) for a in ("Q1","N1")]
        assert q.keys()==n.keys() and len(q)==20
        changed[label]={"losses":[k for k in q if q[k]["outcome_em"]>n[k]["outcome_em"]],
                        "gains":[k for k in q if q[k]["outcome_em"]<n[k]["outcome_em"]]}
        for k in q:
            assert q[k]["references"]==n[k]["references"]
            dev.append({"profile":label,"page":k,"references":json.dumps(q[k]["references"],ensure_ascii=False),
                **{f"{a}_{field}":ss[k][field] for a,ss in [("Q1",q),("N1",n)] for field in ("answer","outcome_anls","outcome_em","status")}})
    if dev:
        table(out/"development-answers.csv",dev)
    startups=[]
    for base in (c/"smoke",d/"smoke",d):
        for path in sorted((base/"runs").glob("*")):
            if not (path/"server.log").is_file():
                continue
            starts=read(path/"startup.json") if (path/"startup.json").is_file() else {}
            m=read(path/"worker-library-maps.json") if (path/"worker-library-maps.json").is_file() else {}
            outcome=read(path/"outcome.json") if (path/"outcome.json").is_file() else {}
            summary=read(path/"summary.json") if (path/"summary.json").is_file() else {}
            startups.append({"run":rel(path),"state":outcome.get("state","startup interrupted"),"error":outcome.get("error"),
                "measured_requests":summary.get("attempted",0),"startup_seconds":starts.get("duration_ns",0)/1e9 if starts else None,
                "target_mapped":m.get("has_target"),"target_build_unchanged":m.get("prior_target_build_files_unchanged"),
                "process_group":starts.get("process_group"),"startup_log_sha256":file_hash(path/"server.log"),**tuning(path)})
    write(out/"startup-ledger.json",startups)
    qgate=read(d/"off-gate.json") if (d/"off-gate.json").is_file() else None
    final=read(d/"analysis/comparison.json") if (d/"analysis/comparison.json").is_file() else None
    prof=[r["directory"] for r in results if r["job"]["profile"]]
    write(out/"outcome.json",{"incumbent":"historical Q1","smoke":read(d/"smoke/gate.json"),"off_gate":qgate,
        "same_environment_paired_development_outcomes":len(dev),"unique_development_pages":len({r['page'] for r in dev}),
        "matched_profiles":prof,"matched_profile_runs":len(prof),
        "development_gate":read(d/"development-gate.json") if (d/"development-gate.json").is_file() else None,
        "confirmation_runs":sum(r["job"]["pair"]>0 for r in results),
        "confirmation_requests":sum(r["summary"]["attempted"] for r in results if r["job"]["pair"]),
        "confirmation":final,"per_run_count":len(per),"development_em_changes":changed})


if __name__=="__main__":
    export(Path(sys.argv[1]).resolve())
