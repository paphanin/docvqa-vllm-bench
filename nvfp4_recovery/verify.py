"""Freeze the recovery environment and verify its raw and historical evidence offline."""
import re
import shutil
import sys
from pathlib import Path

from bench.files import ROOT, file_hash, read, rel, rows, write
from nvfp4.plan import checked
from .evidence import preservation


def freeze(c):
    d = c/"comparison"
    plan = checked(d)
    target = d/"environment-freeze.json"
    assert not target.exists()
    assert read(d/"development-gate.json")["passed"] and read(d/"freeze.json")["passed"]
    assert all(not (d/"runs"/j["id"]).exists() for j in plan["jobs"] if j["pair"])
    binding = [c/"packages/after-freeze.txt",c/"packages/package-diff.json",c/"packages/load-proof.json",
               c/"observer-amendment.json",d/"plan.json",d/"freeze.json",d/"development-gate.json",d/"process-protocol.json",
               d/"startup-recovery.json",d/"candidate-startup-recovery.json",ROOT/"nvfp4_recovery/stages.py",
               ROOT/"nvfp4_recovery/control.py"]
    write(target,{"before_confirmation":True,"sealed_files":{rel(p):file_hash(p) for p in binding},
         "backend":"automatic FlashInferCutlassNvFp4LinearKernel","arm_order":[j["arm"] for j in plan["jobs"] if j["pair"]],
         "same_package_freeze_sha256":plan["packages_sha256"],"decision":"Historical Q1 is incumbent. Apply the original quality guardrail; keep every measured interval."})


def verify(c):
    d=c/"comparison"
    plan=checked(d)
    references=[c/"plan.json",c/"smoke/plan.json",d/"plan.json",d/"smoke/plan.json"]
    for ref in references:
        checked(ref.parent)
    preservation(c,True)
    for p in (ROOT/"nvfp4_recovery").glob("*.py"):
        target=c/"source/nvfp4_recovery"/p.name
        if target.exists():
            assert file_hash(target)==file_hash(p)
        else:
            shutil.copyfile(p,target)
    for p in (ROOT/"nvfp4").glob("*.py"):
        target=c/"source/nvfp4"/p.name
        if target.exists():
            assert file_hash(target)==file_hash(p)
        else:
            shutil.copyfile(p,target)
    if (d/"environment-freeze.json").exists():
        for ref,h in read(d/"environment-freeze.json")["sealed_files"].items():
            assert file_hash(ROOT/ref)==h,ref
    raw={}
    measured={}
    for group in (c/"smoke",d/"smoke",d):
        for run in sorted((group/"runs").glob("*")):
            for p in sorted(run.rglob("*")):
                if p.is_file():
                    raw[rel(p)]=file_hash(p)
            collection=run/"measured/requests.jsonl"
            if not collection.exists():
                assert not (run/"measured").exists()
                measured[rel(run)]=0
                continue
            rr=rows(collection)
            ss=read(run/"summary.json")
            assert ss["attempted"]==len(rr)==len({r["sample_id"] for r in rr})
            assert all(file_hash(ROOT/r["request_path"])==r["request_sha256"] for r in {r["request_sha256"]:r for r in rr}.values())
            assert all((ROOT/r["raw_sse_path"]).is_file() and (ROOT/r["raw_text_path"]).is_file() for r in rr)
            elapsed=(max(r["t_ready"] or r["t_failure"] for r in rr)-min(r["t_submit"] for r in rr))/1e9
            assert abs(elapsed-ss["makespan_s"])<1e-9
            assert file_hash(run/"packages.txt")==plan["packages_sha256"]
            measured[rel(run)]=len(rr)
    sequences={}
    for pair,spec in plan["instances"].items():
        items=rows(ROOT/spec["file"])
        assert file_hash(ROOT/spec["file"])==spec["sha256"] and len(items)==spec["count"]==len(set(x["instance_id"] for x in items))
        if pair!="0":
            order=[(x["page_id"],x["request_sha256"]) for x in items]
            assert order==order[:200]*5 and len(set(x[0] for x in order))==200
        sequences[pair]=len(items)
    links=[]
    for page in (c/"REPORT.md",c/"REPRODUCE.md"):
        for link in re.findall(r"\]\(([^)\s]+)\)",page.read_text(encoding="utf-8")):
            if "://" not in link:
                links.append(page.parent/link.split("#")[0])
    old=c/"run-evidence-sha256.json"
    if old.exists():
        assert read(old)==raw
    else:
        write(old,raw)
    assert all(p.exists() for p in links if p != c/"verification.json"),[str(p) for p in links if not p.exists() and p != c/"verification.json"]
    actual=read(c/"analysis/outcome.json")
    assert sum(measured.values())==1+20*actual["per_run_count"]+980*actual["confirmation_runs"]
    write(c/"verification.json",{"passed":True,"raw_file_hashes":len(raw),"measured_including_dedicated_smoke":sum(measured.values()),
        "counts_by_directory":measured,"unique_manifest_instance_counts":sequences,"local_report_links_checked":len(links),
        "historical_files":read(c/"archive-verification.json"),"tests":"protocol-tests.log",
        "report_sha256":file_hash(c/"REPORT.md"),"raw_manifest_sha256":file_hash(old)})
    assert all(p.exists() for p in links)


if __name__=="__main__":
    c=Path(sys.argv[1]).resolve()
    (freeze if sys.argv[2]=="freeze" else verify)(c)
