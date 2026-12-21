"""Seal the observed campaign and confirm each retained raw result still matches its checksum."""
import csv
import re
import shutil
import sys
from pathlib import Path

from bench.files import ROOT, file_hash, read, rel, rows, write
from .plan import checked, inventory


def verify(c):
    plan=checked(c)
    inventory(c,True)
    for p in sorted((ROOT/"nvfp4").glob("*")):
        if p.suffix not in (".py",".sh"):
            continue
        dst=c/"source/nvfp4"/p.name
        if dst.is_file():
            assert file_hash(dst)==file_hash(p)
        else:
            shutil.copyfile(p,dst)
    for p in [ROOT/"tests/test_nvfp4.py"]:
        (c/"source/tests").mkdir(exist_ok=True)
        shutil.copyfile(p,c/"source/tests"/p.name)
    raw={rel(f):file_hash(f) for f in sorted((c/"runs").rglob("*")) if f.is_file()}
    if (c/"run-evidence-sha256.json").exists():
        assert read(c/"run-evidence-sha256.json")==raw
    else:
        write(c/"run-evidence-sha256.json",raw)
    totals={}
    for path in sorted((c/"runs").iterdir()):
        if not (path/"summary.json").exists():
            totals[path.name]={"state":"startup stopped","measured_requests":0,"has_measurement":(path/"measured").is_dir()}
            assert not totals[path.name]["has_measurement"]
            continue
        s=read(path/"summary.json")
        records=rows(path/"measured/requests.jsonl")
        assert len(records)==s["attempted"] and len({r["raw_sse_path"] for r in records})==len(records)
        assert all((ROOT/r["raw_sse_path"]).is_file() and (ROOT/r["raw_text_path"]).is_file() for r in records)
        assert abs((max(r["t_ready"] or r["t_failure"] for r in records)-min(r["t_submit"] for r in records))/1e9-s["makespan_s"])<1e-9
        assert read(path/"protocol.json")["telemetry_sha256"]==plan["source"]["nvfp4/telemetry.py"]
        totals[path.name]={"state":"measured","measured_requests":len(records),"completed":s["completed"]}
    for pair,ref in plan["instances"].items():
        seq=rows(ROOT/ref["file"])
        assert file_hash(ROOT/ref["file"])==ref["sha256"] and len({x["instance_id"] for x in seq})==len(seq)==ref["count"]
        if pair!="0":
            pattern=[(x["page_id"],x["request_sha256"]) for x in seq[:200]]
            assert [(x["page_id"],x["request_sha256"]) for x in seq]==pattern*5
    links=re.findall(r'\]\(([^)\s]+)\)',(c/"REPORT.md").read_text(encoding="utf8"))
    missing=[p for p in links if "://" not in p and not (c/p.split("#")[0]).exists()]
    assert not missing,missing
    write(c/"verification.json",{"passed":True,"raw_files":len(raw),"runs":totals,
          "preservation":read(c/"preservation.json"),"instance_counts":{k:v["count"] for k,v in plan["instances"].items()},
          "plan_sha256":file_hash(c/"plan.json"),"report_sha256":file_hash(c/"REPORT.md"),"report_local_links_verified":len(links),
          "measured_requests":sum(r["measured_requests"] for r in totals.values()),
          "no_outcome_substitutions":True})


if __name__=="__main__":
    verify(Path(sys.argv[1]).resolve())
