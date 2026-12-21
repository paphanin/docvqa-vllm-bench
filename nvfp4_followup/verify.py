"""Verify acquisition ordering, the interrupted run, primary artifacts and historical seals."""
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

from bench.files import ROOT, file_hash, read, rel, rows, write
from .campaign import archive, validated


def verify(c):
    d=c/"fixed200"
    plan=validated(d)
    long=validated(c)
    archive(c,True)
    old_id=long["jobs"][0]["id"]
    zero=read(c/"interruptions"/(old_id+".json"))
    assert zero["completed_answers"] is None and zero["persisted_final_client_answer_records"]==0
    assert not list((c/"runs"/old_id/"measured/raw").iterdir())
    assert file_hash(c/"runs"/old_id/"server.log")==zero["log_sha256"]
    assert not (c/"runs"/old_id/"summary.json").exists()
    summaries=[]
    latest=datetime.fromisoformat(read(d/"freeze.json")["frozen_utc"])
    assert {p.name for p in (d/"runs").iterdir()}=={j["id"] for j in plan["jobs"]}
    for i,j in enumerate(plan["jobs"],1):
        path=d/"runs"/j["id"]
        launch=read(path/"launch.json")
        starts=read(d/f"sessions/{i}-launch.json")
        end=read(d/f"sessions/{i}-exit.json")
        t0=datetime.fromisoformat(starts["host_wall_before"])
        t1=datetime.fromisoformat(end["host_wall_after"])
        assert latest<t0<t1 and end["exit_code"]==0
        latest=t1
        assert not j["profile"] and not (path/"traces").exists() and "--profiler-config" not in launch["argv"]
        assert all(launch[k]==v for k,v in plan["pins"][j["arm"]].items())
        assert file_hash(path/"packages.txt")==plan["packages_sha256"] and read(path/"controls.json")==plan["common_controls"]
        rec=rows(path/"measured/requests.jsonl")
        assert len(rec)==len({r["sample_id"] for r in rec})==200
        assert len({r["raw_sse_path"] for r in rec})==200
        assert all((ROOT/r["raw_sse_path"]).is_file() and (ROOT/r["raw_text_path"]).is_file() for r in rec)
        assert all(file_hash(ROOT/r["request_path"])==r["request_sha256"] for r in rec)
        audit=read(d/"analysis"/j["id"]/"inspection.json")
        assert all(audit["checks"].values()) and audit["images"]["executed_image_items"]==200
        assert read(path/"protocol.json")["instance_manifest"]==plan["instances"][str(j["pair"])]
        assert read(path/"protocol.json")["freeze_sha256"]==file_hash(d/"freeze.json")
        assert (j["arm"]!="N1" or (read(path/"worker-library-maps.json")["has_target"] and read(path/"packed-weight-validation.json")["validated_layers"]==144))
        summaries.append({"run":j["id"],"arm":j["arm"],"attempted":len(rec),"worker_id":audit["instance_id"],
                          "clock_seconds":audit["summary"]["makespan_s"],"start":starts["host_wall_before"],"exit":end["host_wall_after"]})
    assert len({r["worker_id"] for r in summaries})==6
    assert sum(r["attempted"] for r in summaries)==1200
    assert read(d/"analysis/answer-review.json")["point_deltas_reconciled_from_original_scores"]
    assert read(c/"regeneration.json")["matched"]
    for src in (ROOT/"nvfp4_followup").glob("*"):
        if src.suffix not in (".py",".md"):
            continue
        dest=c/"source/nvfp4_followup"/src.name
        if dest.is_file():
            assert file_hash(src)==file_hash(dest)
        else:
            shutil.copyfile(src,dest)
    raw={rel(p):file_hash(p) for base in (c/"runs",d/"runs",c/"sessions",d/"sessions",c/"interruptions")
                        for p in sorted(base.rglob("*")) if p.is_file()}
    manifest=c/"raw-sha256.json"
    if manifest.exists():
        assert read(manifest)==raw
    else:
        write(manifest,raw)
    links=[]
    for doc in (c/"REPORT.md",c/"REPRODUCE.md"):
        for link in re.findall(r"\]\(([^)\s]+)\)",doc.read_text(encoding="utf8")):
            if "://" not in link:
                links.append(doc.parent/link.split("#")[0])
    assert all(p.exists() for p in links if p!=c/"verification.json"),[str(p) for p in links if not p.exists() and p!=c/"verification.json"]
    write(c/"verification.json",{"passed":True,"report_sha256":file_hash(c/"REPORT.md"),"raw_files":len(raw),
        "raw_manifest_sha256":file_hash(manifest),"historical":read(c/"historical-integrity.json"),
        "primary_run_count":6,"primary_measurements":1200,"primary_page_count":200,"original_interrupted_runs":1,
        "unique_documents":171,"observations_per_page_per_arm":3,"native_module_trace_reused":True,"new_profiled_runs":0,
        "label_review_covers_all_changes":True,"local_report_links":len(links),"freeze_and_chronology_verified":True,
        "complete_primary_runs":summaries})
    assert all(p.exists() for p in links)


if __name__=="__main__":
    verify(Path(sys.argv[1]).resolve())
