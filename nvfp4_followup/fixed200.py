"""Seal the symmetric one-pass comparison after a verified WSL init-scope interruption."""
import copy
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

from bench.files import ROOT, atomic, file_hash, read, rel, rows, write
from .campaign import RECOVERY, validated


def initialize(c):
    old=validated(c)
    reason=c/"interruptions"/(old["jobs"][0]["id"]+".json")
    interrupted=read(reason)
    assert interrupted["persisted_final_client_answer_records"]==0 and interrupted["completed_answers"] is None
    assert len(list((c/"runs").iterdir()))==1
    d=c/"fixed200"
    d.mkdir(exist_ok=False)
    plan=copy.deepcopy(old)
    plan["campaign"]=c.name+"-fixed200"
    plan["supersedes_for_remaining_collection"]={"five_pass_plan":rel(c/"plan.json"),"sha256":file_hash(c/"plan.json"),
        "interruption":rel(reason),"interruption_sha256":file_hash(reason),"parent_metrics_available":False}
    plan["analysis_rules"].update(passes_per_process=1,quality_repeats_per_page_per_arm=3)
    protocol=(c/"PROTOCOL.md").read_text(encoding="utf-8")
    protocol=protocol.replace("then five continuous passes of its pair’s order through four closed-loop client slots. Keep the slots active across pass boundaries.",
                              "then one complete pass of its pair’s 200-page order through four closed-loop client slots.")
    protocol=protocol.replace("1,000 requests per process, and 15 observations per page per arm","200 requests per process, and three observations per page per arm")
    protocol=protocol.replace("average all 15 outcomes per arm","average all three outcomes per arm")
    protocol+="\n\n"+(c/"PROTOCOL-200.md").read_text(encoding="utf-8")
    atomic(d/"PROTOCOL.md",protocol.encode())
    plan["analysis_rules"].update(file=rel(d/"PROTOCOL.md"),sha256=file_hash(d/"PROTOCOL.md"))
    for k in ("nvfp4_followup/fixed200.py","nvfp4_followup/analysis.py"):
        plan["source"][k]=file_hash(ROOT/k)
    for k,v in plan["source"].items():
        dest=d/"source"/k
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/k,dest)
        assert file_hash(dest)==v
    for key,spec in old["instances"].items():
        src=ROOT/spec["file"]
        dest=d/"instances"/src.name
        lines=src.read_bytes().splitlines(keepends=True)
        assert len(lines)==1000 and file_hash(src)==spec["sha256"]
        atomic(dest,b"".join(lines[:200]))
        seq=rows(dest)
        assert len(seq)==len({r["page_id"] for r in seq})==200 and all(r["pass"]==1 for r in seq)
        plan["instances"][key]={"file":rel(dest),"sha256":file_hash(dest),"count":len(seq),
           "scheduled_prompt_tokens":sum(r["expected_prompt_tokens"] for r in seq),"source_first_pass":spec}
    for j in plan["jobs"]:
        j["id"]=j["id"].rsplit("-",1)[0]+"-200pg"
    for relfile in ("development-gate.json","packages.txt","preflight.json","provenance/snapshot.json","runtime/setup/serve-help.txt"):
        dst=d/relfile
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(c/relfile,dst)
    write(d/"plan.json",plan)
    write(d/"plan-seal.json",{"sha256":file_hash(d/"plan.json")})
    write(d/"freeze.json",{"passed":True,"scope":"Independent unprofiled 200-page follow-up plan integrity",
        "original_development_gate_passed":False,"historical_gate":rel(RECOVERY/"comparison/development-gate.json"),
        "gate_sha256":file_hash(d/"development-gate.json"),"plan_sha256":file_hash(d/"plan.json"),"protocol_sha256":file_hash(d/"PROTOCOL.md"),
        "frozen_utc":datetime.now(timezone.utc).isoformat(),"runs_at_freeze":0,"prior_attempts_with_scores":0,
        "order":plan["jobs"],"page_orders":plan["instances"],"package_sha256":plan["packages_sha256"]})
    validated(d)


if __name__=="__main__":
    initialize(Path(sys.argv[1]).resolve())
