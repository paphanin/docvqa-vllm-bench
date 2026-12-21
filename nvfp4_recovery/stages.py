"""Resolve retained pre-request interruptions without replacing any measured interval."""
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

from bench.files import atomic, file_hash, read, rel, write
from nvfp4 import results
from nvfp4.analysis import inspect
from nvfp4.plan import checked
from .campaign import check_off
from .validated import with_alias


def observed(d, plan, job):
    path = d/"runs"/job["id"]
    for f in (d/"startup-recovery.json", d/"candidate-startup-recovery.json"):
        if f.is_file():
            record=read(f)
            if record["original"]==job["id"]:
                assert record["prior_measured"]==0 and not (path/"measured").exists()
                path=d/"runs"/record["measured_attempt"]
    return inspect(d,plan,job,path),path


def resume_candidate(c, d, plan):
    assert read(d/"smoke/gate.json")["passed"]
    job=plan["jobs"][1]
    assert job["pair"]==0 and job["arm"]=="N1" and not job["profile"]
    first=d/"runs"/job["id"]
    assert (first/"pre-model-config.json").exists() and not any((first/k).exists() for k in
                      ("startup.json","cleanup.json","warmup","measured","outcome.json"))
    assert (d/"runs"/read(d/"startup-recovery.json")["measured_attempt"]/"summary.json").is_file()
    nxt={**job,"id":job["id"]+"-resume"}
    journal=subprocess.run(["journalctl","--no-pager","-o","short-iso","--since","2026-11-25 17:02:00",
               "--until","2026-11-25 17:02:52","--grep","power|shutdown|terminat|oom|killed|SIGTERM"],capture_output=True,text=True)
    atomic(d/"candidate-startup-journal.txt",journal.stdout.encode())
    write(d/"candidate-startup-recovery.json",{"original":job["id"],"measured_attempt":nxt["id"],
          "prior_warmups":0,"prior_measured":0,"prior_outcome":"WSL launcher exit 1. A second connection reported Wsl/Service/E_UNEXPECTED. Ubuntu-24.04 was listed Stopped, docker-desktop Running. Candidate had logged checkpoint loading but had not reached readiness.",
          "original_log_sha256":file_hash(first/"server.log"),"plan_sha256":file_hash(d/"plan.json"),
          "resume":"Same unprofiled N1, as a standalone WSL command in the reopened Ubuntu guest. New output directory; all prior files retained.",
          "prelaunch_meminfo":Path("/proc/meminfo").read_text()})
    with_alias(c,d,nxt)


def main():
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    c=Path(sys.argv[1]).resolve()
    d=c/"comparison"
    plan=checked(d)
    action=sys.argv[2]
    if action=="resume-dev-N1":
        resume_candidate(c,d,plan)
        return
    with patch.object(results,"observed",observed):
        if action=="off":
            passed=check_off(d)
        elif action=="development":
            _, result=results.development(d,plan)
            passed=result["passed"]
        elif action=="confirmation":
            results.confirmation(d,plan)
            passed=True
        else:
            raise ValueError(action)
    if not passed:
        raise SystemExit("See the recorded gate")


if __name__=="__main__":
    main()
