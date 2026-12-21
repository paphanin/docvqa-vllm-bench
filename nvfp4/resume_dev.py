"""Continue the same frozen development sequence after a documented pre-readiness interruption."""
import os
import sys
from pathlib import Path

from bench.files import file_hash, read, write
from .collect import run
from .plan import checked


if __name__=="__main__":
    c=Path(sys.argv[1]).resolve()
    plan=checked(c)
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    orig=plan["jobs"][1]
    source=c/"runs"/orig["id"]
    assert read(c/"startup-recovery/result.json")["passed"] and not (source/"measured").exists()
    assert not (source/"startup.json").exists() and "signal=SIGTERM" in (source/"server.log").read_text(errors="replace")
    assert read(c/"runs"/plan["jobs"][0]["id"]/"outcome.json")["state"]=="measured"
    new_job={**orig,"planned_job_id":orig["id"],"id":orig["id"]+"-restart"}
    amendment={"original":orig["id"],"measured_attempt":new_job["id"],"plan_sha256":file_hash(c/"plan.json"),
               "basis":"SIGTERM interrupted the original startup. No original N1 warmup or serving outcomes existed. Same checkpoint, automatic native kernel, settings, order, observers and primary clock.",
               "build":"startup-recovery/result.json","build_sha256":file_hash(c/"startup-recovery/result.json"),
               "first_cold_startup_is_incomplete":True}
    assert not (c/"startup-recovery.json").exists()
    write(c/"startup-recovery.json",amendment)
    for job in (new_job,*plan["jobs"][2:4]):
        run(c,job)
