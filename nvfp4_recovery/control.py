"""Resume the fresh control after a recorded guest interruption before any request."""
import os
import subprocess
import sys
import time
from pathlib import Path

from bench.files import atomic, file_hash, read, rel, write
from nvfp4.plan import checked
from .validated import with_alias


def main(c):
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    d=c/"comparison"
    old=checked(d)["jobs"][0]
    path=d/"runs"/old["id"]
    assert old["arm"]=="Q1" and old["pair"]==0 and not (path/"startup.json").exists()
    assert not any((path/k).exists() for k in ("warmup","measured","cleanup.json","outcome.json"))
    job={**old,"id":old["id"]+"-resume"}
    journal=subprocess.run(["journalctl","--no-pager","-o","short-iso","--since","2026-11-25 16:57:00",
                  "--until","2026-11-25 16:59:25","--grep","power|shutdown|terminat|oom|memory|killed|SIGTERM"],
                  capture_output=True,text=True)
    atomic(d/"control-startup-journal.txt",journal.stdout.encode())
    write(d/"startup-recovery.json",{"original":old["id"],"measured_attempt":job["id"],"plan_sha256":file_hash(d/"plan.json"),
          "prior_warmups":0,"prior_measured":0,"original_server_log":rel(path/"server.log"),"log_sha256":file_hash(path/"server.log"),
          "original_command_exit":1,"observed":"The launcher exited without a collector traceback or cleanup file. The guest log reports init.scope oom-kill status at the last server timestamp and a systemd shutdown. Repeated kernel OOM PIDs in the journal also predate this run. Attribution of this specific stop is unresolved.",
          "recovery":"Resume the same unprofiled Q1 development job in the reopened guest, with fresh process and identical configuration. Retain both server directories. No prior submitted requests or serving interval existed.",
          "prelaunch_meminfo":Path("/proc/meminfo").read_text(),"guest_pid1_start":Path("/proc/1/stat").read_text(),
          "clock_ns":time.perf_counter_ns()})
    with_alias(c,d,job)


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve())
