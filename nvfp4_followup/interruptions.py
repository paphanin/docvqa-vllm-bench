"""Record the killed long-run process without inventing client completions or scores."""
import csv
import subprocess
import sys
from pathlib import Path

from bench.files import atomic, file_hash, read, rel, rows, write


def record(c):
    job=read(c/"plan.json")["jobs"][0]
    path=c/"runs"/job["id"]
    d=c/"interruptions"
    start,end="2026-11-25 17:36:00","2026-11-25 17:37:48"
    patterns={"unit":"init.scope: A process|init.scope: Stopping timed out|init.scope: Killing process|init.scope: Failed",
              "kernel":"oom-kill:|Out of memory: Killed process"}
    for name,pattern in patterns.items():
        blob=subprocess.check_output(["journalctl","--no-pager","-o","short-iso","--since",start,"--until",end,"--grep",pattern])
        atomic(d/f"{name}-journal.txt",blob)
    su=read(path/"startup.json")
    journal=(d/"unit-journal.txt").read_text()
    assert "Stopping timed out. Killing." in journal and f"Killing process {su['launcher_pid']}" in journal and "SIGKILL" in journal
    headers=sum('POST /v1/chat/completions HTTP/1.1" 200 OK' in line for line in (path/"server.log").read_text().splitlines())
    warm=sum(len(rows(p)) for p in (path/"warmup").glob("*/requests.jsonl"))
    gpu=list(csv.DictReader((path/"gpu.csv").open()))
    expected=rows(path/"measured/expected.jsonl")
    assert len(expected)==1000 and not (path/"measured/requests.jsonl").exists() and not list((path/"measured/raw").iterdir())
    write(d/(job["id"]+".json"),{"planned":len(expected),"phase":"during measured unprofiled serving","attempt":job,
          "harness_exit":read(c/"sessions/1-exit.json"),"server_pid":su["launcher_pid"],"recorded_warmup_requests":warm,
          "total_streaming_HTTP_200_headers":headers,"measured_HTTP_200_headers":headers-warm,
          "persisted_final_client_answer_records":0,"completed_answers":None,"failed_client_requests":None,"truncations":None,
          "throughput":None,"latency":None,"ANLS":None,"EM":None,
          "reason":"At 17:37:34 the guest init.scope stop timer expired and systemd explicitly killed vLLM, EngineCore and the client with SIGKILL. The client buffers answers and timestamps until the workload exits. HTTP 200 headers show opened streams, not answer-ready outcomes.",
          "attribution_limit":"The unit reported oom-kill at guest activation and OOMPolicy=stop on a subsequent probe. The same historical kernel victim PIDs recur. Fresh Q1 memory exhaustion is not established.",
          "telemetry_count":len(gpu),"first_telemetry":gpu[0],"last_telemetry":gpu[-1],
          "measurement_retained":True,"raw_dir":rel(path),"log_sha256":file_hash(path/"server.log")})


if __name__=="__main__":
    record(Path(sys.argv[1]).resolve())
